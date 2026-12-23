/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */

/*
 * After a loop or an if, fold a select into a phi when its condition is known
 * along every edge into the block.
 *
 * Structurized loops with several exits leave an "exit reason" phi of
 * constants and select each live-out value from it after the loop:
 *
 *    loop { h = phi ...; ... if (a) break; ... x = ...; if (b) break; ... }
 *    r = phi b_a: 0, b_b: 1
 *    v = phi b_a: undef, b_b: x
 *    w = bcsel(r == 1, v, h)
 *
 * Along each edge the condition is a constant, so w = phi b_a: h, b_b: x.
 * Besides the select, this removes the uses that kept the unselected values
 * alive into the block. Above, h stayed live at the b_b exit next to x; with h
 * a loop-header phi and x its next value, the two could not share a register
 * and every iteration copied x back into h.
 *
 * Structurized early exits do the same with nested ifs. A flag records that the
 * inner code was skipped, and each value it would have produced is undefined
 * then:
 *
 *    if (p) {
 *       c = ...
 *       if (!c) { x = f(h) } else { }
 *       v' = phi x, undef
 *    } else { }
 *    r = phi c, true
 *    v = phi v', undef
 *    w = bcsel(r, h, v)
 *
 * The flag is not a constant where the inner if ends, but each of its arms
 * knows it. Selecting there as well gives w = phi (phi x, h), h. Now h ends
 * where x starts, instead of staying alive across the code that computes x,
 * and nothing has to write a register for the undefined values.
 *
 * nir_opt_if's opt_simplify_bcsel_of_phi does the same for a select in a loop
 * header on a phi of the entry and continue edges; this is the exit side. It
 * is a pass of its own so that backends whose register allocator gains from
 * it opt in.
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_constant_expressions.h"

/* Bounds the condition expressions evaluated per edge. */
#define MAX_DEPTH 8

/* Bounds the nested merges a select is pushed through. */
#define MAX_MERGES 4

/* A path into the block of a select: from pred into block, then along outer,
 * whose pred is block. */
struct edge {
   nir_block *block, *pred;
   const struct edge *outer;
};

/* Whether an if around block tests the 1-bit def, and so fixes its value
 * there. Requires block indices. A def that dominates the if cannot run again
 * between the test and block without running the test again.
 */
static bool
known_in_arm(nir_def *def, nir_block *block, bool *value)
{
   nir_block *arm = block;

   for (nir_cf_node *node = block->cf_node.parent;
        node->type != nir_cf_node_function; node = node->parent) {
      if (node->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(node);
      nir_scalar cond = nir_get_scalar(nif->condition.ssa, 0);
      bool taken = arm->index < nir_if_first_else_block(nif)->index;
      while (cond.def != def && nir_scalar_is_alu(cond) &&
             nir_scalar_alu_op(cond) == nir_op_inot) {
         cond = nir_scalar_chase_alu_src(cond, 0);
         taken = !taken;
      }

      if (cond.def == def) {
         *value = taken;
         return true;
      }
   }

   return false;
}

/* The constant value of s along the path e: a constant, a phi whose source on
 * the path has a constant value, a per-component ALU instruction of a block on
 * the path computing from such values, or a boolean tested by an if around the
 * start of the path.
 */
static bool
eval_on_path(nir_scalar s, const struct edge *e, unsigned depth,
             unsigned exec_mode, nir_const_value *out)
{
   if (nir_scalar_is_const(s)) {
      *out = nir_scalar_as_const_value(s);
      return true;
   }

   if (depth == 0)
      return false;

   nir_instr *instr = nir_def_instr(s.def);
   const struct edge *at = e;
   while (at && at->block != instr->block)
      at = at->outer;

   if (at && instr->type == nir_instr_type_phi) {
      nir_phi_src *src =
         nir_phi_get_src_from_block(nir_instr_as_phi(instr), at->pred);
      return eval_on_path(nir_get_scalar(src->src.ssa, s.comp), e, depth - 1,
                          exec_mode, out);
   }

   if (!at) {
      bool value;
      if (s.def->bit_size == 1 && s.def->num_components == 1 &&
          known_in_arm(s.def, e->pred, &value)) {
         *out = nir_const_value_for_bool(value, 1);
         return true;
      }

      if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_inot)
         return false;
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op_info *info = &nir_op_infos[alu->op];
   if (info->output_size != 0)
      return false;

   nir_const_value srcs[NIR_ALU_MAX_INPUTS];
   nir_const_value *ptrs[NIR_ALU_MAX_INPUTS];
   unsigned bit_size = nir_alu_type_get_type_size(info->output_type) ?
                       0 : alu->def.bit_size;
   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (info->input_sizes[i] != 0 ||
          !eval_on_path(nir_scalar_chase_alu_src(s, i), e, depth - 1, exec_mode,
                        &srcs[i]))
         return false;

      if (bit_size == 0 && !nir_alu_type_get_type_size(info->input_types[i]))
         bit_size = alu->src[i].src.ssa->bit_size;
      ptrs[i] = &srcs[i];
   }

   /* The same choice nir_opt_constant_folding makes for the evaluated size. */
   if (bit_size == 0)
      bit_size = 32;

   nir_eval_const_opcode(alu->op, out, NULL, 1, bit_size, ptrs, exec_mode);
   return true;
}

/* The single-component def along the path e, or NULL when a block on the path
 * defines it by something other than a phi (and so it is not available at the
 * start of the path).
 */
static nir_def *
value_on_path(nir_def *def, const struct edge *e)
{
   if (e->outer)
      def = value_on_path(def, e->outer);

   if (!def || nir_def_block(def) != e->block)
      return def; /* dominates block, so also the end of every predecessor */

   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_phi)
      return NULL;

   return nir_phi_get_src_from_block(nir_instr_as_phi(instr), e->pred)->src.ssa;
}

/* The value of the select along the path e, or NULL if it is not known. Where
 * only the arms of an if that ends in e->pred know the condition, build a phi
 * of their values there. Without build, return a non-NULL def of no meaning
 * instead.
 */
static nir_def *
select_on_path(nir_shader *shader, nir_alu_instr *sel, const struct edge *e,
               unsigned merges, unsigned exec_mode, bool build)
{
   nir_scalar cond = nir_get_scalar(sel->src[0].src.ssa, sel->src[0].swizzle[0]);
   nir_const_value v;
   if (eval_on_path(cond, e, MAX_DEPTH, exec_mode, &v)) {
      const bool c = nir_const_value_as_bool(v, cond.def->bit_size);
      return value_on_path(sel->src[c ? 1 : 2].src.ssa, e);
   }

   nir_cf_node *prev = nir_cf_node_prev(&e->pred->cf_node);
   if (merges == 0 || !prev || prev->type != nir_cf_node_if ||
       nir_block_num_preds(e->pred) != 2)
      return NULL;

   nir_if *nif = nir_cf_node_as_if(prev);
   nir_block *arms[2] = {nir_if_last_then_block(nif), nir_if_last_else_block(nif)};
   nir_def *values[2];
   for (unsigned i = 0; i < 2; i++) {
      const struct edge inner = {e->pred, arms[i], e};
      values[i] = select_on_path(shader, sel, &inner, merges - 1, exec_mode, build);
      if (!values[i])
         return NULL;
   }

   if (!build || values[0] == values[1])
      return values[0];

   nir_phi_instr *phi = nir_phi_instr_create(shader);
   nir_def_init(&phi->instr, &phi->def, 1, sel->def.bit_size);
   for (unsigned i = 0; i < 2; i++)
      nir_phi_instr_add_src(phi, arms[i], values[i]);
   nir_instr_insert(nir_before_block(e->pred), &phi->instr);
   return &phi->def;
}

/* Whether the select replaces a phi rather than adding one: src is a phi of
 * the block of the select that only selects on the same condition read.
 */
static bool
is_selected_phi(nir_alu_instr *sel, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_phi || instr->block != sel->instr.block)
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *user = nir_instr_as_alu(nir_src_use_instr(use));
      if (user->op != nir_op_bcsel || user->instr.block != sel->instr.block ||
          use == &user->src[0].src ||
          user->src[0].src.ssa != sel->src[0].src.ssa ||
          user->src[0].swizzle[0] != sel->src[0].swizzle[0])
         return false;
   }

   return true;
}

static bool
opt_block(nir_shader *shader, nir_block *block, unsigned exec_mode)
{
   /* After a loop the fold ends the unselected values' lives inside the loop.
    * At other merges a new phi only trades the select for a copy on each edge
    * whose value sits in another register, but one that replaces a phi costs
    * nothing.
    */
   nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
   const unsigned nr_preds = nir_block_num_preds(block);
   if (!prev || prev->type == nir_cf_node_block || nr_preds < 2)
      return false;

   nir_block **preds = NULL;
   bool progress = false;

   nir_foreach_instr_safe(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_bcsel || alu->def.num_components != 1 ||
          alu->src[1].src.ssa->num_components != 1 ||
          alu->src[2].src.ssa->num_components != 1)
         continue;

      if (prev->type == nir_cf_node_if &&
          !is_selected_phi(alu, alu->src[1].src.ssa) &&
          !is_selected_phi(alu, alu->src[2].src.ssa))
         continue;

      if (!preds)
         preds = nir_block_get_predecessors_sorted(block, NULL);

      bool ok = true;
      for (unsigned p = 0; p < nr_preds && ok; p++) {
         const struct edge e = {block, preds[p], NULL};
         ok = select_on_path(shader, alu, &e, MAX_MERGES, exec_mode, false);
      }
      if (!ok)
         continue;

      nir_phi_instr *phi = nir_phi_instr_create(shader);
      nir_def_init(&phi->instr, &phi->def, 1, alu->def.bit_size);
      for (unsigned p = 0; p < nr_preds; p++) {
         const struct edge e = {block, preds[p], NULL};
         nir_phi_instr_add_src(
            phi, preds[p],
            select_on_path(shader, alu, &e, MAX_MERGES, exec_mode, true));
      }
      nir_instr_insert(nir_before_block(block), &phi->instr);

      nir_def_replace(&alu->def, &phi->def);
      progress = true;
   }

   ralloc_free(preds);
   return progress;
}

static bool
opt_impl(nir_function_impl *impl)
{
   const unsigned exec_mode = impl->function->shader->info.float_controls_execution_mode;

   nir_metadata_require(impl, nir_metadata_block_index);

   bool progress = false;
   nir_foreach_block(block, impl)
      progress |= opt_block(impl->function->shader, block, exec_mode);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
nir_opt_select_to_phi(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader)
      progress |= opt_impl(impl);

   return progress;
}
