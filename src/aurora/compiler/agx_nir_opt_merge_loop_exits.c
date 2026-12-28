/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "agx_nir.h"

/*
 * Leave a loop in one place instead of two:
 *
 *    loop {
 *       ...
 *       if (hit)
 *          break;
 *       x' = x + step;
 *       if (x' > end)
 *          break;
 *       ...
 *    }
 *    r = phi(x, x')
 *
 * becomes
 *
 *    loop {
 *       ...
 *       x' = x + step;
 *       if (hit || x' > end)
 *          break;
 *       ...
 *    }
 *    r = hit ? x : x'
 *
 * Threads leave a loop at different times, so every iteration runs both ifs and
 * the copies of the phis in them. With one exit the copies go away, and the if
 * around the break with them: it becomes a single conditional break. The choice
 * between the values of the two exits is made once, after the loop.
 *
 * What is between the exits now runs in one more case, when all threads leave at
 * the first one. It has to be cheap and free of side effects.
 */

/* Limit on the instructions between the exits */
#define MAX_COST_BETWEEN 16

/* Limit on the values to choose after the loop */
#define MAX_SELECTS 8

struct loop_exit {
   nir_if *nif;
   nir_block *block; /* with the break */
   bool in_then;
};

static nir_block *
single_block(struct exec_list *list)
{
   nir_cf_node *node =
      exec_node_data(nir_cf_node, exec_list_get_head(list), node);

   return exec_list_is_singular(list) ? nir_cf_node_as_block(node) : NULL;
}

/* An if with nothing but a break in one arm and nothing in the other */
static bool
match_exit(nir_cf_node *node, struct loop_exit *exit)
{
   if (!node || node->type != nir_cf_node_if)
      return false;

   nir_if *nif = nir_cf_node_as_if(node);
   nir_block *arms[2] = {
      single_block(&nif->then_list),
      single_block(&nif->else_list),
   };
   if (!arms[0] || !arms[1])
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_instr *first = nir_block_first_instr(arms[i]);

      if (first && first->type == nir_instr_type_jump &&
          nir_instr_as_jump(first)->type == nir_jump_break &&
          exec_list_is_empty(&arms[1 - i]->instr_list)) {
         *exit = (struct loop_exit){nif, arms[i], i == 0};
         return true;
      }
   }
   return false;
}

static unsigned
alu_cost(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_inot:
   case nir_op_fneg:
   case nir_op_fabs:
      return 0;
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin_agx:
      return 4;
   default:
      /* 64-bit math takes several instructions */
      if (alu->def.bit_size > 32)
         return MAX_COST_BETWEEN + 1;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (alu->src[i].src.ssa->bit_size > 32)
            return MAX_COST_BETWEEN + 1;
      }
      return alu->def.num_components;
   }
}

static bool
can_run_before_exit(nir_block *block)
{
   unsigned cost = 0;

   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         break;
      case nir_instr_type_alu:
         cost += alu_cost(nir_instr_as_alu(instr));
         break;
      case nir_instr_type_intrinsic:
         if (nir_instr_as_intrinsic(instr)->intrinsic !=
             nir_intrinsic_load_preamble)
            return false;
         break;
      default:
         return false;
      }
   }
   return cost <= MAX_COST_BETWEEN;
}

static nir_def *
invert(nir_builder *b, nir_def *x)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(x);

   if (alu && alu->op == nir_op_inot)
      return nir_ssa_for_alu_src(b, alu, 0);
   return nir_inot(b, x);
}

static bool
merge_exits(nir_builder *b, nir_loop *loop, const struct loop_exit *a,
            const struct loop_exit *z)
{
   nir_block *between = nir_cf_node_as_block(nir_cf_node_next(&a->nif->cf_node));
   nir_block *rest = nir_cf_node_as_block(nir_cf_node_next(&z->nif->cf_node));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));

   if (nir_block_last_phi_instr(rest))
      return false;

   unsigned selects = 0;
   nir_foreach_phi(phi, after) {
      if (phi->def.num_components != 1)
         return false;
      selects += nir_phi_get_src_from_block(phi, a->block)->src.ssa !=
                 nir_phi_get_src_from_block(phi, z->block)->src.ssa;
   }
   if (selects > MAX_SELECTS || !can_run_before_exit(between))
      return false;

   nir_cursor before = nir_before_cf_node(&a->nif->cf_node);
   nir_foreach_instr_safe(instr, between)
      nir_instr_move(before, instr);

   /* The conditions to leave at the first exit and to stay at the second one */
   b->cursor = nir_before_cf_node(&a->nif->cf_node);
   nir_def *first = a->nif->condition.ssa, *stay = z->nif->condition.ssa;
   if (!a->in_then)
      first = invert(b, first);
   if (z->in_then)
      stay = invert(b, stay);
   stay = nir_bcsel(b, first, nir_imm_false(b), stay);

   nir_def *cond = a->in_then ? nir_inot(b, stay) : stay;

   nir_phi_instr *first_phi = NULL;
   nir_foreach_phi_safe(phi, after) {
      nir_def *v = nir_phi_get_src_from_block(phi, a->block)->src.ssa;
      nir_def *w = nir_phi_get_src_from_block(phi, z->block)->src.ssa;
      if (v == w)
         continue;

      /* The other exits take the value that is there already */
      if (!first_phi) {
         b->cursor = nir_before_cf_node(&loop->cf_node);
         nir_def *yes = nir_imm_true(b);

         first_phi = nir_phi_instr_create(b->shader);
         nir_def_init(&first_phi->instr, &first_phi->def, 1, 1);
         nir_foreach_phi_src(src, phi) {
            nir_phi_instr_add_src(first_phi, src->pred,
                                  src->pred == a->block ? first : yes);
         }
         nir_instr_insert(nir_before_block(after), &first_phi->instr);
      }

      b->cursor = nir_before_cf_node(&loop->cf_node);
      nir_def *undef = nir_undef(b, 1, phi->def.bit_size);
      nir_phi_instr *second = nir_phi_instr_create(b->shader);
      nir_def_init(&second->instr, &second->def, 1, phi->def.bit_size);
      nir_foreach_phi_src(src, phi) {
         nir_phi_instr_add_src(second, src->pred,
                               src->pred == a->block ? w : undef);
      }
      nir_instr_insert(nir_before_block(after), &second->instr);

      b->cursor = nir_after_phis(after);
      nir_def_rewrite_uses_after(
         &phi->def,
         nir_bcsel(b, &first_phi->def, &phi->def, &second->def));
   }

   /* Takes its sources out of the phis */
   nir_cf_node_remove(&z->nif->cf_node);
   nir_src_rewrite(&a->nif->condition, cond);
   return true;
}

static bool
merge_in_cf_list(nir_builder *b, struct exec_list *list, nir_loop *loop)
{
   bool progress = false;

   foreach_list_typed_safe(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *inner = nir_cf_node_as_loop(node);
         progress |= merge_in_cf_list(b, &inner->body, inner);
         if (nir_loop_has_continue_construct(inner))
            progress |= merge_in_cf_list(b, &inner->continue_list, NULL);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= merge_in_cf_list(b, &nif->then_list, NULL);
         progress |= merge_in_cf_list(b, &nif->else_list, NULL);
      }
   }

   if (!loop)
      return progress;

   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   while (node) {
      struct loop_exit a, z;
      nir_cf_node *between;

      if (match_exit(node, &a) && (between = nir_cf_node_next(node)) &&
          match_exit(nir_cf_node_next(between), &z) &&
          merge_exits(b, loop, &a, &z)) {
         progress = true;
         continue;
      }
      node = nir_cf_node_next(node);
   }
   return progress;
}

bool
agx_nir_opt_merge_loop_exits(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = merge_in_cf_list(&b, &impl->body, NULL);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}
