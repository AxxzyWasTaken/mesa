/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_nir_rq_loops.h"
#include "compiler/nir/nir_deref.h"

bool
agx_nir_rq_instr_is_pure(nir_instr *instr, nir_variable *var)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (nir_intrinsic_is_ray_query(intr->intrinsic)) {
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (d && nir_deref_instr_get_variable(d) == var)
            return false;
      }
      unsigned flags = nir_intrinsic_infos[intr->intrinsic].flags;
      return (flags & NIR_INTRINSIC_CAN_ELIMINATE) &&
             (flags & NIR_INTRINSIC_CAN_REORDER);
   }
   default:
      return false;
   }
}

static bool
cf_list_is_empty_blocks(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, n, node, list) {
      if (n->type != nir_cf_node_block)
         return false;
      if (!exec_list_is_empty(&nir_cf_node_as_block(n)->instr_list))
         return false;
   }
   return true;
}

static bool
rq_instr_is_pure_non_rq(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (nir_intrinsic_is_ray_query(intr->intrinsic))
         return false;
      unsigned flags = nir_intrinsic_infos[intr->intrinsic].flags;
      return (flags & NIR_INTRINSIC_CAN_ELIMINATE) &&
             (flags & NIR_INTRINSIC_CAN_REORDER);
   }
   default:
      return false;
   }
}

static bool
rq_block_is_pure_non_rq(nir_block *blk)
{
   nir_foreach_instr(instr, blk) {
      if (!rq_instr_is_pure_non_rq(instr))
         return false;
   }
   return true;
}

static bool
rq_block_only_proceed(nir_block *blk, nir_intrinsic_instr *proceed,
                      nir_alu_instr *test)
{
   nir_foreach_instr(instr, blk) {
      if (instr == &proceed->instr)
         continue;
      if (test && instr == &test->instr)
         continue;
      if (rq_instr_is_pure_non_rq(instr))
         continue;
      return false;
   }
   return true;
}

/* Match an ALU instruction that tests the boolean @def alone: `inot`, or a
 * comparison with zero. @invert_out tells if it is true when @def is false. */
static bool
rq_alu_tests_bool(const nir_alu_instr *alu, const nir_def *def,
                  bool *invert_out)
{
   if (alu->op == nir_op_inot && alu->src[0].src.ssa == def) {
      *invert_out = true;
      return true;
   }
   if (alu->op != nir_op_ieq && alu->op != nir_op_ine)
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      const nir_alu_src *other = &alu->src[1 - i];
      if (alu->src[i].src.ssa == def && nir_src_is_const(other->src) &&
          nir_src_comp_as_uint(other->src, other->swizzle[0]) == 0) {
         *invert_out = alu->op == nir_op_ieq;
         return true;
      }
   }
   return false;
}

/* Match `%p = rq_proceed(var)` (optionally tested by one ALU instruction, see
 * rq_alu_tests_bool()) at the end of @blk feeding @cond_def as its sole use.
 * Only pure non-RQ instructions may follow the match in @blk. */
static bool
rq_match_tail_proceed(nir_block *blk, nir_def *cond_def,
                      nir_intrinsic_instr **proceed_out,
                      nir_alu_instr **test_out, bool *invert_out,
                      nir_variable **var_out)
{
   if (!cond_def || !list_is_singular(&cond_def->uses))
      return false;

   nir_alu_instr *test = NULL;
   bool invert = false;
   nir_def *p_def = cond_def;
   if (nir_def_instr(cond_def)->type == nir_instr_type_alu) {
      test = nir_instr_as_alu(nir_def_instr(cond_def));
      if (test->instr.block != blk)
         return false;
      p_def = test->src[0].src.ssa;
      if (nir_src_is_const(test->src[0].src) &&
          nir_op_infos[test->op].num_inputs == 2)
         p_def = test->src[1].src.ssa;
      if (!rq_alu_tests_bool(test, p_def, &invert) ||
          !list_is_singular(&p_def->uses))
         return false;
   }

   if (nir_def_instr(p_def)->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(p_def));
   if (intr->intrinsic != nir_intrinsic_rq_proceed || intr->instr.block != blk)
      return false;

   nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
   if (!d || d->deref_type != nir_deref_type_var || !d->var->data.ray_query ||
       glsl_type_is_array(d->var->type))
      return false;

   for (nir_instr *i = nir_instr_next(&intr->instr); i; i = nir_instr_next(i)) {
      if (test && i == &test->instr)
         continue;
      if (rq_instr_is_pure_non_rq(i))
         continue;
      return false;
   }

   *proceed_out = intr;
   *test_out = test;
   *invert_out = invert;
   *var_out = d->var;
   return true;
}

/* Match `if (cond) {} else { break }` or `if (!cond) { break } else {}`. */
static bool
rq_if_is_break_on_false(nir_if *nif, bool *break_on_true_out)
{
   for (unsigned side = 0; side < 2; ++side) {
      struct exec_list *empty = side ? &nif->else_list : &nif->then_list;
      struct exec_list *brk = side ? &nif->then_list : &nif->else_list;
      if (!cf_list_is_empty_blocks(empty) || exec_list_length(brk) != 1)
         continue;
      nir_cf_node *bn = exec_node_data(nir_cf_node, exec_list_get_head(brk), node);
      if (bn->type != nir_cf_node_block)
         continue;
      nir_block *bb = nir_cf_node_as_block(bn);
      if (exec_list_length(&bb->instr_list) != 1)
         continue;
      nir_instr *j = nir_block_first_instr(bb);
      if (j->type == nir_instr_type_jump &&
          nir_instr_as_jump(j)->type == nir_jump_break) {
         *break_on_true_out = side != 0;
         return true;
      }
   }
   return false;
}

/* Match a rotated `do-while` ray-query proceed loop (as emitted by dxil-spirv
 * for D3D12 DXR 1.1):
 *
 *   p0 = rq_proceed(q);
 *   if (p0) {
 *      loop {
 *         BODY
 *         p1 = rq_proceed(q);
 *         if (!p1) break;
 *      }
 *   }
 *
 * Succeeds whether @proceed is the pre-loop `p0` or the latch `p1`, without
 * altering the rotated fast path (which keeps opaque hits out of the loop). */
static bool
rq_match_rotated_outer_if(nir_intrinsic_instr *proceed,
                          nir_if *outer_if, nir_block *pre,
                          nir_loop **loop_out,
                          nir_block **tail_blk_out,
                          nir_intrinsic_instr **p1_out,
                          nir_alu_instr **test1_out)
{
   nir_intrinsic_instr *p0 = NULL;
   nir_alu_instr *test0 = NULL;
   bool invert0 = false;
   nir_variable *qvar0 = NULL;
   if (!rq_match_tail_proceed(pre, outer_if->condition.ssa, &p0, &test0,
                              &invert0, &qvar0))
      return false;

   /* Even empty arms can export whether proceed entered the loop. Culling
    * a candidate can change the selected edge of a live merge phi.
    */
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&outer_if->cf_node));
   nir_foreach_phi(phi, merge) {
      if (!nir_def_is_unused(&phi->def))
         return false;
   }

   struct exec_list *loop_branch = invert0 ? &outer_if->else_list : &outer_if->then_list;
   struct exec_list *empty_branch = invert0 ? &outer_if->then_list : &outer_if->else_list;
   if (!cf_list_is_empty_blocks(empty_branch) || exec_list_length(loop_branch) != 3)
      return false;

   nir_cf_node *n0 = exec_node_data(nir_cf_node, exec_list_get_head(loop_branch), node);
   nir_cf_node *n1 = nir_cf_node_next(n0);
   nir_cf_node *n2 = nir_cf_node_next(n1);
   if (n0->type != nir_cf_node_block ||
       n1->type != nir_cf_node_loop ||
       n2->type != nir_cf_node_block)
      return false;
   /* Pure loop-invariant pre-header / post-loop ALU in n0/n2 has no observable
    * effect when outer_if has no live merge phis and an empty opposite arm. */
   if (!rq_block_is_pure_non_rq(nir_cf_node_as_block(n0)) ||
       !rq_block_is_pure_non_rq(nir_cf_node_as_block(n2)))
      return false;

   nir_loop *loop = nir_cf_node_as_loop(n1);
   if (nir_loop_has_continue_construct(loop) || exec_list_length(&loop->body) < 3)
      return false;

   nir_cf_node *tail_latch = exec_node_data(nir_cf_node, exec_list_get_tail(&loop->body), node);
   nir_cf_node *tail_if_n = nir_cf_node_prev(tail_latch);
   nir_cf_node *tail_blk_n = tail_if_n ? nir_cf_node_prev(tail_if_n) : NULL;
   if (!tail_blk_n || tail_latch->type != nir_cf_node_block ||
       tail_if_n->type != nir_cf_node_if ||
       tail_blk_n->type != nir_cf_node_block)
      return false;
   if (!exec_list_is_empty(&nir_cf_node_as_block(tail_latch)->instr_list))
      return false;

   nir_if *tail_if = nir_cf_node_as_if(tail_if_n);
   bool break_on_true = false;
   if (!rq_if_is_break_on_false(tail_if, &break_on_true))
      return false;

   nir_block *tail_blk = nir_cf_node_as_block(tail_blk_n);
   nir_intrinsic_instr *p1 = NULL;
   nir_alu_instr *test1 = NULL;
   bool invert1 = false;
   nir_variable *qvar1 = NULL;
   if (!rq_match_tail_proceed(tail_blk, tail_if->condition.ssa, &p1, &test1,
                              &invert1, &qvar1))
      return false;
   if (qvar1 != qvar0 || invert1 != break_on_true)
      return false;
   if (proceed != p0 && proceed != p1)
      return false;

   *loop_out = loop;
   *tail_blk_out = tail_blk;
   *p1_out = p1;
   *test1_out = test1;
   return true;
}

static bool
rq_match_rotated_proceed_loop(nir_intrinsic_instr *proceed,
                              nir_loop **loop_out,
                              nir_block **tail_blk_out,
                              nir_intrinsic_instr **p1_out,
                              nir_alu_instr **test1_out)
{
   nir_block *blk = proceed->instr.block;
   if (!blk)
      return false;

   /* Case 1: @proceed is `p0` at the end of the block preceding `if (p0)`. */
   nir_cf_node *next_n = nir_cf_node_next(&blk->cf_node);
   if (next_n && next_n->type == nir_cf_node_if &&
       rq_match_rotated_outer_if(proceed, nir_cf_node_as_if(next_n), blk,
                                 loop_out, tail_blk_out, p1_out, test1_out))
      return true;

   /* Case 2: @proceed is `p1` at the tail of `loop->body` inside `if (p0)`. */
   if (blk->cf_node.parent->type == nir_cf_node_loop) {
      nir_loop *loop = nir_cf_node_as_loop(blk->cf_node.parent);
      if (loop->cf_node.parent->type == nir_cf_node_if) {
         nir_if *outer_if = nir_cf_node_as_if(loop->cf_node.parent);
         nir_cf_node *prev_n = nir_cf_node_prev(&outer_if->cf_node);
         if (prev_n && prev_n->type == nir_cf_node_block &&
             rq_match_rotated_outer_if(proceed, outer_if, nir_cf_node_as_block(prev_n),
                                       loop_out, tail_blk_out, p1_out, test1_out))
            return true;
      }
   }

   return false;
}

static bool
cf_list_is_single_continue(struct exec_list *list, nir_variable *var,
                           nir_block **blk_out)
{
   if (exec_list_length(list) != 1)
      return false;
   nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   if (n->type != nir_cf_node_block)
      return false;
   nir_block *b = nir_cf_node_as_block(n);
   nir_instr *last = nir_block_last_instr(b);
   if (!last || last->type != nir_instr_type_jump ||
       nir_instr_as_jump(last)->type != nir_jump_continue)
      return false;
   nir_foreach_instr(instr, b) {
      if (instr == last)
         continue;
      if (!agx_nir_rq_instr_is_pure(instr, var))
         return false;
   }
   if (blk_out)
      *blk_out = b;
   return true;
}

static bool
phi_src_for_pred(nir_phi_instr *phi, nir_block *pred, nir_def **def_out)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == pred) {
         *def_out = src->src.ssa;
         return true;
      }
   }
   return false;
}

static nir_def *
chase_scalar_movs(nir_def *def)
{
   while (def && nir_def_instr(def)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
      if (alu->op != nir_op_mov || alu->def.num_components != 1 ||
          alu->src[0].src.ssa->num_components != 1)
         break;
      def = alu->src[0].src.ssa;
   }
   return def;
}

/* Verify that every loop-header phi receives its own value back across an AABB
 * candidate iteration (either directly from an early-continue block or through
 * the merge block immediately after the triangle guard if). */
static bool
rq_header_phis_preserved_for_aabb(nir_block *hdr, nir_block *aabb_blk,
                                  nir_block *merge_blk, nir_block *latch_blk)
{
   nir_foreach_phi(phi, hdr) {
      nir_def *val = NULL;
      if (!phi_src_for_pred(phi, latch_blk, &val))
         return false;
      val = chase_scalar_movs(val);
      nir_instr *val_instr = nir_def_instr(val);
      if (merge_blk && val_instr->type == nir_instr_type_phi &&
          val_instr->block == merge_blk) {
         if (!phi_src_for_pred(nir_instr_as_phi(val_instr), aabb_blk, &val))
            return false;
         val = chase_scalar_movs(val);
      }
      if (val != &phi->def)
         return false;
   }
   return true;
}

static bool
rq_match_triangle_guard_if(nir_block *body_first, nir_if *tri_if,
                           nir_deref_instr *query,
                           struct exec_list **aabb_list_out)
{
   nir_variable *var = nir_deref_instr_get_variable(query);
   nir_def *type_def = NULL;
   nir_def *cmp_def = NULL;
   bool cmp_is_tri = false;
   nir_foreach_instr(instr, body_first) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rq_load &&
             !nir_intrinsic_committed(intr) &&
             nir_intrinsic_ray_query_value(intr) == nir_ray_query_value_intersection_type) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && (nir_compare_derefs(query, d) & nir_derefs_equal_bit)) {
               type_def = &intr->def;
               continue;
            }
         }
      }
      if (instr->type == nir_instr_type_alu && type_def) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_ieq || alu->op == nir_op_ine) {
            int imm_idx = -1;
            if (alu->src[0].src.ssa == type_def && nir_src_is_const(alu->src[1].src))
               imm_idx = 1;
            else if (alu->src[1].src.ssa == type_def && nir_src_is_const(alu->src[0].src))
               imm_idx = 0;
            if (imm_idx >= 0) {
               uint64_t c = nir_src_as_uint(alu->src[imm_idx].src);
               if (c == 0 || c == 1) {
                  cmp_def = &alu->def;
                  cmp_is_tri = (alu->op == nir_op_ieq) == (c == 0);
                  continue;
               }
            }
         }
      }
      if (!agx_nir_rq_instr_is_pure(instr, var))
         return false;
   }
   if (!cmp_def || tri_if->condition.ssa != cmp_def)
      return false;
   *aabb_list_out = cmp_is_tri ? &tri_if->else_list : &tri_if->then_list;
   return true;
}

static bool
rq_body_is_triangle_only(nir_block *body_first, nir_if *tri_if,
                         nir_deref_instr *query)
{
   struct exec_list *aabb_list = NULL;
   if (!rq_match_triangle_guard_if(body_first, tri_if, query, &aabb_list))
      return false;
   return cf_list_is_empty_blocks(aabb_list);
}

/* Return true if a rq_proceed intrinsic sits in an empty `while (proceed) {}`
 * (or rotated `if (p0) { do {} while (p1); }`) loop whose return value cannot
 * affect any side effect or state. */
bool
agx_nir_rq_proceed_loop_is_empty(nir_intrinsic_instr *proceed)
{
   nir_loop *rot_loop = NULL;
   nir_block *rot_tail = NULL;
   nir_intrinsic_instr *rot_p1 = NULL;
   nir_alu_instr *rot_test1 = NULL;
   if (rq_match_rotated_proceed_loop(proceed, &rot_loop, &rot_tail, &rot_p1, &rot_test1)) {
      if (exec_list_length(&rot_loop->body) == 3 &&
          rq_block_only_proceed(rot_tail, rot_p1, rot_test1))
         return true;
   }

   nir_block *blk = proceed->instr.block;
   if (!blk || blk->cf_node.parent->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(blk->cf_node.parent);
   if (nir_loop_has_continue_construct(loop))
      return false;
   if (nir_loop_first_block(loop) != blk)
      return false;
   nir_cf_node *first = &blk->cf_node;
   nir_cf_node *next = nir_cf_node_next(first);
   if (!next || next->type != nir_cf_node_if)
      return false;
   nir_cf_node *after_if = nir_cf_node_next(next);
   if (after_if) {
      if (after_if->type != nir_cf_node_block || nir_cf_node_next(after_if) != NULL)
         return false;
      if (!exec_list_is_empty(&nir_cf_node_as_block(after_if)->instr_list))
         return false;
   }

   nir_def *cond_def = &proceed->def;
   bool invert = false;
   nir_foreach_instr(instr, blk) {
      if (instr == &proceed->instr)
         continue;
      if (instr->type == nir_instr_type_deref)
         continue;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (cond_def == &proceed->def &&
             rq_alu_tests_bool(alu, &proceed->def, &invert)) {
            cond_def = &alu->def;
            continue;
         }
      }
      return false;
   }

   nir_if *nif = nir_cf_node_as_if(next);
   if (nif->condition.ssa != cond_def)
      return false;

   if (cond_def == &proceed->def) {
      if (!list_is_singular(&proceed->def.uses))
         return false;
   } else {
      if (!list_is_singular(&proceed->def.uses) || !list_is_singular(&cond_def->uses))
         return false;
   }

   struct exec_list *cont_list = invert ? &nif->else_list : &nif->then_list;
   struct exec_list *exit_list = invert ? &nif->then_list : &nif->else_list;
   if (exec_list_length(cont_list) != 1 || exec_list_length(exit_list) != 1)
      return false;
   nir_cf_node *cont_n = exec_node_data(nir_cf_node, exec_list_get_head(cont_list), node);
   nir_cf_node *exit_n = exec_node_data(nir_cf_node, exec_list_get_head(exit_list), node);
   if (cont_n->type != nir_cf_node_block || exit_n->type != nir_cf_node_block)
      return false;
   if (!exec_list_is_empty(&nir_cf_node_as_block(cont_n)->instr_list))
      return false;
   nir_block *exit_b = nir_cf_node_as_block(exit_n);
   if (exec_list_length(&exit_b->instr_list) != 1)
      return false;
   nir_instr *j = nir_block_first_instr(exit_b);
   return j->type == nir_instr_type_jump &&
          nir_instr_as_jump(j)->type == nir_jump_break;
}

/* Return true if a rq_proceed loop body has zero observable effect when
 * rq_load(var, candidate, intersection_type) != 0 (i.e. AABB candidate):
 * matches `while (proceed) { if (cand_type == TRIANGLE) { ... } }`,
 * early-continue `while (proceed) { if (cand_type != TRIANGLE) continue; ... }`,
 * and rotated `if (p0) { do { if (cand_type == TRIANGLE) { ... } } while (p1); }`. */
bool
agx_nir_rq_proceed_loop_is_triangle_only(nir_intrinsic_instr *proceed)
{
   nir_deref_instr *query = nir_src_as_deref(proceed->src[0]);
   nir_variable *var = query ? nir_deref_instr_get_variable(query) : NULL;
   if (!var)
      return false;

   nir_loop *rot_loop = NULL;
   nir_block *rot_tail = NULL;
   nir_intrinsic_instr *rot_p1 = NULL;
   nir_alu_instr *rot_test1 = NULL;
   if (rq_match_rotated_proceed_loop(proceed, &rot_loop, &rot_tail, &rot_p1, &rot_test1)) {
      if (exec_list_length(&rot_loop->body) == 5 &&
          rq_block_only_proceed(rot_tail, rot_p1, rot_test1)) {
         nir_cf_node *b0 = exec_node_data(nir_cf_node, exec_list_get_head(&rot_loop->body), node);
         nir_cf_node *g0 = nir_cf_node_next(b0);
         if (b0->type == nir_cf_node_block && g0 && g0->type == nir_cf_node_if &&
             nir_cf_node_next(g0) == &rot_tail->cf_node &&
             rq_body_is_triangle_only(nir_cf_node_as_block(b0), nir_cf_node_as_if(g0), query))
            return true;
      }
   }

   nir_block *blk = proceed->instr.block;
   if (!blk || blk->cf_node.parent->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(blk->cf_node.parent);
   if (nir_loop_has_continue_construct(loop) || nir_loop_first_block(loop) != blk)
      return false;

   nir_cf_node *next = nir_cf_node_next(&blk->cf_node);
   if (!next || next->type != nir_cf_node_if)
      return false;

   nir_def *cond_def = &proceed->def;
   bool invert = false;
   nir_foreach_instr(instr, blk) {
      if (instr == &proceed->instr || instr->type == nir_instr_type_deref ||
          instr->type == nir_instr_type_phi)
         continue;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (cond_def == &proceed->def &&
             rq_alu_tests_bool(alu, &proceed->def, &invert)) {
            cond_def = &alu->def;
            continue;
         }
      }
      if (!agx_nir_rq_instr_is_pure(instr, var))
         return false;
   }

   nir_if *nif = nir_cf_node_as_if(next);
   if (nif->condition.ssa != cond_def)
      return false;

   struct exec_list *cont_list = invert ? &nif->else_list : &nif->then_list;
   struct exec_list *exit_list = invert ? &nif->then_list : &nif->else_list;
   if (exec_list_length(exit_list) != 1)
      return false;
   nir_cf_node *exit_n = exec_node_data(nir_cf_node, exec_list_get_head(exit_list), node);
   if (exit_n->type != nir_cf_node_block)
      return false;
   nir_block *exit_b = nir_cf_node_as_block(exit_n);
   nir_instr *j = nir_block_last_instr(exit_b);
   if (!j || j->type != nir_instr_type_jump ||
       nir_instr_as_jump(j)->type != nir_jump_break)
      return false;
   nir_foreach_instr(instr, exit_b) {
      if (instr == j)
         continue;
      if (!agx_nir_rq_instr_is_pure(instr, var))
         return false;
   }

   /* Body sits either after `if (!proceed) break;` or inside `cont_list`. */
   nir_cf_node *body_first = NULL;
   if (cf_list_is_empty_blocks(cont_list)) {
      body_first = nir_cf_node_next(next);
   } else {
      for (nir_cf_node *after = nir_cf_node_next(next); after; after = nir_cf_node_next(after)) {
         if (after->type != nir_cf_node_block ||
             !exec_list_is_empty(&nir_cf_node_as_block(after)->instr_list))
            return false;
      }
      body_first = exec_node_data(nir_cf_node, exec_list_get_head(cont_list), node);
   }
   if (!body_first || body_first->type != nir_cf_node_block)
      return false;
   nir_cf_node *guard_n = nir_cf_node_next(body_first);
   if (!guard_n || guard_n->type != nir_cf_node_if)
      return false;

   struct exec_list *aabb_list = NULL;
   if (!rq_match_triangle_guard_if(nir_cf_node_as_block(body_first),
                                   nir_cf_node_as_if(guard_n), query, &aabb_list))
      return false;

   /* Early-continue form: `if (cand_type != TRIANGLE) continue; <rest>`.
    * Since !nir_loop_has_continue_construct(loop), continue jumps directly to
    * the loop header `blk`; verify every header phi stays unchanged on that
    * edge. Any CF nodes after `guard_n` execute only for triangle candidates. */
   nir_block *cont_blk = NULL;
   if (cf_list_is_single_continue(aabb_list, var, &cont_blk))
      return rq_header_phis_preserved_for_aabb(blk, cont_blk, NULL, cont_blk);

   if (!cf_list_is_empty_blocks(aabb_list))
      return false;

   /* Empty-else form: `if (cand_type == TRIANGLE) { ... }`. The merge block
    * immediately after `guard_n` may hold phis selecting between the triangle
    * and empty AABB arms; any further trailing blocks must be empty, and every
    * header phi must receive its own value back along the AABB arm. */
   nir_cf_node *after_guard = nir_cf_node_next(guard_n);
   if (!after_guard || after_guard->type != nir_cf_node_block)
      return false;
   nir_block *merge_blk = nir_cf_node_as_block(after_guard);
   nir_foreach_instr(instr, merge_blk) {
      if (instr->type != nir_instr_type_phi)
         return false;
   }
   for (nir_cf_node *after = nir_cf_node_next(after_guard); after; after = nir_cf_node_next(after)) {
      if (after->type != nir_cf_node_block ||
          !exec_list_is_empty(&nir_cf_node_as_block(after)->instr_list))
         return false;
   }

   nir_block *aabb_blk = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_tail(aabb_list), node));
   nir_block *latch_blk = nir_loop_last_block(loop);
   return rq_header_phis_preserved_for_aabb(blk, aabb_blk, merge_blk, latch_blk);
}
