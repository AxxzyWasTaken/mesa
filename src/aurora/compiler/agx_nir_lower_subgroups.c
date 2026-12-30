/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/list.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir_builder_opcodes.h"
#include "nir_constant_expressions.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "nir_opcodes.h"

/* XXX: cribbed from nak, move to common */
static nir_def *
nir_udiv_round_up(nir_builder *b, nir_def *n, nir_def *d)
{
   return nir_udiv(b, nir_iadd(b, n, nir_iadd_imm(b, d, -1)), d);
}

struct agx_subgroup_lower_options {
   bool optimize_ballot_count;
   bool g17p_clustered_float;
   bool native_shuffle_xor;
   bool m5_float_minmax;
   bool emulates_ufind_msb;
   /* Quad ops stay native, so a lane-function shuffle may become one
    * (lower_lane_function_shuffle). G18G lowers them before this pass. */
   bool native_quad;
   /* Under DenormFlushToZero(16), lower 16-bit float fadd/fmul reductions and
    * scans to shuffle + ALU so software FP16 FTZ flushes every step. */
   bool ftz16;
   /* Under RoundingModeRTZ(16), lower 16-bit fadd/fmul reductions and scans
    * through shuffle + ALU so software FP16 RTZ rounds every step. */
   bool rtz16;
   /* Under RoundingModeRTZ(32), lower 32-bit fadd/fmul reductions and scans
    * through shuffle + ALU so software FP32 RTZ rounds every step. */
   bool rtz32;
   /* Under DenormPreserve(32) on targets whose native FP32 reductions and
    * scans flush denormals (all pre-G18G chips), lower 32-bit fadd/fmul
    * reductions and scans through shuffle + ALU so
    * agx_nir_lower_denorm_preserve() preserves denormals at every step. */
   bool preserve32_arith;
   /* The divergence flags of the defs that lower() did not create are current,
    * and hold for every read_invocation (subgroup_uniformity_is_known). */
   bool divergence_known;
};

static nir_intrinsic_instr *
ballot_true_low_word(nir_scalar s)
{
   if (s.comp != 0 || nir_def_instr(s.def)->type != nir_instr_type_intrinsic)
      return NULL;

   nir_intrinsic_instr *ballot = nir_instr_as_intrinsic(nir_def_instr(s.def));
   if (ballot->intrinsic != nir_intrinsic_ballot ||
       !nir_src_is_const(ballot->src[0]) || !nir_src_as_bool(ballot->src[0]))
      return NULL;

   return ballot;
}

static nir_def *
active_rank_at_ballot(nir_builder *b, nir_intrinsic_instr *ballot)
{
   /* Reuse a rank already inserted immediately before this ballot. These
    * adjacent instructions observe the same execution mask as the ballot.
    */
   nir_instr *prev = nir_instr_prev(&ballot->instr);
   if (prev && prev->type == nir_instr_type_alu) {
      nir_alu_instr *convert = nir_instr_as_alu(prev);
      if (convert->op == nir_op_u2u32) {
         nir_instr *rank = nir_def_instr(convert->src[0].src.ssa);
         if (rank == nir_instr_prev(prev) &&
             rank->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(rank)->intrinsic ==
                nir_intrinsic_load_active_subgroup_invocation_agx)
            return &convert->def;
      }
   }

   /* A consumer in divergent control flow may have a narrower active mask. */
   b->cursor = nir_before_instr(&ballot->instr);
   return nir_u2u32(b, nir_load_active_subgroup_invocation_agx(b, 16));
}

static bool
is_subgroup_invocation_mod32(nir_scalar s)
{
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(b) && (nir_scalar_as_uint(b) & 31) == 31)
         s = a;
      else if (nir_scalar_is_const(a) && (nir_scalar_as_uint(a) & 31) == 31)
         s = b;
   }
   nir_instr *instr = nir_def_instr(s.def);
   return s.comp == 0 && instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_subgroup_invocation;
}

static bool
is_subgroup_lt_mask(nir_scalar s)
{
   if (!nir_scalar_is_alu(s))
      return false;

   /* Pattern 1 (nir_lower_subgroups): inot(ishl(-1, lane & 31)) */
   if (nir_scalar_alu_op(s) == nir_op_inot) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 0);
      if (nir_scalar_is_alu(sh) && nir_scalar_alu_op(sh) == nir_op_ishl) {
         nir_scalar base = nir_scalar_chase_alu_src(sh, 0);
         nir_scalar cnt = nir_scalar_chase_alu_src(sh, 1);
         if (nir_scalar_is_const(base) &&
             nir_scalar_as_uint(base) == UINT32_MAX &&
             is_subgroup_invocation_mod32(cnt))
            return true;
      }
   }

   /* Pattern 2 (nir_opt_algebraic): iadd(ishl(1, lane & 31), -1) */
   if (nir_scalar_alu_op(s) == nir_op_iadd) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1 - i);
         if (nir_scalar_is_const(c) && nir_scalar_as_uint(c) == UINT32_MAX &&
             nir_scalar_is_alu(sh) && nir_scalar_alu_op(sh) == nir_op_ishl) {
            nir_scalar base = nir_scalar_chase_alu_src(sh, 0);
            nir_scalar cnt = nir_scalar_chase_alu_src(sh, 1);
            if (nir_scalar_is_const(base) && nir_scalar_as_uint(base) == 1 &&
                is_subgroup_invocation_mod32(cnt))
               return true;
         }
      }
   }

   return false;
}

static bool
opt_compute_ballot_lt_mask_count(nir_builder *b, nir_instr *instr,
                                 UNUSED void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_bit_count || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;

   nir_scalar s = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand ||
       s.def->bit_size != 32)
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b_s = nir_scalar_chase_alu_src(s, 1);
   nir_intrinsic_instr *ballot = ballot_true_low_word(a);
   if (!ballot || !is_subgroup_lt_mask(b_s)) {
      ballot = ballot_true_low_word(b_s);
      if (!ballot || !is_subgroup_lt_mask(a))
         return false;
   }

   nir_def *active_id = active_rank_at_ballot(b, ballot);
   nir_def_rewrite_uses(&alu->def, active_id);
   nir_instr_remove(instr);
   return true;
}

static bool
opt_compute_ballot_bit_count(nir_builder *b, nir_intrinsic_instr *intr,
                             UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_ballot_bit_count_exclusive &&
       intr->intrinsic != nir_intrinsic_ballot_bit_count_inclusive)
      return false;

   if (intr->def.bit_size != 32)
      return false;

   nir_def *mask = intr->src[0].ssa;
   nir_intrinsic_instr *ballot =
      ballot_true_low_word(nir_scalar_resolved(mask, 0));
   if (!ballot)
      return false;

   for (unsigned i = 1; i < mask->num_components; ++i) {
      nir_scalar c = nir_scalar_resolved(mask, i);
      if (c.def == &ballot->def && c.comp != 0)
         continue;
      if (!nir_scalar_is_const(c) || nir_scalar_as_uint(c) != 0)
         return false;
   }

   nir_def *active_id = active_rank_at_ballot(b, ballot);
   if (intr->intrinsic == nir_intrinsic_ballot_bit_count_inclusive) {
      /* active_rank_at_ballot() moves the cursor only when it inserts a new
       * rank, so put the +1 in front of the count it replaces.
       */
      b->cursor = nir_before_instr(&intr->instr);
      active_id = nir_iadd_imm(b, active_id, 1);
   }

   nir_def_rewrite_uses(&intr->def, active_id);
   nir_instr_remove(&intr->instr);
   return true;
}

/* AGX3B (G17P) and AGX3C (M5) shuffle a 32-bit value across the subgroup by a
 * constant lane XOR or up/down shift in one instruction (simd_shuffle_{xor,up,down}
 * with an immediate 1..31), where the general shuffle is four broadcasts and
 * three selects. The mask/delta is usually a constant only once loops are
 * unrolled, so such shuffles are kept through the early lowering and
 * agx_nir_lower_dynamic_shuffle_xor() lowers the ones that are left with any
 * other operand.
 */
static bool
is_native_relative_shuffle(const nir_intrinsic_instr *intr)
{
   if (intr->def.num_components != 1)
      return false;
   if (intr->intrinsic == nir_intrinsic_shuffle_xor)
      return intr->def.bit_size == 32 || intr->def.bit_size == 16;
   return (intr->intrinsic == nir_intrinsic_shuffle_up ||
           intr->intrinsic == nir_intrinsic_shuffle_down) &&
          intr->def.bit_size == 32;
}

static bool
has_native_relative_shuffle_delta(const nir_intrinsic_instr *intr)
{
   return nir_src_is_const(intr->src[1]) &&
          nir_src_as_uint(intr->src[1]) >= 1 &&
          nir_src_as_uint(intr->src[1]) <= 31;
}

/* Value of an integer scalar in invocation `lane`, when it is a function of
 * the subgroup invocation index and constants alone. */
static bool
eval_for_lane(nir_scalar s, unsigned lane, uint64_t *out, unsigned *budget)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      *out = nir_scalar_as_uint(s);
      return true;
   }

   if (!(*budget)-- || s.def->bit_size > 32)
      return false;

   if (nir_scalar_is_intrinsic(s) &&
       nir_scalar_intrinsic_op(s) == nir_intrinsic_load_subgroup_invocation) {
      *out = lane;
      return true;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   const nir_op_info *info = &nir_op_infos[op];
   if (info->output_size ||
       nir_alu_type_get_base_type(info->output_type) == nir_type_float)
      return false;

   nir_const_value values[NIR_ALU_MAX_INPUTS] = {0};
   nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
   unsigned bit_size = nir_alu_type_get_type_size(info->output_type)
                          ? 0 : s.def->bit_size;
   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (nir_alu_type_get_base_type(info->input_types[i]) == nir_type_float)
         return false;

      nir_scalar src = nir_scalar_chase_alu_src(s, i);
      uint64_t v;
      if (!eval_for_lane(src, lane, &v, budget))
         return false;

      if (!bit_size && !nir_alu_type_get_type_size(info->input_types[i]))
         bit_size = src.def->bit_size;
      values[i] = nir_const_value_for_raw_uint(v, src.def->bit_size);
      srcs[i] = &values[i];
   }

   nir_const_value dest = {0};
   nir_eval_const_opcode(op, &dest, NULL, 1, bit_size ? bit_size : 32, srcs, 0);
   *out = nir_const_value_as_uint(dest, s.def->bit_size);
   return true;
}

static bool
block_is_inside_loop(nir_block *block, nir_loop *loop)
{
   for (nir_cf_node *n = &block->cf_node; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

/* A ballot, vote, read_first or uniform-index read_invocation result is the
 * same in every invocation that executed it together. Invocations reaching
 * `use` executed `instr` together unless a loop around `instr` does not also
 * contain `use`: a waterfall loop (such as nir_lower_subgroups'
 * subgroup_partition_nv lowering) runs it once per subset, and each subset
 * leaves the loop with its own value.
 */
static bool
same_execution_at_use(const nir_instr *instr, nir_block *use)
{
   for (nir_cf_node *n = instr->block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop &&
          !block_is_inside_loop(use, nir_cf_node_as_loop(n)))
         return false;
   }
   return true;
}

static bool
scalar_is_const_u32(nir_scalar s, uint32_t expected)
{
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_const(s) && s.def->bit_size == 32 &&
          nir_scalar_as_uint(s) == expected;
}

static bool
extract_cmp_zero_val(nir_scalar cond, bool expect_ne, nir_scalar *out_val,
                     unsigned depth)
{
   if (depth == 0)
      return false;

   cond = nir_scalar_chase_movs(cond);
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_inot) {
      return extract_cmp_zero_val(nir_scalar_chase_alu_src(cond, 0), !expect_ne,
                                  out_val, depth - 1);
   }

   if (op != (expect_ne ? nir_op_ine : nir_op_ieq))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (s0.def->bit_size != 32 || s1.def->bit_size != 32)
      return false;

   if (scalar_is_const_u32(s1, 0)) {
      *out_val = s0;
      return true;
   }
   if (scalar_is_const_u32(s0, 0)) {
      *out_val = s1;
      return true;
   }
   return false;
}

static bool
is_cmp_zero_of(nir_scalar cond, nir_scalar val, bool expect_ne)
{
   nir_scalar cmp_val;
   if (!extract_cmp_zero_val(cond, expect_ne, &cmp_val, 4))
      return false;
   return nir_scalar_equal(cmp_val, nir_scalar_chase_movs(val));
}

static bool
cf_node_in_list(const nir_cf_node *target, const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, n, node, list) {
      if (n == target)
         return true;
   }
   return false;
}

static bool
scalar_proven_nonzero_at_block(nir_scalar val, nir_block *blk)
{
   val = nir_scalar_chase_movs(val);
   if (val.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(val))
      return nir_scalar_as_uint(val) != 0;

   for (nir_cf_node *cur = &blk->cf_node; cur && cur->parent; cur = cur->parent) {
      if (cur->parent->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(cur->parent);
      bool in_then = cf_node_in_list(cur, &nif->then_list);
      if (is_cmp_zero_of(nir_get_scalar(nif->condition.ssa, 0), val, in_then))
         return true;
   }
   return false;
}

static bool
cf_list_is_single_empty_block(const struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head_const(list), node);
   if (n->type != nir_cf_node_block)
      return false;
   return exec_list_is_empty(&nir_cf_node_as_block(n)->instr_list);
}

static bool
cf_list_is_single_break_block(const struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head_const(list), node);
   if (n->type != nir_cf_node_block)
      return false;
   nir_block *b = nir_cf_node_as_block(n);
   if (!exec_list_is_singular(&b->instr_list))
      return false;
   nir_instr *first = nir_block_first_instr(b);
   return first->type == nir_instr_type_jump &&
          nir_instr_as_jump(first)->type == nir_jump_break;
}

static void
scan_loop_jumps(struct exec_list *cf_list, unsigned *nr_breaks,
                nir_if **break_if, bool *break_in_then, bool *has_continue)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *b = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, b) {
            if (instr->type != nir_instr_type_jump)
               continue;
            nir_jump_type jt = nir_instr_as_jump(instr)->type;
            if (jt == nir_jump_continue) {
               *has_continue = true;
            } else if (jt == nir_jump_break) {
               (*nr_breaks)++;
               if (b->cf_node.parent &&
                   b->cf_node.parent->type == nir_cf_node_if) {
                  nir_if *pif = nir_cf_node_as_if(b->cf_node.parent);
                  *break_if = pif;
                  *break_in_then = cf_node_in_list(&b->cf_node, &pif->then_list);
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         scan_loop_jumps(&nif->then_list, nr_breaks, break_if, break_in_then,
                         has_continue);
         scan_loop_jumps(&nif->else_list, nr_breaks, break_if, break_in_then,
                         has_continue);
         break;
      }
      case nir_cf_node_loop:
         /* Jumps inside an inner loop belong to that inner loop. */
         break;
      default:
         break;
      }
   }
}

static bool
match_loop_single_zero_exit(nir_loop *loop, nir_block **out_pre,
                            nir_block **out_latch, nir_scalar *out_exit_mask)
{
   if (nir_loop_has_continue_construct(loop))
      return false;

   nir_block *header = nir_loop_first_block(loop);
   if (util_dynarray_num_elements(&header->predecessors, nir_block *) != 2)
      return false;

   nir_block *pre = NULL, *latch = NULL;
   util_dynarray_foreach(&header->predecessors, nir_block *, pred_ptr) {
      nir_block *pred = *pred_ptr;
      if (block_is_inside_loop(pred, loop)) {
         if (latch)
            return false;
         latch = pred;
      } else {
         if (pre)
            return false;
         pre = pred;
      }
   }
   if (!pre || !latch || !exec_list_is_empty(&latch->instr_list))
      return false;

   unsigned nr_breaks = 0;
   nir_if *break_if = NULL;
   bool break_in_then = false;
   bool has_continue = false;
   scan_loop_jumps(&loop->body, &nr_breaks, &break_if, &break_in_then,
                   &has_continue);
   if (has_continue || nr_breaks != 1 || !break_if)
      return false;
   if (break_if->cf_node.parent != &loop->cf_node)
      return false;
   if (nir_cf_node_next(&break_if->cf_node) != &latch->cf_node)
      return false;

   const struct exec_list *break_list =
      break_in_then ? &break_if->then_list : &break_if->else_list;
   const struct exec_list *cont_list =
      break_in_then ? &break_if->else_list : &break_if->then_list;
   if (!cf_list_is_single_break_block(break_list) ||
       !cf_list_is_single_empty_block(cont_list))
      return false;

   /* If break is in then, condition must be (exit_mask == 0); else (exit_mask != 0). */
   if (!extract_cmp_zero_val(nir_get_scalar(break_if->condition.ssa, 0),
                             !break_in_then, out_exit_mask, 4))
      return false;

   *out_pre = pre;
   *out_latch = latch;
   return true;
}

static bool
match_lowbit_one_hot(nir_scalar s, nir_scalar *out_mask)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand ||
       s.def->bit_size != 32)
      return false;

   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   for (unsigned flip = 0; flip < 2; ++flip) {
      nir_scalar m = flip ? b : a;
      nir_scalar neg = flip ? a : b;
      if (nir_scalar_is_alu(neg) && nir_scalar_alu_op(neg) == nir_op_ineg &&
          nir_scalar_equal(nir_scalar_chase_movs(nir_scalar_chase_alu_src(neg, 0)), m)) {
         *out_mask = m;
         return true;
      }
   }
   return false;
}

static bool
match_lowest_bit_index(nir_scalar idx, nir_def *mask_phi, nir_block *header)
{
   idx = nir_scalar_chase_movs(idx);
   if (idx.def->bit_size != 32 || !nir_scalar_is_alu(idx) ||
       nir_def_instr(idx.def)->block != header)
      return false;

   nir_scalar m_scalar = nir_get_scalar(mask_phi, 0);
   nir_op op = nir_scalar_alu_op(idx);
   if (op == nir_op_find_lsb) {
      return nir_scalar_equal(
         nir_scalar_chase_movs(nir_scalar_chase_alu_src(idx, 0)), m_scalar);
   }
   if (op == nir_op_ufind_msb) {
      nir_scalar lb = nir_scalar_chase_movs(nir_scalar_chase_alu_src(idx, 0));
      nir_scalar m;
      return nir_def_instr(lb.def)->block == header &&
             match_lowbit_one_hot(lb, &m) && nir_scalar_equal(m, m_scalar);
   }
   return false;
}

static bool
block_is_inside_if_arm(nir_block *blk, nir_if *nif, bool in_then)
{
   const struct exec_list *arm = in_then ? &nif->then_list : &nif->else_list;
   for (nir_cf_node *cur = &blk->cf_node; cur && cur->parent; cur = cur->parent) {
      if (cur->parent == &nif->cf_node)
         return cf_node_in_list(cur, arm);
   }
   return false;
}

static bool
is_zero_or_mask(nir_scalar s, nir_def *mask_phi, nir_if *eq_if, bool in_then,
                unsigned *budget)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return false;
   if (s.def == mask_phi && s.comp == 0)
      return true;
   if (nir_scalar_is_const(s) && nir_scalar_as_uint(s) == 0)
      return true;
   if (!(*budget)--)
      return false;

   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel) {
      return is_zero_or_mask(nir_scalar_chase_alu_src(s, 1), mask_phi, eq_if,
                             in_then, budget) &&
             is_zero_or_mask(nir_scalar_chase_alu_src(s, 2), mask_phi, eq_if,
                             in_then, budget);
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_phi) {
      if (!block_is_inside_if_arm(instr->block, eq_if, in_then))
         return false;
      /* Reject loop header phis inside the arm. */
      if (instr->block->cf_node.parent &&
          instr->block->cf_node.parent->type == nir_cf_node_loop &&
          instr->block ==
             nir_loop_first_block(nir_cf_node_as_loop(instr->block->cf_node.parent)))
         return false;

      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(src, phi) {
         if (!is_zero_or_mask(nir_get_scalar(src->src.ssa, s.comp), mask_phi,
                              eq_if, in_then, budget))
            return false;
      }
      return true;
   }

   return false;
}

static bool
scalar_is_bit_pos(nir_scalar s, nir_scalar idx, nir_scalar bcast)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_equal(s, bcast) || nir_scalar_equal(s, idx))
      return true;
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (scalar_is_const_u32(b, 31) &&
          (nir_scalar_equal(a, bcast) || nir_scalar_equal(a, idx)))
         return true;
      if (scalar_is_const_u32(a, 31) &&
          (nir_scalar_equal(b, bcast) || nir_scalar_equal(b, idx)))
         return true;
   }
   return false;
}

static bool
match_bit_clear(nir_scalar cleared, nir_scalar idx, nir_scalar bcast,
                nir_def *mask_phi, nir_if *eq_if, bool in_then,
                nir_def **out_m_or_0, bool *out_needs_rewrite)
{
   cleared = nir_scalar_chase_movs(cleared);
   if (!nir_scalar_is_alu(cleared) || nir_scalar_alu_op(cleared) != nir_op_iand ||
       cleared.def->bit_size != 32 || cleared.def->num_components != 1)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cleared, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cleared, 1));

   for (unsigned flip = 0; flip < 2; ++flip) {
      nir_scalar val = flip ? s1 : s0;
      nir_scalar mask = flip ? s0 : s1;
      unsigned budget = 32;
      if (!is_zero_or_mask(val, mask_phi, eq_if, in_then, &budget))
         continue;

      /* Pattern A: val & ~(1 << (bit_pos & 31)) */
      if (nir_scalar_is_alu(mask) && nir_scalar_alu_op(mask) == nir_op_inot) {
         nir_scalar inner =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(mask, 0));
         if (nir_scalar_is_alu(inner) &&
             nir_scalar_alu_op(inner) == nir_op_ishl &&
             scalar_is_const_u32(nir_scalar_chase_alu_src(inner, 0), 1) &&
             scalar_is_bit_pos(nir_scalar_chase_alu_src(inner, 1), idx, bcast)) {
            if (val.def->num_components == 1) {
               *out_m_or_0 = val.def;
               *out_needs_rewrite = true;
               return true;
            }
         }
      }

      /* Pattern B: val & (val - 1) */
      if (nir_scalar_is_alu(mask) && nir_scalar_alu_op(mask) == nir_op_iadd) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(mask, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(mask, 1));
         if ((nir_scalar_equal(a, val) && scalar_is_const_u32(b, 0xffffffffu)) ||
             (nir_scalar_equal(b, val) && scalar_is_const_u32(a, 0xffffffffu))) {
            *out_m_or_0 = val.def;
            *out_needs_rewrite = false;
            return true;
         }
      }
   }

   return false;
}

static bool
try_opt_ballot_bit_walk_loop(nir_loop *loop)
{
   nir_block *pre = NULL, *latch = NULL;
   nir_scalar exit_mask;
   if (!match_loop_single_zero_exit(loop, &pre, &latch, &exit_mask))
      return false;

   nir_block *header = nir_loop_first_block(loop);
   nir_cf_node *after_hdr = nir_cf_node_next(&header->cf_node);
   if (!after_hdr || after_hdr->type != nir_cf_node_if)
      return false;
   nir_if *eq_if = nir_cf_node_as_if(after_hdr);
   nir_cf_node *after_eq = nir_cf_node_next(&eq_if->cf_node);
   if (!after_eq || after_eq->type != nir_cf_node_block)
      return false;
   nir_block *merge_blk = nir_cf_node_as_block(after_eq);

   /* Find a read_first_invocation in the loop header matching the common-mask
    * ballot bit-walk recurrence. */
   bool progress = false;
   nir_foreach_instr_safe(instr, header) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *rfi = nir_instr_as_intrinsic(instr);
      if (rfi->intrinsic != nir_intrinsic_read_first_invocation ||
          rfi->def.bit_size != 32 || rfi->def.num_components != 1)
         continue;

      nir_scalar idx = nir_scalar_chase_movs(nir_get_scalar(rfi->src[0].ssa, 0));
      if (idx.def->num_components != 1)
         continue;
      nir_scalar bcast = nir_get_scalar(&rfi->def, 0);

      /* Check eq_if condition: ieq(bcast, idx) with empty else, or
       * ine(bcast, idx) with empty then. */
      nir_scalar cond = nir_scalar_chase_movs(nir_get_scalar(eq_if->condition.ssa, 0));
      if (!nir_scalar_is_alu(cond))
         continue;
      nir_op cop = nir_scalar_alu_op(cond);
      if (cop != nir_op_ieq && cop != nir_op_ine)
         continue;
      nir_scalar c0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar c1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (!((nir_scalar_equal(c0, bcast) && nir_scalar_equal(c1, idx)) ||
            (nir_scalar_equal(c0, idx) && nir_scalar_equal(c1, bcast))))
         continue;

      const bool match_in_then = (cop == nir_op_ieq);
      const struct exec_list *empty_arm =
         match_in_then ? &eq_if->else_list : &eq_if->then_list;
      if (!cf_list_is_single_empty_block(empty_arm))
         continue;
      nir_block *empty_blk = match_in_then ? nir_if_first_else_block(eq_if)
                                           : nir_if_first_then_block(eq_if);
      nir_block *match_last_blk = match_in_then ? nir_if_last_then_block(eq_if)
                                                : nir_if_last_else_block(eq_if);

      /* Locate the header mask phi feeding idx = find_lsb(M) or
       * ufind_msb(M & -M). */
      nir_phi_instr *mask_phi = NULL;
      nir_foreach_phi(phi, header) {
         if (phi->def.bit_size == 32 && phi->def.num_components == 1 &&
             match_lowest_bit_index(idx, &phi->def, header)) {
            mask_phi = phi;
            break;
         }
      }
      if (!mask_phi)
         continue;

      /* Extract initial and latch values of mask_phi. */
      nir_def *m_init_def = NULL, *m_next_def = NULL;
      nir_foreach_phi_src(src, mask_phi) {
         if (src->pred == pre)
            m_init_def = src->src.ssa;
         else if (src->pred == latch)
            m_next_def = src->src.ssa;
      }
      if (!m_init_def || !m_next_def)
         continue;

      /* Every zero result must exit before reaching the latch. */
      nir_scalar m_next = nir_scalar_chase_movs(nir_get_scalar(m_next_def, 0));
      if (!nir_scalar_equal(m_next, exit_mask))
         continue;

      /* Initial mask must come from a single dominated ballot that does not
       * escape a partition/waterfall loop, and be guarded nonzero on entry. */
      nir_scalar m_init = nir_scalar_chase_movs(nir_get_scalar(m_init_def, 0));
      if (!nir_scalar_is_intrinsic(m_init) ||
          nir_scalar_intrinsic_op(m_init) != nir_intrinsic_ballot ||
          m_init.def->bit_size != 32)
         continue;
      nir_instr *bal_instr = nir_def_instr(m_init.def);
      if (!nir_block_dominates(bal_instr->block, pre) ||
          !same_execution_at_use(bal_instr, pre))
         continue;
      if (!scalar_proven_nonzero_at_block(nir_get_scalar(m_init_def, 0), pre) &&
          !scalar_proven_nonzero_at_block(m_init, pre))
         continue;

      /* m_next must be a merge phi in merge_blk combining M (from empty_blk)
       * and M_cleared (from match_last_blk). */
      nir_instr *m_next_instr = nir_def_instr(m_next.def);
      if (m_next_instr->type != nir_instr_type_phi ||
          m_next_instr->block != merge_blk)
         continue;
      nir_phi_instr *next_phi = nir_instr_as_phi(m_next_instr);
      nir_def *from_empty = NULL, *from_match = NULL;
      unsigned nr_srcs = 0;
      nir_foreach_phi_src(src, next_phi) {
         nr_srcs++;
         if (src->pred == empty_blk)
            from_empty = src->src.ssa;
         else if (src->pred == match_last_blk)
            from_match = src->src.ssa;
      }
      if (nr_srcs != 2 || !from_empty || !from_match)
         continue;
      if (!nir_scalar_equal(nir_scalar_chase_movs(nir_get_scalar(from_empty, m_next.comp)),
                            nir_get_scalar(&mask_phi->def, 0)))
         continue;

      nir_scalar cleared =
         nir_scalar_chase_movs(nir_get_scalar(from_match, m_next.comp));
      nir_def *m_or_0 = NULL;
      bool needs_rewrite = false;
      if (!match_bit_clear(cleared, idx, bcast, &mask_phi->def, eq_if,
                           match_in_then, &m_or_0, &needs_rewrite))
         continue;

      /* Proven: every active lane at the loop header holds the exact same
       * nonzero mask M and therefore the same lowest-bit index idx. Replace
       * read_first_invocation(idx) with idx, fold the equality guard condition
       * directly, and simplify the bit-clear to M_or_0 & (M_or_0 - 1) without
       * extending M & -M across the body. */
      nir_def_rewrite_uses(&rfi->def, idx.def);
      {
         nir_builder b_cond =
            nir_builder_at(nir_before_instr(nir_def_instr(cond.def)));
         nir_src_rewrite(&eq_if->condition,
                         nir_imm_bool(&b_cond, match_in_then));
      }
      if (needs_rewrite) {
         nir_builder b = nir_builder_at(nir_before_instr(nir_def_instr(cleared.def)));
         nir_def *next_val = nir_iand(&b, m_or_0, nir_iadd_imm(&b, m_or_0, -1));
         nir_def_rewrite_uses(cleared.def, next_val);
      }
      nir_instr_remove(&rfi->instr);
      progress = true;
      break;
   }

   return progress;
}

static bool
opt_ballot_bit_walk_cf_list(struct exec_list *cf_list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= opt_ballot_bit_walk_cf_list(&nif->then_list);
         progress |= opt_ballot_bit_walk_cf_list(&nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= opt_ballot_bit_walk_cf_list(&loop->body);
         progress |= try_opt_ballot_bit_walk_loop(loop);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

static bool
ballot_cf_list_has_loop(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (ballot_cf_list_has_loop(&nif->then_list) ||
             ballot_cf_list_has_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
opt_compute_ballot_bit_walk_election(nir_shader *s)
{
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      if (!ballot_cf_list_has_loop(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }
      nir_metadata_require(impl, nir_metadata_dominance);
      bool impl_progress = opt_ballot_bit_walk_cf_list(&impl->body);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* Whether a scalar is the same in every invocation of the subgroup that
 * reaches `use`, from the operations that compute it. Conservative, for
 * shaders whose divergence is not known (subgroup_uniformity_is_known). */
static bool
is_subgroup_uniform(nir_scalar s, nir_block *use, unsigned *budget)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return true;

   if (!(*budget)--)
      return false;

   if (nir_scalar_is_intrinsic(s)) {
      switch (nir_scalar_intrinsic_op(s)) {
      case nir_intrinsic_read_invocation:
         /* Uniform only when every lane reads the same invocation. */
         return same_execution_at_use(nir_def_instr(s.def), use) &&
                is_subgroup_uniform(
                   nir_get_scalar(nir_def_as_intrinsic(s.def)->src[1].ssa, 0),
                   use, budget);
      case nir_intrinsic_ballot:
      case nir_intrinsic_read_first_invocation:
      case nir_intrinsic_vote_any:
      case nir_intrinsic_vote_all:
         return same_execution_at_use(nir_def_instr(s.def), use);
      default:
         return false;
      }
   }

   if (!nir_scalar_is_alu(s) || nir_op_infos[nir_scalar_alu_op(s)].output_size)
      return false;

   for (unsigned i = 0; i < nir_op_infos[nir_scalar_alu_op(s)].num_inputs; ++i) {
      if (!is_subgroup_uniform(nir_scalar_chase_alu_src(s, i), use, budget))
         return false;
   }

   return true;
}

/* Emit a within-quad XOR swap for immediate mask k in 0..3. */
static nir_def *
emit_quad_xor_imm(nir_builder *b, nir_def *data, unsigned k)
{
   switch (k) {
   case 0: return data;
   case 1: return nir_quad_swap_horizontal(b, data);
   case 2: return nir_quad_swap_vertical(b, data);
   default: return nir_quad_swap_diagonal(b, data);
   }
}

/* Emit a constant-delta rotate of a scalar 16- or 32-bit value within a
 * power-of-two cluster c in {2, 4, 8, 16, 32} (0 < d < c). Returns NULL if
 * the target lacks the native shuffle instructions for this shape. */
static nir_def *
emit_const_rotate_scalar(nir_builder *b, nir_def *val, unsigned cluster,
                         unsigned delta,
                         const struct agx_subgroup_lower_options *agx_options)
{
   assert(delta > 0 && delta < cluster);
   if (cluster == 2)
      return nir_quad_swap_horizontal(b, val);

   if (cluster == 4) {
      if (delta == 2)
         return nir_quad_swap_vertical(b, val);
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *even = nir_ieq_imm(b, nir_iand_imm(b, lane, 1), 0);
      nir_def *h = nir_quad_swap_horizontal(b, val);
      nir_def *d = nir_quad_swap_diagonal(b, val);
      return nir_bcsel(b, even, delta == 1 ? h : d, delta == 1 ? d : h);
   }

   if (!agx_options->native_shuffle_xor)
      return NULL;

   if (delta == cluster / 2)
      return nir_shuffle_xor(b, val, nir_imm_int(b, delta));

   /* Native simd_shuffle_up/down operate on 32-bit values; widen 16-bit
    * values through 32-bit rather than falling back to 4 simdbcast ops. */
   nir_def *v32 = val->bit_size == 16 ? nir_u2u32(b, val) : val;
   nir_def *lo = nir_shuffle_down(b, v32, nir_imm_int(b, delta));
   nir_def *hi = nir_shuffle_up(b, v32, nir_imm_int(b, cluster - delta));
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *pos = cluster == 32 ? lane : nir_iand_imm(b, lane, cluster - 1);
   nir_def *res = nir_bcsel(b, nir_ult_imm(b, pos, cluster - delta), lo, hi);
   return val->bit_size == 16 ? nir_u2u16(b, res) : res;
}

/* A shuffle whose index is a fixed function of the invocation: a quad swap,
 * quad broadcast, 2-XOR within-quad permutation, constant lane broadcast, or
 * native XOR/rotate shuffle.
 */
static nir_def *
lower_lane_function_shuffle(nir_builder *b, nir_def *data, nir_def *target,
                            const struct agx_subgroup_lower_options *agx_options)
{
   if ((data->bit_size != 32 && data->bit_size != 16) ||
       data->num_components != 1 || target->bit_size != 32)
      return NULL;

   uint32_t t[32];
   for (unsigned l = 0; l < 32; ++l) {
      uint64_t v;
      unsigned budget = 256;
      if (!eval_for_lane(nir_get_scalar(target, 0), l, &v, &budget))
         return NULL;
      t[l] = v;
   }

   /* Constant lane across the whole subgroup: one immediate read_invocation. */
   if (t[0] < 32) {
      bool all_same = true;
      for (unsigned l = 1; l < 32; ++l)
         all_same &= (t[l] == t[0]);
      if (all_same)
         return nir_read_invocation(b, data, nir_imm_int(b, t[0]));
   }

   /* Single quad swap (k = 0..3) or quad broadcast. */
   for (unsigned k = 0; k < 4; ++k) {
      bool swap = true, broadcast = true;
      for (unsigned l = 0; l < 32; ++l) {
         swap &= t[l] == (l ^ k);
         broadcast &= t[l] == ((l & ~3u) | k);
      }

      if (swap)
         return emit_quad_xor_imm(b, data, k);

      if (broadcast)
         return nir_quad_broadcast(b, data, nir_imm_int(b, k));
   }

   /* Cross-quad XOR (k = 4..31), e.g. (l + 16) & 31 -> shuffle_xor(16). */
   if (agx_options->native_shuffle_xor && t[0] >= 4 && t[0] <= 31) {
      const uint32_t k = t[0];
      bool xor_match = true;
      for (unsigned l = 1; l < 32; ++l)
         xor_match &= (t[l] == (l ^ k));
      if (xor_match)
         return nir_shuffle_xor(b, data, nir_imm_int(b, k));
   }

   /* Periodic within-quad permutation using at most 2 distinct XOR masks
    * (e.g. quad rotate [1,2,3,0]/[3,0,1,2], even/odd broadcast [0,0,2,2]):
    * at most two quad swaps and one select, zero simdbcast. */
   bool same_quad_periodic = true;
   uint32_t qperm[4] = {t[0] & 3u, t[1] & 3u, t[2] & 3u, t[3] & 3u};
   for (unsigned l = 0; l < 32; ++l) {
      if (t[l] != ((l & ~3u) | qperm[l & 3u])) {
         same_quad_periodic = false;
         break;
      }
   }
   if (same_quad_periodic) {
      unsigned k0 = qperm[0] ^ 0u;
      unsigned k1 = k0;
      unsigned m0 = 0;
      bool at_most_two = true;
      for (unsigned j = 0; j < 4; ++j) {
         unsigned kj = qperm[j] ^ j;
         if (kj == k0) {
            m0 |= 1u << j;
         } else if (k1 == k0 || kj == k1) {
            k1 = kj;
         } else {
            at_most_two = false;
            break;
         }
      }
      if (at_most_two && k1 != k0) {
         nir_def *lane = nir_load_subgroup_invocation(b);
         nir_def *use_k0;
         if (m0 == 0x5u)
            use_k0 = nir_ieq_imm(b, nir_iand_imm(b, lane, 1), 0);
         else if (m0 == 0xau)
            use_k0 = nir_ine_imm(b, nir_iand_imm(b, lane, 1), 0);
         else if (m0 == 0x3u)
            use_k0 = nir_ieq_imm(b, nir_iand_imm(b, lane, 2), 0);
         else if (m0 == 0xcu)
            use_k0 = nir_ine_imm(b, nir_iand_imm(b, lane, 2), 0);
         else
            use_k0 = nir_ine_imm(
               b,
               nir_iand_imm(b,
                            nir_ushr(b, nir_imm_int(b, m0),
                                     nir_iand_imm(b, lane, 3)),
                            1),
               0);
         return nir_bcsel(b, use_k0, emit_quad_xor_imm(b, data, k0),
                          emit_quad_xor_imm(b, data, k1));
      }
   }

   /* Wrapped constant shift within a cluster of 8, 16, or 32 lanes
    * (e.g. (lane + d) & 31): shuffle_down + shuffle_up + bcsel. */
   if (agx_options->native_shuffle_xor) {
      for (unsigned cluster = 8; cluster <= 32; cluster <<= 1) {
         const uint32_t d = t[0];
         if (d == 0 || d >= cluster)
            continue;
         bool rot_match = true;
         for (unsigned l = 0; l < 32; ++l) {
            uint32_t expected = (l & ~(cluster - 1)) | ((l + d) & (cluster - 1));
            if (t[l] != expected) {
               rot_match = false;
               break;
            }
         }
         if (rot_match) {
            nir_def *r = emit_const_rotate_scalar(b, data, cluster, d, agx_options);
            if (r)
               return r;
         }
      }
   }

   /* Note: do NOT lower non-subgroup-uniform (e.g. quad-uniform) lane targets
    * to nir_read_invocation(). NIR divergence analysis marks read_invocation
    * subgroup-uniform and AGX lowers it to simdbcast, which requires a
    * subgroup-uniform lane index. */
   return NULL;
}

/* On AGX3B (emulates_ufind_msb == true), compute ctz(ballot(true)) as
 * bit_count(~mask & (mask - 1)). Since the calling lane is active, mask != 0
 * and ~mask & (mask - 1) has exactly k trailing ones where k is the lowest
 * active lane index. agx_optimizer_bitop folds ~mask & (mask - 1) into one
 * bitop, taking 1 ballot + 3 ALU ops and sharing any live ballot(true) in the
 * same convergent block via CSE. */
static nir_def *
lower_agx3b_first_active_lane(nir_builder *b)
{
   nir_def *active_mask = nir_ballot(b, 1, 32, nir_imm_true(b));
   nir_def *trailing =
      nir_iand(b, nir_inot(b, active_mask), nir_iadd_imm(b, active_mask, -1));
   return nir_bit_count(b, trailing);
}

/* A shuffle that one subgroup operation implements: a native XOR shuffle, a
 * quad operation for an index that is a fixed function of the lane, or one
 * read_invocation for a subgroup-uniform index. NULL otherwise; nothing is
 * emitted then.
 */
static nir_def *
lower_shuffle_one_op(nir_builder *b, nir_def *val, nir_def *target,
                     nir_block *use,
                     const struct agx_subgroup_lower_options *agx_options)
{
   if (agx_options->native_shuffle_xor && val->num_components == 1 &&
       (val->bit_size == 32 || val->bit_size == 16)) {
      nir_scalar s = nir_scalar_resolved(target, 0);
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_ixor) {
         for (unsigned c = 0; c < 2; ++c) {
            nir_scalar k = nir_scalar_chase_alu_src(s, c);
            nir_scalar lane = nir_scalar_chase_alu_src(s, 1 - c);
            if (nir_scalar_is_const(k)) {
               const uint64_t mask = nir_scalar_as_uint(k);
               if (mask >= 1 && mask <= 31 &&
                   nir_def_instr(lane.def)->type ==
                      nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(nir_def_instr(lane.def))
                         ->intrinsic ==
                      nir_intrinsic_load_subgroup_invocation) {
                  return nir_shuffle_xor(b, val,
                                         nir_imm_int(b, (uint32_t)mask));
               }
            }
         }
      }
   }

   nir_def *quad = agx_options->native_quad
                      ? lower_lane_function_shuffle(b, val, target, agx_options)
                      : NULL;
   if (quad)
      return quad;

   /* A subgroup-uniform index reads one invocation for every lane. Defs made
    * by lower() start out divergent, so an index computed from one is only
    * recognized by is_subgroup_uniform(). */
   unsigned budget = 64;
   if ((agx_options->divergence_known &&
        !nir_def_is_divergent_at_use_block(target, use)) ||
       is_subgroup_uniform(nir_get_scalar(target, 0), use, &budget)) {
      nir_def *read = nir_read_invocation(b, val, target);
      read->divergent = false;
      return read;
   }

   return NULL;
}

/* Single-source dispatch for AGX's custom subgroup lowerings.
 * When `b == NULL`, reports whether `lower()` would rewrite `intr` as a
 * required legalization (excluding the optional popcount(ballot(true))
 * peephole, which leaves a legal native 1x32 ballot if unlowered).
 */
static bool
lower_custom_subgroup_intrinsic(
   nir_builder *b, nir_intrinsic_instr *intr,
   const struct agx_subgroup_lower_options *agx_options)
{
   if (b)
      b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_quad_vote_any: {
      if (!b)
         return true;
      nir_def *ballot = nir_quad_ballot_agx(b, 16, intr->src[0].ssa);
      nir_def_rewrite_uses(&intr->def, nir_ine_imm(b, ballot, 0));
      return true;
   }

   case nir_intrinsic_quad_vote_all: {
      if (!b)
         return true;
      nir_def *ballot =
         nir_quad_ballot_agx(b, 16, nir_inot(b, intr->src[0].ssa));
      nir_def_rewrite_uses(&intr->def, nir_ieq_imm(b, ballot, 0));
      return true;
   }

   case nir_intrinsic_elect: {
      if (!b)
         return true;
      nir_def *active_id = nir_load_active_subgroup_invocation_agx(b, 16);
      nir_def_rewrite_uses(&intr->def, nir_ieq_imm(b, active_id, 0));
      return true;
   }

   case nir_intrinsic_first_invocation: {
      if (!b)
         return true;
      nir_def *lane;
      if (agx_options->emulates_ufind_msb) {
         lane = lower_agx3b_first_active_lane(b);
      } else {
         nir_def *active_id = nir_load_active_subgroup_invocation_agx(b, 16);
         nir_def *is_first = nir_ieq_imm(b, active_id, 0);
         nir_def *first_bit = nir_ballot(b, 1, 32, is_first);
         lane = nir_ufind_msb(b, first_bit);
      }
      nir_def_rewrite_uses(&intr->def, lane);
      return true;
   }

   case nir_intrinsic_last_invocation: {
      if (!b)
         return true;
      nir_def *active_mask = nir_ballot(b, 1, 32, nir_imm_true(b));
      nir_def_rewrite_uses(&intr->def, nir_ufind_msb(b, active_mask));
      return true;
   }

   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_vote_feq: {
      if (!b)
         return true;
      /* The common lowering does:
       *
       *    vote_all(x == read_first(x))
       *
       * This is not optimal for AGX, since we have ufind_msb but not ctz, so
       * it's cheaper to read the last invocation than the first. So we do:
       *
       *    vote_all(x == read_last(x))
       *
       * implemented with lowered instructions as
       *
       *    ballot(x != broadcast(x, ffs(ballot(true)))) == 0
       */
      nir_def *active_bit;
      if (agx_options->emulates_ufind_msb) {
         active_bit = lower_agx3b_first_active_lane(b);
      } else {
         nir_def *active_mask = nir_ballot(b, 1, 32, nir_imm_true(b));
         active_bit = nir_ufind_msb(b, active_mask);
      }
      nir_def *other = nir_read_invocation(b, intr->src[0].ssa, active_bit);
      nir_def *is_ne;

      if (intr->intrinsic == nir_intrinsic_vote_feq) {
         is_ne = nir_fneu(b, other, intr->src[0].ssa);
      } else {
         is_ne = nir_ine(b, other, intr->src[0].ssa);
      }

      nir_def *ballot = nir_ballot(b, 1, 32, is_ne);
      nir_def_rewrite_uses(&intr->def, nir_ieq_imm(b, ballot, 0));
      return true;
   }

   case nir_intrinsic_load_num_subgroups: {
      if (!b)
         return true;
      nir_def *workgroup_size = nir_load_workgroup_size(b);
      workgroup_size = nir_imul(b,
                                nir_imul(b, nir_channel(b, workgroup_size, 0),
                                         nir_channel(b, workgroup_size, 1)),
                                nir_channel(b, workgroup_size, 2));
      nir_def *subgroup_size = nir_imm_int(b, 32);
      nir_def *num_subgroups =
         nir_udiv_round_up(b, workgroup_size, subgroup_size);
      nir_def_rewrite_uses(&intr->def, num_subgroups);
      return true;
   }

   case nir_intrinsic_shuffle: {
      if (!b)
         return true;
      nir_def *val = intr->src[0].ssa;
      nir_def *target = intr->src[1].ssa;

      nir_def *one = lower_shuffle_one_op(b, val, target, intr->instr.block,
                                          agx_options);
      if (one) {
         nir_def_replace(&intr->def, one);
         return true;
      }

      /* shuffle(v, c ? x : y) == c ? shuffle(v, x) : shuffle(v, y) in every
       * lane, as each lane's result depends only on its own index. A
       * waterfall read of the first active lane, falling back to the own
       * lane (c ? find_lsb(ballot) : lane), is one read_invocation and a
       * select this way instead of four reads and three selects.
       */
      nir_scalar t = nir_scalar_chase_movs(nir_get_scalar(target, 0));
      if (target->num_components == 1 && nir_scalar_is_alu(t) &&
          nir_scalar_alu_op(t) == nir_op_bcsel &&
          nir_scalar_chase_alu_src(t, 1).def->num_components == 1 &&
          nir_scalar_chase_alu_src(t, 2).def->num_components == 1) {
         nir_def *x = nir_scalar_chase_alu_src(t, 1).def;
         nir_def *y = nir_scalar_chase_alu_src(t, 2).def;
         /* A failed arm leaves the other one dead for DCE. */
         nir_def *sx = lower_shuffle_one_op(b, val, x, intr->instr.block,
                                            agx_options);
         nir_def *sy = sx ? lower_shuffle_one_op(b, val, y, intr->instr.block,
                                                 agx_options)
                          : NULL;
         if (sx && sy) {
            nir_def *c = nir_mov_scalar(b, nir_scalar_chase_alu_src(t, 0));
            nir_def_replace(&intr->def, nir_bcsel(b, c, sx, sy));
            return true;
         }
      }

      /* The hardware shuffle instruction chooses a single index within the
       * target quad to shuffle each source quad with. Consequently, the low
       * 2-bits of shuffle indices should not be quad divergent.  To implement
       * arbitrary shuffle, pull each low 2-bits index in the quad separately.
       */
      nir_def *quad_start = nir_iand_imm(b, target, 0x1c);
      nir_def *result = NULL;

      for (unsigned i = 0; i < 4; ++i) {
         nir_def *target_i = nir_iadd_imm(b, quad_start, i);
         nir_def *shuf = nir_read_invocation(b, val, target_i);

         if (result)
            result = nir_bcsel(b, nir_ieq(b, target, target_i), shuf, result);
         else
            result = shuf;
      }

      nir_def_rewrite_uses(&intr->def, result);
      return true;
   }

   case nir_intrinsic_inclusive_scan: {
      if (!b)
         return true;
      /* If we got here, we support the corresponding exclusive scan in
       * hardware, so just handle the last element.
       */
      nir_op red_op = nir_intrinsic_reduction_op(intr);
      nir_def *data = intr->src[0].ssa;

      b->cursor = nir_after_instr(&intr->instr);
      intr->intrinsic = nir_intrinsic_exclusive_scan;
      nir_def *accum = nir_build_alu2(b, red_op, data, &intr->def);
      nir_def_rewrite_uses_after(&intr->def, accum);
      return true;
   }

   case nir_intrinsic_ballot: {
      if (!b)
         return false;
      /* Optimize popcount(ballot(true)) to load_active_subgroup_count_agx().
       *
       * Preserve ballot membership on G17P and in M5 fragment shaders. M5
       * lowers the active count to a reduction, which also counts helper
       * invocations after fragment termination.
       */
      if (!agx_options->optimize_ballot_count || !nir_src_is_const(intr->src[0]) ||
          !nir_src_as_bool(intr->src[0]) ||
          !list_is_singular(&intr->def.uses))
         return false;

      nir_src *use = list_first_entry(&intr->def.uses, nir_src, use_link);
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->op != nir_op_bit_count)
         return false;

      nir_def_rewrite_uses(&alu->def,
                           nir_load_active_subgroup_count_agx(b, 32));
      return true;
   }

   default:
      return false;
   }
}

static bool
lower(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   return lower_custom_subgroup_intrinsic(b, intr, data);
}



static bool
lower_subgroup_filter(const nir_intrinsic_instr *intr, const void *data)
{
   const struct agx_subgroup_lower_options *agx_options = data;
   unsigned cluster = 0;

   if (agx_options->native_shuffle_xor && is_native_relative_shuffle(intr))
      return false;

   /* Use default behaviour for everything but scans */
   if (intr->intrinsic != nir_intrinsic_exclusive_scan &&
       intr->intrinsic != nir_intrinsic_inclusive_scan &&
       intr->intrinsic != nir_intrinsic_reduce)
      return true;

   if (intr->def.num_components > 1 || intr->def.bit_size == 1)
      return true;

   /* Hardware supports quad ops but no other support clustered reductions. */
   if (nir_intrinsic_has_cluster_size(intr)) {
      cluster = nir_intrinsic_cluster_size(intr);
      if (cluster && cluster != 4 && cluster < 32)
         return true;
   }

   switch (nir_intrinsic_reduction_op(intr)) {
   case nir_op_imul:
      return true;

   case nir_op_fmin:
   case nir_op_fmax:
      /* G17P and G18G (outside DenormPreserve 32) encode native 1-instruction
       * qRedfmin/qRedfmax for FP32 cluster_size == 4 reductions. Keep every
       * other target and non-quad shape on the established lowering path. */
      if (agx_options->g17p_clustered_float && cluster == 4 &&
          intr->intrinsic == nir_intrinsic_reduce && intr->def.bit_size == 32)
         return false;
      /* M5's subgroup reduce takes float minimum and maximum: keep a
       * reduction over whole subgroups (no cluster, or one of 32 or more)
       * for it, in place of a shuffle tree of five shuffles and compares.
       * It reduces the active lanes only. The tree it replaces is built
       * from fmin/fmax with the builder's default float controls, which do
       * not preserve signed zeros or NaNs, and the instruction matches
       * it: NaN lanes are ignored unless every active lane is NaN, either
       * zero may come back for a group with zeros of both signs, and
       * denormals compare as zeros of their sign (the result may be a
       * denormal operand). */
      if (agx_options->m5_float_minmax && (cluster == 0 || cluster >= 32) &&
          intr->intrinsic == nir_intrinsic_reduce && intr->def.bit_size == 32)
         return false;
      return true;

   case nir_op_fadd:
   case nir_op_fmul:
      if (((agx_options->ftz16 || agx_options->rtz16) &&
           intr->def.bit_size == 16) ||
          ((agx_options->rtz32 || agx_options->preserve32_arith) &&
           intr->def.bit_size == 32))
         return true;
      return intr->def.bit_size == 64;

   case nir_op_iadd:
   case nir_op_iand:
   case nir_op_ixor:
   case nir_op_ior:
      /* these have dedicated 64-bit lowering paths that use the 32-bit hardware
       * instructions so are likely better than the full lowering.
       */
      return false;

   default:
      /* otherwise, lower 64-bit, since the hw ops are at most 32-bit. */
      return intr->def.bit_size == 64;
   }
}

/* AGX float min/max return one of their operands' bits, so
 * agx_nir_lower_fminmax() flushes their results when the shader asks for
 * 32-bit denormals to be flushed. A subgroup min/max can return a lane's own
 * value without any min/max, as a reduction over one active lane or in
 * clusters of one does, so flush the value it reduces first. A value already
 * flushed is left alone, so every subgroup lowering can run this first.
 */
static bool
is_flushed(nir_def *def)
{
   if (!nir_def_is_alu(def))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(def);
   if (alu->op == nir_op_fcanonicalize)
      return true;
   return alu->op == nir_op_fadd && nir_src_is_const(alu->src[1].src) &&
          nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) ==
             0x80000000u;
}

static bool
flush_reduced_value(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if ((intr->intrinsic != nir_intrinsic_reduce &&
        intr->intrinsic != nir_intrinsic_inclusive_scan &&
        intr->intrinsic != nir_intrinsic_exclusive_scan &&
        intr->intrinsic != nir_intrinsic_partitioned_reduce_nv &&
        intr->intrinsic != nir_intrinsic_partitioned_inclusive_scan_nv &&
        intr->intrinsic != nir_intrinsic_partitioned_exclusive_scan_nv) ||
       intr->def.bit_size != 32)
      return false;

   const nir_op op = nir_intrinsic_reduction_op(intr);
   if (op == nir_op_fadd || op == nir_op_fmul) {
      /* Software-lowered FP32 fadd/fmul reductions and scans (non-quad
       * clustered reductions, partitioned reductions/scans, and RoundingModeRTZ
       * reductions/scans) can return a lane's raw input untouched (e.g.
       * cluster_size == 1, a single-active-lane cluster/partition, the first
       * active lane of an inclusive scan, or the second active lane of an
       * exclusive scan) without executing any FP32 ALU op. Flush first. */
      const bool is_partitioned =
         intr->intrinsic == nir_intrinsic_partitioned_reduce_nv ||
         intr->intrinsic == nir_intrinsic_partitioned_inclusive_scan_nv ||
         intr->intrinsic == nir_intrinsic_partitioned_exclusive_scan_nv;
      const unsigned cluster = nir_intrinsic_has_cluster_size(intr)
                                  ? nir_intrinsic_cluster_size(intr)
                                  : 0;
      const bool soft_cluster = intr->intrinsic == nir_intrinsic_reduce &&
                                cluster > 0 && cluster != 4 && cluster < 32;
      const bool rtz32 = nir_is_rounding_mode_rtz(
         b->shader->info.float_controls_execution_mode, 32);
      if (!is_partitioned && !soft_cluster && !rtz32)
         return false;
   } else if (op != nir_op_fmin && op != nir_op_fmax) {
      return false;
   }

   if (is_flushed(intr->src[0].ssa))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   b->fp_math_ctrl = nir_fp_no_fast_math;
   nir_src_rewrite(&intr->src[0], nir_fadd_imm(b, intr->src[0].ssa, -0.0));
   return true;
}

bool
agx_nir_flush_subgroup_minmax(nir_shader *s)
{
   if (!nir_is_denorm_flush_to_zero(s->info.float_controls_execution_mode, 32))
      return false;

   return nir_shader_intrinsics_pass(s, flush_reduced_value,
                                     nir_metadata_control_flow, NULL);
}

static struct agx_subgroup_lower_options
agx_subgroup_options_for_target(const nir_shader *s, bool g17p, bool m5,
                                bool g18g)
{
   /* The native float reduce treats denormals as zeros of their sign and does
    * not preserve them. Under DenormFlushToZero 32,
    * agx_nir_flush_subgroup_minmax() flushes every lane's FP32 input to zero
    * before the reduction, so both G17P and M5's 1-instruction native
    * simd_reduce produce exact flushed results while DenormPreserve 32 keeps
    * the shuffle tree. Both native_shuffle_xor and m5_float_minmax encode
    * identically across compute and graphics stages on AGX3B and AGX3C. */
   const bool preserve32 =
      nir_is_denorm_preserve(s->info.float_controls_execution_mode, 32);
   const bool preserve32_arith = preserve32 && !g18g;
   const bool ftz16 =
      nir_is_denorm_flush_to_zero(s->info.float_controls_execution_mode, 16);
   const bool rtz16 =
      nir_is_rounding_mode_rtz(s->info.float_controls_execution_mode, 16);
   const bool rtz32 =
      nir_is_rounding_mode_rtz(s->info.float_controls_execution_mode, 32);

   if (g17p) {
      return (struct agx_subgroup_lower_options){
         .optimize_ballot_count = false,
         .g17p_clustered_float = !preserve32,
         .emulates_ufind_msb = true,
         .native_shuffle_xor = true,
         .m5_float_minmax = !preserve32,
         .native_quad = true,
         .ftz16 = ftz16,
         .rtz16 = rtz16,
         .rtz32 = rtz32,
         .preserve32_arith = preserve32_arith,
      };
   } else if (m5) {
      return (struct agx_subgroup_lower_options){
         .optimize_ballot_count = s->info.stage != MESA_SHADER_FRAGMENT,
         .g17p_clustered_float = !preserve32,
         .native_shuffle_xor = true,
         .m5_float_minmax = !preserve32,
         .native_quad = true,
         .ftz16 = ftz16,
         .rtz16 = rtz16,
         .rtz32 = rtz32,
         .preserve32_arith = preserve32_arith,
      };
   } else {
      return (struct agx_subgroup_lower_options){
         .optimize_ballot_count = true,
         .g17p_clustered_float = g18g && !preserve32,
         .native_shuffle_xor = g18g,
         .m5_float_minmax = g18g && !preserve32,
         .native_quad = true,
         .ftz16 = ftz16,
         .rtz16 = rtz16,
         .rtz32 = rtz32,
         .preserve32_arith = preserve32_arith,
      };
   }
}

/* Emit a relative shuffle (shuffle_xor/up/down) of a scalar value. */
static nir_def *
emit_relative_shuffle_scalar(nir_builder *b, nir_intrinsic_op op,
                             nir_def *val, nir_def *delta)
{
   switch (op) {
   case nir_intrinsic_shuffle_xor:
      return nir_shuffle_xor(b, val, delta);
   case nir_intrinsic_shuffle_up:
      return nir_shuffle_up(b, val, delta);
   case nir_intrinsic_shuffle_down:
      return nir_shuffle_down(b, val, delta);
   default:
      UNREACHABLE("not a relative shuffle");
   }
}

/* Pack an 8- or 16-bit vector into 32-bit words, apply a scalar 32-bit
 * subgroup lane-transfer operation to each word, and unpack back to the
 * original component count and bit size. */
static nir_def *
lower_packed_subword_vec(nir_builder *b, nir_def *src,
                         nir_def *(*emit_word)(nir_builder *, nir_def *, void *),
                         void *cb_data)
{
   const unsigned bit_size = src->bit_size;
   const unsigned comps = src->num_components;
   assert((bit_size == 8 || bit_size == 16) && comps > 1);

   const unsigned elems_per_word = 32u / bit_size;
   const unsigned words = DIV_ROUND_UP(comps, elems_per_word);
   const unsigned padded_comps = words * elems_per_word;

   nir_def *val = src;
   if (padded_comps != comps)
      val = nir_pad_vector_imm_int(b, val, 0, padded_comps);
   nir_def *packed = nir_bitcast_vector(b, val, 32);

   nir_def *res_words[NIR_MAX_VEC_COMPONENTS];
   for (unsigned w = 0; w < words; ++w) {
      res_words[w] = emit_word(b, nir_channel(b, packed, w), cb_data);
      assert(res_words[w] != NULL);
   }

   nir_def *out32 = words == 1 ? res_words[0] : nir_vec(b, res_words, words);
   nir_def *unpacked = nir_bitcast_vector(b, out32, bit_size);
   if (padded_comps != comps)
      unpacked = nir_trim_vector(b, unpacked, comps);
   return unpacked;
}

struct const_rotate_ctx {
   unsigned cluster;
   unsigned delta;
   const struct agx_subgroup_lower_options *agx_options;
};

static nir_def *
emit_const_rotate_word(nir_builder *b, nir_def *word, void *data)
{
   const struct const_rotate_ctx *ctx = data;
   return emit_const_rotate_scalar(b, word, ctx->cluster, ctx->delta,
                                   ctx->agx_options);
}

struct rel_shuffle_ctx {
   nir_intrinsic_op op;
   nir_def *delta;
};

static nir_def *
emit_rel_shuffle_word(nir_builder *b, nir_def *word, void *data)
{
   const struct rel_shuffle_ctx *ctx = data;
   return emit_relative_shuffle_scalar(b, ctx->op, word, ctx->delta);
}

/* Pre-lower clustered reductions (cluster_size == 2), constant-delta rotates
 * (packing 8/16-bit vectors to 32-bit words), and vector/sub-32-bit relative
 * shuffles (shuffle_xor/up/down) to native quad/shuffle primitives before
 * nir_lower_subgroups() expands them into branchy 4x-simdbcast software loops. */
static bool
lower_agx_clustered_and_rotate(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   const struct agx_subgroup_lower_options *agx_options = data;
   if (!agx_options->native_quad)
      return false;

   const unsigned bit_size = intr->def.bit_size;
   const unsigned comps = intr->def.num_components;
   if (bit_size != 8 && bit_size != 16 && bit_size != 32)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_reduce) {
      if (bit_size == 8)
         return false;

      const unsigned cluster = nir_intrinsic_cluster_size(intr);
      const nir_op red_op = nir_intrinsic_reduction_op(intr);

      if (cluster == 2) {
         nir_def *lane = nir_load_subgroup_invocation(b);
         nir_def *active = nir_ballot(b, 1, 32, nir_imm_true(b));
         nir_def *partner_bit =
            nir_ishl(b, nir_imm_int(b, 1), nir_ixor(b, lane, nir_imm_int(b, 1)));
         nir_def *partner_active =
            nir_ine_imm(b, nir_iand(b, active, partner_bit), 0);

         nir_def *res[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < comps; ++c) {
            nir_def *val = nir_channel(b, intr->src[0].ssa, c);
            nir_def *other = nir_quad_swap_horizontal(b, val);
            nir_def *comb = nir_build_alu2(b, red_op, val, other);
            res[c] = nir_bcsel(b, partner_active, comb, val);
         }
         nir_def_replace(&intr->def,
                         comps == 1 ? res[0] : nir_vec(b, res, comps));
         return true;
      }

      return false;
   }

   if (intr->intrinsic == nir_intrinsic_rotate &&
       nir_src_is_const(intr->src[1])) {
      unsigned cluster = nir_intrinsic_cluster_size(intr);
      if (cluster == 0 || cluster > 32)
         cluster = 32;
      if (!util_is_power_of_two_nonzero(cluster))
         return false;

      const unsigned delta = nir_src_as_uint(intr->src[1]) & (cluster - 1);
      if (delta == 0) {
         nir_def_replace(&intr->def, intr->src[0].ssa);
         return true;
      }
      if (cluster > 4 && !agx_options->native_shuffle_xor)
         return false;

      if ((bit_size == 8 || bit_size == 16) && comps > 1) {
         struct const_rotate_ctx rctx = {
            .cluster = cluster,
            .delta = delta,
            .agx_options = agx_options,
         };
         nir_def *r = lower_packed_subword_vec(b, intr->src[0].ssa,
                                               emit_const_rotate_word, &rctx);
         nir_def_replace(&intr->def, r);
         return true;
      }

      if (bit_size == 8) {
         nir_def *v32 = nir_u2u32(b, intr->src[0].ssa);
         nir_def *r =
            emit_const_rotate_scalar(b, v32, cluster, delta, agx_options);
         assert(r != NULL);
         nir_def_replace(&intr->def, nir_u2u8(b, r));
         return true;
      }

      nir_def *res[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < comps; ++c) {
         nir_def *val = nir_channel(b, intr->src[0].ssa, c);
         res[c] =
            emit_const_rotate_scalar(b, val, cluster, delta, agx_options);
         assert(res[c] != NULL);
      }
      nir_def_replace(&intr->def,
                      comps == 1 ? res[0] : nir_vec(b, res, comps));
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_shuffle_xor ||
       intr->intrinsic == nir_intrinsic_shuffle_up ||
       intr->intrinsic == nir_intrinsic_shuffle_down) {
      if (nir_src_is_const(intr->src[1]) && nir_src_as_uint(intr->src[1]) == 0) {
         nir_def_replace(&intr->def, intr->src[0].ssa);
         return true;
      }

      if (!agx_options->native_shuffle_xor)
         return false;

      /* nir_lower_subgroups() runs lower_relative_shuffle before
       * lower_to_scalar, which would turn vector shuffle_{xor,up,down} and
       * scalar 8/16-bit shuffle_{up,down} into general shuffle(v, lane +- d)
       * (4 simdbcast + 3 bcsel per word). Pack/scalarize/widen them into
       * native 1-component relative shuffles first; any non-constant delta
       * still lowers later in agx_nir_lower_dynamic_shuffle_xor(). */
      if ((bit_size == 8 || bit_size == 16) && comps > 1) {
         struct rel_shuffle_ctx sctx = {
            .op = intr->intrinsic,
            .delta = intr->src[1].ssa,
         };
         nir_def *r = lower_packed_subword_vec(b, intr->src[0].ssa,
                                               emit_rel_shuffle_word, &sctx);
         nir_def_replace(&intr->def, r);
         return true;
      }

      if (bit_size == 32 && comps > 1) {
         nir_def *res[NIR_MAX_VEC_COMPONENTS];
         for (unsigned c = 0; c < comps; ++c) {
            res[c] = emit_relative_shuffle_scalar(
               b, intr->intrinsic, nir_channel(b, intr->src[0].ssa, c),
               intr->src[1].ssa);
         }
         nir_def_replace(&intr->def, nir_vec(b, res, comps));
         return true;
      }

      if (comps == 1 && !is_native_relative_shuffle(intr)) {
         assert(bit_size == 8 || bit_size == 16);
         nir_def *v32 = nir_u2u32(b, intr->src[0].ssa);
         nir_def *r = emit_relative_shuffle_scalar(b, intr->intrinsic, v32,
                                                   intr->src[1].ssa);
         nir_def_replace(&intr->def,
                         bit_size == 16 ? nir_u2u16(b, r) : nir_u2u8(b, r));
         return true;
      }
   }

   return false;
}

static bool
is_pairable_16bit_subgroup_op(const nir_intrinsic_instr *intr)
{
   if (intr->def.bit_size != 16 || intr->def.num_components != 1)
      return false;

   switch (intr->intrinsic) {
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle:
      return true;
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
      /* Let delta == 0 fold cleanly to identity instead of packing a no-op. */
      return !(nir_src_is_const(intr->src[1]) &&
               nir_src_as_uint(intr->src[1]) == 0);
   default:
      return false;
   }
}

static bool
instr_blocks_subgroup_pairing(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_jump || instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_barrier:
      return true;
   default:
      return false;
   }
}

static bool
subgroup_pair_same_control(const nir_intrinsic_instr *a,
                           const nir_intrinsic_instr *b)
{
   if (a->intrinsic != b->intrinsic)
      return false;

   if (a->intrinsic == nir_intrinsic_rotate) {
      unsigned ca = nir_intrinsic_cluster_size(a);
      unsigned cb = nir_intrinsic_cluster_size(b);
      if (ca == 0 || ca > 32)
         ca = 32;
      if (cb == 0 || cb > 32)
         cb = 32;
      if (ca != cb)
         return false;
   }

   if (nir_intrinsic_infos[a->intrinsic].num_srcs < 2)
      return true;

   if (a->src[1].ssa == b->src[1].ssa)
      return true;

   return nir_src_is_const(a->src[1]) && nir_src_is_const(b->src[1]) &&
          nir_src_as_uint(a->src[1]) == nir_src_as_uint(b->src[1]);
}

static bool
def_strictly_before_in_block(nir_def *def, const nir_instr *target)
{
   nir_instr *def_instr = nir_def_instr(def);
   return def_instr->block != target->block ||
          def_instr->index < target->index;
}

static bool
no_use_at_or_before_in_block(nir_def *def, const nir_instr *target)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *user = nir_src_use_instr(use);
      if (user->block == target->block && user->index <= target->index)
         return false;
   }
   return true;
}

static nir_def *
emit_paired_32bit_subgroup_op(nir_builder *b, nir_intrinsic_instr *a,
                              nir_def *packed)
{
   switch (a->intrinsic) {
   case nir_intrinsic_quad_swap_horizontal:
      return nir_quad_swap_horizontal(b, packed);
   case nir_intrinsic_quad_swap_vertical:
      return nir_quad_swap_vertical(b, packed);
   case nir_intrinsic_quad_swap_diagonal:
      return nir_quad_swap_diagonal(b, packed);
   case nir_intrinsic_quad_broadcast:
      return nir_quad_broadcast(b, packed, a->src[1].ssa);
   case nir_intrinsic_read_invocation:
      return nir_read_invocation(b, packed, a->src[1].ssa);
   case nir_intrinsic_read_first_invocation:
      return nir_read_first_invocation(b, packed);
   case nir_intrinsic_shuffle:
      return nir_shuffle(b, packed, a->src[1].ssa);
   case nir_intrinsic_shuffle_xor:
      return nir_shuffle_xor(b, packed, a->src[1].ssa);
   case nir_intrinsic_shuffle_up:
      return nir_shuffle_up(b, packed, a->src[1].ssa);
   case nir_intrinsic_shuffle_down:
      return nir_shuffle_down(b, packed, a->src[1].ssa);
   case nir_intrinsic_rotate:
      return nir_rotate(b, packed, a->src[1].ssa,
                        .cluster_size = nir_intrinsic_cluster_size(a));
   default:
      UNREACHABLE("unhandled pairable subgroup op");
   }
}

/*
 * Pair scalarized 16-bit lane-transfer subgroup intrinsics (common in DXIL /
 * vkd3d-proton FP16 upscaler shaders such as FSR 2/3 and XeSS) within the same
 * basic block into one 32-bit lane transfer via pack_32_2x16_split and
 * unpack_32_2x16_split_{x,y}, halving subgroup shuffle / quad-swap / broadcast
 * instruction count without changing uniformity or execution-mask semantics.
 */
static bool
pair_scalar_16bit_subgroups_impl(nir_function_impl *impl)
{
   const unsigned max_window = 32;
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      unsigned idx = 0;
      nir_foreach_instr(instr, block)
         instr->index = idx++;

      for (nir_instr *instr = nir_block_first_instr(block); instr != NULL;) {
         if (instr->type != nir_instr_type_intrinsic) {
            instr = nir_instr_next(instr);
            continue;
         }

         nir_intrinsic_instr *a = nir_instr_as_intrinsic(instr);
         if (!is_pairable_16bit_subgroup_op(a)) {
            instr = nir_instr_next(instr);
            continue;
         }

         nir_intrinsic_instr *match = NULL;
         bool place_at_a = false;
         unsigned steps = 0;

         for (nir_instr *scan = nir_instr_next(instr);
              scan != NULL && steps < max_window;
              scan = nir_instr_next(scan), ++steps) {
            if (instr_blocks_subgroup_pairing(scan))
               break;
            if (scan->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *cand = nir_instr_as_intrinsic(scan);
            if (!is_pairable_16bit_subgroup_op(cand) ||
                !subgroup_pair_same_control(a, cand) ||
                a->src[0].ssa == cand->src[0].ssa)
               continue;

            if (def_strictly_before_in_block(cand->src[0].ssa, &a->instr)) {
               match = cand;
               place_at_a = true;
               break;
            }
            if (no_use_at_or_before_in_block(&a->def, &cand->instr)) {
               match = cand;
               place_at_a = false;
               break;
            }
         }

         if (!match) {
            instr = nir_instr_next(instr);
            continue;
         }

         nir_instr *resume = nir_instr_next(&a->instr);
         if (resume == &match->instr)
            resume = nir_instr_next(&match->instr);

         nir_instr *place = place_at_a ? &a->instr : &match->instr;
         const unsigned place_idx = place->index;
         nir_instr *before_place = nir_instr_prev(place);

         b.cursor = nir_before_instr(place);
         nir_def *packed =
            nir_pack_32_2x16_split(&b, a->src[0].ssa, match->src[0].ssa);
         nir_def *res32 = emit_paired_32bit_subgroup_op(&b, a, packed);
         nir_def *lo = nir_unpack_32_2x16_split_x(&b, res32);
         nir_def *hi = nir_unpack_32_2x16_split_y(&b, res32);

         for (nir_instr *n = before_place ? nir_instr_next(before_place)
                                          : nir_block_first_instr(block);
              n != place; n = nir_instr_next(n))
            n->index = place_idx;

         nir_def_rewrite_uses(&a->def, lo);
         nir_def_rewrite_uses(&match->def, hi);
         nir_instr_remove(&a->instr);
         nir_instr_remove(&match->instr);
         progress = true;
         instr = resume;
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
pair_scalar_16bit_subgroups(nir_shader *s)
{
   bool progress = false;
   nir_foreach_function_impl(impl, s)
      progress |= pair_scalar_16bit_subgroups_impl(impl);
   return progress;
}

static bool cf_list_supports_divergence_analysis(struct exec_list *cf_list);

/* Compute the divergence of a shader with shuffles, for lower() to tell which
 * of their indices are subgroup-uniform. Return false if it is not known.
 *
 * Divergence analysis takes the result of read_invocation as uniform because
 * its index has to be. The general shuffle lowering of an earlier run of this
 * pass breaks that rule: it reads lanes that differ between quads. Do not
 * trust the analysis of a shader with such a read.
 */
static bool
subgroup_uniformity_is_known(nir_shader *s)
{
   bool has_shuffle = false;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            has_shuffle |= instr->type == nir_instr_type_intrinsic &&
                           nir_instr_as_intrinsic(instr)->intrinsic ==
                              nir_intrinsic_shuffle;
         }
      }
      if (!impl->structured ||
          !cf_list_supports_divergence_analysis(&impl->body))
         return false;
   }
   if (!has_shuffle)
      return false;

   nir_divergence_analysis(s);

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_read_invocation &&
                nir_src_is_divergent(&intr->src[1]))
               return false;
         }
      }
   }
   return true;
}

static bool
agx_nir_lower_subgroups_internal(nir_shader *s,
                                 struct agx_subgroup_lower_options agx_options)
{
   /* First, do as much common lowering as we can */
   nir_lower_subgroups_options opts = {
      .filter = lower_subgroup_filter,
      .filter_data = &agx_options,
      .lower_read_first_invocation = true,
      .lower_inverse_ballot = true,
      .lower_to_scalar = true,
      .lower_relative_shuffle = true,
      .lower_rotate_to_shuffle = true,
      .lower_subgroup_masks = true,
      .lower_reduce = true,
      .lower_vote = true,
      .lower_partitioned = true,
      .ballot_components = 1,
      .ballot_bit_size = 32,
      .subgroup_size = 32,
   };

   bool progress = agx_nir_flush_subgroup_minmax(s);

   /* Pair scalarized 16-bit lane transfers (quad swaps, broadcasts, shuffles,
    * rotates) into 32-bit transfers before lowering so DXIL/FP16 shaders get
    * the same 2x lane-transfer throughput as vector shaders. */
   progress |= pair_scalar_16bit_subgroups(s);

   /* Lower cluster_size == 2 reductions, constant-delta rotates, and
    * vector/sub-32-bit relative shuffles to native quad/shuffle primitives
    * before nir_lower_subgroups() expands them to 4x-simdbcast software loops. */
   progress |= nir_shader_intrinsics_pass(
      s, lower_agx_clustered_and_rotate, nir_metadata_control_flow,
      (void *)&agx_options);

   /* In compute shaders (no helper invocations), fold redundant subgroup
    * election in common-mask ballot bit-walk loops before nir_lower_subgroups
    * expands read_first_invocation, and lower ballot(true) bit counts to
    * hardware active-lane index. */
   if (mesa_shader_stage_is_compute(s->info.stage)) {
      if (opt_compute_ballot_bit_walk_election(s)) {
         progress = true;
         nir_opt_constant_folding(s);
         nir_opt_dead_cf(s);
         nir_opt_dce(s);
      }
      progress |= nir_shader_intrinsics_pass(
         s, opt_compute_ballot_bit_count, nir_metadata_control_flow, NULL);
   }

   const bool lowered_common = nir_lower_subgroups(s, &opts);
   progress |= lowered_common;

   /* Pair scalar 16-bit lane transfers produced by nir_lower_subgroups()'s
    * vector scalarization (e.g. f16vec4 quad_swap/read_invocation/shuffle)
    * before lower() expands general shuffles into 4x simdbcast + 3x bcsel. */
   if (lowered_common)
      progress |= pair_scalar_16bit_subgroups(s);

   /* Also catch ballot(true) & lt_mask -> popcount after nir_lower_subgroups
    * (which also covers shaders that construct gl_SubgroupLtMask manually). */
   if (mesa_shader_stage_is_compute(s->info.stage)) {
      progress |= nir_shader_instructions_pass(
         s, opt_compute_ballot_lt_mask_count, nir_metadata_control_flow, NULL);
   }

   /* Deduplicate mask-only subgroup queries across convergent uniform control
    * flow before AGX lowering expands each first_invocation/last_invocation. */
   progress |= agx_nir_opt_convergent_ballot(s);

   /* Then do AGX-only lowerings on top */
   agx_options.divergence_known = subgroup_uniformity_is_known(s);
   const bool lowered_custom = nir_shader_intrinsics_pass(
      s, lower, nir_metadata_control_flow, (void *)&agx_options);
   progress |= lowered_custom;

   /* Pair any scalar 16-bit quad/read/shuffle_xor ops newly exposed by lower(). */
   if (lowered_custom)
      progress |= pair_scalar_16bit_subgroups(s);

   /* Catch newly exposed identical ballot(true) / active-mask queries across
    * non-clobbering control flow after lower() expands first/last_invocation. */
   progress |= agx_nir_opt_convergent_ballot(s);

   return progress;
}

/* A value computed before the loop can still vary between lanes. The
 * election may be the only thing making the descriptor uniform at use.
 * Follow the resource from its consumer, even across the loop boundary.
 * Array indexing within an already selected buffer is lane-local.
 */
static bool
walk_uniform_resource(nir_deref_instr *d, nir_block *use)
{
   unsigned budget = 64;
   for (; d; d = nir_deref_instr_parent(d)) {
      if (d->deref_type == nir_deref_type_var)
         return true;

      if (d->deref_type == nir_deref_type_array &&
          (d->modes == nir_var_uniform ||
           glsl_type_is_interface(glsl_without_array(d->type))) &&
          !is_subgroup_uniform(nir_get_scalar(d->arr.index.ssa, 0), use, &budget))
         return false;

      if (d->deref_type != nir_deref_type_cast || nir_deref_instr_parent(d))
         continue;

      nir_intrinsic_instr *desc = nir_src_as_intrinsic(d->parent);
      if (!desc || desc->intrinsic != nir_intrinsic_load_vulkan_descriptor)
         return nir_src_is_const(d->parent);

      nir_intrinsic_instr *res = nir_src_as_intrinsic(desc->src[0]);
      while (res && res->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
         if (!is_subgroup_uniform(nir_get_scalar(res->src[1].ssa, 0), use, &budget))
            return false;
         res = nir_src_as_intrinsic(res->src[0]);
      }

      return res && res->intrinsic == nir_intrinsic_vulkan_resource_index &&
             is_subgroup_uniform(nir_get_scalar(res->src[0].ssa, 0), use, &budget);
   }
   return false;
}

/* Read-only linked list walk. Only the key-equal lanes update their state.
 * The other lanes retry the same node. If each iteration is lane-local,
 * all lanes can consume their own current node instead of serializing by key.
 */
static bool
independent_walk_body(nir_loop *loop, nir_intrinsic_instr *read)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(i, block) {
         switch (i->type) {
         case nir_instr_type_phi:
         case nir_instr_type_alu:
         case nir_instr_type_load_const:
            break;
         case nir_instr_type_jump:
            if (nir_instr_as_jump(i)->type != nir_jump_break)
               return false;
            break;
         case nir_instr_type_tex: {
            nir_tex_instr *t = nir_instr_as_tex(i);
            if (t->op != nir_texop_txl || t->is_sparse)
               return false;
            for (unsigned j = 0; j < t->num_srcs; j++) {
               switch (t->src[j].src_type) {
               case nir_tex_src_texture_deref:
               case nir_tex_src_sampler_deref: {
                  bool non_uniform = t->src[j].src_type == nir_tex_src_texture_deref
                                        ? t->texture_non_uniform
                                        : t->sampler_non_uniform;
                  if (!non_uniform &&
                      !walk_uniform_resource(nir_src_as_deref(t->src[j].src), i->block))
                     return false;
                  break;
               }
               case nir_tex_src_coord:
               case nir_tex_src_lod:
                  break;
               default:
                  return false;
               }
            }
            break;
         }
         case nir_instr_type_deref: {
            nir_deref_instr *d = nir_instr_as_deref(i);
            if (d->modes != nir_var_mem_ssbo && d->modes != nir_var_mem_ubo &&
                d->modes != nir_var_uniform)
               return false;
            if (d->deref_type == nir_deref_type_cast &&
                block_is_inside_loop(nir_def_instr(d->parent.ssa)->block, loop) &&
                nir_def_instr(d->parent.ssa)->type != nir_instr_type_deref &&
                !(nir_src_as_intrinsic(d->parent) &&
                  nir_src_as_intrinsic(d->parent)->intrinsic == nir_intrinsic_load_vulkan_descriptor))
               return false;
            if (d->modes == nir_var_uniform &&
                d->deref_type != nir_deref_type_var &&
                (d->deref_type != nir_deref_type_array ||
                 block_is_inside_loop(nir_def_instr(d->arr.index.ssa)->block, loop)))
               return false;
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(i);
            if (in == read)
               break;
            if (in->intrinsic == nir_intrinsic_vulkan_resource_index &&
                nir_src_is_const(in->src[0]))
               break;
            if (in->intrinsic == nir_intrinsic_load_vulkan_descriptor &&
                nir_src_as_intrinsic(in->src[0]) &&
                nir_src_as_intrinsic(in->src[0])->intrinsic == nir_intrinsic_vulkan_resource_index &&
                nir_src_is_const(nir_src_as_intrinsic(in->src[0])->src[0]))
               break;
            if (in->intrinsic != nir_intrinsic_load_deref)
               return false;
            nir_deref_instr *d = nir_src_as_deref(in->src[0]);
            unsigned access = nir_intrinsic_access(in);
            if (access & (ACCESS_VOLATILE | ACCESS_COHERENT))
               return false;
            if (!(access & ACCESS_NON_UNIFORM) && !walk_uniform_resource(d, i->block))
               return false;
            if (d->modes != nir_var_mem_ubo &&
                !(d->modes == nir_var_mem_ssbo && (access & ACCESS_NON_WRITEABLE)))
               return false;
            break;
         }
         default:
            return false;
         }
      }
   }
   return true;
}

static bool
independent_walk(nir_loop *loop)
{
   nir_block *pre, *latch;
   nir_scalar exit;
   if (!match_loop_single_zero_exit(loop, &pre, &latch, &exit))
      return false;
   nir_block *header = nir_loop_first_block(loop);
   nir_if *guard = nir_block_get_following_if(header);
   if (!guard || !cf_list_is_single_empty_block(&guard->else_list))
      return false;
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&guard->cf_node));
   nir_if *done = nir_block_get_following_if(merge);
   if (!done || nir_cf_node_next(&done->cf_node) != &latch->cf_node ||
       nir_def_instr(exit.def)->block != merge ||
       nir_def_instr(exit.def)->type != nir_instr_type_phi)
      return false;
   nir_scalar eq = nir_get_scalar(guard->condition.ssa, 0);
   if (!nir_scalar_is_alu(eq) || nir_scalar_alu_op(eq) != nir_op_ieq)
      return false;
   nir_foreach_use_including_if(use, eq.def) {
      if (use != &guard->condition)
         return false;
   }
   nir_scalar key = nir_scalar_chase_alu_src(eq, 0);
   nir_scalar pick = nir_scalar_chase_alu_src(eq, 1);
   if (key.def->bit_size != 32 || key.def->num_components != 1 ||
       !nir_scalar_is_intrinsic(pick) ||
       nir_scalar_intrinsic_op(pick) != nir_intrinsic_read_first_invocation)
      return false;
   nir_intrinsic_instr *read = nir_def_as_intrinsic(pick.def);
   if (read->instr.block != header || read->def.num_components != 1 ||
       read->src[0].ssa != key.def)
      return false;
   bool record = false;
   nir_foreach_use_including_if(use, &read->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *i = nir_src_use_instr(use);
      if (i == nir_def_instr(eq.def))
         continue;
      if (i->type != nir_instr_type_deref ||
          !cf_node_in_list(&i->block->cf_node, &guard->then_list))
         return false;

      /* Index records inside a buffer, never a descriptor array. */
      nir_deref_instr *d = nir_instr_as_deref(i);
      if (d->modes != nir_var_mem_ssbo ||
          (d->deref_type != nir_deref_type_ptr_as_array &&
           d->deref_type != nir_deref_type_array) ||
          use != &d->arr.index)
         return false;
      nir_deref_instr *parent = nir_deref_instr_parent(d);
      if (!parent)
         return false;
      if (d->deref_type == nir_deref_type_ptr_as_array) {
         if (parent->deref_type != nir_deref_type_cast ||
             block_is_inside_loop(nir_def_instr(parent->parent.ssa)->block, loop))
            return false;
      } else if (parent->deref_type != nir_deref_type_struct) {
         return false;
      }
      record = true;
   }
   /* Every unmatched backedge must be a complete stutter. The exit
    * tests a value initially nonzero and known nonzero on the backedge. */
   bool cursor = false;
   nir_foreach_phi(phi, header) {
      nir_def *back = nir_phi_get_src_from_block(phi, latch)->src.ssa;
      if (nir_def_instr(back)->type != nir_instr_type_phi ||
          nir_def_instr(back)->block != merge)
         return false;
      nir_block *skip = nir_if_last_else_block(guard);
      if (nir_phi_get_src_from_block(nir_def_as_phi(back), skip)->src.ssa != &phi->def)
         return false;
      if (back == exit.def) {
         nir_def *init = nir_phi_get_src_from_block(phi, pre)->src.ssa;
         if (init->num_components != 1 ||
             !scalar_proven_nonzero_at_block(nir_get_scalar(init, 0), pre))
            return false;
         cursor = true;
      }
   }
   if (!record || !cursor || !independent_walk_body(loop, read))
      return false;
   nir_def_rewrite_uses(&read->def, key.def);
   nir_instr_remove(&read->instr);
   return true;
}

bool
agx_nir_lower_subgroups_for_target(nir_shader *s, bool g17p, bool m5, bool g18g)
{
   bool changed = false;
   if ((g17p || m5) && !g18g && s->info.stage == MESA_SHADER_COMPUTE &&
       !s->info.internal) {
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_loop *only = NULL;
      nir_foreach_loop(loop, impl) {
         if (only) {
            only = NULL;
            break;
         }
         only = loop;
      }
      if (only && independent_walk(only)) {
         nir_foreach_function_impl(f, s) {
            nir_progress(f == impl, f, nir_metadata_control_flow);
         }
         changed = true;
      }
   }
   return agx_nir_lower_subgroups_internal(
      s, agx_subgroup_options_for_target(s, g17p, m5, g18g)) || changed;
}

bool
agx_nir_lower_subgroups(nir_shader *s)
{
   return agx_nir_lower_subgroups_for_target(s, false, false, false);
}

bool
agx_nir_lower_subgroups_g17p(nir_shader *s)
{
   return agx_nir_lower_subgroups_for_target(s, true, false, false);
}

/*
 * Convergent active-mask CSE and LCA hoisting across uniform control flow and
 * non-clobbering reconvergent branches.
 *
 * nir_opt_cse clears its convergent expression set at every basic block
 * boundary, so sequential uniform-guarded branches (and reconvergent blocks
 * separated by a non-clobbering divergent if) repeatedly recompute identical
 * execution-mask queries (first_invocation, last_invocation, ballot(true),
 * ballot(active_rank == 0), and load_active_subgroup_count_agx) along with
 * their derived ctz / popcount / ufind_msb sequences.
 *
 * This pass partitions structured control flow into active-mask epochs:
 *  - Uniform ifs whose bodies cannot alter the active execution mask inherit
 *    their parent's epoch into both arms.
 *  - Divergent ifs whose bodies cannot alter the active mask give each arm an
 *    independent child epoch while keeping the parent epoch alive across
 *    reconvergence.
 *  - Loops, jumps, calls, barriers, demote/terminate, demote_samples,
 *    ray-query/RT mask changes, and sample_mask_agx updates conservatively
 *    flush the active epoch and isolate nested CF.
 *
 * Within each epoch, duplicate mask-only queries are merged at the dominance
 * LCA of their blocks (reusing an existing query in the LCA when present, or
 * hoisting one pure query to the end of the LCA).
 */
enum agx_conv_kind {
   AGX_CONV_LOAD_HELPER = 0,
   AGX_CONV_FIRST_INV,
   AGX_CONV_LAST_INV,
   AGX_CONV_BALLOT_TRUE,
   AGX_CONV_FIRST_BIT,
   AGX_CONV_ACTIVE_COUNT,
   AGX_CONV_BALLOT_HELPER,
   AGX_CONV_BALLOT_NOT_HELPER,
   AGX_CONV_NUM_KINDS,
};

struct agx_conv_cond_ballot {
   nir_def *cond;
   bool negated;
   struct util_dynarray occs;
};

struct agx_conv_epoch {
   struct util_dynarray occ[AGX_CONV_NUM_KINDS];
   struct util_dynarray cond_ballots;
};

struct agx_conv_state {
   nir_function_impl *impl;
   struct util_dynarray dead_instrs;
   uint32_t *helper_epoch_of;
   unsigned ssa_alloc;
   uint32_t cur_helper_epoch;
   bool progress;
};

static bool
instr_clobbers_active_mask(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump:
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic:
      break;
   default:
      return false;
   }

   if (nir_instr_can_change_active_invocations(instr))
      return true;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_barrier:
   case nir_intrinsic_demote_samples:
   case nir_intrinsic_sample_mask_agx:
   case nir_intrinsic_fence_helper_exit_agx:
   case nir_intrinsic_rt_scs_barrier_agx:
   case nir_intrinsic_mesh_payload_entry_barrier_agx:
   case nir_intrinsic_object_payload_exit_barrier_agx:
   case nir_intrinsic_rt_trace_ray:
   case nir_intrinsic_rt_execute_callable:
   case nir_intrinsic_ignore_ray_intersection:
   case nir_intrinsic_terminate_ray:
      return true;
   default:
      return false;
   }
}

static bool
is_same_block_first_active_cond(nir_intrinsic_instr *ballot)
{
   nir_def *cond = ballot->src[0].ssa;
   if (cond->num_components != 1 || cond->bit_size != 1)
      return false;

   nir_instr *cond_instr = nir_def_instr(cond);
   if (cond_instr->block != ballot->instr.block ||
       cond_instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *eq = nir_instr_as_alu(cond_instr);
   if (eq->op != nir_op_ieq)
      return false;

   nir_def *rank_def = NULL;
   for (unsigned i = 0; i < 2; ++i) {
      if (nir_src_is_const(eq->src[i].src) &&
          nir_alu_src_as_uint(eq->src[i]) == 0) {
         rank_def = eq->src[1 - i].src.ssa;
         break;
      }
   }
   if (!rank_def || rank_def->num_components != 1 || rank_def->bit_size != 16)
      return false;

   nir_instr *rank_instr = nir_def_instr(rank_def);
   if (rank_instr->block != ballot->instr.block ||
       rank_instr->type != nir_instr_type_intrinsic ||
       nir_instr_as_intrinsic(rank_instr)->intrinsic !=
          nir_intrinsic_load_active_subgroup_invocation_agx)
      return false;

   /* Verify no active-mask clobber sits between rank_instr and ballot. */
   for (nir_instr *it = nir_instr_prev(&ballot->instr); it != NULL;
        it = nir_instr_prev(it)) {
      if (it == rank_instr)
         return true;
      if (instr_clobbers_active_mask(it))
         return false;
   }
   return false;
}

static nir_scalar
strip_ballot_cond_nots(nir_scalar s, bool *negated_out)
{
   bool negated = false;
   for (unsigned depth = 0; depth < 8; ++depth) {
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_inot) {
         negated = !negated;
         s = nir_scalar_chase_alu_src(s, 0);
         continue;
      }
      break;
   }
   *negated_out = negated;
   return s;
}

enum {
   AGX_CONV_BALLOT_COND = AGX_CONV_NUM_KINDS,
};

static int
classify_convergent_mask_op(const struct agx_conv_state *st, nir_instr *instr,
                            nir_def **cond_out, bool *negated_out)
{
   if (instr->type != nir_instr_type_intrinsic)
      return -1;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_helper_invocation) {
      if (intr->def.num_components == 1 && intr->def.bit_size == 1)
         return AGX_CONV_LOAD_HELPER;
      return -1;
   }

   if (intr->def.num_components != 1 || intr->def.bit_size != 32)
      return -1;

   switch (intr->intrinsic) {
   case nir_intrinsic_first_invocation:
      return AGX_CONV_FIRST_INV;
   case nir_intrinsic_last_invocation:
      return AGX_CONV_LAST_INV;
   case nir_intrinsic_load_active_subgroup_count_agx:
      return AGX_CONV_ACTIVE_COUNT;
   case nir_intrinsic_ballot: {
      if (is_same_block_first_active_cond(intr))
         return AGX_CONV_FIRST_BIT;

      nir_def *raw_cond = intr->src[0].ssa;
      if (raw_cond->num_components != 1 || raw_cond->bit_size != 1)
         return -1;

      bool negated = false;
      nir_scalar s =
         strip_ballot_cond_nots(nir_scalar_resolved(raw_cond, 0), &negated);
      if (nir_scalar_is_const(s))
         return (nir_scalar_as_bool(s) ^ negated) ? AGX_CONV_BALLOT_TRUE : -1;

      if (s.def->num_components == 1 && s.def->bit_size == 1 && s.comp == 0) {
         nir_instr *def_i = nir_def_instr(s.def);
         if (st && def_i->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(def_i)->intrinsic ==
                nir_intrinsic_load_helper_invocation &&
             s.def->index < st->ssa_alloc &&
             st->helper_epoch_of[s.def->index] == st->cur_helper_epoch) {
            return negated ? AGX_CONV_BALLOT_NOT_HELPER
                           : AGX_CONV_BALLOT_HELPER;
         }

         if (cond_out && negated_out) {
            *cond_out = s.def;
            *negated_out = negated;
            return AGX_CONV_BALLOT_COND;
         }
      }
      return -1;
   }
   default:
      return -1;
   }
}

static bool
cf_list_clobbers_parent_mask(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr_clobbers_active_mask(instr))
               return true;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_clobbers_parent_mask(&nif->then_list) ||
             cf_list_clobbers_parent_mask(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop:
         return true;
      default:
         return true;
      }
   }
   return false;
}

static void
dynarray_append_unique_def(struct util_dynarray *arr, nir_def *def)
{
   util_dynarray_foreach(arr, nir_def *, existing) {
      if (*existing == def)
         return;
   }
   util_dynarray_append(arr, def);
}

static void
dynarray_append_unique_instr(struct util_dynarray *arr, nir_instr *instr)
{
   util_dynarray_foreach(arr, nir_instr *, existing) {
      if (*existing == instr)
         return;
   }
   util_dynarray_append(arr, instr);
}

static bool
alu_is_sub_one_of(const nir_alu_instr *alu, const nir_def *b)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;

   if (alu->op == nir_op_iadd) {
      for (unsigned i = 0; i < 2; ++i) {
         if (alu->src[i].src.ssa == b && alu->src[i].swizzle[0] == 0 &&
             nir_src_is_const(alu->src[1 - i].src) &&
             (uint32_t)nir_alu_src_as_uint(alu->src[1 - i]) == 0xffffffffu)
            return true;
      }
   } else if (alu->op == nir_op_isub) {
      if (alu->src[0].src.ssa == b && alu->src[0].swizzle[0] == 0 &&
          nir_src_is_const(alu->src[1].src) &&
          (uint32_t)nir_alu_src_as_uint(alu->src[1]) == 1u)
         return true;
   }
   return false;
}

static bool
alu_is_neg_of(const nir_alu_instr *alu, const nir_def *b)
{
   return alu->op == nir_op_ineg && alu->def.num_components == 1 &&
          alu->def.bit_size == 32 && alu->src[0].src.ssa == b &&
          alu->src[0].swizzle[0] == 0;
}

static void
collect_ballot_derived_ops(nir_def *b, struct util_dynarray *ctz_defs,
                           struct util_dynarray *popcnt_defs,
                           struct util_dynarray *msb_defs,
                           struct util_dynarray *lsb_defs,
                           struct util_dynarray *find_lsb_defs)
{
   nir_foreach_use(use, b) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu ||
          !nir_block_is_reachable(user->block))
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(user);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32)
         continue;

      if (alu->op == nir_op_bit_count && alu->src[0].swizzle[0] == 0) {
         if (popcnt_defs)
            dynarray_append_unique_def(popcnt_defs, &alu->def);
      } else if (alu->op == nir_op_ufind_msb && alu->src[0].swizzle[0] == 0) {
         if (msb_defs)
            dynarray_append_unique_def(msb_defs, &alu->def);
      } else if (alu->op == nir_op_find_lsb && alu->src[0].swizzle[0] == 0) {
         if (find_lsb_defs)
            dynarray_append_unique_def(find_lsb_defs, &alu->def);
      } else if (lsb_defs && alu->op == nir_op_iand) {
         /* Match lowered find_lsb: ufind_msb(iand(b, ineg(b))). */
         unsigned b_idx = (use == &alu->src[0].src) ? 0 : 1;
         if (alu->src[b_idx].swizzle[0] != 0 ||
             alu->src[1 - b_idx].swizzle[0] != 0)
            continue;
         nir_instr *other_i = nir_def_instr(alu->src[1 - b_idx].src.ssa);
         if (other_i->type != nir_instr_type_alu ||
             !alu_is_neg_of(nir_instr_as_alu(other_i), b))
            continue;

         nir_foreach_use(au, &alu->def) {
            if (nir_src_is_if(au))
               continue;
            nir_instr *msb_i = nir_src_use_instr(au);
            if (msb_i->type != nir_instr_type_alu ||
                !nir_block_is_reachable(msb_i->block))
               continue;
            nir_alu_instr *msb = nir_instr_as_alu(msb_i);
            if (msb->op == nir_op_ufind_msb && msb->def.num_components == 1 &&
                msb->def.bit_size == 32 && msb->src[0].swizzle[0] == 0)
               dynarray_append_unique_def(lsb_defs, &msb->def);
         }
      } else if (ctz_defs && alu->op == nir_op_inot &&
                 alu->src[0].swizzle[0] == 0) {
         /* Match bit_count(iand(inot(b), iadd(b, -1))). */
         nir_foreach_use(nu, &alu->def) {
            if (nir_src_is_if(nu))
               continue;
            nir_instr *and_i = nir_src_use_instr(nu);
            if (and_i->type != nir_instr_type_alu ||
                !nir_block_is_reachable(and_i->block))
               continue;
            nir_alu_instr *and_alu = nir_instr_as_alu(and_i);
            if (and_alu->op != nir_op_iand ||
                and_alu->def.num_components != 1 ||
                and_alu->def.bit_size != 32)
               continue;
            unsigned not_idx = (nu == &and_alu->src[0].src) ? 0 : 1;
            if (and_alu->src[not_idx].swizzle[0] != 0 ||
                and_alu->src[1 - not_idx].swizzle[0] != 0)
               continue;
            nir_instr *other_i = nir_def_instr(and_alu->src[1 - not_idx].src.ssa);
            if (other_i->type != nir_instr_type_alu ||
                !alu_is_sub_one_of(nir_instr_as_alu(other_i), b))
               continue;

            nir_foreach_use(au, &and_alu->def) {
               if (nir_src_is_if(au))
                  continue;
               nir_instr *bc_i = nir_src_use_instr(au);
               if (bc_i->type != nir_instr_type_alu ||
                   !nir_block_is_reachable(bc_i->block))
                  continue;
               nir_alu_instr *bc = nir_instr_as_alu(bc_i);
               if (bc->op == nir_op_bit_count && bc->def.num_components == 1 &&
                   bc->def.bit_size == 32 && bc->src[0].swizzle[0] == 0)
                  dynarray_append_unique_def(ctz_defs, &bc->def);
            }
         }
      }
   }
}

static nir_cursor
ballot_derived_cursor(nir_intrinsic_instr *canon,
                      struct util_dynarray *derived_defs)
{
   nir_block *lca = NULL;
   util_dynarray_foreach(derived_defs, nir_def *, d) {
      nir_block *blk = nir_def_instr(*d)->block;
      lca = lca ? nir_dominance_lca(lca, blk) : blk;
   }

   if (!lca || lca == canon->instr.block ||
       !nir_block_dominates(canon->instr.block, lca) ||
       nir_block_ends_in_jump(lca))
      return nir_after_instr(&canon->instr);

   nir_instr *earliest = NULL;
   util_dynarray_foreach(derived_defs, nir_def *, d) {
      nir_instr *di = nir_def_instr(*d);
      if (di->block == lca && (!earliest || di->index < earliest->index))
         earliest = di;
   }

   return earliest ? nir_before_instr(earliest)
                   : nir_after_block_before_jump(lca);
}

static bool
def_in_dynarray(const struct util_dynarray *arr, const nir_def *def)
{
   util_dynarray_foreach(arr, nir_def *, existing) {
      if (*existing == def)
         return true;
   }
   return false;
}

static bool
is_zero_cmp_of(const nir_instr *instr, const nir_def *val, bool *is_eq_out)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if ((alu->op != nir_op_ieq && alu->op != nir_op_ine) ||
       alu->def.num_components != 1 || alu->def.bit_size != 1)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      if (alu->src[i].src.ssa == val && alu->src[i].swizzle[0] == 0 &&
          nir_src_is_const(alu->src[1 - i].src) &&
          nir_alu_src_as_uint(alu->src[1 - i]) == 0) {
         if (is_eq_out)
            *is_eq_out = (alu->op == nir_op_ieq);
         return true;
      }
   }
   return false;
}

static bool
all_uses_are_zero_cmp(nir_def *def)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;
      if (!is_zero_cmp_of(nir_src_use_instr(use), def, NULL))
         return false;
   }
   return true;
}

static bool
is_dead_isolate_and_for_lsb(nir_alu_instr *alu, const nir_def *b,
                            const struct util_dynarray *lsb_defs)
{
   if (alu->op != nir_op_iand || alu->def.num_components != 1 ||
       alu->def.bit_size != 32)
      return false;

   bool matches = false;
   for (unsigned i = 0; i < 2; ++i) {
      if (alu->src[i].src.ssa == b && alu->src[i].swizzle[0] == 0 &&
          alu->src[1 - i].swizzle[0] == 0) {
         nir_instr *other_i = nir_def_instr(alu->src[1 - i].src.ssa);
         if (other_i->type == nir_instr_type_alu &&
             alu_is_neg_of(nir_instr_as_alu(other_i), b)) {
            matches = true;
            break;
         }
      }
   }
   if (!matches)
      return false;

   nir_foreach_use_including_if(use, &alu->def) {
      if (nir_src_is_if(use))
         return false;
      nir_def *udef = nir_instr_def(nir_src_use_instr(use));
      if (!udef || !def_in_dynarray(lsb_defs, udef))
         return false;
   }
   return true;
}

/*
 * Check whether every use of a canonical 32-bit ballot mask outside its
 * bit-scan consumers (ufind_msb(b & -b)) is purely a zero/nonzero test
 * (ieq/ine against 0, or umin(b, x) whose only uses are zero tests).
 *
 * Since ufind_msb(b & -b) is -1 (< 0) iff b == 0 and in [0, 31] (>= 0) iff
 * b != 0, rewriting those zero tests onto the bit-scan result kills the
 * 32-bit ballot mask immediately after the bit scan, halving live register
 * pressure across long uniform-branch chains at identical instruction count.
 */
static bool
can_kill_ballot_via_lsb(nir_def *ballot_def,
                        const struct util_dynarray *lsb_defs,
                        struct util_dynarray *zero_cmps,
                        struct util_dynarray *zero_umins)
{
   nir_foreach_use_including_if(use, ballot_def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(user);

      if (is_dead_isolate_and_for_lsb(alu, ballot_def, lsb_defs))
         continue;

      if (alu_is_neg_of(alu, ballot_def)) {
         bool all_dead_and = true;
         nir_foreach_use_including_if(nu, &alu->def) {
            if (nir_src_is_if(nu)) {
               all_dead_and = false;
               break;
            }
            nir_instr *and_i = nir_src_use_instr(nu);
            if (and_i->type != nir_instr_type_alu ||
                !is_dead_isolate_and_for_lsb(nir_instr_as_alu(and_i),
                                             ballot_def, lsb_defs)) {
               all_dead_and = false;
               break;
            }
         }
         if (all_dead_and)
            continue;
         return false;
      }

      if (is_zero_cmp_of(user, ballot_def, NULL)) {
         dynarray_append_unique_instr(zero_cmps, user);
         continue;
      }

      if (alu->op == nir_op_umin && alu->def.num_components == 1 &&
          alu->def.bit_size == 32 && all_uses_are_zero_cmp(&alu->def)) {
         unsigned b_idx = (use == &alu->src[0].src) ? 0 : 1;
         if (alu->src[b_idx].src.ssa == ballot_def &&
             alu->src[b_idx].swizzle[0] == 0 &&
             alu->src[1 - b_idx].src.ssa != ballot_def &&
             alu->src[1 - b_idx].swizzle[0] == 0) {
            dynarray_append_unique_instr(zero_umins, user);
            continue;
         }
      }

      return false;
   }

   return util_dynarray_num_elements(zero_cmps, nir_instr *) > 0 ||
          util_dynarray_num_elements(zero_umins, nir_instr *) > 0;
}

static void
rewrite_ballot_zero_tests_to_lsb(struct agx_conv_state *st, nir_builder *b,
                                 nir_def *ballot_def, nir_def *canon_lsb,
                                 struct util_dynarray *zero_cmps,
                                 struct util_dynarray *zero_umins)
{
   util_dynarray_foreach(zero_cmps, nir_instr *, ip) {
      nir_alu_instr *cmp = nir_instr_as_alu(*ip);
      bool is_eq = false;
      ASSERTED bool ok = is_zero_cmp_of(*ip, ballot_def, &is_eq);
      assert(ok);

      b->cursor = nir_before_instr(&cmp->instr);
      nir_def *rep = is_eq ? nir_ilt_imm(b, canon_lsb, 0)
                           : nir_ige_imm(b, canon_lsb, 0);
      nir_def_rewrite_uses(&cmp->def, rep);
      dynarray_append_unique_instr(&st->dead_instrs, &cmp->instr);
      st->progress = true;
   }

   util_dynarray_foreach(zero_umins, nir_instr *, ip) {
      nir_alu_instr *umin = nir_instr_as_alu(*ip);
      unsigned other_idx = (umin->src[0].src.ssa == ballot_def) ? 1 : 0;

      b->cursor = nir_before_instr(&umin->instr);
      nir_def *other = nir_channel(b, umin->src[other_idx].src.ssa,
                                   umin->src[other_idx].swizzle[0]);
      /* canon_lsb is in [0, 31] iff ballot != 0 and UINT32_MAX iff ballot == 0,
       * so unsigned (canon_lsb < 32 ? other : 0) preserves the exact zero-ness
       * of umin(ballot, other) in one icmpsel without nir_opt_algebraic
       * splitting ieq(bcsel(...), 0) back into two instructions. */
      nir_def *rep =
         nir_bounds_lt_agx(b, other, canon_lsb, nir_imm_int(b, 32));
      nir_def_rewrite_uses(&umin->def, rep);
      dynarray_append_unique_instr(&st->dead_instrs, &umin->instr);
      st->progress = true;
   }
}

static void
dedup_ballot_derived_ops(struct agx_conv_state *st, nir_builder *b,
                         nir_intrinsic_instr *canon, bool allow_ctz_popcnt)
{
   struct util_dynarray ctz_defs, popcnt_defs, msb_defs, lsb_defs, find_lsb_defs;
   util_dynarray_init(&ctz_defs, NULL);
   util_dynarray_init(&popcnt_defs, NULL);
   util_dynarray_init(&msb_defs, NULL);
   util_dynarray_init(&lsb_defs, NULL);
   util_dynarray_init(&find_lsb_defs, NULL);

   collect_ballot_derived_ops(&canon->def,
                              allow_ctz_popcnt ? &ctz_defs : NULL,
                              allow_ctz_popcnt ? &popcnt_defs : NULL,
                              &msb_defs, &lsb_defs, &find_lsb_defs);

   if (util_dynarray_num_elements(&ctz_defs, nir_def *) >= 2) {
      b->cursor = ballot_derived_cursor(canon, &ctz_defs);
      nir_def *canon_ctz = nir_bit_count(
         b, nir_iand(b, nir_inot(b, &canon->def),
                     nir_iadd_imm(b, &canon->def, -1)));
      util_dynarray_foreach(&ctz_defs, nir_def *, d) {
         nir_def_rewrite_uses(*d, canon_ctz);
         dynarray_append_unique_instr(&st->dead_instrs, nir_def_instr(*d));
      }
      st->progress = true;
   }

   if (util_dynarray_num_elements(&popcnt_defs, nir_def *) >= 2) {
      b->cursor = ballot_derived_cursor(canon, &popcnt_defs);
      nir_def *canon_pop = nir_bit_count(b, &canon->def);
      util_dynarray_foreach(&popcnt_defs, nir_def *, d) {
         nir_def_rewrite_uses(*d, canon_pop);
         dynarray_append_unique_instr(&st->dead_instrs, nir_def_instr(*d));
      }
      st->progress = true;
   }

   if (util_dynarray_num_elements(&msb_defs, nir_def *) >= 2) {
      b->cursor = ballot_derived_cursor(canon, &msb_defs);
      nir_def *canon_msb = nir_ufind_msb(b, &canon->def);
      util_dynarray_foreach(&msb_defs, nir_def *, d) {
         nir_def_rewrite_uses(*d, canon_msb);
         dynarray_append_unique_instr(&st->dead_instrs, nir_def_instr(*d));
      }
      st->progress = true;
   }

   if (util_dynarray_num_elements(&lsb_defs, nir_def *) >= 2) {
      struct util_dynarray zero_cmps, zero_umins;
      util_dynarray_init(&zero_cmps, NULL);
      util_dynarray_init(&zero_umins, NULL);

      const bool kill_ballot = can_kill_ballot_via_lsb(
         &canon->def, &lsb_defs, &zero_cmps, &zero_umins);

      b->cursor = kill_ballot ? nir_after_instr(&canon->instr)
                              : ballot_derived_cursor(canon, &lsb_defs);
      nir_def *canon_iso =
         nir_iand(b, &canon->def, nir_ineg(b, &canon->def));
      nir_def *canon_lsb = nir_ufind_msb(b, canon_iso);
      util_dynarray_foreach(&lsb_defs, nir_def *, d) {
         nir_def_rewrite_uses(*d, canon_lsb);
         dynarray_append_unique_instr(&st->dead_instrs, nir_def_instr(*d));
      }
      if (kill_ballot) {
         rewrite_ballot_zero_tests_to_lsb(st, b, &canon->def, canon_lsb,
                                          &zero_cmps, &zero_umins);
      }
      util_dynarray_fini(&zero_cmps);
      util_dynarray_fini(&zero_umins);
      st->progress = true;
   }

   if (util_dynarray_num_elements(&find_lsb_defs, nir_def *) >= 2) {
      b->cursor = ballot_derived_cursor(canon, &find_lsb_defs);
      nir_def *canon_flsb = nir_find_lsb(b, &canon->def);
      util_dynarray_foreach(&find_lsb_defs, nir_def *, d) {
         nir_def_rewrite_uses(*d, canon_flsb);
         dynarray_append_unique_instr(&st->dead_instrs, nir_def_instr(*d));
      }
      st->progress = true;
   }

   util_dynarray_fini(&ctz_defs);
   util_dynarray_fini(&popcnt_defs);
   util_dynarray_fini(&msb_defs);
   util_dynarray_fini(&lsb_defs);
   util_dynarray_fini(&find_lsb_defs);
}

static void
init_conv_epoch(struct agx_conv_epoch *e)
{
   for (unsigned k = 0; k < AGX_CONV_NUM_KINDS; ++k)
      util_dynarray_init(&e->occ[k], NULL);
   util_dynarray_init(&e->cond_ballots, NULL);
}

static void
clear_conv_cond_ballots(struct agx_conv_epoch *e)
{
   util_dynarray_foreach(&e->cond_ballots, struct agx_conv_cond_ballot, g) {
      util_dynarray_fini(&g->occs);
   }
   util_dynarray_clear(&e->cond_ballots);
}

static void
fini_conv_epoch(struct agx_conv_epoch *e)
{
   for (unsigned k = 0; k < AGX_CONV_NUM_KINDS; ++k)
      util_dynarray_fini(&e->occ[k]);
   clear_conv_cond_ballots(e);
   util_dynarray_fini(&e->cond_ballots);
}

static void
append_cond_ballot(struct agx_conv_epoch *e, nir_def *cond, bool negated,
                   nir_intrinsic_instr *intr)
{
   util_dynarray_foreach(&e->cond_ballots, struct agx_conv_cond_ballot, g) {
      if (g->cond == cond && g->negated == negated) {
         util_dynarray_append(&g->occs, intr);
         return;
      }
   }

   struct agx_conv_cond_ballot g = {
      .cond = cond,
      .negated = negated,
   };
   util_dynarray_init(&g.occs, NULL);
   util_dynarray_append(&g.occs, intr);
   util_dynarray_append(&e->cond_ballots, g);
}

static void
flush_conv_epoch(struct agx_conv_state *st, struct agx_conv_epoch *e)
{
   nir_builder b = nir_builder_create(st->impl);
   nir_intrinsic_instr *epoch_helper = NULL;

   for (unsigned k = 0; k < AGX_CONV_NUM_KINDS; ++k) {
      const unsigned n =
         util_dynarray_num_elements(&e->occ[k], nir_intrinsic_instr *);
      const bool is_ballot =
         k == AGX_CONV_BALLOT_TRUE || k == AGX_CONV_FIRST_BIT ||
         k == AGX_CONV_BALLOT_HELPER || k == AGX_CONV_BALLOT_NOT_HELPER;

      if (n == 0)
         continue;

      nir_intrinsic_instr **occs = util_dynarray_begin(&e->occ[k]);
      if (n == 1) {
         if (k == AGX_CONV_LOAD_HELPER)
            epoch_helper = occs[0];
         else if (is_ballot)
            dedup_ballot_derived_ops(st, &b, occs[0], k != AGX_CONV_FIRST_BIT);
         util_dynarray_clear(&e->occ[k]);
         continue;
      }

      nir_block *lca = occs[0]->instr.block;
      for (unsigned i = 1; i < n; ++i)
         lca = nir_dominance_lca(lca, occs[i]->instr.block);
      if (!lca) {
         util_dynarray_clear(&e->occ[k]);
         continue;
      }

      /* Prefer an existing occurrence already in the dominance LCA (picking
       * the earliest by instruction index) to avoid any speculation. */
      nir_intrinsic_instr *canon = NULL;
      for (unsigned i = 0; i < n; ++i) {
         if (occs[i]->instr.block == lca &&
             (!canon || occs[i]->instr.index < canon->instr.index))
            canon = occs[i];
      }

      if (!canon) {
         /* Avoid speculating load_helper_invocation across distant branches
          * unless an existing load already dominates the LCA; ballot(!helper)
          * still emits its own local helper load at the ballot LCA. */
         if (k == AGX_CONV_LOAD_HELPER || nir_block_ends_in_jump(lca)) {
            util_dynarray_clear(&e->occ[k]);
            continue;
         }
         b.cursor = nir_after_block_before_jump(lca);
         nir_def *def = NULL;
         switch ((enum agx_conv_kind)k) {
         case AGX_CONV_FIRST_INV:
            def = nir_first_invocation(&b);
            break;
         case AGX_CONV_LAST_INV:
            def = nir_last_invocation(&b);
            break;
         case AGX_CONV_BALLOT_TRUE:
            def = nir_ballot(&b, 1, 32, nir_imm_true(&b));
            break;
         case AGX_CONV_FIRST_BIT: {
            nir_def *rank = nir_load_active_subgroup_invocation_agx(&b, 16);
            def = nir_ballot(&b, 1, 32, nir_ieq_imm(&b, rank, 0));
            break;
         }
         case AGX_CONV_ACTIVE_COUNT:
            def = nir_load_active_subgroup_count_agx(&b, 32);
            break;
         case AGX_CONV_BALLOT_HELPER:
         case AGX_CONV_BALLOT_NOT_HELPER: {
            nir_def *helper =
               (epoch_helper &&
                nir_block_dominates(epoch_helper->instr.block, lca))
                  ? &epoch_helper->def
                  : nir_load_helper_invocation(&b, 1);
            nir_def *pred =
               (k == AGX_CONV_BALLOT_NOT_HELPER) ? nir_inot(&b, helper) : helper;
            def = nir_ballot(&b, 1, 32, pred);
            break;
         }
         default:
            UNREACHABLE("invalid convergent mask kind");
         }
         canon = nir_def_as_intrinsic(def);
      }

      if (k == AGX_CONV_LOAD_HELPER)
         epoch_helper = canon;

      for (unsigned i = 0; i < n; ++i) {
         if (occs[i] == canon)
            continue;
         nir_def_rewrite_uses(&occs[i]->def, &canon->def);
         dynarray_append_unique_instr(&st->dead_instrs, &occs[i]->instr);
         st->progress = true;
      }

      if (is_ballot)
         dedup_ballot_derived_ops(st, &b, canon, k != AGX_CONV_FIRST_BIT);

      util_dynarray_clear(&e->occ[k]);
   }

   /* General per-SSA ballot(cond) / ballot(inot(cond)) CSE within the epoch. */
   util_dynarray_foreach(&e->cond_ballots, struct agx_conv_cond_ballot, g) {
      const unsigned n =
         util_dynarray_num_elements(&g->occs, nir_intrinsic_instr *);
      if (n == 0)
         continue;

      nir_intrinsic_instr **occs = util_dynarray_begin(&g->occs);
      if (n == 1) {
         dedup_ballot_derived_ops(st, &b, occs[0], true);
         continue;
      }

      nir_block *lca = occs[0]->instr.block;
      for (unsigned i = 1; i < n; ++i)
         lca = nir_dominance_lca(lca, occs[i]->instr.block);
      if (!lca)
         continue;

      nir_intrinsic_instr *canon = NULL;
      for (unsigned i = 0; i < n; ++i) {
         if (occs[i]->instr.block == lca &&
             (!canon || occs[i]->instr.index < canon->instr.index))
            canon = occs[i];
      }

      if (!canon) {
         nir_block *cond_blk = nir_def_instr(g->cond)->block;
         if (nir_block_ends_in_jump(lca) ||
             !nir_block_dominates(cond_blk, lca))
            continue;
         b.cursor = nir_after_block_before_jump(lca);
         nir_def *pred = g->negated ? nir_inot(&b, g->cond) : g->cond;
         canon = nir_def_as_intrinsic(nir_ballot(&b, 1, 32, pred));
      }

      for (unsigned i = 0; i < n; ++i) {
         if (occs[i] == canon)
            continue;
         nir_def_rewrite_uses(&occs[i]->def, &canon->def);
         dynarray_append_unique_instr(&st->dead_instrs, &occs[i]->instr);
         st->progress = true;
      }

      dedup_ballot_derived_ops(st, &b, canon, true);
   }

   clear_conv_cond_ballots(e);
}

static void
walk_convergent_cf_list(struct agx_conv_state *st, struct exec_list *cf_list,
                        struct agx_conv_epoch *inherited)
{
   struct agx_conv_epoch local;
   struct agx_conv_epoch *epoch = inherited;
   if (!epoch) {
      init_conv_epoch(&local);
      epoch = &local;
   }

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         if (!nir_block_is_reachable(block))
            break;
         nir_foreach_instr_safe(instr, block) {
            if (instr_clobbers_active_mask(instr)) {
               flush_conv_epoch(st, epoch);
               st->cur_helper_epoch++;
               continue;
            }
            nir_def *cond = NULL;
            bool negated = false;
            int kind = classify_convergent_mask_op(st, instr, &cond, &negated);
            if (kind == AGX_CONV_BALLOT_COND) {
               append_cond_ballot(epoch, cond, negated,
                                  nir_instr_as_intrinsic(instr));
            } else if (kind >= 0) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (kind == AGX_CONV_LOAD_HELPER &&
                   intr->def.index < st->ssa_alloc) {
                  st->helper_epoch_of[intr->def.index] = st->cur_helper_epoch;
               }
               util_dynarray_append(&epoch->occ[kind], intr);
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         const bool clobbers = cf_list_clobbers_parent_mask(&nif->then_list) ||
                               cf_list_clobbers_parent_mask(&nif->else_list);
         if (!clobbers && !nir_src_is_divergent(&nif->condition)) {
            /* Uniform branch with no active-mask clobbers: both arms observe
             * the exact same execution mask as the enclosing epoch. */
            walk_convergent_cf_list(st, &nif->then_list, epoch);
            walk_convergent_cf_list(st, &nif->else_list, epoch);
         } else if (clobbers) {
            flush_conv_epoch(st, epoch);
            st->cur_helper_epoch++;
            walk_convergent_cf_list(st, &nif->then_list, NULL);
            st->cur_helper_epoch++;
            walk_convergent_cf_list(st, &nif->else_list, NULL);
            st->cur_helper_epoch++;
         } else {
            /* Non-clobbering divergent branch: each arm runs in its own
             * independent epoch, while the parent epoch and helper status
             * remain valid across reconvergence. */
            walk_convergent_cf_list(st, &nif->then_list, NULL);
            walk_convergent_cf_list(st, &nif->else_list, NULL);
         }
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         flush_conv_epoch(st, epoch);
         st->cur_helper_epoch++;
         walk_convergent_cf_list(st, &loop->body, NULL);
         if (nir_loop_has_continue_construct(loop)) {
            st->cur_helper_epoch++;
            walk_convergent_cf_list(st, &loop->continue_list, NULL);
         }
         st->cur_helper_epoch++;
         break;
      }
      default:
         flush_conv_epoch(st, epoch);
         st->cur_helper_epoch++;
         break;
      }
   }

   if (!inherited) {
      flush_conv_epoch(st, epoch);
      fini_conv_epoch(&local);
   }
}

static bool
cf_list_supports_divergence_analysis(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         if (nir_block_ends_in_jump(block)) {
            nir_jump_type jt =
               nir_instr_as_jump(nir_block_last_instr(block))->type;
            if (jt == nir_jump_return || jt == nir_jump_goto ||
                jt == nir_jump_goto_if)
               return false;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!cf_list_supports_divergence_analysis(&nif->then_list) ||
             !cf_list_supports_divergence_analysis(&nif->else_list))
            return false;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_continue_construct(loop) ||
             !cf_list_supports_divergence_analysis(&loop->body))
            return false;
         break;
      }
      default:
         return false;
      }
   }
   return true;
}

bool
agx_nir_opt_convergent_ballot(nir_shader *s)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      if (!impl->structured || impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      /* Fast early-out: skip dominance/divergence work unless at least one
       * mask-only query kind appears twice, two 32-bit ballots exist, or a
       * single 32-bit ballot has multiple uses (which may carry duplicate
       * derived ops across uniform branches). */
      unsigned counts[AGX_CONV_NUM_KINDS] = {0};
      unsigned ballot_count = 0;
      bool has_candidate = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_ballot &&
                intr->def.num_components == 1 && intr->def.bit_size == 32) {
               if (++ballot_count >= 2 ||
                   (!list_is_empty(&intr->def.uses) &&
                    !list_is_singular(&intr->def.uses))) {
                  has_candidate = true;
                  break;
               }
               continue;
            }
            int kind = classify_convergent_mask_op(NULL, instr, NULL, NULL);
            if (kind >= 0 && ++counts[kind] >= 2) {
               has_candidate = true;
               break;
            }
         }
         if (has_candidate)
            break;
      }

      if (!has_candidate) {
         nir_no_progress(impl);
         continue;
      }

      /* nir_divergence_analysis() asserts on nir_jump_return, goto/goto_if,
       * and loop continue constructs (for example, standalone SPIR-V callers
       * running agx_preprocess_nir() before nir_lower_returns /
       * nir_opt_dead_cf). Bail out cleanly until those are lowered. */
      if (!cf_list_supports_divergence_analysis(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_index_ssa_defs(impl);
      nir_metadata_require(impl, nir_metadata_dominance |
                                    nir_metadata_dominance_lca |
                                    nir_metadata_divergence |
                                    nir_metadata_instr_index);

      uint32_t *helper_epoch_of =
         calloc(impl->ssa_alloc, sizeof(*helper_epoch_of));
      if (!helper_epoch_of) {
         nir_no_progress(impl);
         continue;
      }

      struct agx_conv_state st = {
         .impl = impl,
         .helper_epoch_of = helper_epoch_of,
         .ssa_alloc = impl->ssa_alloc,
         .cur_helper_epoch = 1,
         .progress = false,
      };
      util_dynarray_init(&st.dead_instrs, NULL);

      walk_convergent_cf_list(&st, &impl->body, NULL);

      util_dynarray_foreach(&st.dead_instrs, nir_instr *, ip) {
         nir_instr *dead = *ip;
         nir_def *def = nir_instr_def(dead);
         if (!def || list_is_empty(&def->uses))
            nir_instr_remove(dead);
      }
      util_dynarray_fini(&st.dead_instrs);
      free(helper_epoch_of);

      progress |= nir_progress(st.progress, impl, nir_metadata_control_flow);
   }

   return progress;
}

bool
agx_nir_lower_subgroups_m5(nir_shader *s, bool native_shuffle_xor,
                           bool native_float_minmax)
{
   struct agx_subgroup_lower_options agx_options =
      agx_subgroup_options_for_target(s, false, true, false);
   agx_options.native_shuffle_xor &= native_shuffle_xor;
   agx_options.m5_float_minmax &= native_float_minmax;
   agx_options.g17p_clustered_float &= native_float_minmax;
   return agx_nir_lower_subgroups_internal(s, agx_options);
}

static bool
dynamic_shuffle_xor_filter(const nir_intrinsic_instr *intr, const void *data)
{
   return is_native_relative_shuffle(intr) &&
          !has_native_relative_shuffle_delta(intr);
}

/*
 * Lower the shuffles agx_nir_lower_subgroups_m5() kept whose mask did not
 * become a constant the instruction can hold.
 */
bool
agx_nir_lower_dynamic_shuffle_xor(nir_shader *s)
{
   const struct agx_subgroup_lower_options agx_options = {0};
   const nir_lower_subgroups_options opts = {
      .filter = dynamic_shuffle_xor_filter,
      .lower_relative_shuffle = true,
      .ballot_components = 1,
      .ballot_bit_size = 32,
      .subgroup_size = 32,
   };

   if (!nir_lower_subgroups(s, &opts))
      return false;

   nir_shader_intrinsics_pass(s, lower, nir_metadata_control_flow,
                              (void *)&agx_options);
   return true;
}

#ifndef NDEBUG
/* Report whether agx_nir_lower_subgroups_for_target() would lower `intr` as a
 * required legalization (excluding the optional popcount(ballot(true))
 * peephole). Used by agx_assert_post_lower_invariants() so the post-lower fast
 * path asserts against the lowering's own options and filter instead of a
 * hand-written intrinsic list that falsely rejects native 1x32 ballot / scalar
 * quad ops.
 */
bool
agx_nir_subgroup_intrinsic_needs_lowering(const nir_shader *s,
                                          const nir_intrinsic_instr *intr,
                                          bool g17p, bool m5, bool g18g)
{
   const struct agx_subgroup_lower_options agx_options =
      agx_subgroup_options_for_target(s, g17p, m5, g18g);

   /* Intrinsics lowered by AGX's own lower() pass (shared single switch). */
   if (lower_custom_subgroup_intrinsic(NULL, (nir_intrinsic_instr *)intr,
                                       &agx_options))
      return true;

   /* Zero-delta relative shuffles fold to identity in
    * lower_agx_clustered_and_rotate() even on targets with native relative
    * shuffles. */
   if ((intr->intrinsic == nir_intrinsic_shuffle_xor ||
        intr->intrinsic == nir_intrinsic_shuffle_up ||
        intr->intrinsic == nir_intrinsic_shuffle_down) &&
       (intr->def.bit_size == 8 || intr->def.bit_size == 16 ||
        intr->def.bit_size == 32) &&
       nir_src_is_const(intr->src[1]) && nir_src_as_uint(intr->src[1]) == 0)
      return true;

   /* Common nir_lower_subgroups() only touches intrinsics accepted by
    * lower_subgroup_filter(). */
   if (!lower_subgroup_filter(intr, &agx_options))
      return false;

   /* Keep in sync with nir_lower_subgroups_options in
    * agx_nir_lower_subgroups_internal() above (verified by the debug
    * self-check test in test-agx3-pso-compile-fastpath.c). */
   switch (intr->intrinsic) {
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_inverse_ballot:
   case nir_intrinsic_ballot_bitfield_extract:
   case nir_intrinsic_ballot_bit_count_reduce:
   case nir_intrinsic_ballot_find_lsb:
   case nir_intrinsic_ballot_find_msb:
   case nir_intrinsic_ballot_bit_count_exclusive:
   case nir_intrinsic_ballot_bit_count_inclusive:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_shuffle_up_intel:
   case nir_intrinsic_shuffle_down_intel:
   case nir_intrinsic_reduce:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_rotate:
   case nir_intrinsic_subgroup_partition_nv:
   case nir_intrinsic_partitioned_reduce_nv:
   case nir_intrinsic_partitioned_inclusive_scan_nv:
   case nir_intrinsic_partitioned_exclusive_scan_nv:
      return true;

   case nir_intrinsic_ballot:
      return intr->def.num_components != 1 || intr->def.bit_size != 32;

   case nir_intrinsic_read_invocation:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
      return intr->num_components > 1;

   default:
      return false;
   }
}
#endif
