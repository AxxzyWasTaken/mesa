/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <float.h>
#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
#include "util/u_dynarray.h"

/* Walk backwards from a group of bcsels sharing one condition. Only move a
 * producer once all consumers are in the arm (or strictly in sels[k]->src[side]
 * for this arm). Shared expressions stay in the original block, as do all
 * loads, subgroup operations and other non-ALU instructions.
 */
static bool
private_to_group_arm(nir_def *def, nir_instr **arm, unsigned count,
                     nir_alu_instr *const *sels, unsigned ngrp, unsigned side)
{
   if (nir_def_is_unused(def))
      return false;

   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *ui = nir_src_use_instr(use);
      bool ok = false;
      for (unsigned i = 0; i < count; ++i) {
         if (arm[i] == ui) {
            ok = true;
            break;
         }
      }
      if (ok)
         continue;

      for (unsigned k = 0; k < ngrp; ++k) {
         if (ui == &sels[k]->instr && use == &sels[k]->src[side].src) {
            ok = true;
            break;
         }
      }
      if (!ok)
         return false;
   }
   return true;
}

static bool
instr_in_group(const nir_instr *instr, nir_alu_instr *const *sels,
               unsigned ngrp)
{
   for (unsigned k = 0; k < ngrp; ++k) {
      if (instr == &sels[k]->instr)
         return true;
   }
   return false;
}

static bool
cond_used_by_if(const nir_def *cond)
{
   nir_foreach_use_including_if(use, cond) {
      if (nir_src_is_if(use))
         return true;
   }
   return false;
}

static bool
op_is_sfu(nir_op op)
{
   switch (op) {
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_fsin_agx:
   case nir_op_fsinc_agx3:
   case nir_op_fpow:
      return true;
   default:
      return false;
   }
}

static bool
block_in_loop(const nir_block *block)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

struct guard_arm_info {
   nir_instr *instrs[192];
   unsigned count;
   unsigned single_cost;   /* ffma/fmul/fadd count for 1-arm heuristic */
   unsigned two_arm_cost;  /* non-trivial ALU count for 2-arm heuristic */
   bool has_rcp;           /* frcp/frsq for 1-arm heuristic */
   bool has_sfu;           /* any SFU for 2-arm heuristic */
};

static void
account_arm_alu(struct guard_arm_info *info, const nir_alu_instr *alu,
                bool include_in_single)
{
   if (include_in_single) {
      info->has_rcp |= alu->op == nir_op_frcp || alu->op == nir_op_frsq;
      info->single_cost += alu->op == nir_op_ffma || alu->op == nir_op_fmul ||
                           alu->op == nir_op_fadd;
   }
   info->has_sfu |= op_is_sfu(alu->op);
   if (alu->op != nir_op_mov && alu->op != nir_op_fneg)
      info->two_arm_cost++;
}

static bool
collect_group_arm(nir_alu_instr *const *sels, unsigned ngrp, unsigned side,
                  struct guard_arm_info *info)
{
   memset(info, 0, sizeof(*info));

   nir_block *block = sels[0]->instr.block;
   bool has_root = false;
   for (unsigned k = 0; k < ngrp; ++k) {
      nir_def *value = sels[k]->src[side].src.ssa;
      nir_instr *root = nir_def_instr(value);
      if (value->num_components == 1 && value->bit_size == 32 &&
          value->divergent && root->block == block &&
          root->type == nir_instr_type_alu &&
          private_to_group_arm(value, NULL, 0, sels, ngrp, side)) {
         has_root = true;
         break;
      }
   }
   if (!has_root)
      return false;

   unsigned budget = 256;
   for (nir_instr *i = nir_instr_prev(&sels[ngrp - 1]->instr);
        i && budget && info->count < ARRAY_SIZE(info->instrs);
        i = nir_instr_prev(i), --budget) {
      if (i->type != nir_instr_type_alu || instr_in_group(i, sels, ngrp))
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(i);
      if (alu->def.num_components != 1 ||
          (alu->def.bit_size != 32 && alu->def.bit_size != 1))
         continue;

      bool is_single_root =
         ngrp == 1 && &alu->def == sels[0]->src[side].src.ssa;
      if (alu->def.bit_size == 1 && is_single_root)
         continue;
      if (is_single_root && !alu->def.divergent)
         continue;

      if (!private_to_group_arm(&alu->def, info->instrs, info->count, sels,
                                ngrp, side))
         continue;

      info->instrs[info->count++] = i;
      account_arm_alu(info, alu, !is_single_root);
   }

   return info->count > 0;
}

static bool
emit_guarded_group(nir_builder *b, nir_alu_instr *const *sels, unsigned ngrp,
                   struct guard_arm_info *arm_t, struct guard_arm_info *arm_f)
{
   b->cursor = nir_before_instr(&sels[ngrp - 1]->instr);
   nir_if *nif = nir_push_if(b, sels[0]->src[0].src.ssa);
   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);

   if (arm_t) {
      while (arm_t->count)
         nir_instr_move(nir_after_block(then_blk),
                        arm_t->instrs[--arm_t->count]);
   }
   if (arm_f) {
      while (arm_f->count)
         nir_instr_move(nir_after_block(else_blk),
                        arm_f->instrs[--arm_f->count]);
   }

   nir_pop_if(b, nif);

   for (unsigned k = 0; k < ngrp; ++k) {
      nir_def *result =
         nir_if_phi(b, sels[k]->src[1].src.ssa, sels[k]->src[2].src.ssa);
      nir_def_rewrite_uses(&sels[k]->def, result);
      nir_instr_remove(&sels[k]->instr);
   }
   return true;
}

static bool
guard_group(nir_builder *b, nir_alu_instr *const *sels, unsigned ngrp)
{
   bool any_distinct = false;
   for (unsigned k = 0; k < ngrp; ++k) {
      if (sels[k]->src[1].src.ssa != sels[k]->src[2].src.ssa) {
         any_distinct = true;
         break;
      }
   }
   if (!any_distinct)
      return false;

   nir_def *cond = sels[0]->src[0].src.ssa;
   const bool uniform_cond = !cond->divergent;

   struct guard_arm_info arm_t, arm_f;
   bool has_t = collect_group_arm(sels, ngrp, 1, &arm_t);
   bool has_f = collect_group_arm(sels, ngrp, 2, &arm_f);

   /* 2-arm guard: both arms own private ALU chains. */
   if (has_t && has_f && arm_t.count >= 2 && arm_f.count >= 2) {
      bool take_two = false;
      if (uniform_cond) {
         bool both_sfu = arm_t.has_sfu && arm_f.has_sfu;
         bool one_sfu_loop =
            block_in_loop(sels[0]->instr.block) &&
            (arm_t.has_sfu || arm_f.has_sfu) &&
            arm_t.two_arm_cost >= 5 && arm_f.two_arm_cost >= 5 &&
            (arm_t.two_arm_cost + arm_f.two_arm_cost >= 12);
         take_two = both_sfu || one_sfu_loop;
      } else {
         /* Divergent 2-arm guard: only worthwhile when both arms carry SFU
          * work and substantial ALU (e.g. FSR3 Accumulate initial-sample vs
          * steady-state RGB path), so coherent screen regions skip the untaken
          * arm via jmp_exec_none while cutting overlapping live ranges. */
         take_two = arm_t.has_sfu && arm_f.has_sfu &&
                    arm_t.two_arm_cost >= 12 && arm_f.two_arm_cost >= 12 &&
                    ((arm_t.two_arm_cost + arm_f.two_arm_cost >= 48) ||
                     cond_used_by_if(cond));
      }
      if (take_two)
         return emit_guarded_group(b, sels, ngrp, &arm_t, &arm_f);
   }

   /* 1-arm guard: one arm holds a heavy uniform-guarded SFU/FP chain. */
   if (uniform_cond) {
      if (has_t && arm_t.has_rcp && arm_t.single_cost >= 16)
         return emit_guarded_group(b, sels, ngrp, &arm_t, NULL);
      if (has_f && arm_f.has_rcp && arm_f.single_cost >= 16)
         return emit_guarded_group(b, sels, ngrp, NULL, &arm_f);
   }

   return false;
}

static bool
scalar_is_proven_nonneg_fp_impl(nir_scalar s, unsigned depth,
                                bool require_non_nan)
{
   if (depth == 0 || !s.def ||
       (s.def->bit_size != 16 && s.def->bit_size != 32))
      return false;
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      double v = nir_scalar_as_float(s);
      return isfinite(v) && v >= 0.0;
   }
   if (!nir_scalar_is_alu(s))
      return false;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   switch (alu->op) {
   case nir_op_fsat:
      /* AGX/NIR fsat clamps NaN to 0.0, so the result is in [0, 1] and non-NaN. */
      return true;
   case nir_op_fabs:
      return !require_non_nan;
   case nir_op_fmul: {
      if (require_non_nan)
         return false;
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      return nir_scalar_equal(a, b) ||
             (scalar_is_proven_nonneg_fp_impl(a, depth - 1, false) &&
              scalar_is_proven_nonneg_fp_impl(b, depth - 1, false));
   }
   case nir_op_fadd: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_proven_nonneg_fp_impl(a, depth - 1, require_non_nan) &&
             scalar_is_proven_nonneg_fp_impl(b, depth - 1, require_non_nan);
   }
   case nir_op_ffma: {
      if (require_non_nan)
         return false;
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      bool prod_nonneg = nir_scalar_equal(a, b) ||
                         (scalar_is_proven_nonneg_fp_impl(a, depth - 1, false) &&
                          scalar_is_proven_nonneg_fp_impl(b, depth - 1, false));
      return prod_nonneg && scalar_is_proven_nonneg_fp_impl(c, depth - 1, false);
   }
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      /* Under IEEE maxNum, fmax(NaN, -1.0) == -1.0. To prove fmax(a, b) >= 0,
       * either both operands must be non-negative (or NaN) OR at least one
       * operand must be both non-negative and non-NaN. */
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_proven_nonneg_fp_impl(a, depth - 1, true) ||
          scalar_is_proven_nonneg_fp_impl(b, depth - 1, true))
         return true;
      return !require_non_nan &&
             scalar_is_proven_nonneg_fp_impl(a, depth - 1, false) &&
             scalar_is_proven_nonneg_fp_impl(b, depth - 1, false);
   }
   case nir_op_bcsel: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 1);
      nir_scalar b = nir_scalar_chase_alu_src(s, 2);
      return scalar_is_proven_nonneg_fp_impl(a, depth - 1, require_non_nan) &&
             scalar_is_proven_nonneg_fp_impl(b, depth - 1, require_non_nan);
   }
   default:
      return false;
   }
}

static bool
scalar_is_proven_nonneg_fp(nir_scalar s, unsigned depth)
{
   return scalar_is_proven_nonneg_fp_impl(s, depth, false);
}

static bool
cond_proves_fp_guard(nir_scalar cond, nir_scalar s, bool want_true,
                     bool allow_nonzero_only, unsigned depth)
{
   if (depth == 0 || !cond.def)
      return false;

   cond = nir_scalar_chase_movs(cond);
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_alu_instr *calu = nir_def_as_alu(cond.def);
   switch (calu->op) {
   case nir_op_inot:
      return cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 0), s,
                                  !want_true, allow_nonzero_only, depth - 1);
   case nir_op_iand:
      if (!want_true)
         return false;
      return cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 0), s, true,
                                  allow_nonzero_only, depth - 1) ||
             cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 1), s, true,
                                  allow_nonzero_only, depth - 1);
   case nir_op_ior:
      if (want_true)
         return false;
      return cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 0), s, false,
                                  allow_nonzero_only, depth - 1) ||
             cond_proves_fp_guard(nir_scalar_chase_alu_src(cond, 1), s, false,
                                  allow_nonzero_only, depth - 1);
   case nir_op_flt: {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (want_true) {
         /* C < s with C >= 0 implies s > 0 (and non-NaN). */
         if (nir_scalar_equal(rhs, s) && nir_scalar_is_const(lhs)) {
            double cv = nir_scalar_as_float(lhs);
            return isfinite(cv) && cv >= 0.0;
         }
      } else if (allow_nonzero_only) {
         /* !(s < C) with C > 0 implies s >= C > 0 or NaN (safe directly on x,
          * but must not propagate through fmaxNum(a, 0.0)). */
         if (nir_scalar_equal(lhs, s) && nir_scalar_is_const(rhs)) {
            double cv = nir_scalar_as_float(rhs);
            return isfinite(cv) && cv > 0.0;
         }
      }
      return false;
   }
   case nir_op_fge: {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      if (want_true) {
         /* s >= C with C > 0 implies s > 0 (and non-NaN). */
         if (nir_scalar_equal(lhs, s) && nir_scalar_is_const(rhs)) {
            double cv = nir_scalar_as_float(rhs);
            return isfinite(cv) && cv > 0.0;
         }
      } else if (allow_nonzero_only) {
         /* !(C >= s) with C >= 0 implies s > C >= 0 or NaN (safe directly on x,
          * but must not propagate through fmaxNum(a, 0.0)). */
         if (nir_scalar_equal(rhs, s) && nir_scalar_is_const(lhs)) {
            double cv = nir_scalar_as_float(lhs);
            return isfinite(cv) && cv >= 0.0;
         }
      }
      return false;
   }
   case nir_op_feq:
   case nir_op_fneu: {
      nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      nir_scalar c = {0};
      if (nir_scalar_equal(lhs, s) && nir_scalar_is_const(rhs))
         c = rhs;
      else if (nir_scalar_equal(rhs, s) && nir_scalar_is_const(lhs))
         c = lhs;
      else
         return false;

      double cv = nir_scalar_as_float(c);
      if (!isfinite(cv))
         return false;

      const bool is_eq = (calu->op == nir_op_feq) ? want_true : !want_true;
      if (is_eq)
         return cv > 0.0 || (allow_nonzero_only && cv != 0.0);
      return allow_nonzero_only && cv == 0.0;
   }
   default:
      return false;
   }
}

static bool
enclosing_if_proves_guard(nir_scalar s, const nir_block *use_block,
                          bool allow_nonzero_only)
{
   const nir_cf_node *child = &use_block->cf_node;
   for (const nir_cf_node *p = child->parent; p; child = p, p = p->parent) {
      if (p->type != nir_cf_node_if)
         continue;
      const nir_if *nif = nir_cf_node_as_if(p);
      bool in_then = false;
      bool in_else = false;
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
         if (n == child) {
            in_then = true;
            break;
         }
      }
      if (!in_then) {
         foreach_list_typed(nir_cf_node, n, node, &nif->else_list) {
            if (n == child) {
               in_else = true;
               break;
            }
         }
      }
      if (!in_then && !in_else)
         continue;

      nir_scalar cond = nir_get_scalar(nif->condition.ssa, 0);
      if (cond_proves_fp_guard(cond, s, in_then, allow_nonzero_only, 4))
         return true;
   }
   return false;
}

/* Whether an fp16/fp32 scalar `s` is statically proven strictly positive
 * (> 0.0, non-NaN) at `use_block`. */
static bool
scalar_is_proven_positive_at(nir_scalar s, const nir_block *use_block,
                             unsigned depth)
{
   if (depth == 0 || !s.def ||
       (s.def->bit_size != 16 && s.def->bit_size != 32))
      return false;
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      double v = nir_scalar_as_float(s);
      return isfinite(v) && v > 0.0;
   }

   if (nir_scalar_is_alu(s)) {
      nir_alu_instr *alu = nir_def_as_alu(s.def);
      switch (alu->op) {
      case nir_op_fmax:
      case nir_op_fmax_agx: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (scalar_is_proven_positive_at(a, use_block, depth - 1) ||
             scalar_is_proven_positive_at(b, use_block, depth - 1))
            return true;
         break;
      }
      case nir_op_fadd: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if ((scalar_is_proven_positive_at(a, use_block, depth - 1) &&
              scalar_is_proven_nonneg_fp(b, depth - 1)) ||
             (scalar_is_proven_positive_at(b, use_block, depth - 1) &&
              scalar_is_proven_nonneg_fp(a, depth - 1)))
            return true;
         break;
      }
      case nir_op_ffma: {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
         nir_scalar c = nir_scalar_chase_alu_src(s, 2);
         bool prod_nonneg = nir_scalar_equal(a, b) ||
                            (scalar_is_proven_nonneg_fp(a, depth - 1) &&
                             scalar_is_proven_nonneg_fp(b, depth - 1));
         if (prod_nonneg &&
             scalar_is_proven_positive_at(c, use_block, depth - 1))
            return true;
         break;
      }
      case nir_op_bcsel: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 1);
         nir_scalar b = nir_scalar_chase_alu_src(s, 2);
         if (scalar_is_proven_positive_at(a, use_block, depth - 1) &&
             scalar_is_proven_positive_at(b, use_block, depth - 1))
            return true;
         break;
      }
      default:
         break;
      }
   }

   return enclosing_if_proves_guard(s, use_block, false);
}

/* Whether an fp16/fp32 scalar `s` is statically proven non-zero at `use_block`,
 * so `x * frsq(x)` cannot hit `0.0 * Inf = NaN` (for x < 0 or NaN, both
 * fsqrt(x) and x * frsq(x) evaluate to NaN). */
static bool
scalar_is_proven_nonzero_at(nir_scalar s, const nir_block *use_block)
{
   if (scalar_is_proven_positive_at(s, use_block, 8))
      return true;
   s = nir_scalar_chase_movs(s);
   if (!s.def || (s.def->bit_size != 16 && s.def->bit_size != 32))
      return false;
   return enclosing_if_proves_guard(s, use_block, true);
}

static bool
instr_is_terminate(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_terminate || op == nir_intrinsic_terminate_if ||
          op == nir_intrinsic_demote || op == nir_intrinsic_demote_if;
}

struct rsq_entry {
   nir_alu_instr *alu;
   nir_scalar src;
   bool seen;
};

/* Eliminate redundant fsqrt(x) when frsq(x) already computes 1/sqrt(x) on the
 * same fast-math 32-bit float operand (either dominating fsqrt(x), or in the
 * same basic block with no intervening terminate/demote):
 *
 *   fsqrt(x)  ->  x * frsq(x)                      (when x > 0 is proven)
 *   fsqrt(x)  ->  (x == 0.0) ? 0.0 : x * frsq(x)   (safe for x == 0.0 / NaN / <0)
 *
 * Strictly requires nir_fp_fast_math on both fsqrt and frsq so exact /
 * preserve_inf / preserve_nan / preserve_signed_zero IEEE-754 tests are never
 * altered.
 */
static bool
dedup_sqrt_rsq_impl(nir_function_impl *impl)
{
   if (impl->function->is_preamble)
      return false;

   bool has_rsq = false;
   bool has_fsqrt = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 ||
             (alu->def.bit_size != 16 && alu->def.bit_size != 32) ||
             alu->fp_math_ctrl != nir_fp_fast_math)
            continue;
         if (alu->op == nir_op_frsq)
            has_rsq = true;
         else if (alu->op == nir_op_fsqrt)
            has_fsqrt = true;
         if (has_rsq && has_fsqrt)
            break;
      }
      if (has_rsq && has_fsqrt)
         break;
   }

   if (!has_rsq || !has_fsqrt)
      return false;

   nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_block_index);

   struct util_dynarray rsqs = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_frsq || alu->def.num_components != 1 ||
             (alu->def.bit_size != 16 && alu->def.bit_size != 32) ||
             alu->fp_math_ctrl != nir_fp_fast_math)
            continue;
         struct rsq_entry e = {
            .alu = alu,
            .src = nir_scalar_chase_movs(
               nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0])),
            .seen = false,
         };
         util_dynarray_append(&rsqs, e);
      }
   }

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_frsq) {
            util_dynarray_foreach(&rsqs, struct rsq_entry, e) {
               if (e->alu == alu) {
                  e->seen = true;
                  break;
               }
            }
            continue;
         }

         nir_alu_instr *sq = alu;
         if (sq->op != nir_op_fsqrt || sq->def.num_components != 1 ||
             (sq->def.bit_size != 16 && sq->def.bit_size != 32) ||
             sq->fp_math_ctrl != nir_fp_fast_math)
            continue;

         nir_scalar x = nir_scalar_chase_movs(
            nir_get_scalar(sq->src[0].src.ssa, sq->src[0].swizzle[0]));

         struct rsq_entry *match = NULL;
         bool needs_move = false;
         util_dynarray_foreach(&rsqs, struct rsq_entry, e) {
            if (e->alu->def.bit_size != sq->def.bit_size ||
                !nir_scalar_equal(e->src, x))
               continue;
            if (e->alu->instr.block == block) {
               if (e->seen) {
                  match = e;
                  needs_move = false;
                  break;
               }
               /* Same block, frsq appears after fsqrt: safe to move frsq
                * before fsqrt if no terminate/demote intervenes. */
               bool blocked = false;
               for (nir_instr *cur = nir_instr_next(instr);
                    cur && cur != &e->alu->instr; cur = nir_instr_next(cur)) {
                  if (instr_is_terminate(cur)) {
                     blocked = true;
                     break;
                  }
               }
               if (!blocked && !match) {
                  match = e;
                  needs_move = true;
               }
            } else if (nir_block_dominates(e->alu->instr.block, block)) {
               match = e;
               needs_move = false;
               break;
            }
         }

         if (!match)
            continue;

         if (needs_move) {
            /* Point moved frsq at fsqrt's already-available source so any
             * intermediate mov between fsqrt and frsq cannot break dominance. */
            if (match->alu->src[0].src.ssa != sq->src[0].src.ssa ||
                match->alu->src[0].swizzle[0] != sq->src[0].swizzle[0]) {
               nir_src_rewrite(&match->alu->src[0].src, sq->src[0].src.ssa);
               match->alu->src[0].swizzle[0] = sq->src[0].swizzle[0];
            }
            nir_instr_move(nir_before_instr(&sq->instr), &match->alu->instr);
            match->seen = true;
         }

         uint32_t saved_fp = b.fp_math_ctrl;
         b.fp_math_ctrl = nir_fp_fast_math;
         b.cursor = nir_before_instr(&sq->instr);

         nir_def *x_def = nir_mov_scalar(
            &b, nir_get_scalar(sq->src[0].src.ssa, sq->src[0].swizzle[0]));
         nir_def *prod = nir_fmul(&b, x_def, &match->alu->def);
         nir_def *rep;
         if (scalar_is_proven_nonzero_at(x, block)) {
            rep = prod;
         } else {
            nir_def *zero = nir_imm_floatN_t(&b, 0.0, sq->def.bit_size);
            nir_def *is_zero = nir_feq(&b, x_def, zero);
            rep = nir_bcsel(&b, is_zero, zero, prod);
         }
         b.fp_math_ctrl = saved_fp;

         nir_def_rewrite_uses(&sq->def, rep);
         nir_instr_remove(&sq->instr);
         progress = true;
      }
   }

   util_dynarray_fini(&rsqs);
   return progress;
}

bool
agx_nir_opt_dedup_sqrt_rsq(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (dedup_sqrt_rsq_impl(impl)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }
   return progress;
}

/* Match fast-math `sqrt(x)` in either direct `fsqrt(x)` form, zero-guarded
 * `bcsel(feq(x, 0), 0, fmul(x, frsq(x)))` form (produced by dedup_sqrt_rsq or
 * DXIL lowering), or bare `fmul(x, frsq(x))`. */
static bool
match_fast_sqrt_value(nir_scalar s, nir_scalar *x_out, bool *bare_rsq_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->def.num_components != 1 ||
       (alu->def.bit_size != 16 && alu->def.bit_size != 32))
      return false;

   if (alu->op == nir_op_fsqrt && alu->fp_math_ctrl == nir_fp_fast_math) {
      *x_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      *bare_rsq_out = false;
      return true;
   }

   if (alu->op == nir_op_fmul && alu->fp_math_ctrl == nir_fp_fast_math) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar rsq = i == 0 ? a : b;
         nir_scalar other = i == 0 ? b : a;
         if (nir_scalar_is_alu(rsq) && nir_scalar_alu_op(rsq) == nir_op_frsq &&
             nir_def_as_alu(rsq.def)->fp_math_ctrl == nir_fp_fast_math) {
            nir_scalar rx =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(rsq, 0));
            if (nir_scalar_equal(rx, other)) {
               *x_out = other;
               *bare_rsq_out = true;
               return true;
            }
         }
      }
      return false;
   }

   if (alu->op == nir_op_bcsel) {
      nir_scalar cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar vt = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      nir_scalar vf = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
      if (!nir_scalar_is_alu(cond))
         return false;
      nir_alu_instr *calu = nir_def_as_alu(cond.def);
      if (calu->op != nir_op_feq && calu->op != nir_op_fneu)
         return false;
      nir_scalar zero_arm = (calu->op == nir_op_feq) ? vt : vf;
      nir_scalar prod_arm = (calu->op == nir_op_feq) ? vf : vt;
      if (!nir_scalar_is_const(zero_arm) ||
          nir_scalar_as_float(zero_arm) != 0.0)
         return false;
      nir_scalar px;
      bool bare = false;
      if (!match_fast_sqrt_value(prod_arm, &px, &bare) || !bare)
         return false;
      nir_scalar c0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
      nir_scalar c1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
      bool cmp_zero =
         (nir_scalar_equal(c0, px) && nir_scalar_is_const(c1) &&
          nir_scalar_as_float(c1) == 0.0) ||
         (nir_scalar_equal(c1, px) && nir_scalar_is_const(c0) &&
          nir_scalar_as_float(c0) == 0.0);
      if (cmp_zero) {
         *x_out = px;
         *bare_rsq_out = false;
         return true;
      }
   }

   return false;
}

/* Fold threshold comparisons against sqrt(x):
 *   c < sqrt(x)  -> c*c < x   (exact IEEE for all x, including <0, NaN, +-Inf)
 *   sqrt(x) >= c -> x >= c*c  (exact IEEE for all x, including <0, NaN, +-Inf)
 *   sqrt(x) < c  -> x < c*c   (when x is proven >= 0)
 *   c >= sqrt(x) -> c*c >= x  (when x is proven >= 0)
 * Breaks the comparison's dependence on frsq(x)/fsqrt(x), enabling subsequent
 * bcsel ALU guarding to sink frsq(x) inside the guarded branch.
 */
static bool
opt_sqrt_cmp_to_sq_impl(nir_function_impl *impl)
{
   if (impl->function->is_preamble)
      return false;

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *cmp = nir_instr_as_alu(instr);
         if ((cmp->op != nir_op_flt && cmp->op != nir_op_fge) ||
             cmp->def.num_components != 1 ||
             (cmp->fp_math_ctrl & nir_fp_exact))
            continue;

         nir_scalar s0 = nir_scalar_chase_movs(
            nir_get_scalar(cmp->src[0].src.ssa, cmp->src[0].swizzle[0]));
         nir_scalar s1 = nir_scalar_chase_movs(
            nir_get_scalar(cmp->src[1].src.ssa, cmp->src[1].swizzle[0]));

         unsigned const_idx = 2;
         if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1))
            const_idx = 0;
         else if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0))
            const_idx = 1;
         else
            continue;

         nir_scalar sc = const_idx == 0 ? s0 : s1;
         nir_scalar sv = const_idx == 0 ? s1 : s0;
         unsigned bits = sv.def->bit_size;
         if (bits != 16 && bits != 32)
            continue;

         double c = nir_scalar_as_float(sc);
         if (!isfinite(c) || c < 0.0)
            continue;

         double c_sq = c * c;
         if (!isfinite(c_sq))
            continue;
         /* Reject subnormal c^2: under DenormFlushToZero (standard in DXIL /
          * VKD3D-Proton), subnormal c^2 flushes to 0.0 and flips comparisons
          * against x == 0.0 (e.g. sqrt(0.0) >= 0x1p-64f). */
         if (c_sq != 0.0 && c_sq < (bits == 32 ? (double)FLT_MIN : 0x1p-14))
            continue;
         if (bits == 32) {
            float fsq = (float)c_sq;
            if (!isfinite(fsq) || (double)fsq != c_sq)
               continue;
         } else {
            uint16_t hsq = _mesa_float_to_half((float)c_sq);
            float back = _mesa_half_to_float(hsq);
            if (!isfinite(back) || (double)back != c_sq)
               continue;
         }

         nir_scalar x;
         bool bare_rsq = false;
         if (!match_fast_sqrt_value(sv, &x, &bare_rsq))
            continue;

         /* c < sqrt(x) and sqrt(x) >= c are exact IEEE for all x (including
          * x < 0, NaN, +-Inf); for bare x * frsq(x), require c > 0 so x == 0
          * gives false on both sides. sqrt(x) < c and c >= sqrt(x) require
          * x >= 0 (and non-bare so x == 0 cannot produce NaN). */
         const bool is_gt_or_ge =
            (cmp->op == nir_op_flt && const_idx == 0) ||
            (cmp->op == nir_op_fge && const_idx == 1);
         if (is_gt_or_ge) {
            if (bare_rsq && c == 0.0)
               continue;
         } else {
            if (bare_rsq || !scalar_is_proven_nonneg_fp(x, 8))
               continue;
         }

         b.cursor = nir_before_instr(instr);
         b.fp_math_ctrl = cmp->fp_math_ctrl;
         nir_def *c_sq_def = nir_imm_floatN_t(&b, c_sq, bits);
         nir_def *x_def = nir_mov_scalar(&b, x);
         nir_def *lhs = const_idx == 0 ? c_sq_def : x_def;
         nir_def *rhs = const_idx == 0 ? x_def : c_sq_def;
         nir_def *rep = cmp->op == nir_op_flt ? nir_flt(&b, lhs, rhs)
                                              : nir_fge(&b, lhs, rhs);
         nir_def_replace(&cmp->def, rep);
         progress = true;
      }
   }

   return progress;
}

static bool
arm_root_syntactic_cand(const nir_alu_instr *sel, unsigned side)
{
   nir_def *value = sel->src[side].src.ssa;
   nir_instr *root = nir_def_instr(value);
   return value->num_components == 1 && value->bit_size == 32 &&
          root->block == sel->instr.block &&
          root->type == nir_instr_type_alu && list_is_singular(&value->uses);
}

static bool
bcsel_is_guard_cand(const nir_alu_instr *sel)
{
   return sel->op == nir_op_bcsel && sel->def.num_components == 1 &&
          sel->def.bit_size == 32 &&
          sel->src[0].src.ssa->num_components == 1 &&
          sel->src[1].src.ssa->num_components == 1 &&
          sel->src[2].src.ssa->num_components == 1 &&
          (arm_root_syntactic_cand(sel, 1) || arm_root_syntactic_cand(sel, 2));
}

static bool
instr_reads_group_sel(const nir_instr *instr, nir_alu_instr *const *sels,
                      unsigned ngrp)
{
   if (instr->type != nir_instr_type_alu)
      return true;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned nsrc = nir_op_infos[alu->op].num_inputs;
   for (unsigned s = 0; s < nsrc; ++s) {
      for (unsigned k = 0; k < ngrp; ++k) {
         if (alu->src[s].src.ssa == &sels[k]->def)
            return true;
      }
   }
   return false;
}

static unsigned
collect_bcsel_group(nir_alu_instr *first, nir_alu_instr **out, unsigned max_grp)
{
   unsigned ngrp = 0;
   out[ngrp++] = first;
   nir_def *cond = first->src[0].src.ssa;

   unsigned window = 24;
   for (nir_instr *it = nir_instr_next(&first->instr);
        it && window && ngrp < max_grp; it = nir_instr_next(it), --window) {
      if (it->type != nir_instr_type_alu ||
          instr_reads_group_sel(it, out, ngrp))
         break;

      nir_alu_instr *alu = nir_instr_as_alu(it);
      if (alu->op == nir_op_bcsel && alu->def.num_components == 1 &&
          alu->def.bit_size == 32 && alu->src[0].src.ssa == cond &&
          alu->src[1].src.ssa->num_components == 1 &&
          alu->src[2].src.ssa->num_components == 1) {
         out[ngrp++] = alu;
      }
   }
   return ngrp;
}

static bool
impl_has_guard_bcsel_cand(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             bcsel_is_guard_cand(nir_instr_as_alu(instr)))
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_guard_alu(nir_shader *shader)
{
   nir_shader_preserve_all_metadata(shader);
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_create(impl);
   bool sq_folded = opt_sqrt_cmp_to_sq_impl(impl);
   if (sq_folded)
      nir_progress(true, impl, nir_metadata_control_flow);

   bool guarded = false;

   /* Guarding a bcsel calls nir_push_if() which splits the current block into
    * a new post-if merge block that nir_foreach_block_safe() skips (it caches
    * next before splitting). Iterate to a fixpoint so subsequent bcsel groups
    * in the same original block are also visited. */
   for (unsigned iter = 0; iter < 64; ++iter) {
      if (!impl_has_guard_bcsel_cand(impl))
         break;

      nir_divergence_analysis(shader);
      bool iter_guarded = false;

      nir_foreach_block_safe(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *sel = nir_instr_as_alu(instr);
            if (!bcsel_is_guard_cand(sel))
               continue;

            nir_alu_instr *grp[8];
            unsigned ngrp = collect_bcsel_group(sel, grp, ARRAY_SIZE(grp));
            if (guard_group(&b, grp, ngrp)) {
               iter_guarded = true;
               break;
            }
         }
         if (iter_guarded)
            break;
      }

      if (!iter_guarded)
         break;

      guarded = true;
      nir_progress(true, impl, nir_metadata_none);
   }

   bool deduped = dedup_sqrt_rsq_impl(impl);
   if (deduped)
      nir_progress(true, impl, nir_metadata_control_flow);
   if (!sq_folded && !guarded && !deduped)
      nir_no_progress(impl);
   return sq_folded || guarded || deduped;
}
