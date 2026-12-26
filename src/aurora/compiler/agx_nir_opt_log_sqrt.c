/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/*
 * Fast-math algebraic simplifications for log2/sqrt/min*max chains:
 *
 * 1. fmul(fmin[_agx](a, b), fmax[_agx](a, b)) -> fmul(a, b)
 *    Valid whenever exact and preserve_nan are unset (preserve_inf and
 *    preserve_signed_zero are preserved because {min(a,b), max(a,b)} == {a, b}
 *    as an unordered multiset for all non-NaN IEEE-754 values, including +-0
 *    and +-Inf).
 *
 * 2. Fast-math flog2(X) power/product reduction:
 *    Decompose single-use fast-math fsqrt (exponent 0.5), frsq (-0.5),
 *    frcp (-1.0, on known non-negative operand), fexp2 (cancels flog2), and
 *    fmul(a, b) (when sign-safe: both operands known >= 0, or one known >= 0
 *    and the other uniform/constant) inside flog2(X).
 *
 *    Only rewrite when the transformation strictly reduces divergent SFU
 *    evaluations (or total SFUs when the flog2 itself is uniform), grouping
 *    terms by shared exponent weight so e.g.
 *      flog2(fsqrt(fsqrt(dx2) * fsqrt(dy2)) * uniform_scale)
 *    becomes
 *      ffma(0.25, fadd(flog2(dx2), flog2(dy2)), flog2(uniform_scale)),
 *    allowing preamble formation to hoist flog2(uniform_scale) and cutting
 *    4 serial SFUs (depth 3) to 2 parallel SFUs (depth 1).
 *
 * 3. Same-block fast-math frcp(x) -> fmul(frsq(x), frsq(x)):
 *    When a basic block already computes fast-math frsq(x) on a scalar x
 *    proven non-negative, replace fast-math frcp(x) of the same scalar and
 *    bit size with fmul(r, r). If frsq(x) appears later in the same block,
 *    hoist it immediately before the earliest matching frcp(x) (safe because
 *    x already dominates frcp(x) and both execute unconditionally in the same
 *    block). This cuts paired SFU pressure in half (common in point/spot
 *    light loops computing both inversesqrt(d2) and 1.0 / d2).
 */

#define AGX_LOG_SQRT_MAX_TERMS 8
#define AGX_LOG_SQRT_MAX_DEPTH 8
#define AGX_RCP_FROM_RSQ_MAX_OPS 32

static inline bool
alu_allows_min_max_mul_fold(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_nan));
}

static inline bool
alu_allows_log_decomp(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl &
            (nir_fp_exact | nir_fp_preserve_nan | nir_fp_preserve_inf));
}

static inline bool
alu_allows_rcp_from_rsq(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl &
            (nir_fp_exact | nir_fp_preserve_nan | nir_fp_preserve_inf |
             nir_fp_preserve_signed_zero));
}

static inline bool
is_scalar_float_alu(const nir_alu_instr *alu)
{
   return alu->def.num_components == 1 &&
          (alu->def.bit_size == 16 || alu->def.bit_size == 32);
}

static inline bool
is_fmin_op(nir_op op)
{
   return op == nir_op_fmin || op == nir_op_fmin_agx;
}

static inline bool
is_fmax_op(nir_op op)
{
   return op == nir_op_fmax || op == nir_op_fmax_agx;
}

static inline bool
def_has_single_instr_use(const nir_def *def)
{
   if (!list_is_singular(&def->uses))
      return false;
   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   return !nir_src_is_if(use);
}

static nir_def *
materialize_scalar(nir_builder *b, nir_scalar s)
{
   if (s.def->num_components == 1)
      return s.def;
   return nir_channel(b, s.def, s.comp);
}

static bool
scalar_is_known_nonneg(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      if (s.def->bit_size != 16 && s.def->bit_size != 32)
         return false;
      double v = nir_scalar_as_float(s);
      return !isnan(v) && v >= 0.0;
   }

   if (depth == 0 || !nir_scalar_is_alu(s))
      return false;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   switch (alu->op) {
   case nir_op_fabs:
   case nir_op_fsqrt:
   case nir_op_frsq:
   case nir_op_fexp2:
   case nir_op_fsat:
   case nir_op_u2f16:
   case nir_op_u2f32:
   case nir_op_u2fmp:
      return true;

   case nir_op_fmul: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_equal(nir_scalar_chase_movs(a), nir_scalar_chase_movs(b)))
         return true;
      return scalar_is_known_nonneg(a, depth - 1) &&
             scalar_is_known_nonneg(b, depth - 1);
   }

   case nir_op_fadd: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_known_nonneg(a, depth - 1) &&
             scalar_is_known_nonneg(b, depth - 1);
   }

   case nir_op_ffma: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      bool prod_nonneg =
         nir_scalar_equal(nir_scalar_chase_movs(a), nir_scalar_chase_movs(b)) ||
         (scalar_is_known_nonneg(a, depth - 1) &&
          scalar_is_known_nonneg(b, depth - 1));
      return prod_nonneg && scalar_is_known_nonneg(c, depth - 1);
   }

   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_known_nonneg(a, depth - 1) ||
             scalar_is_known_nonneg(b, depth - 1);
   }

   case nir_op_fmin:
   case nir_op_fmin_agx: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_known_nonneg(a, depth - 1) &&
             scalar_is_known_nonneg(b, depth - 1);
   }

   case nir_op_bcsel: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 1);
      nir_scalar b = nir_scalar_chase_alu_src(s, 2);
      return scalar_is_known_nonneg(a, depth - 1) &&
             scalar_is_known_nonneg(b, depth - 1);
   }

   default:
      return false;
   }
}

static bool
try_fold_min_max_mul(nir_builder *b, nir_alu_instr *mul)
{
   if (mul->op != nir_op_fmul || !is_scalar_float_alu(mul) ||
       !alu_allows_min_max_mul_fold(mul))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_scalar_resolved(mul->src[0].src.ssa, mul->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_scalar_resolved(mul->src[1].src.ssa, mul->src[1].swizzle[0]));

   if (!nir_scalar_is_alu(s0) || !nir_scalar_is_alu(s1))
      return false;

   nir_alu_instr *a0 = nir_def_as_alu(s0.def);
   nir_alu_instr *a1 = nir_def_as_alu(s1.def);
   if (a0->def.bit_size != mul->def.bit_size ||
       a1->def.bit_size != mul->def.bit_size ||
       !alu_allows_min_max_mul_fold(a0) || !alu_allows_min_max_mul_fold(a1))
      return false;

   nir_alu_instr *fmin_alu = NULL, *fmax_alu = NULL;
   unsigned fmin_comp = 0, fmax_comp = 0;
   if (is_fmin_op(a0->op) && is_fmax_op(a1->op)) {
      fmin_alu = a0;
      fmin_comp = s0.comp;
      fmax_alu = a1;
      fmax_comp = s1.comp;
   } else if (is_fmax_op(a0->op) && is_fmin_op(a1->op)) {
      fmax_alu = a0;
      fmax_comp = s0.comp;
      fmin_alu = a1;
      fmin_comp = s1.comp;
   } else {
      return false;
   }

   nir_scalar min0 = nir_scalar_chase_movs(
      nir_scalar_chase_alu_src((nir_scalar){&fmin_alu->def, fmin_comp}, 0));
   nir_scalar min1 = nir_scalar_chase_movs(
      nir_scalar_chase_alu_src((nir_scalar){&fmin_alu->def, fmin_comp}, 1));
   nir_scalar max0 = nir_scalar_chase_movs(
      nir_scalar_chase_alu_src((nir_scalar){&fmax_alu->def, fmax_comp}, 0));
   nir_scalar max1 = nir_scalar_chase_movs(
      nir_scalar_chase_alu_src((nir_scalar){&fmax_alu->def, fmax_comp}, 1));

   bool same_pair =
      (nir_scalar_equal(min0, max0) && nir_scalar_equal(min1, max1)) ||
      (nir_scalar_equal(min0, max1) && nir_scalar_equal(min1, max0));
   if (!same_pair)
      return false;

   b->cursor = nir_before_instr(&mul->instr);
   b->fp_math_ctrl = mul->fp_math_ctrl;
   nir_def *da = materialize_scalar(b, min0);
   nir_def *db = materialize_scalar(b, min1);
   nir_def *rep = nir_fmul(b, da, db);
   nir_def_replace(&mul->def, rep);
   if (nir_def_is_unused(&fmin_alu->def))
      nir_instr_remove(&fmin_alu->instr);
   if (nir_def_is_unused(&fmax_alu->def))
      nir_instr_remove(&fmax_alu->instr);
   return true;
}

struct log_term {
   nir_scalar val;
   double weight;
   bool is_linear; /* true for cancelled fexp2 terms (weight * val, no flog2) */
};

struct log_decomp_ctx {
   struct log_term terms[AGX_LOG_SQRT_MAX_TERMS];
   unsigned num_terms;
   double const_bias;
   unsigned eliminated_div_sfus;
   unsigned eliminated_total_sfus;
   unsigned bit_size;
   bool failed;
};

static void
add_log_term(struct log_decomp_ctx *ctx, nir_scalar val, double weight,
             bool is_linear)
{
   val = nir_scalar_chase_movs(val);

   if (!is_linear && nir_scalar_is_const(val)) {
      double c = nir_scalar_as_float(val);
      if (isfinite(c) && c > 0.0) {
         ctx->const_bias += weight * log2(c);
         return;
      }
   }
   if (is_linear && nir_scalar_is_const(val)) {
      double c = nir_scalar_as_float(val);
      if (isfinite(c)) {
         ctx->const_bias += weight * c;
         return;
      }
   }

   for (unsigned i = 0; i < ctx->num_terms; ++i) {
      if (ctx->terms[i].is_linear == is_linear &&
          nir_scalar_equal(ctx->terms[i].val, val)) {
         ctx->terms[i].weight += weight;
         return;
      }
   }

   if (ctx->num_terms >= AGX_LOG_SQRT_MAX_TERMS) {
      ctx->failed = true;
      return;
   }

   ctx->terms[ctx->num_terms++] = (struct log_term){
      .val = val,
      .weight = weight,
      .is_linear = is_linear,
   };
}

static bool
match_sqrt_like(nir_alu_instr *alu, nir_scalar *x_out, nir_alu_instr **rsq_out)
{
   /* bcsel(feq(x, 0.0), 0.0, fmul(x, frsq(x))) */
   if (alu->op != nir_op_bcsel || !is_scalar_float_alu(alu) ||
       !alu_allows_log_decomp(alu))
      return false;

   nir_scalar s_cond = nir_scalar_chase_movs(
      nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   nir_scalar s_t = nir_scalar_chase_movs(
      nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
   nir_scalar s_f = nir_scalar_chase_movs(
      nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]));

   if (!nir_scalar_is_const(s_t) || nir_scalar_as_float(s_t) != 0.0)
      return false;
   if (!nir_scalar_is_alu(s_cond) || !nir_scalar_is_alu(s_f))
      return false;

   nir_alu_instr *cmp = nir_def_as_alu(s_cond.def);
   nir_alu_instr *mul = nir_def_as_alu(s_f.def);
   if (cmp->op != nir_op_feq || mul->op != nir_op_fmul ||
       !is_scalar_float_alu(mul) || !alu_allows_log_decomp(mul) ||
       !def_has_single_instr_use(&mul->def))
      return false;

   nir_scalar c0 = nir_scalar_chase_movs(
      nir_scalar_resolved(cmp->src[0].src.ssa, cmp->src[0].swizzle[0]));
   nir_scalar c1 = nir_scalar_chase_movs(
      nir_scalar_resolved(cmp->src[1].src.ssa, cmp->src[1].swizzle[0]));
   nir_scalar x;
   if (nir_scalar_is_const(c1) && nir_scalar_as_float(c1) == 0.0)
      x = c0;
   else if (nir_scalar_is_const(c0) && nir_scalar_as_float(c0) == 0.0)
      x = c1;
   else
      return false;

   nir_scalar m0 = nir_scalar_chase_movs(
      nir_scalar_resolved(mul->src[0].src.ssa, mul->src[0].swizzle[0]));
   nir_scalar m1 = nir_scalar_chase_movs(
      nir_scalar_resolved(mul->src[1].src.ssa, mul->src[1].swizzle[0]));

   nir_scalar rsq_s;
   if (nir_scalar_equal(m0, x))
      rsq_s = m1;
   else if (nir_scalar_equal(m1, x))
      rsq_s = m0;
   else
      return false;

   if (!nir_scalar_is_alu(rsq_s))
      return false;
   nir_alu_instr *rsq = nir_def_as_alu(rsq_s.def);
   if (rsq->op != nir_op_frsq || !is_scalar_float_alu(rsq) ||
       !alu_allows_log_decomp(rsq) || !def_has_single_instr_use(&rsq->def))
      return false;

   nir_scalar rsq_arg = nir_scalar_chase_movs(
      nir_scalar_resolved(rsq->src[0].src.ssa, rsq->src[0].swizzle[0]));
   if (!nir_scalar_equal(rsq_arg, x))
      return false;

   *x_out = x;
   *rsq_out = rsq;
   return true;
}

static void
decompose_log_arg(struct log_decomp_ctx *ctx, nir_scalar s, double weight,
                  bool single_use_chain, unsigned depth)
{
   if (ctx->failed)
      return;

   s = nir_scalar_chase_movs(s);
   if (depth == 0 || !nir_scalar_is_alu(s)) {
      add_log_term(ctx, s, weight, false);
      return;
   }

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (!is_scalar_float_alu(alu) || alu->def.bit_size != ctx->bit_size ||
       !alu_allows_log_decomp(alu)) {
      add_log_term(ctx, s, weight, false);
      return;
   }

   const bool excl = single_use_chain && def_has_single_instr_use(&alu->def);

   switch (alu->op) {
   case nir_op_fexp2: {
      /* Cancelling flog2(fexp2(a)) always eliminates at least the flog2 SFU,
       * even when fexp2 has other uses. */
      nir_scalar arg = nir_scalar_chase_alu_src(s, 0);
      if (excl) {
         ctx->eliminated_total_sfus++;
         if (alu->def.divergent)
            ctx->eliminated_div_sfus++;
      }
      add_log_term(ctx, arg, weight, true);
      return;
   }

   case nir_op_fsqrt: {
      if (!excl) {
         add_log_term(ctx, s, weight, false);
         return;
      }
      ctx->eliminated_total_sfus++;
      if (alu->def.divergent)
         ctx->eliminated_div_sfus++;
      nir_scalar arg = nir_scalar_chase_alu_src(s, 0);
      decompose_log_arg(ctx, arg, weight * 0.5, true, depth - 1);
      return;
   }

   case nir_op_frsq: {
      if (!excl) {
         add_log_term(ctx, s, weight, false);
         return;
      }
      ctx->eliminated_total_sfus++;
      if (alu->def.divergent)
         ctx->eliminated_div_sfus++;
      nir_scalar arg = nir_scalar_chase_alu_src(s, 0);
      decompose_log_arg(ctx, arg, weight * -0.5, true, depth - 1);
      return;
   }

   case nir_op_frcp: {
      nir_scalar arg = nir_scalar_chase_alu_src(s, 0);
      if (!excl || !scalar_is_known_nonneg(arg, AGX_LOG_SQRT_MAX_DEPTH)) {
         add_log_term(ctx, s, weight, false);
         return;
      }
      ctx->eliminated_total_sfus++;
      if (alu->def.divergent)
         ctx->eliminated_div_sfus++;
      decompose_log_arg(ctx, arg, -weight, true, depth - 1);
      return;
   }

   case nir_op_bcsel: {
      nir_scalar x;
      nir_alu_instr *rsq = NULL;
      if (excl && match_sqrt_like(alu, &x, &rsq)) {
         ctx->eliminated_total_sfus++;
         if (rsq->def.divergent)
            ctx->eliminated_div_sfus++;
         decompose_log_arg(ctx, x, weight * 0.5, true, depth - 1);
         return;
      }
      add_log_term(ctx, s, weight, false);
      return;
   }

   case nir_op_fmul: {
      if (!excl) {
         add_log_term(ctx, s, weight, false);
         return;
      }
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      const bool a_nn = scalar_is_known_nonneg(a, AGX_LOG_SQRT_MAX_DEPTH);
      const bool b_nn = scalar_is_known_nonneg(b, AGX_LOG_SQRT_MAX_DEPTH);
      /* Never split a product where both factors could be negative (negative *
       * negative has a finite log2, whereas log2(neg) + log2(neg) is NaN).
       * When one factor is provably >= 0 and the other is uniform/constant,
       * splitting lets the uniform/constant log2 hoist to preamble or fold. */
      const bool sign_safe =
         (a_nn && b_nn) || (a_nn && !b.def->divergent) ||
         (b_nn && !a.def->divergent);
      if (!sign_safe) {
         add_log_term(ctx, s, weight, false);
         return;
      }

      /* Tentatively decompose children; only commit the split if splitting
       * actually eliminates at least one SFU or collapses a term, otherwise
       * keep the fmul intact to avoid turning 1 flog2 into 2 flog2s. */
      struct log_decomp_ctx sub = {
         .bit_size = ctx->bit_size,
      };
      decompose_log_arg(&sub, a, weight, true, depth - 1);
      decompose_log_arg(&sub, b, weight, true, depth - 1);
      if (sub.failed) {
         add_log_term(ctx, s, weight, false);
         return;
      }

      /* Count how many new divergent log terms the split introduces vs keeping
       * this single fmul as one opaque log term. */
      unsigned sub_div_logs = 0;
      unsigned sub_total_logs = 0;
      for (unsigned i = 0; i < sub.num_terms; ++i) {
         if (sub.terms[i].weight == 0.0 || sub.terms[i].is_linear)
            continue;
         sub_total_logs++;
         if (sub.terms[i].val.def->divergent)
            sub_div_logs++;
      }

      const bool keep_is_div = alu->def.divergent;
      bool split_wins;
      if (keep_is_div) {
         /* Splitting a divergent product is profitable iff it saves more
          * divergent SFUs than any extra divergent flog2s it creates. */
         split_wins = (int)sub.eliminated_div_sfus > (int)sub_div_logs - 1;
      } else {
         split_wins = (int)sub.eliminated_total_sfus > (int)sub_total_logs - 1;
      }

      if (!split_wins) {
         add_log_term(ctx, s, weight, false);
         return;
      }

      ctx->const_bias += sub.const_bias;
      ctx->eliminated_div_sfus += sub.eliminated_div_sfus;
      ctx->eliminated_total_sfus += sub.eliminated_total_sfus;
      for (unsigned i = 0; i < sub.num_terms; ++i) {
         if (sub.terms[i].weight != 0.0)
            add_log_term(ctx, sub.terms[i].val, sub.terms[i].weight,
                         sub.terms[i].is_linear);
      }
      return;
   }

   default:
      add_log_term(ctx, s, weight, false);
      return;
   }
}

static bool
try_opt_flog2(nir_builder *b, nir_alu_instr *log_alu)
{
   if (log_alu->op != nir_op_flog2 || !is_scalar_float_alu(log_alu) ||
       !alu_allows_log_decomp(log_alu))
      return false;

   nir_scalar src = nir_scalar_chase_movs(
      nir_scalar_resolved(log_alu->src[0].src.ssa, log_alu->src[0].swizzle[0]));
   if (!nir_scalar_is_alu(src))
      return false;

   struct log_decomp_ctx ctx = {
      .bit_size = log_alu->def.bit_size,
   };
   decompose_log_arg(&ctx, src, 1.0, true, AGX_LOG_SQRT_MAX_DEPTH);
   if (ctx.failed)
      return false;

   /* Check strict profitability on SFU count. */
   unsigned new_div_sfus = 0;
   unsigned new_total_sfus = 0;
   for (unsigned i = 0; i < ctx.num_terms; ++i) {
      if (ctx.terms[i].weight == 0.0 || ctx.terms[i].is_linear)
         continue;
      new_total_sfus++;
      if (ctx.terms[i].val.def->divergent)
         new_div_sfus++;
   }

   const bool log_is_div = log_alu->def.divergent;
   if (log_is_div) {
      const unsigned orig_div_sfus = 1u + ctx.eliminated_div_sfus;
      if (new_div_sfus >= orig_div_sfus)
         return false;
   } else {
      const unsigned orig_total_sfus = 1u + ctx.eliminated_total_sfus;
      if (new_total_sfus >= orig_total_sfus)
         return false;
   }

   /* Emit the reduced expression, grouping terms with equal weight so shared
    * scales factor cleanly (e.g. 0.25 * (flog2(dx2) + flog2(dy2)) + flog2(u)).
    * Emit uniform terms separately so preamble formation can hoist them as a
    * single uniform addend. */
   b->cursor = nir_before_instr(&log_alu->instr);
   b->fp_math_ctrl = log_alu->fp_math_ctrl;
   const unsigned bs = log_alu->def.bit_size;

   bool used[AGX_LOG_SQRT_MAX_TERMS] = {false};
   nir_def *uni_acc = NULL;
   nir_def *div_acc = NULL;

   if (ctx.const_bias != 0.0)
      uni_acc = nir_imm_floatN_t(b, ctx.const_bias, bs);

   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_div = (pass == 1);
      nir_def **acc = want_div ? &div_acc : &uni_acc;

      for (unsigned i = 0; i < ctx.num_terms; ++i) {
         if (used[i] || ctx.terms[i].weight == 0.0)
            continue;
         if (ctx.terms[i].val.def->divergent != want_div)
            continue;

         const double w = ctx.terms[i].weight;
         nir_def *group_sum = NULL;

         for (unsigned j = i; j < ctx.num_terms; ++j) {
            if (used[j] || ctx.terms[j].weight != w)
               continue;
            if (ctx.terms[j].val.def->divergent != want_div)
               continue;

            used[j] = true;
            nir_def *v = materialize_scalar(b, ctx.terms[j].val);
            nir_def *term = ctx.terms[j].is_linear ? v : nir_flog2(b, v);
            group_sum = group_sum ? nir_fadd(b, group_sum, term) : term;
         }

         if (!group_sum)
            continue;

         if (w == 1.0) {
            *acc = *acc ? nir_fadd(b, *acc, group_sum) : group_sum;
         } else if (w == -1.0) {
            nir_def *neg = nir_fneg(b, group_sum);
            *acc = *acc ? nir_fadd(b, *acc, neg) : neg;
         } else {
            nir_def *w_imm = nir_imm_floatN_t(b, w, bs);
            if (*acc) {
               *acc = nir_ffma(b, group_sum, w_imm, *acc);
            } else {
               /* If combining with the already-built uniform accumulator on
                * the final divergent term, fuse into ffma(group_sum, w, uni). */
               if (want_div && uni_acc) {
                  *acc = nir_ffma(b, group_sum, w_imm, uni_acc);
                  uni_acc = NULL;
               } else {
                  *acc = nir_fmul(b, group_sum, w_imm);
               }
            }
         }
      }
   }

   nir_def *res = NULL;
   if (div_acc && uni_acc)
      res = nir_fadd(b, div_acc, uni_acc);
   else if (div_acc)
      res = div_acc;
   else if (uni_acc)
      res = uni_acc;
   else
      res = nir_imm_floatN_t(b, 0.0, bs);

   nir_def_replace(&log_alu->def, res);
   return true;
}

struct rcp_rsq_entry {
   nir_alu_instr *alu;
   nir_scalar arg;
   unsigned pos;
};

static bool
opt_rcp_from_rsq_block(nir_builder *b, nir_block *block)
{
   struct rcp_rsq_entry rsqs[AGX_RCP_FROM_RSQ_MAX_OPS];
   struct rcp_rsq_entry rcps[AGX_RCP_FROM_RSQ_MAX_OPS];
   unsigned num_rsqs = 0;
   unsigned num_rcps = 0;
   unsigned pos = 0;

   nir_foreach_instr(instr, block) {
      pos++;
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if ((alu->op != nir_op_frsq && alu->op != nir_op_frcp) ||
          !is_scalar_float_alu(alu) || !alu_allows_rcp_from_rsq(alu))
         continue;

      nir_scalar arg = nir_scalar_chase_movs(
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]));

      if (alu->op == nir_op_frsq) {
         if (num_rsqs < AGX_RCP_FROM_RSQ_MAX_OPS) {
            rsqs[num_rsqs++] = (struct rcp_rsq_entry){
               .alu = alu,
               .arg = arg,
               .pos = pos,
            };
         }
      } else {
         if (num_rcps < AGX_RCP_FROM_RSQ_MAX_OPS) {
            rcps[num_rcps++] = (struct rcp_rsq_entry){
               .alu = alu,
               .arg = arg,
               .pos = pos,
            };
         }
      }
   }

   if (num_rsqs == 0 || num_rcps == 0)
      return false;

   bool progress = false;
   for (unsigned i = 0; i < num_rcps; ++i) {
      nir_alu_instr *rcp = rcps[i].alu;
      struct rcp_rsq_entry *match = NULL;

      for (unsigned j = 0; j < num_rsqs; ++j) {
         if (rsqs[j].alu->def.bit_size == rcp->def.bit_size &&
             nir_scalar_equal(rsqs[j].arg, rcps[i].arg)) {
            match = &rsqs[j];
            break;
         }
      }

      if (!match || !scalar_is_known_nonneg(rcps[i].arg, AGX_LOG_SQRT_MAX_DEPTH))
         continue;

      nir_alu_instr *rsq = match->alu;
      if (match->pos > rcps[i].pos) {
         /* Move frsq(x) right before the earliest matching frcp(x) in this
          * block, reusing rcp's source operand so SSA dominance holds even if
          * rsq originally read through an intermediate mov after rcp. */
         nir_src_rewrite(&rsq->src[0].src, rcp->src[0].src.ssa);
         rsq->src[0].swizzle[0] = rcp->src[0].swizzle[0];
         nir_instr_move(nir_before_instr(&rcp->instr), &rsq->instr);
         match->pos = rcps[i].pos;
      }

      b->cursor = nir_before_instr(&rcp->instr);
      b->fp_math_ctrl = rcp->fp_math_ctrl;
      nir_def *sq = nir_fmul(b, &rsq->def, &rsq->def);
      nir_def_replace(&rcp->def, sq);
      progress = true;
   }

   return progress;
}

bool
agx_nir_opt_log_sqrt(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      nir_metadata_require(impl, nir_metadata_divergence);
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      /* First fold fmul(fmin(a, b), fmax(a, b)) -> fmul(a, b) so flog2 sees
       * direct products of fsqrt/etc. */
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_alu)
               impl_progress |= try_fold_min_max_mul(&b, nir_instr_as_alu(instr));
         }
      }

      /* Then reduce fast-math flog2 chains. */
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_alu)
               impl_progress |= try_opt_flog2(&b, nir_instr_as_alu(instr));
         }
      }

      /* Replace remaining same-block frcp(x) with fmul(frsq(x), frsq(x))
       * when x is known non-negative. */
      nir_foreach_block(block, impl) {
         impl_progress |= opt_rcp_from_rsq_block(&b, block);
      }

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }

   return progress;
}
