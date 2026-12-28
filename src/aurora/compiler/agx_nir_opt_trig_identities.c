/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <float.h>
#include <math.h>
#include "util/u_math.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"

/* Sound scalar floating-point interval [lo, hi] with explicit NaN tracking.
 * When !valid, no bound has been computed yet (treated conservatively as
 * [-inf, +inf] with may_be_nan = true).
 */
struct fp_interval {
   double lo;
   double hi;
   bool may_be_nan;
   bool valid;
};

static inline struct fp_interval
iv_unknown(void)
{
   return (struct fp_interval){
      .lo = -INFINITY,
      .hi = INFINITY,
      .may_be_nan = true,
      .valid = true,
   };
}

static inline struct fp_interval
iv_get(const struct fp_interval *ivs, unsigned n_ssa, const nir_def *def)
{
   if (def && def->index < n_ssa && ivs[def->index].valid)
      return ivs[def->index];
   return iv_unknown();
}

static double
widen_for_bits(double v, unsigned bit_size, bool up)
{
   if (!isfinite(v))
      return v;

   if (bit_size == 32) {
      float f = (float)v;
      if ((double)f == v)
         return v;
      return (double)nextafterf(f, up ? INFINITY : -INFINITY);
   }

   if (bit_size == 16) {
      /* Conservative 1-ULP widening in binary16 unless exact small value. */
      double mag = fabs(v);
      double eps = mag > 0.0 ? fmax(mag * 0x1p-10, 0x1p-24) : 0.0;
      /* Small exact binary16 integers/halves stay exact. */
      double scaled = v * 4.0;
      if (mag <= 2048.0 && floor(scaled) == scaled)
         return v;
      /* Above the largest finite half the result is infinity, or that largest
       * half when rounding toward zero. */
      const double max_half = 65504.0;
      if (mag > max_half)
         return copysign(up == (v > 0.0) ? INFINITY : max_half, v);
      return up ? (v + eps) : (v - eps);
   }

   return up ? INFINITY : -INFINITY;
}

static bool
match_fsub_parts(nir_alu_instr *alu, nir_scalar *a, nir_scalar *b)
{
   if (alu->op == nir_op_fsub) {
      *a = nir_scalar_chase_movs(nir_get_scalar(&alu->def, 0));
      *a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(*a, 0));
      *b = nir_scalar_chase_movs(
         nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1));
      return true;
   }

   if (alu->op != nir_op_fadd)
      return false;

   nir_scalar s = nir_get_scalar(&alu->def, 0);
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar neg = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      if (nir_scalar_is_alu(neg) && nir_scalar_alu_op(neg) == nir_op_fneg) {
         *a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         *b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(neg, 0));
         return true;
      }
   }

   return false;
}

static bool
scalar_is_rounded_of(nir_scalar whole, nir_scalar x, nir_op op)
{
   return nir_scalar_is_alu(whole) && nir_scalar_alu_op(whole) == op &&
          nir_scalar_equal(
             nir_scalar_chase_movs(nir_scalar_chase_alu_src(whole, 0)), x);
}

static int8_t
get_bool_val(nir_def *def, const int8_t *bool_vals, unsigned n_ssa)
{
   if (def->num_components != 1)
      return -1;
   if (nir_def_instr(def)->type == nir_instr_type_load_const)
      return nir_instr_as_load_const(nir_def_instr(def))->value[0].b ? 1 : 0;
   return def->index < n_ssa ? bool_vals[def->index] : -1;
}

static struct fp_interval
eval_alu_interval(nir_alu_instr *alu, const struct fp_interval *ivs,
                  unsigned n_ssa, const int8_t *bool_vals,
                  bool allow_fast_frac_non_nan)
{
   const unsigned bits = alu->def.bit_size;
   if (alu->def.num_components != 1 || (bits != 16 && bits != 32))
      return iv_unknown();

   const bool preserve_nan = (alu->fp_math_ctrl & nir_fp_preserve_nan) != 0;
   const bool frac_non_nan_ok = allow_fast_frac_non_nan && !preserve_nan;

   /* x - floor(x) in [0, 1], x - trunc(x) in [-1, 1], x - rne(x) in [-0.5, 0.5]
    * for every finite input; NaN only if input is infinite or NaN. */
   nir_scalar fa, fb;
   if (match_fsub_parts(alu, &fa, &fb)) {
      if (scalar_is_rounded_of(fb, fa, nir_op_ffloor)) {
         struct fp_interval ia = iv_get(ivs, n_ssa, fa.def);
         bool finite_in = !ia.may_be_nan && isfinite(ia.lo) && isfinite(ia.hi);
         return (struct fp_interval){
            .lo = 0.0,
            .hi = 1.0,
            .may_be_nan = !finite_in && !frac_non_nan_ok,
            .valid = true,
         };
      }
      if (scalar_is_rounded_of(fb, fa, nir_op_ftrunc)) {
         struct fp_interval ia = iv_get(ivs, n_ssa, fa.def);
         bool finite_in = !ia.may_be_nan && isfinite(ia.lo) && isfinite(ia.hi);
         return (struct fp_interval){
            .lo = -1.0,
            .hi = 1.0,
            .may_be_nan = !finite_in && !frac_non_nan_ok,
            .valid = true,
         };
      }
   }

   switch (alu->op) {
   case nir_op_mov: {
      nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(&alu->def, 0));
      if (s.def->num_components == 1)
         return iv_get(ivs, n_ssa, s.def);
      return iv_unknown();
   }

   case nir_op_ffract: {
      nir_def *src = alu->src[0].src.ssa;
      if (src->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, src);
      bool finite_in = !ia.may_be_nan && isfinite(ia.lo) && isfinite(ia.hi);
      return (struct fp_interval){
         .lo = 0.0,
         .hi = 1.0,
         .may_be_nan = !finite_in && !frac_non_nan_ok,
         .valid = true,
      };
   }

   case nir_op_fsat: {
      nir_def *src = alu->src[0].src.ssa;
      if (src->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, src);
      /* fsat(NaN) is 0, so a possible NaN pulls the lower bound down to 0. */
      return (struct fp_interval){
         .lo = ia.may_be_nan ? 0.0 : fmax(0.0, fmin(1.0, ia.lo)),
         .hi = fmax(0.0, fmin(1.0, ia.hi)),
         .may_be_nan = ia.may_be_nan,
         .valid = true,
      };
   }

   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32: {
      nir_def *src = alu->src[0].src.ssa;
      if (src->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, src);
      return (struct fp_interval){
         .lo = widen_for_bits(ia.lo, bits, false),
         .hi = widen_for_bits(ia.hi, bits, true),
         .may_be_nan = ia.may_be_nan,
         .valid = true,
      };
   }

   case nir_op_fneg: {
      nir_def *src = alu->src[0].src.ssa;
      if (src->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, src);
      return (struct fp_interval){
         .lo = -ia.hi,
         .hi = -ia.lo,
         .may_be_nan = ia.may_be_nan,
         .valid = true,
      };
   }

   case nir_op_fabs: {
      nir_def *src = alu->src[0].src.ssa;
      if (src->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, src);
      double lo, hi;
      if (ia.lo >= 0.0) {
         lo = ia.lo;
         hi = ia.hi;
      } else if (ia.hi <= 0.0) {
         lo = -ia.hi;
         hi = -ia.lo;
      } else {
         lo = 0.0;
         hi = fmax(-ia.lo, ia.hi);
      }
      return (struct fp_interval){
         .lo = lo,
         .hi = hi,
         .may_be_nan = ia.may_be_nan,
         .valid = true,
      };
   }

   case nir_op_fsqrt: {
      nir_def *src = alu->src[0].src.ssa;
      if (src->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, src);
      double lo = ia.lo > 0.0 ? widen_for_bits(sqrt(ia.lo), bits, false) : 0.0;
      double hi =
         ia.hi >= 0.0 ? widen_for_bits(sqrt(ia.hi), bits, true) : 0.0;
      return (struct fp_interval){
         .lo = lo,
         .hi = hi,
         .may_be_nan = ia.may_be_nan || ia.lo < 0.0,
         .valid = true,
      };
   }

   case nir_op_fadd:
   case nir_op_fsub: {
      nir_def *s0 = alu->src[0].src.ssa;
      nir_def *s1 = alu->src[1].src.ssa;
      if (s0->num_components != 1 || s1->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, s0);
      struct fp_interval ib = iv_get(ivs, n_ssa, s1);
      if (alu->op == nir_op_fsub) {
         double t = ib.lo;
         ib.lo = -ib.hi;
         ib.hi = -t;
      }
      bool inf_cancel =
         (isinf(ia.lo) && isinf(ib.hi) && ia.lo == -ib.hi) ||
         (isinf(ia.hi) && isinf(ib.lo) && ia.hi == -ib.lo);
      double lo = inf_cancel ? -INFINITY : widen_for_bits(ia.lo + ib.lo, bits, false);
      double hi = inf_cancel ? INFINITY : widen_for_bits(ia.hi + ib.hi, bits, true);
      if (isnan(lo))
         lo = -INFINITY;
      if (isnan(hi))
         hi = INFINITY;
      return (struct fp_interval){
         .lo = lo,
         .hi = hi,
         .may_be_nan = ia.may_be_nan || ib.may_be_nan || inf_cancel,
         .valid = true,
      };
   }

   case nir_op_fmul: {
      nir_def *s0 = alu->src[0].src.ssa;
      nir_def *s1 = alu->src[1].src.ssa;
      if (s0->num_components != 1 || s1->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, s0);
      struct fp_interval ib = iv_get(ivs, n_ssa, s1);
      if (!isfinite(ia.lo) || !isfinite(ia.hi) ||
          !isfinite(ib.lo) || !isfinite(ib.hi))
         return iv_unknown();
      double p0 = ia.lo * ib.lo;
      double p1 = ia.lo * ib.hi;
      double p2 = ia.hi * ib.lo;
      double p3 = ia.hi * ib.hi;
      double lo = fmin(fmin(p0, p1), fmin(p2, p3));
      double hi = fmax(fmax(p0, p1), fmax(p2, p3));
      return (struct fp_interval){
         .lo = widen_for_bits(lo, bits, false),
         .hi = widen_for_bits(hi, bits, true),
         .may_be_nan = ia.may_be_nan || ib.may_be_nan,
         .valid = true,
      };
   }

   case nir_op_fmin:
   case nir_op_fmin_agx: {
      /* IEEE minNum: if one operand is non-NaN, the result is never NaN.
       * When the other operand may be NaN, the non-NaN operand's value is also
       * a possible output, so take the union with it. */
      nir_def *s0 = alu->src[0].src.ssa;
      nir_def *s1 = alu->src[1].src.ssa;
      if (s0->num_components != 1 || s1->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, s0);
      struct fp_interval ib = iv_get(ivs, n_ssa, s1);
      if (!ia.may_be_nan && !ib.may_be_nan) {
         return (struct fp_interval){
            .lo = fmin(ia.lo, ib.lo),
            .hi = fmin(ia.hi, ib.hi),
            .may_be_nan = false,
            .valid = true,
         };
      }
      if (ia.may_be_nan && !ib.may_be_nan) {
         return (struct fp_interval){
            .lo = fmin(ia.lo, ib.lo),
            .hi = fmax(fmin(ia.hi, ib.hi), ib.hi),
            .may_be_nan = false,
            .valid = true,
         };
      }
      if (!ia.may_be_nan && ib.may_be_nan) {
         return (struct fp_interval){
            .lo = fmin(ia.lo, ib.lo),
            .hi = fmax(fmin(ia.hi, ib.hi), ia.hi),
            .may_be_nan = false,
            .valid = true,
         };
      }
      return (struct fp_interval){
         .lo = fmin(ia.lo, ib.lo),
         .hi = fmax(ia.hi, ib.hi),
         .may_be_nan = true,
         .valid = true,
      };
   }

   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_def *s0 = alu->src[0].src.ssa;
      nir_def *s1 = alu->src[1].src.ssa;
      if (s0->num_components != 1 || s1->num_components != 1)
         return iv_unknown();
      struct fp_interval ia = iv_get(ivs, n_ssa, s0);
      struct fp_interval ib = iv_get(ivs, n_ssa, s1);
      if (!ia.may_be_nan && !ib.may_be_nan) {
         return (struct fp_interval){
            .lo = fmax(ia.lo, ib.lo),
            .hi = fmax(ia.hi, ib.hi),
            .may_be_nan = false,
            .valid = true,
         };
      }
      if (ia.may_be_nan && !ib.may_be_nan) {
         return (struct fp_interval){
            .lo = fmin(fmax(ia.lo, ib.lo), ib.lo),
            .hi = fmax(ia.hi, ib.hi),
            .may_be_nan = false,
            .valid = true,
         };
      }
      if (!ia.may_be_nan && ib.may_be_nan) {
         return (struct fp_interval){
            .lo = fmin(fmax(ia.lo, ib.lo), ia.lo),
            .hi = fmax(ia.hi, ib.hi),
            .may_be_nan = false,
            .valid = true,
         };
      }
      return (struct fp_interval){
         .lo = fmin(ia.lo, ib.lo),
         .hi = fmax(ia.hi, ib.hi),
         .may_be_nan = true,
         .valid = true,
      };
   }

   case nir_op_bcsel: {
      nir_def *cond = alu->src[0].src.ssa;
      nir_def *s1 = alu->src[1].src.ssa;
      nir_def *s2 = alu->src[2].src.ssa;
      if (cond->num_components != 1 || s1->num_components != 1 ||
          s2->num_components != 1)
         return iv_unknown();
      int8_t cv = bool_vals ? get_bool_val(cond, bool_vals, n_ssa) : -1;
      if (cv == 1)
         return iv_get(ivs, n_ssa, s1);
      if (cv == 0)
         return iv_get(ivs, n_ssa, s2);
      struct fp_interval ia = iv_get(ivs, n_ssa, s1);
      struct fp_interval ib = iv_get(ivs, n_ssa, s2);
      return (struct fp_interval){
         .lo = fmin(ia.lo, ib.lo),
         .hi = fmax(ia.hi, ib.hi),
         .may_be_nan = ia.may_be_nan || ib.may_be_nan,
         .valid = true,
      };
   }

   default:
      return iv_unknown();
   }
}

static bool
compute_intervals_and_fold_guards(nir_function_impl *impl,
                                  struct fp_interval **ivs_out,
                                  unsigned *n_ssa_out,
                                  bool fold_guards,
                                  bool allow_fast_frac_non_nan)
{
   nir_index_ssa_defs(impl);
   unsigned n_ssa = impl->ssa_alloc;
   struct fp_interval *ivs = calloc(n_ssa, sizeof(*ivs));
   int8_t *bool_vals = malloc(n_ssa * sizeof(*bool_vals));
   memset(bool_vals, -1, n_ssa * sizeof(*bool_vals));

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.num_components != 1)
               continue;
            if (lc->def.bit_size == 1) {
               bool_vals[lc->def.index] = lc->value[0].b ? 1 : 0;
            } else if (lc->def.bit_size == 16 || lc->def.bit_size == 32) {
               double v = nir_const_value_as_float(lc->value[0], lc->def.bit_size);
               if (isnan(v)) {
                  ivs[lc->def.index] = iv_unknown();
               } else {
                  ivs[lc->def.index] = (struct fp_interval){
                     .lo = v,
                     .hi = v,
                     .may_be_nan = false,
                     .valid = true,
                  };
               }
            }
            continue;
         }

         if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            if (phi->def.num_components != 1 ||
                (phi->def.bit_size != 16 && phi->def.bit_size != 32))
               continue;
            bool first = true;
            bool all_valid = true;
            struct fp_interval acc = iv_unknown();
            nir_foreach_phi_src(src, phi) {
               if (src->src.ssa->index >= n_ssa ||
                   !ivs[src->src.ssa->index].valid) {
                  all_valid = false;
                  break;
               }
               struct fp_interval si = ivs[src->src.ssa->index];
               if (first) {
                  acc = si;
                  first = false;
               } else {
                  acc.lo = fmin(acc.lo, si.lo);
                  acc.hi = fmax(acc.hi, si.hi);
                  acc.may_be_nan |= si.may_be_nan;
               }
            }
            ivs[phi->def.index] = (!first && all_valid) ? acc : iv_unknown();
            continue;
         }

         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1)
            continue;

         if (alu->def.bit_size == 1) {
            int8_t folded = -1;
            switch (alu->op) {
            case nir_op_fge:
            case nir_op_flt:
            case nir_op_feq:
            case nir_op_fneu: {
               nir_def *s0 = alu->src[0].src.ssa;
               nir_def *s1 = alu->src[1].src.ssa;
               if (s0->num_components != 1 || s1->num_components != 1)
                  break;
               struct fp_interval ia = iv_get(ivs, n_ssa, s0);
               struct fp_interval ib = iv_get(ivs, n_ssa, s1);
               if (ia.may_be_nan || ib.may_be_nan)
                  break;
               if (alu->op == nir_op_fge) {
                  if (ia.lo >= ib.hi)
                     folded = 1;
                  else if (ia.hi < ib.lo)
                     folded = 0;
               } else if (alu->op == nir_op_flt) {
                  if (ia.hi < ib.lo)
                     folded = 1;
                  else if (ia.lo >= ib.hi)
                     folded = 0;
               } else if (alu->op == nir_op_feq) {
                  if (ia.hi < ib.lo || ib.hi < ia.lo)
                     folded = 0;
                  else if (ia.lo == ia.hi && ib.lo == ib.hi && ia.lo == ib.lo)
                     folded = 1;
               } else if (alu->op == nir_op_fneu) {
                  if (ia.hi < ib.lo || ib.hi < ia.lo)
                     folded = 1;
                  else if (ia.lo == ia.hi && ib.lo == ib.hi && ia.lo == ib.lo)
                     folded = 0;
               }
               break;
            }
            case nir_op_inot: {
               int8_t v0 = get_bool_val(alu->src[0].src.ssa, bool_vals, n_ssa);
               if (v0 >= 0)
                  folded = 1 - v0;
               break;
            }
            case nir_op_iand: {
               int8_t v0 = get_bool_val(alu->src[0].src.ssa, bool_vals, n_ssa);
               int8_t v1 = get_bool_val(alu->src[1].src.ssa, bool_vals, n_ssa);
               if (v0 == 0 || v1 == 0)
                  folded = 0;
               else if (v0 == 1 && v1 == 1)
                  folded = 1;
               break;
            }
            case nir_op_ior: {
               int8_t v0 = get_bool_val(alu->src[0].src.ssa, bool_vals, n_ssa);
               int8_t v1 = get_bool_val(alu->src[1].src.ssa, bool_vals, n_ssa);
               if (v0 == 1 || v1 == 1)
                  folded = 1;
               else if (v0 == 0 && v1 == 0)
                  folded = 0;
               break;
            }
            default:
               break;
            }

            if (folded >= 0) {
               bool_vals[alu->def.index] = folded;
               if (fold_guards) {
                  b.cursor = nir_before_instr(instr);
                  nir_def_replace(&alu->def, nir_imm_bool(&b, folded != 0));
                  progress = true;
               }
            }
            continue;
         }

         if (alu->def.bit_size == 16 || alu->def.bit_size == 32) {
            if (fold_guards && alu->op == nir_op_bcsel) {
               int8_t cv = get_bool_val(alu->src[0].src.ssa, bool_vals, n_ssa);
               if (cv >= 0) {
                  nir_def *chosen =
                     cv ? alu->src[1].src.ssa : alu->src[2].src.ssa;
                  ivs[alu->def.index] = iv_get(ivs, n_ssa, chosen);
                  if (chosen->num_components == 1) {
                     nir_def_replace(&alu->def, chosen);
                     progress = true;
                     continue;
                  }
               }
            }
            ivs[alu->def.index] =
               eval_alu_interval(alu, ivs, n_ssa, bool_vals,
                                 allow_fast_frac_non_nan);
         }
      }
   }

   free(bool_vals);
   if (ivs_out) {
      *ivs_out = ivs;
      *n_ssa_out = n_ssa;
   } else {
      free(ivs);
   }
   return progress;
}

/* Decompose a 32-bit scalar float into scale * base where scale is a finite
 * non-zero normal float32 constant (or 1.0 if unscaled). Only combines nested
 * multiplicative constants when at least one factor is an exact power of two so
 * combining the constants introduces zero rounding. */
static void
decompose_fp_scale(nir_scalar s, nir_scalar *base_out, float *scale_out)
{
   float scale = 1.0f;
   s = nir_scalar_chase_movs(s);

   for (unsigned iter = 0; iter < 8; iter++) {
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg) {
         scale = -scale;
         s = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         continue;
      }

      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fmul) {
         nir_alu_instr *alu = nir_def_as_alu(s.def);
         if (!(alu->fp_math_ctrl & nir_fp_exact)) {
            bool peeled = false;
            for (unsigned i = 0; i < 2; i++) {
               nir_scalar sc =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
               if (nir_scalar_is_const(sc)) {
                  float c = (float)nir_scalar_as_float(sc);
                  if (!isfinite(c) || c == 0.0f)
                     continue;
                  uint32_t us = fui(fabsf(scale));
                  uint32_t uc = fui(fabsf(c));
                  if (((us & 0x7fffff) != 0) && ((uc & 0x7fffff) != 0))
                     continue;
                  float next = scale * c;
                  uint32_t un = fui(fabsf(next));
                  unsigned exp = (un >> 23) & 0xff;
                  if (exp > 0 && exp < 0xff) {
                     scale = next;
                     s = nir_scalar_chase_movs(
                        nir_scalar_chase_alu_src(s, 1 - i));
                     peeled = true;
                     break;
                  }
               }
            }
            if (peeled)
               continue;
         }
      }

      break;
   }

   *base_out = s;
   *scale_out = scale;
}

/* Check whether num == sign * 2^exp * den with identical IEEE-754 float32
 * mantissas (exact power-of-two scaling, |exp| <= max_exp). */
static bool
exact_pow2_ratio(float num, float den, int max_exp, int *sign_out, int *exp_out)
{
   if (!isfinite(num) || !isfinite(den) || num == 0.0f || den == 0.0f)
      return false;

   uint32_t un = fui(fabsf(num));
   uint32_t ud = fui(fabsf(den));

   /* Require normal floats so exponent shift has no subnormal rounding. */
   int en = (int)((un >> 23) & 0xff);
   int ed = (int)((ud >> 23) & 0xff);
   if (en == 0 || ed == 0 || en == 0xff || ed == 0xff)
      return false;

   if ((un & 0x7fffff) != (ud & 0x7fffff))
      return false;

   int diff = en - ed;
   if (diff < -max_exp || diff > max_exp)
      return false;

   *sign_out = ((num < 0.0f) != (den < 0.0f)) ? -1 : 1;
   *exp_out = diff;
   return true;
}

static bool
instr_precedes_in_block(nir_instr *a, const nir_instr *b)
{
   for (nir_instr *it = nir_instr_next(a); it; it = nir_instr_next(it)) {
      if (it == b)
         return true;
   }
   return false;
}

static bool
def_dominates_instr(nir_def *def, const nir_instr *target)
{
   nir_instr *di = nir_def_instr(def);
   if (di->block == target->block)
      return instr_precedes_in_block(di, target);
   return nir_block_dominates(di->block, target->block);
}

/* Check whether moving a pure ALU or load_const instr `src_instr` (and its
 * same-block pure ALU/load_const operands up to `depth`) right before `target`
 * is legal. */
static bool
can_hoist_before(nir_instr *src_instr, nir_instr *target, unsigned depth)
{
   if (src_instr == target || src_instr->block != target->block)
      return false;
   if (instr_precedes_in_block(src_instr, target))
      return true;
   if (depth == 0)
      return false;
   if (src_instr->type == nir_instr_type_load_const)
      return true;
   if (src_instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(src_instr);
   unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
   for (unsigned i = 0; i < num_srcs; i++) {
      nir_def *s = alu->src[i].src.ssa;
      if (!def_dominates_instr(s, target) &&
          !can_hoist_before(nir_def_instr(s), target, depth - 1))
         return false;
   }
   return true;
}

static void
hoist_before_rec(nir_instr *src_instr, nir_instr *target)
{
   if (src_instr->block != target->block ||
       instr_precedes_in_block(src_instr, target))
      return;

   if (src_instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(src_instr);
      unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < num_srcs; i++) {
         nir_def *s = alu->src[i].src.ssa;
         if (!def_dominates_instr(s, target))
            hoist_before_rec(nir_def_instr(s), target);
      }
   }

   exec_node_remove(&src_instr->node);
   exec_node_insert_node_before(&target->node, &src_instr->node);
}

/* Ensure `def` dominates `target`, hoisting pure same-block ALU/load_const
 * producers before `target` if needed. */
static bool
ensure_dominates(nir_def *def, nir_instr *target)
{
   if (def_dominates_instr(def, target))
      return true;

   nir_instr *di = nir_def_instr(def);
   if (!can_hoist_before(di, target, 4))
      return false;

   hoist_before_rec(di, target);
   return true;
}

struct trig_entry {
   nir_alu_instr *alu;
   bool is_cos;
   bool removed;
   bool is_base;
};

/* Rewrite fsin(+-2*u) -> +-2*fsin(u)*fcos(u) and
 * fcos(+-2*u) -> 1 - 2*fsin(u)^2 (or 2*fcos(u)^2 - 1) when trig(u) exists in
 * the same or a dominating block.
 *
 * Each of these steps multiplies the error of trig(u) by up to 4. A trig op
 * that a rewritten one was built from is therefore kept, so the steps never
 * chain, in whatever order the octaves of a shader come. */
static bool
opt_double_angle_trig(nir_function_impl *impl, bool has_native_sinc)
{
   nir_metadata_require(impl, nir_metadata_dominance);

   unsigned cap = 32, count = 0;
   struct trig_entry *entries = malloc(cap * sizeof(*entries));

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op != nir_op_fsin && alu->op != nir_op_fcos) ||
             alu->def.num_components != 1 || alu->def.bit_size != 32)
            continue;
         if (alu->src[0].src.ssa->num_components != 1)
            continue;

         if (count == cap) {
            cap *= 2;
            entries = realloc(entries, cap * sizeof(*entries));
         }
         entries[count++] = (struct trig_entry){
            .alu = alu,
            .is_cos = alu->op == nir_op_fcos,
            .removed = false,
            .is_base = false,
         };
      }
   }

   if (count < 2) {
      free(entries);
      return false;
   }

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   for (unsigned i = 0; i < count; i++) {
      struct trig_entry *e2 = &entries[i];
      if (e2->removed || e2->is_base ||
          (e2->alu->fp_math_ctrl & nir_fp_exact))
         continue;

      /* Read the current operand live from the instruction because earlier
       * nir_def_replace() calls may have rewritten it. */
      nir_def *e2_arg = e2->alu->src[0].src.ssa;
      if (e2_arg->num_components != 1)
         continue;
      nir_scalar base2;
      float scale2;
      decompose_fp_scale(nir_get_scalar(e2_arg, 0), &base2, &scale2);

      /* Find matching sin(u) and/or cos(u) with arg2 == +-2 * arg1. */
      int sin_idx = -1, cos_idx = -1;
      int sin_sign = 1, cos_sign = 1;

      for (unsigned j = 0; j < count; j++) {
         if (i == j || entries[j].removed)
            continue;
         struct trig_entry *e1 = &entries[j];
         nir_def *e1_arg = e1->alu->src[0].src.ssa;
         if (e1_arg->num_components != 1)
            continue;
         nir_scalar base1;
         float scale1;
         decompose_fp_scale(nir_get_scalar(e1_arg, 0), &base1, &scale1);

         if (!nir_scalar_equal(base2, base1))
            continue;
         int sgn = 1, exp = 0;
         if (!exact_pow2_ratio(scale2, scale1, 1, &sgn, &exp) || exp != 1)
            continue;
         /* Require e1 to be in the same block or a strictly dominating block. */
         nir_block *b1 = e1->alu->instr.block;
         nir_block *b2 = e2->alu->instr.block;
         if (b1 != b2 && !nir_block_dominates(b1, b2))
            continue;

         if (e1->is_cos) {
            if (cos_idx < 0) {
               cos_idx = (int)j;
               cos_sign = sgn;
            }
         } else {
            if (sin_idx < 0) {
               sin_idx = (int)j;
               sin_sign = sgn;
            }
         }
      }

      if (sin_idx < 0 && cos_idx < 0)
         continue;

      /* cos is even, so the sign of sin(+-2*u) follows the argument of the
       * sin(u) in the product. Without one, sin(u) is built from the argument
       * of cos(u). */
      const int match_sign = sin_idx >= 0 ? sin_sign : cos_sign;

      if (e2->is_cos) {
         /* cos(+-2*u) = 1 - 2*sin^2(u) = 2*cos^2(u) - 1: eliminates an SFU
          * trig on every GPU generation. */
         int pick = sin_idx >= 0 ? sin_idx : cos_idx;
         struct trig_entry *e1 = &entries[pick];
         if (!ensure_dominates(&e1->alu->def, &e2->alu->instr))
            continue;
         e1->is_base = true;

         b.cursor = nir_before_instr(&e2->alu->instr);
         b.fp_math_ctrl = e2->alu->fp_math_ctrl;
         nir_def *t = &e1->alu->def;
         nir_def *t2 = nir_fmul(&b, t, t);
         nir_def *res =
            e1->is_cos
               ? nir_ffma(&b, t2, nir_imm_float(&b, 2.0f), nir_imm_float(&b, -1.0f))
               : nir_ffma(&b, t2, nir_imm_float(&b, -2.0f), nir_imm_float(&b, 1.0f));
         nir_def_replace(&e2->alu->def, res);
         e2->removed = true;
         progress = true;
         continue;
      }

      /* sin(+-2*u) = +-2 * sin(u) * cos(u).
       * Always profitable when both sin(u) and cos(u) already exist; on native
       * sinc targets also profitable when only one exists because sin(u) and
       * cos(u) share quadrant reduction or use half-turn cosine reduction. */
      if (sin_idx >= 0 && cos_idx >= 0) {
         struct trig_entry *es = &entries[sin_idx];
         struct trig_entry *ec = &entries[cos_idx];
         if (!ensure_dominates(&es->alu->def, &e2->alu->instr) ||
             !ensure_dominates(&ec->alu->def, &e2->alu->instr))
            continue;
         es->is_base = true;
         ec->is_base = true;

         b.cursor = nir_before_instr(&e2->alu->instr);
         b.fp_math_ctrl = e2->alu->fp_math_ctrl;
         nir_def *prod = nir_fmul(&b, &es->alu->def, &ec->alu->def);
         nir_def *res =
            nir_fmul_imm(&b, prod, match_sign < 0 ? -2.0f : 2.0f);
         nir_def_replace(&e2->alu->def, res);
         e2->removed = true;
         progress = true;
      } else if (has_native_sinc) {
         int pick = sin_idx >= 0 ? sin_idx : cos_idx;
         struct trig_entry *e1 = &entries[pick];
         if (!ensure_dominates(&e1->alu->def, &e2->alu->instr))
            continue;
         e1->is_base = true;

         b.cursor = nir_before_instr(&e2->alu->instr);
         b.fp_math_ctrl = e2->alu->fp_math_ctrl;
         nir_def *e1_arg = e1->alu->src[0].src.ssa;
         nir_def *partner =
            e1->is_cos ? nir_fsin(&b, e1_arg) : nir_fcos(&b, e1_arg);
         nir_def *s_def = e1->is_cos ? partner : &e1->alu->def;
         nir_def *c_def = e1->is_cos ? &e1->alu->def : partner;
         nir_def *prod = nir_fmul(&b, s_def, c_def);
         nir_def *res =
            nir_fmul_imm(&b, prod, match_sign < 0 ? -2.0f : 2.0f);
         nir_def_replace(&e2->alu->def, res);
         e2->removed = true;
         progress = true;
      }
   }

   free(entries);
   return progress;
}

/* Strip a multiplicative constant factor from `val` if it matches `target_c`. */
static nir_def *
strip_const_factor(nir_def *val, float target_c)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(val, 0));
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
      return NULL;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->fp_math_ctrl & nir_fp_exact)
      return NULL;
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar sc = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      if (nir_scalar_is_const(sc) && (float)nir_scalar_as_float(sc) == target_c) {
         nir_scalar other =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         if (other.def->num_components == 1)
            return other.def;
      }
   }
   return NULL;
}

/* If `val` is `fmul(sin_u, other)` (or `fmul(other, sin_u)`) where `sin_u` is
 * `fsin(u)`, reassociate `(sin_u * other) * rcp_u` into `(sin_u * rcp_u) * other`
 * so `sin(u) * frcp(u)` can be CSE'd and collapsed into native sinc. */
static nir_def *
build_scaled_rcp_product(nir_builder *b, nir_def *num, nir_def *rcp_u,
                         nir_def *u, float rcp_scale)
{
   nir_def *stripped = strip_const_factor(num, 1.0f / rcp_scale);
   if (stripped) {
      nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(stripped, 0));
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fmul) {
         nir_alu_instr *m = nir_def_as_alu(s.def);
         if (!(m->fp_math_ctrl & nir_fp_exact)) {
            for (unsigned i = 0; i < 2; i++) {
               nir_scalar op =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
               if (nir_scalar_is_alu(op) &&
                   nir_scalar_alu_op(op) == nir_op_fsin &&
                   op.def->num_components == 1 &&
                   nir_def_as_alu(op.def)->src[0].src.ssa == u) {
                  nir_scalar other =
                     nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
                  if (other.def->num_components == 1) {
                     nir_def *sinc = nir_fmul(b, op.def, rcp_u);
                     return nir_fmul(b, sinc, other.def);
                  }
               }
            }
         }
      }
      return nir_fmul(b, stripped, rcp_u);
   }

   return nir_fmul(b, num, nir_fmul_imm(b, rcp_u, rcp_scale));
}

struct div_entry {
   nir_alu_instr *alu;
   bool is_fdiv;
   bool handled;
};

static inline nir_def *
div_entry_denom(const nir_alu_instr *alu)
{
   return alu->op == nir_op_frcp ? alu->src[0].src.ssa : alu->src[1].src.ssa;
}

static bool
has_non_div_uses(nir_def *def)
{
   nir_foreach_use(use, def) {
      if (nir_src_is_if(use))
         return true;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->type != nir_instr_type_alu)
         return true;
      nir_alu_instr *ua = nir_instr_as_alu(ui);
      if (ua->op != nir_op_frcp && ua->op != nir_op_fdiv)
         return true;
   }
   return false;
}

/* Reuse a single frcp(u) across power-of-two scaled denominators
 * frcp(+-2^k * u) and fdiv(num, +-2^k * u) for |k| <= 4. */
static bool
opt_pow2_scaled_rcp(nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_dominance);

   unsigned cap = 32, count = 0;
   struct div_entry *entries = malloc(cap * sizeof(*entries));

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op != nir_op_frcp && alu->op != nir_op_fdiv) ||
             alu->def.num_components != 1 || alu->def.bit_size != 32)
            continue;
         if (alu->fp_math_ctrl &
             (nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan))
            continue;

         nir_def *denom = div_entry_denom(alu);
         if (denom->num_components != 1)
            continue;
         if (alu->op == nir_op_fdiv && alu->src[0].src.ssa->num_components != 1)
            continue;

         if (count == cap) {
            cap *= 2;
            entries = realloc(entries, cap * sizeof(*entries));
         }
         entries[count++] = (struct div_entry){
            .alu = alu,
            .is_fdiv = alu->op == nir_op_fdiv,
            .handled = false,
         };
      }
   }

   if (count < 2) {
      free(entries);
      return false;
   }

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   for (unsigned i = 0; i < count; i++) {
      if (entries[i].handled)
         continue;

      /* Read denominators live from still-live instructions because earlier
       * groups may have replaced a denominator def via nir_def_replace(). */
      nir_def *denom_i = div_entry_denom(entries[i].alu);
      if (denom_i->num_components != 1)
         continue;
      nir_scalar base_i;
      float scale_i;
      decompose_fp_scale(nir_get_scalar(denom_i, 0), &base_i, &scale_i);

      /* Gather all entries in the same block (or dominated by entries[i])
       * that share the same base with an exact power-of-two scale ratio. */
      unsigned group[16];
      float group_scales[16];
      unsigned gcnt = 0;
      group[gcnt] = i;
      group_scales[gcnt] = scale_i;
      gcnt++;

      for (unsigned j = i + 1; j < count && gcnt < ARRAY_SIZE(group); j++) {
         if (entries[j].handled)
            continue;
         nir_def *denom_j = div_entry_denom(entries[j].alu);
         if (denom_j->num_components != 1)
            continue;
         nir_scalar base_j;
         float scale_j;
         decompose_fp_scale(nir_get_scalar(denom_j, 0), &base_j, &scale_j);

         if (!nir_scalar_equal(base_i, base_j))
            continue;
         int sgn = 1, exp = 0;
         if (!exact_pow2_ratio(scale_j, scale_i, 4, &sgn, &exp))
            continue;
         /* Only combine distinct denominators (same denominator is standard CSE). */
         nir_block *bi = entries[i].alu->instr.block;
         nir_block *bj = entries[j].alu->instr.block;
         if (bi != bj && !nir_block_dominates(bi, bj))
            continue;
         group[gcnt] = j;
         group_scales[gcnt] = scale_j;
         gcnt++;
      }

      if (gcnt < 2)
         continue;

      /* Verify at least two distinct scales exist in the group. */
      bool has_diff_scale = false;
      for (unsigned k = 1; k < gcnt; k++) {
         if (group_scales[k] != group_scales[0]) {
            has_diff_scale = true;
            break;
         }
      }
      if (!has_diff_scale)
         continue;

      /* Prefer a canonical denominator that still has other uses (e.g. u used
       * by fsin(u) so 2*u can become completely dead), provided it can dominate
       * the earliest entry in the group. */
      nir_instr *earliest = &entries[group[0]].alu->instr;
      unsigned canon_k = 0;
      for (unsigned k = 0; k < gcnt; k++) {
         nir_def *dk = div_entry_denom(entries[group[k]].alu);
         if (has_non_div_uses(dk) &&
             (def_dominates_instr(dk, earliest) ||
              can_hoist_before(nir_def_instr(dk), earliest, 4))) {
            canon_k = k;
            break;
         }
      }

      nir_def *canon_denom = div_entry_denom(entries[group[canon_k]].alu);
      float canon_scale = group_scales[canon_k];
      if (!ensure_dominates(canon_denom, earliest)) {
         canon_k = 0;
         canon_denom = div_entry_denom(entries[group[0]].alu);
         canon_scale = group_scales[0];
      }

      /* Emit a single frcp(canon_denom) right before `earliest`. */
      b.cursor = nir_before_instr(earliest);
      b.fp_math_ctrl = entries[group[canon_k]].alu->fp_math_ctrl;
      nir_def *rcp_canon = nir_frcp(&b, canon_denom);

      for (unsigned k = 0; k < gcnt; k++) {
         struct div_entry *ek = &entries[group[k]];
         int sgn = 1, exp = 0;
         if (!exact_pow2_ratio(group_scales[k], canon_scale, 4, &sgn, &exp))
            continue;

         float rcp_scale = ldexpf((float)sgn, -exp);
         b.cursor = nir_before_instr(&ek->alu->instr);
         b.fp_math_ctrl = ek->alu->fp_math_ctrl;

         if (ek->is_fdiv) {
            nir_def *num = ek->alu->src[0].src.ssa;
            nir_def *res =
               (rcp_scale == 1.0f)
                  ? nir_fmul(&b, num, rcp_canon)
                  : build_scaled_rcp_product(&b, num, rcp_canon, canon_denom,
                                             rcp_scale);
            nir_def_replace(&ek->alu->def, res);
         } else if (rcp_scale == 1.0f) {
            /* If this frcp(u) multiplies `fmul(other, fsin(u))`, reassociate
             * into `fmul(other, fmul(fsin(u), rcp_canon))` so nir_opt_cse can
             * share `sin(u) * rcp(u)` with the double-angle sinc term and
             * Pass 4 can collapse it directly into native fsinc_agx3. */
            if (list_is_singular(&ek->alu->def.uses)) {
               nir_src *use =
                  list_first_entry(&ek->alu->def.uses, nir_src, use_link);
               if (!nir_src_is_if(use) &&
                   nir_src_use_instr(use)->type == nir_instr_type_alu) {
                  nir_alu_instr *um = nir_instr_as_alu(nir_src_use_instr(use));
                  if (um->op == nir_op_fmul && um->def.num_components == 1 &&
                      um->def.bit_size == 32 &&
                      !(um->fp_math_ctrl & nir_fp_exact)) {
                     nir_def *other =
                        (um->src[0].src.ssa == &ek->alu->def)
                           ? um->src[1].src.ssa
                           : um->src[0].src.ssa;
                     nir_scalar os =
                        other->num_components == 1
                           ? nir_scalar_chase_movs(nir_get_scalar(other, 0))
                           : nir_get_scalar(other, 0);
                     if (other->num_components == 1 &&
                         nir_scalar_is_alu(os) &&
                         nir_scalar_alu_op(os) == nir_op_fmul &&
                         !(nir_def_as_alu(os.def)->fp_math_ctrl & nir_fp_exact)) {
                        for (unsigned si = 0; si < 2; si++) {
                           nir_scalar op = nir_scalar_chase_movs(
                              nir_scalar_chase_alu_src(os, si));
                           if (nir_scalar_is_alu(op) &&
                               nir_scalar_alu_op(op) == nir_op_fsin &&
                               op.def->num_components == 1 &&
                               nir_def_as_alu(op.def)->src[0].src.ssa ==
                                  canon_denom) {
                              nir_scalar rem = nir_scalar_chase_movs(
                                 nir_scalar_chase_alu_src(os, 1 - si));
                              if (rem.def->num_components == 1) {
                                 b.cursor = nir_before_instr(&um->instr);
                                 b.fp_math_ctrl = um->fp_math_ctrl;
                                 nir_def *sinc =
                                    nir_fmul(&b, op.def, rcp_canon);
                                 nir_def_replace(&um->def,
                                                 nir_fmul(&b, rem.def, sinc));
                                 if (list_is_empty(&ek->alu->def.uses))
                                    nir_instr_remove(&ek->alu->instr);
                                 ek->handled = true;
                                 progress = true;
                                 goto next_group_entry;
                              }
                           }
                        }
                     }
                  }
               }
            }
            nir_def_replace(&ek->alu->def, rcp_canon);
         } else {
            /* If this frcp has a single fmul user whose other operand cancels
             * rcp_scale (e.g. (2 * sin(u) * cos(u)) * (0.5 * rcp(u))), fold
             * the scaling directly at the user. */
            if (list_is_singular(&ek->alu->def.uses)) {
               nir_src *use =
                  list_first_entry(&ek->alu->def.uses, nir_src, use_link);
               if (!nir_src_is_if(use) &&
                   nir_src_use_instr(use)->type == nir_instr_type_alu) {
                  nir_instr *ui = nir_src_use_instr(use);
                  nir_alu_instr *um = nir_instr_as_alu(ui);
                  if (um->op == nir_op_fmul && um->def.num_components == 1 &&
                      um->def.bit_size == 32 &&
                      !(um->fp_math_ctrl & nir_fp_exact)) {
                     nir_def *other =
                        (um->src[0].src.ssa == &ek->alu->def)
                           ? um->src[1].src.ssa
                           : um->src[0].src.ssa;
                     if (other->num_components == 1 &&
                         strip_const_factor(other, 1.0f / rcp_scale)) {
                        b.cursor = nir_before_instr(&um->instr);
                        b.fp_math_ctrl = um->fp_math_ctrl;
                        nir_def *res = build_scaled_rcp_product(
                           &b, other, rcp_canon, canon_denom, rcp_scale);
                        nir_def_replace(&um->def, res);
                        if (list_is_empty(&ek->alu->def.uses))
                           nir_instr_remove(&ek->alu->instr);
                        ek->handled = true;
                        progress = true;
                        continue;
                     }
                  }
               }
            }
            nir_def_replace(&ek->alu->def,
                            nir_fmul_imm(&b, rcp_canon, rcp_scale));
         }
         ek->handled = true;
         progress = true;
      next_group_entry:;
      }
   }

   free(entries);
   return progress;
}

/* Match `u = d * (pi/2)` where `d` is scalar float32 with `min_lo <= d <= max_hi`
 * and !nan. Allows direct quarter-turn reduction in units of pi/2 without
 * multiplying by pi/2 and then by 2/pi back. */
static nir_def *
match_half_pi_scaled(nir_def *u, const struct fp_interval *ivs,
                     unsigned n_ssa, double min_lo, double max_hi,
                     struct fp_interval *id_out)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(u, 0));
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
      return NULL;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->fp_math_ctrl & nir_fp_exact)
      return NULL;

   const uint32_t half_pi_bits = 0x3fc90fdbu;
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar sc = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      if (nir_scalar_is_const(sc) &&
          fui((float)nir_scalar_as_float(sc)) == half_pi_bits) {
         nir_scalar d =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         if (d.def->num_components != 1 || d.def->bit_size != 32)
            continue;
         struct fp_interval id = iv_get(ivs, n_ssa, d.def);
         if (!id.may_be_nan && id.lo >= min_lo && id.hi <= max_hi) {
            if (id_out)
               *id_out = id;
            return d.def;
         }
      }
   }
   return NULL;
}

/* On native sinc targets (AGX3), use sound interval bounds to lower:
 *   1. sinc(u) = sin(u) / u for |u| <= pi/2 directly to (2/pi) * fsinc_agx3(u*2/pi)
 *   2. cos(u) for |u| <= pi to 5-op half-turn cosine (dropping small-angle clamp
 *      when |u| >= 2^-6)
 *   3. sin(u) for u in [pi/2, pi] to 3-op second-quadrant reduction
 *   4. sin(u) for |u| <= pi/2 to quarter-turn reduction
 */
static bool
opt_bounded_native_trig(nir_function_impl *impl, const struct fp_interval *ivs,
                        unsigned n_ssa)
{
   const double half_pi_hi = (double)uif(0x3fc90fdbu);
   const double pi_hi = (double)uif(0x40490fdbu);
   const bool ftz32 = nir_is_denorm_flush_to_zero(
      impl->function->shader->info.float_controls_execution_mode, 32);

   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   /* Pass 1: Collapse quarter-turn sinc(u) = sin(u) / u -> (2/pi)*fsinc_agx3(r). */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 || alu->def.bit_size != 32)
            continue;
         if (alu->fp_math_ctrl &
             (nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan))
            continue;

         nir_alu_instr *sin_alu = NULL;
         nir_def *u = NULL;
         nir_def *extra_factor = NULL;

         if (alu->op == nir_op_fdiv) {
            nir_def *num = alu->src[0].src.ssa;
            nir_def *den = alu->src[1].src.ssa;
            if (num->num_components == 1 && den->num_components == 1 &&
                nir_def_instr(num)->type == nir_instr_type_alu) {
               nir_alu_instr *na = nir_def_as_alu(num);
               if (na->op == nir_op_fsin && !(na->fp_math_ctrl & nir_fp_exact) &&
                   na->src[0].src.ssa == den) {
                  sin_alu = na;
                  u = den;
               }
            }
         } else if (alu->op == nir_op_fmul) {
            for (unsigned i = 0; i < 2; i++) {
               nir_def *s0 = alu->src[i].src.ssa;
               nir_def *s1 = alu->src[1 - i].src.ssa;
               if (s0->num_components != 1 || s1->num_components != 1)
                  continue;
               if (nir_def_instr(s0)->type != nir_instr_type_alu ||
                   nir_def_instr(s1)->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *a0 = nir_def_as_alu(s0);
               nir_alu_instr *a1 = nir_def_as_alu(s1);
               if (a1->op != nir_op_frcp ||
                   (a1->fp_math_ctrl &
                    (nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan)))
                  continue;
               if (a0->op == nir_op_fsin &&
                   !(a0->fp_math_ctrl & nir_fp_exact) &&
                   a0->src[0].src.ssa->num_components == 1 &&
                   a0->src[0].src.ssa == a1->src[0].src.ssa) {
                  sin_alu = a0;
                  u = a0->src[0].src.ssa;
                  break;
               }
               /* Also match reassociated `fmul(fmul(other, fsin(u)), frcp(u))`. */
               if (a0->op == nir_op_fmul &&
                   !(a0->fp_math_ctrl &
                     (nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan))) {
                  for (unsigned j = 0; j < 2; j++) {
                     nir_def *c0 = a0->src[j].src.ssa;
                     nir_def *c1 = a0->src[1 - j].src.ssa;
                     if (c0->num_components != 1 || c1->num_components != 1 ||
                         nir_def_instr(c0)->type != nir_instr_type_alu)
                        continue;
                     nir_alu_instr *ca = nir_def_as_alu(c0);
                     if (ca->op == nir_op_fsin &&
                         !(ca->fp_math_ctrl & nir_fp_exact) &&
                         ca->src[0].src.ssa->num_components == 1 &&
                         ca->src[0].src.ssa == a1->src[0].src.ssa) {
                        sin_alu = ca;
                        u = ca->src[0].src.ssa;
                        extra_factor = c1;
                        break;
                     }
                  }
                  if (sin_alu)
                     break;
               }
            }
         }

         if (!sin_alu || !u)
            continue;

         struct fp_interval iu = iv_get(ivs, n_ssa, u);
         if (iu.may_be_nan || iu.lo < -half_pi_hi || iu.hi > half_pi_hi)
            continue;

         b.cursor = nir_before_instr(instr);
         b.fp_math_ctrl = nir_fp_no_fast_math;
         nir_def *inv_half_pi = nir_imm_float(&b, uif(0x3f22f983u));
         nir_def *unit_d =
            match_half_pi_scaled(u, ivs, n_ssa, -1.0, 1.0, NULL);
         nir_def *r = unit_d ? unit_d : nir_fmul(&b, u, inv_half_pi);
         nir_def *res = nir_fmul(&b, nir_fsinc_agx3(&b, r), inv_half_pi);
         if (extra_factor) {
            b.fp_math_ctrl = alu->fp_math_ctrl;
            res = nir_fmul(&b, extra_factor, res);
         }
         nir_def_replace(&alu->def, res);
         progress = true;
      }
   }

   /* Pass 2: Lower remaining tightly bounded fsin/fcos directly to short
    * native fsinc_agx3 sequences. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op != nir_op_fsin && alu->op != nir_op_fcos) ||
             alu->def.num_components != 1 || alu->def.bit_size > 32)
            continue;
         if (list_is_empty(&alu->def.uses))
            continue;

         nir_def *x_orig = alu->src[0].src.ssa;
         if (x_orig->num_components != 1)
            continue;

         struct fp_interval ix = iv_get(ivs, n_ssa, x_orig);
         if (ix.may_be_nan)
            continue;

         const unsigned bits = x_orig->bit_size;
         const bool cosine = alu->op == nir_op_fcos;
         const bool exact_trig = (alu->fp_math_ctrl & nir_fp_exact) != 0;

         if (cosine && ix.lo >= -pi_hi && ix.hi <= pi_hi) {
            b.cursor = nir_before_instr(instr);
            b.fp_math_ctrl = nir_fp_no_fast_math;
            struct fp_interval id;
            nir_def *d =
               (!exact_trig && bits == 32)
                  ? match_half_pi_scaled(x_orig, ivs, n_ssa, -2.0, 2.0, &id)
                  : NULL;
            nir_def *r;
            if (d) {
               nir_def *minus_d =
                  id.lo >= 0.0   ? nir_fneg(&b, d)
                  : id.hi <= 0.0 ? d
                                 : nir_fneg(&b, nir_fabs(&b, d));
               r = nir_fadd(&b, minus_d, nir_imm_float(&b, 1.0f));
            } else {
               nir_def *x = nir_f2f32(&b, x_orig);
               nir_def *minus =
                  ix.lo >= 0.0   ? nir_fneg(&b, x)
                  : ix.hi <= 0.0 ? x
                                 : nir_fneg(&b, nir_fabs(&b, x));
               r = nir_ffma(&b, minus, nir_imm_float(&b, uif(0x3f22f984u)),
                            nir_imm_float(&b, 1.0f));
               r = nir_ffma(&b, minus, nir_imm_float(&b, uif(0xb311b1bcu)), r);
            }
            nir_def *res = nir_fmul(&b, nir_fsinc_agx3(&b, r), r);
            if (ix.lo < 0x1p-6 && ix.hi > -0x1p-6) {
               res = nir_bcsel(&b,
                               nir_flt(&b, nir_imm_float(&b, 1.0f - 0x1p-13f), r),
                               nir_imm_float(&b, 1.0f), res);
            }
            if (bits != 32)
               res = nir_f2fN(&b, res, bits);
            nir_def_replace(&alu->def, res);
            progress = true;
         } else if (!cosine && ix.lo >= half_pi_hi && ix.hi <= pi_hi) {
            /* Second quadrant: sin(x) = sin(pi - x) with r = 2 - x*(2/pi) in
             * [-5.6e-8, 1.0]. */
            b.cursor = nir_before_instr(instr);
            b.fp_math_ctrl = nir_fp_no_fast_math;
            nir_def *d =
               (!exact_trig && bits == 32)
                  ? match_half_pi_scaled(x_orig, ivs, n_ssa, 1.0, 2.0, NULL)
                  : NULL;
            nir_def *r;
            if (d) {
               r = nir_fadd(&b, nir_fneg(&b, d), nir_imm_float(&b, 2.0f));
            } else {
               nir_def *x = nir_f2f32(&b, x_orig);
               nir_def *neg_x = nir_fneg(&b, x);
               r = nir_ffma(&b, neg_x, nir_imm_float(&b, uif(0x3f22f983u)),
                            nir_imm_float(&b, 2.0f));
               r = nir_ffma(&b, neg_x, nir_imm_float(&b, uif(0x32dc9c88u)), r);
            }
            nir_def *res = nir_fmul(&b, nir_fsinc_agx3(&b, r), r);
            if (bits != 32)
               res = nir_f2fN(&b, res, bits);
            nir_def_replace(&alu->def, res);
            progress = true;
         } else if (!cosine && ix.lo >= -half_pi_hi && ix.hi <= half_pi_hi) {
            /* First/fourth quadrant: |r| = |x * 2/pi| <= 1.0 directly. */
            b.cursor = nir_before_instr(instr);
            b.fp_math_ctrl = nir_fp_no_fast_math;
            nir_def *x = nir_f2f32(&b, x_orig);
            nir_def *d =
               (!exact_trig && bits == 32)
                  ? match_half_pi_scaled(x_orig, ivs, n_ssa, -1.0, 1.0, NULL)
                  : NULL;
            nir_def *r =
               d ? d : nir_fmul(&b, x, nir_imm_float(&b, uif(0x3f22f983u)));
            nir_def *res = nir_fmul(&b, nir_fsinc_agx3(&b, r), r);
            if (ix.lo < 0x1p-12 && ix.hi > -0x1p-12) {
               nir_def *small = x;
               if (bits == 32 && ftz32)
                  small = nir_fcanonicalize(&b, small);
               res = nir_bcsel(&b,
                               nir_flt_imm(&b, nir_fabs(&b, x), 0x1p-12f),
                               small, res);
            }
            if (bits != 32)
               res = nir_f2fN(&b, res, bits);
            nir_def_replace(&alu->def, res);
            progress = true;
         }
      }
   }

   return progress;
}

bool
agx_nir_opt_trig_identities(nir_shader *shader, bool has_native_sinc)
{
   /* Fast early exit when the shader contains no trig, rcp, or fdiv ops. */
   bool has_trig = false;
   bool has_div = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble)
         continue;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            switch (nir_instr_as_alu(instr)->op) {
            case nir_op_fsin:
            case nir_op_fcos:
               has_trig = true;
               break;
            case nir_op_frcp:
            case nir_op_fdiv:
               has_div = true;
               break;
            default:
               break;
            }
         }
      }
   }

   if (!has_trig && !has_div)
      return false;

   bool progress = false;

   /* Step 1: Sound interval analysis & redundant guard folding (strict IEEE
    * NaN tracking — never relies on fast-math to clear may_be_nan). */
   bool folded_guards = false;
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble)
         continue;
      if (compute_intervals_and_fold_guards(impl, NULL, NULL, true, false)) {
         folded_guards = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      }
   }

   if (folded_guards) {
      progress = true;
      NIR_PASS(_, shader, nir_opt_constant_folding);
      NIR_PASS(_, shader, nir_opt_dead_cf);
      NIR_PASS(_, shader, nir_opt_dce);
   }

   /* Step 2: Double-angle trig identities (all GPUs; synthesizes partner cos/sin
    * when native sinc lowering shares reduction). */
   bool trig_changed = false;
   if (has_trig) {
      nir_foreach_function_impl(impl, shader) {
         if (impl->function->is_preamble)
            continue;
         if (opt_double_angle_trig(impl, has_native_sinc)) {
            trig_changed = true;
            nir_progress(true, impl, nir_metadata_control_flow);
         }
      }
   }

   /* Step 3: Power-of-two scaled reciprocal / division CSE (all GPUs). */
   bool div_changed = false;
   if (has_div) {
      nir_foreach_function_impl(impl, shader) {
         if (impl->function->is_preamble)
            continue;
         if (opt_pow2_scaled_rcp(impl)) {
            div_changed = true;
            nir_progress(true, impl, nir_metadata_control_flow);
         }
      }
   }

   if (trig_changed || div_changed) {
      progress = true;
      NIR_PASS(_, shader, nir_opt_cse);
      NIR_PASS(_, shader, nir_opt_dce);
   }

   /* Step 4: Bounded native sinc & quadrant-specialized lowering (AGX3). */
   if (has_native_sinc && has_trig) {
      bool lowered = false;
      nir_foreach_function_impl(impl, shader) {
         if (impl->function->is_preamble)
            continue;
         struct fp_interval *ivs = NULL;
         unsigned n_ssa = 0;
         compute_intervals_and_fold_guards(impl, &ivs, &n_ssa, false, true);
         if (opt_bounded_native_trig(impl, ivs, n_ssa)) {
            lowered = true;
            nir_progress(true, impl, nir_metadata_control_flow);
         }
         free(ivs);
      }
      if (lowered) {
         progress = true;
         NIR_PASS(_, shader, nir_opt_cse);
         NIR_PASS(_, shader, nir_opt_dce);
      }
   }

   return progress;
}
