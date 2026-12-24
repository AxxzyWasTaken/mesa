/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <float.h>
#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/half_float.h"
#include "util/set.h"
#include "util/u_dynarray.h"

/*
 * Guard zero-effect clamped-threshold blend tails behind a minimal sufficient
 * bypass predicate derived from existing threshold comparisons.
 *
 * Shaders frequently evaluate multi-stage distance/fade/vignette factor
 * calculations (e.g. clamped linearstep + smoothstep + fmax) followed by a
 * conditional effect/blend tail:
 *
 *   t0 = (a0 >= x0) ? 0.0 : clamp(...)
 *   t1 = (a1 >= x1) ? 0.0 : clamp(...)
 *   t  = fmax(t0, t1)
 *   s  = fmax(smoothstep((t0 - k) * scale), t1)
 *   if (0.0 < s || extra_cond) {
 *      ... expensive effect (e.g. texture fetch + blends) ...
 *   } else {
 *      out_j = mix(base_j, color_j, t)
 *   }
 *   res_j = phi(then_j, else_j)
 *
 * When (a0 >= x0) && (a1 >= x1) && !extra_cond holds, t == 0.0, s == 0.0,
 * the inner `if` takes its identity arm, and under fast-math every merge phi
 * reduces identically to base_j. Wrapping the exclusive backward slice in the
 * predecessor block together with the inner `if` behind:
 *
 *   if (!(a0 >= x0) || !(a1 >= x1) || extra_cond) {
 *      <exclusive factor & blend-prep ALU>
 *      <inner if + merge phis>
 *   }
 *   out_j = phi(inner_res_j, base_j)
 *
 * skips the entire factor chain, smoothstep, and blend arithmetic whenever the
 * subgroup lies inside the zero-effect region, while remaining bit-exact on
 * NaN inputs (for NaN x0/a0, `a0 >= x0` is false so `!(a0 >= x0)` is true and
 * the original code runs; for NaN in `extra_cond`, `extra_cond` preserves the
 * original branch outcome).
 */

#define AGX_GUARD_ZERO_MAX_PHIS  16
#define AGX_GUARD_ZERO_MAX_ATOMS 4
#define AGX_GUARD_ZERO_MAX_SLICE 256
#define AGX_GUARD_ZERO_MAX_DEPTH 16

#define FLAG_PINNED   (1u << 0)
#define FLAG_IN_SLICE (1u << 1)

struct cond_atom {
   nir_def *def;
   bool want_true;
};

struct atom_set {
   struct cond_atom atoms[AGX_GUARD_ZERO_MAX_ATOMS];
   unsigned count;
};

struct phi_channel {
   nir_phi_instr *phi;
   nir_scalar base;
   bool is_blend;
};

struct slice_cost {
   unsigned total;
   unsigned tex;
   unsigned loads;
   unsigned sfu;
   unsigned alu;
};

static inline bool
alu_is_fast_math(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan));
}

static inline bool
is_scalar_float_def(const nir_def *def)
{
   return def->num_components == 1 &&
          (def->bit_size == 16 || def->bit_size == 32);
}

static inline bool
scalar_is_float_const(nir_scalar s, double val)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;
   return nir_scalar_as_float(s) == val;
}

static bool
scalar_is_fneg_of(nir_scalar s, nir_scalar target)
{
   s = nir_scalar_chase_movs(s);
   target = nir_scalar_chase_movs(target);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fneg)
      return false;
   return nir_scalar_equal(nir_scalar_chase_alu_src(s, 0), target);
}

static bool
match_one_minus(nir_scalar s, nir_scalar *t_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   const nir_alu_instr *alu = nir_scalar_as_alu(s);
   if (alu->op != nir_op_fadd || !alu_is_fast_math(alu))
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
      if (!scalar_is_float_const(c, 1.0))
         continue;
      if (nir_scalar_is_alu(other) &&
          nir_scalar_alu_op(other) == nir_op_fneg) {
         *t_out = nir_scalar_chase_alu_src(other, 0);
         return !nir_scalar_is_const(*t_out);
      }
   }
   return false;
}

static bool
is_def_outside_if(const nir_def *def, const nir_block *pred_block)
{
   return nir_block_dominates(nir_def_block(def), (nir_block *)pred_block);
}

/* Match `termA = base * (1 - t)`, `ffma(-base, t, base)`, or
 * `ffma(base, -t, base)` under fast-math. */
static bool
match_term_a(nir_scalar s, nir_scalar expected_t, const nir_block *pred_block,
             nir_scalar *base_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || !is_scalar_float_def(s.def))
      return false;

   const nir_alu_instr *alu = nir_scalar_as_alu(s);
   if (!alu_is_fast_math(alu))
      return false;

   if (alu->op == nir_op_fmul) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar omt = nir_scalar_chase_alu_src(s, i);
         nir_scalar inner_t;
         if (!match_one_minus(omt, &inner_t) ||
             !nir_scalar_equal(inner_t, expected_t))
            continue;
         nir_scalar base = nir_scalar_chase_alu_src(s, 1 - i);
         if (is_def_outside_if(base.def, pred_block)) {
            *base_out = base;
            return true;
         }
      }
      return false;
   }

   if (alu->op == nir_op_ffma) {
      nir_scalar base = nir_scalar_chase_alu_src(s, 2);
      if (!is_def_outside_if(base.def, pred_block))
         return false;

      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar s_i = nir_scalar_chase_alu_src(s, i);
         nir_scalar s_j = nir_scalar_chase_alu_src(s, 1 - i);

         /* ffma(-base, t, base) */
         if (nir_scalar_equal(s_i, expected_t) &&
             scalar_is_fneg_of(s_j, base)) {
            *base_out = base;
            return true;
         }

         /* ffma(base, -t, base) */
         if (nir_scalar_equal(s_j, base) &&
             scalar_is_fneg_of(s_i, expected_t)) {
            *base_out = base;
            return true;
         }
      }
   }

   return false;
}

/* Match a fast-math scalar blend expression that evaluates to `base` when
 * `t == 0.0`. `t` must be defined in `pred_block` (or dominate it), and
 * `base` must dominate `pred_block`. */
static bool
match_zero_identity_blend(nir_scalar val, const nir_block *pred_block,
                          bool has_t, nir_scalar expected_t,
                          nir_scalar *t_out, nir_scalar *base_out)
{
   val = nir_scalar_chase_movs(val);
   if (!nir_scalar_is_alu(val) || !is_scalar_float_def(val.def))
      return false;

   const nir_alu_instr *alu = nir_scalar_as_alu(val);
   if (!alu_is_fast_math(alu))
      return false;

   if (alu->op == nir_op_flrp) {
      nir_scalar base = nir_scalar_chase_alu_src(val, 0);
      nir_scalar t = nir_scalar_chase_alu_src(val, 2);
      if (nir_scalar_is_const(t) || !is_def_outside_if(t.def, pred_block) ||
          !is_def_outside_if(base.def, pred_block))
         return false;
      if (has_t && !nir_scalar_equal(t, expected_t))
         return false;
      *t_out = t;
      *base_out = base;
      return true;
   }

   if (alu->op == nir_op_ffma) {
      nir_scalar s2 = nir_scalar_chase_alu_src(val, 2);

      /* Form 1: ffma(other, t, termA(base, t)) */
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar t = nir_scalar_chase_alu_src(val, i);
         if (nir_scalar_is_const(t) || !is_def_outside_if(t.def, pred_block))
            continue;
         if (has_t && !nir_scalar_equal(t, expected_t))
            continue;

         nir_scalar base;
         if (match_term_a(s2, t, pred_block, &base)) {
            *t_out = t;
            *base_out = base;
            return true;
         }
      }

      /* Form 2: ffma(t, diff, base) where diff = other - base (or any finite
       * expression — under fast-math, ffma(0.0, diff, base) == base). Require
       * diff to be a subtraction or single-arm expression so we match real
       * blends rather than arbitrary FMAs with a zeroable factor. */
      if (is_def_outside_if(s2.def, pred_block)) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar t = nir_scalar_chase_alu_src(val, i);
            nir_scalar diff = nir_scalar_chase_alu_src(val, 1 - i);
            if (nir_scalar_is_const(t) || !is_def_outside_if(t.def, pred_block))
               continue;
            if (has_t && !nir_scalar_equal(t, expected_t))
               continue;
            if (!nir_scalar_is_alu(diff))
               continue;
            const nir_alu_instr *dalu = nir_scalar_as_alu(diff);
            if (dalu->op != nir_op_fadd || !alu_is_fast_math(dalu))
               continue;
            nir_scalar d0 = nir_scalar_chase_alu_src(diff, 0);
            nir_scalar d1 = nir_scalar_chase_alu_src(diff, 1);
            if (scalar_is_fneg_of(d0, s2) || scalar_is_fneg_of(d1, s2)) {
               *t_out = t;
               *base_out = s2;
               return true;
            }
         }
      }

      /* Form 3: ffma(base, 1 - t, fmul(other, t)) */
      if (nir_scalar_is_alu(s2) && nir_scalar_alu_op(s2) == nir_op_fmul &&
          alu_is_fast_math(nir_scalar_as_alu(s2))) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar omt = nir_scalar_chase_alu_src(val, i);
            nir_scalar base = nir_scalar_chase_alu_src(val, 1 - i);
            nir_scalar t;
            if (!match_one_minus(omt, &t) ||
                !is_def_outside_if(t.def, pred_block) ||
                !is_def_outside_if(base.def, pred_block))
               continue;
            if (has_t && !nir_scalar_equal(t, expected_t))
               continue;
            nir_scalar m0 = nir_scalar_chase_alu_src(s2, 0);
            nir_scalar m1 = nir_scalar_chase_alu_src(s2, 1);
            if (nir_scalar_equal(m0, t) || nir_scalar_equal(m1, t)) {
               *t_out = t;
               *base_out = base;
               return true;
            }
         }
      }
      return false;
   }

   if (alu->op == nir_op_fadd) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar prod = nir_scalar_chase_alu_src(val, i);
         nir_scalar other = nir_scalar_chase_alu_src(val, 1 - i);
         if (!nir_scalar_is_alu(prod) ||
             nir_scalar_alu_op(prod) != nir_op_fmul ||
             !alu_is_fast_math(nir_scalar_as_alu(prod)))
            continue;

         for (unsigned p = 0; p < 2; ++p) {
            nir_scalar t = nir_scalar_chase_alu_src(prod, p);
            nir_scalar f = nir_scalar_chase_alu_src(prod, 1 - p);
            if (nir_scalar_is_const(t) || !is_def_outside_if(t.def, pred_block))
               continue;
            if (has_t && !nir_scalar_equal(t, expected_t))
               continue;

            nir_scalar base;
            if (match_term_a(other, t, pred_block, &base)) {
               *t_out = t;
               *base_out = base;
               return true;
            }

            if (is_def_outside_if(other.def, pred_block) &&
                nir_scalar_is_alu(f) && nir_scalar_alu_op(f) == nir_op_fadd &&
                alu_is_fast_math(nir_scalar_as_alu(f))) {
               nir_scalar d0 = nir_scalar_chase_alu_src(f, 0);
               nir_scalar d1 = nir_scalar_chase_alu_src(f, 1);
               if (scalar_is_fneg_of(d0, other) ||
                   scalar_is_fneg_of(d1, other)) {
                  *t_out = t;
                  *base_out = other;
                  return true;
               }
            }
         }
      }
   }

   return false;
}

static nir_scalar
chase_bool_inot(nir_scalar s, bool *want_true)
{
   s = nir_scalar_chase_movs(s);
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_inot &&
          s.def->bit_size == 1 && s.def->num_components == 1) {
      *want_true = !*want_true;
      s = nir_scalar_chase_alu_src(s, 0);
   }
   return s;
}

static bool
atom_set_add(struct atom_set *set, nir_scalar s, bool want_true,
             const nir_block *pred_block)
{
   s = chase_bool_inot(s, &want_true);
   if (nir_scalar_is_const(s))
      return (nir_scalar_as_uint(s) != 0) == want_true;
   if (s.def->bit_size != 1 || s.def->num_components != 1 || s.comp != 0)
      return false;
   if (!is_def_outside_if(s.def, pred_block))
      return false;

   for (unsigned i = 0; i < set->count; ++i) {
      if (set->atoms[i].def == s.def)
         return set->atoms[i].want_true == want_true;
   }

   if (set->count >= AGX_GUARD_ZERO_MAX_ATOMS)
      return false;

   set->atoms[set->count++] = (struct cond_atom){
      .def = s.def,
      .want_true = want_true,
   };
   return true;
}

static bool
atom_set_lookup_bool(const struct atom_set *set, nir_scalar s, bool *val_out)
{
   bool flip = false;
   s = nir_scalar_chase_movs(s);
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_inot &&
          s.def->bit_size == 1 && s.def->num_components == 1) {
      flip = !flip;
      s = nir_scalar_chase_alu_src(s, 0);
   }

   if (nir_scalar_is_const(s)) {
      *val_out = (nir_scalar_as_uint(s) != 0) ^ flip;
      return true;
   }

   if (s.def->bit_size != 1 || s.def->num_components != 1 || s.comp != 0)
      return false;

   for (unsigned i = 0; i < set->count; ++i) {
      if (set->atoms[i].def == s.def) {
         *val_out = set->atoms[i].want_true ^ flip;
         return true;
      }
   }

   return false;
}

static bool
round_eval_float(double r, unsigned bit_size, double *val_out)
{
   if (!isfinite(r))
      return false;

   if (bit_size == 16) {
      if (fabs(r) > 65504.0)
         return false;
      float f = (float)r;
      if (f != 0.0f && fabsf(f) < 6.103515625e-5f)
         return false;
      r = _mesa_half_to_float(_mesa_float_to_half(f));
      if (!isfinite(r) || (r != 0.0 && fabs(r) < 6.103515625e-5))
         return false;
   } else if (bit_size == 32) {
      float f = (float)r;
      if (!isfinite(f) || (f != 0.0f && fabsf(f) < FLT_MIN))
         return false;
      r = (double)f;
   } else {
      return false;
   }

   *val_out = r;
   return true;
}

/* Sound finite-constant evaluator under the assumption that every atom in
 * `set` holds. Returns true only when `s` is provably a finite constant
 * (never NaN or +/-Inf), storing its value in `*val_out`. */
static bool
eval_const_under_atoms(nir_scalar s, const struct atom_set *set, unsigned depth,
                       double *val_out)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      if (s.def->bit_size != 16 && s.def->bit_size != 32)
         return false;
      return round_eval_float(nir_scalar_as_float(s), s.def->bit_size, val_out);
   }

   if (!nir_scalar_is_alu(s) || !is_scalar_float_def(s.def))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_bcsel: {
      bool cond_val;
      if (!atom_set_lookup_bool(set, nir_scalar_chase_alu_src(s, 0), &cond_val))
         return false;
      nir_scalar chosen = nir_scalar_chase_alu_src(s, cond_val ? 1 : 2);
      return eval_const_under_atoms(chosen, set, depth - 1, val_out);
   }
   case nir_op_fneg: {
      double v;
      if (!eval_const_under_atoms(nir_scalar_chase_alu_src(s, 0), set,
                                  depth - 1, &v))
         return false;
      return round_eval_float(-v, s.def->bit_size, val_out);
   }
   case nir_op_fabs: {
      double v;
      if (!eval_const_under_atoms(nir_scalar_chase_alu_src(s, 0), set,
                                  depth - 1, &v))
         return false;
      return round_eval_float(fabs(v), s.def->bit_size, val_out);
   }
   case nir_op_fsat: {
      double v;
      if (!eval_const_under_atoms(nir_scalar_chase_alu_src(s, 0), set,
                                  depth - 1, &v))
         return false;
      return round_eval_float(fmin(fmax(v, 0.0), 1.0), s.def->bit_size, val_out);
   }
   case nir_op_f2f32:
   case nir_op_f2f16: {
      double v;
      if (!eval_const_under_atoms(nir_scalar_chase_alu_src(s, 0), set,
                                  depth - 1, &v))
         return false;
      return round_eval_float(v, op == nir_op_f2f16 ? 16 : 32, val_out);
   }
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_fmax:
   case nir_op_fmax_agx:
   case nir_op_fmin:
   case nir_op_fmin_agx: {
      double v0, v1;
      if (!eval_const_under_atoms(nir_scalar_chase_alu_src(s, 0), set,
                                  depth - 1, &v0) ||
          !eval_const_under_atoms(nir_scalar_chase_alu_src(s, 1), set,
                                  depth - 1, &v1))
         return false;
      double r = 0.0;
      if (op == nir_op_fadd)
         r = (double)((float)v0 + (float)v1);
      else if (op == nir_op_fsub)
         r = (double)((float)v0 - (float)v1);
      else if (op == nir_op_fmul)
         r = (double)((float)v0 * (float)v1);
      else if (op == nir_op_fmax || op == nir_op_fmax_agx)
         r = fmax(v0, v1);
      else
         r = fmin(v0, v1);
      return round_eval_float(r, s.def->bit_size, val_out);
   }
   case nir_op_ffma: {
      double v0, v1, v2;
      if (!eval_const_under_atoms(nir_scalar_chase_alu_src(s, 0), set,
                                  depth - 1, &v0) ||
          !eval_const_under_atoms(nir_scalar_chase_alu_src(s, 1), set,
                                  depth - 1, &v1) ||
          !eval_const_under_atoms(nir_scalar_chase_alu_src(s, 2), set,
                                  depth - 1, &v2))
         return false;
      double r = (double)fmaf((float)v0, (float)v1, (float)v2);
      return round_eval_float(r, s.def->bit_size, val_out);
   }
   default:
      return false;
   }
}

static bool prove_le_zero(nir_scalar s, struct atom_set *set,
                          const nir_block *pred_block, unsigned depth);

/* Synthesize boolean atoms sufficient to guarantee `s == 0.0` (finite). */
static bool
prove_zero(nir_scalar s, struct atom_set *set, const nir_block *pred_block,
           unsigned depth)
{
   double val;
   if (eval_const_under_atoms(s, set, AGX_GUARD_ZERO_MAX_DEPTH, &val))
      return val == 0.0;

   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || !is_scalar_float_def(s.def))
      return false;

   const nir_alu_instr *alu = nir_scalar_as_alu(s);
   unsigned saved = set->count;

   switch (alu->op) {
   case nir_op_bcsel: {
      nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
      nir_scalar a = nir_scalar_chase_alu_src(s, 1);
      nir_scalar b = nir_scalar_chase_alu_src(s, 2);

      /* Prefer an arm that is already literal 0.0. */
      bool try_b_first = scalar_is_float_const(b, 0.0) &&
                         !scalar_is_float_const(a, 0.0);
      for (unsigned attempt = 0; attempt < 2; ++attempt) {
         bool want_true = (attempt == 0) ? !try_b_first : try_b_first;
         nir_scalar arm = want_true ? a : b;
         set->count = saved;
         if (atom_set_add(set, cond, want_true, pred_block) &&
             prove_zero(arm, set, pred_block, depth - 1))
            return true;
      }
      set->count = saved;
      return false;
   }
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (prove_zero(s0, set, pred_block, depth - 1) &&
          prove_zero(s1, set, pred_block, depth - 1))
         return true;
      set->count = saved;
      return false;
   }
   case nir_op_fmin:
   case nir_op_fmin_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar x = (i == 0) ? s0 : s1;
         nir_scalar y = (i == 0) ? s1 : s0;
         if (nir_scalar_is_const(y) && isfinite(nir_scalar_as_float(y)) &&
             nir_scalar_as_float(y) >= 0.0) {
            set->count = saved;
            if (prove_zero(x, set, pred_block, depth - 1))
               return true;
         }
      }
      set->count = saved;
      if (prove_zero(s0, set, pred_block, depth - 1) &&
          prove_zero(s1, set, pred_block, depth - 1))
         return true;
      set->count = saved;
      return false;
   }
   case nir_op_fsat:
      return prove_le_zero(nir_scalar_chase_alu_src(s, 0), set, pred_block,
                           depth - 1);
   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar x = (i == 0) ? s0 : s1;
         nir_scalar y = (i == 0) ? s1 : s0;
         set->count = saved;
         double vy;
         if (prove_zero(x, set, pred_block, depth - 1) &&
             (nir_scalar_equal(x, y) ||
              eval_const_under_atoms(y, set, AGX_GUARD_ZERO_MAX_DEPTH, &vy) ||
              alu_is_fast_math(alu)))
            return true;
      }
      set->count = saved;
      return false;
   }
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_f2f32:
   case nir_op_f2f16:
      return prove_zero(nir_scalar_chase_alu_src(s, 0), set, pred_block,
                        depth - 1);
   default:
      return false;
   }
}

static bool
prove_le_zero(nir_scalar s, struct atom_set *set, const nir_block *pred_block,
              unsigned depth)
{
   double val;
   if (eval_const_under_atoms(s, set, AGX_GUARD_ZERO_MAX_DEPTH, &val))
      return val <= 0.0;

   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || !is_scalar_float_def(s.def))
      return false;

   const nir_alu_instr *alu = nir_scalar_as_alu(s);
   unsigned saved = set->count;

   switch (alu->op) {
   case nir_op_fadd: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar x = (i == 0) ? s0 : s1;
         nir_scalar c = (i == 0) ? s1 : s0;
         if (nir_scalar_is_const(c) && isfinite(nir_scalar_as_float(c)) &&
             nir_scalar_as_float(c) <= 0.0) {
            set->count = saved;
            if (prove_le_zero(x, set, pred_block, depth - 1))
               return true;
         }
      }
      set->count = saved;
      return false;
   }
   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar x = (i == 0) ? s0 : s1;
         nir_scalar c = (i == 0) ? s1 : s0;
         if (nir_scalar_is_const(c) && isfinite(nir_scalar_as_float(c)) &&
             nir_scalar_as_float(c) > 0.0) {
            set->count = saved;
            if (prove_le_zero(x, set, pred_block, depth - 1))
               return true;
         }
      }
      set->count = saved;
      return false;
   }
   case nir_op_bcsel: {
      nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
      nir_scalar a = nir_scalar_chase_alu_src(s, 1);
      nir_scalar b = nir_scalar_chase_alu_src(s, 2);
      for (unsigned attempt = 0; attempt < 2; ++attempt) {
         bool want_true = (attempt == 0);
         nir_scalar arm = want_true ? a : b;
         set->count = saved;
         if (atom_set_add(set, cond, want_true, pred_block) &&
             prove_le_zero(arm, set, pred_block, depth - 1))
            return true;
      }
      set->count = saved;
      return false;
   }
   default:
      return prove_zero(s, set, pred_block, depth - 1);
   }
}

/* Synthesize boolean atoms sufficient to guarantee 1-bit `s == want_true`. */
static bool
prove_bool(nir_scalar s, bool want_true, struct atom_set *set,
           const nir_block *pred_block, unsigned depth)
{
   s = chase_bool_inot(s, &want_true);

   bool known;
   if (atom_set_lookup_bool(set, s, &known))
      return known == want_true;

   if (depth == 0)
      return atom_set_add(set, s, want_true, pred_block);

   if (nir_scalar_is_alu(s) && s.def->bit_size == 1 &&
       s.def->num_components == 1) {
      const nir_alu_instr *alu = nir_scalar_as_alu(s);
      unsigned saved = set->count;

      switch (alu->op) {
      case nir_op_flt:
      case nir_op_fge:
      case nir_op_feq:
      case nir_op_fneu: {
         double v0, v1;
         if (eval_const_under_atoms(nir_scalar_chase_alu_src(s, 0), set,
                                    AGX_GUARD_ZERO_MAX_DEPTH, &v0) &&
             eval_const_under_atoms(nir_scalar_chase_alu_src(s, 1), set,
                                    AGX_GUARD_ZERO_MAX_DEPTH, &v1)) {
            bool res = false;
            if (alu->op == nir_op_flt)
               res = v0 < v1;
            else if (alu->op == nir_op_fge)
               res = v0 >= v1;
            else if (alu->op == nir_op_feq)
               res = v0 == v1;
            else
               res = v0 != v1;
            return res == want_true;
         }
         break;
      }
      case nir_op_iand: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (want_true) {
            if (prove_bool(a, true, set, pred_block, depth - 1) &&
                prove_bool(b, true, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            return false;
         }
         if (prove_bool(a, false, set, pred_block, depth - 1))
            return true;
         set->count = saved;
         if (prove_bool(b, false, set, pred_block, depth - 1))
            return true;
         set->count = saved;
         return false;
      }
      case nir_op_ior: {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         if (!want_true) {
            if (prove_bool(a, false, set, pred_block, depth - 1) &&
                prove_bool(b, false, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            return false;
         }
         if (prove_bool(a, true, set, pred_block, depth - 1))
            return true;
         set->count = saved;
         if (prove_bool(b, true, set, pred_block, depth - 1))
            return true;
         set->count = saved;
         return false;
      }
      case nir_op_bcsel: {
         nir_scalar c = nir_scalar_chase_alu_src(s, 0);
         nir_scalar a = nir_scalar_chase_alu_src(s, 1);
         nir_scalar b = nir_scalar_chase_alu_src(s, 2);

         /* bcsel(c, true, b) == c || b */
         if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) != 0) {
            if (!want_true) {
               if (prove_bool(c, false, set, pred_block, depth - 1) &&
                   prove_bool(b, false, set, pred_block, depth - 1))
                  return true;
               set->count = saved;
               return false;
            }
            if (prove_bool(c, true, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            if (prove_bool(b, true, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            return false;
         }

         /* bcsel(c, a, true) == !c || a */
         if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) != 0) {
            if (!want_true) {
               if (prove_bool(c, true, set, pred_block, depth - 1) &&
                   prove_bool(a, false, set, pred_block, depth - 1))
                  return true;
               set->count = saved;
               return false;
            }
            if (prove_bool(c, false, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            if (prove_bool(a, true, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            return false;
         }

         /* bcsel(c, a, false) == c && a */
         if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0) {
            if (want_true) {
               if (prove_bool(c, true, set, pred_block, depth - 1) &&
                   prove_bool(a, true, set, pred_block, depth - 1))
                  return true;
               set->count = saved;
               return false;
            }
            if (prove_bool(c, false, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            if (prove_bool(a, false, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            return false;
         }

         /* bcsel(c, false, b) == !c && b */
         if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0) {
            if (want_true) {
               if (prove_bool(c, false, set, pred_block, depth - 1) &&
                   prove_bool(b, true, set, pred_block, depth - 1))
                  return true;
               set->count = saved;
               return false;
            }
            if (prove_bool(c, true, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            if (prove_bool(b, false, set, pred_block, depth - 1))
               return true;
            set->count = saved;
            return false;
         }
         break;
      }
      default:
         break;
      }
   }

   return atom_set_add(set, s, want_true, pred_block);
}

static bool
is_readonly_reorderable_load(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_ubo: {
      enum gl_access_qualifier access = nir_intrinsic_has_access(intr)
                                           ? nir_intrinsic_access(intr)
                                           : 0;
      return !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
   }
   case nir_intrinsic_load_agx: {
      enum gl_access_qualifier access = nir_intrinsic_access(intr);
      return (access & ACCESS_CAN_REORDER) && (access & ACCESS_NON_WRITEABLE) &&
             !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
   }
   default:
      return false;
   }
}

static bool
is_explicit_deriv_free_tex(const nir_tex_instr *tex)
{
   if (nir_tex_instr_has_implicit_derivative(tex))
      return false;

   switch (tex->op) {
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_tg4:
      return true;
   default:
      return false;
   }
}

static bool
is_non_aliasing_shader_store(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_per_primitive_output:
   case nir_intrinsic_export_agx:
      return true;
   default:
      return false;
   }
}

/* Any instruction past which we must not sink texture or memory loads from
 * earlier in `pred_block` into `outer_then` (memory writes, atomics, barriers,
 * invocation interlocks, calls, demotes/terminates, or any other side-effecting
 * op outside non-aliasing shader output exports). */
static bool
is_mem_sink_barrier_instr(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call ||
       instr->type == nir_instr_type_cmat_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   if (is_non_aliasing_shader_store(op))
      return false;

   return !(nir_intrinsic_infos[op].flags & NIR_INTRINSIC_CAN_ELIMINATE);
}

static bool
instr_reads_memory_or_tex(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
      return false;
   default:
      return true;
   }
}

static bool
instr_can_move_into_guard(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_tex:
      return is_explicit_deriv_free_tex(nir_instr_as_tex(instr));
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
         return true;
      default:
         return is_readonly_reorderable_load(intr);
      }
   }
   default:
      return false;
   }
}

static bool
is_pure_identity_arm_block(const nir_block *block)
{
   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_alu:
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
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
   return true;
}

static bool
cf_list_has_barrier_or_implicit_deriv(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex) {
               if (nir_tex_instr_has_implicit_derivative(
                      nir_instr_as_tex(instr)))
                  return true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               if (op == nir_intrinsic_barrier ||
                   op == nir_intrinsic_ddx || op == nir_intrinsic_ddy ||
                   op == nir_intrinsic_ddx_fine ||
                   op == nir_intrinsic_ddy_fine ||
                   op == nir_intrinsic_ddx_coarse ||
                   op == nir_intrinsic_ddy_coarse ||
                   op == nir_intrinsic_demote ||
                   op == nir_intrinsic_demote_if ||
                   op == nir_intrinsic_terminate ||
                   op == nir_intrinsic_terminate_if ||
                   (nir_intrinsic_infos[op].flags &
                    (NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP)))
                  return true;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_barrier_or_implicit_deriv(&nif->then_list) ||
             cf_list_has_barrier_or_implicit_deriv(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_has_barrier_or_implicit_deriv(&loop->body) ||
             cf_list_has_barrier_or_implicit_deriv(&loop->continue_list))
            return true;
         break;
      }
      default:
         return true;
      }
   }
   return false;
}

static void
account_instr_cost(const nir_instr *instr, struct slice_cost *cost)
{
   cost->total++;
   switch (instr->type) {
   case nir_instr_type_tex:
      cost->tex++;
      break;
   case nir_instr_type_intrinsic:
      if (is_readonly_reorderable_load(nir_instr_as_intrinsic(instr)))
         cost->loads++;
      break;
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_mov:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_vec5:
      case nir_op_vec8:
      case nir_op_vec16:
      case nir_op_fneg:
      case nir_op_fabs:
         break;
      case nir_op_fsqrt:
      case nir_op_frsq:
      case nir_op_frcp:
      case nir_op_flog2:
      case nir_op_fexp2:
      case nir_op_fsin:
      case nir_op_fcos:
      case nir_op_fpow:
         cost->sfu++;
         cost->alu++;
         break;
      default:
         cost->alu++;
         break;
      }
      break;
   }
   default:
      break;
   }
}

static bool
is_cloneable_cmp_atom(const nir_def *def, const nir_block *pred_block)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->block != pred_block || instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 1 || alu->def.num_components != 1)
      return false;

   switch (alu->op) {
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ieq:
   case nir_op_ine:
      return true;
   default:
      return false;
   }
}

static bool
block_is_inside_if(const nir_block *blk, const nir_if *nif)
{
   for (const nir_cf_node *n = &blk->cf_node; n; n = n->parent) {
      if (n == &nif->cf_node)
         return true;
   }
   return false;
}

static nir_def *
clone_cmp_atom(nir_builder *b, nir_def *orig)
{
   nir_alu_instr *src_alu = nir_def_as_alu(orig);
   nir_def *s0 = nir_channel(b, src_alu->src[0].src.ssa,
                             src_alu->src[0].swizzle[0]);
   nir_def *s1 = nir_channel(b, src_alu->src[1].src.ssa,
                             src_alu->src[1].swizzle[0]);

   unsigned saved_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = src_alu->fp_math_ctrl;
   nir_def *res = nir_build_alu2(b, src_alu->op, s0, s1);
   b->fp_math_ctrl = saved_ctrl;
   return res;
}

static bool
try_guard_if_tail(nir_builder *b, nir_if *nif, struct set *handled_ifs)
{
   if (_mesa_set_search(handled_ifs, nif))
      return false;

   nir_block *pred_block = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *merge_block = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   if (nir_block_ends_in_jump(nir_if_last_then_block(nif)) ||
       nir_block_ends_in_jump(nir_if_last_else_block(nif)))
      return false;

   /* Collect merge phis (must be 1..AGX_GUARD_ZERO_MAX_PHIS scalar phis). */
   struct phi_channel chans[AGX_GUARD_ZERO_MAX_PHIS];
   unsigned num_chans = 0;
   nir_foreach_phi(phi, merge_block) {
      if (num_chans >= AGX_GUARD_ZERO_MAX_PHIS || phi->def.num_components != 1)
         return false;
      chans[num_chans++] = (struct phi_channel){ .phi = phi };
   }
   if (num_chans == 0)
      return false;

   /* Try `else` as the zero-identity arm first, then `then`. */
   bool ident_is_then = false;
   nir_block *ident_block = NULL;
   nir_scalar shared_t = {0};
   bool matched_arm = false;

   for (unsigned side = 0; side < 2 && !matched_arm; ++side) {
      bool try_then = (side == 1);
      struct exec_list *ident_list = try_then ? &nif->then_list : &nif->else_list;
      struct exec_list *other_list = try_then ? &nif->else_list : &nif->then_list;

      if (!exec_list_is_singular(ident_list))
         continue;
      nir_cf_node *only = exec_node_data(nir_cf_node,
                                         exec_list_get_head(ident_list), node);
      if (only->type != nir_cf_node_block)
         continue;
      nir_block *cand_block = nir_cf_node_as_block(only);
      if (!is_pure_identity_arm_block(cand_block))
         continue;
      if (cf_list_has_barrier_or_implicit_deriv(other_list))
         continue;

      bool has_t = false;
      nir_scalar t = {0};
      bool all_ok = true;

      for (unsigned j = 0; j < num_chans; ++j) {
         nir_phi_src *psrc = nir_phi_get_src_from_block(chans[j].phi,
                                                        cand_block);
         if (!psrc) {
            all_ok = false;
            break;
         }
         nir_scalar val = nir_scalar_resolved(psrc->src.ssa, 0);
         nir_scalar cand_t, base;
         if (match_zero_identity_blend(val, pred_block, has_t, t, &cand_t,
                                       &base)) {
            t = cand_t;
            has_t = true;
            chans[j].base = base;
            chans[j].is_blend = true;
         } else if (is_def_outside_if(val.def, pred_block)) {
            chans[j].base = val;
            chans[j].is_blend = false;
         } else {
            all_ok = false;
            break;
         }
      }

      if (all_ok && has_t) {
         ident_is_then = try_then;
         ident_block = cand_block;
         shared_t = t;
         matched_arm = true;
      }
   }

   if (!matched_arm)
      return false;

   /* Synthesize minimal sufficient atoms proving:
    *   (1) shared_t == 0.0, AND
    *   (2) nif->condition == ident_is_then (so the identity arm is taken). */
   struct atom_set atoms = {0};
   if (!prove_zero(shared_t, &atoms, pred_block, AGX_GUARD_ZERO_MAX_DEPTH))
      return false;
   if (!prove_bool(nir_scalar_resolved(nif->condition.ssa, 0), ident_is_then,
                   &atoms, pred_block, AGX_GUARD_ZERO_MAX_DEPTH))
      return false;
   if (atoms.count == 0)
      return false;

   /* Initialize flags on pred_block and pin everything needed by the guard
    * condition and bypass fallback values (`base_j`). Pure 2-input comparisons
    * in pred_block can be cloned for the outer guard so we pin their inputs
    * instead, allowing the original comparison to stay single-use inside the
    * guarded body (fusing into native fcmpsel with zero live predicate regs). */
   nir_foreach_instr(instr, pred_block)
      instr->pass_flags = 0;

   bool clone_atom[AGX_GUARD_ZERO_MAX_ATOMS] = {false};
   for (unsigned k = 0; k < atoms.count; ++k) {
      nir_def *adef = atoms.atoms[k].def;
      if (is_cloneable_cmp_atom(adef, pred_block)) {
         clone_atom[k] = true;
         nir_alu_instr *alu = nir_def_as_alu(adef);
         for (unsigned s = 0; s < 2; ++s) {
            nir_instr *si = nir_def_instr(alu->src[s].src.ssa);
            if (si->block == pred_block)
               si->pass_flags |= FLAG_PINNED;
         }
      } else {
         nir_instr *ai = nir_def_instr(adef);
         if (ai->block == pred_block)
            ai->pass_flags |= FLAG_PINNED;
      }
   }

   for (unsigned j = 0; j < num_chans; ++j) {
      nir_instr *bi = nir_def_instr(chans[j].base.def);
      if (bi->block == pred_block)
         bi->pass_flags |= FLAG_PINNED;
   }

   /* Single reverse sweep over pred_block to collect the maximal closed
    * exclusive backward slice consumed only inside `nif`. Never sink a texture
    * fetch or memory load past a subsequent memory write, atomic, barrier,
    * invocation interlock, call, or other side-effecting instruction. */
   struct slice_cost cost = {0};
   bool seen_mem_sink_barrier = false;
   nir_foreach_instr_reverse(instr, pred_block) {
      if (is_mem_sink_barrier_instr(instr)) {
         seen_mem_sink_barrier = true;
         continue;
      }
      if (instr->pass_flags & FLAG_PINNED)
         continue;
      if (seen_mem_sink_barrier && instr_reads_memory_or_tex(instr))
         continue;
      if (!instr_can_move_into_guard(instr))
         continue;

      nir_def *def = nir_instr_def(instr);
      if (!def || list_is_empty(&def->uses))
         continue;

      bool exclusive = true;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use)) {
            nir_if *uif = nir_src_use_if(use);
            if (uif == nif ||
                block_is_inside_if(
                   nir_cf_node_as_block(nir_cf_node_prev(&uif->cf_node)), nif))
               continue;
            exclusive = false;
            break;
         }

         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == pred_block && (ui->pass_flags & FLAG_IN_SLICE))
            continue;
         if (block_is_inside_if(ui->block, nif))
            continue;
         if (ui->block == merge_block && ui->type == nir_instr_type_phi)
            continue;

         exclusive = false;
         break;
      }

      if (!exclusive)
         continue;

      instr->pass_flags |= FLAG_IN_SLICE;
      account_instr_cost(instr, &cost);
      if (cost.total > AGX_GUARD_ZERO_MAX_SLICE)
         return false;
   }

   /* Add the cost of the identity arm itself, which the bypass also skips. */
   struct slice_cost total_cost = cost;
   nir_foreach_instr(instr, ident_block)
      account_instr_cost(instr, &total_cost);

   /* Profitability gate: require enough skipped ALU/SFU/load/tex work to
    * decisively pay for the guard condition + forward branch. */
   const unsigned min_alu = 4u * atoms.count + 8u;
   if (total_cost.tex == 0 && total_cost.loads < 2 && total_cost.sfu < 2 &&
       total_cost.alu < min_alu)
      return false;

   /* Collect ordered slice instructions before mutating the CFG. */
   struct util_dynarray slice_list = UTIL_DYNARRAY_INIT;
   nir_foreach_instr(instr, pred_block) {
      if (instr->pass_flags & FLAG_IN_SLICE)
         util_dynarray_append(&slice_list, instr);
   }

   /* Build `need_effect = !(atom_0 && atom_1 && ...)` at the end of pred_block.
    * Prefer starting from an atom with `want_true == false` (whose negation is
    * the atom itself) and folding remaining atoms via `bcsel(..., true)` so
    * AGX lowers each comparison directly into a single fused compare-select. */
   b->cursor = nir_after_block(pred_block);

   nir_def *atom_vals[AGX_GUARD_ZERO_MAX_ATOMS];
   for (unsigned k = 0; k < atoms.count; ++k) {
      nir_def *adef = atoms.atoms[k].def;
      if (clone_atom[k] && (nir_def_instr(adef)->pass_flags & FLAG_IN_SLICE))
         atom_vals[k] = clone_cmp_atom(b, adef);
      else
         atom_vals[k] = adef;
   }

   int seed_idx = -1;
   for (unsigned k = 0; k < atoms.count; ++k) {
      if (!atoms.atoms[k].want_true) {
         seed_idx = (int)k;
         break;
      }
   }

   nir_def *need_effect = NULL;
   if (seed_idx >= 0) {
      need_effect = atom_vals[seed_idx];
   } else {
      seed_idx = (int)atoms.count - 1;
      need_effect = nir_inot(b, atom_vals[seed_idx]);
   }

   nir_def *c_true = nir_imm_true(b);
   for (int k = (int)atoms.count - 1; k >= 0; --k) {
      if (k == seed_idx)
         continue;
      if (atoms.atoms[k].want_true)
         need_effect = nir_bcsel(b, atom_vals[k], need_effect, c_true);
      else
         need_effect = nir_bcsel(b, atom_vals[k], c_true, need_effect);
   }

   nir_def *base_defs[AGX_GUARD_ZERO_MAX_PHIS];
   for (unsigned j = 0; j < num_chans; ++j)
      base_defs[j] = nir_channel(b, chans[j].base.def, chans[j].base.comp);

   /* Wrap the exclusive slice + inner `if` + inner merge phis in `outer_if`. */
   nir_if *outer_if = nir_push_if(b, need_effect);
   nir_block *outer_then = nir_if_first_then_block(outer_if);

   util_dynarray_foreach(&slice_list, nir_instr *, ip)
      nir_instr_move(nir_after_block(outer_then), *ip);
   util_dynarray_fini(&slice_list);

   nir_cf_list inner_cf;
   nir_cf_extract(&inner_cf, nir_before_cf_node(&nif->cf_node),
                  nir_after_phis(merge_block));
   nir_cf_reinsert(&inner_cf, nir_after_block(outer_then));

   nir_pop_if(b, outer_if);

   for (unsigned j = 0; j < num_chans; ++j) {
      nir_def *inner_def = &chans[j].phi->def;
      nir_def *merged = nir_if_phi(b, inner_def, base_defs[j]);
      nir_instr *outer_phi_instr = nir_def_instr(merged);

      nir_foreach_use_including_if_safe(use, inner_def) {
         if (!nir_src_is_if(use) && nir_src_use_instr(use) == outer_phi_instr)
            continue;
         nir_src_rewrite(use, merged);
      }
   }

   _mesa_set_add(handled_ifs, nif);
   _mesa_set_add(handled_ifs, outer_if);
   return true;
}

static bool
find_and_guard_in_cf_list(nir_builder *b, struct exec_list *cf_list,
                          struct set *handled_ifs)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (try_guard_if_tail(b, nif, handled_ifs))
            return true;
         if (find_and_guard_in_cf_list(b, &nif->then_list, handled_ifs) ||
             find_and_guard_in_cf_list(b, &nif->else_list, handled_ifs))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (find_and_guard_in_cf_list(b, &loop->body, handled_ifs) ||
             find_and_guard_in_cf_list(b, &loop->continue_list, handled_ifs))
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_guard_zero_blend(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      struct set *handled_ifs = _mesa_pointer_set_create(NULL);
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      for (unsigned iter = 0; iter < 8; ++iter) {
         nir_metadata_require(impl, nir_metadata_dominance);
         if (!find_and_guard_in_cf_list(&b, &impl->body, handled_ifs))
            break;
         impl_progress = true;
         nir_progress(true, impl, nir_metadata_none);
      }

      _mesa_set_destroy(handled_ifs, NULL);

      if (impl_progress)
         progress = true;
      else
         nir_no_progress(impl);
   }

   return progress;
}
