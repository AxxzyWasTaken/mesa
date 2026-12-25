/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <float.h>
#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/u_dynarray.h"

/*
 * Fast-math squared-threshold guarding for clamped sqrt / max(sqrt, sqrt)
 * endpoint branches.
 *
 * When a fast-math blend factor or LOD transition
 *
 *   m = sqrt(x)  or  max(sqrt(x1), sqrt(x2))      (x_i provably >= 0)
 *   s = fsat((m + b) * scale)                      (uniform b, scale)
 *   t = s  or  smoothstep(s) = s * s * (3 - 2 * s)
 *
 * guards endpoint branches:
 *
 *   if (t != 1.0) { Slice A (may reuse frsq(x_i)) }
 *   a_phi = phi(A, 0.0)
 *   if (t != 0.0) { Slice B; blend(a_phi, B, t); }
 *   res = phi(blend, a_phi)
 *
 * evaluating sqrt(x_i) (or x_i * frsq(x_i)) and smoothstep() unconditionally
 * before the guards wastes SFUs and ALU on every pixel in the flat plateaus
 * t == 0.0 and t == 1.0, and materializing 0.0 into a_phi plus blending with
 * t == 1.0 wastes MOV/FFMA work on every t == 1.0 pixel.
 *
 * Since sqrt is strictly increasing on [0, +Inf), comparing the squared metric
 *
 *   m2 = x  or  fmax_agx(x1, x2)
 *
 * against uniform squared thresholds e0_sq and e1_sq (precomputed in @preamble
 * or constant-folded, with a tiny outward safety margin so every skipped pixel
 * lies strictly inside the exact t == 0.0 or t == 1.0 plateau, and falling back
 * to e0_sq = -Inf, e1_sq = NaN whenever !(scale > 0) or non-finite/overflow/
 * underflow/inverted so !fge(m2, NaN) is true for every m2 and flt(-Inf, m2)
 * is true for every non-NaN m2 > -Inf while preserving exact fsat(NaN) == 0.0
 * behavior on m2 == NaN / -Inf) lets us:
 *
 *   1. Replace `if (t != 1.0)` / `if (t < 1.0)` with `need_a = !fge(m2, e1_sq)`
 *      and `if (t != 0.0)` / `if (0.0 < t)` with `need_b = flt(e0_sq, m2)`.
 *      Because `s = fsat(...)` and `smoothstep(s)` are always in [0, 1] and
 *      never NaN, `fneu` and `flt` endpoint guards are identical in the
 *      original shader.
 *   2. Sink any `frsq(x_i)` whose remaining uses are all inside `if_a` into
 *      `if_a`'s then branch (eliminating 2 SFUs on t == 1.0 pixels).
 *   3. Inside `if_b`, guard `fsqrt(m2)`, `smoothstep()`, and the blend tail
 *      with `if (need_a)`: the `then` arm evaluates one `fsqrt(m2)` + blend
 *      only on transition pixels (masking `a_phi` to `0.0` at `t_sunk == 1.0`
 *      and masking each live-out `b_end` phi to its `b6` incoming at
 *      `t_sunk == 0.0` so margin-band and `!valid` over-entry stay bit-exact),
 *      while the `else` arm specializes the blend tail at `t = 1.0, a_phi = 0.0`
 *      (collapsing mix(0, B, 1) -> B). Both `if_a->then_list` and
 *      `if_b->then_list` are required to be strictly side-effect-free and
 *      speculatable.
 *   4. Because `need_a == false` requires `fge(m2, e1_sq)` (meaning neither
 *      `m2` nor `e1_sq` is NaN, so `valid` is true and `e0_sq < e1_sq <= m2`,
 *      hence `need_b = flt(e0_sq, m2)` is true), `need_a == false` always
 *      implies `need_b == true` and `need_b == false` always implies
 *      `need_a == true`, so `a_phi`'s dead `else` incoming `0.0` becomes
 *      `undef` (eliminating the `mov #0` fill block).
 */

#define AGX_SQRT_GUARD_MAX_DEPTH     8
#define AGX_SQRT_GUARD_MAX_CHAIN     64
#define AGX_SQRT_GUARD_MAX_PHIS      16
#define AGX_SQRT_GUARD_MAX_TAIL      128
#define AGX_SQRT_GUARD_E0_MARGIN     0.999996f
#define AGX_SQRT_GUARD_E1_MARGIN     1.000004f

enum aff_kind {
   AFF_ADD_MUL, /* (m + b) * scale */
   AFF_FMA,     /* m * scale + bias */
   AFF_MUL,     /* m * scale */
   AFF_ADD,     /* m + b */
};

struct sqrt_guard_match {
   nir_def *t;
   nir_def *s;
   bool has_smoothstep;

   enum aff_kind aff_kind;
   nir_scalar b_or_bias;
   nir_scalar scale;

   unsigned num_roots;
   nir_scalar x[2];
   nir_alu_instr *rsq[2]; /* non-NULL if sqrt_like used frsq(x[i]) */

   nir_instr *chain[AGX_SQRT_GUARD_MAX_CHAIN];
   unsigned num_chain;
};

static inline bool
alu_is_fast_math(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan));
}

static inline bool
alu_allows_fmax_metric(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_nan));
}

static inline bool
is_scalar_f32(const nir_def *def)
{
   return def->num_components == 1 && def->bit_size == 32;
}

static inline bool
scalar_is_f32_const(nir_scalar s, double val)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s) || s.def->bit_size != 32)
      return false;
   return nir_scalar_as_float(s) == val;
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
      if (s.def->bit_size != 32)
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
   case nir_op_u2f32:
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

   default:
      return false;
   }
}

static bool
chain_add(struct sqrt_guard_match *m, nir_instr *instr)
{
   for (unsigned i = 0; i < m->num_chain; ++i) {
      if (m->chain[i] == instr)
         return true;
   }
   if (m->num_chain >= AGX_SQRT_GUARD_MAX_CHAIN)
      return false;
   m->chain[m->num_chain++] = instr;
   return true;
}

static bool
chain_contains(const struct sqrt_guard_match *m, const nir_instr *instr)
{
   for (unsigned i = 0; i < m->num_chain; ++i) {
      if (m->chain[i] == instr)
         return true;
   }
   return false;
}

static bool
is_const_or_preamble_f32(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 || s.def->divergent)
      return false;
   if (nir_scalar_is_const(s))
      return true;
   nir_instr *di = nir_def_instr(s.def);
   if (di->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(di)->intrinsic == nir_intrinsic_load_preamble)
      return true;
   return false;
}

static bool
match_sqrt_like(nir_scalar s, nir_block *block, struct sqrt_guard_match *m,
                nir_scalar *x_out, nir_alu_instr **rsq_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || !is_scalar_f32(s.def))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->instr.block != block || !alu_is_fast_math(alu))
      return false;

   if (alu->op == nir_op_fsqrt) {
      nir_scalar x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (!scalar_is_known_nonneg(x, AGX_SQRT_GUARD_MAX_DEPTH))
         return false;
      if (!chain_add(m, &alu->instr))
         return false;
      *x_out = x;
      *rsq_out = NULL;
      return true;
   }

   /* Match agx_nir_opt_dedup_sqrt_rsq form:
    *   bcsel(feq(x, 0.0), 0.0, fmul(x, frsq(x)))
    */
   if (alu->op != nir_op_bcsel)
      return false;

   nir_scalar sc = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar st = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   nir_scalar sf = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 2));
   if (!scalar_is_f32_const(st, 0.0) || !nir_scalar_is_alu(sc) ||
       !nir_scalar_is_alu(sf))
      return false;

   nir_alu_instr *cmp = nir_def_as_alu(sc.def);
   nir_alu_instr *mul = nir_def_as_alu(sf.def);
   if (cmp->instr.block != block || mul->instr.block != block)
      return false;
   if (cmp->op != nir_op_feq || mul->op != nir_op_fmul ||
       !is_scalar_f32(&mul->def) || !alu_is_fast_math(mul))
      return false;

   nir_scalar c0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sc, 0));
   nir_scalar c1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sc, 1));
   nir_scalar x;
   if (scalar_is_f32_const(c1, 0.0))
      x = c0;
   else if (scalar_is_f32_const(c0, 0.0))
      x = c1;
   else
      return false;

   if (!scalar_is_known_nonneg(x, AGX_SQRT_GUARD_MAX_DEPTH))
      return false;

   nir_scalar m0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sf, 0));
   nir_scalar m1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sf, 1));
   nir_scalar rsq_s;
   if (nir_scalar_equal(m0, x))
      rsq_s = m1;
   else if (nir_scalar_equal(m1, x))
      rsq_s = m0;
   else
      return false;

   if (!nir_scalar_is_alu(rsq_s) || !is_scalar_f32(rsq_s.def))
      return false;
   nir_alu_instr *rsq = nir_def_as_alu(rsq_s.def);
   if (rsq->instr.block != block || rsq->op != nir_op_frsq ||
       !alu_is_fast_math(rsq))
      return false;

   nir_scalar rsq_arg =
      nir_scalar_chase_movs(nir_scalar_chase_alu_src(rsq_s, 0));
   if (!nir_scalar_equal(rsq_arg, x))
      return false;

   if (!chain_add(m, &alu->instr) || !chain_add(m, &cmp->instr) ||
       !chain_add(m, &mul->instr))
      return false;

   *x_out = x;
   *rsq_out = rsq;
   return true;
}

static bool
match_metric(nir_scalar s, nir_block *block, struct sqrt_guard_match *m)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || !is_scalar_f32(s.def))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->instr.block != block)
      return false;

   if ((alu->op == nir_op_fmax || alu->op == nir_op_fmax_agx) &&
       alu_allows_fmax_metric(alu)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (match_sqrt_like(a, block, m, &m->x[0], &m->rsq[0]) &&
          match_sqrt_like(b, block, m, &m->x[1], &m->rsq[1]) &&
          chain_add(m, &alu->instr)) {
         m->num_roots = 2;
         return true;
      }
      return false;
   }

   if (match_sqrt_like(s, block, m, &m->x[0], &m->rsq[0])) {
      m->num_roots = 1;
      return true;
   }

   return false;
}

static bool
match_smoothstep(nir_def *t, nir_block *block, struct sqrt_guard_match *m,
                 nir_def **s_out)
{
   if (!nir_def_is_alu(t) || !is_scalar_f32(t))
      return false;
   nir_alu_instr *mul = nir_def_as_alu(t);
   if (mul->instr.block != block || mul->op != nir_op_fmul ||
       !alu_is_fast_math(mul))
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_scalar_resolved(mul->src[0].src.ssa, mul->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_scalar_resolved(mul->src[1].src.ssa, mul->src[1].swizzle[0]));
   if (!nir_scalar_is_alu(s0) || !nir_scalar_is_alu(s1))
      return false;

   for (unsigned swap = 0; swap < 2; ++swap) {
      nir_scalar lin_s = swap ? s1 : s0;
      nir_scalar sq_s = swap ? s0 : s1;
      nir_alu_instr *lin = nir_def_as_alu(lin_s.def);
      nir_alu_instr *sq = nir_def_as_alu(sq_s.def);
      if (lin->instr.block != block || sq->instr.block != block)
         continue;
      if (sq->op != nir_op_fmul || !is_scalar_f32(&sq->def) ||
          !alu_is_fast_math(sq))
         continue;

      nir_scalar q0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sq_s, 0));
      nir_scalar q1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sq_s, 1));
      if (!nir_scalar_equal(q0, q1) || !is_scalar_f32(q0.def))
         continue;

      /* Match lin == ffma(-2.0, s, 3.0) or fadd(3.0, fmul(-2.0, s)). */
      if (lin->op == nir_op_ffma && is_scalar_f32(&lin->def) &&
          alu_is_fast_math(lin)) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lin_s, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lin_s, 1));
         nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lin_s, 2));
         if (scalar_is_f32_const(c, 3.0) &&
             ((scalar_is_f32_const(a, -2.0) && nir_scalar_equal(b, q0)) ||
              (scalar_is_f32_const(b, -2.0) && nir_scalar_equal(a, q0)))) {
            if (!chain_add(m, &mul->instr) || !chain_add(m, &lin->instr) ||
                !chain_add(m, &sq->instr))
               return false;
            *s_out = q0.def;
            return true;
         }
      } else if (lin->op == nir_op_fadd && is_scalar_f32(&lin->def) &&
                 alu_is_fast_math(lin)) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lin_s, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(lin_s, 1));
         nir_scalar prod_s;
         if (scalar_is_f32_const(a, 3.0))
            prod_s = b;
         else if (scalar_is_f32_const(b, 3.0))
            prod_s = a;
         else
            continue;
         if (!nir_scalar_is_alu(prod_s))
            continue;
         nir_alu_instr *prod = nir_def_as_alu(prod_s.def);
         if (prod->instr.block != block || prod->op != nir_op_fmul ||
             !is_scalar_f32(&prod->def) || !alu_is_fast_math(prod))
            continue;
         nir_scalar p0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(prod_s, 0));
         nir_scalar p1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(prod_s, 1));
         if ((scalar_is_f32_const(p0, -2.0) && nir_scalar_equal(p1, q0)) ||
             (scalar_is_f32_const(p1, -2.0) && nir_scalar_equal(p0, q0))) {
            if (!chain_add(m, &mul->instr) || !chain_add(m, &lin->instr) ||
                !chain_add(m, &prod->instr) || !chain_add(m, &sq->instr))
               return false;
            *s_out = q0.def;
            return true;
         }
      }
   }

   return false;
}

static bool
match_clamped_sqrt_factor(nir_def *t, nir_block *block,
                          struct sqrt_guard_match *m)
{
   memset(m, 0, sizeof(*m));
   m->t = t;
   if (!is_scalar_f32(t))
      return false;

   nir_def *s = t;
   if (match_smoothstep(t, block, m, &s))
      m->has_smoothstep = true;
   m->s = s;

   if (!nir_def_is_alu(s) || !is_scalar_f32(s))
      return false;
   nir_alu_instr *sat = nir_def_as_alu(s);
   if (sat->instr.block != block || sat->op != nir_op_fsat ||
       !alu_is_fast_math(sat) || !chain_add(m, &sat->instr))
      return false;

   nir_scalar aff_s = nir_scalar_chase_movs(
      nir_scalar_resolved(sat->src[0].src.ssa, sat->src[0].swizzle[0]));
   if (!nir_scalar_is_alu(aff_s) || !is_scalar_f32(aff_s.def))
      return false;
   nir_alu_instr *aff = nir_def_as_alu(aff_s.def);
   if (aff->instr.block != block || !alu_is_fast_math(aff))
      return false;

   if (aff->op == nir_op_fmul) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(aff_s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(aff_s, 1));
      for (unsigned swap = 0; swap < 2; ++swap) {
         nir_scalar scale = swap ? a : b;
         nir_scalar inner = swap ? b : a;
         if (!is_const_or_preamble_f32(scale))
            continue;

         /* (m + b) * scale */
         if (nir_scalar_is_alu(inner) && is_scalar_f32(inner.def)) {
            nir_alu_instr *add = nir_def_as_alu(inner.def);
            if (add->instr.block == block && add->op == nir_op_fadd &&
                alu_is_fast_math(add)) {
               nir_scalar x0 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 0));
               nir_scalar x1 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(inner, 1));
               for (unsigned s2 = 0; s2 < 2; ++s2) {
                  nir_scalar off = s2 ? x0 : x1;
                  nir_scalar met = s2 ? x1 : x0;
                  if (!is_const_or_preamble_f32(off))
                     continue;
                  unsigned saved_n = m->num_chain;
                  if (chain_add(m, &aff->instr) && chain_add(m, &add->instr) &&
                      match_metric(met, block, m)) {
                     m->aff_kind = AFF_ADD_MUL;
                     m->b_or_bias = off;
                     m->scale = scale;
                     return true;
                  }
                  m->num_chain = saved_n;
               }
            }
         }

         /* m * scale */
         unsigned saved_n = m->num_chain;
         if (chain_add(m, &aff->instr) && match_metric(inner, block, m)) {
            m->aff_kind = AFF_MUL;
            m->scale = scale;
            return true;
         }
         m->num_chain = saved_n;
      }
      return false;
   }

   if (aff->op == nir_op_ffma) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(aff_s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(aff_s, 1));
      nir_scalar c = nir_scalar_chase_movs(nir_scalar_chase_alu_src(aff_s, 2));
      if (!is_const_or_preamble_f32(c))
         return false;
      for (unsigned swap = 0; swap < 2; ++swap) {
         nir_scalar scale = swap ? a : b;
         nir_scalar met = swap ? b : a;
         if (!is_const_or_preamble_f32(scale))
            continue;
         unsigned saved_n = m->num_chain;
         if (chain_add(m, &aff->instr) && match_metric(met, block, m)) {
            m->aff_kind = AFF_FMA;
            m->scale = scale;
            m->b_or_bias = c;
            return true;
         }
         m->num_chain = saved_n;
      }
      return false;
   }

   if (aff->op == nir_op_fadd) {
      nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(aff_s, 0));
      nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(aff_s, 1));
      for (unsigned swap = 0; swap < 2; ++swap) {
         nir_scalar off = swap ? a : b;
         nir_scalar met = swap ? b : a;
         if (!is_const_or_preamble_f32(off))
            continue;
         unsigned saved_n = m->num_chain;
         if (chain_add(m, &aff->instr) && match_metric(met, block, m)) {
            m->aff_kind = AFF_ADD;
            m->b_or_bias = off;
            return true;
         }
         m->num_chain = saved_n;
      }
      return false;
   }

   return false;
}

static bool
match_endpoint_cond(nir_def *cond, nir_def **t_out, double *val_out)
{
   if (!nir_def_is_alu(cond) || cond->bit_size != 1 || cond->num_components != 1)
      return false;
   nir_alu_instr *cmp = nir_def_as_alu(cond);
   if (cmp->op != nir_op_fneu && cmp->op != nir_op_flt)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_scalar_resolved(cmp->src[0].src.ssa, cmp->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_scalar_resolved(cmp->src[1].src.ssa, cmp->src[1].swizzle[0]));

   if (cmp->op == nir_op_fneu) {
      if (scalar_is_f32_const(s1, 1.0) && is_scalar_f32(s0.def)) {
         *t_out = s0.def;
         *val_out = 1.0;
         return true;
      }
      if (scalar_is_f32_const(s0, 1.0) && is_scalar_f32(s1.def)) {
         *t_out = s1.def;
         *val_out = 1.0;
         return true;
      }
      if (scalar_is_f32_const(s1, 0.0) && is_scalar_f32(s0.def)) {
         *t_out = s0.def;
         *val_out = 0.0;
         return true;
      }
      if (scalar_is_f32_const(s0, 0.0) && is_scalar_f32(s1.def)) {
         *t_out = s1.def;
         *val_out = 0.0;
         return true;
      }
      return false;
   }

   /* flt(t, 1.0) or flt(0.0, t) */
   if (scalar_is_f32_const(s1, 1.0) && is_scalar_f32(s0.def)) {
      *t_out = s0.def;
      *val_out = 1.0;
      return true;
   }
   if (scalar_is_f32_const(s0, 0.0) && is_scalar_f32(s1.def)) {
      *t_out = s1.def;
      *val_out = 0.0;
      return true;
   }

   return false;
}

static unsigned
find_max_preamble_half(nir_shader *shader)
{
   unsigned max_end = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble) {
               unsigned base = nir_intrinsic_base(intr);
               unsigned halves = intr->def.num_components *
                                 DIV_ROUND_UP(intr->def.bit_size, 16);
               max_end = MAX2(max_end, base + halves);
            } else if (intr->intrinsic == nir_intrinsic_store_preamble &&
                       nir_intrinsic_preamble_class(intr) ==
                          nir_preamble_class_general) {
               unsigned base = nir_intrinsic_base(intr);
               unsigned halves = nir_src_num_components(intr->src[0]) *
                                 DIV_ROUND_UP(nir_src_bit_size(intr->src[0]), 16);
               max_end = MAX2(max_end, base + halves);
            }
         }
      }
   }
   return max_end;
}

static nir_def *
resolve_param_in_preamble(nir_builder *pb, nir_function_impl *pre,
                          nir_block *last_pre_block, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return nir_imm_float(pb, (float)nir_scalar_as_float(s));

   nir_instr *di = nir_def_instr(s.def);
   if (di->type != nir_instr_type_intrinsic ||
       nir_instr_as_intrinsic(di)->intrinsic != nir_intrinsic_load_preamble)
      return NULL;

   nir_intrinsic_instr *lp = nir_instr_as_intrinsic(di);
   const unsigned want_base = nir_intrinsic_base(lp) + s.comp * 2;
   const unsigned want_end = want_base + 2;

   nir_intrinsic_instr *writer = NULL;
   unsigned writer_count = 0;
   bool conflict = false;

   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;
         const unsigned sbase = nir_intrinsic_base(intr);
         const unsigned sbs = nir_src_bit_size(intr->src[0]);
         const unsigned scomps = nir_src_num_components(intr->src[0]);
         const unsigned send = sbase + scomps * DIV_ROUND_UP(sbs, 16);
         if (send <= want_base || sbase >= want_end)
            continue;
         if (sbs != 32 || ((want_base - sbase) & 1u) ||
             !nir_block_dominates(block, last_pre_block)) {
            conflict = true;
            break;
         }
         writer = intr;
         writer_count++;
      }
      if (conflict)
         break;
   }

   if (conflict || writer_count > 1)
      return NULL;

   if (writer) {
      unsigned comp = (want_base - nir_intrinsic_base(writer)) / 2;
      nir_def *src = writer->src[0].ssa;
      return src->num_components == 1 ? src : nir_channel(pb, src, comp);
   }

   /* No store_preamble writes this slot: it is a root uniform readable
    * directly inside @preamble. */
   return nir_load_preamble(pb, 1, 32, .base = want_base);
}

static bool
build_squared_thresholds(nir_shader *shader, nir_builder *b_main,
                         const struct sqrt_guard_match *m, bool allow_preamble,
                         unsigned max_preamble_halves, uint16_t *push_count,
                         nir_def **e0_sq_out, nir_def **e1_sq_out)
{
   bool need_b = (m->aff_kind == AFF_ADD_MUL || m->aff_kind == AFF_FMA ||
                  m->aff_kind == AFF_ADD);
   bool need_scale = (m->aff_kind == AFF_ADD_MUL || m->aff_kind == AFF_FMA ||
                      m->aff_kind == AFF_MUL);

   bool all_const = (!need_b || nir_scalar_is_const(m->b_or_bias)) &&
                    (!need_scale || nir_scalar_is_const(m->scale));

   if (all_const) {
      double bv = need_b ? nir_scalar_as_float(m->b_or_bias) : 0.0;
      double sv = need_scale ? nir_scalar_as_float(m->scale) : 1.0;
      if (!isfinite(bv) || !isfinite(sv) || !(sv > 0.0))
         return false;

      double e0 = 0.0, e1 = 0.0;
      switch (m->aff_kind) {
      case AFF_ADD_MUL:
         e0 = -bv;
         e1 = (1.0 / sv) - bv;
         break;
      case AFF_FMA:
         e0 = -bv / sv;
         e1 = (1.0 - bv) / sv;
         break;
      case AFF_MUL:
         e0 = 0.0;
         e1 = 1.0 / sv;
         break;
      case AFF_ADD:
         e0 = -bv;
         e1 = 1.0 - bv;
         break;
      default:
         UNREACHABLE("invalid aff_kind");
      }

      if (!isfinite(e0) || !isfinite(e1) || !(e1 > 0.0))
         return false;

      double raw_e1 = e1 * e1 * (double)AGX_SQRT_GUARD_E1_MARGIN;
      double raw_e0 = (e0 > 0.0) ? (e0 * e0 * (double)AGX_SQRT_GUARD_E0_MARGIN)
                                 : ((e0 < 0.0) ? -1.0 : 0.0);
      if (!isfinite(raw_e1) || !isfinite(raw_e0) || raw_e1 > (double)FLT_MAX)
         return false;

      float f0 = (float)raw_e0;
      float f1 = (float)raw_e1;
      if (!(f1 > 0.0f) || !(f0 < f1))
         return false;

      *e0_sq_out = nir_imm_float(b_main, f0);
      *e1_sq_out = nir_imm_float(b_main, f1);
      return true;
   }

   nir_function_impl *main_impl = nir_shader_get_entrypoint(shader);
   if (!allow_preamble || !push_count || !main_impl->preamble ||
       !main_impl->preamble->impl)
      return false;

   nir_function_impl *pre = main_impl->preamble->impl;
   nir_metadata_require(pre, nir_metadata_dominance);
   nir_block *last_pre = nir_impl_last_block(pre);
   if (nir_block_ends_in_jump(last_pre))
      return false;

   unsigned max_half = MAX2((unsigned)*push_count, find_max_preamble_half(shader));
   unsigned base = ALIGN_POT(max_half, 2);
   if (base + 4 > max_preamble_halves)
      return false;

   nir_builder pb = nir_builder_at(nir_after_block(last_pre));
   pb.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *pb_b =
      need_b ? resolve_param_in_preamble(&pb, pre, last_pre, m->b_or_bias)
             : nir_imm_float(&pb, 0.0f);
   nir_def *pb_scale =
      need_scale ? resolve_param_in_preamble(&pb, pre, last_pre, m->scale)
                 : nir_imm_float(&pb, 1.0f);
   if (!pb_b || !pb_scale)
      return false;

   nir_def *zero = nir_imm_float(&pb, 0.0f);
   nir_def *one = nir_imm_float(&pb, 1.0f);
   nir_def *neg_one = nir_imm_float(&pb, -1.0f);
   nir_def *pos_inf = nir_imm_float(&pb, INFINITY);
   nir_def *neg_inf = nir_imm_float(&pb, -INFINITY);
   nir_def *nan_val = nir_imm_float(&pb, NAN);

   nir_def *inv_scale = need_scale ? nir_frcp(&pb, pb_scale) : one;
   nir_def *neg_b = nir_fneg(&pb, pb_b);
   nir_def *e0 = NULL, *e1 = NULL;
   switch (m->aff_kind) {
   case AFF_ADD_MUL:
      e0 = neg_b;
      e1 = nir_fadd(&pb, inv_scale, neg_b);
      break;
   case AFF_FMA:
      e0 = nir_fmul(&pb, neg_b, inv_scale);
      e1 = nir_fmul(&pb, nir_fadd(&pb, one, neg_b), inv_scale);
      break;
   case AFF_MUL:
      e0 = zero;
      e1 = inv_scale;
      break;
   case AFF_ADD:
      e0 = neg_b;
      e1 = nir_fadd(&pb, one, neg_b);
      break;
   default:
      UNREACHABLE("invalid aff_kind");
   }

   nir_def *raw_e1 =
      nir_fmul(&pb, nir_fmul(&pb, e1, e1),
               nir_imm_float(&pb, AGX_SQRT_GUARD_E1_MARGIN));
   nir_def *e0_pos_sq =
      nir_fmul(&pb, nir_fmul(&pb, e0, e0),
               nir_imm_float(&pb, AGX_SQRT_GUARD_E0_MARGIN));
   nir_def *raw_e0 = nir_bcsel(
      &pb, nir_flt(&pb, zero, e0), e0_pos_sq,
      nir_bcsel(&pb, nir_flt(&pb, e0, zero), neg_one, zero));

   /* Validate everything with NaN/Inf-preserving comparisons. On any
    * degenerate uniform (scale <= 0, non-finite, overflow, underflowing
    * raw_e1 <= 0, or raw_e0 >= raw_e1), store -Inf into e0_sq and NaN into
    * e1_sq so:
    *   - need_a = !fge(m2, NaN) -> true for all m2 (incl. NaN / ±Inf)
    *   - need_b = flt(-Inf, m2) -> true for all non-NaN m2 > -Inf, and
    *                               false for m2 == NaN / -Inf (matching
    *                               fsat(NaN) == 0.0 -> flt(0.0, 0.0) == false)
    * When valid, e0_sq < e1_sq and e1_sq > 0 strictly, so !need_a implies
    * fge(m2, e1_sq) (non-NaN m2 >= e1_sq > e0_sq) => need_b == true. */
   nir_def *valid = nir_flt(&pb, zero, pb_scale);
   valid = nir_iand(&pb, valid, nir_flt(&pb, nir_fabs(&pb, pb_b), pos_inf));
   valid = nir_iand(&pb, valid, nir_flt(&pb, nir_fabs(&pb, pb_scale), pos_inf));
   valid = nir_iand(&pb, valid, nir_flt(&pb, nir_fabs(&pb, inv_scale), pos_inf));
   valid = nir_iand(&pb, valid, nir_flt(&pb, zero, e1));
   valid = nir_iand(&pb, valid, nir_flt(&pb, zero, raw_e1));
   valid = nir_iand(&pb, valid, nir_flt(&pb, nir_fabs(&pb, raw_e1), pos_inf));
   valid = nir_iand(&pb, valid, nir_flt(&pb, nir_fabs(&pb, raw_e0), pos_inf));
   valid = nir_iand(&pb, valid, nir_flt(&pb, raw_e0, raw_e1));

   nir_def *e0_sq = nir_bcsel(&pb, valid, raw_e0, neg_inf);
   nir_def *e1_sq = nir_bcsel(&pb, valid, raw_e1, nan_val);

   nir_store_preamble(&pb, e0_sq, .base = base,
                      .preamble_class = nir_preamble_class_general);
   nir_store_preamble(&pb, e1_sq, .base = base + 2,
                      .preamble_class = nir_preamble_class_general);
   *push_count = base + 4;
   nir_progress(true, pre, nir_metadata_control_flow);

   *e0_sq_out = nir_load_preamble(b_main, 1, 32, .base = base);
   *e1_sq_out = nir_load_preamble(b_main, 1, 32, .base = base + 2);
   return true;
}

static bool
chain_intermediates_internal_only(const struct sqrt_guard_match *m)
{
   for (unsigned i = 0; i < m->num_chain; ++i) {
      nir_instr *ci = m->chain[i];
      nir_def *def = nir_instr_def(ci);
      if (!def || def == m->t)
         continue;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use))
            return false;
         if (!chain_contains(m, nir_src_use_instr(use)))
            return false;
      }
   }
   return true;
}

static bool
rsq_can_sink_into_if(const struct sqrt_guard_match *m, nir_alu_instr *rsq,
                     nir_if *target_if)
{
   if (!rsq)
      return false;
   nir_block *then_first = nir_if_first_then_block(target_if);
   nir_foreach_use_including_if(use, &rsq->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *ui = nir_src_use_instr(use);
      if (chain_contains(m, ui))
         continue;
      if (!nir_block_dominates(then_first, ui->block))
         return false;
   }
   return true;
}

static nir_def *
rebuild_t_from_m2(nir_builder *b, const struct sqrt_guard_match *m,
                  nir_def *m2)
{
   nir_def *met = nir_fsqrt(b, m2);
   nir_def *aff = NULL;
   switch (m->aff_kind) {
   case AFF_ADD_MUL:
      aff = nir_fmul(b, nir_fadd(b, met, materialize_scalar(b, m->b_or_bias)),
                     materialize_scalar(b, m->scale));
      break;
   case AFF_FMA:
      aff = nir_ffma(b, met, materialize_scalar(b, m->scale),
                     materialize_scalar(b, m->b_or_bias));
      break;
   case AFF_MUL:
      aff = nir_fmul(b, met, materialize_scalar(b, m->scale));
      break;
   case AFF_ADD:
      aff = nir_fadd(b, met, materialize_scalar(b, m->b_or_bias));
      break;
   default:
      UNREACHABLE("invalid aff_kind");
   }

   nir_def *s = nir_fsat(b, aff);
   if (!m->has_smoothstep)
      return s;

   nir_def *lin = nir_ffma(b, nir_imm_float(b, -2.0f), s,
                           nir_imm_float(b, 3.0f));
   nir_def *sq = nir_fmul(b, s, s);
   return nir_fmul(b, lin, sq);
}

static bool
def_is_const_val(const nir_def *def, double val)
{
   if (!nir_def_is_const(def) || def->num_components != 1 ||
       def->bit_size != 32)
      return false;
   return nir_src_as_float(nir_src_for_ssa((nir_def *)def)) == val;
}

static nir_def *
emit_specialized_else_alu(nir_builder *b, nir_alu_instr *orig,
                          nir_def *const *srcs)
{
   b->fp_math_ctrl = orig->fp_math_ctrl;
   switch (orig->op) {
   case nir_op_fneg:
      if (def_is_const_val(srcs[0], 0.0))
         return nir_imm_float(b, 0.0f);
      return nir_fneg(b, srcs[0]);
   case nir_op_fadd:
      if (def_is_const_val(srcs[0], 0.0))
         return srcs[1];
      if (def_is_const_val(srcs[1], 0.0))
         return srcs[0];
      return nir_fadd(b, srcs[0], srcs[1]);
   case nir_op_fmul:
      if (def_is_const_val(srcs[0], 0.0) || def_is_const_val(srcs[1], 0.0))
         return nir_imm_float(b, 0.0f);
      if (def_is_const_val(srcs[0], 1.0))
         return srcs[1];
      if (def_is_const_val(srcs[1], 1.0))
         return srcs[0];
      return nir_fmul(b, srcs[0], srcs[1]);
   case nir_op_ffma:
      if (def_is_const_val(srcs[0], 0.0) || def_is_const_val(srcs[1], 0.0))
         return srcs[2];
      if (def_is_const_val(srcs[2], 0.0)) {
         if (def_is_const_val(srcs[0], 1.0))
            return srcs[1];
         if (def_is_const_val(srcs[1], 1.0))
            return srcs[0];
         return nir_fmul(b, srcs[0], srcs[1]);
      }
      if (def_is_const_val(srcs[0], 1.0))
         return nir_fadd(b, srcs[1], srcs[2]);
      if (def_is_const_val(srcs[1], 1.0))
         return nir_fadd(b, srcs[0], srcs[2]);
      return nir_ffma(b, srcs[0], srcs[1], srcs[2]);
   case nir_op_flrp:
      if (def_is_const_val(srcs[2], 1.0))
         return srcs[1];
      if (def_is_const_val(srcs[2], 0.0))
         return srcs[0];
      return nir_flrp(b, srcs[0], srcs[1], srcs[2]);
   case nir_op_mov:
      return srcs[0];
   default: {
      nir_alu_instr *clone = nir_alu_instr_create(b->shader, orig->op);
      clone->fp_math_ctrl = orig->fp_math_ctrl;
      nir_def_init(&clone->instr, &clone->def, orig->def.num_components,
                   orig->def.bit_size);
      unsigned nsrcs = nir_op_infos[orig->op].num_inputs;
      for (unsigned s = 0; s < nsrcs; ++s) {
         clone->src[s].src = nir_src_for_ssa(srcs[s]);
         clone->src[s].swizzle[0] = 0;
      }
      nir_builder_instr_insert(b, &clone->instr);
      return &clone->def;
   }
   }
}

static bool
is_empty_single_block_cf_list(struct exec_list *list)
{
   if (exec_list_is_empty(list))
      return false;
   nir_cf_node *first = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   nir_cf_node *last = exec_node_data(nir_cf_node, exec_list_get_tail(list), node);
   if (first != last || first->type != nir_cf_node_block)
      return false;
   nir_block *b = nir_cf_node_as_block(first);
   return exec_list_is_empty(&b->instr_list);
}

static nir_block *
single_block_cf_list(struct exec_list *list)
{
   if (exec_list_is_empty(list))
      return NULL;
   nir_cf_node *first = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   nir_cf_node *last = exec_node_data(nir_cf_node, exec_list_get_tail(list), node);
   if (first != last || first->type != nir_cf_node_block)
      return NULL;
   return nir_cf_node_as_block(first);
}

struct non_alu_dep_ctx {
   nir_def *t;
   nir_block *b5;
   nir_phi_instr **a_phis;
   unsigned num_a_phis;
   bool bad_dep;
};

static bool
non_alu_uses_tail_cb(nir_src *src, void *state)
{
   struct non_alu_dep_ctx *ctx = state;
   nir_def *sd = src->ssa;
   if (sd == ctx->t) {
      ctx->bad_dep = true;
      return false;
   }
   for (unsigned p = 0; p < ctx->num_a_phis; ++p) {
      if (sd == &ctx->a_phis[p]->def) {
         ctx->bad_dep = true;
         return false;
      }
   }
   nir_instr *si = nir_def_instr(sd);
   if (si->block == ctx->b5 && (si->pass_flags & 1u)) {
      ctx->bad_dep = true;
      return false;
   }
   return true;
}

static void
remove_if_unused(nir_instr *instr)
{
   if (!instr)
      return;
   nir_def *def = nir_instr_def(instr);
   if (def && nir_def_is_unused(def))
      nir_instr_remove(instr);
}

static void
remove_dead_cond_and_chain(const struct sqrt_guard_match *m,
                           nir_instr *cond_a, nir_instr *cond_b)
{
   nir_instr *conds[2] = {cond_a, cond_b};
   for (unsigned c = 0; c < 2; ++c) {
      nir_instr *ci = conds[c];
      if (!ci)
         continue;
      nir_instr *inner = NULL;
      if (ci->type == nir_instr_type_alu &&
          nir_instr_as_alu(ci)->op == nir_op_inot)
         inner = nir_def_instr(nir_instr_as_alu(ci)->src[0].src.ssa);
      remove_if_unused(ci);
      if (inner && inner != conds[1 - c])
         remove_if_unused(inner);
   }

   bool removed[AGX_SQRT_GUARD_MAX_CHAIN] = {false};
   bool progress;
   do {
      progress = false;
      for (unsigned i = 0; i < m->num_chain; ++i) {
         if (removed[i])
            continue;
         nir_def *def = nir_instr_def(m->chain[i]);
         if (def && nir_def_is_unused(def)) {
            nir_instr_remove(m->chain[i]);
            removed[i] = true;
            progress = true;
         }
      }
   } while (progress);
}

static bool
alu_op_is_speculatable(nir_op op)
{
   switch (op) {
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return false;
   default:
      return true;
   }
}

static bool
tex_is_speculatable_pure(const nir_tex_instr *tex)
{
   if (nir_tex_instr_has_implicit_derivative(tex))
      return false;

   if (!tex->can_speculate &&
       (tex->texture_non_uniform || tex->sampler_non_uniform))
      return false;

   switch (tex->op) {
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_tg4:
   case nir_texop_txs:
   case nir_texop_query_levels:
   case nir_texop_texture_samples:
   case nir_texop_samples_identical:
      return true;
   default:
      return false;
   }
}

static bool
intrinsic_is_speculatable_pure(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_coord_sample:
   case nir_intrinsic_load_barycentric_model:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_coord_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_coord_at_offset:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_frag_coord_xy:
   case nir_intrinsic_load_frag_coord_z:
   case nir_intrinsic_load_frag_coord_w:
   case nir_intrinsic_load_frag_coord_w_rcp:
   case nir_intrinsic_load_pixel_coord:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_back_face_agx:
   case nir_intrinsic_load_layer_id:
   case nir_intrinsic_load_view_index:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_or_center:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_base_global_invocation_id:
   case nir_intrinsic_load_global_invocation_index:
   case nir_intrinsic_load_global_size:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_workgroup_index:
   case nir_intrinsic_load_base_workgroup_id:
   case nir_intrinsic_load_workgroup_size:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_coefficients_agx:
   case nir_intrinsic_load_sysval_agx:
   case nir_intrinsic_bindless_image_agx:
   case nir_intrinsic_bindless_sampler_agx:
   case nir_intrinsic_hk_border_sampler_agx:
   case nir_intrinsic_convert_alu_types:
      return true;

   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_uniform: {
      enum gl_access_qualifier access = nir_intrinsic_access(intr);
      if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
         return false;
      return nir_src_is_const(intr->src[0]) || (access & ACCESS_CAN_SPECULATE);
   }

   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_global: {
      enum gl_access_qualifier access = nir_intrinsic_access(intr);
      if (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))
         return false;
      return (access & ACCESS_CAN_SPECULATE) && nir_intrinsic_can_reorder(intr);
   }

   default:
      return false;
   }
}

static bool
instr_is_speculatable_pure(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
      return alu_op_is_speculatable(nir_instr_as_alu(instr)->op);
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_phi:
      return true;
   case nir_instr_type_tex:
      return tex_is_speculatable_pure(nir_instr_as_tex(instr));
   case nir_instr_type_intrinsic:
      return intrinsic_is_speculatable_pure(nir_instr_as_intrinsic(instr));
   default:
      return false;
   }
}

static bool
cf_list_is_speculatable_pure(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (!instr_is_speculatable_pure(instr))
               return false;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!cf_list_is_speculatable_pure(&nif->then_list) ||
             !cf_list_is_speculatable_pure(&nif->else_list))
            return false;
         break;
      }
      default:
         /* Reject loops and any other non-acyclic CF: speculatively entering
          * a loop on out-of-range inputs can fail to terminate. */
         return false;
      }
   }
   return true;
}

static bool
try_opt_if_pair(nir_shader *shader, nir_if *if_a, bool allow_preamble,
                unsigned max_preamble_halves, uint16_t *push_count)
{
   /* Match paired endpoint guards:
    *   if (t != 1.0) { A } else {}
    *   a_phi_j = phi(A_j, 0.0)
    *   if (t != 0.0) { B; blend_tail(a_phi, B, t); } else {}
    *   res_j = phi(blend_j, else_j)
    *
    * Standalone single guards without a paired `if_b` blend recomputing
    * `t_sunk` cannot safely widen their condition with a margin or `!valid`
    * fallback and are intentionally rejected.
    */
   nir_block *b_pre = nir_cf_node_as_block(nir_cf_node_prev(&if_a->cf_node));
   nir_def *t = NULL;
   double val_a = 0.0;
   if (!match_endpoint_cond(if_a->condition.ssa, &t, &val_a) || val_a != 1.0)
      return false;

   if (!is_empty_single_block_cf_list(&if_a->else_list))
      return false;

   nir_block *b_mid = nir_cf_node_as_block(nir_cf_node_next(&if_a->cf_node));
   if (nir_block_ends_in_jump(b_mid))
      return false;

   nir_cf_node *after_mid = nir_cf_node_next(&b_mid->cf_node);
   if (!after_mid || after_mid->type != nir_cf_node_if)
      return false;

   nir_if *if_b = nir_cf_node_as_if(after_mid);
   if (!is_empty_single_block_cf_list(&if_b->else_list))
      return false;

   nir_block *b5 = single_block_cf_list(&if_b->then_list);
   if (!b5 || nir_block_ends_in_jump(b5))
      return false;

   nir_def *t_b = NULL;
   double val_b = 0.0;
   if (!match_endpoint_cond(if_b->condition.ssa, &t_b, &val_b) ||
       t_b != t || val_b != 0.0)
      return false;

   struct sqrt_guard_match m;
   if (!match_clamped_sqrt_factor(t, b_pre, &m))
      return false;

   if (!chain_intermediates_internal_only(&m))
      return false;

   /* Both arms may be speculatively over-entered (in the margin band or on
    * `!valid` fallback), so every instruction in `if_a->then_list` and
    * `if_b->then_list` must be strictly side-effect-free and speculatable. */
   if (!cf_list_is_speculatable_pure(&if_a->then_list) ||
       !cf_list_is_speculatable_pure(&if_b->then_list))
      return false;

   /* Verify `t` is ONLY used by if_a's condition, if_b's condition, and inside
    * b5. */
   nir_instr *cond_a_instr = nir_def_instr(if_a->condition.ssa);
   nir_instr *cond_b_instr = nir_def_instr(if_b->condition.ssa);
   bool t_used_in_b5 = false;
   nir_foreach_use_including_if(use, t) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui == cond_a_instr || ui == cond_b_instr)
         continue;
      if (ui->block == b5) {
         t_used_in_b5 = true;
         continue;
      }
      return false;
   }
   if (!t_used_in_b5)
      return false;

   /* Collect a_phis in b_mid whose else (b3) incoming value is 0.0. */
   nir_block *b3 = nir_if_first_else_block(if_a);
   nir_phi_instr *a_phis[AGX_SQRT_GUARD_MAX_PHIS];
   unsigned num_a_phis = 0;

   nir_foreach_phi(phi, b_mid) {
      if (!is_scalar_f32(&phi->def))
         return false;
      bool else_is_zero = false;
      nir_foreach_phi_src(ps, phi) {
         if (ps->pred == b3 &&
             scalar_is_f32_const(nir_scalar_resolved(ps->src.ssa, 0), 0.0))
            else_is_zero = true;
      }
      if (!else_is_zero)
         return false;
      if (num_a_phis >= AGX_SQRT_GUARD_MAX_PHIS)
         return false;
      a_phis[num_a_phis++] = phi;
   }

   /* Collect the forward transitive closure in b5 of `t` and `a_phis`
    * (`blend_tail`). Every instruction in blend_tail must be pure scalar
    * fast-math fp32 ALU with scalar inputs. */
   nir_foreach_instr(bi, b5)
      bi->pass_flags = 0;

   nir_alu_instr *tail[AGX_SQRT_GUARD_MAX_TAIL];
   unsigned num_tail = 0;
   bool a_phi_used_in_tail[AGX_SQRT_GUARD_MAX_PHIS] = {false};
   bool any_a_phi_used_in_tail = false;

   nir_foreach_instr(bi, b5) {
      bool depends = false;
      if (bi->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(bi);
         unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
         for (unsigned s = 0; s < nsrcs; ++s) {
            nir_def *sd = alu->src[s].src.ssa;
            if (sd == t) {
               depends = true;
               continue;
            }
            bool matched_a_phi = false;
            for (unsigned p = 0; p < num_a_phis; ++p) {
               if (sd == &a_phis[p]->def) {
                  depends = true;
                  a_phi_used_in_tail[p] = true;
                  any_a_phi_used_in_tail = true;
                  matched_a_phi = true;
                  break;
               }
            }
            if (matched_a_phi)
               continue;
            nir_instr *si = nir_def_instr(sd);
            if (si->block == b5 && (si->pass_flags & 1u))
               depends = true;
         }
      } else {
         /* Non-ALU instruction in b5 must not depend on t, a_phis, or tail. */
         struct non_alu_dep_ctx dep_ctx = {
            .t = t,
            .b5 = b5,
            .a_phis = a_phis,
            .num_a_phis = num_a_phis,
            .bad_dep = false,
         };
         nir_foreach_src(bi, non_alu_uses_tail_cb, &dep_ctx);
         if (dep_ctx.bad_dep)
            return false;
         continue;
      }

      if (!depends)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(bi);
      if (!is_scalar_f32(&alu->def) || !alu_is_fast_math(alu))
         return false;
      unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned s = 0; s < nsrcs; ++s) {
         if (nir_ssa_alu_instr_src_components(alu, s) != 1)
            return false;
      }
      if (num_tail >= AGX_SQRT_GUARD_MAX_TAIL)
         return false;
      bi->pass_flags = 1u;
      tail[num_tail++] = alu;
   }

   if (num_tail == 0)
      return false;

   /* Verify every a_phi is ONLY consumed inside blend_tail or on b_end's b6
    * (else) edge; any other use could observe A_j instead of 0.0 when if_a is
    * speculatively over-entered at t == 1.0. */
   nir_block *b_end = nir_cf_node_as_block(nir_cf_node_next(&if_b->cf_node));
   nir_block *b6 = nir_if_first_else_block(if_b);
   for (unsigned p = 0; p < num_a_phis; ++p) {
      nir_foreach_use_including_if(use, &a_phis[p]->def) {
         if (nir_src_is_if(use))
            return false;
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == b5 && (ui->pass_flags & 1u))
            continue;
         if (ui->block == b_end && ui->type == nir_instr_type_phi) {
            nir_phi_src *ps = exec_node_data(nir_phi_src, use, src);
            if (ps->pred == b6)
               continue;
         }
         return false;
      }
   }

   /* Verify every non-trivial phi in b_end receives a blend_tail value from b5
    * so both t_sunk == 0.0 masking and t == 1.0 else-specialization cover all
    * observable outputs of if_b. */
   nir_phi_instr *end_phis[AGX_SQRT_GUARD_MAX_PHIS];
   unsigned end_phi_tail_idx[AGX_SQRT_GUARD_MAX_PHIS];
   nir_def *end_phi_else[AGX_SQRT_GUARD_MAX_PHIS];
   unsigned num_end_phis = 0;

   nir_foreach_phi(phi, b_end) {
      nir_def *src_b5 = NULL;
      nir_def *src_b6 = NULL;
      unsigned num_srcs = 0;
      nir_foreach_phi_src(ps, phi) {
         num_srcs++;
         if (ps->pred == b5)
            src_b5 = ps->src.ssa;
         else if (ps->pred == b6)
            src_b6 = ps->src.ssa;
      }
      if (num_srcs != 2 || !src_b5 || !src_b6)
         return false;
      if (src_b5 == src_b6)
         continue;

      nir_instr *s5i = nir_def_instr(src_b5);
      if (s5i->block != b5 || !(s5i->pass_flags & 1u))
         return false;

      unsigned tidx = num_tail;
      for (unsigned k = 0; k < num_tail; ++k) {
         if (&tail[k]->def == src_b5) {
            tidx = k;
            break;
         }
      }
      if (tidx >= num_tail || num_end_phis >= AGX_SQRT_GUARD_MAX_PHIS)
         return false;

      end_phis[num_end_phis] = phi;
      end_phi_tail_idx[num_end_phis] = tidx;
      end_phi_else[num_end_phis] = src_b6;
      num_end_phis++;
   }

   if (num_end_phis == 0)
      return false;

   /* Verify no blend_tail instruction escapes b5 except through b_end phis. */
   for (unsigned i = 0; i < num_tail; ++i) {
      nir_foreach_use_including_if(use, &tail[i]->def) {
         if (nir_src_is_if(use))
            return false;
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == b5 && (ui->pass_flags & 1u))
            continue;
         if (ui->block == b_end && ui->type == nir_instr_type_phi) {
            nir_phi_src *ps = exec_node_data(nir_phi_src, use, src);
            if (ps->pred == b5)
               continue;
         }
         return false;
      }
   }

   /* Build squared thresholds (constant or appended to @preamble). */
   nir_builder b = nir_builder_at(nir_after_block_before_jump(b_pre));
   nir_def *e0_sq = NULL, *e1_sq = NULL;
   if (!build_squared_thresholds(shader, &b, &m, allow_preamble,
                                 max_preamble_halves, push_count, &e0_sq,
                                 &e1_sq))
      return false;

   /* 1. Compute m2 and need_a before if_a; rewrite if_a condition. */
   nir_def *x0 = materialize_scalar(&b, m.x[0]);
   nir_def *m2 = m.num_roots == 2
                    ? nir_fmax_agx(&b, x0, materialize_scalar(&b, m.x[1]))
                    : x0;
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *need_a = nir_inot(&b, nir_fge(&b, m2, e1_sq));
   nir_src_rewrite(&if_a->condition, need_a);

   /* 2. Compute need_b before if_b; rewrite if_b condition. */
   b.cursor = nir_after_block_before_jump(b_mid);
   nir_def *need_b = nir_flt(&b, e0_sq, m2);
   nir_src_rewrite(&if_b->condition, need_b);
   b.fp_math_ctrl = nir_fp_fast_math;

   /* 3. Insert `if (need_a)` at the end of b5:
    *    - then: recompute single fsqrt(m2) + clamped factor, mask a_phi to 0.0
    *      at t_sunk == 1.0, move blend_tail, and mask live-out b_end phi
    *      results back to their b6 incoming at t_sunk == 0.0
    *    - else: clone blend_tail specialized at t = 1.0, a_phi = 0.0
    */
   b.cursor = nir_after_block(b5);
   nir_if *if_blend = nir_push_if(&b, need_a);

   /* Then arm */
   nir_block *blend_then = nir_if_first_then_block(if_blend);
   b.cursor = nir_after_block(blend_then);
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *t_sunk = rebuild_t_from_m2(&b, &m, m2);

   nir_def *masked_a_phi[AGX_SQRT_GUARD_MAX_PHIS] = {NULL};
   if (any_a_phi_used_in_tail) {
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      nir_def *t_ne_one = nir_fneu_imm(&b, t_sunk, 1.0f);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *zero_a = nir_imm_float(&b, 0.0f);
      for (unsigned p = 0; p < num_a_phis; ++p) {
         if (a_phi_used_in_tail[p])
            masked_a_phi[p] = nir_bcsel(&b, t_ne_one, &a_phis[p]->def, zero_a);
      }
   }

   for (unsigned i = 0; i < num_tail; ++i) {
      nir_instr_move(nir_after_block(blend_then), &tail[i]->instr);
      unsigned nsrcs = nir_op_infos[tail[i]->op].num_inputs;
      for (unsigned s = 0; s < nsrcs; ++s) {
         nir_def *sd = tail[i]->src[s].src.ssa;
         if (sd == t) {
            nir_src_rewrite(&tail[i]->src[s].src, t_sunk);
         } else {
            for (unsigned p = 0; p < num_a_phis; ++p) {
               if (masked_a_phi[p] && sd == &a_phis[p]->def) {
                  nir_src_rewrite(&tail[i]->src[s].src, masked_a_phi[p]);
                  break;
               }
            }
         }
      }
   }

   b.cursor = nir_after_block(blend_then);
   b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *t_gt_zero = nir_flt(&b, nir_imm_float(&b, 0.0f), t_sunk);
   b.fp_math_ctrl = nir_fp_fast_math;
   nir_def *then_out[AGX_SQRT_GUARD_MAX_PHIS];
   for (unsigned q = 0; q < num_end_phis; ++q) {
      then_out[q] =
         nir_bcsel(&b, t_gt_zero, &tail[end_phi_tail_idx[q]]->def,
                   end_phi_else[q]);
   }

   /* Else arm (t == 1.0, a_phi == 0.0) */
   nir_push_else(&b, if_blend);
   nir_def *imm_zero = nir_imm_float(&b, 0.0f);
   nir_def *imm_one = nir_imm_float(&b, 1.0f);
   nir_def *else_map[AGX_SQRT_GUARD_MAX_TAIL];
   for (unsigned i = 0; i < num_tail; ++i) {
      nir_alu_instr *orig = tail[i];
      unsigned nsrcs = nir_op_infos[orig->op].num_inputs;
      nir_def *mapped_srcs[NIR_MAX_VEC_COMPONENTS];
      for (unsigned s = 0; s < nsrcs; ++s) {
         nir_def *sd = orig->src[s].src.ssa;
         if (sd == t_sunk) {
            mapped_srcs[s] = imm_one;
            continue;
         }
         bool found = false;
         for (unsigned p = 0; p < num_a_phis; ++p) {
            if ((masked_a_phi[p] && sd == masked_a_phi[p]) ||
                sd == &a_phis[p]->def) {
               mapped_srcs[s] = imm_zero;
               found = true;
               break;
            }
         }
         if (found)
            continue;
         for (unsigned k = 0; k < i; ++k) {
            if (sd == &tail[k]->def) {
               mapped_srcs[s] = else_map[k];
               found = true;
               break;
            }
         }
         if (found)
            continue;
         mapped_srcs[s] =
            sd->num_components == 1
               ? sd
               : nir_channel(&b, sd, orig->src[s].swizzle[0]);
      }
      else_map[i] = emit_specialized_else_alu(&b, orig, mapped_srcs);
   }

   nir_pop_if(&b, if_blend);

   /* Emit phis for each live-out b_end phi and rewrite its b5-split edge. */
   nir_block *b_after_blend = nir_if_last_then_block(if_b);
   for (unsigned q = 0; q < num_end_phis; ++q) {
      nir_def *phi =
         nir_if_phi(&b, then_out[q], else_map[end_phi_tail_idx[q]]);
      nir_foreach_phi_src(ps, end_phis[q]) {
         if (ps->pred == b_after_blend)
            nir_src_rewrite(&ps->src, phi);
      }
   }

   /* 4. Replace dead 0.0 incoming on a_phi's b3 edge with undef whenever
    *    a_phi is only read inside blend_then (where need_a is true) and on
    *    b_end's b6 edge (where need_b is false, which implies need_a is true
    *    because need_a == false requires fge(m2, e1_sq), so neither m2 nor
    *    e1_sq is NaN, valid is true, e0_sq < e1_sq <= m2, and therefore
    *    need_b = flt(e0_sq, m2) is true). */
   for (unsigned p = 0; p < num_a_phis; ++p) {
      bool safe_undef = true;
      nir_foreach_use_including_if(use, &a_phis[p]->def) {
         if (nir_src_is_if(use)) {
            safe_undef = false;
            break;
         }
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == blend_then)
            continue;
         if (ui->block == b_end && ui->type == nir_instr_type_phi) {
            nir_phi_src *ps = exec_node_data(nir_phi_src, use, src);
            if (ps->pred == b6)
               continue;
         }
         safe_undef = false;
         break;
      }
      if (!safe_undef)
         continue;

      b.cursor = nir_before_block(b3);
      nir_def *u = nir_undef(&b, 1, 32);
      nir_foreach_phi_src(ps, a_phis[p]) {
         if (ps->pred == b3)
            nir_src_rewrite(&ps->src, u);
      }
   }

   /* 5. Remove the now-dead old metric/smoothstep chain and sink eligible
    *    frsq(x_i) into if_a's then branch. */
   remove_dead_cond_and_chain(&m, cond_a_instr, cond_b_instr);
   nir_block *then_a = nir_if_first_then_block(if_a);
   for (unsigned i = 0; i < m.num_roots; ++i) {
      if (rsq_can_sink_into_if(&m, m.rsq[i], if_a))
         nir_instr_move(nir_before_block(then_a), &m.rsq[i]->instr);
   }

   return true;
}

static bool
walk_cf_list(nir_shader *shader, struct exec_list *cf_list,
             bool allow_preamble, unsigned max_preamble_halves,
             uint16_t *push_count)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (try_opt_if_pair(shader, nif, allow_preamble, max_preamble_halves,
                             push_count))
            return true;
         if (walk_cf_list(shader, &nif->then_list, allow_preamble,
                          max_preamble_halves, push_count))
            return true;
         if (walk_cf_list(shader, &nif->else_list, allow_preamble,
                          max_preamble_halves, push_count))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (walk_cf_list(shader, &loop->body, allow_preamble,
                          max_preamble_halves, push_count))
            return true;
         if (walk_cf_list(shader, &loop->continue_list, allow_preamble,
                          max_preamble_halves, push_count))
            return true;
      }
   }
   return false;
}

bool
agx_nir_opt_sqrt_threshold_guards(nir_shader *shader, bool allow_preamble,
                                  unsigned max_preamble_halves,
                                  uint16_t *push_count)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;

   for (unsigned iter = 0; iter < 8; ++iter) {
      nir_metadata_require(impl, nir_metadata_dominance |
                                    nir_metadata_divergence);
      if (!walk_cf_list(shader, &impl->body, allow_preamble,
                        max_preamble_halves, push_count))
         break;

      progress = true;
      nir_progress(true, impl, nir_metadata_none);
      nir_divergence_analysis(shader);
   }

   if (progress) {
      nir_progress(true, impl, nir_metadata_none);
      return true;
   }

   nir_shader_preserve_all_metadata(shader);
   return false;
}
