/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "util/u_dynarray.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "hk_shader.h"

/*
 * Direct3D 11/12 texture addressing converts normalized coordinates to
 * fixed-point integers where NaN maps to 0 (D3D11.3 Functional Specification
 * §3.2.3.1 / §7.18), so CLAMP_TO_EDGE / MIRROR_CLAMP_TO_EDGE sample texel 0
 * (0.0) on a NaN coordinate.
 *
 * Apple AGX hardware evaluates float clamp such that NaN falls through to the
 * upper edge (1.0 / texel N-1). For a 3D color-grading LUT sampled after
 * sharpening + LinearToPQ (log2 of slightly negative HDR values on silhouette
 * edges), NaN coordinates sample LUT(1,1,1) = pure white instead of black.
 *
 * Under hk_d3d_nan_texcoord (enabled for DXVK|vkd3d), sanitize floating-point
 * spatial texture coordinates that may be NaN using:
 *
 *    bcsel(fisnan(c), 0.0, c)
 *
 * This maps NaN -> 0.0 while preserving every finite and +-Inf coordinate
 * bit-for-bit (preserving REPEAT, MIRRORED_REPEAT, CLAMP_TO_EDGE on +-Inf,
 * and negative coordinates).
 *
 * A per-function (NaN, +Inf, -Inf, < 0, zero/subnormal) dataflow analysis
 * skips coordinates that cannot be NaN: interpolated UVs, uniforms (including
 * soft-fault bounded UBO loads wrapped in bounds_agx / bounds_lt_agx), fsat,
 * clamps, and non-NaN IEEE-754 arithmetic such as sqrt(non-negative) or
 * normalize(v) with a positive epsilon. It tracks every vector component on
 * its own, through ALU instructions and phis, so a finite component is not
 * checked because another one of its vector may be NaN.
 *
 * When multiple texture instructions share the same resolved scalar coordinate
 * component across dominating blocks or sibling branches, emit a single shared
 * sanitizer at their dominance LCA (unbounded when the scalar has only
 * sanitized texture-coordinate uses so zero extra live registers are added,
 * and bounded in instruction span or to direct if/else top-of-arm pairs when
 * it also has non-texture uses).
 *
 * Inputs and uniforms are assumed to hold finite values, and arithmetic on
 * finite values is assumed not to overflow.
 */

enum {
   NF_NAN = 1u << 0,
   NF_POS_INF = 1u << 1,
   NF_NEG_INF = 1u << 2,
   NF_NEG = 1u << 3,
   NF_ZERO = 1u << 4,
   NF_INF = NF_POS_INF | NF_NEG_INF,
   NF_NONFINITE = NF_NAN | NF_INF,
   NF_FINITE = NF_NEG | NF_ZERO,
   NF_ALL = NF_NONFINITE | NF_FINITE,
};

static double
float_min_normal(unsigned bit_size)
{
   switch (bit_size) {
   case 16:
      return 0x1p-14;
   case 32:
      return 0x1p-126;
   case 64:
      return 0x1p-1022;
   default:
      return 0.0;
   }
}

static uint8_t
float_nf_state(double v, unsigned bit_size)
{
   if (isnan(v))
      return NF_NAN;
   if (isinf(v))
      return signbit(v) ? (NF_NEG_INF | NF_NEG) : NF_POS_INF;

   uint8_t s = 0;
   if (v < 0.0)
      s |= NF_NEG;
   if (fabs(v) < float_min_normal(bit_size))
      s |= NF_ZERO;
   return s;
}

/* What each component of each SSA def may hold. */
struct nf_state {
   uint8_t *comp;   /* NF_* bits, for all components of all defs */
   uint32_t *first; /* def index -> its first component in comp */
};

static uint8_t *
def_nf_state(const struct nf_state *state, const nir_def *def)
{
   return &state->comp[state->first[def->index]];
}

static uint8_t
src_nf_state(const nir_src *src, unsigned comp, const struct nf_state *state)
{
   return def_nf_state(state, src->ssa)[comp];
}

static uint8_t
load_const_nf_state(const nir_load_const_instr *lc, unsigned comp)
{
   if (lc->def.bit_size != 16 && lc->def.bit_size != 32 &&
       lc->def.bit_size != 64)
      return NF_FINITE;

   return float_nf_state(
      nir_const_value_as_float(lc->value[comp], lc->def.bit_size),
      lc->def.bit_size);
}

static bool
scalar_const_float(nir_scalar s, double *out)
{
   if (!nir_scalar_is_const(s))
      return false;

   const unsigned bs = s.def->bit_size;
   if (bs != 16 && bs != 32 && bs != 64)
      return false;

   *out = nir_scalar_as_float(s);
   return true;
}

static bool
alu_src_const_float(const nir_alu_instr *alu, unsigned src, unsigned comp,
                    double *out)
{
   return scalar_const_float(
      nir_scalar_resolved(alu->src[src].src.ssa, alu->src[src].swizzle[comp]),
      out);
}

/* The state of the source components that component comp of the result reads:
 * one for a per-component source, all of them for a sized one (fdot). */
static uint8_t
alu_src_nf_state(const nir_alu_instr *alu, unsigned src, unsigned comp,
                 const struct nf_state *state)
{
   const uint8_t *def = def_nf_state(state, alu->src[src].src.ssa);
   const unsigned size = nir_op_infos[alu->op].input_sizes[src];
   if (size == 0)
      return def[alu->src[src].swizzle[comp]];

   uint8_t s = 0;
   for (unsigned c = 0; c < size; c++)
      s |= def[alu->src[src].swizzle[c]];
   return s;
}

static uint8_t
alu_srcs_nf_union(const nir_alu_instr *alu, unsigned comp,
                  const struct nf_state *state, unsigned first_src)
{
   uint8_t s = 0;
   for (unsigned i = first_src; i < nir_op_infos[alu->op].num_inputs; i++)
      s |= alu_src_nf_state(alu, i, comp, state);
   return s;
}

static uint8_t
fneg_nf_state(uint8_t s)
{
   uint8_t out = (s & (NF_NAN | NF_ZERO)) | NF_NEG;
   if (s & NF_POS_INF)
      out |= NF_NEG_INF;
   if (s & NF_NEG_INF)
      out |= NF_POS_INF;
   return out;
}

/* NIR fmin/fmax lower to IEEE minNum/maxNum on AGX: if either operand is
 * non-NaN, the result is never NaN, and clamping both sides with finite
 * bounds eliminates both NaN and +-Inf. NIR only promises that for an
 * instruction with nir_fp_preserve_nan, see preserve_clamped_nan(). */
static uint8_t
fmax_nf_state(uint8_t a, uint8_t b)
{
   uint8_t out = (a & b) & NF_NAN;
   out |= (a | b) & NF_POS_INF;
   if (((a & NF_NEG_INF) && (b & (NF_NEG_INF | NF_NAN))) ||
       ((b & NF_NEG_INF) && (a & (NF_NEG_INF | NF_NAN))))
      out |= NF_NEG_INF;
   if (((a & NF_NEG) && (b & (NF_NEG | NF_NAN))) ||
       ((b & NF_NEG) && (a & (NF_NEG | NF_NAN))))
      out |= NF_NEG;
   const uint8_t not_pos = NF_NAN | NF_NEG_INF | NF_NEG | NF_ZERO;
   if (((a & NF_ZERO) && (b & not_pos)) || ((b & NF_ZERO) && (a & not_pos)))
      out |= NF_ZERO;
   return out;
}

static uint8_t
fmin_nf_state(uint8_t a, uint8_t b)
{
   uint8_t out = (a & b) & NF_NAN;
   out |= (a | b) & (NF_NEG_INF | NF_NEG | NF_ZERO);
   if (((a & NF_POS_INF) && (b & (NF_POS_INF | NF_NAN))) ||
       ((b & NF_POS_INF) && (a & (NF_POS_INF | NF_NAN))))
      out |= NF_POS_INF;
   return out;
}

static uint8_t
fadd_nf_state(uint8_t a, uint8_t b)
{
   if (((a | b) & NF_NAN) ||
       ((a & NF_POS_INF) && (b & NF_NEG_INF)) ||
       ((a & NF_NEG_INF) && (b & NF_POS_INF)))
      return NF_ALL;

   uint8_t out = (a | b) & (NF_INF | NF_NEG);
   if (((a | b) & NF_NEG) || ((a & b) & NF_ZERO))
      out |= NF_ZERO;
   return out;
}

static uint8_t
fmul_states_nf_state(uint8_t a, uint8_t b, nir_scalar s0, nir_scalar s1)
{
   if ((a | b) & NF_NAN)
      return NF_ALL;

   if (nir_scalar_equal(s0, s1))
      return ((a & NF_INF) ? NF_POS_INF : 0) | NF_ZERO;

   if (((a & NF_INF) && (b & NF_ZERO)) || ((b & NF_INF) && (a & NF_ZERO)))
      return NF_ALL;

   if (!((a | b) & NF_INF))
      return (!(a & NF_NEG) && !(b & NF_NEG)) ? NF_ZERO : NF_FINITE;

   if (!(a & NF_NEG) && !(b & NF_NEG))
      return NF_POS_INF | NF_ZERO;

   if (b == 0)
      return a | NF_ZERO;
   if (a == 0)
      return b | NF_ZERO;

   double c;
   if (scalar_const_float(s1, &c) && !isinf(c) && c < 0.0)
      return fneg_nf_state(a) | NF_ZERO;
   if (scalar_const_float(s0, &c) && !isinf(c) && c < 0.0)
      return fneg_nf_state(b) | NF_ZERO;

   return NF_INF | NF_FINITE;
}

static uint8_t
fmul_nf_state(const nir_alu_instr *alu, unsigned src0, unsigned src1,
              unsigned comp, const struct nf_state *state)
{
   const uint8_t a = alu_src_nf_state(alu, src0, comp, state);
   const uint8_t b = alu_src_nf_state(alu, src1, comp, state);
   nir_scalar s0 = nir_scalar_resolved(alu->src[src0].src.ssa,
                                       alu->src[src0].swizzle[comp]);
   nir_scalar s1 = nir_scalar_resolved(alu->src[src1].src.ssa,
                                       alu->src[src1].swizzle[comp]);
   return fmul_states_nf_state(a, b, s0, s1);
}

static uint8_t
fdiv_nf_state(const nir_alu_instr *alu, unsigned comp,
              const struct nf_state *state)
{
   const uint8_t a = alu_src_nf_state(alu, 0, comp, state);
   const uint8_t b = alu_src_nf_state(alu, 1, comp, state);

   if (((a | b) & NF_NAN) || (b & NF_ZERO) || ((a & NF_INF) && (b & NF_INF)))
      return NF_ALL;

   double c = 0.0;
   const bool b_is_const = alu_src_const_float(alu, 1, comp, &c);
   if (b_is_const) {
      /* Reject subnormals and zeros that flush to 0.0 under FTZ. */
      if (isnan(c) || fabs(c) < float_min_normal(alu->def.bit_size))
         return NF_ALL;
   }

   uint8_t out;
   if (!(a & NF_INF)) {
      out = (!(a & NF_NEG) && !(b & NF_NEG)) ? NF_ZERO : NF_FINITE;
   } else if (b == 0) {
      out = a | NF_ZERO;
   } else if (b_is_const && !isinf(c) && c < 0.0) {
      out = fneg_nf_state(a) | NF_ZERO;
   } else {
      out = NF_INF | NF_FINITE;
   }

   /* Dividing by a small constant (|c| < 1.0) can overflow finite inputs to
    * +-Inf; conservatively propagate NF_INF (with NF_NEG to preserve the
    * NF_NEG_INF => NF_NEG invariant) so downstream q * 0.0 or q - q cannot
    * elide NaN sanitization. */
   if (b_is_const && fabs(c) < 1.0)
      out |= NF_INF | NF_NEG;

   return out;
}

struct nf_guard {
   nir_scalar var;
   uint8_t state;
   double min_abs;
};

struct nf_guard_set {
   nir_alu_instr *cmp;
   unsigned guarded_src;
   uint8_t cmp_srcs_state;
   struct nf_guard items[3];
   unsigned count;
};

/* Extract value-class refinements guaranteed in one arm of a bcsel whose
 * condition is a distinct-operand float comparison (e.g. manual clamps
 * x >= lo ? x : lo, guarded divides/rsqrt/log2 w >= eps ? p / w : 0.0, or
 * abs(w) > eps ? p / w : 0.0). Self-compares (fneu/feq(x, x)) are handled
 * separately and require nir_fp_preserve_nan to already be set. */
static bool
extract_bcsel_cmp_guard(const nir_alu_instr *bcsel, unsigned comp,
                        const struct nf_state *state,
                        struct nf_guard_set *out)
{
   nir_scalar cond =
      nir_scalar_resolved(bcsel->src[0].src.ssa, bcsel->src[0].swizzle[comp]);
   bool inverted = false;
   if (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
      cond = nir_scalar_chase_alu_src(cond, 0);
      inverted = true;
   }
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_alu_instr *cmp = nir_scalar_as_alu(cond);
   nir_op ord_op;
   unsigned guarded_src;
   switch (cmp->op) {
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneo:
      ord_op = cmp->op;
      guarded_src = 1;
      break;
   case nir_op_fltu:
      ord_op = nir_op_fge;
      guarded_src = 2;
      break;
   case nir_op_fgeu:
      ord_op = nir_op_flt;
      guarded_src = 2;
      break;
   case nir_op_fneu:
      ord_op = nir_op_feq;
      guarded_src = 2;
      break;
   case nir_op_fequ:
      ord_op = nir_op_fneo;
      guarded_src = 2;
      break;
   default:
      return false;
   }
   if (inverted)
      guarded_src = (guarded_src == 1) ? 2 : 1;

   nir_scalar cmp0 = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar cmp1 = nir_scalar_chase_alu_src(cond, 1);
   if (nir_scalar_equal(cmp0, cmp1))
      return false;

   const unsigned bs = cmp0.def->bit_size;
   if (bs != 16 && bs != 32 && bs != 64)
      return false;

   double c0 = 0.0, c1 = 0.0;
   const bool c0_ok = scalar_const_float(cmp0, &c0);
   const bool c1_ok = scalar_const_float(cmp1, &c1);
   if ((c0_ok && isnan(c0)) || (c1_ok && isnan(c1)))
      return false;

   const double min_norm = float_min_normal(bs);
   const uint8_t s0 = def_nf_state(state, cmp0.def)[cmp0.comp];
   const uint8_t s1 = def_nf_state(state, cmp1.def)[cmp1.comp];
   struct nf_guard g0 = {.var = cmp0, .state = s0 & ~NF_NAN, .min_abs = 0.0};
   struct nf_guard g1 = {.var = cmp1, .state = s1 & ~NF_NAN, .min_abs = 0.0};

   switch (ord_op) {
   case nir_op_fge:
      if (!(s1 & NF_NEG_INF))
         g0.state &= ~NF_NEG_INF;
      if (c1_ok && !isinf(c1)) {
         g0.state &= ~NF_NEG_INF;
         if (c1 >= 0.0)
            g0.state &= ~NF_NEG;
         if (c1 >= min_norm) {
            g0.state &= ~NF_ZERO;
            g0.min_abs = c1;
         }
      } else if (!c1_ok && !(s1 & (NF_NAN | NF_NEG_INF | NF_NEG))) {
         g0.state &= ~NF_NEG;
         if (!(s1 & NF_ZERO))
            g0.state &= ~NF_ZERO;
      }

      if (!(s0 & NF_POS_INF))
         g1.state &= ~NF_POS_INF;
      if (c0_ok && !isinf(c0)) {
         g1.state &= ~NF_POS_INF;
         if (c0 <= -min_norm) {
            g1.state &= ~NF_ZERO;
            g1.min_abs = -c0;
         }
      }
      break;

   case nir_op_flt:
      g0.state &= ~NF_POS_INF;
      if (c1_ok && !isinf(c1) && c1 <= -min_norm) {
         g0.state &= ~NF_ZERO;
         g0.min_abs = -c1;
      }

      g1.state &= ~NF_NEG_INF;
      if (c0_ok && !isinf(c0)) {
         if (c0 >= 0.0)
            g1.state &= ~NF_NEG;
         if (c0 >= min_norm) {
            g1.state &= ~NF_ZERO;
            g1.min_abs = c0;
         }
      } else if (!c0_ok && !(s0 & (NF_NAN | NF_NEG_INF | NF_NEG))) {
         g1.state &= ~NF_NEG;
         if (!(s0 & NF_ZERO))
            g1.state &= ~NF_ZERO;
      }
      break;

   case nir_op_feq: {
      const uint8_t both = (s0 & s1) & ~NF_NAN;
      g0.state = both;
      g1.state = both;
      if (c1_ok && !isinf(c1)) {
         g0.state = float_nf_state(c1, bs);
         g0.min_abs = fabs(c1);
      }
      if (c0_ok && !isinf(c0)) {
         g1.state = float_nf_state(c0, bs);
         g1.min_abs = fabs(c0);
      }
      break;
   }

   case nir_op_fneo:
      break;

   default:
      UNREACHABLE("unexpected ordered float comparison");
   }

   out->cmp = cmp;
   out->guarded_src = guarded_src;
   out->cmp_srcs_state = s0 | s1;
   out->items[0] = g0;
   out->items[1] = g1;
   out->count = 2;

   /* Also refine w when guarding fabs(w) >= eps or eps < fabs(w). */
   if (ord_op == nir_op_fge && nir_scalar_is_alu(cmp0) &&
       nir_scalar_alu_op(cmp0) == nir_op_fabs) {
      nir_scalar w = nir_scalar_chase_alu_src(cmp0, 0);
      uint8_t sw = def_nf_state(state, w.def)[w.comp] & ~NF_NAN;
      double w_min_abs = 0.0;
      if (c1_ok && !isinf(c1) && c1 >= min_norm) {
         sw &= ~NF_ZERO;
         w_min_abs = c1;
      } else if (!c1_ok && !(s1 & (NF_NAN | NF_NEG_INF | NF_NEG | NF_ZERO))) {
         sw &= ~NF_ZERO;
      }
      out->items[out->count++] =
         (struct nf_guard){.var = w, .state = sw, .min_abs = w_min_abs};
   } else if (ord_op == nir_op_flt && nir_scalar_is_alu(cmp1) &&
              nir_scalar_alu_op(cmp1) == nir_op_fabs) {
      nir_scalar w = nir_scalar_chase_alu_src(cmp1, 0);
      uint8_t sw = def_nf_state(state, w.def)[w.comp] & ~NF_NAN;
      double w_min_abs = 0.0;
      if (c0_ok && !isinf(c0) && c0 >= min_norm) {
         sw &= ~NF_ZERO;
         w_min_abs = c0;
      } else if (!c0_ok && !(s0 & (NF_NAN | NF_NEG_INF | NF_NEG | NF_ZERO))) {
         sw &= ~NF_ZERO;
      }
      out->items[out->count++] =
         (struct nf_guard){.var = w, .state = sw, .min_abs = w_min_abs};
   }

   return true;
}

static uint8_t
eval_guarded_scalar(nir_scalar s, const struct nf_state *state,
                    const struct nf_guard_set *guards, unsigned depth,
                    double *min_abs_out)
{
   for (unsigned i = 0; i < guards->count; i++) {
      if (nir_scalar_equal(s, guards->items[i].var)) {
         if (min_abs_out)
            *min_abs_out = guards->items[i].min_abs;
         return guards->items[i].state;
      }
   }

   if (depth == 0 || !nir_scalar_is_alu(s))
      return def_nf_state(state, s.def)[s.comp];

   const nir_alu_instr *alu = nir_scalar_as_alu(s);
   switch (alu->op) {
   case nir_op_fneg:
      return fneg_nf_state(eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0),
                                               state, guards, depth - 1,
                                               min_abs_out));

   case nir_op_fabs: {
      const uint8_t a = eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0),
                                            state, guards, depth - 1,
                                            min_abs_out);
      return (a & (NF_NAN | NF_ZERO)) | ((a & NF_INF) ? NF_POS_INF : 0);
   }

   case nir_op_fsqrt: {
      const uint8_t a = eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0),
                                            state, guards, depth - 1, NULL);
      if (a & (NF_NAN | NF_NEG | NF_NEG_INF))
         return NF_ALL;
      return a & (NF_POS_INF | NF_ZERO);
   }

   case nir_op_frsq: {
      const uint8_t a = eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0),
                                            state, guards, depth - 1, NULL);
      if (a & (NF_NAN | NF_NEG | NF_NEG_INF | NF_ZERO))
         return NF_ALL;
      return NF_ZERO;
   }

   case nir_op_frcp: {
      const uint8_t a = eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0),
                                            state, guards, depth - 1, NULL);
      if (a & (NF_NAN | NF_ZERO))
         return NF_ALL;
      return (a & NF_NEG) ? NF_FINITE : NF_ZERO;
   }

   case nir_op_flog2: {
      const uint8_t a = eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0),
                                            state, guards, depth - 1, NULL);
      if (a & (NF_NAN | NF_NEG | NF_NEG_INF | NF_ZERO))
         return NF_ALL;
      return (a & NF_POS_INF) | NF_FINITE;
   }

   case nir_op_fdiv: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      const uint8_t a = eval_guarded_scalar(s0, state, guards, depth - 1, NULL);
      double b_min_abs = 0.0;
      const uint8_t b =
         eval_guarded_scalar(s1, state, guards, depth - 1, &b_min_abs);
      if (((a | b) & NF_NAN) || (b & NF_ZERO) || ((a & NF_INF) && (b & NF_INF)))
         return NF_ALL;

      double c = 0.0;
      const bool b_is_const = scalar_const_float(s1, &c);
      if (b_is_const) {
         if (isnan(c) || fabs(c) < float_min_normal(alu->def.bit_size))
            return NF_ALL;
         b_min_abs = fabs(c);
      }

      uint8_t out;
      if (!(a & NF_INF)) {
         out = (!(a & NF_NEG) && !(b & NF_NEG)) ? NF_ZERO : NF_FINITE;
      } else if (b == 0) {
         out = a | NF_ZERO;
      } else if (b_is_const && !isinf(c) && c < 0.0) {
         out = fneg_nf_state(a) | NF_ZERO;
      } else {
         out = NF_INF | NF_FINITE;
      }

      /* Guarded or small constant divisors with magnitude < 1.0 can overflow
       * finite numerators to +-Inf. */
      if (b_min_abs < 1.0)
         out |= NF_INF | NF_NEG;
      return out;
   }

   case nir_op_fadd:
      return fadd_nf_state(
         eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0), state, guards,
                             depth - 1, NULL),
         eval_guarded_scalar(nir_scalar_chase_alu_src(s, 1), state, guards,
                             depth - 1, NULL));

   case nir_op_fsub:
      return fadd_nf_state(
         eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0), state, guards,
                             depth - 1, NULL),
         fneg_nf_state(eval_guarded_scalar(nir_scalar_chase_alu_src(s, 1),
                                           state, guards, depth - 1, NULL)));

   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return fmul_states_nf_state(
         eval_guarded_scalar(s0, state, guards, depth - 1, NULL),
         eval_guarded_scalar(s1, state, guards, depth - 1, NULL), s0, s1);
   }

   case nir_op_ffma: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      const uint8_t prod = fmul_states_nf_state(
         eval_guarded_scalar(s0, state, guards, depth - 1, NULL),
         eval_guarded_scalar(s1, state, guards, depth - 1, NULL), s0, s1);
      return fadd_nf_state(
         prod, eval_guarded_scalar(s2, state, guards, depth - 1, NULL));
   }

   case nir_op_fmax:
   case nir_op_fmax_agx:
      return fmax_nf_state(
         eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0), state, guards,
                             depth - 1, NULL),
         eval_guarded_scalar(nir_scalar_chase_alu_src(s, 1), state, guards,
                             depth - 1, NULL));

   case nir_op_fmin:
   case nir_op_fmin_agx:
      return fmin_nf_state(
         eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0), state, guards,
                             depth - 1, NULL),
         eval_guarded_scalar(nir_scalar_chase_alu_src(s, 1), state, guards,
                             depth - 1, NULL));

   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32:
   case nir_op_f2f64: {
      uint8_t a = eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0), state,
                                      guards, depth - 1, NULL);
      if (alu->def.bit_size < alu->src[0].src.ssa->bit_size) {
         a |= NF_ZERO;
         if (alu->op != nir_op_f2f16_rtz) {
            a |= NF_POS_INF;
            if (a & NF_NEG)
               a |= NF_NEG_INF;
         }
      }
      return a;
   }

   case nir_op_ffract: {
      const uint8_t a = eval_guarded_scalar(nir_scalar_chase_alu_src(s, 0),
                                            state, guards, depth - 1, NULL);
      return (a & NF_NONFINITE) ? NF_ALL : NF_ZERO;
   }

   default:
      return def_nf_state(state, s.def)[s.comp];
   }
}

static bool
fdot_same_sources(const nir_alu_instr *alu)
{
   const unsigned size = nir_op_infos[alu->op].input_sizes[0];
   for (unsigned c = 0; c < size; c++) {
      nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa,
                                          alu->src[0].swizzle[c]);
      nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa,
                                          alu->src[1].swizzle[c]);
      if (!nir_scalar_equal(s0, s1))
         return false;
   }
   return size > 0;
}

static uint8_t
alu_nf_state(const nir_alu_instr *alu, unsigned comp,
             const struct nf_state *state)
{
   if (nir_op_is_vec(alu->op))
      return src_nf_state(&alu->src[comp].src, alu->src[comp].swizzle[0], state);

   switch (alu->op) {
   /* Always produces a non-negative finite float (on AGX, fsat(NaN) == 0.0 and
    * fsat(+-Inf) == 0.0 / 1.0). */
   case nir_op_fsat:
   case nir_op_u2f32:
   case nir_op_u2f64:
   case nir_op_b2f16:
   case nir_op_b2f32:
   case nir_op_b2f64:
      return NF_ZERO;

   case nir_op_u2f16:
      return alu->src[0].src.ssa->bit_size <= 8 ? NF_ZERO
                                                : (NF_ZERO | NF_POS_INF);

   case nir_op_i2f16:
      return alu->src[0].src.ssa->bit_size <= 16 ? NF_FINITE
                                                 : (NF_FINITE | NF_INF);

   /* Finite signed conversions and integer / boolean results. */
   case nir_op_i2f32:
   case nir_op_i2f64:
   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i64:
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u64:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
      return NF_FINITE;

   /* Soft-fault buffer bounds wrappers return src[0] when in bounds and 0
    * (+0.0f) when out of bounds, preserving UBO finiteness without hiding
    * possible NaNs from SSBO loads. */
   case nir_op_bounds_agx:
   case nir_op_bounds_lt_agx:
      return alu_src_nf_state(alu, 0, comp, state) | NF_ZERO;

   case nir_op_fdiv:
      return fdiv_nf_state(alu, comp, state);

   case nir_op_frcp: {
      const uint8_t s = alu_src_nf_state(alu, 0, comp, state);
      if (s & (NF_NAN | NF_ZERO))
         return NF_ALL;
      return (s & NF_NEG) ? NF_FINITE : NF_ZERO;
   }

   case nir_op_frsq: {
      const uint8_t s = alu_src_nf_state(alu, 0, comp, state);
      if (s & (NF_NAN | NF_NEG | NF_NEG_INF | NF_ZERO))
         return NF_ALL;
      return NF_ZERO;
   }

   case nir_op_fsqrt: {
      const uint8_t s = alu_src_nf_state(alu, 0, comp, state);
      if (s & (NF_NAN | NF_NEG | NF_NEG_INF))
         return NF_ALL;
      return s & (NF_POS_INF | NF_ZERO);
   }

   case nir_op_flog2: {
      const uint8_t s = alu_src_nf_state(alu, 0, comp, state);
      if (s & (NF_NAN | NF_NEG | NF_NEG_INF | NF_ZERO))
         return NF_ALL;
      return (s & NF_POS_INF) | NF_FINITE;
   }

   case nir_op_fexp2:
      return (alu_src_nf_state(alu, 0, comp, state) & NF_NAN)
                ? NF_ALL
                : (NF_POS_INF | NF_ZERO);

   case nir_op_fpow: {
      const uint8_t a = alu_src_nf_state(alu, 0, comp, state);
      const uint8_t b = alu_src_nf_state(alu, 1, comp, state);
      return (a == 0 && !(b & NF_NONFINITE)) ? (NF_POS_INF | NF_ZERO) : NF_ALL;
   }

   case nir_op_fsin:
   case nir_op_fcos:
      return (alu_src_nf_state(alu, 0, comp, state) & NF_NONFINITE) ? NF_ALL
                                                                    : NF_FINITE;

   case nir_op_fmod:
   case nir_op_frem:
      return NF_ALL;

   case nir_op_fmax:
   case nir_op_fmax_agx:
      return fmax_nf_state(alu_src_nf_state(alu, 0, comp, state),
                           alu_src_nf_state(alu, 1, comp, state));

   case nir_op_fmin:
   case nir_op_fmin_agx:
      return fmin_nf_state(alu_src_nf_state(alu, 0, comp, state),
                           alu_src_nf_state(alu, 1, comp, state));

   case nir_op_fclamp_pos:
      return fmax_nf_state(alu_src_nf_state(alu, 0, comp, state), NF_ZERO);

   case nir_op_fabs: {
      const uint8_t s = alu_src_nf_state(alu, 0, comp, state);
      return (s & (NF_NAN | NF_ZERO)) | ((s & NF_INF) ? NF_POS_INF : 0);
   }

   case nir_op_fneg:
      return fneg_nf_state(alu_src_nf_state(alu, 0, comp, state));

   /* Selects propagate only from their value operands, not the condition.
    * Also recognize NaN-preserving bcsel(fneu(x, x), fallback, x) and
    * bcsel(feq(x, x), x, fallback) sanitizers, as well as distinct-operand
    * float-comparison guards (manual clamps and guarded div/sqrt/rsq/log2). */
   case nir_op_bcsel: {
      nir_scalar cond =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[comp]);
      if (nir_scalar_is_alu(cond)) {
         const nir_alu_instr *cmp = nir_scalar_as_alu(cond);
         if (nir_alu_instr_is_nan_preserve(cmp) &&
             (cmp->op == nir_op_fneu || cmp->op == nir_op_feq)) {
            nir_scalar cmp0 = nir_scalar_chase_alu_src(cond, 0);
            nir_scalar cmp1 = nir_scalar_chase_alu_src(cond, 1);
            if (nir_scalar_equal(cmp0, cmp1)) {
               const uint8_t ts = alu_src_nf_state(alu, 1, comp, state);
               const uint8_t fs = alu_src_nf_state(alu, 2, comp, state);
               if (cmp->op == nir_op_fneu) {
                  nir_scalar fval = nir_scalar_resolved(
                     alu->src[2].src.ssa, alu->src[2].swizzle[comp]);
                  if (nir_scalar_equal(fval, cmp0))
                     return ts | (fs & ~NF_NAN);
               } else {
                  nir_scalar tval = nir_scalar_resolved(
                     alu->src[1].src.ssa, alu->src[1].swizzle[comp]);
                  if (nir_scalar_equal(tval, cmp0))
                     return (ts & ~NF_NAN) | fs;
               }
            }
         }
      }

      struct nf_guard_set guards;
      if (extract_bcsel_cmp_guard(alu, comp, state, &guards)) {
         const unsigned other_src = guards.guarded_src == 1 ? 2 : 1;
         nir_scalar arm = nir_scalar_resolved(
            alu->src[guards.guarded_src].src.ssa,
            alu->src[guards.guarded_src].swizzle[comp]);
         const uint8_t ref = eval_guarded_scalar(arm, state, &guards, 4, NULL);
         return ref | alu_src_nf_state(alu, other_src, comp, state);
      }

      return alu_srcs_nf_union(alu, comp, state, 1);
   }

   case nir_op_fcsel:
   case nir_op_fcsel_gt:
   case nir_op_fcsel_ge:
      return alu_srcs_nf_union(alu, comp, state, 1);

   case nir_op_mov:
      return alu_src_nf_state(alu, 0, comp, state);

   /* Rounding preserves exact non-finite kinds and sign, but can round small
    * normal magnitudes down to zero. */
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
      return alu_src_nf_state(alu, 0, comp, state) | NF_ZERO;

   /* Widening conversions preserve exact value classes. Narrowing conversions
    * can flush small normal magnitudes to subnormal/zero, and (except RTZ,
    * which clamps finite overflow to +-MAX_FINITE) can overflow finite values
    * to +-Inf (e.g. fp32 > 65504.0f -> fp16 +Inf). */
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32:
   case nir_op_f2f64: {
      uint8_t s = alu_src_nf_state(alu, 0, comp, state);
      if (alu->def.bit_size < alu->src[0].src.ssa->bit_size) {
         s |= NF_ZERO;
         if (alu->op != nir_op_f2f16_rtz) {
            s |= NF_POS_INF;
            if (s & NF_NEG)
               s |= NF_NEG_INF;
         }
      }
      return s;
   }

   case nir_op_fadd:
      return fadd_nf_state(alu_src_nf_state(alu, 0, comp, state),
                           alu_src_nf_state(alu, 1, comp, state));

   case nir_op_fsub:
      return fadd_nf_state(alu_src_nf_state(alu, 0, comp, state),
                           fneg_nf_state(alu_src_nf_state(alu, 1, comp, state)));

   case nir_op_fmul:
      return fmul_nf_state(alu, 0, 1, comp, state);

   case nir_op_ffma:
      return fadd_nf_state(fmul_nf_state(alu, 0, 1, comp, state),
                           alu_src_nf_state(alu, 2, comp, state));

   case nir_op_ffract:
      return (alu_src_nf_state(alu, 0, comp, state) & NF_NONFINITE) ? NF_ALL
                                                                    : NF_ZERO;

   case nir_op_fsign:
   case nir_op_flrp:
      return (alu_srcs_nf_union(alu, comp, state, 0) & NF_NONFINITE) ? NF_ALL
                                                                     : NF_FINITE;

   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4:
   case nir_op_fdot5:
   case nir_op_fdot8:
   case nir_op_fdot16:
   case nir_op_fdot2_replicated:
   case nir_op_fdot3_replicated:
   case nir_op_fdot4_replicated:
      if (alu_srcs_nf_union(alu, comp, state, 0) & NF_NONFINITE)
         return NF_ALL;
      return fdot_same_sources(alu) ? NF_ZERO : NF_FINITE;

   default:
      /* Bitcasts, unpacks, and other integer-to-bit ops may produce arbitrary
       * bit patterns including NaN if reinterpreted as float. */
      return NF_ALL;
   }
}

static uint8_t
intrinsic_nf_state(const nir_intrinsic_instr *intr, unsigned comp,
                   const struct nf_state *state)
{
   switch (intr->intrinsic) {
   /* Standard rasterizer inputs, UBO/constant/preamble loads, and system
    * values used for normal UV computation. */
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_input_vertex:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_per_primitive_input:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_model:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_frag_coord_z:
   case nir_intrinsic_load_frag_coord_w:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_from_id:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_pixel_coord:
   case nir_intrinsic_load_tess_coord:
   case nir_intrinsic_load_tess_coord_xy:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
   case nir_intrinsic_load_uniform:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_constant:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_constant_bounded:
   case nir_intrinsic_load_kernel_input:
   case nir_intrinsic_load_sysval_agx:
   case nir_intrinsic_load_root_agx:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_base_global_invocation_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_base_workgroup_id:
   case nir_intrinsic_load_workgroup_size:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_draw_id:
   case nir_intrinsic_load_view_index:
   case nir_intrinsic_load_primitive_id:
      return NF_FINITE;

   /* Derivatives and reductions can turn +-Inf into NaN (Inf - Inf). */
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      return (src_nf_state(&intr->src[0], comp, state) & NF_NONFINITE)
                ? NF_ALL
                : NF_FINITE;

   /* Pure lane moves preserve exact non-finite kinds from src[0]. */
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
      return src_nf_state(&intr->src[0], comp, state);

   default:
      /* SSBO, global, shared, scratch, image, and local-pixel loads may
       * contain arbitrary floats including NaN. */
      return NF_ALL;
   }
}

static uint8_t
instr_nf_state(const nir_instr *instr, unsigned comp,
               const struct nf_state *state)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
      return load_const_nf_state(nir_instr_as_load_const(instr), comp);
   case nir_instr_type_alu:
      return alu_nf_state(nir_instr_as_alu(instr), comp, state);
   case nir_instr_type_intrinsic:
      return intrinsic_nf_state(nir_instr_as_intrinsic(instr), comp, state);
   case nir_instr_type_tex:
      return NF_ALL;
   case nir_instr_type_phi: {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      uint8_t s = 0;
      nir_foreach_phi_src(src, phi)
         s |= src_nf_state(&src->src, comp, state);
      return s;
   }
   case nir_instr_type_undef:
      return NF_ALL;
   default:
      return NF_FINITE;
   }
}

/* Without nir_fp_preserve_nan the result of a clamp is undefined for a NaN
 * operand, and nir_opt_algebraic may drop it: fmax(fsqrt(x), 0.0) becomes
 * fsqrt(x). The analysis counts on the clamp to remove the NaN, so make it a
 * requirement, which takes no instruction, unlike checking the coordinate. */
static bool
preserve_clamped_nan(nir_alu_instr *alu, const struct nf_state *state)
{
   if (alu->op == nir_op_bcsel) {
      bool progress = false;
      for (unsigned c = 0; c < alu->def.num_components; c++) {
         struct nf_guard_set guards;
         if (!extract_bcsel_cmp_guard(alu, c, state, &guards))
            continue;

         const uint8_t raw =
            alu_src_nf_state(alu, guards.guarded_src, c, state);
         nir_scalar arm = nir_scalar_resolved(
            alu->src[guards.guarded_src].src.ssa,
            alu->src[guards.guarded_src].swizzle[c]);
         const uint8_t ref = eval_guarded_scalar(arm, state, &guards, 4, NULL);
         const uint8_t dropped = (raw & NF_NONFINITE) & ~(ref & NF_NONFINITE);
         if (!dropped)
            continue;

         unsigned need = 0;
         if (guards.cmp_srcs_state & NF_NAN)
            need |= nir_fp_preserve_nan;
         if (guards.cmp_srcs_state & NF_INF)
            need |= nir_fp_preserve_inf;
         need = nir_op_valid_fp_math_ctrl(guards.cmp->op, need);

         if (need & ~guards.cmp->fp_math_ctrl) {
            guards.cmp->fp_math_ctrl |= need;
            progress = true;
         }
      }
      return progress;
   }

   switch (alu->op) {
   case nir_op_fsat:
   case nir_op_fclamp_pos:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
      break;
   default:
      return false;
   }

   if (nir_alu_instr_is_nan_preserve(alu))
      return false;

   for (unsigned c = 0; c < alu->def.num_components; c++) {
      if (alu_srcs_nf_union(alu, c, state, 0) & NF_NAN) {
         alu->fp_math_ctrl |= nir_fp_preserve_nan;
         return true;
      }
   }

   return false;
}

static bool
tex_needs_coord_check(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_tg4:
   case nir_texop_lod:
   case nir_texop_tex_prefetch:
      break;
   default:
      return false;
   }

   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_BUF:
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      return false;
   default:
      return true;
   }
}

static unsigned
tex_spatial_coord_components(const nir_tex_instr *tex, int *coord_idx_out)
{
   if (!tex_needs_coord_check(tex))
      return 0;

   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return 0;

   const nir_def *coord = tex->src[coord_idx].src.ssa;
   if (coord->bit_size != 16 && coord->bit_size != 32)
      return 0;

   /* nir_texop_lod (OpImageQueryLod) never carries an array layer component in
    * nir_tex_src_coord; every coord component is spatial. */
   const bool has_array_coord = tex->is_array && tex->op != nir_texop_lod;
   unsigned spatial_comps = tex->coord_components - (has_array_coord ? 1 : 0);
   if (!spatial_comps || spatial_comps > coord->num_components)
      return 0;

   *coord_idx_out = coord_idx;
   return spatial_comps;
}

/* Maximum instruction-index span for sharing a sanitizer when the unsanitized
 * scalar also has non-texture uses (so both values remain live concurrently). */
#define SANITIZE_MAX_CLUSTER_SPAN 128u

struct tex_sanitize_entry {
   nir_tex_instr *tex;
   int coord_idx;
   uint32_t sanitize_mask;
   uint32_t first_use;
};

struct coord_use {
   nir_tex_instr *tex;
   nir_scalar scalar;
   uint32_t slot;
   uint32_t next_in_slot;
   nir_def *sanitized;
};

/* Returns true if every use of scalar component s is a sanitized spatial
 * texture coordinate component (directly or through mov/vec packing). Tracking
 * per component lets vector tex/SSBO loads whose spatial components are
 * tex-only (while sibling channels have ALU uses) hoist and deduplicate
 * without adding live registers across the cluster span. */
static bool
scalar_only_used_by_sanitized_tex(nir_scalar s,
                                  const uint32_t *tex_sanitize_mask,
                                  unsigned depth)
{
   if (depth > 4 || !s.def || s.comp >= s.def->num_components)
      return false;

   nir_foreach_use_including_if(src, s.def) {
      if (nir_src_is_if(src))
         return false;

      nir_instr *parent = nir_src_use_instr(src);
      if (parent->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(parent);
         unsigned src_idx = 0;
         while (src_idx < tex->num_srcs && &tex->src[src_idx].src != src)
            src_idx++;
         if (src_idx >= tex->num_srcs)
            return false;

         const unsigned used_comps = nir_tex_instr_src_size(tex, src_idx);
         if (used_comps > 0 && s.comp >= used_comps)
            continue;

         if (tex->src[src_idx].src_type != nir_tex_src_coord)
            return false;
         if (!(tex_sanitize_mask[tex->instr.index] & BITFIELD_BIT(s.comp)))
            return false;
         continue;
      }

      if (parent->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(parent);
         const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
         unsigned src_idx = 0;
         while (src_idx < num_inputs && &alu->src[src_idx].src != src)
            src_idx++;
         if (src_idx >= num_inputs)
            return false;

         if (!(nir_alu_instr_src_read_mask(alu, src_idx) &
               BITFIELD_BIT(s.comp)))
            continue;

         if (alu->op == nir_op_mov) {
            for (unsigned k = 0; k < alu->def.num_components; k++) {
               if (alu->src[0].swizzle[k] == s.comp &&
                   !scalar_only_used_by_sanitized_tex(
                      nir_get_scalar(&alu->def, k), tex_sanitize_mask,
                      depth + 1))
                  return false;
            }
            continue;
         }

         if (nir_op_is_vec(alu->op)) {
            if (src_idx >= alu->def.num_components ||
                !scalar_only_used_by_sanitized_tex(
                   nir_get_scalar(&alu->def, src_idx), tex_sanitize_mask,
                   depth + 1))
               return false;
            continue;
         }
      }

      return false;
   }

   return true;
}

static bool
blocks_are_direct_if_else_within_span(nir_block *lca, nir_block *b1,
                                      const nir_instr *i1, nir_block *b2,
                                      const nir_instr *i2,
                                      const uint32_t *block_first_idx)
{
   if (i1->block != b1 || i2->block != b2)
      return false;

   nir_cf_node *next = nir_cf_node_next(&lca->cf_node);
   if (!next || next->type != nir_cf_node_if)
      return false;

   nir_if *nif = nir_cf_node_as_if(next);
   nir_block *then_b = nir_if_first_then_block(nif);
   nir_block *else_b = nir_if_first_else_block(nif);

   if (!((b1 == then_b && b2 == else_b) || (b1 == else_b && b2 == then_b)))
      return false;

   const uint32_t first1 = block_first_idx[b1->index];
   const uint32_t first2 = block_first_idx[b2->index];
   assert(first1 != UINT32_MAX && i1->index >= first1);
   assert(first2 != UINT32_MAX && i2->index >= first2);

   return (i1->index - first1) <= SANITIZE_MAX_CLUSTER_SPAN &&
          (i2->index - first2) <= SANITIZE_MAX_CLUSTER_SPAN;
}

static nir_def *
emit_scalar_sanitizer(nir_builder *b, nir_cursor cursor, nir_scalar s)
{
   b->cursor = cursor;
   nir_def *c = nir_channel(b, s.def, s.comp);
   nir_def *zero = nir_imm_floatN_t(b, 0.0, s.def->bit_size);
   return nir_bcsel(b, nir_fisnan(b, c), zero, c);
}

static void
sanitize_tex_local(nir_builder *b, nir_tex_instr *tex, int coord_idx,
                   uint32_t sanitize_mask)
{
   nir_def *coord = tex->src[coord_idx].src.ssa;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *zero = nir_imm_floatN_t(b, 0.0, coord->bit_size);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < coord->num_components; i++) {
      nir_def *c = nir_channel(b, coord, i);
      if (sanitize_mask & BITFIELD_BIT(i))
         c = nir_bcsel(b, nir_fisnan(b, c), zero, c);
      comps[i] = c;
   }

   nir_def *new_coord = nir_vec(b, comps, coord->num_components);
   nir_src_rewrite(&tex->src[coord_idx].src, new_coord);
}

static bool
lower_impl(nir_function_impl *impl)
{
   nir_index_ssa_defs(impl);

   bool has_candidate_tex = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex &&
             tex_needs_coord_check(nir_instr_as_tex(instr))) {
            has_candidate_tex = true;
            break;
         }
      }
      if (has_candidate_tex)
         break;
   }

   if (!has_candidate_tex)
      return nir_no_progress(impl);

   struct nf_state state = {
      .first = malloc(impl->ssa_alloc * sizeof(*state.first)),
   };
   unsigned num_comps = 0;
   if (state.first) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (def) {
               state.first[def->index] = num_comps;
               num_comps += def->num_components;
            }
         }
      }
      state.comp = calloc(num_comps, sizeof(*state.comp));
   }
   if (!state.comp) {
      free(state.first);
      nir_builder b = nir_builder_create(impl);
      bool progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            int coord_idx = -1;
            unsigned spatial_comps =
               tex_spatial_coord_components(tex, &coord_idx);
            if (!spatial_comps)
               continue;
            sanitize_tex_local(&b, tex, coord_idx,
                               BITFIELD_MASK(spatial_comps));
            progress = true;
         }
      }
      return nir_progress(progress, impl, nir_metadata_control_flow);
   }

   /* States only gain bits, so this ends, loop phis included. */
   bool changed;
   do {
      changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;

            uint8_t *comps = def_nf_state(&state, def);
            for (unsigned c = 0; c < def->num_components; c++) {
               if (comps[c] == NF_ALL)
                  continue;

               const uint8_t next = comps[c] | instr_nf_state(instr, c, &state);
               changed |= next != comps[c];
               comps[c] = next;
            }
         }
      }
   } while (changed);

   struct util_dynarray tex_entries, uses, active_slots;
   util_dynarray_init(&tex_entries, NULL);
   util_dynarray_init(&uses, NULL);
   util_dynarray_init(&active_slots, NULL);

   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            progress |= preserve_clamped_nan(nir_instr_as_alu(instr), &state);
            continue;
         }

         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         int coord_idx = -1;
         unsigned spatial_comps =
            tex_spatial_coord_components(tex, &coord_idx);
         if (!spatial_comps)
            continue;

         nir_def *coord = tex->src[coord_idx].src.ssa;
         uint32_t sanitize_mask = 0;
         for (unsigned i = 0; i < spatial_comps; i++) {
            if (def_nf_state(&state, coord)[i] & NF_NAN)
               sanitize_mask |= BITFIELD_BIT(i);
         }

         if (!sanitize_mask)
            continue;

         struct tex_sanitize_entry entry = {
            .tex = tex,
            .coord_idx = coord_idx,
            .sanitize_mask = sanitize_mask,
            .first_use = util_dynarray_num_elements(&uses, struct coord_use),
         };
         util_dynarray_append(&tex_entries, entry);

         for (unsigned i = 0; i < spatial_comps; i++) {
            if (!(sanitize_mask & BITFIELD_BIT(i)))
               continue;
            nir_scalar s = nir_scalar_resolved(coord, i);
            struct coord_use u = {
               .tex = tex,
               .scalar = s,
               .slot = state.first[s.def->index] + s.comp,
               .next_in_slot = UINT32_MAX,
               .sanitized = NULL,
            };
            util_dynarray_append(&uses, u);
         }
      }
   }

   if (util_dynarray_num_elements(&tex_entries, struct tex_sanitize_entry) == 0)
      goto cleanup;

   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance_lca);
   unsigned num_instrs = nir_index_instrs(impl);

   uint32_t *tex_sanitize_mask = calloc(num_instrs, sizeof(*tex_sanitize_mask));
   uint32_t *block_first_idx =
      malloc(impl->num_blocks * sizeof(*block_first_idx));
   uint32_t *slot_head = malloc(num_comps * sizeof(*slot_head));
   uint32_t *slot_tail = malloc(num_comps * sizeof(*slot_tail));
   if (!tex_sanitize_mask || !block_first_idx || !slot_head || !slot_tail) {
      free(tex_sanitize_mask);
      free(block_first_idx);
      free(slot_head);
      free(slot_tail);

      /* Fall back to local per-tex sanitization so allocation failure never
       * silently drops the D3D NaN contract. */
      nir_builder b = nir_builder_create(impl);
      util_dynarray_foreach(&tex_entries, struct tex_sanitize_entry, entry) {
         sanitize_tex_local(&b, entry->tex, entry->coord_idx,
                            entry->sanitize_mask);
         progress = true;
      }
      goto cleanup;
   }

   nir_foreach_block(block, impl) {
      const nir_instr *first = nir_block_first_instr(block);
      block_first_idx[block->index] = first ? first->index : UINT32_MAX;
   }

   memset(slot_head, 0xff, num_comps * sizeof(*slot_head));
   memset(slot_tail, 0xff, num_comps * sizeof(*slot_tail));

   util_dynarray_foreach(&tex_entries, struct tex_sanitize_entry, entry) {
      tex_sanitize_mask[entry->tex->instr.index] = entry->sanitize_mask;
   }

   struct coord_use *use_arr = (struct coord_use *)uses.data;
   unsigned num_uses = util_dynarray_num_elements(&uses, struct coord_use);
   for (uint32_t idx = 0; idx < num_uses; idx++) {
      uint32_t slot = use_arr[idx].slot;
      if (slot_head[slot] == UINT32_MAX) {
         slot_head[slot] = idx;
         slot_tail[slot] = idx;
         util_dynarray_append(&active_slots, slot);
      } else {
         use_arr[slot_tail[slot]].next_in_slot = idx;
         slot_tail[slot] = idx;
      }
   }

   nir_builder b = nir_builder_create(impl);

   util_dynarray_foreach(&active_slots, uint32_t, slot_ptr) {
      uint32_t idx = slot_head[*slot_ptr];
      bool only_tex_checked = false;
      bool only_tex = false;

      while (idx != UINT32_MAX) {
         struct coord_use *u_first = &use_arr[idx];
         nir_block *first_block = u_first->tex->instr.block;

         if (!nir_block_is_reachable(first_block)) {
            u_first->sanitized = emit_scalar_sanitizer(
               &b, nir_before_instr(&u_first->tex->instr), u_first->scalar);
            idx = u_first->next_in_slot;
            continue;
         }

         if (!only_tex_checked && u_first->next_in_slot != UINT32_MAX) {
            only_tex = scalar_only_used_by_sanitized_tex(
               u_first->scalar, tex_sanitize_mask, 0);
            only_tex_checked = true;
         }

         uint32_t c_head = idx;
         uint32_t c_tail = idx;
         nir_block *cluster_lca = first_block;
         unsigned cluster_start_idx = u_first->tex->instr.index;

         uint32_t next_idx = u_first->next_in_slot;
         while (next_idx != UINT32_MAX) {
            struct coord_use *u_next = &use_arr[next_idx];
            nir_block *next_block = u_next->tex->instr.block;
            if (!nir_block_is_reachable(next_block))
               break;

            nir_block *cand_lca = nir_dominance_lca(cluster_lca, next_block);
            bool can_merge =
               only_tex ||
               (u_next->tex->instr.index >= cluster_start_idx &&
                u_next->tex->instr.index - cluster_start_idx <=
                   SANITIZE_MAX_CLUSTER_SPAN) ||
               blocks_are_direct_if_else_within_span(
                  cand_lca, first_block, &u_first->tex->instr, next_block,
                  &u_next->tex->instr, block_first_idx);

            if (!can_merge)
               break;

            cluster_lca = cand_lca;
            c_tail = next_idx;
            next_idx = u_next->next_in_slot;
         }

         nir_tex_instr *earliest_in_lca = NULL;
         for (uint32_t k = c_head;; k = use_arr[k].next_in_slot) {
            nir_tex_instr *t = use_arr[k].tex;
            if (t->instr.block == cluster_lca &&
                (!earliest_in_lca ||
                 t->instr.index < earliest_in_lca->instr.index)) {
               earliest_in_lca = t;
            }
            if (k == c_tail)
               break;
         }

         nir_cursor cursor = earliest_in_lca
                                ? nir_before_instr(&earliest_in_lca->instr)
                                : nir_after_block_before_jump(cluster_lca);
         nir_def *san = emit_scalar_sanitizer(&b, cursor, u_first->scalar);

         for (uint32_t k = c_head;; k = use_arr[k].next_in_slot) {
            use_arr[k].sanitized = san;
            if (k == c_tail)
               break;
         }

         idx = next_idx;
      }
   }

   util_dynarray_foreach(&tex_entries, struct tex_sanitize_entry, entry) {
      nir_tex_instr *tex = entry->tex;
      nir_def *coord = tex->src[entry->coord_idx].src.ssa;
      b.cursor = nir_before_instr(&tex->instr);

      uint32_t u_idx = entry->first_use;
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < coord->num_components; i++) {
         if (entry->sanitize_mask & BITFIELD_BIT(i)) {
            comps[i] = use_arr[u_idx++].sanitized;
         } else {
            nir_scalar s = nir_scalar_resolved(coord, i);
            comps[i] = nir_channel(&b, s.def, s.comp);
         }
      }

      nir_def *new_coord = nir_vec(&b, comps, coord->num_components);
      nir_src_rewrite(&tex->src[entry->coord_idx].src, new_coord);
      progress = true;
   }

   free(tex_sanitize_mask);
   free(block_first_idx);
   free(slot_head);
   free(slot_tail);

cleanup:
   util_dynarray_fini(&tex_entries);
   util_dynarray_fini(&uses);
   util_dynarray_fini(&active_slots);
   free(state.comp);
   free(state.first);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
hk_nir_lower_d3d_nan_texcoord(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      progress |= lower_impl(impl);
   }
   return progress;
}
