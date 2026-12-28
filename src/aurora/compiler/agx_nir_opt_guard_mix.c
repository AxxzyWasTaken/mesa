/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/u_dynarray.h"

/*
 * Guard expensive exclusive arms of fast-math linear blends mix(A, B, t):
 *
 *   r_j = mix(A_j, B_j, t)
 *
 * When the blend factor `t` is uniform across the subgroup or clamped to an
 * endpoint (e.g. fsat, smoothstep, fmax(..., 0.0), fmin(..., 1.0), bcsel with
 * 0.0/1.0), whole subgroups frequently evaluate at t == 0.0 (where B_j is
 * discarded) or t == 1.0 (where A_j is discarded). Examples include terrain
 * detail/RGSS super-sampling filters that blend a sharp single-tap txd with a
 * 4-tap or 8-tap explicit-LOD txl average via smoothstep(1.0, 2.0, grad).
 *
 * Under fast-math (no exact / preserve_signed_zero / preserve_inf / preserve_nan
 * on the blend arithmetic), grouping same-block channels that share `t` and
 * collecting disjoint closed single-block backward slices for A and B (pure
 * ALU, constants, explicit-LOD/grad texture ops without implicit derivatives,
 * preamble loads, and readonly reorderable loads) lets us wrap each profitable
 * arm in a runtime guard:
 *
 *   1. If arm A is guarded (t may be 1.0):
 *        if (t != 1.0) { Slice A; }
 *        a_phi_j = phi(A_j, 0.0);
 *      Replacing A_j with a_phi_j in the blend arithmetic is exact for t != 1.0
 *      (where a_phi_j == A_j) and evaluates to B_j when t == 1.0 (where
 *      a_phi_j == 0.0 cancels -a_phi_j and +a_phi_j in ffma(t, diff, A),
 *      a_phi_j*(1 - t) in weighted sums, and flrp(0.0, B, 1.0)).
 *
 *   2. If arm B is guarded (t may be 0.0):
 *        if (t != 0.0) { Slice B; blend_j(a_val_j, B_j, t); }
 *        res_j = phi(blend_j, a_val_j);
 *      When t == 0.0, Slice B and the blend are skipped and res_j == A_j.
 *      For NaN, fneu(NaN, 1.0) and fneu(NaN, 0.0) are both true so both arms
 *      and the original blend execute unchanged.
 */

#define AGX_GUARD_MIX_MAX_CHANNELS   16
#define AGX_GUARD_MIX_MAX_DIFF_DEPTH 6
#define AGX_GUARD_MIX_MAX_BLEND_OPS  12
#define AGX_GUARD_MIX_MAX_A_SRCS     3
#define AGX_GUARD_MIX_MAX_T_SRCS     3
#define AGX_GUARD_MIX_MAX_SLICE      256
#define AGX_GUARD_MIX_MAX_GROUPS     64

/* Per-instruction pass_flags within a single block */
#define FLAG_BLEND  (1u << 0)
#define FLAG_A_CAND (1u << 1)
#define FLAG_IN_A   (1u << 2)
#define FLAG_B_CAND (1u << 3)
#define FLAG_IN_B   (1u << 4)
#define FLAG_TRIED  (1u << 5)
#define FLAG_WORK_MASK                                                         \
   (FLAG_BLEND | FLAG_A_CAND | FLAG_IN_A | FLAG_B_CAND | FLAG_IN_B)

struct mix_channel {
   nir_alu_instr *root;
   nir_scalar a;
   nir_scalar t;

   nir_instr *blend_instrs[AGX_GUARD_MIX_MAX_BLEND_OPS];
   unsigned num_blend_instrs;

   nir_alu_src *a_alu_srcs[AGX_GUARD_MIX_MAX_A_SRCS];
   unsigned num_a_srcs;

   nir_src *t_srcs[AGX_GUARD_MIX_MAX_T_SRCS];
   unsigned num_t_srcs;
};

struct slice_cost {
   unsigned total_instrs;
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
def_has_single_instr_use(const nir_def *def, const nir_instr *user)
{
   if (!list_is_singular(&def->uses))
      return false;
   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   return !nir_src_is_if(use) && nir_src_use_instr(use) == user;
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

/* Match `1.0 - t` (i.e. `fadd(1.0, fneg(t))` in either operand order). */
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

static bool scalar_is_clamped_at_one(nir_scalar s, unsigned depth);

/* Heuristic: returns true when `s` is clamped to exact 0.0 over a region of
 * inputs (fsat, fmax(..., 0), bcsel(..., 0), smoothstep, 1 - clamped_at_1). */
static bool
scalar_is_clamped_at_zero(nir_scalar s, unsigned depth)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s) || !nir_scalar_is_alu(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;

   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_fsat:
      return true;
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_float_const(s0, 0.0) || scalar_is_float_const(s1, 0.0))
         return true;
      return scalar_is_clamped_at_zero(s0, depth - 1) &&
             scalar_is_clamped_at_zero(s1, depth - 1);
   }
   case nir_op_fmin:
   case nir_op_fmin_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_clamped_at_zero(s0, depth - 1) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_float(s1) > 0.0) ||
           scalar_is_clamped_at_zero(s1, depth - 1)))
         return true;
      if (scalar_is_clamped_at_zero(s1, depth - 1) &&
          ((nir_scalar_is_const(s0) && nir_scalar_as_float(s0) > 0.0) ||
           scalar_is_clamped_at_zero(s0, depth - 1)))
         return true;
      return false;
   }
   case nir_op_bcsel: {
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      return scalar_is_float_const(s1, 0.0) ||
             scalar_is_float_const(s2, 0.0) ||
             scalar_is_clamped_at_zero(s1, depth - 1) ||
             scalar_is_clamped_at_zero(s2, depth - 1);
   }
   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_clamped_at_zero(s0, depth - 1) ||
             scalar_is_clamped_at_zero(s1, depth - 1);
   }
   case nir_op_fadd: {
      nir_scalar inner;
      return match_one_minus(s, &inner) &&
             scalar_is_clamped_at_one(inner, depth - 1);
   }
   default:
      return false;
   }
}

/* Heuristic: returns true when `s` is clamped to exact 1.0 over a region of
 * inputs (fsat, fmin(..., 1), bcsel(..., 1), smoothstep, 1 - clamped_at_0). */
static bool
scalar_is_clamped_at_one(nir_scalar s, unsigned depth)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s) || !nir_scalar_is_alu(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;

   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_fsat:
      return true;
   case nir_op_fmin:
   case nir_op_fmin_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_float_const(s0, 1.0) || scalar_is_float_const(s1, 1.0))
         return true;
      return scalar_is_clamped_at_one(s0, depth - 1) &&
             scalar_is_clamped_at_one(s1, depth - 1);
   }
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_clamped_at_one(s0, depth - 1) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_float(s1) < 1.0) ||
           scalar_is_clamped_at_one(s1, depth - 1)))
         return true;
      if (scalar_is_clamped_at_one(s1, depth - 1) &&
          ((nir_scalar_is_const(s0) && nir_scalar_as_float(s0) < 1.0) ||
           scalar_is_clamped_at_one(s0, depth - 1)))
         return true;
      return false;
   }
   case nir_op_bcsel: {
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      return scalar_is_float_const(s1, 1.0) ||
             scalar_is_float_const(s2, 1.0) ||
             scalar_is_clamped_at_one(s1, depth - 1) ||
             scalar_is_clamped_at_one(s2, depth - 1);
   }
   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_clamped_at_one(s0, depth - 1) &&
             scalar_is_clamped_at_one(s1, depth - 1);
   }
   case nir_op_ffma: {
      /* Smoothstep polynomial factor: ffma(-2.0, u, 3.0) == 1.0 at u == 1.0. */
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      if (!scalar_is_float_const(s2, 3.0))
         return false;
      if (scalar_is_float_const(s0, -2.0))
         return scalar_is_clamped_at_one(s1, depth - 1);
      if (scalar_is_float_const(s1, -2.0))
         return scalar_is_clamped_at_one(s0, depth - 1);
      return false;
   }
   case nir_op_fadd: {
      /* Either `1.0 - u` (clamped at 0) or `3.0 + (-2.0 * u)` (smoothstep). */
      nir_scalar inner;
      if (match_one_minus(s, &inner) &&
          scalar_is_clamped_at_zero(inner, depth - 1))
         return true;
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
         if (!scalar_is_float_const(c, 3.0))
            continue;
         bool neg = false;
         if (nir_scalar_is_alu(other) &&
             nir_scalar_alu_op(other) == nir_op_fneg) {
            neg = true;
            other = nir_scalar_chase_alu_src(other, 0);
         }
         if (nir_scalar_is_alu(other) &&
             nir_scalar_alu_op(other) == nir_op_fmul) {
            nir_scalar m0 = nir_scalar_chase_alu_src(other, 0);
            nir_scalar m1 = nir_scalar_chase_alu_src(other, 1);
            double k = neg ? 2.0 : -2.0;
            if (scalar_is_float_const(m0, k) &&
                scalar_is_clamped_at_one(m1, depth - 1))
               return true;
            if (scalar_is_float_const(m1, k) &&
                scalar_is_clamped_at_one(m0, depth - 1))
               return true;
         }
      }
      return false;
   }
   default:
      return false;
   }
}

static bool
scalar_can_skip_endpoints(nir_scalar t, bool *can_skip_a, bool *can_skip_b)
{
   t = nir_scalar_chase_movs(t);
   if (nir_scalar_is_const(t))
      return false;

   if (!t.def->divergent) {
      *can_skip_a = true;
      *can_skip_b = true;
      return true;
   }

   *can_skip_a = scalar_is_clamped_at_one(t, 6);
   *can_skip_b = scalar_is_clamped_at_zero(t, 6);
   return *can_skip_a || *can_skip_b;
}

/* Check whether an enclosing nir_if already proves t != 0.0 or t != 1.0 so we
 * never nest redundant guards across fixpoint iterations or user branches. */
static void
enclosing_if_facts(nir_block *block, nir_scalar t, bool *proves_nonzero,
                   bool *proves_notone)
{
   *proves_nonzero = false;
   *proves_notone = false;

   t = nir_scalar_chase_movs(t);
   nir_cf_node *child = &block->cf_node;
   for (nir_cf_node *parent = child->parent; parent;
        child = parent, parent = parent->parent) {
      if (parent->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(parent);
      bool in_then = false;
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
         if (n == child) {
            in_then = true;
            break;
         }
      }

      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      while (nir_scalar_is_alu(cond) &&
             nir_scalar_alu_op(cond) == nir_op_inot) {
         in_then = !in_then;
         cond = nir_scalar_chase_alu_src(cond, 0);
      }

      if (!nir_scalar_is_alu(cond))
         continue;

      nir_op op = nir_scalar_alu_op(cond);
      if (op != nir_op_feq && op != nir_op_fneu && op != nir_op_flt &&
          op != nir_op_fge)
         continue;

      nir_scalar s0 = nir_scalar_chase_alu_src(cond, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(cond, 1);

      bool t_on_left;
      nir_scalar c;
      if (nir_scalar_equal(s0, t) && nir_scalar_is_const(s1)) {
         t_on_left = true;
         c = s1;
      } else if (nir_scalar_equal(s1, t) && nir_scalar_is_const(s0)) {
         t_on_left = false;
         c = s0;
      } else {
         continue;
      }

      if (c.def->bit_size != 16 && c.def->bit_size != 32)
         continue;
      double val = nir_scalar_as_float(c);
      if (isnan(val))
         continue;

      switch (op) {
      case nir_op_feq:
         if (in_then) {
            if (val != 0.0)
               *proves_nonzero = true;
            if (val != 1.0)
               *proves_notone = true;
         } else {
            if (val == 0.0)
               *proves_nonzero = true;
            if (val == 1.0)
               *proves_notone = true;
         }
         break;
      case nir_op_fneu:
         if (in_then) {
            if (val == 0.0)
               *proves_nonzero = true;
            if (val == 1.0)
               *proves_notone = true;
         } else {
            if (val != 0.0)
               *proves_nonzero = true;
            if (val != 1.0)
               *proves_notone = true;
         }
         break;
      case nir_op_flt:
         if (in_then) {
            if (t_on_left) {
               if (val <= 0.0)
                  *proves_nonzero = true;
               if (val <= 1.0)
                  *proves_notone = true;
            } else {
               if (val >= 0.0)
                  *proves_nonzero = true;
               if (val >= 1.0)
                  *proves_notone = true;
            }
         } else {
            if (t_on_left) {
               if (val > 0.0)
                  *proves_nonzero = true;
               if (val > 1.0)
                  *proves_notone = true;
            } else {
               if (val < 0.0)
                  *proves_nonzero = true;
               if (val < 1.0)
                  *proves_notone = true;
            }
         }
         break;
      case nir_op_fge:
         if (in_then) {
            if (t_on_left) {
               if (val > 0.0)
                  *proves_nonzero = true;
               if (val > 1.0)
                  *proves_notone = true;
            } else {
               if (val < 0.0)
                  *proves_nonzero = true;
               if (val < 1.0)
                  *proves_notone = true;
            }
         } else {
            if (t_on_left) {
               if (val <= 0.0)
                  *proves_nonzero = true;
               if (val <= 1.0)
                  *proves_notone = true;
            } else {
               if (val >= 0.0)
                  *proves_nonzero = true;
               if (val >= 1.0)
                  *proves_notone = true;
            }
         }
         break;
      default:
         break;
      }
   }
}

static bool
ch_add_blend_instr(struct mix_channel *ch, nir_instr *instr)
{
   if (ch->num_blend_instrs >= AGX_GUARD_MIX_MAX_BLEND_OPS)
      return false;
   ch->blend_instrs[ch->num_blend_instrs++] = instr;
   return true;
}

static bool
ch_add_a_src(struct mix_channel *ch, nir_alu_src *asrc)
{
   if (ch->num_a_srcs >= AGX_GUARD_MIX_MAX_A_SRCS)
      return false;
   ch->a_alu_srcs[ch->num_a_srcs++] = asrc;
   return true;
}

static bool
ch_add_t_src(struct mix_channel *ch, nir_src *tsrc)
{
   if (ch->num_t_srcs >= AGX_GUARD_MIX_MAX_T_SRCS)
      return false;
   ch->t_srcs[ch->num_t_srcs++] = tsrc;
   return true;
}

/* Walk a single-use additive chain in `block` (fadd / ffma addend) terminating
 * at a single-use `fneg(a)`. Because `fneg(a)` is only ever added positively
 * along this chain, replacing `a` with 0.0 turns `diff` into `B` identically. */
static bool
match_diff_chain(nir_def *cur, const nir_instr *user, nir_block *block,
                 nir_scalar a, unsigned depth, struct mix_channel *ch)
{
   if (depth == 0 || !is_scalar_float_def(cur))
      return false;

   nir_instr *instr = nir_def_instr(cur);
   if (instr->block != block || instr->type != nir_instr_type_alu)
      return false;
   if (!def_has_single_instr_use(cur, user))
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (!alu_is_fast_math(alu))
      return false;

   if (alu->op == nir_op_fneg) {
      nir_scalar op0 =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      if (!nir_scalar_equal(op0, a))
         return false;
      return ch_add_blend_instr(ch, instr) && ch_add_a_src(ch, &alu->src[0]);
   }

   if (alu->op == nir_op_ffma) {
      if (alu->src[2].swizzle[0] != 0)
         return false;
      unsigned saved_ops = ch->num_blend_instrs;
      unsigned saved_a = ch->num_a_srcs;
      if (match_diff_chain(alu->src[2].src.ssa, instr, block, a, depth - 1,
                           ch) &&
          ch_add_blend_instr(ch, instr))
         return true;
      ch->num_blend_instrs = saved_ops;
      ch->num_a_srcs = saved_a;
      return false;
   }

   if (alu->op == nir_op_fadd) {
      for (int i = 1; i >= 0; --i) {
         if (alu->src[i].swizzle[0] != 0)
            continue;
         unsigned saved_ops = ch->num_blend_instrs;
         unsigned saved_a = ch->num_a_srcs;
         if (match_diff_chain(alu->src[i].src.ssa, instr, block, a, depth - 1,
                              ch) &&
             ch_add_blend_instr(ch, instr))
            return true;
         ch->num_blend_instrs = saved_ops;
         ch->num_a_srcs = saved_a;
      }
   }

   return false;
}

static bool
is_weighted_term_a_of_enclosing_mix(const nir_alu_instr *root,
                                    const nir_block *block)
{
   if (!list_is_singular(&root->def.uses))
      return false;
   nir_src *u = list_first_entry(&root->def.uses, nir_src, use_link);
   if (nir_src_is_if(u))
      return false;
   nir_instr *ui = nir_src_use_instr(u);
   if (ui->block != block || ui->type != nir_instr_type_alu)
      return false;
   nir_op uop = nir_instr_as_alu(ui)->op;
   return uop == nir_op_ffma || uop == nir_op_fadd;
}

/* Match `ffma(t, diff(B, -A), A)` or `fadd(fmul(t, diff(B, -A)), A)`. */
static bool
match_mix_diff_fma(nir_alu_instr *root, nir_block *block,
                   struct mix_channel *ch)
{
   if (root->op == nir_op_ffma) {
      nir_scalar a =
         nir_scalar_resolved(root->src[2].src.ssa, root->src[2].swizzle[0]);
      for (unsigned t_idx = 0; t_idx < 2; ++t_idx) {
         unsigned d_idx = 1 - t_idx;
         if (root->src[d_idx].swizzle[0] != 0)
            continue;
         nir_scalar t = nir_scalar_resolved(root->src[t_idx].src.ssa,
                                            root->src[t_idx].swizzle[0]);
         bool can_a = false, can_b = false;
         if (!scalar_can_skip_endpoints(t, &can_a, &can_b))
            continue;

         memset(ch, 0, sizeof(*ch));
         ch->root = root;
         ch->a = a;
         ch->t = t;
         if (match_diff_chain(root->src[d_idx].src.ssa, &root->instr, block, a,
                              AGX_GUARD_MIX_MAX_DIFF_DEPTH, ch)) {
            /* Do not hijack `ffma(-A, t, A)` when it is the `A*(1-t)` addend
             * of an enclosing `ffma(B, t, termA)` / `fadd(B*t, termA)`. */
            if (ch->num_blend_instrs == 1 &&
                is_weighted_term_a_of_enclosing_mix(root, block))
               continue;
            if (ch_add_blend_instr(ch, &root->instr) &&
                ch_add_a_src(ch, &root->src[2]) &&
                ch_add_t_src(ch, &root->src[t_idx].src))
               return true;
         }
      }
      return false;
   }

   if (root->op == nir_op_fadd) {
      for (unsigned p_idx = 0; p_idx < 2; ++p_idx) {
         unsigned a_idx = 1 - p_idx;
         if (root->src[p_idx].swizzle[0] != 0)
            continue;
         nir_def *pdef = root->src[p_idx].src.ssa;
         nir_instr *pinstr = nir_def_instr(pdef);
         if (pinstr->block != block || pinstr->type != nir_instr_type_alu ||
             !def_has_single_instr_use(pdef, &root->instr))
            continue;
         nir_alu_instr *prod = nir_instr_as_alu(pinstr);
         if (prod->op != nir_op_fmul || !alu_is_fast_math(prod) ||
             !is_scalar_float_def(&prod->def))
            continue;

         nir_scalar a = nir_scalar_resolved(root->src[a_idx].src.ssa,
                                            root->src[a_idx].swizzle[0]);
         for (unsigned t_idx = 0; t_idx < 2; ++t_idx) {
            unsigned d_idx = 1 - t_idx;
            if (prod->src[d_idx].swizzle[0] != 0)
               continue;
            nir_scalar t = nir_scalar_resolved(prod->src[t_idx].src.ssa,
                                               prod->src[t_idx].swizzle[0]);
            bool can_a = false, can_b = false;
            if (!scalar_can_skip_endpoints(t, &can_a, &can_b))
               continue;

            memset(ch, 0, sizeof(*ch));
            ch->root = root;
            ch->a = a;
            ch->t = t;
            if (match_diff_chain(prod->src[d_idx].src.ssa, pinstr, block, a,
                                 AGX_GUARD_MIX_MAX_DIFF_DEPTH, ch) &&
                ch_add_blend_instr(ch, pinstr) &&
                ch_add_blend_instr(ch, &root->instr) &&
                ch_add_a_src(ch, &root->src[a_idx]) &&
                ch_add_t_src(ch, &prod->src[t_idx].src))
               return true;
         }
      }
   }

   return false;
}

/* Match `termA = A * (1 - t)` or `termA = ffma(-A, t, A)` or `ffma(A, -t, A)`
 * inside `block` with single use in `user`, given expected blend factor `t`. */
static bool
match_weighted_term_a(nir_def *def, const nir_instr *user, nir_block *block,
                      nir_scalar expected_t, struct mix_channel *ch)
{
   if (!is_scalar_float_def(def))
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->block != block || instr->type != nir_instr_type_alu ||
       !def_has_single_instr_use(def, user))
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (!alu_is_fast_math(alu))
      return false;

   if (alu->op == nir_op_fmul) {
      for (unsigned omt_idx = 0; omt_idx < 2; ++omt_idx) {
         unsigned a_idx = 1 - omt_idx;
         nir_scalar omt = nir_scalar_resolved(alu->src[omt_idx].src.ssa,
                                              alu->src[omt_idx].swizzle[0]);
         nir_scalar inner_t;
         if (!match_one_minus(omt, &inner_t) ||
             !nir_scalar_equal(inner_t, expected_t))
            continue;
         ch->a = nir_scalar_resolved(alu->src[a_idx].src.ssa,
                                     alu->src[a_idx].swizzle[0]);
         return ch_add_blend_instr(ch, instr) &&
                ch_add_a_src(ch, &alu->src[a_idx]) &&
                ch_add_t_src(ch, &alu->src[omt_idx].src);
      }
      return false;
   }

   if (alu->op == nir_op_ffma) {
      nir_scalar a =
         nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar s_i =
            nir_scalar_resolved(alu->src[i].src.ssa, alu->src[i].swizzle[0]);
         nir_scalar s_j = nir_scalar_resolved(alu->src[1 - i].src.ssa,
                                              alu->src[1 - i].swizzle[0]);

         /* ffma(fneg(A), t, A) */
         if (nir_scalar_equal(s_i, expected_t) &&
             alu->src[1 - i].swizzle[0] == 0) {
            nir_def *neg_def = alu->src[1 - i].src.ssa;
            nir_instr *neg_instr = nir_def_instr(neg_def);
            if (neg_instr->block == block &&
                neg_instr->type == nir_instr_type_alu &&
                def_has_single_instr_use(neg_def, instr)) {
               nir_alu_instr *neg_alu = nir_instr_as_alu(neg_instr);
               if (neg_alu->op == nir_op_fneg && alu_is_fast_math(neg_alu)) {
                  nir_scalar na = nir_scalar_resolved(neg_alu->src[0].src.ssa,
                                                      neg_alu->src[0].swizzle[0]);
                  if (nir_scalar_equal(na, a)) {
                     ch->a = a;
                     return ch_add_blend_instr(ch, neg_instr) &&
                            ch_add_blend_instr(ch, instr) &&
                            ch_add_a_src(ch, &neg_alu->src[0]) &&
                            ch_add_a_src(ch, &alu->src[2]) &&
                            ch_add_t_src(ch, &alu->src[i].src);
                  }
               }
            }
         }

         /* ffma(A, fneg(t), A) */
         if (nir_scalar_equal(s_j, a) && scalar_is_fneg_of(s_i, expected_t)) {
            ch->a = a;
            return ch_add_blend_instr(ch, instr) &&
                   ch_add_a_src(ch, &alu->src[1 - i]) &&
                   ch_add_a_src(ch, &alu->src[2]) &&
                   ch_add_t_src(ch, &alu->src[i].src);
         }
      }
   }

   return false;
}

/* Match `B * t + A * (1 - t)` in ffma or fadd(fmul, ...) form. */
static bool
match_mix_weighted(nir_alu_instr *root, nir_block *block,
                   struct mix_channel *ch)
{
   if (root->op == nir_op_ffma) {
      /* Case 1: ffma(B, t, termA) */
      if (root->src[2].swizzle[0] == 0) {
         for (unsigned t_idx = 0; t_idx < 2; ++t_idx) {
            nir_scalar t = nir_scalar_resolved(root->src[t_idx].src.ssa,
                                               root->src[t_idx].swizzle[0]);
            bool can_a = false, can_b = false;
            if (!scalar_can_skip_endpoints(t, &can_a, &can_b))
               continue;

            memset(ch, 0, sizeof(*ch));
            ch->root = root;
            ch->t = t;
            if (match_weighted_term_a(root->src[2].src.ssa, &root->instr, block,
                                      t, ch) &&
                ch_add_blend_instr(ch, &root->instr) &&
                ch_add_t_src(ch, &root->src[t_idx].src))
               return true;
         }
      }

      /* Case 2: ffma(A, 1 - t, fmul(B, t)) */
      if (root->src[2].swizzle[0] == 0) {
         nir_def *pdef = root->src[2].src.ssa;
         nir_instr *pinstr = nir_def_instr(pdef);
         if (pinstr->block == block && pinstr->type == nir_instr_type_alu &&
             def_has_single_instr_use(pdef, &root->instr)) {
            nir_alu_instr *prod = nir_instr_as_alu(pinstr);
            if (prod->op == nir_op_fmul && alu_is_fast_math(prod) &&
                is_scalar_float_def(&prod->def)) {
               for (unsigned omt_idx = 0; omt_idx < 2; ++omt_idx) {
                  unsigned a_idx = 1 - omt_idx;
                  nir_scalar omt = nir_scalar_resolved(
                     root->src[omt_idx].src.ssa, root->src[omt_idx].swizzle[0]);
                  nir_scalar t;
                  if (!match_one_minus(omt, &t))
                     continue;
                  bool can_a = false, can_b = false;
                  if (!scalar_can_skip_endpoints(t, &can_a, &can_b))
                     continue;
                  for (unsigned pt = 0; pt < 2; ++pt) {
                     nir_scalar ps = nir_scalar_resolved(
                        prod->src[pt].src.ssa, prod->src[pt].swizzle[0]);
                     if (!nir_scalar_equal(ps, t))
                        continue;
                     memset(ch, 0, sizeof(*ch));
                     ch->root = root;
                     ch->a = nir_scalar_resolved(root->src[a_idx].src.ssa,
                                                 root->src[a_idx].swizzle[0]);
                     ch->t = t;
                     if (ch_add_blend_instr(ch, pinstr) &&
                         ch_add_blend_instr(ch, &root->instr) &&
                         ch_add_a_src(ch, &root->src[a_idx]) &&
                         ch_add_t_src(ch, &root->src[omt_idx].src) &&
                         ch_add_t_src(ch, &prod->src[pt].src))
                        return true;
                  }
               }
            }
         }
      }
      return false;
   }

   if (root->op == nir_op_fadd) {
      for (unsigned bt_idx = 0; bt_idx < 2; ++bt_idx) {
         unsigned ta_idx = 1 - bt_idx;
         if (root->src[bt_idx].swizzle[0] != 0 ||
             root->src[ta_idx].swizzle[0] != 0)
            continue;
         nir_def *pdef = root->src[bt_idx].src.ssa;
         nir_instr *pinstr = nir_def_instr(pdef);
         if (pinstr->block != block || pinstr->type != nir_instr_type_alu ||
             !def_has_single_instr_use(pdef, &root->instr))
            continue;
         nir_alu_instr *prod = nir_instr_as_alu(pinstr);
         if (prod->op != nir_op_fmul || !alu_is_fast_math(prod) ||
             !is_scalar_float_def(&prod->def))
            continue;

         for (unsigned pt = 0; pt < 2; ++pt) {
            nir_scalar t = nir_scalar_resolved(prod->src[pt].src.ssa,
                                               prod->src[pt].swizzle[0]);
            bool can_a = false, can_b = false;
            if (!scalar_can_skip_endpoints(t, &can_a, &can_b))
               continue;

            memset(ch, 0, sizeof(*ch));
            ch->root = root;
            ch->t = t;
            if (match_weighted_term_a(root->src[ta_idx].src.ssa, &root->instr,
                                      block, t, ch) &&
                ch_add_blend_instr(ch, pinstr) &&
                ch_add_blend_instr(ch, &root->instr) &&
                ch_add_t_src(ch, &prod->src[pt].src))
               return true;
         }
      }
   }

   return false;
}

static bool
match_mix_channel(nir_alu_instr *root, nir_block *block, struct mix_channel *ch)
{
   if (!is_scalar_float_def(&root->def) || !alu_is_fast_math(root))
      return false;

   if (root->op == nir_op_flrp) {
      nir_scalar t =
         nir_scalar_resolved(root->src[2].src.ssa, root->src[2].swizzle[0]);
      bool can_a = false, can_b = false;
      if (!scalar_can_skip_endpoints(t, &can_a, &can_b))
         return false;

      memset(ch, 0, sizeof(*ch));
      ch->root = root;
      ch->a =
         nir_scalar_resolved(root->src[0].src.ssa, root->src[0].swizzle[0]);
      ch->t = t;
      return ch_add_blend_instr(ch, &root->instr) &&
             ch_add_a_src(ch, &root->src[0]) &&
             ch_add_t_src(ch, &root->src[2].src);
   }

   if (root->op != nir_op_ffma && root->op != nir_op_fadd)
      return false;

   return match_mix_diff_fma(root, block, ch) ||
          match_mix_weighted(root, block, ch);
}

static bool
is_readonly_reorderable_load(const nir_intrinsic_instr *intr,
                             bool require_non_aliased)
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
      if (!(access & ACCESS_CAN_REORDER) || !(access & ACCESS_NON_WRITEABLE) ||
          (access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC)))
         return false;
      return !require_non_aliased || (access & ACCESS_RESTRICT) != 0;
   }
   default:
      return false;
   }
}

static bool
is_constant_only_load(const nir_intrinsic_instr *intr)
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
   default:
      return false;
   }
}

static void
classify_guard_mix_hazard(const nir_instr *instr, bool *is_ext_write,
                          bool *is_barrier)
{
   *is_ext_write = false;
   *is_barrier = false;

   if (instr->type == nir_instr_type_call ||
       instr->type == nir_instr_type_cmat_call) {
      *is_ext_write = true;
      *is_barrier = true;
      return;
   }

   if (instr->type != nir_instr_type_intrinsic)
      return;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) &
        (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC))) {
      *is_ext_write = true;
      *is_barrier = true;
      return;
   }

   if (nir_intrinsic_infos[intr->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE)
      return;

   /* Disjoint non-volatile/non-coherent stores (shared, scratch, outputs,
    * preamble) cannot alias global/SSBO load_agx or texture fetches. */
   switch (intr->intrinsic) {
   case nir_intrinsic_store_shared:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_export_agx:
   case nir_intrinsic_store_uvs_agx:
   case nir_intrinsic_store_preamble:
      return;

   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_global:
   case nir_intrinsic_store_global_bounded:
   case nir_intrinsic_store_global_offset:
   case nir_intrinsic_store_agx:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_heap_store:
      *is_ext_write = true;
      return;

   case nir_intrinsic_store_deref: {
      const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (deref &&
          nir_deref_mode_must_be(deref, nir_var_mem_shared |
                                           nir_var_function_temp |
                                           nir_var_shader_out))
         return;
      if (deref &&
          nir_deref_mode_must_be(deref, nir_var_mem_ssbo | nir_var_mem_global)) {
         *is_ext_write = true;
         return;
      }
      *is_ext_write = true;
      *is_barrier = true;
      return;
   }

   default:
      /* Barriers, fences, atomics, interlocks, discards/demotes, and unknown
       * side-effecting intrinsics conservatively block all non-constant loads
       * and texture ops from sinking across them. */
      *is_ext_write = true;
      *is_barrier = true;
      return;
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
instr_can_move_into_guard(const nir_instr *instr, bool seen_ext_write,
                          bool seen_barrier)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_tex:
      if (seen_ext_write || seen_barrier)
         return false;
      return is_explicit_deriv_free_tex(nir_instr_as_tex(instr));
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
         return true;
      default:
         if (seen_barrier && !is_constant_only_load(intr))
            return false;
         return is_readonly_reorderable_load(intr, seen_ext_write);
      }
   }
   default:
      return false;
   }
}

static void
account_instr_cost(const nir_instr *instr, struct slice_cost *cost)
{
   cost->total_instrs++;

   switch (instr->type) {
   case nir_instr_type_tex:
      cost->tex++;
      break;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_readonly_reorderable_load(intr, false))
         cost->loads++;
      break;
   }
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
arm_worth_uniform_guard(const struct slice_cost *c)
{
   if (c->total_instrs == 0 || c->total_instrs > AGX_GUARD_MIX_MAX_SLICE)
      return false;
   return c->tex >= 1 || c->loads >= 2 || c->sfu >= 2 || c->alu >= 16;
}

static bool
arm_worth_divergent_guard(const struct slice_cost *c)
{
   if (c->total_instrs == 0 || c->total_instrs > AGX_GUARD_MIX_MAX_SLICE)
      return false;
   return c->tex >= 2 || (c->tex >= 1 && (c->sfu >= 1 || c->alu >= 8)) ||
          c->loads >= 4 || (c->sfu >= 4 && c->alu >= 12);
}

static bool
src_in_a_srcs(const nir_src *src, const struct mix_channel *channels,
              unsigned num_channels)
{
   for (unsigned j = 0; j < num_channels; ++j) {
      for (unsigned k = 0; k < channels[j].num_a_srcs; ++k) {
         if (&channels[j].a_alu_srcs[k]->src == src)
            return true;
      }
   }
   return false;
}

static bool
src_in_t_srcs(const nir_src *src, const struct mix_channel *channels,
              unsigned num_channels)
{
   for (unsigned j = 0; j < num_channels; ++j) {
      for (unsigned k = 0; k < channels[j].num_t_srcs; ++k) {
         if (channels[j].t_srcs[k] == src)
            return true;
      }
   }
   return false;
}

struct seed_ctx {
   nir_block *block;
   uint8_t cand_flag;
};

static bool
mark_src_candidate(nir_src *src, void *data)
{
   struct seed_ctx *ctx = data;
   nir_instr *def_instr = nir_def_instr(src->ssa);
   if (def_instr->block == ctx->block && !(def_instr->pass_flags & FLAG_BLEND))
      def_instr->pass_flags |= ctx->cand_flag;
   return true;
}

/* Mark all instructions in `block` before `last_root` that form the maximal
 * closed exclusive backward slice feeding the group's A or B blend inputs.
 * Because `block` is a single basic block in topological order, one reverse
 * sweep is exact and provably disjoint between A and B. */
static struct slice_cost
collect_exclusive_slice(nir_block *block, nir_instr *last_root,
                        const struct mix_channel *channels,
                        unsigned num_channels, bool for_a)
{
   const uint8_t cand_flag = for_a ? FLAG_A_CAND : FLAG_B_CAND;
   const uint8_t in_flag = for_a ? FLAG_IN_A : FLAG_IN_B;

   /* Seed candidates from the exact A or B inputs of the blend set. */
   for (unsigned j = 0; j < num_channels; ++j) {
      const struct mix_channel *ch = &channels[j];
      if (for_a) {
         for (unsigned k = 0; k < ch->num_a_srcs; ++k) {
            nir_instr *di = nir_def_instr(ch->a_alu_srcs[k]->src.ssa);
            if (di->block == block && !(di->pass_flags & FLAG_BLEND))
               di->pass_flags |= cand_flag;
         }
      } else {
         for (unsigned b = 0; b < ch->num_blend_instrs; ++b) {
            nir_instr *bi = ch->blend_instrs[b];
            assert(bi->type == nir_instr_type_alu);
            nir_alu_instr *balu = nir_instr_as_alu(bi);
            unsigned num_srcs = nir_op_infos[balu->op].num_inputs;
            for (unsigned s = 0; s < num_srcs; ++s) {
               nir_src *src = &balu->src[s].src;
               if (src_in_a_srcs(src, channels, num_channels) ||
                   src_in_t_srcs(src, channels, num_channels))
                  continue;
               nir_instr *di = nir_def_instr(src->ssa);
               if (di->block == block && !(di->pass_flags & FLAG_BLEND))
                  di->pass_flags |= cand_flag;
            }
         }
      }
   }

   struct slice_cost cost = {0};
   struct seed_ctx sctx = { .block = block, .cand_flag = cand_flag };
   bool seen_ext_write = false;
   bool seen_barrier = false;

   for (nir_instr *instr = nir_instr_prev(last_root); instr;
        instr = nir_instr_prev(instr)) {
      bool is_ext_write = false;
      bool is_barrier = false;
      classify_guard_mix_hazard(instr, &is_ext_write, &is_barrier);
      if (is_ext_write || is_barrier) {
         seen_ext_write |= is_ext_write;
         seen_barrier |= is_barrier;
         continue;
      }

      if (!(instr->pass_flags & cand_flag))
         continue;
      if (instr->pass_flags & FLAG_BLEND)
         continue;
      if (!instr_can_move_into_guard(instr, seen_ext_write, seen_barrier))
         continue;

      nir_def *def = nir_instr_def(instr);
      if (!def || list_is_empty(&def->uses))
         continue;

      bool exclusive = true;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use)) {
            exclusive = false;
            break;
         }
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == block && (ui->pass_flags & in_flag))
            continue;

         if (for_a) {
            if (src_in_a_srcs(use, channels, num_channels))
               continue;
         } else {
            if (ui->block == block && (ui->pass_flags & FLAG_BLEND) &&
                !src_in_a_srcs(use, channels, num_channels) &&
                !src_in_t_srcs(use, channels, num_channels))
               continue;
         }

         exclusive = false;
         break;
      }

      if (!exclusive)
         continue;

      instr->pass_flags |= in_flag;
      account_instr_cost(instr, &cost);
      if (cost.total_instrs > AGX_GUARD_MIX_MAX_SLICE)
         return cost;

      nir_foreach_src(instr, mark_src_candidate, &sctx);
   }

   return cost;
}

static bool
root_has_use_at_or_before(const nir_def *def, const nir_block *block,
                          unsigned limit_idx)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->block == block && ui->index <= limit_idx)
         return true;
   }
   return false;
}

static bool
block_has_mix_candidate(nir_block *block)
{
   bool has_expensive = false;
   unsigned alu_count = 0;
   unsigned sfu_count = 0;

   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_tex &&
          is_explicit_deriv_free_tex(nir_instr_as_tex(instr))) {
         has_expensive = true;
      } else if (instr->type == nir_instr_type_intrinsic &&
                 is_readonly_reorderable_load(nir_instr_as_intrinsic(instr),
                                              false)) {
         has_expensive = true;
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         alu_count++;
         switch (alu->op) {
         case nir_op_fsqrt:
         case nir_op_frsq:
         case nir_op_frcp:
         case nir_op_flog2:
         case nir_op_fexp2:
         case nir_op_fsin:
         case nir_op_fcos:
         case nir_op_fpow:
            if (++sfu_count >= 2)
               has_expensive = true;
            break;
         default:
            break;
         }
         if (alu_count >= 16)
            has_expensive = true;
         if (has_expensive &&
             (alu->op == nir_op_ffma || alu->op == nir_op_fadd ||
              alu->op == nir_op_flrp) &&
             is_scalar_float_def(&alu->def) && alu_is_fast_math(alu))
            return true;
      }
   }

   return false;
}

static bool
impl_has_mix_candidate(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      if (block_has_mix_candidate(block))
         return true;
   }
   return false;
}

static bool
try_guard_mix_in_block(nir_builder *b, nir_block *block)
{
   if (!block_has_mix_candidate(block))
      return false;

   nir_foreach_instr(instr, block)
      instr->pass_flags = 0;

   unsigned groups_tried = 0;

   nir_foreach_instr(instr, block) {
      if (groups_tried >= AGX_GUARD_MIX_MAX_GROUPS)
         break;
      if (instr->type != nir_instr_type_alu || (instr->pass_flags & FLAG_TRIED))
         continue;

      struct mix_channel channels[AGX_GUARD_MIX_MAX_CHANNELS];
      if (!match_mix_channel(nir_instr_as_alu(instr), block, &channels[0]))
         continue;

      groups_tried++;
      nir_scalar group_t = channels[0].t;
      unsigned num_channels = 1;
      instr->pass_flags |= FLAG_TRIED;

      bool can_skip_a = false, can_skip_b = false;
      if (!scalar_can_skip_endpoints(group_t, &can_skip_a, &can_skip_b))
         continue;

      bool proves_nonzero = false, proves_notone = false;
      enclosing_if_facts(block, group_t, &proves_nonzero, &proves_notone);
      if (proves_notone)
         can_skip_a = false;
      if (proves_nonzero)
         can_skip_b = false;
      if (!can_skip_a && !can_skip_b)
         continue;

      /* Greedily gather sibling channels sharing the same blend factor `t`
       * whose roots are not consumed before the group's last root. */
      for (nir_instr *next = nir_instr_next(instr);
           next && num_channels < AGX_GUARD_MIX_MAX_CHANNELS;
           next = nir_instr_next(next)) {
         if (next->type != nir_instr_type_alu ||
             (next->pass_flags & FLAG_TRIED))
            continue;

         struct mix_channel cand;
         if (!match_mix_channel(nir_instr_as_alu(next), block, &cand))
            continue;
         if (!nir_scalar_equal(cand.t, group_t))
            continue;
         if (cand.root->def.bit_size != channels[0].root->def.bit_size)
            continue;

         bool dom_ok = true;
         for (unsigned j = 0; j < num_channels; ++j) {
            if (root_has_use_at_or_before(&channels[j].root->def, block,
                                          next->index)) {
               dom_ok = false;
               break;
            }
         }
         if (!dom_ok)
            break;

         channels[num_channels++] = cand;
         next->pass_flags |= FLAG_TRIED;
      }

      /* Clear working flags from any prior candidate group. */
      nir_foreach_instr(ci, block)
         ci->pass_flags &= ~FLAG_WORK_MASK;

      /* Verify pairwise disjointness of blend_instrs and mark FLAG_BLEND. */
      bool overlap = false;
      for (unsigned j = 0; j < num_channels && !overlap; ++j) {
         for (unsigned k = 0; k < channels[j].num_blend_instrs; ++k) {
            nir_instr *bi = channels[j].blend_instrs[k];
            if (bi->pass_flags & FLAG_BLEND) {
               overlap = true;
               break;
            }
            bi->pass_flags |= FLAG_BLEND;
         }
      }
      if (overlap)
         continue;

      nir_instr *last_root = &channels[num_channels - 1].root->instr;
      struct slice_cost cost_a =
         can_skip_a ? collect_exclusive_slice(block, last_root, channels,
                                              num_channels, true)
                    : (struct slice_cost){0};
      struct slice_cost cost_b =
         can_skip_b ? collect_exclusive_slice(block, last_root, channels,
                                              num_channels, false)
                    : (struct slice_cost){0};

      bool uniform_t = !group_t.def->divergent;
      bool guard_a = false, guard_b = false;

      if (uniform_t) {
         guard_a = can_skip_a && arm_worth_uniform_guard(&cost_a);
         guard_b = can_skip_b && arm_worth_uniform_guard(&cost_b);
      } else {
         guard_a = can_skip_a && arm_worth_divergent_guard(&cost_a);
         guard_b = can_skip_b && arm_worth_divergent_guard(&cost_b);

         /* If one arm is already heavy enough to justify a divergent guard,
          * also guard a paired texture-bearing opposite arm so pixels at the
          * opposite endpoint skip its texture fetch too. */
         if (guard_b && !guard_a && can_skip_a && cost_a.tex >= 1 &&
             cost_a.total_instrs <= AGX_GUARD_MIX_MAX_SLICE)
            guard_a = true;
         if (guard_a && !guard_b && can_skip_b && cost_b.tex >= 1 &&
             cost_b.total_instrs <= AGX_GUARD_MIX_MAX_SLICE)
            guard_b = true;
      }

      if (!guard_a && !guard_b)
         continue;

      /* Collect ordered instruction lists before mutating the CFG. */
      struct util_dynarray slice_a_list = UTIL_DYNARRAY_INIT;
      struct util_dynarray slice_b_blend_list = UTIL_DYNARRAY_INIT;
      struct util_dynarray blend_only_list = UTIL_DYNARRAY_INIT;

      nir_foreach_instr(ci, block) {
         if (guard_a && (ci->pass_flags & FLAG_IN_A))
            util_dynarray_append(&slice_a_list, ci);
         if (guard_b && (ci->pass_flags & (FLAG_IN_B | FLAG_BLEND)))
            util_dynarray_append(&slice_b_blend_list, ci);
         if (guard_a && !guard_b && (ci->pass_flags & FLAG_BLEND) &&
             ci != last_root)
            util_dynarray_append(&blend_only_list, ci);
         if (ci == last_root)
            break;
      }

      /* Deduplicate A values that need phis across if_a. */
      nir_scalar unique_a[AGX_GUARD_MIX_MAX_CHANNELS];
      int chan_a_idx[AGX_GUARD_MIX_MAX_CHANNELS];
      unsigned num_unique_a = 0;

      for (unsigned j = 0; j < num_channels; ++j) {
         chan_a_idx[j] = -1;
         if (!guard_a)
            continue;

         bool a_in_slice =
            (nir_def_instr(channels[j].a.def)->block == block &&
             (nir_def_instr(channels[j].a.def)->pass_flags & FLAG_IN_A));
         for (unsigned k = 0; k < channels[j].num_a_srcs && !a_in_slice; ++k) {
            nir_instr *si = nir_def_instr(channels[j].a_alu_srcs[k]->src.ssa);
            if (si->block == block && (si->pass_flags & FLAG_IN_A))
               a_in_slice = true;
         }
         if (!a_in_slice)
            continue;

         int found = -1;
         for (unsigned u = 0; u < num_unique_a; ++u) {
            if (nir_scalar_equal(unique_a[u], channels[j].a)) {
               found = (int)u;
               break;
            }
         }
         if (found < 0) {
            found = (int)num_unique_a;
            unique_a[num_unique_a++] = channels[j].a;
         }
         chan_a_idx[j] = found;
      }

      assert(!guard_a || num_unique_a > 0);

      b->cursor = nir_before_instr(last_root);
      nir_def *t_val = nir_channel(b, group_t.def, group_t.comp);
      unsigned bs = t_val->bit_size;

      nir_def *a_phi[AGX_GUARD_MIX_MAX_CHANNELS] = {0};

      if (guard_a) {
         nir_def *zero = nir_imm_floatN_t(b, 0.0, bs);
         nir_def *need_a = nir_fneu(b, t_val, nir_imm_floatN_t(b, 1.0, bs));

         nir_if *if_a = nir_push_if(b, need_a);
         nir_block *then_a = nir_if_first_then_block(if_a);
         util_dynarray_foreach(&slice_a_list, nir_instr *, ip)
            nir_instr_move(nir_after_block(then_a), *ip);

         nir_def *a_then[AGX_GUARD_MIX_MAX_CHANNELS];
         b->cursor = nir_after_block(then_a);
         for (unsigned u = 0; u < num_unique_a; ++u)
            a_then[u] = nir_channel(b, unique_a[u].def, unique_a[u].comp);

         nir_pop_if(b, if_a);

         for (unsigned u = 0; u < num_unique_a; ++u)
            a_phi[u] = nir_if_phi(b, a_then[u], zero);

         for (unsigned j = 0; j < num_channels; ++j) {
            if (chan_a_idx[j] < 0)
               continue;
            nir_def *repl = a_phi[chan_a_idx[j]];
            for (unsigned k = 0; k < channels[j].num_a_srcs; ++k) {
               nir_alu_src *asrc = channels[j].a_alu_srcs[k];
               nir_src_rewrite(&asrc->src, repl);
               asrc->swizzle[0] = 0;
            }
         }

         if (!guard_b) {
            /* Keep all blend ops after a_phi in the merge block. */
            util_dynarray_foreach(&blend_only_list, nir_instr *, ip)
               nir_instr_move(nir_before_instr(last_root), *ip);
         }
      }

      if (guard_b) {
         b->cursor = nir_before_instr(last_root);

         nir_def *a_fallback[AGX_GUARD_MIX_MAX_CHANNELS];
         for (unsigned j = 0; j < num_channels; ++j) {
            if (guard_a && chan_a_idx[j] >= 0)
               a_fallback[j] = a_phi[chan_a_idx[j]];
            else
               a_fallback[j] =
                  nir_channel(b, channels[j].a.def, channels[j].a.comp);
         }

         nir_def *need_b = nir_fneu(b, t_val, nir_imm_floatN_t(b, 0.0, bs));
         nir_if *if_b = nir_push_if(b, need_b);
         nir_block *then_b = nir_if_first_then_block(if_b);

         util_dynarray_foreach(&slice_b_blend_list, nir_instr *, ip)
            nir_instr_move(nir_after_block(then_b), *ip);

         nir_pop_if(b, if_b);

         for (unsigned j = 0; j < num_channels; ++j) {
            nir_def *root_def = &channels[j].root->def;
            nir_def *merged = nir_if_phi(b, root_def, a_fallback[j]);
            nir_instr *phi_instr = nir_def_instr(merged);
            nir_foreach_use_including_if_safe(use, root_def) {
               if (!nir_src_is_if(use) && nir_src_use_instr(use) == phi_instr)
                  continue;
               nir_src_rewrite(use, merged);
            }
         }
      }

      util_dynarray_fini(&slice_a_list);
      util_dynarray_fini(&slice_b_blend_list);
      util_dynarray_fini(&blend_only_list);
      return true;
   }

   return false;
}

bool
agx_nir_opt_guard_mix(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble || !impl_has_mix_candidate(impl)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_divergence);
      nir_index_instrs(impl);

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         if (try_guard_mix_in_block(&b, block)) {
            impl_progress = true;
            break;
         }
      }

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
