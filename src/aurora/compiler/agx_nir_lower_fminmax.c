/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "agx_nir.h"
#include <string.h>

/*
 * AGX generally flushes FP32 denorms. However, the min/max instructions do not
 * as they are implemented with cmpsel. We need to flush the results of fp32
 * min/max for correctness. Doing so naively will generate redundant flushes, so
 * this pass tries to be clever and elide flushes when possible.
 *
 */
static bool
normal_bound(nir_scalar value, bool is_max)
{
   value = nir_scalar_chase_movs(value);
   if (!nir_scalar_is_const(value))
      return false;
   const uint32_t bits = nir_scalar_as_uint(value);
   const unsigned exponent = (bits >> 23) & 255;
   return exponent > 0 && exponent < 255 && (bits >> 31) == !is_max;
}

static bool
could_be_denorm(nir_scalar s, unsigned depth, unsigned *budget)
{
   if (!*budget)
      return true;
   --*budget;
   s = nir_scalar_chase_movs(s);
   /* Constants can be denorms only if they are denorms. */
   if (nir_scalar_is_const(s)) {
      /* Classify FP32 bits before promotion to double normalizes them. */
      uint32_t bits = nir_scalar_as_uint(s);
      return (bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0;
   }

   if (!depth)
      return true;
   if (nir_def_instr(s.def)->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(s.def));
      nir_foreach_phi_src(src, phi) {
         if (could_be_denorm(nir_get_scalar(src->src.ssa, s.comp), depth - 1,
                             budget))
            return true;
      }
      return false;
   }
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel)
      return could_be_denorm(nir_scalar_chase_alu_src(s, 1), depth - 1,
                             budget) ||
             could_be_denorm(nir_scalar_chase_alu_src(s, 2), depth - 1, budget);

   /* Floating-point instructions flush denormals, so ALU results can only be
    * denormal if they are not from a float instruction. Crucially fmin/fmax
    * flushes in NIR, so this pass handles chains of fmin/fmax properly.
    */
   if (nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_fmin_agx || op == nir_op_fmax_agx) {
         nir_scalar a = nir_scalar_chase_alu_src(s, 0);
         nir_scalar b = nir_scalar_chase_alu_src(s, 1);
         const bool is_max = op == nir_op_fmax_agx;
         if (normal_bound(a, is_max) || normal_bound(b, is_max))
            return false;
         return could_be_denorm(a, depth - 1, budget) ||
                could_be_denorm(b, depth - 1, budget);
      }
      nir_alu_type T = nir_op_infos[op].output_type;
      return nir_alu_type_get_base_type(T) != nir_type_float;
   }

   /* Otherwise, assume it could be denormal (say, loading from a buffer). */
   return true;
}

/* Whether the result of a min/max of scalar sources s0 and s1 needs an
 * explicit denormal flush. */
static bool
needs_flush(const nir_shader *shader, nir_scalar src0, nir_scalar src1,
            bool is_max, bool ftz_only)
{
   /* Without a flush-to-zero execution mode, whether a denormal result is
    * flushed is implementation-defined (Vulkan, "Precision and Operation of
    * SPIR-V Instructions": any denormal an instruction produces may be
    * flushed), so the min/max result may stay denormal. Only a shader that
    * asks for flushing needs it. Callers that keep flushing every min/max
    * pass false.
    */
   const unsigned mode = shader->info.float_controls_execution_mode;
   if (ftz_only && !(mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32))
      return false;

   if (normal_bound(src0, is_max) || normal_bound(src1, is_max))
      return false;

   unsigned budget = 64;
   return could_be_denorm(src0, 8, &budget) || could_be_denorm(src1, 8, &budget);
}

static nir_def *
flush(nir_builder *b, nir_def *def)
{
   b->fp_math_ctrl = nir_fp_no_fast_math;
   return nir_fadd_imm(b, def, -0.0);
}

static bool
lower(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_fmin && alu->op != nir_op_fmax) ||
       (alu->def.bit_size != 32))
      return false;

   /* Lower the op, we'll fix up the denorms right after. */
   if (alu->op == nir_op_fmax)
      alu->op = nir_op_fmax_agx;
   else
      alu->op = nir_op_fmin_agx;

   const bool *ftz_only = data;
   bool canonicalize = false;
   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_scalar scalar = nir_get_scalar(&alu->def, c);
      canonicalize |= needs_flush(b->shader, nir_scalar_chase_alu_src(scalar, 0),
                                  nir_scalar_chase_alu_src(scalar, 1),
                                  alu->op == nir_op_fmax_agx, *ftz_only);
   }

   if (canonicalize) {
      b->cursor = nir_after_instr(&alu->instr);
      nir_def *canonicalized = flush(b, &alu->def);
      nir_def_rewrite_uses_after(&alu->def, canonicalized);
   }

   return true;
}

/* A tie between a nonzero, non-denormal constant and anything is between
 * identical bits. */
static bool
nonzero_constant(nir_scalar s)
{
   return nir_scalar_is_const(s) &&
          (nir_scalar_as_uint(s) & 0x7f800000u) != 0;
}

static bool
zero_constant(nir_scalar s)
{
   return nir_scalar_is_const(s) &&
          (nir_scalar_as_uint(s) & 0x7fffffffu) == 0;
}

static bool scalar_is_nonzero(nir_scalar s, unsigned bits, bool ftz,
                              unsigned depth);
static bool scalar_cannot_be_neg_zero(nir_scalar s, bool ftz, unsigned depth);
static bool scalar_cannot_be_pos_zero(nir_scalar s, bool ftz, unsigned depth);

struct signed_zero_state {
   bool ftz_only;
   nir_fp_analysis_state fp;
};

static bool
no_opposite_zero_tie(fp_class_mask a, fp_class_mask b)
{
   const fp_class_mask neg = FP_CLASS_NEG_ZERO | FP_CLASS_LT_ZERO_GT_NEG_ONE;
   const fp_class_mask pos = FP_CLASS_POS_ZERO | FP_CLASS_GT_ZERO_LT_POS_ONE;

   return !((a & pos) && (b & neg)) && !((a & neg) && (b & pos));
}

/* Whether one compare and select, r < o ? o : r for max or o < r ? o : r for
 * min, is an exact signed-zero min/max. It returns r when the operands tie or
 * are unordered. So r must not be NaN, and a tie of two zeros must not need o:
 * max needs +0 and min needs -0. A compare may flush denormals, so a fraction
 * counts as a zero of its sign.
 */
static bool
select_orders_zeros(fp_class_mask r, fp_class_mask o, bool is_max)
{
   const fp_class_mask neg = FP_CLASS_NEG_ZERO | FP_CLASS_LT_ZERO_GT_NEG_ONE;
   const fp_class_mask pos = FP_CLASS_POS_ZERO | FP_CLASS_GT_ZERO_LT_POS_ONE;

   return !(r & FP_CLASS_NAN) &&
          (!(r & (is_max ? neg : pos)) || !(o & (is_max ? pos : neg)));
}
/* fcmpsel returns one of its operands unchanged, so the hardware min/max is
 * already exact for signed zeros except when +0 and -0 tie: then it returns
 * its second operand. Integer min/max of the bits orders the two zeros as
 * IEEE 754-2019 does (-0 < +0) and returns either operand of any other tie,
 * as they are identical. That needs feq to compare denormals exactly when
 * the shader preserves them (AGX3B and AGX3C do): a compare
 * that flushed its inputs would tie two different denormals of one sign and
 * imin/imax would pick by bit pattern. Where denormals may be flushed, such
 * a pick differs from the exact result only by a denormal. NaNs never
 * tie. This replaces the generic lower_fminmax_signed_zero emulation (up to
 * 9 instructions) with 3, with the bare min/max when a +0/-0 tie is provably
 * impossible, or with one select against a zero constant or where the classes
 * of the sources show that the select orders the zeros. That select is not
 * written as fmin_agx/fmax_agx, which are commutative: CSE may swap their
 * operands, and with them the result of a tie.
 */
static bool
lower_signed_zero(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (!nir_alu_instr_is_signed_zero_preserve(alu) ||
       alu->def.num_components != 1)
      return false;

   struct signed_zero_state *state = data;

   /* Deferring signed-zero fmin/fmax lowering past preprocess lets
    * nir_opt_algebraic fold fmin(fmax(x, 0.0), 1.0) into fsat(x) while
    * preserving nir_fp_preserve_signed_zero. On AGX hardware, 32-bit .sat
    * (standalone fadd.sat(x, -0.0) as well as folded fmul.sat/ffma.sat/fadd.sat)
    * clamps -0.0, <0, and NaN to +0.0 and >1 to 1.0, so 32-bit fsat can stay
    * on the plain backend form and fold into producers. Keep 16-bit fsat
    * lowered to fmin(fmax(x, 0.0), 1.0). */
   if (alu->op == nir_op_fsat) {
      if (alu->def.bit_size == 32)
         return false;
      b->cursor = nir_before_instr(&alu->instr);
      b->fp_math_ctrl = alu->fp_math_ctrl;
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *z = nir_imm_floatN_t(b, 0.0, alu->def.bit_size);
      nir_def *one = nir_imm_floatN_t(b, 1.0, alu->def.bit_size);
      nir_def *res = nir_fmin(b, nir_fmax(b, x, z), one);
      nir_def_replace(&alu->def, res);
      return true;
   }

   if ((alu->op != nir_op_fmin && alu->op != nir_op_fmax) ||
       alu->def.bit_size != 32)
      return false;
   const bool is_max = alu->op == nir_op_fmax;
   nir_scalar src0 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0);
   nir_scalar src1 = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   nir_def *s0 = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *s1 = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *res;

   const int zero = zero_constant(src0) ? 0 : zero_constant(src1) ? 1 : -1;
   if (zero >= 0) {
      /* One select, ordered so a NaN or a tie picks the right zero:
       *    max(x, +0) = 0 < x ? x : +0      min(x, -0) = x < 0 ? x : -0
       *    max(x, -0) = x >= 0 ? x : -0     min(x, +0) = 0 >= x ? x : +0
       */
      nir_def *z = zero ? s1 : s0;
      nir_def *x = zero ? s0 : s1;
      const bool negative = nir_scalar_as_uint(zero ? src1 : src0) >> 31;
      nir_def *take_x = is_max ? (negative ? nir_fge(b, x, z) : nir_flt(b, z, x))
                               : (negative ? nir_flt(b, x, z) : nir_fge(b, z, x));
      res = nir_bcsel(b, take_x, x, z);
   } else if (nonzero_constant(src0) || nonzero_constant(src1)) {
      res = is_max ? nir_fmax_agx(b, s0, s1) : nir_fmin_agx(b, s0, s1);
   } else {
      const fp_class_mask c0 = nir_analyze_fp_class(&state->fp, s0);
      const fp_class_mask c1 = nir_analyze_fp_class(&state->fp, s1);
      const fp_class_mask neg = FP_CLASS_NEG_ZERO | FP_CLASS_LT_ZERO_GT_NEG_ONE;
      const fp_class_mask pos = FP_CLASS_POS_ZERO | FP_CLASS_GT_ZERO_LT_POS_ONE;
      const bool tie_impossible =
         no_opposite_zero_tie(c0, c1) ||
         scalar_is_nonzero(src0, 32, true, 0) ||
         scalar_is_nonzero(src1, 32, true, 0) ||
         ((scalar_cannot_be_neg_zero(src0, true, 0) || !(c0 & neg)) &&
          (scalar_cannot_be_neg_zero(src1, true, 0) || !(c1 & neg))) ||
         ((scalar_cannot_be_pos_zero(src0, true, 0) || !(c0 & pos)) &&
          (scalar_cannot_be_pos_zero(src1, true, 0) || !(c1 & pos)));

      if (tie_impossible) {
         /* Opposite-signed zero ties cannot occur, so the commutative
          * hardware min/max is already bit-exact (including NaN handling). */
         res = is_max ? nir_fmax_agx(b, s0, s1) : nir_fmin_agx(b, s0, s1);
      } else {
         const bool first = select_orders_zeros(c0, c1, is_max);

         if (first || select_orders_zeros(c1, c0, is_max)) {
            nir_def *r = first ? s0 : s1;
            nir_def *o = first ? s1 : s0;
            res = nir_bcsel(b, is_max ? nir_flt(b, r, o) : nir_flt(b, o, r),
                            o, r);
         } else {
            nir_def *tie = is_max ? nir_imax(b, s0, s1) : nir_imin(b, s0, s1);
            res = is_max ? nir_fmax_agx(b, s0, s1) : nir_fmin_agx(b, s0, s1);
            res = nir_bcsel(b, nir_feq(b, s0, s1), tie, res);
         }
      }
   }

   if (needs_flush(b->shader, src0, src1, is_max, state->ftz_only))
      res = flush(b, res);

   nir_def_replace(&alu->def, res);
   return true;
}

bool
agx_nir_lower_fminmax_signed_zero(nir_shader *s, bool ftz_only)
{
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      struct signed_zero_state state = {
         .ftz_only = ftz_only,
         .fp = nir_create_fp_analysis_state(impl),
      };

      progress |= nir_function_instructions_pass(
         impl, lower_signed_zero, nir_metadata_control_flow, &state);
      nir_free_fp_analysis_state(&state.fp);
   }
   return progress;
}

bool
agx_nir_lower_fminmax(nir_shader *s, bool ftz_only)
{
   return nir_shader_alu_pass(s, lower, nir_metadata_control_flow, &ftz_only);
}

/* A shared-memory load cannot introduce a denormal if every writer stores
 * canonical FP32 values. Uninitialized shared reads have undefined values;
 * this analysis never relies on a particular value for them. Integer/partial
 * writes and atomics conservatively disable the shared-memory proof. */
struct canonical_state {
   bool shared_canonical;
   unsigned removed;
};

static bool
canonical_value(nir_scalar value, bool shared_canonical, nir_scalar *path,
                unsigned depth, unsigned *budget)
{
   if (!*budget)
      return false;
   (*budget)--;
   value = nir_scalar_chase_movs(value);
   if (value.def->bit_size != 32 || depth >= 64)
      return false;
   for (unsigned i = 0; i < depth; ++i)
      if (path[i].def == value.def && path[i].comp == value.comp)
         return false;
   path[depth++] = value;

   if (nir_scalar_is_const(value)) {
      uint32_t bits = nir_scalar_as_uint(value);
      if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0)
         return false; /* Do not remove a possible signalling-NaN quieting. */
      return (bits & 0x7f800000u) != 0 || (bits & 0x007fffffu) == 0;
   }

   if (nir_def_instr(value.def)->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_def_as_phi(value.def);
      nir_foreach_phi_src(src, phi) {
         if (!canonical_value(nir_get_scalar(src->src.ssa, value.comp),
                              shared_canonical, path, depth, budget))
            return false;
      }
      return true;
   }

   if (nir_scalar_is_intrinsic(value)) {
      if (!shared_canonical ||
          nir_scalar_intrinsic_op(value) != nir_intrinsic_load_shared)
         return false;
      nir_intrinsic_instr *load = nir_def_as_intrinsic(value.def);
      return nir_intrinsic_align_mul(load) >= 4 &&
             (nir_intrinsic_align_offset(load) & 3) == 0;
   }

   if (!nir_scalar_is_alu(value))
      return false;

   nir_op op = nir_scalar_alu_op(value);
   switch (op) {
   case nir_op_bcsel:
   case nir_op_b32csel:
      return canonical_value(nir_scalar_chase_alu_src(value, 1),
                             shared_canonical, path, depth, budget) &&
             canonical_value(nir_scalar_chase_alu_src(value, 2),
                             shared_canonical, path, depth, budget);
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx: {
      nir_scalar a = nir_scalar_chase_alu_src(value, 0);
      nir_scalar b = nir_scalar_chase_alu_src(value, 1);
      const bool is_max = op == nir_op_fmax || op == nir_op_fmax_agx;
      if (normal_bound(a, is_max) || normal_bound(b, is_max))
         return true;
      return canonical_value(a, shared_canonical, path, depth, budget) &&
             canonical_value(b, shared_canonical, path, depth, budget);
   }
   case nir_op_fneg:
   case nir_op_fabs:
      return canonical_value(nir_scalar_chase_alu_src(value, 0),
                             shared_canonical, path, depth, budget);
   case nir_op_f2f32:
      return nir_scalar_chase_alu_src(value, 0).def->bit_size == 16;
   case nir_op_fsat:
   case nir_op_b2f32:
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_ffloor:
   case nir_op_fceil:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_i2f32:
   case nir_op_u2f32:
      return true;
   default:
      return false;
   }
}

static bool
canonical(nir_def *def, unsigned component, bool shared_canonical)
{
   nir_scalar path[64];
   unsigned budget = 1024;
   return canonical_value(nir_get_scalar(def, component), shared_canonical,
                          path, 0, &budget);
}

static bool
remove_canonical_minmax(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct canonical_state *state = data;
   if (alu->op != nir_op_fadd || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar zero = nir_scalar_chase_alu_src(self, i);
      nir_scalar value = nir_scalar_chase_alu_src(self, 1 - i);
      if (!nir_scalar_is_const(zero) ||
          nir_scalar_as_uint(zero) != 0x80000000u || !nir_scalar_is_alu(value))
         continue;
      nir_op op = nir_scalar_alu_op(value);
      if (op != nir_op_fmin_agx && op != nir_op_fmax_agx)
         continue;
      if (!canonical(value.def, value.comp, state->shared_canonical))
         continue;
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *replacement = nir_channel(b, value.def, value.comp);
      nir_def_rewrite_uses(&alu->def, replacement);
      nir_instr_remove(&alu->instr);
      state->removed++;
      return true;
   }
   return false;
}

bool
agx_nir_opt_canonical_minmax(nir_shader *s)
{
   if (nir_is_denorm_preserve(s->info.float_controls_execution_mode, 32))
      return false;

   bool seen_store = false, shared_canonical = true;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_shared) {
               seen_store = true;
               nir_def *value = intr->src[0].ssa;
               if (value->bit_size != 32 || nir_intrinsic_align_mul(intr) < 4 ||
                   (nir_intrinsic_align_offset(intr) & 3) != 0) {
                  shared_canonical = false;
                  continue;
               }
               for (unsigned c = 0; c < value->num_components; ++c)
                  if ((nir_intrinsic_write_mask(intr) & (1u << c)) &&
                      !canonical(value, c, false))
                     shared_canonical = false;
            } else {
               const char *name = nir_intrinsic_infos[intr->intrinsic].name;
               if ((strstr(name, "shared") &&
                    (strstr(name, "atomic") || strstr(name, "store"))) ||
                   (strstr(name, "deref") &&
                    (strstr(name, "atomic") || strstr(name, "store") ||
                     strstr(name, "copy"))))
                  shared_canonical = false;
            }
         }
      }
   }
   struct canonical_state state = {seen_store && shared_canonical, 0};
   return nir_shader_alu_pass(s, remove_canonical_minmax,
                              nir_metadata_control_flow, &state);
}

static bool
def_used_only_by(const nir_def *def, const nir_instr *instr)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use) || nir_src_use_instr(use) != instr)
         return false;
   }
   return true;
}

/* On AGX3C (M5), compare-select (fmin_agx / fmax_agx) has no source negate
 * modifier on its comparands, so fmax_agx(fneg(x), c) and
 * fmax_agx(fneg(x), fneg(y)) materialize fmovs for their negated inputs.
 * Push the negation out when:
 *
 * 1. One operand is fneg(x) and the other is a non-NaN constant c, and every
 *    use either cancels the sign (squaring, fneg, fabs) or folds .neg natively:
 *       fmax_agx(fneg(x), c) -> fneg(fmin_agx(x, -c))
 *       fmin_agx(fneg(x), c) -> fneg(fmax_agx(x, -c))
 *
 * 2. Both operands are negated:
 *       fmax_agx(fneg(x), fneg(y)) -> fneg(fmin_agx(x, y))
 *       fmin_agx(fneg(x), fneg(y)) -> fneg(fmax_agx(x, y))
 *    whenever either all consumers fold/cancel .neg (and at least one negation
 *    is eliminated), or both distinct fneg operands are used only here (which
 *    replaces 2 fnegs with 1 and chains through multi-way reductions).
 *
 * Preserving operand order makes both rewrites bit-exact for all IEEE-754
 * inputs, including ties (+0 == -0 and FTZ denormals return the second operand
 * on both fmin_agx and fmax_agx), ±inf, and NaN. When c == +0.0 and every use
 * is insensitive to the sign of zero (fmul(y, y), ffma(y, y, z), fabs(y),
 * fexp2(y)), keep +0.0 so M5 encodes the zero comparand inline without
 * materializing -0.0.
 */
static bool
push_out_fminmax_neg(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_fmax_agx && alu->op != nir_op_fmin_agx) ||
       alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   if (list_is_empty(&alu->def.uses))
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   nir_scalar src0 = nir_scalar_chase_alu_src(self, 0);
   nir_scalar src1 = nir_scalar_chase_alu_src(self, 1);
   const bool s0_neg =
      nir_scalar_is_alu(src0) && nir_scalar_alu_op(src0) == nir_op_fneg;
   const bool s1_neg =
      nir_scalar_is_alu(src1) && nir_scalar_alu_op(src1) == nir_op_fneg;
   const bool both_neg = s0_neg && s1_neg;

   int neg_idx = -1;
   nir_scalar neg_src = {0}, const_src = {0};
   uint32_t c_bits = 0;
   if (!both_neg) {
      if (s0_neg && nir_scalar_is_const(src1)) {
         neg_idx = 0;
         neg_src = src0;
         const_src = src1;
      } else if (s1_neg && nir_scalar_is_const(src0)) {
         neg_idx = 1;
         neg_src = src1;
         const_src = src0;
      } else {
         return false;
      }

      c_bits = nir_scalar_as_uint(const_src);
      if ((c_bits & 0x7f800000u) == 0x7f800000u && (c_bits & 0x007fffffu) != 0)
         return false; /* NaN constant */
   }

   bool all_foldable = true;
   bool all_sign_insensitive = true;
   bool has_fneg_user = false;
   nir_foreach_use_including_if(use, &alu->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type != nir_instr_type_alu) {
         all_foldable = false;
         all_sign_insensitive = false;
         continue;
      }
      nir_alu_instr *user = nir_instr_as_alu(parent);
      if (user->def.bit_size != 32 || user->def.num_components != 1) {
         all_foldable = false;
         all_sign_insensitive = false;
         continue;
      }

      switch (user->op) {
      case nir_op_fmul:
         if (user->src[0].src.ssa != &alu->def ||
             user->src[1].src.ssa != &alu->def)
            all_sign_insensitive = false;
         break;
      case nir_op_ffma:
         if (user->src[0].src.ssa != &alu->def ||
             user->src[1].src.ssa != &alu->def ||
             user->src[2].src.ssa == &alu->def)
            all_sign_insensitive = false;
         break;
      case nir_op_fabs:
      case nir_op_fexp2:
         break;
      case nir_op_fneg:
         has_fneg_user = true;
         all_sign_insensitive = false;
         break;
      case nir_op_fadd:
      case nir_op_frcp:
      case nir_op_ffloor:
      case nir_op_fround_even:
      case nir_op_ftrunc:
         all_sign_insensitive = false;
         break;
      default:
         all_foldable = false;
         all_sign_insensitive = false;
         break;
      }
   }

   if (both_neg) {
      const bool s0_only = def_used_only_by(src0.def, &alu->instr);
      const bool s1_only = def_used_only_by(src1.def, &alu->instr);
      if (all_foldable) {
         if (!s0_only && !s1_only && !has_fneg_user)
            return false;
      } else {
         if (src0.def == src1.def || !s0_only || !s1_only)
            return false;
      }
   } else {
      if (!all_foldable)
         return false;
      /* Turning +0.0 into -0.0 requires materializing -0.0 on M5; only do so
       * when it actually kills the fneg instruction (single use). */
      if (c_bits == 0x00000000u && !all_sign_insensitive &&
          !list_is_singular(&neg_src.def->uses))
         return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   nir_def *s0, *s1;
   if (both_neg) {
      nir_scalar x0 = nir_scalar_chase_alu_src(src0, 0);
      nir_scalar x1 = nir_scalar_chase_alu_src(src1, 0);
      s0 = nir_channel(b, x0.def, x0.comp);
      s1 = nir_channel(b, x1.def, x1.comp);
   } else {
      const uint32_t neg_c_bits =
         (c_bits == 0x00000000u && all_sign_insensitive)
            ? 0x00000000u
            : (c_bits ^ 0x80000000u);
      nir_scalar x = nir_scalar_chase_alu_src(neg_src, 0);
      nir_def *x_def = nir_channel(b, x.def, x.comp);
      nir_def *neg_c = nir_imm_int(b, neg_c_bits);
      s0 = neg_idx == 0 ? x_def : neg_c;
      s1 = neg_idx == 0 ? neg_c : x_def;
   }
   nir_def *flipped = (alu->op == nir_op_fmax_agx) ? nir_fmin_agx(b, s0, s1)
                                                   : nir_fmax_agx(b, s0, s1);

   nir_def *neg_flipped = NULL;
   while (!list_is_empty(&alu->def.uses)) {
      nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->type == nir_instr_type_alu) {
         nir_alu_instr *user = nir_instr_as_alu(parent);
         if (user->def.bit_size == 32 && user->def.num_components == 1) {
            if (user->op == nir_op_fmul &&
                user->src[0].src.ssa == &alu->def &&
                user->src[1].src.ssa == &alu->def) {
               nir_src_rewrite(&user->src[0].src, flipped);
               nir_src_rewrite(&user->src[1].src, flipped);
               continue;
            } else if (user->op == nir_op_ffma &&
                       user->src[0].src.ssa == &alu->def &&
                       user->src[1].src.ssa == &alu->def) {
               nir_src_rewrite(&user->src[0].src, flipped);
               nir_src_rewrite(&user->src[1].src, flipped);
               if (user->src[2].src.ssa == &alu->def) {
                  if (!neg_flipped)
                     neg_flipped = nir_fneg(b, flipped);
                  nir_src_rewrite(&user->src[2].src, neg_flipped);
               }
               continue;
            } else if (user->op == nir_op_fneg) {
               nir_def_rewrite_uses(&user->def, flipped);
               /* Detach from alu->def without unlinking user so
                * nir_shader_alu_pass's cached next pointer stays valid;
                * nir_opt_dce removes the dead fneg. */
               nir_src_rewrite(&user->src[0].src, flipped);
               continue;
            } else if (user->op == nir_op_fabs) {
               nir_src_rewrite(&user->src[0].src, flipped);
               continue;
            }
         }
      }
      if (!neg_flipped)
         neg_flipped = nir_fneg(b, flipped);
      nir_src_rewrite(use, neg_flipped);
   }

   nir_instr_remove(&alu->instr);
   return true;
}

bool
agx_nir_opt_fminmax_neg(nir_shader *s)
{
   /* Canceling fneg around fmin_agx/fmax_agx can expose an unflushed subnormal
    * input when FP32 flush-to-zero is requested. */
   if (s->info.float_controls_execution_mode &
       FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32)
      return false;

   return nir_shader_alu_pass(s, push_out_fminmax_neg,
                              nir_metadata_control_flow, NULL);
}

static bool
is_float_zero_const(nir_scalar s, unsigned bits)
{
   if (!nir_scalar_is_const(s) || s.def->bit_size != bits)
      return false;
   const uint64_t sign = UINT64_C(1) << (bits - 1);
   const uint64_t mask = (sign << 1) - 1;
   return ((nir_scalar_as_uint(s) & mask) & ~sign) == 0;
}

static bool
is_float_pos_zero_const(nir_scalar s, unsigned bits)
{
   if (!nir_scalar_is_const(s) || s.def->bit_size != bits)
      return false;
   const uint64_t mask = (UINT64_C(1) << bits) - 1;
   return (nir_scalar_as_uint(s) & mask) == 0;
}

static bool
classify_float_const(nir_scalar s, unsigned bits, bool *is_zero,
                     bool *is_neg, bool *is_subnorm, bool *is_inf, bool *is_nan)
{
   if (!nir_scalar_is_const(s))
      return false;
   const uint64_t sign = UINT64_C(1) << (bits - 1);
   const uint64_t mask = (sign << 1) - 1;
   const uint64_t mant = (UINT64_C(1) << (bits == 16 ? 10 : 23)) - 1;
   const uint64_t exp = (sign - 1) & ~mant;
   const uint64_t w = nir_scalar_as_uint(s) & mask;
   *is_neg = (w & sign) != 0;
   *is_zero = (w & ~sign) == 0;
   *is_subnorm = (w & exp) == 0 && (w & mant) != 0;
   *is_inf = (w & exp) == exp && (w & mant) == 0;
   *is_nan = (w & exp) == exp && (w & mant) != 0;
   return true;
}

static nir_scalar
strip_abs_neg_for_zero_cmp(nir_scalar s)
{
   while (nir_scalar_is_alu(s) &&
          (nir_scalar_alu_op(s) == nir_op_fabs ||
           nir_scalar_alu_op(s) == nir_op_fneg))
      s = nir_scalar_chase_alu_src(s, 0);
   return s;
}

/* True if s is provably >= 0.0 (or NaN, never strictly negative < 0.0).
 * Safe for rewriting minNum(a, b) == 0.0 -> a == 0.0 || b == 0.0. */
static bool
scalar_is_nonneg_or_nan(nir_scalar s, unsigned bits, unsigned depth)
{
   if (depth > 6)
      return false;
   bool is_zero, is_neg, is_subnorm, is_inf, is_nan;
   if (classify_float_const(s, bits, &is_zero, &is_neg, &is_subnorm, &is_inf,
                            &is_nan))
      return is_zero || is_nan || !is_neg;

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_fabs:
   case nir_op_fsat:
   case nir_op_u2f32:
   case nir_op_u2f16:
   case nir_op_b2f32:
   case nir_op_b2f16:
   case nir_op_fsqrt:
   case nir_op_fexp2:
      return true;
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      bool z, ng, sub, inf, nan;
      if (classify_float_const(a, bits, &z, &ng, &sub, &inf, &nan) &&
          !nan && (z || !ng))
         return true;
      if (classify_float_const(b, bits, &z, &ng, &sub, &inf, &nan) &&
          !nan && (z || !ng))
         return true;
      return scalar_is_nonneg_or_nan(a, bits, depth + 1) &&
             scalar_is_nonneg_or_nan(b, bits, depth + 1);
   }
   case nir_op_fmin:
   case nir_op_fmin_agx:
   case nir_op_fadd:
      return scalar_is_nonneg_or_nan(nir_scalar_chase_alu_src(s, 0), bits,
                                     depth + 1) &&
             scalar_is_nonneg_or_nan(nir_scalar_chase_alu_src(s, 1), bits,
                                     depth + 1);
   case nir_op_fmul: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_equal(a, b))
         return true;
      return scalar_is_nonneg_or_nan(a, bits, depth + 1) &&
             scalar_is_nonneg_or_nan(b, bits, depth + 1);
   }
   case nir_op_ffma: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      return (nir_scalar_equal(a, b) ||
              (scalar_is_nonneg_or_nan(a, bits, depth + 1) &&
               scalar_is_nonneg_or_nan(b, bits, depth + 1))) &&
             scalar_is_nonneg_or_nan(c, bits, depth + 1);
   }
   case nir_op_f2f32: {
      nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      return src.def->bit_size == 16 &&
             scalar_is_nonneg_or_nan(src, 16, depth + 1);
   }
   case nir_op_bcsel:
      return scalar_is_nonneg_or_nan(nir_scalar_chase_alu_src(s, 1), bits,
                                     depth + 1) &&
             scalar_is_nonneg_or_nan(nir_scalar_chase_alu_src(s, 2), bits,
                                     depth + 1);
   default:
      return false;
   }
}

/* True if s is provably finite (never +-inf and never NaN). */
static bool
scalar_is_finite(nir_scalar s, unsigned bits, unsigned depth)
{
   if (depth > 6)
      return false;
   bool is_zero, is_neg, is_subnorm, is_inf, is_nan;
   if (classify_float_const(s, bits, &is_zero, &is_neg, &is_subnorm, &is_inf,
                            &is_nan))
      return !is_inf && !is_nan;

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_u2f32:
   case nir_op_i2f32:
   case nir_op_b2f32:
   case nir_op_b2f16:
   case nir_op_fsat:
      return true;
   case nir_op_fabs:
   case nir_op_fneg:
      return scalar_is_finite(nir_scalar_chase_alu_src(s, 0), bits, depth + 1);
   case nir_op_fmin:
   case nir_op_fmin_agx:
   case nir_op_fmax:
   case nir_op_fmax_agx:
      return scalar_is_finite(nir_scalar_chase_alu_src(s, 0), bits, depth + 1) &&
             scalar_is_finite(nir_scalar_chase_alu_src(s, 1), bits, depth + 1);
   case nir_op_f2f32: {
      nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      return src.def->bit_size == 16 &&
             scalar_is_finite(src, 16, depth + 1);
   }
   case nir_op_bcsel:
      return scalar_is_finite(nir_scalar_chase_alu_src(s, 1), bits, depth + 1) &&
             scalar_is_finite(nir_scalar_chase_alu_src(s, 2), bits, depth + 1);
   default:
      return false;
   }
}

/* True if s is provably != 0.0 (and != subnormal when ftz is enabled). */
static bool
scalar_is_nonzero(nir_scalar s, unsigned bits, bool ftz, unsigned depth)
{
   if (depth > 6)
      return false;
   bool is_zero, is_neg, is_subnorm, is_inf, is_nan;
   if (classify_float_const(s, bits, &is_zero, &is_neg, &is_subnorm, &is_inf,
                            &is_nan))
      return !is_zero && !is_nan && (!ftz || !is_subnorm);

   if (!nir_scalar_is_alu(s))
      return false;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_fabs:
   case nir_op_fneg:
      return scalar_is_nonzero(nir_scalar_chase_alu_src(s, 0), bits, ftz,
                               depth + 1);
   case nir_op_fsqrt: {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      return scalar_is_nonzero(x, bits, ftz, depth + 1) &&
             scalar_is_nonneg_or_nan(x, bits, depth + 1);
   }
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar o = nir_scalar_chase_alu_src(s, i);
         if (classify_float_const(o, bits, &is_zero, &is_neg, &is_subnorm,
                                  &is_inf, &is_nan) &&
             !is_nan && !is_neg && !is_zero && (!ftz || !is_subnorm))
            return true;
      }
      return false;
   }
   case nir_op_fmin:
   case nir_op_fmin_agx: {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar o = nir_scalar_chase_alu_src(s, i);
         if (classify_float_const(o, bits, &is_zero, &is_neg, &is_subnorm,
                                  &is_inf, &is_nan) &&
             !is_nan && is_neg && !is_zero && (!ftz || !is_subnorm))
            return true;
      }
      return false;
   }
   case nir_op_fadd: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = i == 0 ? a : b;
         nir_scalar o = i == 0 ? b : a;
         if (classify_float_const(c, bits, &is_zero, &is_neg, &is_subnorm,
                                  &is_inf, &is_nan) &&
             !is_nan && !is_inf && !is_neg && !is_zero &&
             (!ftz || !is_subnorm) &&
             scalar_is_finite(o, bits, depth + 1) &&
             scalar_is_nonneg_or_nan(o, bits, depth + 1))
            return true;
      }
      return false;
   }
   case nir_op_ffma: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      if (classify_float_const(c, bits, &is_zero, &is_neg, &is_subnorm,
                               &is_inf, &is_nan) &&
          !is_nan && !is_inf && !is_neg && !is_zero &&
          (!ftz || !is_subnorm) &&
          scalar_is_finite(a, bits, depth + 1) &&
          scalar_is_finite(b, bits, depth + 1) &&
          (nir_scalar_equal(a, b) ||
           (scalar_is_nonneg_or_nan(a, bits, depth + 1) &&
            scalar_is_nonneg_or_nan(b, bits, depth + 1))))
         return true;
      return false;
   }
   case nir_op_bcsel:
      return scalar_is_nonzero(nir_scalar_chase_alu_src(s, 1), bits, ftz,
                               depth + 1) &&
             scalar_is_nonzero(nir_scalar_chase_alu_src(s, 2), bits, ftz,
                               depth + 1);
   default:
      return false;
   }
}

static bool
shader_ftz(const nir_shader *s, unsigned bits)
{
   unsigned mode = s->info.float_controls_execution_mode;
   if (bits == 16)
      return (mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16) != 0;
   return (mode & FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32) != 0;
}

/* True if s (32-bit float) cannot hold -0.0 (bit pattern 0x80000000).
 *
 * fsat is deliberately absent: NIR defines it as fmin(fmax(x, 0.0), 1.0) and
 * does not specify which zero fmax(-0.0, 0.0) returns, so fsat(-0.0) may be
 * -0.0.
 */
static bool
scalar_cannot_be_neg_zero(nir_scalar s, bool ftz, unsigned depth)
{
   if (depth > 4)
      return false;
   if (nir_scalar_is_const(s)) {
      const uint32_t w = (uint32_t)nir_scalar_as_uint(s);
      if (ftz)
         return (w >> 31) == 0 || (w & 0x7f800000u) != 0;
      return w != 0x80000000u;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_fabs:
   case nir_op_u2f32:
   case nir_op_i2f32:
   case nir_op_b2f32:
   case nir_op_fexp2:
      return true;
   case nir_op_fmul:
      return nir_scalar_equal(nir_scalar_chase_alu_src(s, 0),
                              nir_scalar_chase_alu_src(s, 1));
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      const bool exact_sz_fmax =
         nir_scalar_alu_op(s) == nir_op_fmax &&
         nir_alu_instr_is_signed_zero_preserve(nir_def_as_alu(s.def));
      bool z, ng, sub, inf, nan;
      if (classify_float_const(a, 32, &z, &ng, &sub, &inf, &nan) && !nan && !ng &&
          (z ? exact_sz_fmax : !sub))
         return true;
      if (classify_float_const(b, 32, &z, &ng, &sub, &inf, &nan) && !nan && !ng &&
          (z ? exact_sz_fmax : !sub))
         return true;
      return scalar_cannot_be_neg_zero(a, ftz, depth + 1) &&
             scalar_cannot_be_neg_zero(b, ftz, depth + 1);
   }
   case nir_op_fmin:
   case nir_op_fmin_agx:
      return scalar_cannot_be_neg_zero(nir_scalar_chase_alu_src(s, 0), ftz,
                                       depth + 1) &&
             scalar_cannot_be_neg_zero(nir_scalar_chase_alu_src(s, 1), ftz,
                                       depth + 1);
   case nir_op_bcsel:
      return scalar_cannot_be_neg_zero(nir_scalar_chase_alu_src(s, 1), ftz,
                                       depth + 1) &&
             scalar_cannot_be_neg_zero(nir_scalar_chase_alu_src(s, 2), ftz,
                                       depth + 1);
   default:
      return false;
   }
}

/* True if s (32-bit float) cannot hold +0.0 (bit pattern 0x00000000), or
 * a positive subnormal when ftz is true. */
static bool
scalar_cannot_be_pos_zero(nir_scalar s, bool ftz, unsigned depth)
{
   if (depth > 4)
      return false;
   if (nir_scalar_is_const(s)) {
      const uint32_t w = (uint32_t)nir_scalar_as_uint(s);
      if (ftz)
         return (w >> 31) != 0 || (w & 0x7f800000u) != 0;
      return w != 0x00000000u;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   switch (nir_scalar_alu_op(s)) {
   case nir_op_fneg:
      return scalar_cannot_be_neg_zero(nir_scalar_chase_alu_src(s, 0), ftz,
                                       depth + 1);
   case nir_op_bcsel:
      return scalar_cannot_be_pos_zero(nir_scalar_chase_alu_src(s, 1), ftz,
                                       depth + 1) &&
             scalar_cannot_be_pos_zero(nir_scalar_chase_alu_src(s, 2), ftz,
                                       depth + 1);
   default:
      return false;
   }
}

/* Match iand(x, mask_val) returning x (order-independent). */
static bool
match_iand_const(nir_scalar s, uint64_t *mask_out, nir_scalar *x_out)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand)
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_const(b)) {
      *mask_out = nir_scalar_as_uint(b);
      *x_out = a;
      return true;
   }
   if (nir_scalar_is_const(a)) {
      *mask_out = nir_scalar_as_uint(a);
      *x_out = b;
      return true;
   }
   return false;
}

/* Canonicalize vkd3d-proton open-coded 32-bit signed-zero fmin/fmax and
 * self-canonicalize bit-twiddling idioms back into NIR ops with
 * nir_fp_preserve_signed_zero so nir_opt_fp_math_ctrl, nir_opt_algebraic, and
 * agx_nir_lower_fminmax_signed_zero can optimize them directly:
 *
 * 1. Two-operand signed-zero min/max:
 *      bcsel(ieq(iand(ior(a, b), 0x7fffffff), 0), iand/ior(a, b), fmax/fmin(a, b))
 *      -> fmax/fmin(preserve_sz)(a, b)
 * 2. One-operand vs +-0.0 signed-zero min/max:
 *      bcsel(ieq(iand(x, 0x7fffffff), 0), +0.0, fmax(x, +0.0)) -> fmax(preserve_sz)(x, +0.0)
 *      bcsel(ieq(iand(x, 0x7fffffff), 0), -0.0, fmin(x, -0.0)) -> fmin(preserve_sz)(x, -0.0)
 *      bcsel(ieq(iand(x, 0x7fffffff), 0), x,    fmax(x, -0.0)) -> fmax(preserve_sz)(x, -0.0)
 *      bcsel(ieq(iand(x, 0x7fffffff), 0), x,    fmin(x, +0.0)) -> fmin(preserve_sz)(x, +0.0)
 * 3. Signed-zero-preserving self canonicalization:
 *      bcsel(ieq(iand(x, 0x7fffffff), 0), x, fmax/fmin(x, x) or fcanonicalize(x))
 *      -> fcanonicalize(preserve_sz)(x)
 */
static bool
opt_open_coded_fminmax_sz_alu(nir_builder *b, nir_alu_instr *alu,
                              UNUSED void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   nir_scalar cond = nir_scalar_chase_alu_src(self, 0);
   if (!nir_scalar_is_alu(cond) || cond.def->num_components != 1)
      return false;

   nir_op cop = nir_scalar_alu_op(cond);
   if (cop != nir_op_ieq && cop != nir_op_ine)
      return false;

   nir_scalar c0 = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar c1 = nir_scalar_chase_alu_src(cond, 1);
   nir_scalar masked;
   if (nir_scalar_is_const(c1) && nir_scalar_as_uint(c1) == 0)
      masked = c0;
   else if (nir_scalar_is_const(c0) && nir_scalar_as_uint(c0) == 0)
      masked = c1;
   else
      return false;

   uint64_t mask = 0;
   nir_scalar arg;
   if (!match_iand_const(masked, &mask, &arg) ||
       (mask & 0xffffffffu) != 0x7fffffffu)
      return false;

   const bool is_eq = (cop == nir_op_ieq);
   nir_scalar tie_arm = nir_scalar_chase_alu_src(self, is_eq ? 1 : 2);
   nir_scalar mm_arm = nir_scalar_chase_alu_src(self, is_eq ? 2 : 1);

   if (!nir_scalar_is_alu(mm_arm))
      return false;

   nir_alu_instr *mm_alu = nir_instr_as_alu(nir_def_instr(mm_arm.def));
   nir_op mop = mm_alu->op;

   if (mop == nir_op_fcanonicalize) {
      nir_scalar x = nir_scalar_chase_alu_src(mm_arm, 0);
      if (!nir_scalar_equal(arg, x) || !nir_scalar_equal(tie_arm, x))
         return false;

      b->cursor = nir_before_instr(&alu->instr);
      const unsigned saved = b->fp_math_ctrl;
      b->fp_math_ctrl = mm_alu->fp_math_ctrl | nir_fp_preserve_signed_zero;
      nir_def *res = nir_fcanonicalize(b, nir_channel(b, x.def, x.comp));
      b->fp_math_ctrl = saved;
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }

   if (mop != nir_op_fmax && mop != nir_op_fmin)
      return false;

   const bool is_max = (mop == nir_op_fmax);
   nir_scalar ma = nir_scalar_chase_alu_src(mm_arm, 0);
   nir_scalar mb = nir_scalar_chase_alu_src(mm_arm, 1);

   /* Pattern 3: self fmax(x, x) / fmin(x, x). */
   if (nir_scalar_equal(ma, mb) && nir_scalar_equal(arg, ma) &&
       nir_scalar_equal(tie_arm, ma)) {
      b->cursor = nir_before_instr(&alu->instr);
      const unsigned saved = b->fp_math_ctrl;
      b->fp_math_ctrl = mm_alu->fp_math_ctrl | nir_fp_preserve_signed_zero;
      nir_def *res = nir_fcanonicalize(b, nir_channel(b, ma.def, ma.comp));
      b->fp_math_ctrl = saved;
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }

   /* Pattern 2: one operand vs +-0.0 constant. */
   int z_idx = -1;
   if (is_float_zero_const(ma, 32) && nir_scalar_equal(arg, mb))
      z_idx = 0;
   else if (is_float_zero_const(mb, 32) && nir_scalar_equal(arg, ma))
      z_idx = 1;

   if (z_idx >= 0) {
      nir_scalar z = (z_idx == 0) ? ma : mb;
      nir_scalar x = (z_idx == 0) ? mb : ma;
      const uint32_t z_bits = (uint32_t)nir_scalar_as_uint(z);
      const bool z_neg = (z_bits >> 31) != 0;

      bool tie_ok = false;
      if (is_max && !z_neg)
         tie_ok = is_float_pos_zero_const(tie_arm, 32);
      else if (!is_max && z_neg)
         tie_ok = nir_scalar_is_const(tie_arm) &&
                  (uint32_t)nir_scalar_as_uint(tie_arm) == 0x80000000u;
      else
         tie_ok = nir_scalar_equal(tie_arm, x);

      if (!tie_ok)
         return false;

      b->cursor = nir_before_instr(&alu->instr);
      const unsigned saved = b->fp_math_ctrl;
      b->fp_math_ctrl = mm_alu->fp_math_ctrl | nir_fp_preserve_signed_zero;
      nir_def *xd = nir_channel(b, x.def, x.comp);
      nir_def *zd = nir_channel(b, z.def, z.comp);
      nir_def *res = is_max ? nir_fmax(b, xd, zd) : nir_fmin(b, xd, zd);
      b->fp_math_ctrl = saved;
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }

   /* Pattern 1: two-variable signed-zero min/max. */
   if (!nir_scalar_is_alu(arg) || nir_scalar_alu_op(arg) != nir_op_ior)
      return false;
   nir_scalar oa = nir_scalar_chase_alu_src(arg, 0);
   nir_scalar ob = nir_scalar_chase_alu_src(arg, 1);
   bool pair_match = (nir_scalar_equal(oa, ma) && nir_scalar_equal(ob, mb)) ||
                     (nir_scalar_equal(oa, mb) && nir_scalar_equal(ob, ma));
   if (!pair_match)
      return false;

   if (!nir_scalar_is_alu(tie_arm))
      return false;
   nir_op top = nir_scalar_alu_op(tie_arm);
   if (top != (is_max ? nir_op_iand : nir_op_ior))
      return false;
   nir_scalar ta = nir_scalar_chase_alu_src(tie_arm, 0);
   nir_scalar tb = nir_scalar_chase_alu_src(tie_arm, 1);
   bool tie_match = (nir_scalar_equal(ta, ma) && nir_scalar_equal(tb, mb)) ||
                    (nir_scalar_equal(ta, mb) && nir_scalar_equal(tb, ma));
   if (!tie_match)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   const unsigned saved = b->fp_math_ctrl;
   b->fp_math_ctrl = mm_alu->fp_math_ctrl | nir_fp_preserve_signed_zero;
   nir_def *ad = nir_channel(b, ma.def, ma.comp);
   nir_def *bd = nir_channel(b, mb.def, mb.comp);
   nir_def *res = is_max ? nir_fmax(b, ad, bd) : nir_fmin(b, ad, bd);
   b->fp_math_ctrl = saved;
   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

bool
agx_nir_opt_open_coded_fminmax_sz(nir_shader *s)
{
   bool progress = nir_shader_alu_pass(s, opt_open_coded_fminmax_sz_alu,
                                       nir_metadata_control_flow, NULL);
   if (progress)
      nir_opt_dce(s);
   return progress;
}

#define AGX_PREAMBLE_HALF_REGS 512

struct preamble_slot_info {
   nir_scalar src;
   uint8_t bits;
   bool written;
   bool conflict;
   bool nonneg_or_nan;
   bool finite;
   bool nonzero;
};

struct fmulz_opt_state {
   nir_fp_analysis_state fp_class;
   const struct preamble_slot_info *preamble_slots;
   bool split_abs_min;
};

static const struct preamble_slot_info *
lookup_preamble_slot(const struct fmulz_opt_state *st, nir_scalar s,
                     unsigned bits)
{
   if (!st->preamble_slots || (bits != 16 && bits != 32))
      return NULL;
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_intrinsic(s) || s.def->bit_size != bits)
      return NULL;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(s.def));
   if (intr->intrinsic != nir_intrinsic_load_preamble ||
       nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
      return NULL;
   const unsigned step = bits / 16u;
   const unsigned slot = nir_intrinsic_base(intr) + s.comp * step;
   if (slot >= AGX_PREAMBLE_HALF_REGS)
      return NULL;
   const struct preamble_slot_info *info = &st->preamble_slots[slot];
   if (!info->written || info->conflict || info->bits != bits)
      return NULL;
   return info;
}

static bool
scalars_same_zero_set(const struct fmulz_opt_state *st, nir_scalar a,
                      nir_scalar b, unsigned bits)
{
   nir_scalar sa = strip_abs_neg_for_zero_cmp(a);
   nir_scalar sb = strip_abs_neg_for_zero_cmp(b);
   if (nir_scalar_equal(sa, sb))
      return true;
   const struct preamble_slot_info *pa = lookup_preamble_slot(st, sa, bits);
   const struct preamble_slot_info *pb = lookup_preamble_slot(st, sb, bits);
   if (pa && pb) {
      return nir_scalar_equal(strip_abs_neg_for_zero_cmp(pa->src),
                              strip_abs_neg_for_zero_cmp(pb->src));
   }
   return false;
}

static bool
fp_is_finite(struct fmulz_opt_state *st, nir_scalar s, unsigned bits)
{
   if (scalar_is_finite(s, bits, 0))
      return true;
   const struct preamble_slot_info *ps = lookup_preamble_slot(st, s, bits);
   if (ps && ps->finite)
      return true;
   if (s.def->num_components == 1) {
      fp_class_mask cls = nir_analyze_fp_class(&st->fp_class, s.def);
      if (!(cls & (FP_CLASS_ANY_INF | FP_CLASS_NAN)))
         return true;
   }
   return false;
}

static bool
fp_is_nonzero(struct fmulz_opt_state *st, nir_scalar s, unsigned bits, bool ftz)
{
   if (scalar_is_nonzero(s, bits, ftz, 0))
      return true;
   const struct preamble_slot_info *ps = lookup_preamble_slot(st, s, bits);
   if (ps && ps->nonzero)
      return true;
   if (s.def->num_components == 1) {
      fp_class_mask cls = nir_analyze_fp_class(&st->fp_class, s.def);
      /* nir_analyze_fp_class does not separate subnormals from (-1, 0) / (0, 1),
       * so only trust |x| >= 1.0 when denorms may flush to zero. */
      const fp_class_mask bad =
         FP_CLASS_ANY_ZERO | FP_CLASS_LT_ZERO_GT_NEG_ONE |
         FP_CLASS_GT_ZERO_LT_POS_ONE | FP_CLASS_NAN;
      if (!(cls & bad))
         return true;
   }
   return false;
}

static bool
fp_is_nonneg_or_nan(struct fmulz_opt_state *st, nir_scalar s, unsigned bits)
{
   if (scalar_is_nonneg_or_nan(s, bits, 0))
      return true;
   const struct preamble_slot_info *ps = lookup_preamble_slot(st, s, bits);
   if (ps && ps->nonneg_or_nan)
      return true;
   if (s.def->num_components == 1) {
      fp_class_mask cls = nir_analyze_fp_class(&st->fp_class, s.def);
      if (!(cls & FP_CLASS_ANY_NEG))
         return true;
   }
   return false;
}

static void
collect_preamble_slots(nir_shader *s, nir_function_impl *preamble,
                       struct preamble_slot_info slots[AGX_PREAMBLE_HALF_REGS])
{
   memset(slots, 0, sizeof(*slots) * AGX_PREAMBLE_HALF_REGS);
   if (!preamble)
      return;

   struct fmulz_opt_state pre_st = {
      .fp_class = nir_create_fp_analysis_state(preamble),
      .preamble_slots = NULL,
      .split_abs_min = false,
   };
   nir_block *entry = nir_start_block(preamble);
   const bool ftz16 = shader_ftz(s, 16);
   const bool ftz32 = shader_ftz(s, 32);

   nir_foreach_block(block, preamble) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble ||
             nir_intrinsic_preamble_class(intr) != nir_preamble_class_general)
            continue;

         nir_def *val = intr->src[0].ssa;
         const unsigned base = nir_intrinsic_base(intr);
         const unsigned bits = val->bit_size;
         const unsigned total_halfs =
            MAX2(1u, DIV_ROUND_UP(val->num_components * bits, 16u));

         if (block != entry || (bits != 16 && bits != 32)) {
            for (unsigned h = 0; h < total_halfs && base + h < AGX_PREAMBLE_HALF_REGS; h++) {
               const unsigned s_idx = base + h;
               if (s_idx > 0 && slots[s_idx - 1].written &&
                   slots[s_idx - 1].bits == 32)
                  slots[s_idx - 1].conflict = true;
               slots[s_idx].written = true;
               slots[s_idx].conflict = true;
            }
            continue;
         }

         const unsigned step = bits / 16u;
         const bool ftz = (bits == 16) ? ftz16 : ftz32;
         for (unsigned c = 0; c < val->num_components; c++) {
            const unsigned slot = base + c * step;
            if (slot >= AGX_PREAMBLE_HALF_REGS)
               break;
            bool overlap = slots[slot].written ||
                           (step == 2 && slot + 1 < AGX_PREAMBLE_HALF_REGS &&
                            slots[slot + 1].written);
            if (overlap) {
               if (slot > 0 && slots[slot - 1].written &&
                   slots[slot - 1].bits == 32)
                  slots[slot - 1].conflict = true;
               slots[slot].written = true;
               slots[slot].conflict = true;
               if (step == 2 && slot + 1 < AGX_PREAMBLE_HALF_REGS) {
                  slots[slot + 1].written = true;
                  slots[slot + 1].conflict = true;
               }
               continue;
            }

            nir_scalar sc = nir_scalar_chase_movs(nir_get_scalar(val, c));
            slots[slot].src = sc;
            slots[slot].bits = bits;
            slots[slot].written = true;
            slots[slot].conflict = false;
            slots[slot].nonneg_or_nan = fp_is_nonneg_or_nan(&pre_st, sc, bits);
            slots[slot].finite = fp_is_finite(&pre_st, sc, bits);
            slots[slot].nonzero = fp_is_nonzero(&pre_st, sc, bits, ftz);
            if (step == 2 && slot + 1 < AGX_PREAMBLE_HALF_REGS) {
               slots[slot + 1].written = true;
               slots[slot + 1].conflict = true;
            }
         }
      }
   }

   nir_free_fp_analysis_state(&pre_st.fp_class);
}

/* Recognize open-coded IEEE signed-zero fmin/fmax tiebreakers emitted by
 * frontends:
 *
 * 1. Exact integer bit identity:
 *      ieq/ine(iand(ior(a, #c), #mask), 0) -> false/true whenever (c & mask) != 0
 *
 * 2. Two-operand signed-zero tiebreaker (32-bit):
 *      bcsel(ieq(iand(ior(a, b), 0x7fffffff), 0), iand/ior(a, b), fmax_agx/fmin_agx(a, b))
 *    -> bare fmax_agx/fmin_agx when either operand is provably non-zero (exact
 *       bits) or both operands share the same zero sign, or
 *       bcsel(feq(a, b), iand/ior(a, b), fmax_agx/fmin_agx(a, b)) otherwise
 *       when FP32 denorms are not preserved (3 instructions instead of 6,
 *       dropping the 0x7fffffff literal).
 */
static bool
try_opt_open_coded_signed_zero_fminmax(nir_builder *b, nir_alu_instr *alu,
                                       struct fmulz_opt_state *st)
{
   if (alu->op == nir_op_ieq || alu->op == nir_op_ine) {
      nir_scalar self = nir_get_scalar(&alu->def, 0);
      nir_scalar s0 = nir_scalar_chase_alu_src(self, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(self, 1);
      nir_scalar expr;
      if (nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0)
         expr = s0;
      else if (nir_scalar_is_const(s0) && nir_scalar_as_uint(s0) == 0)
         expr = s1;
      else
         return false;

      uint64_t mask = 0;
      nir_scalar inner;
      if (!match_iand_const(expr, &mask, &inner))
         return false;
      if (nir_scalar_is_alu(inner) && nir_scalar_alu_op(inner) == nir_op_ior) {
         nir_scalar o0 = nir_scalar_chase_alu_src(inner, 0);
         nir_scalar o1 = nir_scalar_chase_alu_src(inner, 1);
         bool always_nz =
            (nir_scalar_is_const(o0) && (nir_scalar_as_uint(o0) & mask) != 0) ||
            (nir_scalar_is_const(o1) && (nir_scalar_as_uint(o1) & mask) != 0);
         if (always_nz) {
            b->cursor = nir_before_instr(&alu->instr);
            nir_def_rewrite_uses(&alu->def,
                                 nir_imm_bool(b, alu->op == nir_op_ine));
            nir_instr_remove(&alu->instr);
            return true;
         }
      }
      return false;
   }

   if (alu->op != nir_op_bcsel || alu->def.bit_size != 32)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   nir_scalar cond = nir_scalar_chase_alu_src(self, 0);
   if (!nir_scalar_is_alu(cond) || cond.def->num_components != 1)
      return false;

   nir_op cop = nir_scalar_alu_op(cond);
   if (cop != nir_op_ieq && cop != nir_op_ine)
      return false;

   nir_scalar c0 = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar c1 = nir_scalar_chase_alu_src(cond, 1);
   nir_scalar masked;
   if (nir_scalar_is_const(c1) && nir_scalar_as_uint(c1) == 0)
      masked = c0;
   else if (nir_scalar_is_const(c0) && nir_scalar_as_uint(c0) == 0)
      masked = c1;
   else
      return false;

   uint64_t mask = 0;
   nir_scalar arg;
   if (!match_iand_const(masked, &mask, &arg) ||
       (mask & 0xffffffffu) != 0x7fffffffu)
      return false;

   const bool is_eq = (cop == nir_op_ieq);
   nir_scalar tie_arm = nir_scalar_chase_alu_src(self, is_eq ? 1 : 2);
   nir_scalar mm_arm = nir_scalar_chase_alu_src(self, is_eq ? 2 : 1);

   if (!nir_scalar_is_alu(mm_arm))
      return false;
   nir_op mop = nir_scalar_alu_op(mm_arm);
   if (mop != nir_op_fmax_agx && mop != nir_op_fmin_agx &&
       mop != nir_op_fmax && mop != nir_op_fmin)
      return false;
   const bool is_max = (mop == nir_op_fmax_agx || mop == nir_op_fmax);
   nir_scalar ma = nir_scalar_chase_alu_src(mm_arm, 0);
   nir_scalar mb = nir_scalar_chase_alu_src(mm_arm, 1);

   if (!nir_scalar_is_alu(arg) || nir_scalar_alu_op(arg) != nir_op_ior)
      return false;
   nir_scalar oa = nir_scalar_chase_alu_src(arg, 0);
   nir_scalar ob = nir_scalar_chase_alu_src(arg, 1);
   bool pair_match = (nir_scalar_equal(oa, ma) && nir_scalar_equal(ob, mb)) ||
                     (nir_scalar_equal(oa, mb) && nir_scalar_equal(ob, ma));
   if (!pair_match)
      return false;

   if (!nir_scalar_is_alu(tie_arm))
      return false;
   nir_op top = nir_scalar_alu_op(tie_arm);
   if (top != (is_max ? nir_op_iand : nir_op_ior))
      return false;
   nir_scalar ta = nir_scalar_chase_alu_src(tie_arm, 0);
   nir_scalar tb = nir_scalar_chase_alu_src(tie_arm, 1);
   bool tie_match = (nir_scalar_equal(ta, ma) && nir_scalar_equal(tb, mb)) ||
                    (nir_scalar_equal(ta, mb) && nir_scalar_equal(tb, ma));
   if (!tie_match)
      return false;

   /* The tiebreak tests raw bits, so the non-zero proof must hold for the
    * bits the hardware writes. An fadd/fmax bounded by a subnormal constant
    * can flush to +-0, so pass ftz = true and never count a subnormal bound
    * as non-zero, whatever the shader's denorm mode.
    */
   bool tie_dead =
      fp_is_nonzero(st, ma, 32, true) ||
      fp_is_nonzero(st, mb, 32, true) ||
      (is_max ? (scalar_cannot_be_neg_zero(ma, false, 0) &&
                 scalar_cannot_be_neg_zero(mb, false, 0))
              : (scalar_cannot_be_pos_zero(ma, false, 0) &&
                 scalar_cannot_be_pos_zero(mb, false, 0)));
   if (tie_dead) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_rewrite_uses(&alu->def, nir_channel(b, mm_arm.def, mm_arm.comp));
      nir_instr_remove(&alu->instr);
      return true;
   }

   const bool denorm_preserve =
      (b->shader->info.float_controls_execution_mode &
       FLOAT_CONTROLS_DENORM_PRESERVE_FP32) != 0;
   if (!denorm_preserve) {
      b->cursor = nir_before_instr(&alu->instr);
      const unsigned saved = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_instr_as_alu(nir_def_instr(mm_arm.def))->fp_math_ctrl;
      nir_def *ad = nir_channel(b, ma.def, ma.comp);
      nir_def *bd = nir_channel(b, mb.def, mb.comp);
      nir_def *td = nir_channel(b, tie_arm.def, tie_arm.comp);
      nir_def *md = nir_channel(b, mm_arm.def, mm_arm.comp);
      nir_def *res = nir_bcsel(b, nir_feq(b, ad, bd), td, md);
      b->fp_math_ctrl = saved;
      nir_def_rewrite_uses(&alu->def, res);
      nir_instr_remove(&alu->instr);
      return true;
   }
   return false;
}

/* Try to eliminate a redundant zero-guard bcsel(feq/fneu(x, 0.0), 0.0, other)
 * around fmul(a, b) (optionally wrapped in a nested zero-guard or fsat/fabs/fneg).
 *
 * 1. Always bit-exact (even under preserve_signed_zero and FTZ):
 *      bcsel(feq(x, 0.0), +0.0, fmul(x, x)) -> fmul(x, x)
 *    (and fsat/fabs(fmul(x, x))), because (+0)*(+0) == (-0)*(-0) == +0.0.
 * 2. When signed zero does not need to be preserved (nsz):
 *      bcsel(feq(x, 0.0), +-0.0, fmul(x, y)) -> fmul(x, y)
 *    whenever y is provably finite (never +-inf or NaN), and likewise when
 *    other is a nested bcsel(feq(y, 0.0), +-0.0, fmul(x, y)).
 */
static bool
try_fold_redundant_fmul_zero_guard(nir_builder *b, nir_alu_instr *alu,
                                   nir_alu_instr *cond_alu, nir_scalar x,
                                   nir_scalar zero_arm, nir_scalar other_arm,
                                   unsigned bits, struct fmulz_opt_state *st)
{
   if (alu->def.bit_size != bits || !is_float_zero_const(zero_arm, bits))
      return false;

   nir_scalar sx = strip_abs_neg_for_zero_cmp(x);
   nir_scalar mul = other_arm;

   bool unwrapped_nested = false;
   if (nir_scalar_is_alu(mul) && nir_scalar_alu_op(mul) == nir_op_bcsel) {
      nir_alu_instr *inner = nir_instr_as_alu(nir_def_instr(mul.def));
      nir_scalar icond = nir_scalar_chase_alu_src(mul, 0);
      if (nir_scalar_is_alu(icond) &&
          (nir_scalar_alu_op(icond) == nir_op_feq ||
           nir_scalar_alu_op(icond) == nir_op_fneu)) {
         nir_scalar ic0 = nir_scalar_chase_alu_src(icond, 0);
         nir_scalar ic1 = nir_scalar_chase_alu_src(icond, 1);
         if (is_float_zero_const(ic0, bits) || is_float_zero_const(ic1, bits)) {
            bool ieq = nir_scalar_alu_op(icond) == nir_op_feq;
            nir_scalar iz = nir_scalar_chase_alu_src(mul, ieq ? 1 : 2);
            nir_scalar io = nir_scalar_chase_alu_src(mul, ieq ? 2 : 1);
            if (is_float_zero_const(iz, bits) &&
                !(inner->fp_math_ctrl & nir_fp_preserve_signed_zero)) {
               mul = io;
               unwrapped_nested = true;
            }
         }
      }
   }

   bool wrapped_fneg = false;
   bool wrapped_sz_pres = false;
   if (nir_scalar_is_alu(mul) &&
       (nir_scalar_alu_op(mul) == nir_op_fsat ||
        nir_scalar_alu_op(mul) == nir_op_fneg ||
        nir_scalar_alu_op(mul) == nir_op_fabs)) {
      nir_alu_instr *walu = nir_instr_as_alu(nir_def_instr(mul.def));
      wrapped_fneg = (walu->op == nir_op_fneg);
      if (wrapped_fneg && (walu->fp_math_ctrl & nir_fp_preserve_signed_zero))
         wrapped_sz_pres = true;
      mul = nir_scalar_chase_alu_src(mul, 0);
   }

   if (!nir_scalar_is_alu(mul) || nir_scalar_alu_op(mul) != nir_op_fmul)
      return false;

   nir_alu_instr *mul_alu = nir_instr_as_alu(nir_def_instr(mul.def));
   nir_scalar ma = nir_scalar_chase_alu_src(mul, 0);
   nir_scalar mb = nir_scalar_chase_alu_src(mul, 1);
   nir_scalar sma = strip_abs_neg_for_zero_cmp(ma);
   nir_scalar smb = strip_abs_neg_for_zero_cmp(mb);

   bool redundant = false;
   if (!unwrapped_nested && !wrapped_fneg &&
       is_float_pos_zero_const(zero_arm, bits) &&
       nir_scalar_equal(ma, mb) && scalars_same_zero_set(st, ma, sx, bits)) {
      redundant = true;
   } else {
      bool sz_pres = wrapped_sz_pres ||
                     (alu->fp_math_ctrl & nir_fp_preserve_signed_zero) ||
                     (cond_alu->fp_math_ctrl & nir_fp_preserve_signed_zero) ||
                     (mul_alu->fp_math_ctrl & nir_fp_preserve_signed_zero);
      if (!sz_pres) {
         if (scalars_same_zero_set(st, sma, sx, bits) &&
             fp_is_finite(st, mb, bits))
            redundant = true;
         else if (scalars_same_zero_set(st, smb, sx, bits) &&
                  fp_is_finite(st, ma, bits))
            redundant = true;
      }
   }

   if (!redundant)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *res = nir_channel(b, other_arm.def, other_arm.comp);
   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

static bool
match_feq_zero(nir_scalar cmp, unsigned *bits_out, nir_scalar *x_out)
{
   if (!nir_scalar_is_alu(cmp) || cmp.def->num_components != 1)
      return false;
   nir_alu_instr *calu = nir_instr_as_alu(nir_def_instr(cmp.def));
   if (calu->op != nir_op_feq)
      return false;
   const unsigned bits = nir_src_bit_size(calu->src[0].src);
   if (bits != 16 && bits != 32)
      return false;
   nir_scalar c0 = nir_scalar_chase_alu_src(cmp, 0);
   nir_scalar c1 = nir_scalar_chase_alu_src(cmp, 1);
   if (is_float_zero_const(c1, bits)) {
      *bits_out = bits;
      *x_out = c0;
      return true;
   }
   if (is_float_zero_const(c0, bits)) {
      *bits_out = bits;
      *x_out = c1;
      return true;
   }
   return false;
}

static bool
try_fold_ior_fmul_zero_guard(nir_builder *b, nir_alu_instr *alu,
                             nir_alu_instr *cond_alu,
                             struct fmulz_opt_state *st)
{
   if (cond_alu->op != nir_op_ior)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   nir_scalar cond = nir_scalar_chase_alu_src(self, 0);
   nir_scalar zero_arm = nir_scalar_chase_alu_src(self, 1);
   nir_scalar other_arm = nir_scalar_chase_alu_src(self, 2);

   nir_scalar cmp0 = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar cmp1 = nir_scalar_chase_alu_src(cond, 1);
   unsigned b0 = 0, b1 = 0;
   nir_scalar x0, x1;
   if (!match_feq_zero(cmp0, &b0, &x0) || !match_feq_zero(cmp1, &b1, &x1) ||
       b0 != b1 || alu->def.bit_size != b0 || !is_float_zero_const(zero_arm, b0))
      return false;

   const unsigned bits = b0;
   nir_scalar mul = other_arm;
   bool wrapped_fneg = false;
   bool wrapped_sz_pres = false;
   if (nir_scalar_is_alu(mul) &&
       (nir_scalar_alu_op(mul) == nir_op_fsat ||
        nir_scalar_alu_op(mul) == nir_op_fneg ||
        nir_scalar_alu_op(mul) == nir_op_fabs)) {
      nir_alu_instr *walu = nir_instr_as_alu(nir_def_instr(mul.def));
      wrapped_fneg = (walu->op == nir_op_fneg);
      if (wrapped_fneg && (walu->fp_math_ctrl & nir_fp_preserve_signed_zero))
         wrapped_sz_pres = true;
      mul = nir_scalar_chase_alu_src(mul, 0);
   }

   if (!nir_scalar_is_alu(mul) || nir_scalar_alu_op(mul) != nir_op_fmul)
      return false;

   nir_alu_instr *mul_alu = nir_instr_as_alu(nir_def_instr(mul.def));
   bool sz_pres = wrapped_sz_pres ||
                  (alu->fp_math_ctrl & nir_fp_preserve_signed_zero) ||
                  (mul_alu->fp_math_ctrl & nir_fp_preserve_signed_zero);
   if (sz_pres)
      return false;

   nir_scalar ma = nir_scalar_chase_alu_src(mul, 0);
   nir_scalar mb = nir_scalar_chase_alu_src(mul, 1);
   nir_scalar sma = strip_abs_neg_for_zero_cmp(ma);
   nir_scalar smb = strip_abs_neg_for_zero_cmp(mb);
   nir_scalar sx0 = strip_abs_neg_for_zero_cmp(x0);
   nir_scalar sx1 = strip_abs_neg_for_zero_cmp(x1);

   nir_scalar p0, p1;
   if (scalars_same_zero_set(st, sx0, sma, bits) &&
       scalars_same_zero_set(st, sx1, smb, bits)) {
      p0 = mb;
      p1 = ma;
   } else if (scalars_same_zero_set(st, sx0, smb, bits) &&
              scalars_same_zero_set(st, sx1, sma, bits)) {
      p0 = ma;
      p1 = mb;
   } else {
      return false;
   }

   const bool ftz = shader_ftz(b->shader, bits);
   bool drop0 = fp_is_finite(st, p0, bits) || fp_is_nonzero(st, x0, bits, ftz);
   bool drop1 = fp_is_finite(st, p1, bits) || fp_is_nonzero(st, x1, bits, ftz);
   if (!drop0 && !drop1)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *other_def = nir_channel(b, other_arm.def, other_arm.comp);
   nir_def *res;
   if (drop0 && drop1) {
      res = other_def;
   } else {
      nir_scalar kept_cmp = drop0 ? cmp1 : cmp0;
      nir_def *zero_def = nir_channel(b, zero_arm.def, zero_arm.comp);
      res = nir_bcsel(b, nir_channel(b, kept_cmp.def, kept_cmp.comp),
                      zero_def, other_def);
   }
   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

/* On AGX3, tied fmin_agx/fmax_agx compare-selects cannot fold source fabs
 * modifiers, so the lowered fmulz/ffmaz idiom
 *
 *    bcsel(feq(fmin_agx(fabs(a), fabs(b)), 0.0), zero_arm, other_arm)
 *
 * materializes separate fabs(a), fabs(b), and fmin_agx instructions and keeps
 * their results live alongside a and b. Because minNum(a, b) == 0.0 holds iff
 * a == 0.0 || b == 0.0 for all non-negative (or NaN) IEEE-754 values, rewrite
 * the select into cascaded zero compares:
 *
 *    bcsel(feq(b, 0.0), zero_arm, bcsel(feq(a, 0.0), zero_arm, other_arm))
 *
 * Also folds redundant zero guards around fmul(x, x) and (under nsz) fmul with
 * a provably finite partner, strips redundant fabs/fneg under feq/fneu(x, 0.0),
 * folds provably non-zero comparisons, and simplifies open-coded signed-zero
 * fmin/fmax tiebreakers.
 */
static bool
opt_fmulz_abs_min_alu(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.num_components != 1)
      return false;

   struct fmulz_opt_state *st = data;

   if (try_opt_open_coded_signed_zero_fminmax(b, alu, st))
      return true;

   /* Strip redundant fabs/fneg on any zero equality comparison, or fold
    * provably non-zero comparisons. */
   if (alu->op == nir_op_feq || alu->op == nir_op_fneu) {
      const unsigned bits = nir_src_bit_size(alu->src[0].src);
      if (bits != 16 && bits != 32)
         return false;
      nir_scalar self = nir_get_scalar(&alu->def, 0);
      nir_scalar s0 = nir_scalar_chase_alu_src(self, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(self, 1);
      int var_idx = -1;
      if (is_float_zero_const(s1, bits))
         var_idx = 0;
      else if (is_float_zero_const(s0, bits))
         var_idx = 1;
      if (var_idx < 0)
         return false;
      nir_scalar orig = var_idx == 0 ? s0 : s1;
      if (fp_is_nonzero(st, orig, bits, shader_ftz(b->shader, bits))) {
         b->cursor = nir_before_instr(&alu->instr);
         nir_def_rewrite_uses(&alu->def,
                              nir_imm_bool(b, alu->op == nir_op_fneu));
         nir_instr_remove(&alu->instr);
         return true;
      }
      nir_scalar stripped = strip_abs_neg_for_zero_cmp(orig);
      if (nir_scalar_equal(orig, stripped))
         return false;
      nir_src_rewrite(&alu->src[var_idx].src, stripped.def);
      alu->src[var_idx].swizzle[0] = stripped.comp;
      return true;
   }

   if (alu->op != nir_op_bcsel)
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   nir_scalar cond = nir_scalar_chase_alu_src(self, 0);
   if (nir_scalar_is_const(cond)) {
      nir_scalar picked =
         nir_scalar_chase_alu_src(self, nir_scalar_as_bool(cond) ? 1 : 2);
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_rewrite_uses(&alu->def, nir_channel(b, picked.def, picked.comp));
      nir_instr_remove(&alu->instr);
      return true;
   }
   if (!nir_scalar_is_alu(cond) || cond.def->num_components != 1)
      return false;

   nir_alu_instr *cond_alu = nir_instr_as_alu(nir_def_instr(cond.def));
   if (cond_alu->op == nir_op_ior &&
       try_fold_ior_fmul_zero_guard(b, alu, cond_alu, st))
      return true;

   if (cond_alu->op != nir_op_feq && cond_alu->op != nir_op_fneu)
      return false;

   const unsigned bits = nir_src_bit_size(cond_alu->src[0].src);
   if (bits != 16 && bits != 32)
      return false;

   nir_scalar c0 = nir_scalar_chase_alu_src(cond, 0);
   nir_scalar c1 = nir_scalar_chase_alu_src(cond, 1);
   nir_scalar m;
   if (is_float_zero_const(c1, bits))
      m = c0;
   else if (is_float_zero_const(c0, bits))
      m = c1;
   else
      return false;

   const bool is_eq = cond_alu->op == nir_op_feq;
   nir_scalar zero_arm = nir_scalar_chase_alu_src(self, is_eq ? 1 : 2);
   nir_scalar other_arm = nir_scalar_chase_alu_src(self, is_eq ? 2 : 1);

   if (try_fold_redundant_fmul_zero_guard(b, alu, cond_alu, m, zero_arm,
                                          other_arm, bits, st))
      return true;

   if (!list_is_singular(&cond.def->uses))
      return false;

   if (!nir_scalar_is_alu(m) || m.def->num_components != 1 ||
       !list_is_singular(&m.def->uses))
      return false;

   nir_alu_instr *m_alu = nir_instr_as_alu(nir_def_instr(m.def));
   if (m_alu->op != nir_op_fmin_agx && m_alu->op != nir_op_fmin)
      return false;

   const uint64_t sign = UINT64_C(1) << (bits - 1);
   const uint64_t mask = (sign << 1) - 1;
   const uint64_t mant = (UINT64_C(1) << (bits == 16 ? 10 : 23)) - 1;
   const uint64_t exp = (sign - 1) & ~mant;
   const bool ftz = shader_ftz(b->shader, bits);

   bool has_var[2] = {false, false};
   nir_scalar vars[2] = {};
   bool always_zero = false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar s = nir_scalar_chase_alu_src(m, i);
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fabs) {
         nir_scalar inner = strip_abs_neg_for_zero_cmp(nir_scalar_chase_alu_src(s, 0));
         if (!fp_is_nonzero(st, inner, bits, ftz)) {
            has_var[i] = true;
            vars[i] = inner;
         }
      } else if (nir_scalar_is_const(s)) {
         const uint64_t w = nir_scalar_as_uint(s) & mask;
         const bool is_zero = (w & ~sign) == 0;
         const bool is_subnorm = (w & exp) == 0 && (w & mant) != 0;
         const bool is_nan = (w & exp) == exp && (w & mant) != 0;
         if (is_zero)
            always_zero = true;
         else if (is_subnorm)
            return false; /* flushes to 0 under FTZ, non-zero otherwise */
         else if (!is_nan && (w & sign))
            return false; /* negative non-zero constant */
      } else if (fp_is_nonneg_or_nan(st, s, bits)) {
         nir_scalar inner = strip_abs_neg_for_zero_cmp(s);
         if (!fp_is_nonzero(st, inner, bits, ftz)) {
            has_var[i] = true;
            vars[i] = inner;
         }
      } else {
         return false;
      }
   }

   /* Drop any abs-min zero guard whose partner in other_arm = fmul(ma, mb) is
    * provably finite (under nsz), or whose square x * x preserves +0.0. This
    * lets early pre-preamble folding collapse finite-partner guards (such as
    * u2f32 before it lowers to bit-twiddling) to 0 or 1 select without ever
    * emitting a 2-way split before CSE/preamble formation. */
   if (!always_zero && (has_var[0] || has_var[1]) &&
       is_float_zero_const(zero_arm, bits)) {
      nir_scalar mul = other_arm;
      bool wrapped_fneg = false;
      bool wrapped_sz_pres = false;
      if (nir_scalar_is_alu(mul) &&
          (nir_scalar_alu_op(mul) == nir_op_fsat ||
           nir_scalar_alu_op(mul) == nir_op_fneg ||
           nir_scalar_alu_op(mul) == nir_op_fabs)) {
         nir_alu_instr *walu = nir_instr_as_alu(nir_def_instr(mul.def));
         wrapped_fneg = (walu->op == nir_op_fneg);
         if (wrapped_fneg && (walu->fp_math_ctrl & nir_fp_preserve_signed_zero))
            wrapped_sz_pres = true;
         mul = nir_scalar_chase_alu_src(mul, 0);
      }
      if (nir_scalar_is_alu(mul) && nir_scalar_alu_op(mul) == nir_op_fmul) {
         nir_alu_instr *mul_alu = nir_instr_as_alu(nir_def_instr(mul.def));
         nir_scalar ma = nir_scalar_chase_alu_src(mul, 0);
         nir_scalar mb = nir_scalar_chase_alu_src(mul, 1);
         bool sz_pres = wrapped_sz_pres ||
                        (alu->fp_math_ctrl & nir_fp_preserve_signed_zero) ||
                        (cond_alu->fp_math_ctrl & nir_fp_preserve_signed_zero) ||
                        (m_alu->fp_math_ctrl & nir_fp_preserve_signed_zero) ||
                        (mul_alu->fp_math_ctrl & nir_fp_preserve_signed_zero);
         for (unsigned i = 0; i < 2; ++i) {
            if (!has_var[i])
               continue;
            if (!wrapped_fneg && is_float_pos_zero_const(zero_arm, bits) &&
                nir_scalar_equal(ma, mb) &&
                scalars_same_zero_set(st, ma, vars[i], bits)) {
               has_var[i] = false;
            } else if (!sz_pres) {
               if (scalars_same_zero_set(st, vars[i], ma, bits) &&
                   fp_is_finite(st, mb, bits))
                  has_var[i] = false;
               else if (scalars_same_zero_set(st, vars[i], mb, bits) &&
                        fp_is_finite(st, ma, bits))
                  has_var[i] = false;
            }
         }
      }
   }

   if (!st->split_abs_min && !always_zero &&
       has_var[0] && has_var[1] && !nir_scalar_equal(vars[0], vars[1]))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   const unsigned saved_fp_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = cond_alu->fp_math_ctrl | m_alu->fp_math_ctrl;
   nir_def *zero_def = nir_channel(b, zero_arm.def, zero_arm.comp);
   nir_def *other_def = nir_channel(b, other_arm.def, other_arm.comp);
   nir_def *res;

   if (always_zero) {
      res = zero_def;
   } else if (!has_var[0] && !has_var[1]) {
      res = other_def;
   } else if (has_var[0] && has_var[1] && !nir_scalar_equal(vars[0], vars[1])) {
      nir_def *z = nir_imm_floatN_t(b, 0.0, bits);
      nir_def *a = nir_channel(b, vars[0].def, vars[0].comp);
      nir_def *c = nir_channel(b, vars[1].def, vars[1].comp);
      nir_def *t = nir_bcsel(b, nir_feq(b, a, z), zero_def, other_def);
      res = nir_bcsel(b, nir_feq(b, c, z), zero_def, t);
   } else {
      nir_scalar u = has_var[0] ? vars[0] : vars[1];
      nir_def *z = nir_imm_floatN_t(b, 0.0, bits);
      nir_def *a = nir_channel(b, u.def, u.comp);
      res = nir_bcsel(b, nir_feq(b, a, z), zero_def, other_def);
   }
   b->fp_math_ctrl = saved_fp_ctrl;

   nir_def_rewrite_uses(&alu->def, res);
   nir_instr_remove(&alu->instr);
   return true;
}

#define MAX_MINMAX_LEAVES 8

struct minmax_leaves {
   nir_scalar v[MAX_MINMAX_LEAVES];
   unsigned count;
   unsigned abs;
   unsigned fp_math_ctrl;
};

static bool
is_abs(const nir_def *def)
{
   const nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   return alu && alu->op == nir_op_fabs && def->num_components == 1;
}

/* Whether a phi of absolute values can be the absolute value of a phi */
static bool
can_move_abs_after_phi(const nir_phi_instr *phi)
{
   const nir_block *block = phi->instr.block;
   if (block->cf_node.parent->type == nir_cf_node_loop &&
       block == nir_loop_first_block(nir_cf_node_as_loop(block->cf_node.parent)))
      return false;

   nir_foreach_phi_src(src, phi) {
      if (!is_abs(src->src.ssa))
         return false;
   }
   return true;
}

/* Whether nothing but the minimum or maximum needs the absolute value in a
 * register. Arithmetic and compares have a modifier for it. */
static bool
only_minmax_computes_abs(const nir_def *abs)
{
   unsigned minmax = 0;

   nir_foreach_use_including_if(use, abs) {
      if (nir_src_is_if(use))
         return false;

      nir_instr *user = nir_src_use_instr(use);
      if (user->type == nir_instr_type_phi) {
         if (!can_move_abs_after_phi(nir_instr_as_phi(user)))
            return false;
         continue;
      }
      if (user->type != nir_instr_type_alu)
         return false;

      switch (nir_instr_as_alu(user)->op) {
      case nir_op_fadd:
      case nir_op_fmul:
      case nir_op_ffma:
      case nir_op_flt:
      case nir_op_fge:
      case nir_op_feq:
      case nir_op_fneu:
         break;
      case nir_op_fmin:
      case nir_op_fmin_agx:
      case nir_op_fmax:
      case nir_op_fmax_agx:
         if (minmax++)
            return false;
         break;
      default:
         return false;
      }
   }
   return true;
}

/* phi(|a|, |b|) -> |phi(a, b)| */
static void
move_abs_after_phi(nir_builder *b, nir_phi_instr *phi)
{
   nir_phi_instr *inner = nir_phi_instr_create(b->shader);
   nir_def_init(&inner->instr, &inner->def, 1, phi->def.bit_size);

   nir_foreach_phi_src(src, phi) {
      nir_alu_instr *abs = nir_def_as_alu(src->src.ssa);
      b->cursor = nir_before_instr(&abs->instr);
      nir_phi_instr_add_src(inner, src->pred, nir_ssa_for_alu_src(b, abs, 0));
   }

   nir_block *block = phi->instr.block;
   nir_instr_insert_before(&phi->instr, &inner->instr);
   b->cursor = nir_after_phis(block);
   nir_def_replace(&phi->def, nir_fabs(b, &inner->def));
}

static void
move_abs_after_phis(nir_builder *b, nir_def *abs)
{
   bool progress;
   do {
      progress = false;
      nir_foreach_use(use, abs) {
         nir_instr *user = nir_src_use_instr(use);
         if (user->type == nir_instr_type_phi) {
            /* This removes the phi, which can read the value more than once */
            move_abs_after_phi(b, nir_instr_as_phi(user));
            progress = true;
            break;
         }
      }
   } while (progress);
}

/* Gather the values of a tree of minimums or maximums that nothing else reads.
 * What is computed in another block can run less often, so leave it there. */
static bool
gather_minmax_leaves(const nir_block *block, nir_scalar s, bool min,
                     struct minmax_leaves *leaves)
{
   const bool here = nir_def_block(s.def) == block;

   if (here && nir_scalar_is_alu(s) && s.def->num_components == 1 &&
       list_is_singular(&s.def->uses)) {
      nir_alu_instr *alu = nir_def_as_alu(s.def);

      if (min ? (alu->op == nir_op_fmin || alu->op == nir_op_fmin_agx)
              : (alu->op == nir_op_fmax || alu->op == nir_op_fmax_agx)) {
         leaves->fp_math_ctrl |= alu->fp_math_ctrl;
         return gather_minmax_leaves(block, nir_scalar_chase_alu_src(s, 0), min,
                                     leaves) &&
                gather_minmax_leaves(block, nir_scalar_chase_alu_src(s, 1), min,
                                     leaves);
      }
   }

   if (leaves->count == ARRAY_SIZE(leaves->v))
      return false;

   leaves->abs += here && is_abs(s.def) && only_minmax_computes_abs(s.def);
   leaves->v[leaves->count++] = s;
   return true;
}

static bool
block_in_any_loop(const nir_block *block)
{
   for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent) {
      if (p->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

/*
 * A compare-select takes modifiers on the values it compares, but not on the
 * values it selects. So a minimum of absolute values computes each of them
 * first, and
 *
 *    min(|a|, |b|, |c|, |d|) < t
 *
 * needs four instructions for them and three for the minimum. Compare each
 * value instead, which is one instruction per value:
 *
 *    |a| < t || |b| < t || |c| < t || |d| < t
 *
 * Both are false for a NaN threshold. Otherwise a NaN value does not count in
 * either: the minimum returns its other operand, and the compare is false. That
 * does not hold for "t < min(...)", which is why only the compares that are true
 * if one value passes are rewritten.
 *
 * Only do it in loops. Elsewhere it saves a few instructions once, which does not
 * pay for the registers it can take: large lighting shaders lost threads to it.
 */
static bool
opt_abs_minmax_compare(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_flt && alu->op != nir_op_fge) ||
       alu->def.num_components != 1 || alu->def.bit_size != 1 ||
       !block_in_any_loop(alu->instr.block))
      return false;

   nir_scalar self = nir_get_scalar(&alu->def, 0);
   for (unsigned i = 0; i < 2; ++i) {
      const bool min = (alu->op == nir_op_flt) == (i == 0);
      struct minmax_leaves leaves = {0};

      /* The compare of the minimum is free in a branch or a select, so a single
       * absolute value gains nothing. */
      if (!gather_minmax_leaves(alu->instr.block,
                                nir_scalar_chase_alu_src(self, i), min,
                                &leaves) ||
          leaves.abs < 2)
         continue;

      b->cursor = nir_before_instr(&alu->instr);
      const unsigned saved_fp_ctrl = b->fp_math_ctrl;
      b->fp_math_ctrl = alu->fp_math_ctrl | leaves.fp_math_ctrl;

      nir_scalar other = nir_scalar_chase_alu_src(self, 1 - i);
      nir_def *t = nir_mov_scalar(b, other);
      nir_def *any = NULL;
      for (unsigned l = 0; l < leaves.count; ++l) {
         nir_def *v = nir_mov_scalar(b, leaves.v[l]);
         nir_def *pass = i == 0 ? nir_build_alu2(b, alu->op, v, t)
                                : nir_build_alu2(b, alu->op, t, v);
         any = any ? nir_bcsel(b, pass, nir_imm_true(b), any) : pass;
      }

      b->fp_math_ctrl = saved_fp_ctrl;
      nir_def_replace(&alu->def, any);

      for (unsigned l = 0; l < leaves.count; ++l) {
         if (is_abs(leaves.v[l].def) &&
             only_minmax_computes_abs(leaves.v[l].def))
            move_abs_after_phis(b, leaves.v[l].def);
      }
      return true;
   }

   return false;
}

bool
agx_nir_opt_abs_minmax_compare(nir_shader *s)
{
   return nir_shader_alu_pass(s, opt_abs_minmax_compare,
                              nir_metadata_control_flow, NULL);
}

static bool
opt_fmulz_abs_min_impl(nir_shader *s, bool split_abs_min)
{
   bool progress = false;
   nir_function_impl *preamble = NULL;
   nir_foreach_function_impl(impl, s) {
      if (impl->function->is_entrypoint && impl->preamble) {
         preamble = impl->preamble->impl;
         break;
      }
   }
   struct preamble_slot_info *pre_slots =
      preamble ? calloc(AGX_PREAMBLE_HALF_REGS, sizeof(*pre_slots)) : NULL;

   for (unsigned iter = 0; iter < 4; ++iter) {
      bool p = false;
      if (pre_slots)
         collect_preamble_slots(s, preamble, pre_slots);

      nir_foreach_function_impl(impl, s) {
         struct fmulz_opt_state st = {
            .fp_class = nir_create_fp_analysis_state(impl),
            .preamble_slots = (impl == preamble) ? NULL : pre_slots,
            .split_abs_min = split_abs_min,
         };
         nir_builder b = nir_builder_create(impl);
         bool impl_p = false;
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type == nir_instr_type_alu)
                  impl_p |= opt_fmulz_abs_min_alu(&b, nir_instr_as_alu(instr), &st);
            }
         }
         nir_free_fp_analysis_state(&st.fp_class);
         p |= nir_progress(impl_p, impl, nir_metadata_control_flow);
      }
      if (!p)
         break;
      progress = true;
      /* Folding a vector ALU whose sources all became constant (for example
       * through a folded compare) yields a vector load_const, and the backend
       * only takes scalar ones. Rescalarize only when folding made progress,
       * so other folds leave existing constants alone.
       */
      if (nir_opt_constant_folding(s))
         nir_lower_load_const_to_scalar(s);
      nir_opt_dce(s);
   }
   free(pre_slots);
   return progress;
}

bool
agx_nir_opt_fmulz_guards_early(nir_shader *s)
{
   return opt_fmulz_abs_min_impl(s, false);
}

bool
agx_nir_opt_fmulz_abs_min(nir_shader *s)
{
   return opt_fmulz_abs_min_impl(s, true);
}
