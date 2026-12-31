/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/*
 * Lower VK_EXT_shader_float8 conversion opcodes to bit-exact NIR operations
 * matching util/float8.c:
 *  - e4m3fn2f, e5m22f
 *  - f2e4m3fn, f2e4m3fn_sat, f2e4m3fn_satfn
 *  - f2e5m2, f2e5m2_sat
 *
 * Uses integer bit manipulation for float->fp8 (and for normal/NaN/Inf
 * fp8->float, with an exact normal-range power-of-two multiply for fp8
 * subnormals), so results are independent of shader denorm or rounding modes.
 */

static nir_def *
lower_e4m3fn2f_scalar(nir_builder *b, nir_def *x)
{
   nir_def *u = nir_u2u32(b, x);
   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 24);
   nir_def *mag = nir_iand_imm(b, u, 0x7f);

   /* Normals (e in 1..15, mag in 0x08..0x7e): bias 7 -> 127 (+120). */
   nir_def *normal = nir_iadd_imm(b, nir_ishl_imm(b, mag, 20), 120u << 23);

   /* Zero and subnormals (e == 0, m in 0..7): m * 2^-9.
    * 2^-9 (0x3b000000) is a normal f32, so the product is exact even under FTZ. */
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *subnorm = nir_fmul_imm(b, nir_u2f32(b, mag), 1.0f / 512.0f);
   b->fp_math_ctrl = save;

   nir_def *is_sub = nir_ult(b, mag, nir_imm_int(b, 0x08));
   nir_def *is_nan = nir_ieq_imm(b, mag, 0x7f);

   nir_def *res = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc00000),
                            nir_bcsel(b, is_sub, subnorm, normal));
   return nir_ior(b, res, sign);
}

static nir_def *
lower_e5m22f_scalar(nir_builder *b, nir_def *x)
{
   nir_def *u = nir_u2u32(b, x);
   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 24);
   nir_def *mag = nir_iand_imm(b, u, 0x7f);

   /* Normals (e in 1..30, mag in 0x04..0x7b): bias 15 -> 127 (+112). */
   nir_def *normal = nir_iadd_imm(b, nir_ishl_imm(b, mag, 21), 112u << 23);

   /* Zero and subnormals (e == 0, m in 0..3): m * 2^-16.
    * 2^-16 (0x37800000) is a normal f32, so the product is exact even under FTZ. */
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *subnorm = nir_fmul_imm(b, nir_u2f32(b, mag), 1.0f / 65536.0f);
   b->fp_math_ctrl = save;

   nir_def *is_sub = nir_ult(b, mag, nir_imm_int(b, 0x04));
   nir_def *is_inf = nir_ieq_imm(b, mag, 0x7c);
   nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7c), mag);

   nir_def *res = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc00000),
                  nir_bcsel(b, is_inf, nir_imm_int(b, 0x7f800000),
                  nir_bcsel(b, is_sub, subnorm, normal)));
   return nir_ior(b, res, sign);
}

static nir_def *
lower_f2e4m3fn_scalar(nir_builder *b, nir_def *x, bool sat, bool satfn)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);

   /* Normal range: abs_u >= 0x3c800000 (2^-6). Shift right by 20 with RTNE. */
   nir_def *biased = nir_iadd_imm(b, abs_u, -(int32_t)(120u << 23));
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, biased, 20), 1);
   nir_def *normal_mag =
      nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, biased, 0x7ffff), lsb), 20);

   /* Subnormal range: 0x3a800000 < abs_u < 0x3c800000 (exp_raw in 117..120).
    * shift = 141 - exp_raw in 21..24; round (mant | 0x800000) >> shift RTNE. */
   nir_def *exp_raw = nir_ushr_imm(b, abs_u, 23);
   nir_def *shift = nir_isub(b, nir_imm_int(b, 141), exp_raw);
   nir_def *m = nir_ior_imm(b, nir_iand_imm(b, abs_u, 0x7fffff), 0x800000);
   nir_def *q = nir_ushr(b, m, shift);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), shift), -1);
   nir_def *rem = nir_iand(b, m, mask);
   nir_def *half = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
   nir_def *round_up = nir_ior(
      b, nir_ult(b, half, rem),
      nir_iand(b, nir_ieq(b, rem, half),
               nir_ine_imm(b, nir_iand_imm(b, q, 1), 0)));
   nir_def *sub_mag = nir_iadd(b, q, nir_b2i32(b, round_up));

   nir_def *is_zero = nir_uge(b, nir_imm_int(b, 0x3a800000), abs_u);
   nir_def *is_sub = nir_ult(b, abs_u, nir_imm_int(b, 0x3c800000));
   nir_def *mag = nir_bcsel(b, is_zero, nir_imm_int(b, 0),
                  nir_bcsel(b, is_sub, sub_mag, normal_mag));

   if (sat || satfn) {
      nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u);
      nir_def *is_inf = nir_ieq_imm(b, abs_u, 0x7f800000);
      nir_def *is_over = nir_uge(b, abs_u, nir_imm_int(b, 0x43e00000));
      nir_def *nan_cond = satfn ? nir_ior(b, is_nan, is_inf) : is_nan;
      mag = nir_bcsel(b, nan_cond, nir_imm_int(b, 0x7f),
            nir_bcsel(b, is_over, nir_imm_int(b, 0x7e), mag));
   } else {
      /* 0x43e80000 (464.0) rounds to even -> 0x7e (448.0); > 464.0 or NaN -> 0x7f. */
      nir_def *is_nan_or_over = nir_ult(b, nir_imm_int(b, 0x43e80000), abs_u);
      mag = nir_bcsel(b, is_nan_or_over, nir_imm_int(b, 0x7f), mag);
   }

   return nir_u2u8(b, nir_ior(b, sign, mag));
}

static nir_def *
lower_f2e5m2_scalar(nir_builder *b, nir_def *x, bool sat)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);

   /* Normal range: abs_u >= 0x38800000 (2^-14). Shift right by 21 with RTNE. */
   nir_def *biased = nir_iadd_imm(b, abs_u, -(int32_t)(112u << 23));
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, biased, 21), 1);
   nir_def *normal_mag =
      nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, biased, 0xfffff), lsb), 21);

   /* Subnormal range: 0x37000000 < abs_u < 0x38800000 (exp_raw in 110..112).
    * shift = 134 - exp_raw in 22..24. */
   nir_def *exp_raw = nir_ushr_imm(b, abs_u, 23);
   nir_def *shift = nir_isub(b, nir_imm_int(b, 134), exp_raw);
   nir_def *m = nir_ior_imm(b, nir_iand_imm(b, abs_u, 0x7fffff), 0x800000);
   nir_def *q = nir_ushr(b, m, shift);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), shift), -1);
   nir_def *rem = nir_iand(b, m, mask);
   nir_def *half = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
   nir_def *round_up = nir_ior(
      b, nir_ult(b, half, rem),
      nir_iand(b, nir_ieq(b, rem, half),
               nir_ine_imm(b, nir_iand_imm(b, q, 1), 0)));
   nir_def *sub_mag = nir_iadd(b, q, nir_b2i32(b, round_up));

   nir_def *is_zero = nir_uge(b, nir_imm_int(b, 0x37000000), abs_u);
   nir_def *is_sub = nir_ult(b, abs_u, nir_imm_int(b, 0x38800000));
   nir_def *mag = nir_bcsel(b, is_zero, nir_imm_int(b, 0),
                  nir_bcsel(b, is_sub, sub_mag, normal_mag));

   nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u);
   if (sat) {
      nir_def *is_over = nir_uge(b, abs_u, nir_imm_int(b, 0x47600000));
      mag = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7e),
            nir_bcsel(b, is_over, nir_imm_int(b, 0x7b), mag));
   } else {
      /* 0x47700000 (61440.0) rounds to Inf (0x7c). */
      nir_def *is_over = nir_uge(b, abs_u, nir_imm_int(b, 0x47700000));
      mag = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7e),
            nir_bcsel(b, is_over, nir_imm_int(b, 0x7c), mag));
   }

   return nir_u2u8(b, nir_ior(b, sign, mag));
}

static nir_def *
lower_e4m3fn2f16_scalar(nir_builder *b, nir_def *x)
{
   nir_def *u = nir_u2u16(b, x);

   /* With its sign moved up next to its exponent (u + (u & 0x80) carries
    * bit 7 into bit 8) and shifted left by 7, an E4M3FN value read as FP16
    * is 2^-8 times its value: the fields line up, and E4M3FN's bias 7 is
    * FP16's 15 less 8, for normals and subnormals alike. One exact multiply
    * by 2^8 gives the value; the products are FP16 normals or zero. Only
    * 0x7f/0xff, NaN, is left, as +-480. The operand of an E4M3FN subnormal
    * is an FP16 subnormal, so this needs FP16 denorms preserved.
    */
   if (!nir_is_denorm_flush_to_zero(b->shader->info.float_controls_execution_mode,
                                    16)) {
      nir_def *t = nir_iadd(b, u, nir_iand_imm(b, u, 0x80));
      unsigned save = b->fp_math_ctrl;
      b->fp_math_ctrl = nir_fp_exact;
      nir_def *v = nir_fmul_imm(b, nir_ishl_imm(b, t, 7), 256.0);
      nir_def *is_nan = nir_feq_imm(b, nir_fabs(b, v), 480.0);
      b->fp_math_ctrl = save;
      return nir_bcsel(b, is_nan, nir_imm_intN_t(b, 0x7e00, 16), v);
   }

   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 8);
   nir_def *mag = nir_iand_imm(b, u, 0x7f);

   /* Normals (e in 1..15, mag in 0x08..0x7e): bias 7 -> 15 (+8 -> +0x2000). */
   nir_def *normal = nir_iadd_imm(b, nir_ishl_imm(b, mag, 7), 0x2000);

   /* Zero and subnormals (e == 0, m in 0..7): normal = 2^-7 + m * 2^-10,
    * so fma(normal, 2.0, -2^-6) = m * 2^-9 exactly (normal f16 or +0.0,
    * immune to FTZ). */
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *subnorm = nir_ffma(b, normal,
                               nir_imm_float16(b, 2.0f),
                               nir_imm_float16(b, -1.0f / 64.0f));
   b->fp_math_ctrl = save;

   nir_def *is_sub = nir_ult(b, mag, nir_imm_intN_t(b, 0x08, 16));
   nir_def *is_nan = nir_ieq_imm(b, mag, 0x7f);

   nir_def *res = nir_bcsel(b, is_nan, nir_imm_intN_t(b, 0x7e00, 16),
                            nir_bcsel(b, is_sub, subnorm, normal));
   return nir_ior(b, res, sign);
}

static nir_def *
lower_e4m3fn2f16_packed_half(nir_builder *b, nir_def *h, bool hi_byte)
{
   /* A packed 16-bit half holds two E4M3FN bytes [lo | hi << 8]. Aligning the
    * target byte into bits [15:8] (already there for hi_byte) and taking a
    * signed right shift by 1 places the sign in bit 15 (replicated in bit 14)
    * and exponent+mantissa in bits [13:7]. Masking with 0xbf80 clears bit 14
    * and the low 7 bits, producing the exact FP16 value scaled by 2^-8 for
    * normals, subnormals, and signed zeros alike. One exact multiply by 256.0
    * restores the value, leaving only NaN (0x7f/0xff -> +-480.0) to replace
    * with qNaN. Subnormals pass through FP16 subnormals before scaling, so
    * callers guard against DenormFlushToZero(16). */
   nir_def *aligned = hi_byte ? h : nir_ishl_imm(b, h, 8);
   nir_def *sh = nir_iand_imm(b, nir_ishr_imm(b, aligned, 1), 0xbf80u);
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *v = nir_fmul_imm(b, sh, 256.0);
   nir_def *is_nan = nir_feq_imm(b, nir_fabs(b, v), 480.0);
   b->fp_math_ctrl = save;
   return nir_bcsel(b, is_nan, nir_imm_intN_t(b, 0x7e00, 16), v);
}

static nir_def *
lower_e5m22f16_scalar(nir_builder *b, nir_def *x)
{
   /* E5M2 shares FP16's 5-bit exponent (bias 15), so shifting left by 8 is
    * exact for every normal, subnormal, signed zero, infinity, and NaN.
    * Because this replaces f2f16/f2f16_rtne/f2f16_rtz with an integer shift
    * before agx_nir_lower_fp16_ftz() runs, flush E5M2 subnormals (exponent
    * bits [6:2] == 0) to signed zero when the shader declares
    * DenormFlushToZero(16). */
   nir_def *u = nir_u2u16(b, x);
   nir_def *res = nir_ishl_imm(b, u, 8);
   if (nir_is_denorm_flush_to_zero(
          b->shader->info.float_controls_execution_mode, 16)) {
      nir_def *exp_zero = nir_ieq_imm(b, nir_iand_imm(b, u, 0x7cu), 0);
      res = nir_bcsel(b, exp_zero, nir_iand_imm(b, res, 0x8000u), res);
   }
   return res;
}

static nir_def *
lower_e5m22f16_packed_half(nir_builder *b, nir_def *h, bool hi_byte)
{
   /* E5M2 shares FP16's 5-bit exponent (bias 15), so the low byte shifts left
    * by 8 directly (discarding the high byte without a mask) and the high byte
    * is already in bits [15:8] and only masks out the low byte. */
   nir_def *res = hi_byte ? nir_iand_imm(b, h, 0xff00u) : nir_ishl_imm(b, h, 8);
   if (nir_is_denorm_flush_to_zero(
          b->shader->info.float_controls_execution_mode, 16)) {
      nir_def *src = hi_byte ? h : res;
      nir_def *exp_zero = nir_ieq_imm(b, nir_iand_imm(b, src, 0x7c00u), 0);
      res = nir_bcsel(b, exp_zero, nir_iand_imm(b, src, 0x8000u), res);
   }
   return res;
}

static nir_def *
lower_f16_to_e4m3fn_scalar(nir_builder *b, nir_def *x, bool sat, bool satfn)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 8), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fff);

   /* Normal range: abs_u >= 0x2400 (2^-6). Bias 15 -> 7 (-8 -> -0x2000),
    * then drop the low 7 mantissa bits with round-to-nearest-even. */
   nir_def *biased = nir_iadd_imm(b, abs_u, -(int32_t)0x2000);
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, biased, 7), 1);
   nir_def *normal_mag = nir_ushr_imm(
      b, nir_iadd(b, nir_iadd_imm(b, biased, 0x3f), lsb), 7);

   /* Subnormal range: abs_u < 0x2400 (2^-6). Adding 2.0h (0x4000, ULP =
    * 2^-9, the E4M3FN subnormal quantum) rounds to nearest even directly into
    * bits [3:0], including carry into the smallest normal (0x08). Every input
    * >= 2^-10 is a normal FP16 and every FP16 subnormal (< 2^-14) rounds to
    * zero, so DenormFlushToZero(16) does not change the result. Callers guard
    * against RoundingModeRTZ(16). */
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *sub_mag = nir_iand_imm(b, nir_fadd_imm(b, abs_u, 2.0), 0x0f);
   b->fp_math_ctrl = save;

   nir_def *mag =
      nir_bcsel(b, nir_ult_imm(b, abs_u, 0x2400), sub_mag, normal_mag);

   if (sat || satfn) {
      nir_def *is_nan = nir_ult(b, nir_imm_intN_t(b, 0x7c00, 16), abs_u);
      nir_def *is_inf = nir_ieq_imm(b, abs_u, 0x7c00);
      nir_def *is_over = nir_uge_imm(b, abs_u, 0x5f00);
      nir_def *nan_cond = satfn ? nir_ior(b, is_nan, is_inf) : is_nan;
      mag = nir_bcsel(b, nan_cond, nir_imm_intN_t(b, 0x7f, 16),
            nir_bcsel(b, is_over, nir_imm_intN_t(b, 0x7e, 16), mag));
   } else {
      /* 0x5f40 (464.0h) rounds to even -> 0x7e (448.0); > 464.0h or NaN -> 0x7f. */
      nir_def *is_nan_or_over =
         nir_ult(b, nir_imm_intN_t(b, 0x5f40, 16), abs_u);
      mag = nir_bcsel(b, is_nan_or_over, nir_imm_intN_t(b, 0x7f, 16), mag);
   }

   return nir_u2u8(b, nir_ior(b, sign, mag));
}

static nir_def *
lower_f16_to_e5m2_scalar(nir_builder *b, nir_def *x, bool sat)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 8), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fff);

   /* Because this fuses away f2f32(x) before agx_nir_lower_fp16_ftz() runs,
    * flush FP16 subnormals (exponent bits [14:10] == 0) to zero when the
    * shader declares DenormFlushToZero(16). */
   if (nir_is_denorm_flush_to_zero(
          b->shader->info.float_controls_execution_mode, 16)) {
      abs_u = nir_bcsel(b, nir_ult_imm(b, abs_u, 0x0400),
                        nir_imm_intN_t(b, 0, 16), abs_u);
   }

   /* E5M2 shares FP16's 5-bit exponent (bias 15), so dropping the low 8
    * mantissa bits with round-to-nearest-even handles normals, subnormals
    * (including carry from subnormal to normal), and overflow to Inf (0x7c)
    * in one pure-integer path without a subnormal branch. */
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, abs_u, 8), 1);
   nir_def *mag = nir_ushr_imm(
      b, nir_iadd(b, nir_iadd_imm(b, abs_u, 0x7f), lsb), 8);
   if (sat)
      mag = nir_umin(b, mag, nir_imm_intN_t(b, 0x7b, 16));

   nir_def *is_nan = nir_ult(b, nir_imm_intN_t(b, 0x7c00, 16), abs_u);
   mag = nir_bcsel(b, is_nan, nir_imm_intN_t(b, 0x7e, 16), mag);
   return nir_u2u8(b, nir_ior(b, sign, mag));
}

/* Follow mov/vecN chains (such as those left by nir_lower_alu_to_scalar
 * before copy propagation, or by a cooperative matrix's elements moved between
 * matrices) from (def, comp) to the ALU instruction that computes it. On
 * success (*def, *comp) name the component of that instruction's result.
 */
static nir_alu_instr *
chase_scalar_src(nir_def **def, unsigned *comp)
{
   for (unsigned depth = 0; depth < 4; ++depth) {
      nir_instr *instr = nir_def_instr(*def);
      if (instr->type != nir_instr_type_alu)
         return NULL;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov) {
         *comp = alu->src[0].swizzle[*comp];
         *def = alu->src[0].src.ssa;
      } else if (nir_op_is_vec(alu->op)) {
         *def = alu->src[*comp].src.ssa;
         *comp = alu->src[*comp].swizzle[0];
      } else {
         return alu;
      }
   }

   return NULL;
}

/* Whether (def, comp) comes directly from an e4m3fn2f or e5m22f conversion,
 * and from which component of which FP8 value. */
static bool
resolve_fp8_scalar_src(nir_def *def, unsigned comp, nir_op *fp8_op,
                       nir_def **fp8_def, unsigned *fp8_comp)
{
   nir_alu_instr *alu = chase_scalar_src(&def, &comp);
   if (!alu || (alu->op != nir_op_e4m3fn2f && alu->op != nir_op_e5m22f))
      return false;

   *fp8_op = alu->op;
   *fp8_def = alu->src[0].src.ssa;
   *fp8_comp = alu->src[0].swizzle[comp];
   return true;
}

/* Whether (def, comp) comes directly from widening a 16-bit float via f2f32,
 * and from which component of which FP16 value. */
static bool
resolve_f16_scalar_src(nir_def *def, unsigned comp, nir_def **f16_def,
                       unsigned *f16_comp)
{
   nir_alu_instr *alu = chase_scalar_src(&def, &comp);
   if (!alu || alu->op != nir_op_f2f32 ||
       alu->src[0].src.ssa->bit_size != 16)
      return false;

   *f16_def = alu->src[0].src.ssa;
   *f16_comp = alu->src[0].swizzle[comp];
   return true;
}

/* The f32 conversion to E4M3FN that (def, comp) of an e4m3fn2f source comes
 * from, if any. */
static nir_alu_instr *
resolve_f2e4m3fn(nir_def *def, unsigned comp, unsigned *src_comp)
{
   nir_alu_instr *alu = chase_scalar_src(&def, &comp);
   if (!alu || (alu->op != nir_op_f2e4m3fn && alu->op != nir_op_f2e4m3fn_sat &&
                alu->op != nir_op_f2e4m3fn_satfn) ||
       alu->src[0].src.ssa->bit_size != 32)
      return NULL;

   *src_comp = alu->src[0].swizzle[comp];
   return alu;
}

/* e4m3fn2f(f2e4m3fn*(x)) for an f32 x, computed on x without going through
 * the FP8 encoding: x rounded to E4M3FN as the conversion op rounds it, as
 * f32. Bit-exact with lowering the two conversions one after the other, up
 * to the sign of a NaN.
 *
 * The magnitude is rounded and the sign put back last. The saturating ops
 * first clamp it to 448, which rounds to itself, as do infinity and every
 * finite value from 448 on. Normals (>= 2^-6) keep 3 mantissa bits, rounded
 * to nearest even on the f32 bits; the carry may reach the exponent.
 * Subnormals and zero are multiples of 2^-9: adding 2^14, whose ulp is 2^-9,
 * rounds to one, nearest even, and subtracting it again is exact. Then NaN,
 * and |x| > 464 without saturation, give NaN, as does infinity for _satfn.
 */
static nir_def *
round_trip_e4m3fn_scalar(nir_builder *b, nir_def *x, nir_op op)
{
   nir_def *sign = nir_iand_imm(b, x, 0x80000000);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);
   nir_def *a = op == nir_op_f2e4m3fn
                   ? abs_u
                   : nir_umin(b, abs_u, nir_imm_int(b, 0x43e00000));

   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, a, 20), 1);
   nir_def *normal =
      nir_iand_imm(b, nir_iadd(b, nir_iadd_imm(b, a, 0x7ffff), lsb), 0xfff00000);

   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *subnorm =
      nir_fadd_imm(b, nir_fadd_imm(b, a, 16384.0f), -16384.0f);
   b->fp_math_ctrl = save;

   nir_def *to_nan =
      op == nir_op_f2e4m3fn       ? nir_ult(b, nir_imm_int(b, 0x43e80000), abs_u)
      : op == nir_op_f2e4m3fn_sat ? nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u)
                                  : nir_uge_imm(b, abs_u, 0x7f800000);
   nir_def *res = nir_bcsel(b, nir_ult_imm(b, a, 0x3c800000), subnorm, normal);
   res = nir_bcsel(b, to_nan, nir_imm_int(b, 0x7fc00000), res);
   return nir_ior(b, res, sign);
}

static bool
is_e4m3fn_round_trip(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_e4m3fn2f || alu->def.bit_size != 32)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      unsigned src_comp;
      if (!resolve_f2e4m3fn(alu->src[0].src.ssa, alu->src[0].swizzle[c],
                            &src_comp))
         return false;
   }

   return true;
}

static nir_def *
lower_e4m3fn_round_trip(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < n; ++c) {
      unsigned src_comp;
      nir_alu_instr *conv = resolve_f2e4m3fn(alu->src[0].src.ssa,
                                             alu->src[0].swizzle[c], &src_comp);
      comps[c] = round_trip_e4m3fn_scalar(
         b, nir_channel(b, conv->src[0].src.ssa, src_comp), conv->op);
   }

   return nir_vec(b, comps, n);
}

static bool
is_fp8_to_f16_op(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_f2f16 && alu->op != nir_op_f2f16_rtne &&
       alu->op != nir_op_f2f16_rtz)
      return false;

   if (alu->src[0].src.ssa->bit_size != 32)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_op fp8_op;
      nir_def *fp8_def;
      unsigned fp8_comp;
      if (!resolve_fp8_scalar_src(alu->src[0].src.ssa, alu->src[0].swizzle[c],
                                  &fp8_op, &fp8_def, &fp8_comp))
         return false;
   }

   return true;
}

/* Whether an 8-bit FP8 scalar (def, comp) is extracted from a packed 16-bit
 * half or 32-bit word (u2u8/i2i8 of a half or shifted half/word, extract_u8/i8,
 * ubitfield_extract/ibitfield_extract, or unpack_32_4x8). On success, *half_out
 * is the 16-bit half holding the byte and *hi_byte_out indicates bits [15:8]. */
static bool
resolve_packed_fp8_half_src(nir_builder *b, nir_def *def, unsigned comp,
                            nir_def **half_out, bool *hi_byte_out)
{
   nir_alu_instr *alu = chase_scalar_src(&def, &comp);
   if (!alu)
      return false;

   if (alu->op == nir_op_unpack_32_4x8 && comp < 4 &&
       alu->src[0].src.ssa->bit_size == 32) {
      nir_def *w = nir_channel(b, alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      *half_out = comp < 2 ? nir_unpack_32_2x16_split_x(b, w)
                           : nir_unpack_32_2x16_split_y(b, w);
      *hi_byte_out = (comp & 1) != 0;
      return true;
   }

   if (alu->op != nir_op_u2u8 && alu->op != nir_op_i2i8)
      return false;

   nir_def *sdef = alu->src[0].src.ssa;
   unsigned scomp = alu->src[0].swizzle[comp];
   if (sdef->bit_size != 16 && sdef->bit_size != 32)
      return false;

   nir_alu_instr *salu = chase_scalar_src(&sdef, &scomp);
   if (salu && salu->op == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         if (nir_src_is_const(salu->src[i].src)) {
            uint64_t mask = nir_src_comp_as_uint(salu->src[i].src,
                                                 salu->src[i].swizzle[scomp]);
            if ((mask & 0xffu) == 0xffu) {
               sdef = salu->src[1 - i].src.ssa;
               scomp = salu->src[1 - i].swizzle[scomp];
               salu = chase_scalar_src(&sdef, &scomp);
               break;
            }
         }
      }
   }

   if (sdef->bit_size == 16) {
      if (salu && (salu->op == nir_op_ushr || salu->op == nir_op_ishr) &&
          nir_src_is_const(salu->src[1].src) &&
          (nir_src_comp_as_uint(salu->src[1].src,
                                salu->src[1].swizzle[scomp]) & 15u) == 8u) {
         *half_out =
            nir_channel(b, salu->src[0].src.ssa, salu->src[0].swizzle[scomp]);
         *hi_byte_out = true;
         return true;
      }
      if (salu &&
          (salu->op == nir_op_extract_u8 || salu->op == nir_op_extract_i8) &&
          nir_src_is_const(salu->src[1].src)) {
         uint64_t idx = nir_src_comp_as_uint(salu->src[1].src,
                                             salu->src[1].swizzle[scomp]);
         if (idx <= 1) {
            *half_out = nir_channel(b, salu->src[0].src.ssa,
                                    salu->src[0].swizzle[scomp]);
            *hi_byte_out = idx == 1;
            return true;
         }
      }
      if (salu &&
          (salu->op == nir_op_ubitfield_extract ||
           salu->op == nir_op_ibitfield_extract) &&
          nir_src_is_const(salu->src[1].src) &&
          nir_src_is_const(salu->src[2].src)) {
         uint64_t off = nir_src_comp_as_uint(salu->src[1].src,
                                             salu->src[1].swizzle[scomp]);
         uint64_t bits = nir_src_comp_as_uint(salu->src[2].src,
                                              salu->src[2].swizzle[scomp]);
         if ((off == 0 || off == 8) && bits >= 8) {
            *half_out = nir_channel(b, salu->src[0].src.ssa,
                                    salu->src[0].swizzle[scomp]);
            *hi_byte_out = off == 8;
            return true;
         }
      }
      if (salu && (salu->op == nir_op_u2u16 || salu->op == nir_op_i2i16) &&
          salu->src[0].src.ssa->bit_size == 8)
         return false;
      *half_out = nir_channel(b, sdef, scomp);
      *hi_byte_out = false;
      return true;
   }

   if (salu && (salu->op == nir_op_ushr || salu->op == nir_op_ishr) &&
       nir_src_is_const(salu->src[1].src)) {
      uint64_t sh = nir_src_comp_as_uint(salu->src[1].src,
                                         salu->src[1].swizzle[scomp]) & 31u;
      if (sh == 8 || sh == 16 || sh == 24) {
         nir_def *w =
            nir_channel(b, salu->src[0].src.ssa, salu->src[0].swizzle[scomp]);
         *half_out = sh < 16 ? nir_unpack_32_2x16_split_x(b, w)
                             : nir_unpack_32_2x16_split_y(b, w);
         *hi_byte_out = (sh == 8 || sh == 24);
         return true;
      }
   }
   if (salu &&
       (salu->op == nir_op_extract_u8 || salu->op == nir_op_extract_i8) &&
       nir_src_is_const(salu->src[1].src)) {
      uint64_t idx =
         nir_src_comp_as_uint(salu->src[1].src, salu->src[1].swizzle[scomp]);
      if (idx <= 3) {
         nir_def *w =
            nir_channel(b, salu->src[0].src.ssa, salu->src[0].swizzle[scomp]);
         *half_out = idx < 2 ? nir_unpack_32_2x16_split_x(b, w)
                             : nir_unpack_32_2x16_split_y(b, w);
         *hi_byte_out = (idx & 1) != 0;
         return true;
      }
   }
   if (salu &&
       (salu->op == nir_op_ubitfield_extract ||
        salu->op == nir_op_ibitfield_extract) &&
       nir_src_is_const(salu->src[1].src) &&
       nir_src_is_const(salu->src[2].src)) {
      uint64_t off =
         nir_src_comp_as_uint(salu->src[1].src, salu->src[1].swizzle[scomp]);
      uint64_t bits =
         nir_src_comp_as_uint(salu->src[2].src, salu->src[2].swizzle[scomp]);
      if ((off == 0 || off == 8 || off == 16 || off == 24) && bits >= 8) {
         nir_def *w =
            nir_channel(b, salu->src[0].src.ssa, salu->src[0].swizzle[scomp]);
         *half_out = off < 16 ? nir_unpack_32_2x16_split_x(b, w)
                              : nir_unpack_32_2x16_split_y(b, w);
         *hi_byte_out = (off == 8 || off == 24);
         return true;
      }
   }
   if (salu && (salu->op == nir_op_u2u32 || salu->op == nir_op_i2i32) &&
       salu->src[0].src.ssa->bit_size == 8)
      return false;
   nir_def *w = nir_channel(b, sdef, scomp);
   *half_out = nir_unpack_32_2x16_split_x(b, w);
   *hi_byte_out = false;
   return true;
}

static nir_def *
lower_fp8_to_f16_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   const bool ftz16 = nir_is_denorm_flush_to_zero(
      b->shader->info.float_controls_execution_mode, 16);

   for (unsigned c = 0; c < n; ++c) {
      nir_op fp8_op;
      nir_def *fp8_def;
      unsigned fp8_comp;
      bool ok = resolve_fp8_scalar_src(alu->src[0].src.ssa,
                                       alu->src[0].swizzle[c], &fp8_op,
                                       &fp8_def, &fp8_comp);
      assert(ok);
      (void)ok;
      nir_def *half = NULL;
      bool hi_byte = false;
      if ((fp8_op == nir_op_e5m22f || !ftz16) &&
          resolve_packed_fp8_half_src(b, fp8_def, fp8_comp, &half, &hi_byte)) {
         if (fp8_op == nir_op_e4m3fn2f)
            comps[c] = lower_e4m3fn2f16_packed_half(b, half, hi_byte);
         else
            comps[c] = lower_e5m22f16_packed_half(b, half, hi_byte);
         continue;
      }
      nir_def *sc = nir_channel(b, fp8_def, fp8_comp);
      if (fp8_op == nir_op_e4m3fn2f)
         comps[c] = lower_e4m3fn2f16_scalar(b, sc);
      else
         comps[c] = lower_e5m22f16_scalar(b, sc);
   }

   return nir_vec(b, comps, n);
}

static bool
is_f16_to_fp8_op(const nir_instr *instr, const void *data)
{
   const bool allow_e4m3 = *(const bool *)data;

   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn:
      if (!allow_e4m3)
         return false;
      break;
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat:
      break;
   default:
      return false;
   }

   if (alu->src[0].src.ssa->bit_size != 32)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_def *f16_def;
      unsigned f16_comp;
      if (!resolve_f16_scalar_src(alu->src[0].src.ssa, alu->src[0].swizzle[c],
                                  &f16_def, &f16_comp))
         return false;
   }

   return true;
}

static nir_def *
lower_f16_to_fp8_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < n; ++c) {
      nir_def *f16_def;
      unsigned f16_comp;
      bool ok = resolve_f16_scalar_src(alu->src[0].src.ssa,
                                       alu->src[0].swizzle[c], &f16_def,
                                       &f16_comp);
      assert(ok);
      (void)ok;
      nir_def *sc = nir_channel(b, f16_def, f16_comp);
      switch (alu->op) {
      case nir_op_f2e4m3fn:
         comps[c] = lower_f16_to_e4m3fn_scalar(b, sc, false, false);
         break;
      case nir_op_f2e4m3fn_sat:
         comps[c] = lower_f16_to_e4m3fn_scalar(b, sc, true, false);
         break;
      case nir_op_f2e4m3fn_satfn:
         comps[c] = lower_f16_to_e4m3fn_scalar(b, sc, false, true);
         break;
      case nir_op_f2e5m2:
         comps[c] = lower_f16_to_e5m2_scalar(b, sc, false);
         break;
      case nir_op_f2e5m2_sat:
         comps[c] = lower_f16_to_e5m2_scalar(b, sc, true);
         break;
      default:
         UNREACHABLE("unexpected opcode");
      }
   }

   return nir_vec(b, comps, n);
}

static bool
is_float8_op(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_e4m3fn2f:
   case nir_op_e5m22f:
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn:
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat:
      return true;
   default:
      return false;
   }
}

static nir_def *
lower_float8_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < n; ++c) {
      nir_def *sc = nir_channel(b, src, c);
      switch (alu->op) {
      case nir_op_e4m3fn2f:
         comps[c] = lower_e4m3fn2f_scalar(b, sc);
         break;
      case nir_op_e5m22f:
         comps[c] = lower_e5m22f_scalar(b, sc);
         break;
      case nir_op_f2e4m3fn:
         comps[c] = lower_f2e4m3fn_scalar(b, sc, false, false);
         break;
      case nir_op_f2e4m3fn_sat:
         comps[c] = lower_f2e4m3fn_scalar(b, sc, true, false);
         break;
      case nir_op_f2e4m3fn_satfn:
         comps[c] = lower_f2e4m3fn_scalar(b, sc, false, true);
         break;
      case nir_op_f2e5m2:
         comps[c] = lower_f2e5m2_scalar(b, sc, false);
         break;
      case nir_op_f2e5m2_sat:
         comps[c] = lower_f2e5m2_scalar(b, sc, true);
         break;
      default:
         UNREACHABLE("unexpected opcode");
      }
   }

   return nir_vec(b, comps, n);
}

bool
agx_nir_lower_float8(nir_shader *shader)
{
   /* First the values that only went through FP8 to be rounded, such as
    * quantized activations read back as the next layer's input; then the
    * conversions to f16 that are left. The round trip rounds subnormals with
    * f32 adds, which RoundingModeRTZ(32) would make truncate, while the
    * conversion rounds to nearest even in every mode.
    */
   bool progress = false;
   if (!nir_is_rounding_mode_rtz(shader->info.float_controls_execution_mode,
                                 32)) {
      progress = nir_shader_lower_instructions(shader, is_e4m3fn_round_trip,
                                               lower_e4m3fn_round_trip, NULL);
   }
   progress |= nir_shader_lower_instructions(shader, is_fp8_to_f16_op,
                                             lower_fp8_to_f16_op, NULL);
   const bool allow_f16_e4m3 =
      !nir_is_rounding_mode_rtz(shader->info.float_controls_execution_mode, 16);
   progress |= nir_shader_lower_instructions(shader, is_f16_to_fp8_op,
                                             lower_f16_to_fp8_op,
                                             (void *)&allow_f16_e4m3);
   if (progress)
      nir_opt_dce(shader);

   progress |= nir_shader_lower_instructions(shader, is_float8_op,
                                             lower_float8_op, NULL);
   return progress;
}
