/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/*
 * Lower packed 4x8-bit dot products ([su]dot_4x8_[iu]add and the _sat forms)
 * for AGX, which has no byte operands but multiplies 16-bit register halves,
 * each widened by its own sign, into a 32-bit addend (16x16+32 imad), and
 * adds sign-extended halves for free in iadd. NIR's generic lowering
 * extracts every byte on its own, two instructions per signed byte. Here
 * each operand is split with whole-word masks instead, so a byte lands in
 * the half the multiply reads:
 *
 *    x & 0x00ff00ff         halves x0, x2            (zero-extended bytes)
 *    (x >> 8) & 0x00ff00ff  halves x1, x3
 *    (x << 8) & 0xff00ff00  halves 256*x0, 256*x2    (exact as s16 for
 *    x & 0xff00ff00         halves 256*x1, 256*x3     signed bytes)
 */

#define EVEN_BYTES 0x00ff00ffu
#define ODD_BYTES  0xff00ff00u

static nir_def *
half(nir_builder *b, nir_def *x, unsigned i)
{
   /* Every half used here is in signed 16-bit range (bytes 0..255 or
    * 256 * -128..127), so sign extension is exact and fuses into imad/iadd.
    */
   return nir_i2i32(b, i ? nir_unpack_32_2x16_split_y(b, x)
                         : nir_unpack_32_2x16_split_x(b, x));
}

/* acc + x.lo * y.lo + x.hi * y.hi, as two multiply-adds. */
static nir_def *
mad_halves(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc)
{
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *p = nir_imul(b, half(b, x, i), half(b, y, i));
      acc = acc ? nir_iadd(b, p, acc) : p;
   }
   return acc;
}

/* (lo, hi) halves = the bytes of x, zero-extended. */
static void
split_unsigned(nir_builder *b, nir_def *x, nir_def **even, nir_def **odd)
{
   *even = nir_iand_imm(b, x, EVEN_BYTES);
   *odd = nir_iand_imm(b, nir_ushr_imm(b, x, 8), EVEN_BYTES);
}

/* (lo, hi) halves = 256 times the bytes of x as signed. */
static void
split_signed_x256(nir_builder *b, nir_def *x, nir_def **even, nir_def **odd)
{
   *even = nir_iand_imm(b, nir_ishl_imm(b, x, 8), ODD_BYTES);
   *odd = nir_iand_imm(b, x, ODD_BYTES);
}

static nir_def *
lower_udot(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc)
{
   nir_def *xe, *xo, *ye, *yo;
   split_unsigned(b, x, &xe, &xo);
   split_unsigned(b, y, &ye, &yo);
   return mad_halves(b, xo, yo, mad_halves(b, xe, ye, acc));
}

/*
 * Signed: the products of the x256 halves are 65536 * x_i * y_i. A pair
 * s = x_i*y_i + x_j*y_j lies in [-32512, 32768], so s - 1 fits in 16 bits
 * and sits exactly in the high half of 65536 * (s - 1). Two such pairs are
 * then summed by a sign-extending add, with no shift.
 */
static nir_def *
lower_sdot(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc)
{
   nir_def *xe, *xo, *ye, *yo;
   split_signed_x256(b, x, &xe, &xo);
   split_signed_x256(b, y, &ye, &yo);

   nir_def *pair[2];
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *t =
         nir_iadd_imm(b, nir_imul(b, half(b, xe, i), half(b, ye, i)), -65536);
      t = nir_iadd(b, nir_imul(b, half(b, xo, i), half(b, yo, i)), t);
      pair[i] = half(b, t, 1);
   }

   nir_def *sum = nir_iadd(b, pair[0], pair[1]);
   return acc ? nir_iadd(b, sum, nir_iadd_imm(b, acc, 2))
              : nir_iadd_imm(b, sum, 2);
}

/*
 * Mixed: signed x256 halves of x times unsigned halves of y give 256 times
 * the dot product, whose magnitude is below 2^17 * 256.
 */
static nir_def *
lower_sudot(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc)
{
   nir_def *xe, *xo, *ye, *yo;
   split_signed_x256(b, x, &xe, &xo);
   split_unsigned(b, y, &ye, &yo);
   nir_def *dot256 = mad_halves(b, xo, yo, mad_halves(b, xe, ye, NULL));
   nir_def *dot = nir_ishr_imm(b, dot256, 8);
   return acc ? nir_iadd(b, dot, acc) : dot;
}

/* Where the backend widens 16-bit imad operands first, the generic form: one
 * extract per byte. */
static nir_def *
lower_bytes(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc, bool sx,
            bool sy)
{
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *xi = sx ? nir_extract_i8_imm(b, x, i) : nir_extract_u8_imm(b, x, i);
      nir_def *yi = sy ? nir_extract_i8_imm(b, y, i) : nir_extract_u8_imm(b, y, i);
      nir_def *p = nir_imul(b, xi, yi);
      acc = acc ? nir_iadd(b, p, acc) : p;
   }
   return acc;
}

static bool
lower(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool half_operands = *(const bool *)data;
   bool sx = true, sy = true, sat = false;
   switch (alu->op) {
   case nir_op_udot_4x8_uadd_sat:
      sat = true;
      FALLTHROUGH;
   case nir_op_udot_4x8_uadd:
      sx = sy = false;
      break;
   case nir_op_sdot_4x8_iadd_sat:
      sat = true;
      FALLTHROUGH;
   case nir_op_sdot_4x8_iadd:
      break;
   case nir_op_sudot_4x8_iadd_sat:
      sat = true;
      FALLTHROUGH;
   case nir_op_sudot_4x8_iadd:
      sy = false;
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *acc = nir_ssa_for_alu_src(b, alu, 2);
   nir_def *add = sat ? NULL : acc;

   nir_def *r;
   if (!half_operands)
      r = lower_bytes(b, x, y, add, sx, sy);
   else if (!sx)
      r = lower_udot(b, x, y, add);
   else if (sy)
      r = lower_sdot(b, x, y, add);
   else
      r = lower_sudot(b, x, y, add);

   if (sat)
      r = sx ? nir_iadd_sat(b, r, acc) : nir_uadd_sat(b, r, acc);

   nir_def_replace(&alu->def, r);
   return true;
}

/* half_operands: the backend keeps 16-bit imad and iadd operands, each widened
 * by its own sign, instead of widening them into registers first. */
bool
agx_nir_lower_dot_4x8(nir_shader *shader, bool half_operands)
{
   return nir_shader_alu_pass(shader, lower, nir_metadata_control_flow,
                              &half_operands);
}
