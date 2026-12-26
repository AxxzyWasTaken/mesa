/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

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

/*
 * Each sudot_4x8 term's scaled dot256 lies in [-33,423,360, +33,162,240], so
 * up to 64 chained terms accumulate directly in signed 32-bit integer range
 * ([-2,139,095,040, +2,122,383,360]) without overflow, sharing a single >> 8
 * and accumulator add.
 */
#define MAX_SUDOT_CHAIN_CHUNK 64u

/*
 * Each sdot_4x8 term carries a +2 bias across its two pairs; chunking at 127
 * terms keeps 2 * chunk (<= 254) inside AGX's 8-bit inline immediate.
 */
#define MAX_SDOT_CHAIN_CHUNK 127u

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

   if (!acc) {
      nir_def *pair[2];
      for (unsigned i = 0; i < 2; ++i) {
         nir_def *t = nir_iadd_imm(
            b, nir_imul(b, half(b, xe, i), half(b, ye, i)), -65536);
         t = nir_iadd(b, nir_imul(b, half(b, xo, i), half(b, yo, i)), t);
         pair[i] = half(b, t, 1);
      }
      return nir_iadd_imm(b, nir_iadd(b, pair[0], pair[1]), 2);
   }

   /* Accumulate pair 0 before computing pair 1 so pair 0's 32-bit temporary
    * dies before pair 1 is formed. */
   acc = nir_iadd_imm(b, acc, 2);
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *t =
         nir_iadd_imm(b, nir_imul(b, half(b, xe, i), half(b, ye, i)), -65536);
      t = nir_iadd(b, nir_imul(b, half(b, xo, i), half(b, yo, i)), t);
      acc = nir_iadd(b, acc, half(b, t, 1));
   }
   return acc;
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
is_chainable_dot_op(nir_op op)
{
   return op == nir_op_sudot_4x8_iadd || op == nir_op_sdot_4x8_iadd;
}

static nir_alu_instr *
chain_next(const nir_alu_instr *alu)
{
   if (!is_chainable_dot_op(alu->op) || alu->def.num_components != 1 ||
       !list_is_singular(&alu->def.uses))
      return NULL;

   nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return NULL;

   nir_instr *parent = nir_src_use_instr(use);
   if (parent->type != nir_instr_type_alu ||
       parent->block != alu->instr.block)
      return NULL;

   nir_alu_instr *next = nir_instr_as_alu(parent);
   if (next->op != alu->op || next->def.num_components != 1 ||
       use != &next->src[2].src || next->src[2].swizzle[0] != 0)
      return NULL;

   return next;
}

static nir_alu_instr *
chain_prev(const nir_alu_instr *alu)
{
   if (!is_chainable_dot_op(alu->op) || alu->def.num_components != 1 ||
       alu->src[2].swizzle[0] != 0)
      return NULL;

   nir_instr *def_instr = nir_def_instr(alu->src[2].src.ssa);
   if (def_instr->type != nir_instr_type_alu ||
       def_instr->block != alu->instr.block)
      return NULL;

   nir_alu_instr *prev = nir_instr_as_alu(def_instr);
   return chain_next(prev) == alu ? prev : NULL;
}

static void
lower_sudot_chain(nir_builder *b, nir_alu_instr **chain, unsigned len)
{
   nir_alu_instr *first = chain[0];
   const bool acc_is_const = nir_src_is_const(first->src[2].src);
   const uint32_t acc_const =
      acc_is_const
         ? nir_src_comp_as_uint(first->src[2].src, first->src[2].swizzle[0])
         : 0;

   b->cursor = nir_before_instr(&first->instr);
   nir_def *acc =
      (acc_is_const && acc_const == 0) ? NULL : nir_ssa_for_alu_src(b, first, 2);

   for (unsigned start = 0; start < len;) {
      const unsigned chunk = MIN2(MAX_SUDOT_CHAIN_CHUNK, len - start);
      nir_def *sum256 = NULL;

      for (unsigned i = 0; i < chunk; ++i) {
         nir_alu_instr *cur = chain[start + i];
         b->cursor = nir_before_instr(&cur->instr);
         nir_def *x = nir_ssa_for_alu_src(b, cur, 0);
         nir_def *y = nir_ssa_for_alu_src(b, cur, 1);
         nir_def *xe, *xo, *ye, *yo;
         split_signed_x256(b, x, &xe, &xo);
         split_unsigned(b, y, &ye, &yo);
         sum256 = mad_halves(b, xo, yo, mad_halves(b, xe, ye, sum256));
      }

      nir_def *dot = nir_ishr_imm(b, sum256, 8);
      acc = acc ? nir_iadd(b, dot, acc) : dot;
      start += chunk;
   }

   nir_def_rewrite_uses(&chain[len - 1]->def, acc);
   for (unsigned i = len; i-- > 0;)
      nir_instr_remove(&chain[i]->instr);
}

static void
lower_sdot_chain(nir_builder *b, nir_alu_instr **chain, unsigned len)
{
   nir_alu_instr *first = chain[0];
   const bool acc_is_const = nir_src_is_const(first->src[2].src);
   const uint32_t acc_const =
      acc_is_const
         ? nir_src_comp_as_uint(first->src[2].src, first->src[2].swizzle[0])
         : 0;

   b->cursor = nir_before_instr(&first->instr);
   nir_def *acc = acc_is_const ? NULL : nir_ssa_for_alu_src(b, first, 2);
   uint32_t pending_const = acc_is_const ? acc_const : 0;

   for (unsigned start = 0; start < len;) {
      const unsigned chunk = MIN2(MAX_SDOT_CHAIN_CHUNK, len - start);
      if (acc) {
         b->cursor = nir_before_instr(&chain[start]->instr);
         acc = nir_iadd_imm(b, acc, 2u * chunk);
      } else {
         pending_const += 2u * chunk;
      }

      for (unsigned i = 0; i < chunk; ++i) {
         nir_alu_instr *cur = chain[start + i];
         b->cursor = nir_before_instr(&cur->instr);
         nir_def *x = nir_ssa_for_alu_src(b, cur, 0);
         nir_def *y = nir_ssa_for_alu_src(b, cur, 1);
         nir_def *xe, *xo, *ye, *yo;
         split_signed_x256(b, x, &xe, &xo);
         split_signed_x256(b, y, &ye, &yo);

         if (!acc) {
            /* First term with constant acc_init: add both signed 16-bit pairs
             * into a 32-bit accumulator so we never emit iadd(h16, #imm),
             * which M5/G18G must widen. */
            nir_def *pair[2];
            for (unsigned p = 0; p < 2; ++p) {
               nir_def *t = nir_iadd_imm(
                  b, nir_imul(b, half(b, xe, p), half(b, ye, p)), -65536);
               t = nir_iadd(b, nir_imul(b, half(b, xo, p), half(b, yo, p)), t);
               pair[p] = half(b, t, 1);
            }
            acc = nir_iadd(b, pair[0], pair[1]);
         } else {
            /* Accumulate pair 0 before forming pair 1 so pair 0's 32-bit
             * temporary dies immediately instead of overlapping pair 1. */
            for (unsigned p = 0; p < 2; ++p) {
               nir_def *t = nir_iadd_imm(
                  b, nir_imul(b, half(b, xe, p), half(b, ye, p)), -65536);
               t = nir_iadd(b, nir_imul(b, half(b, xo, p), half(b, yo, p)), t);
               acc = nir_iadd(b, acc, half(b, t, 1));
            }
         }
      }

      if (pending_const != 0) {
         acc = nir_iadd_imm(b, acc, pending_const);
         pending_const = 0;
      }
      start += chunk;
   }

   nir_def_rewrite_uses(&chain[len - 1]->def, acc);
   for (unsigned i = len; i-- > 0;)
      nir_instr_remove(&chain[i]->instr);
}

static bool
lower_single(nir_builder *b, nir_alu_instr *alu, bool half_operands)
{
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
   const bool zero_acc =
      !sat && nir_src_is_const(alu->src[2].src) &&
      nir_src_comp_as_uint(alu->src[2].src, alu->src[2].swizzle[0]) == 0;
   nir_def *add = (sat || zero_acc) ? NULL : acc;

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

static bool
lower_impl(nir_function_impl *impl, bool half_operands)
{
   nir_builder b = nir_builder_create(impl);
   struct util_dynarray chain = UTIL_DYNARRAY_INIT;
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (half_operands && is_chainable_dot_op(alu->op)) {
            if (chain_next(alu) != NULL)
               continue;

            nir_alu_instr *prev = chain_prev(alu);
            if (prev != NULL) {
               util_dynarray_clear(&chain);
               for (nir_alu_instr *cur = alu; cur != NULL;
                    cur = chain_prev(cur))
                  util_dynarray_append(&chain, cur);

               nir_alu_instr **nodes = chain.data;
               const unsigned len =
                  util_dynarray_num_elements(&chain, nir_alu_instr *);
               for (unsigned i = 0; i < len / 2; ++i) {
                  nir_alu_instr *tmp = nodes[i];
                  nodes[i] = nodes[len - 1 - i];
                  nodes[len - 1 - i] = tmp;
               }

               if (alu->op == nir_op_sudot_4x8_iadd)
                  lower_sudot_chain(&b, nodes, len);
               else
                  lower_sdot_chain(&b, nodes, len);
               progress = true;
               continue;
            }
         }

         progress |= lower_single(&b, alu, half_operands);
      }
   }

   util_dynarray_fini(&chain);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* half_operands: the backend keeps 16-bit imad and iadd operands, each widened
 * by its own sign, instead of widening them into registers first. */
bool
agx_nir_lower_dot_4x8(nir_shader *shader, bool half_operands)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      progress |= lower_impl(impl, half_operands);
   }
   return progress;
}
