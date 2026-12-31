/* SPDX-License-Identifier: MIT */
#pragma once
#include "agx3_uniform_integer.h"
#include "agx_compiler.h"
#include "util/u_debug.h"

/* Shared pre/post-RA domain check: preserve only encodable uniform operands. */
static inline bool
agx3_uniform_integer_for_encoding_ext(enum agx_isa_encoding enc,
                                      bool emit_agx3d, const agx_instr *I,
                                      bool post_ra,
                                      struct agx3_uniform_integer_desc *d)
{
   if (enc != AGX_ISA_ENCODING_AGX3B && enc != AGX_ISA_ENCODING_AGX3C)
      return false;

   const unsigned gprs = enc == AGX_ISA_ENCODING_AGX3C
                            ? AGX3_UNIFORM_INTEGER_M5_GPRS
                            : AGX3_UNIFORM_INTEGER_GPRS;
   const bool sat_iadd =
      I->saturate && enc == AGX_ISA_ENCODING_AGX3C && emit_agx3d &&
      I->op == AGX_OPCODE_IADD && I->dest[0].size == AGX_SIZE_32 &&
      I->shift == 0;
   if ((I->op != AGX_OPCODE_IADD && I->op != AGX_OPCODE_IMAD &&
        I->op != AGX_OPCODE_BITOP) ||
       I->nr_dests != 1 || (I->saturate && !sat_iadd) || I->dest[0].memory ||
       agx_channels(I->dest[0]) != 1 ||
       (I->dest[0].size != AGX_SIZE_16 && I->dest[0].size != AGX_SIZE_32) ||
       I->dest[0].type != (post_ra ? AGX_INDEX_REGISTER : AGX_INDEX_NORMAL))
      return false;

   if (post_ra &&
       (I->dest[0].value >= gprs ||
        (I->dest[0].size == AGX_SIZE_32 && (I->dest[0].value & 1))))
      return false;

   const unsigned count = I->op == AGX_OPCODE_IMAD ? 3 : 2;
   if (I->nr_srcs != count)
      return false;
   *d = (struct agx3_uniform_integer_desc){
      .half = I->dest[0].size == AGX_SIZE_16,
      .dest_cache = post_ra && I->dest[0].cache,
      .saturate = sat_iadd,
      .dest = (uint16_t)(post_ra ? I->dest[0].value : 0),
   };
   unsigned order[3] = {0, 1, 2};
   if (I->op == AGX_OPCODE_IADD) {
      if (I->src[0].neg)
         return false;
      d->op = I->src[1].neg ? AGX3_UI_SUB : AGX3_UI_ADD;
      d->shift = I->shift;
   } else if (I->op == AGX_OPCODE_IMAD) {
      if (I->shift)
         return false;
      d->op = AGX3_UI_MAD;
   } else {
      switch (I->truth_table) {
      case 0x8:
         d->op = AGX3_UI_AND;
         break;
      case 0xe:
         d->op = AGX3_UI_OR;
         break;
      case 0x6:
         d->op = AGX3_UI_XOR;
         break;
      case 0x7:
         d->op = AGX3_UI_NAND;
         break;
      case 0x1:
         d->op = AGX3_UI_NOR;
         break;
      case 0x2:
         d->op = AGX3_UI_ANDC;
         break;
      case 0x4:
         d->op = AGX3_UI_ANDC;
         order[0] = 1;
         order[1] = 0;
         break;
      default:
         return false;
      }
   }

   /* On AGX3D, widening 16x16->32 IMAD admits a 32-bit uniform addend
    * (`imadd32` with f24=1, f39=1, f54=2 and f28/f43 sign-extend bits). */
   const enum agx_index_type reg_type =
      post_ra ? AGX_INDEX_REGISTER : AGX_INDEX_NORMAL;
   const bool narrow_imad_u32 =
      enc == AGX_ISA_ENCODING_AGX3C && emit_agx3d &&
      I->op == AGX_OPCODE_IMAD && I->dest[0].size == AGX_SIZE_32 &&
      I->src[0].type == reg_type && I->src[0].size == AGX_SIZE_16 &&
      I->src[1].type == reg_type && I->src[1].size == AGX_SIZE_16 &&
      I->src[2].type == AGX_INDEX_UNIFORM && I->src[2].size == AGX_SIZE_32;

   /* On AGX3D, `iadd32 d32, u16.abs, #0` zero-extends a 16-bit uniform
    * directly into a 32-bit GPR in one instruction (f23=3, f24=1, f38=1). */
   const bool zext_u16_iadd =
      enc == AGX_ISA_ENCODING_AGX3C && emit_agx3d &&
      I->op == AGX_OPCODE_IADD && !I->saturate && I->shift == 0 &&
      I->dest[0].size == AGX_SIZE_32 &&
      I->src[0].type == AGX_INDEX_UNIFORM && I->src[0].size == AGX_SIZE_16 &&
      I->src[0].abs && !I->src[0].neg &&
      I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value == 0 &&
      !I->src[1].abs && !I->src[1].neg;

   bool sat_unsigned = false;
   if (sat_iadd) {
      const bool i0 = I->src[0].type == AGX_INDEX_IMMEDIATE;
      const bool i1 = I->src[1].type == AGX_INDEX_IMMEDIATE;
      if (i0 && i1)
         return false;
      if (!i0 && !i1 && I->src[0].abs != I->src[1].abs)
         return false;
      sat_unsigned = i0 ? I->src[1].abs : I->src[0].abs;
   }

   for (unsigned i = 0; i < count; ++i) {
      const unsigned s = order[i];
      const agx_index src = I->src[s];
      const bool narrow_mul = narrow_imad_u32 && i < 2;
      const bool narrow_uni = zext_u16_iadd && i == 0;
      const bool imm =
         src.type == AGX_INDEX_IMMEDIATE &&
         src.value <= (sat_iadd && !sat_unsigned ? 127u : 255u);
      if (src.memory || (src.abs && !narrow_mul && !narrow_uni && !sat_iadd) ||
          (src.neg && !(I->op == AGX_OPCODE_IADD && s == 1)) ||
          (post_ra && src.kill) || (src.cache && src.discard) ||
          agx_channels(src) != 1 ||
          (!imm && !narrow_mul && !narrow_uni && src.size != I->dest[0].size))
         return false;
      if (imm) {
         d->src[i].kind = AGX3_UI_IMMEDIATE;
         d->src[i].value = src.value;
         d->src[i].sign_extend = sat_iadd && !sat_unsigned;
      } else if (src.type == AGX_INDEX_UNIFORM) {
         const bool src_half = d->half || narrow_uni;
         if (src.value >= 512 || (!src_half && (src.value & 1)) || src.cache ||
             src.discard)
            return false;
         d->src[i].kind = AGX3_UI_UNIFORM;
         d->src[i].value = src.value;
         d->src[i].half = narrow_uni;
         d->src[i].sign_extend = sat_iadd && !sat_unsigned;
      } else if (src.type == reg_type) {
         const bool src_half = d->half || narrow_mul;
         if (post_ra && (src.value >= gprs ||
                         (!src_half && (src.value & 1))))
            return false;
         d->src[i].kind = AGX3_UI_REGISTER;
         d->src[i].value = post_ra ? src.value : 0;
         d->src[i].cache = post_ra && src.cache;
         d->src[i].discard = post_ra && src.discard;
         d->src[i].half = narrow_mul;
         d->src[i].sign_extend =
            (narrow_mul && !src.abs) || (sat_iadd && !sat_unsigned);
      } else {
         return false;
      }
   }

   return agx3_uniform_integer_operands_valid(enc, d);
}

static inline bool
agx3_uniform_integer_for_encoding(enum agx_isa_encoding enc,
                                  const agx_instr *I, bool post_ra,
                                  struct agx3_uniform_integer_desc *d)
{
   return agx3_uniform_integer_for_encoding_ext(enc, false, I, post_ra, d);
}

static inline bool
agx3_uniform_integer_instruction(const agx_instr *I, bool post_ra,
                                 struct agx3_uniform_integer_desc *d)
{
   return agx3_uniform_integer_for_encoding(AGX_ISA_ENCODING_AGX3B, I, post_ra,
                                            d);
}
