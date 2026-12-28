/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx3_pack.h"
#include "agx3_binder.h"

#include <string.h>

static void
write_le16(uint8_t *bytes, uint16_t value)
{
   bytes[0] = value;
   bytes[1] = value >> 8;
}

bool
agx3_pack_ldimm_u32(enum agx_isa_encoding encoding, uint16_t dest,
                    uint32_t imm, struct agx3_encoded_ldimm *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 256 ||
       (dest & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   /*
    * The compact encoding has a four-bit destination in units of 32-bit
    * registers and a seven-bit immediate.  Only its opcode nibble differs:
    * AGX3b uses 0xc and AGX3c uses 0x4.  These bytes match every mi_1..mi_127
    * probe on G15/G16 and G17 respectively.
    */
   if (dest < 32 && imm < 128) {
      const uint8_t opcode =
         encoding == AGX_ISA_ENCODING_AGX3B ? 0x0c : 0x04;

      out->bytes[0] = opcode | ((dest >> 1) << 4);
      out->bytes[1] = imm;
      out->length = 2;
      return true;
   }

   /*
    * The full u32 form is byte-identical in AGX3b and AGX3c.  Apple's f14
    * immediate is scattered across four 16-bit words:
    *
    *   i[0:6]   -> w0[8:14]
    *   i[7:10]  -> w2[1:4]
    *   i[11:12] -> w2[10:11]
    *   i[13:16] -> w3[0:3]
    *   i[17:24] -> w3[4:11]
    *   i[25:31] -> w1[9:15]
    *
    * f2 is the destination half-register: bits 0, 1:4, 5:6 and 7 land in
    * w1[2], w0[4:7], w1[6:7] and w1[3].  Bit 0 is zero for this u32 form.
    */
   const uint16_t words[] = {
      0x800c | (((dest >> 1) & 0xf) << 4) | ((imm & 0x7f) << 8),
      0x0002 | ((dest & 1) << 2) | (((dest >> 5) & 0x3) << 6) |
         (((dest >> 7) & 0x1) << 3) | (((imm >> 25) & 0x7f) << 9),
      (((imm >> 7) & 0xf) << 1) | (((imm >> 11) & 0x3) << 10),
      ((imm >> 13) & 0xf) | (((imm >> 17) & 0xff) << 4),
   };

   for (unsigned i = 0; i < 4; ++i)
      write_le16(&out->bytes[2 * i], words[i]);

   out->length = 8;
   return true;
}

bool
agx3_pack_iadd_u32_imm8(enum agx_isa_encoding encoding, uint16_t dest,
                        uint16_t src, uint8_t imm,
                        struct agx3_encoded_iadd_u32_imm8 *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (src & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* This encoding point has 96 addressable 32-bit registers. */
      if (dest >= 192 || src >= 192)
         return false;

      const uint8_t canonical[] = {
         0x9f, 0x11, 0x54, 0x00, 0x02, 0x00, 0x00, 0x88, 0x11, 0x04,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is deposited contiguously for this AGX3b encoding point. */
      out->bytes[3] = dest;

      /* f31: s[1:5] -> b6[3:7], s[6:7] -> b7[0:1]. */
      out->bytes[6] |= (src & 0x3e) << 2;
      out->bytes[7] |= src >> 6;

      /* f15: i[0:6] -> b5[1:7], i[7] -> b6[0]. */
      out->bytes[5] |= (imm & 0x7f) << 1;
      out->bytes[6] |= imm >> 7;
      out->length = sizeof(canonical);
      return true;
   }

   if (dest >= 256 || src >= 256)
      return false;

   const uint8_t canonical[] = {
      0x27, 0x04, 0x04, 0x1a, 0x25, 0x00,
      0xa3, 0x02, 0x20, 0x80, 0x01, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1,4] -> b0[4,7], d[2:3,5] -> b7[3:5], d[6:7] -> b2[7,3]. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f31: s[1] -> b8[7], s[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src >> 1) & 0x1) << 7;
   out->bytes[9] |= (src >> 2) & 0x3f;

   /* f15: i[0:1], i[2:4], i[5], i[6:7] are scattered over four bytes. */
   out->bytes[1] |= imm & 0x3;
   out->bytes[3] |= (imm & 0x1c) << 3;
   out->bytes[5] |= (imm & 0x20) << 2;
   out->bytes[8] |= imm >> 6;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_iadd_u32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                           uint16_t src0, uint16_t src1,
                           struct agx3_encoded_iadd_u32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (src0 & 1) != 0 || (src1 & 1) != 0)
      return false;

   const uint16_t register_limit =
      encoding == AGX_ISA_ENCODING_AGX3B ? 192 : 256;
   if (dest >= register_limit || src0 >= register_limit ||
       src1 >= register_limit)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target Apple compiler replay. */
      const uint8_t canonical[] = {
         0x9f, 0x01, 0x56, 0x00, 0x02, 0x00, 0x00, 0xa8, 0x13, 0x05,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is contiguous at b3 for this AGX3b encoding point. */
      out->bytes[3] = dest;

      /* f16: s0[1:6] -> b5[2:7], s0[7] -> b6[0]. */
      out->bytes[5] |= (src0 & 0x7e) << 1;
      out->bytes[6] |= src0 >> 7;

      /* f31: s1[1:5] -> b6[3:7], s1[6:7] -> b7[0:1]. */
      out->bytes[6] |= (src1 & 0x3e) << 2;
      out->bytes[7] |= src1 >> 6;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S Apple compiler replay. */
   const uint8_t canonical[] = {
      0x2f, 0x00, 0x04, 0x1a, 0x21, 0x00,
      0xa3, 0x02, 0x28, 0x80, 0x01, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1,4] -> b0[4,7], d[2:3,5] -> b7[3:5], d[6:7] -> b2[7,3]. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16: s0[1], s0[2:4], s0[5], s0[6:7] use four byte fragments. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[3] |= (src0 & 0x1c) << 3;
   out->bytes[5] |= (src0 & 0x20) << 2;
   out->bytes[8] |= (src0 >> 6) & 0x3;

   /* f31: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_fadd_f32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                           uint16_t src0, uint16_t src1,
                           struct agx3_encoded_fadd_f32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 256 ||
       src0 >= 256 || src1 >= 256 || (dest & 1) != 0 || (src0 & 1) != 0 ||
       (src1 & 1) != 0)
      return false;

   /*
    * Exact common compact selection from the G15G/G16G/G17S delayed-use
    * replay.  Apple fields f2/f35/f18 are destination/source0/source1.
    * Anonymous context fields remain fixed rather than being named here.
    */
   const uint8_t canonical[AGX3_FADD_F32_REG_REG_LENGTH] = {
      0x09, 0x01, 0x04, 0x01, 0x00, 0x20,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7], d[7] -> b5[4]. */
   out->bytes[0] |= (dest & 0x1e) << 3;
   out->bytes[2] |= (dest & 0x60) << 1;
   out->bytes[5] |= (dest & 0x80) >> 3;

   /* f35: s0[1:6] -> b3[1:6], s0[7] -> b5[2]. */
   out->bytes[3] |= src0 & 0x7e;
   out->bytes[5] |= (src0 & 0x80) >> 5;

   /* f18: s1[1:6] -> b1[1:6], s1[7] -> b5[0]. */
   out->bytes[1] |= src1 & 0x7e;
   out->bytes[5] |= (src1 & 0x80) >> 7;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_fmul_f32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                           uint16_t src0, uint16_t src1,
                           struct agx3_encoded_fmul_f32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       src0 >= 128 || src1 >= 128 || (dest & 1) != 0 || (src0 & 1) != 0 ||
       (src1 & 1) != 0)
      return false;

   /*
    * Exact compact selections from the pinned multiply ladders.  Apple
    * fields f2/f35/f18 are destination/source0/source1.  The selected AGX3b
    * L/P2 witness and selected G17S AGX3c Q witness differ in their fixed
    * anonymous/context trailer, so keep those exact selections distinct.
    */
   const uint8_t canonical_b[AGX3_FMUL_F32_REG_REG_LENGTH] = {
      0x09, 0x01, 0x1d, 0x01, 0x00, 0xc0,
   };
   const uint8_t canonical_c[AGX3_FMUL_F32_REG_REG_LENGTH] = {
      0x09, 0x01, 0x1d, 0x01, 0x00, 0x20,
   };
   const uint8_t *canonical =
      encoding == AGX_ISA_ENCODING_AGX3B ? canonical_b : canonical_c;
   memcpy(out->bytes, canonical, AGX3_FMUL_F32_REG_REG_LENGTH);

   /* f2: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7]. */
   out->bytes[0] |= (dest & 0x1e) << 3;
   out->bytes[2] |= (dest & 0x60) << 1;

   /* f35: s0[1:6] -> b3[1:6]. */
   out->bytes[3] |= src0 & 0x7e;

   /* f18: s1[1:6] -> b1[1:6]. */
   out->bytes[1] |= src1 & 0x7e;

   out->length = AGX3_FMUL_F32_REG_REG_LENGTH;
   return true;
}

bool
agx3_pack_fma_f32_reg_reg_reg(
   enum agx_isa_encoding encoding, uint16_t dest, uint16_t mul0,
   uint16_t mul1, uint16_t addend,
   struct agx3_encoded_fma_f32_reg_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       mul0 >= 128 || mul1 >= 128 || addend >= 128 || (dest & 1) != 0 ||
       (mul0 & 1) != 0 || (mul1 & 1) != 0 || (addend & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact f32fma.ep3 P3/L anonymous/context selection. */
      const uint8_t canonical[] = {
         0x09, 0x01, 0x1e, 0x01, 0x81, 0x00, 0x02, 0xc0,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7]. */
      out->bytes[0] |= (dest & 0x1e) << 3;
      out->bytes[2] |= (dest & 0x60) << 1;

      /* f35/f18/f52: operand[1:6] -> the matching byte[1:6]. */
      out->bytes[3] |= mul0 & 0x7e;
      out->bytes[1] |= mul1 & 0x7e;
      out->bytes[5] |= addend & 0x7e;

      out->length = sizeof(canonical);
      return true;
   }

   /* Exact f32fma.ep7 P3/L anonymous/context selection. */
   const uint8_t canonical[] = {
      0x29, 0x00, 0x07, 0x0a, 0x20, 0x20, 0xa3, 0x02,
      0x38, 0x00, 0xa0, 0x00, 0x00, 0x08, 0x00, 0x80,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d1 -> b0[4], d2..3 -> b7[3:4], d4 -> b0[7],
    *     d5 -> b7[5], d6 -> b2[7]. */
   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   /* f35: m0[1] -> b8[7], m0[2:6] -> b9[0:4]. */
   out->bytes[8] |= (mul0 & 0x02) << 6;
   out->bytes[9] |= (mul0 & 0x7c) >> 2;

   /* f18 uses the exact AGX3c table permutation for m1[2:5]. */
   out->bytes[1] |= mul1 & 0x02;
   out->bytes[3] |= (mul1 & 0x04) << 2;
   out->bytes[3] |= (mul1 & 0x08) << 2;
   out->bytes[3] |= (mul1 & 0x10) << 3;
   out->bytes[3] |= (mul1 & 0x20) << 1;
   out->bytes[8] |= (mul1 & 0x40) >> 6;

   /* f52: a[1:5] -> b12[1:5], a[6] -> b10[0]. */
   out->bytes[12] |= addend & 0x3e;
   out->bytes[10] |= (addend & 0x40) >> 6;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_fmin_f32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                           uint16_t src0, uint16_t src1,
                           struct agx3_encoded_fmin_f32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       src0 >= 128 || src1 >= 128 || (dest & 1) != 0 || (src0 & 1) != 0 ||
       (src1 & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact fsel.ep7 P2/L f32-minimum anonymous/context selection. */
      const uint8_t canonical[] = {
         0x02, 0x01, 0x1e, 0x01, 0x01, 0xc0,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f3: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7]. */
      out->bytes[0] |= (dest & 0x1e) << 3;
      out->bytes[2] |= (dest & 0x60) << 1;

      /* The tied f35/f69 and f52/f86 pairs share these deposits. */
      out->bytes[1] |= src0 & 0x7e;
      out->bytes[3] |= src1 & 0x7e;

      out->length = sizeof(canonical);
      return true;
   }

   /* Exact fseli32.ep4 P2/L f32-minimum anonymous/context selection. */
   const uint8_t canonical[] = {
      0x22, 0x00, 0x47, 0x0a, 0x23, 0x00, 0xa0,
      0x02, 0x14, 0x00, 0xa1, 0x60, 0x00, 0x40,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d1 -> b0[4], d2..3 -> b7[3:4], d4 -> b0[7],
    *     d5 -> b7[5], d6 -> b2[7]. */
   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   /* Tied comparison/select source0 fields f16/f50. */
   out->bytes[1] |= src0 & 0x02;
   out->bytes[3] |= (src0 & 0x1c) << 3;
   out->bytes[5] |= (src0 & 0x20) << 2;
   out->bytes[8] |= (src0 & 0x04) >> 1;
   out->bytes[8] |= src0 & 0x20;
   out->bytes[8] |= (src0 & 0x40) >> 6;
   out->bytes[12] |= src0 & 0x5a;

   /* Tied comparison/select source1 fields f33/f64. */
   out->bytes[3] |= (src1 & 0x02) >> 1;
   out->bytes[8] |= (src1 & 0x02) << 6;
   out->bytes[9] |= (src1 & 0x7c) >> 2;
   out->bytes[12] |= (src1 & 0x04) << 3;
   out->bytes[12] |= (src1 & 0x08) >> 1;
   out->bytes[13] |= (src1 & 0x10) >> 4;
   out->bytes[13] |= (src1 & 0x60) >> 3;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_fmax_f32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                           uint16_t src0, uint16_t src1,
                           struct agx3_encoded_fmax_f32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       src0 >= 128 || src1 >= 128 || (dest & 1) != 0 || (src0 & 1) != 0 ||
       (src1 & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact fsel.ep7 P2/L f32-maximum anonymous/context selection. */
      const uint8_t canonical[] = {
         0x02, 0x01, 0x1e, 0x01, 0x00, 0xc0,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f3: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7]. */
      out->bytes[0] |= (dest & 0x1e) << 3;
      out->bytes[2] |= (dest & 0x60) << 1;

      /* The tied f35/f69 and f52/f86 pairs share these deposits. */
      out->bytes[1] |= src0 & 0x7e;
      out->bytes[3] |= src1 & 0x7e;

      out->length = sizeof(canonical);
      return true;
   }

   /* Exact fseli32.ep4 P2/L f32-maximum anonymous/context selection. */
   const uint8_t canonical[] = {
      0x22, 0x00, 0x07, 0x0a, 0x23, 0x00, 0xa0,
      0x02, 0x14, 0x00, 0xa1, 0x64, 0x00, 0x40,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d1 -> b0[4], d2..3 -> b7[3:4], d4 -> b0[7],
    *     d5 -> b7[5], d6 -> b2[7]. */
   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   /* Tied comparison/select source0 fields f16/f50. */
   out->bytes[1] |= src0 & 0x02;
   out->bytes[3] |= (src0 & 0x1c) << 3;
   out->bytes[5] |= (src0 & 0x20) << 2;
   out->bytes[8] |= (src0 & 0x04) >> 1;
   out->bytes[8] |= src0 & 0x20;
   out->bytes[8] |= (src0 & 0x40) >> 6;
   out->bytes[12] |= src0 & 0x5a;

   /* Tied comparison/select source1 fields f33/f64. */
   out->bytes[3] |= (src1 & 0x02) >> 1;
   out->bytes[8] |= (src1 & 0x02) << 6;
   out->bytes[9] |= (src1 & 0x7c) >> 2;
   out->bytes[12] |= (src1 & 0x04) << 3;
   out->bytes[12] |= (src1 & 0x08) >> 1;
   out->bytes[13] |= (src1 & 0x10) >> 4;
   out->bytes[13] |= (src1 & 0x60) >> 3;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_i32_to_f32_reg(enum agx_isa_encoding encoding, uint16_t dest,
                         uint16_t src,
                         struct agx3_encoded_i32_to_f32_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       src >= 128 || (dest & 1) != 0 || (src & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact signed int2flt.ep0 L/PC anonymous/context selection. */
      const uint8_t canonical[] = {
         0xa7, 0x07, 0x56, 0x00, 0x02, 0x00, 0xac, 0x60,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is the destination; f18 is the source. */
      out->bytes[3] |= dest;
      out->bytes[5] |= (src & 0x7e) << 1;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact signed int2flt.ep0 L/PC anonymous/context selection. */
   const uint8_t canonical[] = {
      0x2f, 0x00, 0x00, 0x02, 0x22, 0x80, 0xaf, 0x02, 0x68, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d1 -> b0[4], d2..3 -> b7[3:4], d4 -> b0[7],
    *     d5 -> b7[5], d6 -> b2[7]. */
   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   /* f18: s1 -> b1[1], s2..3 -> b3[4:5], s4 -> b3[7],
    *      s5 -> b3[6], s6 -> b8[0]. */
   out->bytes[1] |= src & 0x02;
   out->bytes[3] |= (src & 0x0c) << 2;
   out->bytes[3] |= (src & 0x10) << 3;
   out->bytes[3] |= (src & 0x20) << 1;
   out->bytes[8] |= (src & 0x40) >> 6;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_u32_to_f32_reg(enum agx_isa_encoding encoding, uint16_t dest,
                         uint16_t src,
                         struct agx3_encoded_u32_to_f32_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       src >= 128 || (dest & 1) != 0 || (src & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact unsigned int2flt.ep0 u2f/PC anonymous/context selection. */
      const uint8_t canonical[] = {
         0xa7, 0x07, 0x56, 0x00, 0x02, 0x00, 0xac, 0x20,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is the destination; f18 is the source. */
      out->bytes[3] |= dest;
      out->bytes[5] |= (src & 0x7e) << 1;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact unsigned int2flt.ep0 u2f/PC anonymous/context selection. */
   const uint8_t canonical[] = {
      0x2f, 0x00, 0x00, 0x02, 0x22, 0x80, 0xaf, 0x02, 0x28, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d1 -> b0[4], d2..3 -> b7[3:4], d4 -> b0[7],
    *     d5 -> b7[5], d6 -> b2[7]. */
   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   /* f18: s1 -> b1[1], s2..3 -> b3[4:5], s4 -> b3[7],
    *      s5 -> b3[6], s6 -> b8[0]. */
   out->bytes[1] |= src & 0x02;
   out->bytes[3] |= (src & 0x0c) << 2;
   out->bytes[3] |= (src & 0x10) << 3;
   out->bytes[3] |= (src & 0x20) << 1;
   out->bytes[8] |= (src & 0x40) >> 6;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_f32_rint_reg(enum agx_isa_encoding encoding, uint16_t dest,
                       uint16_t src, struct agx3_encoded_f32_rint_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       src >= 128 || (dest & 1) != 0 || (src & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      static const uint8_t canonical[] = {
         0x2f, 0x00, 0x56, 0x00, 0x03, 0x00, 0xb0, 0x40, 0x00, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* Apple f2 is contiguous at b3; f18 occupies b5[2:7]. */
      out->bytes[3] |= dest;
      out->bytes[5] |= (src & 0x7e) << 1;
      out->length = sizeof(canonical);
      return true;
   }

   static const uint8_t canonical[] = {
      0x2f, 0x00, 0x04, 0x18, 0x2a, 0x20, 0xa0, 0x02, 0x30, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d1 -> b0[4], d2..3 -> b7[3:4], d4 -> b0[7],
    *     d5 -> b7[5], d6 -> b2[7]. */
   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   /* f18: s1 -> b1[1], s2..4 -> b3[5:7], s5 -> b5[7],
    *      s6 -> b8[0]. */
   out->bytes[1] |= src & 0x02;
   out->bytes[3] |= (src & 0x1c) << 3;
   out->bytes[5] |= (src & 0x20) << 2;
   out->bytes[8] |= (src & 0x40) >> 6;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_f32_rcp_reg(enum agx_isa_encoding encoding, uint16_t dest,
                      uint16_t src, struct agx3_encoded_f32_rcp_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       src >= 128 || (dest & 1) != 0 || (src & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      static const uint8_t canonical[] = {
         0xaf, 0x00, 0x56, 0x00, 0x02, 0x00, 0x10, 0x48, 0x20, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      out->bytes[3] |= dest;
      out->bytes[5] |= (src & 0x7e) << 1;
      out->length = sizeof(canonical);
      return true;
   }

   static const uint8_t canonical[] = {
      0x2f, 0x00, 0x04, 0x18, 0x22, 0x20, 0xa1, 0x02, 0x30, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   out->bytes[1] |= src & 0x02;
   out->bytes[3] |= (src & 0x1c) << 3;
   out->bytes[5] |= (src & 0x20) << 2;
   out->bytes[8] |= (src & 0x40) >> 6;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_f32_rsqrt_reg(enum agx_isa_encoding encoding, uint16_t dest,
                        uint16_t src,
                        struct agx3_encoded_f32_rsqrt_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 128 ||
       src >= 128 || (dest & 1) != 0 || (src & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      static const uint8_t canonical[] = {
         0xaf, 0x01, 0x56, 0x00, 0x02, 0x00, 0xb0, 0x40, 0x00, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      out->bytes[3] |= dest;
      out->bytes[5] |= (src & 0x7e) << 1;
      out->length = sizeof(canonical);
      return true;
   }

   static const uint8_t canonical[] = {
      0x2f, 0x00, 0x04, 0x18, 0x22, 0x20, 0xa3, 0x02, 0x30, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   out->bytes[1] |= src & 0x02;
   out->bytes[3] |= (src & 0x1c) << 3;
   out->bytes[5] |= (src & 0x20) << 2;
   out->bytes[8] |= (src & 0x40) >> 6;

   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_f32_to_int_rtz_reg(
   enum agx_isa_encoding encoding, enum agx3_f32_to_int_rtz_mode mode,
   uint16_t dest, uint16_t src,
   struct agx3_encoded_f32_to_int_rtz_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) ||
       (mode != AGX3_F32_TO_I32_RTZ && mode != AGX3_F32_TO_U32_RTZ) ||
       dest >= 128 || src >= 128 || (dest & 1) != 0 || (src & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      static const uint8_t canonical_i32[] = {
         0x27, 0x07, 0x56, 0x00, 0x02, 0x00, 0xb4, 0x48, 0x03, 0x00,
      };
      static const uint8_t canonical_u32[] = {
         0x27, 0x07, 0x56, 0x00, 0x02, 0x00, 0xb4, 0x08, 0x02, 0x00,
      };
      const uint8_t *canonical =
         mode == AGX3_F32_TO_I32_RTZ ? canonical_i32 : canonical_u32;
      memcpy(out->bytes, canonical, AGX3_F32_TO_INT_RTZ_REG_LENGTH);

      /* f2 is the integer destination; f16 is the float source. */
      out->bytes[3] |= dest;
      out->bytes[5] |= (src & 0x7e) << 1;
      out->length = AGX3_F32_TO_INT_RTZ_REG_LENGTH;
      return true;
   }

   static const uint8_t canonical_i32[] = {
      0x2f, 0x00, 0x00, 0x1a, 0x22, 0x00, 0xae, 0x02, 0x70, 0x01,
   };
   static const uint8_t canonical_u32[] = {
      0x2f, 0x00, 0x00, 0x1a, 0x22, 0x00, 0xae, 0x02, 0xb0, 0x03,
   };
   const uint8_t *canonical =
      mode == AGX3_F32_TO_I32_RTZ ? canonical_i32 : canonical_u32;
   memcpy(out->bytes, canonical, AGX3_F32_TO_INT_RTZ_REG_LENGTH);

   /* f2: d1 -> b0[4], d2..3 -> b7[3:4], d4 -> b0[7],
    *     d5 -> b7[5], d6 -> b2[7]. */
   out->bytes[0] |= (dest & 0x02) << 3;
   out->bytes[7] |= (dest & 0x0c) << 1;
   out->bytes[0] |= (dest & 0x10) << 3;
   out->bytes[7] |= dest & 0x20;
   out->bytes[2] |= (dest & 0x40) << 1;

   /* f16: s1 -> b1[1], s2..4 -> b3[5:7], s5 -> b5[7],
    *      s6 -> b8[0]. */
   out->bytes[1] |= src & 0x02;
   out->bytes[3] |= (src & 0x1c) << 3;
   out->bytes[5] |= (src & 0x20) << 2;
   out->bytes[8] |= (src & 0x40) >> 6;

   out->length = AGX3_F32_TO_INT_RTZ_REG_LENGTH;
   return true;
}

bool
agx3_pack_bit_and_u32_reg_reg(
   enum agx_isa_encoding encoding, uint16_t dest, uint16_t src0,
   uint16_t src1, struct agx3_encoded_bit_and_u32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 256 ||
       src0 >= 256 || src1 >= 256 || (dest & 1) != 0 || (src0 & 1) != 0 ||
       (src1 & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target Apple compiler replay. */
      const uint8_t canonical[AGX3_BIT_AND_U32_REG_REG_LENGTH] = {
         0x0b, 0x01, 0x0f, 0x01, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7], d[7] -> b5[4]. */
      out->bytes[0] |= (dest & 0x1e) << 3;
      out->bytes[2] |= (dest & 0x60) << 1;
      out->bytes[5] |= (dest & 0x80) >> 3;

      /* f16: s0[1:6] -> b1[1:6], s0[7] -> b5[0]. */
      out->bytes[1] |= src0 & 0x7e;
      out->bytes[5] |= src0 >> 7;

      /* f30: s1[1:6] -> b3[1:6], s1[7] -> b5[2]. */
      out->bytes[3] |= src1 & 0x7e;
      out->bytes[5] |= (src1 & 0x80) >> 5;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S Apple compiler replay. */
   const uint8_t canonical[AGX3_BIT_AND_U32_REG_REG_LENGTH] = {
      0x2b, 0x00, 0x07, 0x80, 0x30, 0x30, 0xa0, 0x02, 0x04, 0x80,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2 uses the bounded eight-bit AGX3c destination scatter. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16 has generation-C-specific fragments in b1, b3, and b5. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[5] |= (src0 & 0x0c) << 4;
   out->bytes[3] |= (src0 & 0x10) >> 3;
   out->bytes[3] |= (src0 & 0xe0) >> 2;

   /* f30: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_bit_or_u32_reg_reg(
   enum agx_isa_encoding encoding, uint16_t dest, uint16_t src0,
   uint16_t src1, struct agx3_encoded_bit_or_u32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 256 ||
       src0 >= 256 || src1 >= 256 || (dest & 1) != 0 || (src0 & 1) != 0 ||
       (src1 & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target Apple compiler replay. */
      const uint8_t canonical[AGX3_BIT_OR_U32_REG_REG_LENGTH] = {
         0x0b, 0x01, 0x0f, 0x01, 0x02, 0x08, 0x00, 0x80, 0x00, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7], d[7] -> b5[4]. */
      out->bytes[0] |= (dest & 0x1e) << 3;
      out->bytes[2] |= (dest & 0x60) << 1;
      out->bytes[5] |= (dest & 0x80) >> 3;

      /* f16: s0[1:6] -> b1[1:6], s0[7] -> b5[0]. */
      out->bytes[1] |= src0 & 0x7e;
      out->bytes[5] |= src0 >> 7;

      /* f30: s1[1:6] -> b3[1:6], s1[7] -> b5[2]. */
      out->bytes[3] |= src1 & 0x7e;
      out->bytes[5] |= (src1 & 0x80) >> 5;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S Apple compiler replay. */
   const uint8_t canonical[AGX3_BIT_OR_U32_REG_REG_LENGTH] = {
      0x2b, 0x00, 0x07, 0x80, 0x32, 0x38, 0xa0, 0x02, 0x04, 0x80,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2 uses the bounded eight-bit AGX3c destination scatter. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16 has generation-C-specific fragments in b1, b3, and b5. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[5] |= (src0 & 0x0c) << 4;
   out->bytes[3] |= (src0 & 0x10) >> 3;
   out->bytes[3] |= (src0 & 0xe0) >> 2;

   /* f30: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_bit_xor_u32_reg_reg(
   enum agx_isa_encoding encoding, uint16_t dest, uint16_t src0,
   uint16_t src1, struct agx3_encoded_bit_xor_u32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 256 ||
       src0 >= 256 || src1 >= 256 || (dest & 1) != 0 || (src0 & 1) != 0 ||
       (src1 & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target Apple compiler replay. */
      const uint8_t canonical[AGX3_BIT_XOR_U32_REG_REG_LENGTH] = {
         0x0b, 0x01, 0x0e, 0x01, 0x02, 0x08, 0x00, 0x80, 0x00, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7], d[7] -> b5[4]. */
      out->bytes[0] |= (dest & 0x1e) << 3;
      out->bytes[2] |= (dest & 0x60) << 1;
      out->bytes[5] |= (dest & 0x80) >> 3;

      /* f16: s0[1:6] -> b1[1:6], s0[7] -> b5[0]. */
      out->bytes[1] |= src0 & 0x7e;
      out->bytes[5] |= src0 >> 7;

      /* f30: s1[1:6] -> b3[1:6], s1[7] -> b5[2]. */
      out->bytes[3] |= src1 & 0x7e;
      out->bytes[5] |= (src1 & 0x80) >> 5;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S Apple compiler replay. */
   const uint8_t canonical[AGX3_BIT_XOR_U32_REG_REG_LENGTH] = {
      0x2b, 0x00, 0x06, 0x80, 0x32, 0x38, 0xa0, 0x02, 0x04, 0x80,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2 uses the bounded eight-bit AGX3c destination scatter. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16 has generation-C-specific fragments in b1, b3, and b5. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[5] |= (src0 & 0x0c) << 4;
   out->bytes[3] |= (src0 & 0x10) >> 3;
   out->bytes[3] |= (src0 & 0xe0) >> 2;

   /* f30: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_bit_not_u32_reg(enum agx_isa_encoding encoding, uint16_t dest,
                          uint16_t src,
                          struct agx3_encoded_bit_not_u32_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || dest >= 256 ||
       src >= 256 || (dest & 1) != 0 || (src & 1) != 0)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target forced-live replay. */
      const uint8_t canonical[AGX3_BIT_NOT_U32_REG_MAX_LENGTH] = {
         0x0b, 0x01, 0x26, 0x00, 0x01, 0x08, 0x00, 0x80, 0x00, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2: d[1:4] -> b0[4:7], d[5:6] -> b2[6:7], d[7] -> b5[4]. */
      out->bytes[0] |= (dest & 0x1e) << 3;
      out->bytes[2] |= (dest & 0x60) << 1;
      out->bytes[5] |= (dest & 0x80) >> 3;

      /* f16: s[1:6] -> b1[1:6], s[7] -> b5[0]. */
      out->bytes[1] |= src & 0x7e;
      out->bytes[5] |= src >> 7;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S forced-live replay. */
   const uint8_t canonical[] = {
      0x2b, 0x00, 0x06, 0x1a, 0x29, 0x08, 0xa8, 0x02,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2 uses the bounded eight-bit AGX3c destination scatter. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16: s[1] in b1, s[2:4] in b3, s[5] in b5, s[6:7] in b6. */
   out->bytes[1] |= src & 0x2;
   out->bytes[3] |= (src & 0x1c) << 3;
   out->bytes[5] |= (src & 0x20) << 2;
   out->bytes[6] |= (src & 0xc0) >> 6;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_isub_u32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                           uint16_t src0, uint16_t src1,
                           struct agx3_encoded_isub_u32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (src0 & 1) != 0 || (src1 & 1) != 0)
      return false;

   const uint16_t register_limit =
      encoding == AGX_ISA_ENCODING_AGX3B ? 192 : 256;
   if (dest >= register_limit || src0 >= register_limit ||
       src1 >= register_limit)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target forced-live replay. */
      const uint8_t canonical[] = {
         0x1f, 0x01, 0x56, 0x00, 0x02, 0x00, 0x00, 0xa8, 0x11, 0x05,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is contiguous at b3 for this AGX3b encoding point. */
      out->bytes[3] = dest;

      /* f16: s0[1:6] -> b5[2:7], s0[7] -> b6[0]. */
      out->bytes[5] |= (src0 & 0x7e) << 1;
      out->bytes[6] |= src0 >> 7;

      /* f31: s1[1:5] -> b6[3:7], s1[6:7] -> b7[0:1]. */
      out->bytes[6] |= (src1 & 0x3e) << 2;
      out->bytes[7] |= src1 >> 6;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S forced-live replay. */
   const uint8_t canonical[] = {
      0x2f, 0x00, 0x04, 0x1a, 0x21, 0x00,
      0xa2, 0x02, 0x08, 0x80, 0x01, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1,4] -> b0[4,7], d[2:3,5] -> b7[3:5], d[6:7] -> b2[7,3]. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16: s0[1], s0[2:4], s0[5], s0[6:7] use four byte fragments. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[3] |= (src0 & 0x1c) << 3;
   out->bytes[5] |= (src0 & 0x20) << 2;
   out->bytes[8] |= (src0 >> 6) & 0x3;

   /* f31: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_sll_u32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                          uint16_t src0, uint16_t src1,
                          struct agx3_encoded_sll_u32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (src0 & 1) != 0 || (src1 & 1) != 0)
      return false;

   const uint16_t register_limit =
      encoding == AGX_ISA_ENCODING_AGX3B ? 192 : 256;
   if (dest >= register_limit || src0 >= register_limit ||
       src1 >= register_limit)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target forced-live replay. */
      const uint8_t canonical[] = {
         0x27, 0x10, 0x54, 0x00, 0x02, 0x00,
         0x00, 0x00, 0xf0, 0x10, 0x05, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is contiguous at b3 for this AGX3b encoding point. */
      out->bytes[3] = dest;

      /* f16: s0[1:6] -> b5[2:7], s0[7] -> b6[0]. */
      out->bytes[5] |= (src0 & 0x7e) << 1;
      out->bytes[6] |= src0 >> 7;

      /* f31: s1[1:5] -> b6[3:7], s1[6:7] -> b7[0:1]. */
      out->bytes[6] |= (src1 & 0x3e) << 2;
      out->bytes[7] |= src1 >> 6;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S forced-live replay. */
   const uint8_t canonical[] = {
      0x27, 0x04, 0x00, 0x1a, 0x22, 0x00, 0xa0,
      0x02, 0x08, 0x80, 0x00, 0x34, 0x00, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1,4] -> b0[4,7], d[2:3,5] -> b7[3:5], d[6:7] -> b2[7,3]. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16: s0[1], s0[2:4], s0[5], s0[6:7] use four byte fragments. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[3] |= (src0 & 0x1c) << 3;
   out->bytes[5] |= (src0 & 0x20) << 2;
   out->bytes[8] |= (src0 >> 6) & 0x3;

   /* f31: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_asr_i32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                          uint16_t src0, uint16_t src1,
                          struct agx3_encoded_asr_i32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (src0 & 1) != 0 || (src1 & 1) != 0)
      return false;

   const uint16_t register_limit =
      encoding == AGX_ISA_ENCODING_AGX3B ? 192 : 256;
   if (dest >= register_limit || src0 >= register_limit ||
       src1 >= register_limit)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target forced-live replay. */
      const uint8_t canonical[] = {
         0xa7, 0x11, 0x54, 0x00, 0x02, 0x00, 0x00, 0x18, 0xe2, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is contiguous at b3 for this AGX3b encoding point. */
      out->bytes[3] = dest;

      /* f16: s0[1:6] -> b5[2:7], s0[7] -> b6[0]. */
      out->bytes[5] |= (src0 & 0x7e) << 1;
      out->bytes[6] |= src0 >> 7;

      /* f31: s1[1:5] -> b6[3:7], s1[6:7] -> b7[0:1]. */
      out->bytes[6] |= (src1 & 0x3e) << 2;
      out->bytes[7] |= src1 >> 6;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S forced-live replay. */
   const uint8_t canonical[] = {
      0x27, 0x04, 0x00, 0x1a, 0x22, 0x00,
      0xa3, 0x02, 0x08, 0x00, 0x40, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1,4] -> b0[4,7], d[2:3,5] -> b7[3:5], d[6:7] -> b2[7,3]. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16: s0[1], s0[2:4], s0[5], s0[6:7] use four byte fragments. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[3] |= (src0 & 0x1c) << 3;
   out->bytes[5] |= (src0 & 0x20) << 2;
   out->bytes[8] |= (src0 >> 6) & 0x3;

   /* f31: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_lsr_u32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                          uint16_t src0, uint16_t src1,
                          struct agx3_encoded_lsr_u32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (src0 & 1) != 0 || (src1 & 1) != 0)
      return false;

   const uint16_t register_limit =
      encoding == AGX_ISA_ENCODING_AGX3B ? 192 : 256;
   if (dest >= register_limit || src0 >= register_limit ||
       src1 >= register_limit)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact canonical fields from the seven-target forced-live replay. */
      const uint8_t canonical[] = {
         0xa7, 0x10, 0x54, 0x00, 0x02, 0x00,
         0x00, 0x00, 0xf0, 0x10, 0x05, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is contiguous at b3 for this AGX3b encoding point. */
      out->bytes[3] = dest;

      /* f16: s0[1:6] -> b5[2:7], s0[7] -> b6[0]. */
      out->bytes[5] |= (src0 & 0x7e) << 1;
      out->bytes[6] |= src0 >> 7;

      /* f31: s1[1:5] -> b6[3:7], s1[6:7] -> b7[0:1]. */
      out->bytes[6] |= (src1 & 0x3e) << 2;
      out->bytes[7] |= src1 >> 6;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact canonical fields from the G17G/G17S forced-live replay. */
   const uint8_t canonical[] = {
      0x27, 0x04, 0x00, 0x1a, 0x22, 0x00, 0xa1,
      0x02, 0x08, 0x80, 0x00, 0x34, 0x00, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1,4] -> b0[4,7], d[2:3,5] -> b7[3:5], d[6:7] -> b2[7,3]. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16: s0[1], s0[2:4], s0[5], s0[6:7] use four byte fragments. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[3] |= (src0 & 0x1c) << 3;
   out->bytes[5] |= (src0 & 0x20) << 2;
   out->bytes[8] |= (src0 >> 6) & 0x3;

   /* f31: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_imul_u32_reg_reg(enum agx_isa_encoding encoding, uint16_t dest,
                           uint16_t src0, uint16_t src1,
                           struct agx3_encoded_imul_u32_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (src0 & 1) != 0 || (src1 & 1) != 0)
      return false;

   const uint16_t register_limit =
      encoding == AGX_ISA_ENCODING_AGX3B ? 192 : 256;
   if (dest >= register_limit || src0 >= register_limit ||
       src1 >= register_limit)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact implicit-zero addend fields from seven forced-live targets. */
      const uint8_t canonical[] = {
         0x9f, 0x00, 0x56, 0x00, 0x02, 0x00,
         0x00, 0x00, 0xd0, 0x20, 0x0a, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is contiguous at b3 for this AGX3b encoding point. */
      out->bytes[3] = dest;

      /* f16: s0[1:6] -> b5[2:7], s0[7] -> b6[0]. */
      out->bytes[5] |= (src0 & 0x7e) << 1;
      out->bytes[6] |= src0 >> 7;

      /* f31: s1[1:5] -> b6[3:7], s1[6:7] -> b7[0:1]. */
      out->bytes[6] |= (src1 & 0x3e) << 2;
      out->bytes[7] |= src1 >> 6;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact implicit-zero addend fields from the G17G/G17S replay. */
   const uint8_t canonical[] = {
      0x2f, 0x00, 0x04, 0x1a, 0x21, 0x00, 0xa1,
      0x02, 0x08, 0x80, 0x00, 0x00, 0x01, 0x02,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1,4] -> b0[4,7], d[2:3,5] -> b7[3:5], d[6:7] -> b2[7,3]. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16: s0[1], s0[2:4], s0[5], s0[6:7] use four byte fragments. */
   out->bytes[1] |= src0 & 0x2;
   out->bytes[3] |= (src0 & 0x1c) << 3;
   out->bytes[5] |= (src0 & 0x20) << 2;
   out->bytes[8] |= (src0 >> 6) & 0x3;

   /* f31: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((src1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (src1 >> 2) & 0x3f;
   out->length = sizeof(canonical);
   return true;
}

bool
agx3_pack_imadd_u32_reg_reg_reg(
   enum agx_isa_encoding encoding, uint16_t dest, uint16_t mul0,
   uint16_t mul1, uint16_t addend,
   struct agx3_encoded_imadd_u32_reg_reg_reg *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (mul0 & 1) != 0 || (mul1 & 1) != 0 || (addend & 1) != 0)
      return false;

   const uint16_t register_limit =
      encoding == AGX_ISA_ENCODING_AGX3B ? 192 : 256;
   if (dest >= register_limit || mul0 >= register_limit ||
       mul1 >= register_limit || addend >= register_limit)
      return false;

   memset(out, 0, sizeof(*out));

   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* Exact real-register addend fields from seven forced-live targets. */
      const uint8_t canonical[] = {
         0x9f, 0x00, 0x56, 0x00, 0x02, 0x00,
         0x00, 0x00, 0xd0, 0x21, 0x2a, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 is contiguous at b3 for this AGX3b encoding point. */
      out->bytes[3] = dest;

      /* f16: s0[1:6] -> b5[2:7], s0[7] -> b6[0]. */
      out->bytes[5] |= (mul0 & 0x7e) << 1;
      out->bytes[6] |= mul0 >> 7;

      /* f31: s1[1:5] -> b6[3:7], s1[6:7] -> b7[0:1]. */
      out->bytes[6] |= (mul1 & 0x3e) << 2;
      out->bytes[7] |= mul1 >> 6;

      /* f46: add[1:4] -> b7[4:7], add[5:7] -> b8[0:2]. */
      out->bytes[7] |= (addend & 0x1e) << 3;
      out->bytes[8] |= addend >> 5;
      out->length = sizeof(canonical);
      return true;
   }

   /* Exact real-register addend fields from the G17G/G17S replay. */
   const uint8_t canonical[] = {
      0x2f, 0x00, 0x04, 0x1a, 0x21, 0x00, 0xa1,
      0x02, 0x08, 0x80, 0x40, 0x00, 0x00, 0x00,
   };
   memcpy(out->bytes, canonical, sizeof(canonical));

   /* f2: d[1,4] -> b0[4,7], d[2:3,5] -> b7[3:5], d[6:7] -> b2[7,3]. */
   out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
   out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
   out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
   out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
   out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
   out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

   /* f16: s0[1], s0[2:4], s0[5], s0[6:7] use four byte fragments. */
   out->bytes[1] |= mul0 & 0x2;
   out->bytes[3] |= (mul0 & 0x1c) << 3;
   out->bytes[5] |= (mul0 & 0x20) << 2;
   out->bytes[8] |= (mul0 >> 6) & 0x3;

   /* f31: s1[1] -> b8[7], s1[2:7] -> b9[0:5]. */
   out->bytes[8] |= ((mul1 >> 1) & 0x1) << 7;
   out->bytes[9] |= (mul1 >> 2) & 0x3f;

   /* f46: add[1:3,5,7] -> b12; add[4] -> b8; add[6] -> b10. */
   out->bytes[8] |= addend & 0x10;
   out->bytes[10] |= (addend >> 6) & 0x1;
   out->bytes[12] |= addend & 0xae;
   out->length = sizeof(canonical);
   return true;
}

enum agx3_barrier_enc_mask {
   AGX3_BARRIER_ENC_B = 1u << 0,
   AGX3_BARRIER_ENC_C = 1u << 1,
   AGX3_BARRIER_ENC_D = 1u << 2,
   AGX3_BARRIER_ENC_CD = AGX3_BARRIER_ENC_C | AGX3_BARRIER_ENC_D,
   AGX3_BARRIER_ENC_ALL = AGX3_BARRIER_ENC_B | AGX3_BARRIER_ENC_CD,
};

struct agx3_barrier_desc {
   uint8_t enc_mask;
   uint8_t nfields;
   bool two_word;
   bool agx3b_default_slot1_wait;
   struct agx3_field_kv fields[6];
};

/*
 * Semantic barrier descriptors shared across AGX3B, AGX3C, and AGX3D.
 *
 * The barrier fields mean the same on all three encodings: memory class
 * (f24 device, f25 SCS, f26 threadgroup, f27 imageblock, f28 texture), f29
 * threadgroup rendezvous, f30 scope selector, f39 threadgroup memory scope,
 * f40 fence/memory-only flag, and f41 texture barrier flag. AGX3C and AGX3D
 * prepend fixed selector fields {14, 3}, {15, 9}; two-word texture barriers
 * emit word 0 with f30=4 (plus any scoreboard wait bits in f16..f21 on AGX3B
 * or f16..f23 on AGX3C/AGX3D) followed by word 1 with f30=3 and wait=0.
 */
static const struct agx3_barrier_desc agx3_barrier_descs[] = {
   [AGX3_BARRIER_SCOPE_EXECUTION] = {
      .enc_mask = AGX3_BARRIER_ENC_ALL,
      .nfields = 3,
      .fields = {{29, 1}, {30, 2}, {39, 1}},
   },
   [AGX3_BARRIER_SCOPE_THREADGROUP] = {
      .enc_mask = AGX3_BARRIER_ENC_ALL,
      .nfields = 4,
      .fields = {{26, 1}, {29, 1}, {30, 2}, {39, 1}},
   },
   [AGX3_BARRIER_SCOPE_DEVICE] = {
      .enc_mask = AGX3_BARRIER_ENC_ALL,
      .nfields = 4,
      .fields = {{24, 1}, {29, 1}, {30, 5}, {39, 1}},
   },
   [AGX3_BARRIER_SCOPE_TEXTURE] = {
      .enc_mask = AGX3_BARRIER_ENC_ALL,
      .nfields = 6,
      .two_word = true,
      .fields = {{28, 1}, {29, 1}, {30, 4}, {39, 1}, {40, 1}, {41, 1}},
   },
   /* Memory-only device fence: valid in a single active lane. */
   [AGX3_BARRIER_SCOPE_DEVICE_FENCE] = {
      .enc_mask = AGX3_BARRIER_ENC_ALL,
      .nfields = 4,
      .fields = {{24, 1}, {30, 5}, {39, 1}, {40, 1}},
   },
   [AGX3_BARRIER_SCOPE_TEXTURE_FENCE] = {
      .enc_mask = AGX3_BARRIER_ENC_B,
      .nfields = 4,
      .two_word = true,
      .fields = {{28, 1}, {30, 4}, {40, 1}, {41, 1}},
   },
   /* texture.fence() / atomic_thread_fence(mem_texture) at device or simd
    * scope. On AGX3B, a zero wait_mask preserves the canonical slot-1 wait
    * bit (f16=1); an explicit non-zero wait_mask replaces it. */
   [AGX3_BARRIER_SCOPE_TEXTURE_FENCE_WAIT] = {
      .enc_mask = AGX3_BARRIER_ENC_ALL,
      .nfields = 4,
      .two_word = true,
      .agx3b_default_slot1_wait = true,
      .fields = {{28, 1}, {30, 4}, {40, 1}, {41, 1}},
   },
   /* atomic_thread_fence(mem_texture, thread_scope_threadgroup). */
   [AGX3_BARRIER_SCOPE_TEXTURE_FENCE_THREADGROUP] = {
      .enc_mask = AGX3_BARRIER_ENC_CD,
      .nfields = 5,
      .two_word = true,
      .fields = {{28, 1}, {30, 4}, {39, 1}, {40, 1}, {41, 1}},
   },
   /* Captured mesh_amplified entry before reading SR62/63 and LDDEV payload. */
   [AGX3_BARRIER_SCOPE_MESH_PAYLOAD_ENTRY] = {
      .enc_mask = AGX3_BARRIER_ENC_CD,
      .nfields = 3,
      .fields = {{24, 1}, {30, 3}, {40, 1}},
   },
   [AGX3_BARRIER_SCOPE_OBJECT_PAYLOAD_EXIT] = {
      .enc_mask = AGX3_BARRIER_ENC_CD,
      .nfields = 4,
      .fields = {{24, 1}, {30, 4}, {39, 1}, {40, 1}},
   },
   /* Memory-only threadgroup fence: threadgroup barrier with f29 cleared and
    * f40 set so divergent control flow never stalls on a rendezvous. */
   [AGX3_BARRIER_SCOPE_THREADGROUP_FENCE] = {
      .enc_mask = AGX3_BARRIER_ENC_ALL,
      .nfields = 4,
      .fields = {{26, 1}, {30, 2}, {39, 1}, {40, 1}},
   },
   /* Workgroup barrier over the compute imageblock (f27). */
   [AGX3_BARRIER_SCOPE_IMAGEBLOCK] = {
      .enc_mask = AGX3_BARRIER_ENC_B,
      .nfields = 4,
      .fields = {{27, 1}, {29, 1}, {30, 2}, {39, 1}},
   },
   /* M5/M6 RT SCS publish/ordering barrier (17 09 00 06 00 00). */
   [AGX3_BARRIER_SCOPE_SCS_PUBLISH] = {
      .enc_mask = AGX3_BARRIER_ENC_CD,
      .nfields = 3,
      .fields = {{25, 1}, {30, 1}, {39, 1}},
   },
};

static uint8_t
agx3_barrier_enc_bit(enum agx_isa_encoding encoding)
{
   switch (encoding) {
   case AGX_ISA_ENCODING_AGX3B:
      return AGX3_BARRIER_ENC_B;
   case AGX_ISA_ENCODING_AGX3C:
      return AGX3_BARRIER_ENC_C;
   case AGX_ISA_ENCODING_AGX3D:
      return AGX3_BARRIER_ENC_D;
   default:
      return 0;
   }
}

bool
agx3_pack_scoped_barrier_wait(enum agx_isa_encoding encoding,
                              enum agx3_barrier_scope scope,
                              uint16_t wait_mask,
                              struct agx3_encoded_scoped_barrier *out)
{
   if (out == NULL)
      return false;

   memset(out, 0, sizeof(*out));
   if (!agx3_wait_mask_valid(encoding, wait_mask))
      return false;

   if (scope == AGX3_BARRIER_SCOPE_SUBGROUP_SHARED)
      return wait_mask == 0;

   const uint8_t enc_bit = agx3_barrier_enc_bit(encoding);
   const unsigned idx = (unsigned)scope;
   if (idx >= (sizeof(agx3_barrier_descs) / sizeof(agx3_barrier_descs[0])))
      return false;

   const struct agx3_barrier_desc *desc = &agx3_barrier_descs[idx];
   if (!(desc->enc_mask & enc_bit) || desc->nfields == 0)
      return false;

   struct agx3_field_kv base[8];
   unsigned nbase = 0;
   if (encoding != AGX_ISA_ENCODING_AGX3B) {
      base[nbase++] = (struct agx3_field_kv){14, 3};
      base[nbase++] = (struct agx3_field_kv){15, 9};
   }
   for (unsigned i = 0; i < desc->nfields; ++i)
      base[nbase++] = desc->fields[i];

   const uint16_t effective_wait =
      (encoding == AGX_ISA_ENCODING_AGX3B && desc->agx3b_default_slot1_wait &&
       wait_mask == 0)
         ? 1u
         : wait_mask;
   struct agx3_field_kv wait[8];
   const unsigned nwait =
      agx3_bind_append_wait_fields(encoding, 16, effective_wait, wait, 0);

   const int ep = agx3_bind_ep(encoding, 0);
   uint8_t len0 = 0;
   if (!agx3_bind_compose(encoding, AGX3_MN_barrier, ep, base, nbase,
                          nwait ? wait : NULL, nwait, out->bytes, &len0) ||
       len0 != 6) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   if (desc->two_word) {
      const struct agx3_field_kv word1_ov = {30, 3};
      uint8_t len1 = 0;
      if (!agx3_bind_compose(encoding, AGX3_MN_barrier, ep, base, nbase,
                             &word1_ov, 1, out->bytes + 6, &len1) ||
          len1 != 6) {
         memset(out, 0, sizeof(*out));
         return false;
      }
      out->length = 12;
   } else {
      out->length = 6;
   }
   return true;
}

bool
agx3_pack_scoped_barrier(enum agx_isa_encoding encoding,
                         enum agx3_barrier_scope scope,
                         struct agx3_encoded_scoped_barrier *out)
{
   return agx3_pack_scoped_barrier_wait(encoding, scope, 0, out);
}

bool
agx3_scoped_barrier_matches_any_wait(
   enum agx_isa_encoding encoding,
   const struct agx3_encoded_scoped_barrier *bar, const uint8_t *bytes)
{
   if (bar == NULL || bytes == NULL || bar->length < 6 ||
       bar->length > AGX3_SCOPED_BARRIER_MAX_LENGTH)
      return false;

   /* Scoreboard wait bits in the first 6-byte barrier word:
    *   AGX3B:       byte 1[7:4] (f16..f19), byte 2[1:0] (f20..f21)
    *   AGX3C/AGX3D: byte 3[6:5] (f22..f23), byte 5[7:2] (f16..f21)
    */
   uint8_t mask[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      mask[1] = 0x0f;
      mask[2] = 0xfc;
   } else if (encoding == AGX_ISA_ENCODING_AGX3C ||
              encoding == AGX_ISA_ENCODING_AGX3D) {
      mask[3] = 0x9f;
      mask[5] = 0x03;
   } else {
      return false;
   }

   for (unsigned i = 0; i < 6; ++i) {
      if ((bytes[i] & mask[i]) != (bar->bytes[i] & mask[i]))
         return false;
   }
   return bar->length == 6 ||
          memcmp(bytes + 6, bar->bytes + 6, bar->length - 6) == 0;
}

bool
agx3_pack_threadgroup_barrier(
   enum agx_isa_encoding encoding,
   struct agx3_encoded_threadgroup_barrier *out)
{
   if (out == NULL)
      return false;

   struct agx3_encoded_scoped_barrier scoped;
   if (!agx3_pack_scoped_barrier(encoding, AGX3_BARRIER_SCOPE_THREADGROUP,
                                 &scoped))
      return false;

   memcpy(out->bytes, scoped.bytes, AGX3_THREADGROUP_BARRIER_LENGTH);
   out->length = AGX3_THREADGROUP_BARRIER_LENGTH;
   return true;
}

bool
agx3_pack_simd_broadcast_f32_imm(
   enum agx_isa_encoding encoding, uint16_t dest, uint16_t src, uint8_t lane,
   struct agx3_encoded_simd_broadcast_f32_imm *out)
{
   if (out == NULL || !agx_isa_is_agx3(encoding) || (dest & 1) != 0 ||
       (src & 1) != 0 || (lane != 0 && lane != 3))
      return false;

   const uint16_t register_limit =
      encoding == AGX_ISA_ENCODING_AGX3B ? 192 : 256;
   if (dest >= register_limit || src >= register_limit)
      return false;

   memset(out, 0, sizeof(*out));
   if (encoding == AGX_ISA_ENCODING_AGX3B) {
      /* simdbcast.ep0, f9=2 f10=2 f23=2 f24=2 f27=1 f37=1 f38=1
       * f49=1.  The register/lane placements are the grade-A f2/f16/f29
       * roles separated by SD_dst2 and SB_bcast0/SB_bcast3. */
      static const uint8_t canonical[AGX3_SIMD_BROADCAST_F32_IMM_LENGTH] = {
         0x47, 0x04, 0x56, 0x00, 0x02, 0x00, 0x00, 0x2c, 0x04, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));
      out->bytes[3] |= dest;
      out->bytes[5] |= (src & 0x7f) << 1;
      out->bytes[6] |= src >> 7;
      out->bytes[6] |= lane << 1;
   } else {
      /* simdbcast.ep0, f9=2 f10=2 f23=2 f24=2 f27=1 f37=1 f38=1
       * f42=3 f43=154 f51=1. */
      static const uint8_t canonical[AGX3_SIMD_BROADCAST_F32_IMM_LENGTH] = {
         0x2f, 0x00, 0x21, 0x1a, 0x20, 0x00, 0xa8, 0x02, 0x38, 0x00,
      };
      memcpy(out->bytes, canonical, sizeof(canonical));

      /* f2 (destination); the unobserved ninth bit is intentionally absent. */
      out->bytes[0] |= ((dest >> 1) & 0x1) << 4;
      out->bytes[0] |= ((dest >> 4) & 0x1) << 7;
      out->bytes[7] |= ((dest >> 2) & 0x3) << 3;
      out->bytes[7] |= ((dest >> 5) & 0x1) << 5;
      out->bytes[2] |= ((dest >> 6) & 0x1) << 7;
      out->bytes[2] |= ((dest >> 7) & 0x1) << 3;

      /* f16 (source); likewise bounded to the witnessed eight-bit domain. */
      out->bytes[1] |= src & 0x2;
      out->bytes[3] |= (src & 0x1c) << 3;
      out->bytes[5] |= (src & 0x20) << 2;
      out->bytes[8] |= (src >> 6) & 0x3;

      /* f29 immediate lane. */
      out->bytes[8] |= (lane & 0x3) << 6;
   }

   out->length = AGX3_SIMD_BROADCAST_F32_IMM_LENGTH;
   return true;
}

bool
agx3_pack_end(enum agx_isa_encoding encoding, struct agx3_encoded_end *out)
{
   if (!agx_isa_is_agx3(encoding) || out == NULL)
      return false;

   memset(out, 0, sizeof(*out));
   out->bytes[0] = 0x0e;
   out->length = AGX3_END_LENGTH;
   return true;
}
