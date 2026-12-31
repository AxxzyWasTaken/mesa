/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <string>
#include <utility>
#include "agx3_compose/agx3_decode.h"
#include "util/bitset.h"
extern "C" {
#include "agx3_transcode.h"
#include "aurora/isa/disasm.h"
}
#include "agx3_uniform_integer_instr.h"
#include "agx_builder.h"
#include "agx_test.h"

TEST(AGX3UniformInteger, LoweringRetainsNativeOperands)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (unsigned op = 0; op < 10; ++op) {
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         agx_index r = agx_temp(b->shader, size);
         agx_index u = agx_uniform(504, size);
         agx_index dest = agx_temp(b->shader, size);
         agx_instr *I;
         if (op < 3) {
            agx_index rhs = r;
            rhs.neg = op == 1;
            I = agx_iadd_to(b, dest, u, rhs, op == 2 ? 3 : 0);
         } else if (op == 3) {
            I = agx_imad_to(b, dest, u, r, agx_uniform(508, size), 0);
         } else {
            const unsigned tables[] = {0x8, 0xe, 0x6, 0x7, 0x1, 0x2};
            I = agx_bitop_to(b, dest, u, r, tables[op - 4]);
         }
         agx_lower_uniform_sources(b->shader);
         ASSERT_EQ(I->src[0].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(I->src[0].value, 504u);
         if (op == 3) {
            EXPECT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
         }

         /* The preserved operation must remain encodable after allocation,
          * including register cache hints and a full dependency mask. */
         I->dest[0] = agx_register(2, size);
         I->src[1].type = AGX_INDEX_REGISTER;
         I->src[1].value = 0;
         I->src[1].cache = true;
         agx3_uniform_integer_desc d;
         ASSERT_TRUE(agx3_uniform_integer_instruction(I, true, &d));
         d.wait_mask = 63;
         uint8_t bytes[16], length;
         EXPECT_TRUE(
            agx3_uniform_integer_encode(key.dev.encoding, &d, bytes, &length));
      }
   }
   ralloc_free(mem);
}

/* The table decoder only accepts fields that recompose to the input bytes.
 * Also check the stream disassembler recognizes the entire instruction. */
static void
check_agx3b_uniform(const agx_instr *I, unsigned uniform, unsigned shift)
{
   const bool mad = I->op == AGX_OPCODE_IMAD;
   const unsigned width = I->dest[0].size == AGX_SIZE_16 ? 1 : 2;
   agx3_uniform_integer_desc d;
   ASSERT_TRUE(
      agx3_uniform_integer_for_encoding(AGX_ISA_ENCODING_AGX3B, I, true, &d));
   d.wait_mask = 63;
   uint8_t bytes[16], length;
   ASSERT_TRUE(
      agx3_uniform_integer_encode(AGX_ISA_ENCODING_AGX3B, &d, bytes, &length));
   ASSERT_EQ(length, mad ? 12 : 10);
   const char *display = nullptr;
   ASSERT_EQ(agx3b_instr_length(bytes, length, &display), length);
   ASSERT_NE(display, nullptr);
   EXPECT_EQ(std::string(display, strcspn(display, " ")),
             mad ? "imadd" : "iadd");

   uint64_t f[AGX3_MAX_FIELDS] = {};
   ASSERT_GE(agx3_decode(&agx3b_table, bytes, length,
                         mad ? AGX3_MN_imadd : AGX3_MN_iadd, f),
             0);
   EXPECT_EQ(f[2], 4u);
   EXPECT_EQ(f[10], width);
   EXPECT_EQ(f[24], width);
   EXPECT_EQ(f[39], width);
   EXPECT_EQ(f[38], AGX3_UI_REGISTER);
   EXPECT_EQ(f[31], 2u);
   EXPECT_EQ(f[42], 1u); /* discard */
   if (mad) {
      EXPECT_EQ(f[23], AGX3_UI_REGISTER);
      EXPECT_EQ(f[16], 0u);
      EXPECT_EQ(f[25], 1u); /* cache */
      EXPECT_EQ(f[53], AGX3_UI_UNIFORM);
      EXPECT_EQ(f[47], uniform);
      EXPECT_EQ(f[54], width);
   } else {
      EXPECT_EQ(f[23], AGX3_UI_UNIFORM);
      EXPECT_EQ(f[17], uniform);
      EXPECT_EQ(f[53], 0u);
      EXPECT_EQ(f[54], shift);
   }
   for (unsigned i = 0; i < 6; ++i)
      EXPECT_EQ(f[(mad ? 60 : 45) + i], 1u);

   /* AGX3C also natively supports shifted uniform IADD and IMAD uniform
    * addends (with shift in f55 on AGX3C rather than f54 on AGX3B). */
   agx3_uniform_integer_desc m5_desc;
   ASSERT_TRUE(agx3_uniform_integer_for_encoding(AGX_ISA_ENCODING_AGX3C, I,
                                                 true, &m5_desc));
   m5_desc.wait_mask = 63;
   uint8_t m5_bytes[16], m5_length = 0;
   ASSERT_TRUE(agx3_uniform_integer_encode(AGX_ISA_ENCODING_AGX3C, &m5_desc,
                                           m5_bytes, &m5_length));
   uint64_t m5_f[AGX3_MAX_FIELDS] = {};
   ASSERT_GE(agx3_decode(&agx3c_table, m5_bytes, m5_length,
                         mad ? AGX3_MN_imadd32 : AGX3_MN_iadd32, m5_f),
             0);
   if (!mad) {
      EXPECT_EQ(m5_f[55], shift);
   }
}

TEST(AGX3UniformInteger, ShiftedUniformAdd)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (unsigned u : {12u, 504u}) {
         for (unsigned shift = 1; shift <= 4; ++shift) {
            SCOPED_TRACE(testing::Message()
                         << size << " u" << u << " <<" << shift);
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            agx_instr *I =
               agx_iadd_to(b, agx_temp(b->shader, size), agx_uniform(u, size),
                           agx_temp(b->shader, size), shift);
            agx_lower_uniform_sources(b->shader);
            ASSERT_EQ(I->src[0].type, AGX_INDEX_UNIFORM);
            I->dest[0] = agx_register(4, size);
            I->src[1] = agx_register(2, size);
            I->src[1].discard = true;
            check_agx3b_uniform(I, u, shift);
         }
      }
   }
   ralloc_free(mem);
}

TEST(AGX3UniformInteger, MadUniformAddend)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (unsigned u : {12u, 508u, size == AGX_SIZE_16 ? 511u : 510u}) {
         SCOPED_TRACE(testing::Message() << size << " u" << u);
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         agx_instr *I =
            agx_imad_to(b, agx_temp(b->shader, size), agx_temp(b->shader, size),
                        agx_temp(b->shader, size), agx_uniform(u, size), 0);
         agx_lower_uniform_sources(b->shader);
         ASSERT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
         I->dest[0] = agx_register(4, size);
         I->src[0] = agx_register(0, size);
         I->src[0].cache = true;
         I->src[1] = agx_register(2, size);
         I->src[1].discard = true;
         check_agx3b_uniform(I, u, 0);
      }
   }
   ralloc_free(mem);
}

TEST(AGX3UniformInteger, RejectsInvalidMadAddend)
{
   const auto enc = AGX_ISA_ENCODING_AGX3B;
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_instr *I = agx_imad_to(
      b, agx_register(4, AGX_SIZE_32), agx_register(0, AGX_SIZE_32),
      agx_register(2, AGX_SIZE_32), agx_uniform(510, AGX_SIZE_32), 0);
   agx3_uniform_integer_desc d, unused;
   ASSERT_TRUE(agx3_uniform_integer_for_encoding(enc, I, true, &d));
   uint8_t bytes[16], length;
   for (unsigned invalid : {511u, 512u}) {
      I->src[2].value = d.src[2].value = invalid;
      EXPECT_FALSE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
      EXPECT_FALSE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
   }

   I->src[2] = agx_register(6, AGX_SIZE_32);
   d.src[2] = {AGX3_UI_REGISTER, 6};
   EXPECT_FALSE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
   EXPECT_FALSE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
   ralloc_free(mem);
}

TEST(AGX3UniformInteger, RejectsUnsupportedShifts)
{
   const auto enc = AGX_ISA_ENCODING_AGX3B;
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_index r = agx_register(2, AGX_SIZE_32);
   agx_index u = agx_uniform(12, AGX_SIZE_32);
   agx_instr *I = agx_iadd_to(b, agx_register(4, AGX_SIZE_32), u, r, 2);
   agx3_uniform_integer_desc d, unused;
   ASSERT_TRUE(agx3_uniform_integer_for_encoding(enc, I, true, &d));
   uint8_t bytes[16], length;
   I->shift = d.shift = 5;
   EXPECT_FALSE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
   EXPECT_FALSE(agx3_uniform_integer_encode(enc, &d, bytes, &length));

   /* AGX3B supports shifted subtraction (U - (R << 2)) and shifted addition
    * with a uniform second source (R + (U << 2)), preserving operand order so
    * shift applies to src[1] alone. */
   I->shift = d.shift = 2;
   I->src[1].neg = true;
   d.op = AGX3_UI_SUB;
   EXPECT_TRUE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
   ASSERT_TRUE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
   uint64_t f[AGX3_MAX_FIELDS] = {};
   ASSERT_GE(agx3_decode(&agx3b_table, bytes, length, AGX3_MN_isub, f), 0);
   EXPECT_EQ(f[23], 3u);
   EXPECT_EQ(f[17], 12u);
   EXPECT_EQ(f[38], 2u);
   EXPECT_EQ(f[31], 2u);
   EXPECT_EQ(f[54], 2u);

   I->src[0] = r;
   I->src[1] = u;
   I->src[1].neg = false;
   d.op = AGX3_UI_ADD;
   std::swap(d.src[0], d.src[1]);
   EXPECT_TRUE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
   ASSERT_TRUE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
   memset(f, 0, sizeof(f));
   ASSERT_GE(agx3_decode(&agx3b_table, bytes, length, AGX3_MN_iadd, f), 0);
   EXPECT_EQ(f[23], 2u);
   EXPECT_EQ(f[16], 2u);
   EXPECT_EQ(f[38], 3u);
   EXPECT_EQ(f[32], 12u);
   EXPECT_EQ(f[54], 2u);
   ralloc_free(mem);
}

TEST(AGX3UniformInteger, Agx3bImmediatesAndMultiUniformParity)
{
   const auto enc = AGX_ISA_ENCODING_AGX3B;
   uint8_t bytes[16], length = 0;

   /* U + imm8, imm8 - U, U + (imm8 << 2), bit_and(U, imm8), bit_andc(R, U). */
   struct Case {
      agx3_uniform_integer_op op;
      agx3_mnemonic mn;
      agx3_uniform_integer_src s0, s1;
      uint8_t shift;
      uint8_t expect_k0, expect_k1;
   };
   const agx3_uniform_integer_src r = {AGX3_UI_REGISTER, 12, false, true};
   const agx3_uniform_integer_src u = {AGX3_UI_UNIFORM, 300, false, false};
   const agx3_uniform_integer_src imm = {AGX3_UI_IMMEDIATE, 0x5a, false, false};
   const Case cases[] = {
      {AGX3_UI_ADD, AGX3_MN_iadd, u, imm, 0, 3, 1},
      {AGX3_UI_ADD, AGX3_MN_iadd, imm, u, 0, 1, 3},
      {AGX3_UI_SUB, AGX3_MN_isub, u, imm, 0, 3, 1},
      {AGX3_UI_SUB, AGX3_MN_isub, imm, u, 0, 1, 3},
      {AGX3_UI_ADD, AGX3_MN_iadd, u, imm, 2, 3, 1},
      {AGX3_UI_AND, AGX3_MN_bit_and, u, imm, 0, 3, 1},
      {AGX3_UI_OR, AGX3_MN_bit_or, imm, u, 0, 1, 3},
      {AGX3_UI_ANDC, AGX3_MN_bit_andc, r, u, 0, 2, 3},
   };
   for (const auto &c : cases) {
      agx3_uniform_integer_desc d = {};
      d.op = c.op;
      d.dest = 8;
      d.shift = c.shift;
      d.wait_mask = 0x15;
      d.src[0] = c.s0;
      d.src[1] = c.s1;
      ASSERT_TRUE(agx3_uniform_integer_encode(enc, &d, bytes, &length))
         << "op=" << c.op;
      uint64_t f[AGX3_MAX_FIELDS] = {};
      ASSERT_GE(agx3_decode(&agx3b_table, bytes, length, c.mn, f), 0)
         << "op=" << c.op;
      const unsigned k1_field = c.op >= AGX3_UI_AND ? 37u : 38u;
      EXPECT_EQ(f[23], c.expect_k0);
      EXPECT_EQ(f[k1_field], c.expect_k1);
      if (c.shift) {
         EXPECT_EQ(f[54], c.shift);
      }
   }

   /* IMAD multi-uniform & immediate parity: U*R+U, R*U+U, U*R+imm8. */
   const agx3_uniform_integer_src u2 = {AGX3_UI_UNIFORM, 304, false, false};
   const agx3_uniform_integer_src mad_shapes[3][3] = {
      {u, r, u2},
      {r, u, u2},
      {u, r, imm},
   };
   for (bool half : {false, true}) {
      for (const auto &sh : mad_shapes) {
         agx3_uniform_integer_desc d = {};
         d.op = AGX3_UI_MAD;
         d.half = half;
         d.dest = half ? 9 : 8;
         d.wait_mask = 0x2a;
         for (unsigned i = 0; i < 3; ++i)
            d.src[i] = sh[i];
         ASSERT_TRUE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
         uint64_t f[AGX3_MAX_FIELDS] = {};
         ASSERT_GE(agx3_decode(&agx3b_table, bytes, length, AGX3_MN_imadd, f),
                   0);
         uint16_t decoded_wait = 0;
         for (unsigned bit = 0; bit < 6; ++bit)
            if (f[60 + bit])
               decoded_wait |= (uint16_t)(1u << bit);
         EXPECT_EQ(decoded_wait, 0x2au);
      }
   }

   /* Negative checks: imm > 255, two uniforms in binary op, two uniform
    * multipliers in IMAD, and AGX3B GPR >= 192 remain rejected. */
   {
      agx3_uniform_integer_desc bad = {};
      bad.op = AGX3_UI_ADD;
      bad.dest = 8;
      bad.src[0] = u;
      bad.src[1] = {AGX3_UI_IMMEDIATE, 256, false, false};
      EXPECT_FALSE(agx3_uniform_integer_encode(enc, &bad, bytes, &length));
      bad.src[1] = u2;
      EXPECT_FALSE(agx3_uniform_integer_encode(enc, &bad, bytes, &length));
      bad.op = AGX3_UI_MAD;
      bad.src[0] = u;
      bad.src[1] = u2;
      bad.src[2] = r;
      EXPECT_FALSE(agx3_uniform_integer_encode(enc, &bad, bytes, &length));
      bad.src[1] = {AGX3_UI_REGISTER, 192, false, false};
      bad.src[2] = u2;
      EXPECT_FALSE(agx3_uniform_integer_encode(enc, &bad, bytes, &length));
   }

   /* Late-round IMAD multiplier promotion on AGX3B promotes both 16-bit and
    * 32-bit constants without crowding the ordinary <256 round. */
   for (unsigned bits : {16u, 32u}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = enc;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      const auto size = bits == 16 ? AGX_SIZE_16 : AGX_SIZE_32;
      agx_index rv = agx_temp(b->shader, size);
      agx_index mv = agx_mov_imm(b, bits, bits == 16 ? 0x1357 : 1664525);
      agx_index cv = agx_mov_imm(b, bits, bits == 16 ? 0x2468 : 1013904223);
      agx_instr *I = agx_imad_to(b, agx_temp(b->shader, size), rv, mv, cv, 0);
      agx_opt_promote_m5_float_constants(b->shader);
      EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM) << bits;
      EXPECT_EQ(I->src[2].type, AGX_INDEX_UNIFORM) << bits;
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM) << bits;
      EXPECT_EQ(I->src[2].type, AGX_INDEX_UNIFORM) << bits;
      ralloc_free(mem);
   }
}

TEST(AGX3UniformInteger, PromotesMadAddendOnAGX3)
{
   for (auto enc : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (unsigned bits : {16u, 32u}) {
         for (bool late : {false, true}) {
            void *mem = ralloc_context(NULL);
            agx_shader_key key = {};
            key.dev.encoding = enc;
            SCOPED_TRACE(testing::Message()
                         << enc << " bits=" << bits << " late=" << late);
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            b->shader->out = rzalloc(mem, struct agx_shader_info);
            b->shader->out->push_count = 508;
            const auto size = bits == 16 ? AGX_SIZE_16 : AGX_SIZE_32;
            const uint32_t value = bits == 16 ? 0x4321 : 0x87654321;
            agx_index c = agx_mov_imm(b, bits, value);
            agx_instr *I = agx_imad_to(b, agx_temp(b->shader, size),
                                       agx_temp(b->shader, size),
                                       agx_temp(b->shader, size), c, 0);
            if (late)
               agx_opt_promote_m5_float_constants(b->shader);
            else
               agx_opt_promote_constants(b->shader);

            /* On AGX3C, R*R+U addend promotion stays in the late round so it
             * never displaces <256 uniforms in the ordinary round. */
            if (enc == AGX_ISA_ENCODING_AGX3B || late) {
               ASSERT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
               EXPECT_EQ(I->src[2].value, 508u);
               EXPECT_EQ(b->shader->out->rodata.base_uniform, 508u);
               EXPECT_EQ(memcmp(b->shader->rodata, &value, bits / 8), 0);
               agx_lower_uniform_sources(b->shader);
               EXPECT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
            } else {
               EXPECT_EQ(I->src[2].type, AGX_INDEX_NORMAL);
               EXPECT_EQ(b->shader->out->push_count, 508u);
            }
            ralloc_free(mem);
         }
      }
   }
}

TEST(AGX3UniformInteger, LoweringCopiesUnsupportedDomains)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (unsigned variant = 0; variant < 7; ++variant) {
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(12, AGX_SIZE_32);
      if (variant == 0)
         u.size = AGX_SIZE_16;
      if (variant == 1)
         u.value = 511;
      if (variant == 2)
         r = agx_uniform(14, AGX_SIZE_32);
      if (variant == 3)
         u.neg = true;
      if (variant == 4)
         u.abs = true;
      agx_instr *I = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32), u, r,
                                 variant == 5 ? 5 : 0);
      if (variant == 6)
         I->saturate = true;
      agx3_uniform_integer_desc d;
      EXPECT_FALSE(agx3_uniform_integer_instruction(I, false, &d));
      agx_lower_uniform_sources(b->shader);
      EXPECT_NE(I->src[0].type, AGX_INDEX_UNIFORM);
   }
   ralloc_free(mem);
}


TEST(AGX3UniformInteger, M5MadNativeBytesAndDomains)
{
   struct Witness {
      const char *hex;
      unsigned dest, a, u, c, wait;
      bool c_uniform, a_cache, a_discard, c_discard;
   } cases[] = {
      {"3782041a2100a112988442000500", 10, 2, 18, 20, 0,
       true, true, false, false},
      {"2f00041a2100a102a88442000f00", 0, 0, 18, 14, 128,
       true, false, true, false},
      {"2708047a2500a1020880e0000400", 0, 0, 12, 4, 2,
       false, false, true, true},
   };
   for (const auto &w : cases) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(w.u, AGX_SIZE_32);
      agx_index c = w.c_uniform ? agx_uniform(w.c, AGX_SIZE_32)
                               : agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_imad_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                 w.c_uniform ? r : u,
                                 w.c_uniform ? u : r, c, 0);
      agx3_uniform_integer_desc d;
      ASSERT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                    false, &d));
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(I->src[w.c_uniform ? 1 : 0].type, AGX_INDEX_UNIFORM);
      I->dest[0] = agx_register(w.dest, AGX_SIZE_32);
      unsigned slot = w.c_uniform ? 0 : 1;
      I->src[slot] = agx_register(w.a, AGX_SIZE_32);
      I->src[slot].cache = w.a_cache;
      I->src[slot].discard = w.a_discard;
      if (!w.c_uniform) {
         I->src[2] = agx_register(w.c, AGX_SIZE_32);
         I->src[2].discard = w.c_discard;
      }
      ASSERT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                    true, &d));
      d.wait_mask = w.wait;
      uint8_t bytes[16], length;
      ASSERT_TRUE(agx3_uniform_integer_encode(key.dev.encoding, &d, bytes,
                                              &length));
      ASSERT_EQ(length, 14);
      for (unsigned j = 0; j < length; j++) {
         unsigned expected;
         ASSERT_EQ(sscanf(w.hex + 2*j, "%2x", &expected), 1);
         EXPECT_EQ(bytes[j], expected) << "byte " << j << " witness " << w.hex;
      }
      auto half_d = d;
      half_d.half = true;
      EXPECT_TRUE(agx3_uniform_integer_encode(key.dev.encoding, &half_d,
                                              bytes, &length));
      auto zero_d = d;
      zero_d.src[2] = {AGX3_UI_ZERO, 0, false, false};
      EXPECT_TRUE(agx3_uniform_integer_encode(key.dev.encoding, &zero_d,
                                              bytes, &length));
      auto invalid = d;
      invalid.shift = 3;
      EXPECT_FALSE(agx3_uniform_integer_encode(key.dev.encoding, &invalid,
                                               bytes, &length));
      ralloc_free(mem);
   }
}

TEST(AGX3UniformInteger, M5ExtendedFormsAndAgx3dTranscode)
{
   auto check_encode_and_transcode = [&](const agx3_uniform_integer_desc &d,
                                         enum agx3_mnemonic mn) {
      uint8_t bytes[16] = {};
      uint8_t length = 0;
      ASSERT_TRUE(agx3_uniform_integer_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes,
                                              &length));
      ASSERT_GT(length, 0u);

      uint64_t f_c[AGX3_MAX_FIELDS] = {};
      ASSERT_GE(agx3_decode(&agx3c_table, bytes, length, mn, f_c), 0);
      EXPECT_EQ(f_c[2], d.dest);
      EXPECT_EQ(f_c[10], d.half ? 1u : 2u);
      if (d.op == AGX3_UI_ADD || d.op == AGX3_UI_SUB) {
         EXPECT_EQ(f_c[55], d.shift);
      }

      struct util_dynarray bin;
      util_dynarray_init(&bin, NULL);
      memcpy(util_dynarray_grow_bytes(&bin, 1, length), bytes, length);
      const char *why = nullptr;
      unsigned fail_offset = 0;
      EXPECT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_offset))
         << (why ? why : "unknown");
      uint64_t f_d[AGX3_MAX_FIELDS] = {};
      ASSERT_GE(agx3_decode(&agx3d_table, (const uint8_t *)bin.data, bin.size,
                            mn, f_d),
                0);
      EXPECT_EQ(f_d[2], d.dest);
      EXPECT_EQ(f_d[10], d.half ? 1u : 2u);
      if (d.op == AGX3_UI_ADD || d.op == AGX3_UI_SUB) {
         EXPECT_EQ(f_d[55], d.shift);
      }
      util_dynarray_fini(&bin);
   };

   /* 16-bit and 32-bit iadd32/isub32 with shifts 0..4, both U op R and R op U,
    * including U - R and 8-slot wait masks. */
   for (bool half : {false, true}) {
      for (auto op : {AGX3_UI_ADD, AGX3_UI_SUB}) {
         for (bool u_first : {false, true}) {
            for (uint8_t shift = 0; shift <= 4; ++shift) {
               SCOPED_TRACE(testing::Message()
                            << "half=" << half << " op=" << op
                            << " u_first=" << u_first
                            << " shift=" << (unsigned)shift);
               agx3_uniform_integer_desc d = {};
               d.op = op;
               d.half = half;
               d.dest = half ? 5 : 4;
               d.shift = shift;
               d.wait_mask = 0xa5;
               agx3_uniform_integer_src u = {AGX3_UI_UNIFORM,
                                             (uint16_t)(half ? 511 : 508),
                                             false, false};
               agx3_uniform_integer_src r = {AGX3_UI_REGISTER,
                                             (uint16_t)(half ? 7 : 6), true,
                                             false};
               d.src[0] = u_first ? u : r;
               d.src[1] = u_first ? r : u;
               check_encode_and_transcode(
                  d, op == AGX3_UI_SUB ? AGX3_MN_isub32 : AGX3_MN_iadd32);
            }
         }
      }
   }

   /* 16-bit and 32-bit imadd32: R*R+U, R*U+#0, U*R+#0, R*U+R, R*U+U. */
   for (bool half : {false, true}) {
      agx3_uniform_integer_src r0 = {AGX3_UI_REGISTER,
                                     (uint16_t)(half ? 3 : 2), true, false};
      agx3_uniform_integer_src r1 = {AGX3_UI_REGISTER,
                                     (uint16_t)(half ? 5 : 4), false, true};
      agx3_uniform_integer_src u0 = {AGX3_UI_UNIFORM,
                                     (uint16_t)(half ? 509 : 506), false,
                                     false};
      agx3_uniform_integer_src u1 = {AGX3_UI_UNIFORM,
                                     (uint16_t)(half ? 511 : 508), false,
                                     false};
      agx3_uniform_integer_src z0 = {AGX3_UI_ZERO, 0, false, false};

      agx3_uniform_integer_src shapes[5][3] = {
         {r0, r1, u1},
         {r0, u0, z0},
         {u0, r0, z0},
         {r0, u0, r1},
         {r0, u0, u1},
      };
      for (unsigned s = 0; s < 5; ++s) {
         SCOPED_TRACE(testing::Message() << "half=" << half << " shape=" << s);
         agx3_uniform_integer_desc d = {};
         d.op = AGX3_UI_MAD;
         d.half = half;
         d.dest = half ? 9 : 8;
         d.wait_mask = 0xc3;
         memcpy(d.src, shapes[s], sizeof(d.src));
         check_encode_and_transcode(d, AGX3_MN_imadd32);
      }

      /* 16-bit and 32-bit uniform + 8-bit immediate forms for iadd32, isub32,
       * imadd32, and bitwise ops on AGX3C + AGX3D transcode. */
      agx3_uniform_integer_src imm0 = {AGX3_UI_IMMEDIATE, 0xab, false, false};
      agx3_uniform_integer_src imm1 = {AGX3_UI_IMMEDIATE, 0x37, false, false};
      for (auto op : {AGX3_UI_ADD, AGX3_UI_SUB}) {
         for (bool u_first : {false, true}) {
            for (uint8_t shift : {uint8_t(0), uint8_t(2)}) {
               agx3_uniform_integer_desc d = {};
               d.op = op;
               d.half = half;
               d.dest = half ? 9 : 8;
               d.shift = shift;
               d.wait_mask = 0x55;
               d.src[0] = u_first ? u0 : imm0;
               d.src[1] = u_first ? imm0 : u0;
               check_encode_and_transcode(
                  d, op == AGX3_UI_SUB ? AGX3_MN_isub32 : AGX3_MN_iadd32);
            }
         }
      }
      agx3_uniform_integer_src mad_imm_shapes[6][3] = {
         {r0, imm0, u1},
         {u0, imm0, r1},
         {imm0, u0, r1},
         {r0, u0, imm1},
         {u0, imm0, u1},
         {u0, imm0, imm1},
      };
      for (unsigned s = 0; s < 6; ++s) {
         SCOPED_TRACE(testing::Message()
                      << "half=" << half << " mad_imm_shape=" << s);
         agx3_uniform_integer_desc d = {};
         d.op = AGX3_UI_MAD;
         d.half = half;
         d.dest = half ? 9 : 8;
         d.wait_mask = 0x3c;
         memcpy(d.src, mad_imm_shapes[s], sizeof(d.src));
         check_encode_and_transcode(d, AGX3_MN_imadd32);
      }
      const std::pair<agx3_uniform_integer_op, agx3_mnemonic> bit_ops[] = {
         {AGX3_UI_AND, AGX3_MN_bit_and},
         {AGX3_UI_OR, AGX3_MN_bit_or},
         {AGX3_UI_XOR, AGX3_MN_bit_xor},
         {AGX3_UI_ANDC, AGX3_MN_bit_andc},
      };
      for (const auto &bo : bit_ops) {
         for (bool u_first : {false, true}) {
            agx3_uniform_integer_desc d = {};
            d.op = bo.first;
            d.half = half;
            d.dest = half ? 9 : 8;
            d.wait_mask = 0x11;
            d.src[0] = u_first ? u0 : imm0;
            d.src[1] = u_first ? imm0 : u0;
            check_encode_and_transcode(d, bo.second);
         }
      }
   }
}

TEST(AGX3UniformInteger, M5MadPromotesBothConstantsTogether)
{
   for (bool constant_first : {false, true}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index m = agx_mov_imm(b, 32, 1664525);
      agx_index c = agx_mov_imm(b, 32, 1013904223);
      agx_instr *I = agx_imad_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                 constant_first ? m : r,
                                 constant_first ? r : m, c, 0);
      agx_opt_promote_constants(b->shader);
      unsigned ms = constant_first ? 0 : 1;
      ASSERT_EQ(I->src[ms].type, AGX_INDEX_UNIFORM);
      ASSERT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
      uint32_t value;
      memcpy(&value, &b->shader->rodata[I->src[ms].value -
                  b->shader->out->rodata.base_uniform], sizeof(value));
      EXPECT_EQ(value, 1664525u);
      memcpy(&value, &b->shader->rodata[I->src[2].value -
                  b->shader->out->rodata.base_uniform], sizeof(value));
      EXPECT_EQ(value, 1013904223u);
      agx3_uniform_integer_desc d;
      EXPECT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                   false, &d));
      ralloc_free(mem);
   }
}


TEST(AGX3UniformInteger, M5MadPromotionRefusesUnwitnessedDomains)
{
   for (unsigned variant = 0; variant < 6; variant++) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = variant == 5 ? 510 : 16;
      auto size = variant == 0 ? AGX_SIZE_16 : AGX_SIZE_32;
      agx_index r = agx_temp(b->shader, size);
      agx_index m = agx_mov_imm(b, size == AGX_SIZE_16 ? 16 : 32, 1664525);
      agx_index c = agx_mov_imm(b, size == AGX_SIZE_16 ? 16 : 32, 1013904223);
      if (variant == 1)
         m.neg = true;
      if (variant == 2)
         c.abs = true;
      agx_instr *I = agx_imad_to(b, agx_temp(b->shader, size), r, m, c,
                                 variant == 3 ? 3 : 0);
      I->saturate = variant == 4;
      agx_opt_promote_constants(b->shader);
      EXPECT_NE(I->src[2].type, AGX_INDEX_UNIFORM) << variant;
      if (variant == 5) {
         EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
         agx3_uniform_integer_desc d;
         EXPECT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                      false, &d));
      } else {
         EXPECT_NE(I->src[1].type, AGX_INDEX_UNIFORM) << variant;
      }
      if (variant == 0) {
         /* 16-bit IMAD constants stay out of the ordinary round to avoid
          * crowding <256 uniforms, and promote in the late round. */
         agx_opt_promote_m5_float_constants(b->shader);
         EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
         agx3_uniform_integer_desc d;
         EXPECT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                      false, &d));
      }
      ralloc_free(mem);
   }
}

TEST(AGX3IntegerLowering, Agx3bLowersIabsToCompareSelect)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned bits : {16u, 32u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b lower iabs");
      nir_def *in = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
      nir_def *id = nir_load_subgroup_invocation(&b);
      nir_def *addr = nir_iadd(&b, in, nir_u2u64(&b, nir_ishl_imm(&b, id, 3)));
      nir_def *pair = nir_load_global(&b, 2, bits, addr);
      nir_def *diff =
         nir_isub(&b, nir_channel(&b, pair, 0), nir_channel(&b, pair, 1));
      nir_def *sad = nir_iabs(&b, diff);
      nir_def *single = nir_iabs(&b, nir_channel(&b, pair, 0));
      nir_store_global(&b, nir_iadd(&b, sad, single), out);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << bits;
      EXPECT_GT(part.info.stats.instrs, 0u) << bits;
      unsigned iabs_count = 0, ishr_count = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            if (op == nir_op_iabs)
               iabs_count++;
            else if (op == nir_op_ishr)
               ishr_count++;
         }
      }
      EXPECT_EQ(iabs_count, 0u) << bits;
      EXPECT_EQ(ishr_count, 0u) << bits;
      free(part.binary);
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
}

TEST(AGX3UniformInteger, Agx3dNarrowImadUniformAddend)
{
   for (bool sign_a : {false, true}) {
      for (bool sign_b : {false, true}) {
         SCOPED_TRACE(testing::Message()
                      << "sign_a=" << sign_a << " sign_b=" << sign_b);
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;

         agx_index a = agx_temp(b->shader, AGX_SIZE_16);
         agx_index m = agx_temp(b->shader, AGX_SIZE_16);
         if (!sign_a)
            a.abs = true;
         if (!sign_b)
            m.abs = true;
         agx_index u = agx_uniform(508, AGX_SIZE_32);
         agx_instr *I =
            agx_imad_to(b, agx_temp(b->shader, AGX_SIZE_32), a, m, u, 0);

         /* AGX3D accepts 16x16->32 IMAD with a 32-bit uniform addend;
          * non-AGX3D AGX3C and AGX3B still keep the domain closed. */
         agx3_uniform_integer_desc d;
         ASSERT_TRUE(agx3_uniform_integer_for_encoding_ext(
            AGX_ISA_ENCODING_AGX3C, true, I, false, &d));
         EXPECT_FALSE(agx3_uniform_integer_for_encoding_ext(
            AGX_ISA_ENCODING_AGX3C, false, I, false, &d));
         EXPECT_FALSE(agx3_uniform_integer_for_encoding_ext(
            AGX_ISA_ENCODING_AGX3B, false, I, false, &d));

         agx_lower_uniform_sources(b->shader);
         EXPECT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(I->src[2].value, 508u);

         I->dest[0] = agx_register(10, AGX_SIZE_32);
         I->src[0] = agx_register(7, AGX_SIZE_16);
         I->src[0].abs = !sign_a;
         I->src[0].discard = true;
         I->src[1] = agx_register(9, AGX_SIZE_16);
         I->src[1].abs = !sign_b;
         I->src[1].cache = true;
         ASSERT_TRUE(agx3_uniform_integer_for_encoding_ext(
            AGX_ISA_ENCODING_AGX3C, true, I, true, &d));
         EXPECT_TRUE(d.src[0].half);
         EXPECT_TRUE(d.src[1].half);
         EXPECT_FALSE(d.src[2].half);
         EXPECT_EQ(d.src[0].sign_extend, sign_a);
         EXPECT_EQ(d.src[1].sign_extend, sign_b);
         d.wait_mask = 0x5;

         uint8_t bytes[16] = {};
         uint8_t length = 0;
         ASSERT_TRUE(agx3_uniform_integer_encode(AGX_ISA_ENCODING_AGX3C, &d,
                                                 bytes, &length));
         ASSERT_GT(length, 0u);

         uint64_t f_c[AGX3_MAX_FIELDS] = {};
         ASSERT_GE(agx3_decode(&agx3c_table, bytes, length, AGX3_MN_imadd32, f_c),
                   0);
         EXPECT_EQ(f_c[2], 10u);
         EXPECT_EQ(f_c[10], 2u);
         EXPECT_EQ(f_c[16], 7u);
         EXPECT_EQ(f_c[24], 1u);
         EXPECT_EQ(f_c[28], sign_a ? 1u : 0u);
         EXPECT_EQ(f_c[31], 9u);
         EXPECT_EQ(f_c[39], 1u);
         EXPECT_EQ(f_c[43], sign_b ? 1u : 0u);
         EXPECT_EQ(f_c[47], 508u);
         EXPECT_EQ(f_c[53], 3u);
         EXPECT_EQ(f_c[54], 2u);

         struct util_dynarray bin = UTIL_DYNARRAY_INIT;
         memcpy(util_dynarray_grow_bytes(&bin, 1, length), bytes, length);
         const char *why = nullptr;
         unsigned fail_offset = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_offset))
            << (why ? why : "unknown");
         uint64_t f_d[AGX3_MAX_FIELDS] = {};
         ASSERT_GE(agx3_decode(&agx3d_table, (const uint8_t *)bin.data, bin.size,
                               AGX3_MN_imadd32, f_d),
                   0);
         EXPECT_EQ(f_d[2], 10u);
         EXPECT_EQ(f_d[10], 2u);
         EXPECT_EQ(f_d[24], 1u);
         EXPECT_EQ(f_d[28], sign_a ? 1u : 0u);
         EXPECT_EQ(f_d[39], 1u);
         EXPECT_EQ(f_d[43], sign_b ? 1u : 0u);
         EXPECT_EQ(f_d[53], 3u);
         EXPECT_EQ(f_d[54], 2u);
         util_dynarray_fini(&bin);
         ralloc_free(mem);
      }
   }
}

TEST(AGX3UniformInteger, Agx3dSaturatingUniformAddSub)
{
   enum shape_kind { SHAPE_UR, SHAPE_RU, SHAPE_UI };
   for (bool is_sub : {false, true}) {
      for (bool is_signed : {false, true}) {
         for (shape_kind shape : {SHAPE_UR, SHAPE_RU, SHAPE_UI}) {
            SCOPED_TRACE(testing::Message()
                         << "sub=" << is_sub << " signed=" << is_signed
                         << " shape=" << shape);
            void *mem = ralloc_context(NULL);
            agx_shader_key key = {};
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            b->shader->stage = MESA_SHADER_COMPUTE;

            const uint16_t imm_val = is_signed ? 127u : 255u;
            agx_index u = agx_uniform(508, AGX_SIZE_32);
            agx_index r = agx_temp(b->shader, AGX_SIZE_32);
            agx_index k = agx_immediate(imm_val);
            if (!is_signed) {
               u.abs = true;
               r.abs = true;
            }
            agx_index s0 = (shape == SHAPE_RU) ? r : u;
            agx_index s1 = (shape == SHAPE_UR) ? r : (shape == SHAPE_RU ? u : k);
            if (is_sub)
               s1 = agx_neg(s1);
            agx_instr *I =
               agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32), s0, s1, 0);
            I->saturate = true;

            agx3_uniform_integer_desc d;
            ASSERT_TRUE(agx3_uniform_integer_for_encoding_ext(
               AGX_ISA_ENCODING_AGX3C, true, I, false, &d));
            EXPECT_TRUE(d.saturate);
            EXPECT_FALSE(agx3_uniform_integer_for_encoding_ext(
               AGX_ISA_ENCODING_AGX3C, false, I, false, &d));
            EXPECT_FALSE(agx3_uniform_integer_for_encoding_ext(
               AGX_ISA_ENCODING_AGX3B, false, I, false, &d));

            agx_lower_uniform_sources(b->shader);
            const unsigned u_slot = (shape == SHAPE_RU) ? 1u : 0u;
            EXPECT_EQ(I->src[u_slot].type, AGX_INDEX_UNIFORM);
            EXPECT_EQ(I->src[u_slot].value, 508u);

            I->dest[0] = agx_register(10, AGX_SIZE_32);
            if (shape == SHAPE_UR) {
               I->src[1] = agx_register(12, AGX_SIZE_32);
               I->src[1].abs = !is_signed;
               I->src[1].neg = is_sub;
               I->src[1].discard = true;
            } else if (shape == SHAPE_RU) {
               I->src[0] = agx_register(12, AGX_SIZE_32);
               I->src[0].abs = !is_signed;
               I->src[0].cache = true;
            }
            ASSERT_TRUE(agx3_uniform_integer_for_encoding_ext(
               AGX_ISA_ENCODING_AGX3C, true, I, true, &d));
            EXPECT_TRUE(d.saturate);
            EXPECT_EQ(d.src[0].sign_extend, is_signed);
            EXPECT_EQ(d.src[1].sign_extend, is_signed);
            d.wait_mask = 0x5;

            uint8_t bytes[16] = {};
            uint8_t length = 0;
            ASSERT_TRUE(agx3_uniform_integer_encode(AGX_ISA_ENCODING_AGX3C, &d,
                                                    bytes, &length));
            ASSERT_GT(length, 0u);

            const enum agx3_mnemonic mn =
               is_sub ? AGX3_MN_isub32 : AGX3_MN_iadd32;
            uint64_t f_c[AGX3_MAX_FIELDS] = {};
            ASSERT_GE(agx3_decode(&agx3c_table, bytes, length, mn, f_c), 0);
            EXPECT_EQ(f_c[2], 10u);
            EXPECT_EQ(f_c[10], 2u);
            EXPECT_EQ(f_c[28], is_signed ? 1u : 0u);
            EXPECT_EQ(f_c[43], is_signed ? 1u : 0u);
            EXPECT_EQ(f_c[54], 1u);

            struct util_dynarray bin = UTIL_DYNARRAY_INIT;
            memcpy(util_dynarray_grow_bytes(&bin, 1, length), bytes, length);
            const char *why = nullptr;
            unsigned fail_offset = 0;
            ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_offset))
               << (why ? why : "unknown");
            uint64_t f_d[AGX3_MAX_FIELDS] = {};
            ASSERT_GE(agx3_decode(&agx3d_table, (const uint8_t *)bin.data,
                                  bin.size, mn, f_d),
                      0);
            EXPECT_EQ(f_d[2], 10u);
            EXPECT_EQ(f_d[28], is_signed ? 1u : 0u);
            EXPECT_EQ(f_d[43], is_signed ? 1u : 0u);
            EXPECT_EQ(f_d[54], 1u);
            util_dynarray_fini(&bin);

            /* Signed immediate >127, shifted saturating, and 16-bit saturating
             * must reject cleanly. */
            if (is_signed && shape == SHAPE_UI) {
               I->src[1] = is_sub ? agx_neg(agx_immediate(128))
                                  : agx_immediate(128);
               EXPECT_FALSE(agx3_uniform_integer_for_encoding_ext(
                  AGX_ISA_ENCODING_AGX3C, true, I, true, &d));
            }
            I->shift = 1;
            EXPECT_FALSE(agx3_uniform_integer_for_encoding_ext(
               AGX_ISA_ENCODING_AGX3C, true, I, true, &d));

            ralloc_free(mem);
         }
      }
   }
}
