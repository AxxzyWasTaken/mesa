/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx3_alu_core.h"
#include "agx3_compose/agx3_decode.h"
#include "agx_test.h"
extern "C" {
#include "agx3_transcode.h"
}

TEST(AGX3UniformShift, LowerPackAndDecode)
{
   void *mem = ralloc_context(NULL);
   for (unsigned target = 0; target < 3; ++target) {
      agx_shader_key key = {};
      const enum agx_isa_encoding enc =
         target == 0 ? AGX_ISA_ENCODING_AGX3B : AGX_ISA_ENCODING_AGX3C;
      const bool m5 = enc == AGX_ISA_ENCODING_AGX3C;
      const bool agx3d = target == 2;
      key.dev.encoding = enc;
      if (agx3d)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      const unsigned hi_dest_h = m5 ? 255u : 191u;
      const unsigned hi_dest_w = m5 ? 254u : 190u;
      const unsigned hi_src_w = m5 ? 252u : 188u;
      const unsigned wait_slots = m5 ? 8u : 6u;
      const agx3_table *tbl = agx3d ? &agx3d_table
                              : m5  ? &agx3c_table
                                    : &agx3b_table;
      for (auto mn : {AGX3_MN_sll, AGX3_MN_srl, AGX3_MN_sra}) {
         const bool asr = mn == AGX3_MN_sra;
         const unsigned first = asr ? 0 : 1;
         for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
            const bool half = size == AGX_SIZE_16;
            for (unsigned u : {0u, 254u, 256u, 510u}) {
               for (auto form :
                    {AGX3B_SHIFT_IMM, AGX3B_SHIFT_REG, AGX3B_SHIFT_UNIFORM}) {
                  SCOPED_TRACE(testing::Message()
                               << target << "/" << mn << "/" << size << "/" << u
                               << "/" << form);
                  agx_builder *b = agx_test_builder(mem);
                  b->shader->key = &key;
                  const bool reg_value = form == AGX3B_SHIFT_UNIFORM;
                  const bool reg_count = form == AGX3B_SHIFT_REG;
                  const bool imm = form == AGX3B_SHIFT_IMM;
                  const unsigned val = half && u ? u + 1 : u;
                  const unsigned amount = half ? 15 : 31;
                  agx_index x = reg_value ? agx_temp(b->shader, size)
                                          : agx_uniform(val, size);
                  agx_index n = imm         ? agx_immediate(amount)
                                : reg_count ? agx_temp(b->shader, AGX_SIZE_32)
                                            : agx_uniform(u, AGX_SIZE_32);
                  agx_index dst = agx_temp(b->shader, size);
                  agx_instr *I = asr ? agx_asr_to(b, dst, x, n)
                                 : mn == AGX3_MN_sll
                                    ? agx_bfi_to(b, dst, agx_zero(), x, n, 0)
                                    : agx_bfeil_to(b, dst, agx_zero(), x, n, 0);
                  agx_lower_uniform_sources(b->shader);
                  ASSERT_EQ(
                     list_length(&agx_start_block(b->shader)->instructions),
                     1u);
                  ASSERT_EQ(I->src[first].type, x.type);
                  ASSERT_EQ(I->src[first + 1].type, n.type);

                  I->dest[0] = agx_register(half ? hi_dest_h : hi_dest_w, size);
                  I->dest[0].cache = true;
                  const bool cache = u < 256;
                  if (!imm) {
                     agx_index &r = I->src[reg_value ? first : first + 1];
                     r = agx_register(hi_src_w, r.size);
                     r.cache = cache;
                     r.discard = !cache;
                  }

                  agx3b_uniform_shift d;
                  ASSERT_TRUE(
                     agx3b_uniform_shift_instruction(b->shader, I, true, &d));
                  uint8_t bytes[AGX3_ALU_MAX_LENGTH], len;
                  ASSERT_TRUE(agx3b_alu_uniform_shift(enc, &d, 0, bytes, &len));
                  const unsigned expected_len =
                     m5 ? (asr ? 12u : 14u) : (asr ? 10u : 12u);
                  ASSERT_EQ(len, expected_len);
                  agx_stop(b);
                  util_dynarray bin;
                  util_dynarray_init(&bin, mem);
                  ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
                     << agx3_last_pack_refusal();
                  if (agx3d) {
                     const char *why = NULL;
                     unsigned fail_offset = 0;
                     ASSERT_TRUE(
                        agx3_transcode_agx3d(&bin, 0, &why, &fail_offset))
                        << (why ? why : "transcode failed");
                  }
                  ASSERT_GE(bin.size, len);
                  EXPECT_EQ(memcmp(bin.data, bytes, len), 0);

                  /* Decode re-composes each candidate to check every byte. */
                  const unsigned waits =
                     m5 ? (cache ? 0xa5u : 0xffu) : (cache ? 0x25u : 0x3fu);
                  ASSERT_TRUE(
                     agx3b_alu_uniform_shift(enc, &d, waits, bytes, &len));
                  uint64_t f[AGX3_MAX_FIELDS] = {};
                  ASSERT_GE(agx3_decode(tbl, bytes, len, mn, f), 0);
                  EXPECT_EQ(f[2], half ? hi_dest_h : hi_dest_w);
                  EXPECT_EQ(f[9], 2u);
                  EXPECT_EQ(f[10], half ? 1u : 2u);
                  EXPECT_EQ(f[11], 1u);
                  EXPECT_EQ(f[23], reg_value ? 2u : 3u);
                  EXPECT_EQ(f[24], f[10]);
                  EXPECT_EQ(f[reg_value ? 16 : 17], reg_value ? hi_src_w : val);
                  EXPECT_EQ(f[25], reg_value && cache);
                  EXPECT_EQ(f[27], reg_value && !cache);
                  EXPECT_EQ(f[28], asr);
                  EXPECT_EQ(f[38], unsigned(form));
                  EXPECT_EQ(f[39], asr && !half && !imm ? 1u : 2u);
                  EXPECT_EQ(f[imm         ? 30
                              : reg_count ? 31
                                          : 32],
                            imm         ? amount
                            : reg_count ? hi_src_w
                                        : u);
                  EXPECT_EQ(f[40], reg_count && cache);
                  EXPECT_EQ(f[42], reg_count && !cache);
                  if (!asr) {
                     EXPECT_EQ(f[52], 1u);
                     EXPECT_EQ(f[44], 0u);
                     EXPECT_EQ(f[57], 0u);
                  }
                  if (m5) {
                     if (asr) {
                        EXPECT_EQ(f[43], 3u);
                        EXPECT_EQ(f[44], 167u);
                     } else {
                        EXPECT_EQ(f[58], 3u);
                        EXPECT_EQ(f[59], mn == AGX3_MN_srl ? 183u : 162u);
                     }
                  }
                  for (unsigned slot = 0; slot < wait_slots; ++slot)
                     EXPECT_EQ(f[(asr ? 45 : 60) + slot], (waits >> slot) & 1);
               }
            }
         }
      }
   }
   ralloc_free(mem);
}

TEST(AGX3UniformShift, CopiesUnsupportedOperands)
{
   void *mem = ralloc_context(NULL);
   for (unsigned variant = 0; variant < 17; ++variant) {
      SCOPED_TRACE(variant);
      agx_shader_key key = {};
      key.dev.encoding =
         variant >= 15 ? AGX_ISA_ENCODING_AGX3C : AGX_ISA_ENCODING_AGX3B;
      if (variant == 16)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_instr *I =
         agx_bfeil_to(b, agx_temp(b->shader, AGX_SIZE_32), agx_zero(),
                      agx_uniform(510, AGX_SIZE_32), agx_immediate(7), 0);
      switch (variant) {
      case 0:
         I->src[0] = agx_immediate(1);
         break;
      case 1:
         I->bfi_mask = 7;
         break;
      case 2:
         I->imm = 1ull << 32;
         break;
      case 3:
         I->src[1].value = 511;
         break;
      case 4:
         I->src[1].value = 512;
         break;
      case 5:
         I->src[1].abs = true;
         break;
      case 6:
         I->src[2].neg = true;
         break;
      case 7:
         I->src[0].memory = true;
         break;
      case 8:
         I->dest[0].channels_m1 = 1;
         break;
      case 9:
         I->saturate = true;
         break;
      case 10:
         I->src[2].value = 0;
         break;
      case 11:
         I->src[2].value = 32;
         break;
      case 12:
         I->src[1].size = AGX_SIZE_16;
         break;
      case 13:
         I->src[1].cache = true;
         break;
      case 14:
         b->shader->is_preamble = true;
         break;
      case 15:
         I->bfi_mask = 5;
         break;
      case 16:
         b->shader->is_preamble = true;
         break;
      }
      EXPECT_FALSE(
         agx3b_uniform_shift_instruction(b->shader, I, false, nullptr));
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(I->src[1].type, AGX_INDEX_NORMAL);
   }
   ralloc_free(mem);
}

TEST(AGX3UniformShift, PromotionChecksWholeInstruction)
{
   for (auto enc : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (bool late : {false, true}) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = enc;
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->out = rzalloc(mem, struct agx_shader_info);
         b->shader->out->push_count = 256;
         agx_index x = agx_mov_imm(b, 32, 0x12345678);
         agx_index n = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *shift =
            agx_asr_to(b, agx_temp(b->shader, AGX_SIZE_32), x, n);
         agx_instr *extract =
            agx_bfeil_to(b, agx_temp(b->shader, AGX_SIZE_32), agx_zero(), x, n,
                         5);
         if (late)
            agx_opt_promote_m5_float_constants(b->shader);
         else
            agx_opt_promote_constants(b->shader);
         /* AGX3C keeps real UBO/push uniforms native on shifts without
          * promoting materialized constants into shift uniforms. */
         if (enc == AGX_ISA_ENCODING_AGX3C)
            EXPECT_EQ(shift->src[0].type, AGX_INDEX_NORMAL);
         else
            EXPECT_EQ(shift->src[0].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(extract->src[1].type, AGX_INDEX_NORMAL);
         ralloc_free(mem);
      }
   }
}

TEST(AGX3UniformShift, HalfCountAndEncoderLimits)
{
   agx3b_uniform_shift d = {};
   d.mnemonic = AGX3_MN_sll;
   d.dest = 191;
   d.half = d.count_half = true;
   d.value_kind = AGX3B_SHIFT_REG;
   d.value = 191;
   d.count_kind = AGX3B_SHIFT_UNIFORM;
   d.count = 511;
   uint8_t bytes[AGX3_ALU_MAX_LENGTH], len;
   ASSERT_TRUE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3B, &d, 0x3f, bytes, &len));
   uint64_t f[AGX3_MAX_FIELDS] = {};
   ASSERT_GE(agx3_decode(&agx3b_table, bytes, len, d.mnemonic, f), 0);
   EXPECT_EQ(f[32], 511u);
   EXPECT_EQ(f[39], 1u);
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3B, &d, 64, bytes, &len));
   d.count_half = false;
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3B, &d, 0, bytes, &len));
   d.count = 512;
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3B, &d, 0, bytes, &len));
   d.count = 510;
   d.dest = 192;
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3B, &d, 0, bytes, &len));
   /* AGX3C admits registers 192..255 and wait slots 0..7. */
   ASSERT_TRUE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3C, &d, 0xff, bytes, &len));
   ASSERT_GE(agx3_decode(&agx3c_table, bytes, len, d.mnemonic, f), 0);
   EXPECT_EQ(f[2], 192u);
   EXPECT_EQ(f[67], 1u);
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3C, &d, 256, bytes, &len));
   d.dest = 256;
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3C, &d, 0, bytes, &len));
   d.dest = 190;
   d.value = 192;
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3B, &d, 0, bytes, &len));
   d.value = 256;
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3C, &d, 0, bytes, &len));
   d.value = 191;
   d.half = false;
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3B, &d, 0, bytes, &len));
   d.value = 190;
   d.count_hint = AGX3_ALU_HINT_CACHE;
   EXPECT_FALSE(
      agx3b_alu_uniform_shift(AGX_ISA_ENCODING_AGX3B, &d, 0, bytes, &len));
}

TEST(AGX3UniformShift, UniformCountRequiresAnEncodablePair)
{
   void *mem = ralloc_context(NULL);
   for (auto enc : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      agx_shader_key key = {};
      key.dev.encoding = enc;
      for (unsigned u : {510u, 511u, 512u}) {
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         agx_instr *I = agx_asr_to(b, agx_temp(b->shader, AGX_SIZE_16),
                                   agx_uniform(511, AGX_SIZE_16),
                                   agx_uniform(510, AGX_SIZE_32));
         I->src[1].value = u; /* Inject invalid indices after construction. */
         agx_lower_uniform_sources(b->shader);
         if (u != 510) {
            EXPECT_EQ(I->src[0].type, AGX_INDEX_NORMAL);
            EXPECT_EQ(I->src[1].type, AGX_INDEX_NORMAL);
            continue;
         }
         I->dest[0] =
            agx_register(enc == AGX_ISA_ENCODING_AGX3C ? 255 : 191, AGX_SIZE_16);
         agx3b_uniform_shift d;
         ASSERT_TRUE(agx3b_uniform_shift_instruction(b->shader, I, true, &d));
         uint8_t bytes[AGX3_ALU_MAX_LENGTH], len;
         ASSERT_TRUE(agx3b_alu_uniform_shift(enc, &d, 1, bytes, &len));
         uint64_t f[AGX3_MAX_FIELDS] = {};
         const agx3_table *tbl =
            enc == AGX_ISA_ENCODING_AGX3C ? &agx3c_table : &agx3b_table;
         ASSERT_GE(agx3_decode(tbl, bytes, len, AGX3_MN_sra, f), 0);
         EXPECT_EQ(f[17], 511u);
         EXPECT_EQ(f[32], 510u);
         EXPECT_EQ(f[28], 1u);
      }
   }
   ralloc_free(mem);
}

TEST(AGX3UniformShift, Agx2KeepsItsExistingUniformOperands)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   agx_instr *I = agx_bfi_to(b, agx_temp(b->shader, AGX_SIZE_32), agx_zero(),
                             agx_uniform(10, AGX_SIZE_32), agx_immediate(3), 0);
   EXPECT_FALSE(agx3b_uniform_shift_instruction(b->shader, I, false, nullptr));
   agx_lower_uniform_sources(b->shader);
   EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
   ralloc_free(mem);
}
