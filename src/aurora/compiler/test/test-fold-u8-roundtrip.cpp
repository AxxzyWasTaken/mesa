/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include <cstring>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static uint32_t
float_bits(float v)
{
   uint32_t u = 0;
   memcpy(&u, &v, sizeof(u));
   return u;
}

static bool
shader_has_alu_op(nir_shader *s, nir_op op)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            return true;
      }
   }
   return false;
}

static uint32_t
eval_stored_u32(nir_shader *s)
{
   nir_opt_constant_folding(s);
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_preamble) {
            nir_src *src = &nir_instr_as_intrinsic(instr)->src[0];
            EXPECT_TRUE(nir_src_is_const(*src));
            return nir_src_as_uint(*src);
         }
      }
   }
   ADD_FAILURE() << "missing store_preamble";
   return 0;
}

TEST(FoldU8Roundtrip, U2u32OfU2u8From32And16)
{
   const uint32_t vals32[] = {0u, 1u, 0x7fu, 0x80u, 0xffu, 0x100u,
                              0x12345678u, 0x800000ffu, 0xffffffffu};
   for (uint32_t v : vals32) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "u8rt32");
      nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
      agx_test_store_preamble(&b, nir_u2u32(&b, nir_u2u8(&b, in)), 4);

      EXPECT_TRUE(agx_nir_fold_u8_roundtrip(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_FALSE(shader_has_alu_op(b.shader, nir_op_u2u8));

      b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
      nir_def_rewrite_uses(in, nir_imm_int(&b, v));
      EXPECT_EQ(eval_stored_u32(b.shader), v & 0xffu);
      ralloc_free(b.shader);
   }

   const uint16_t vals16[] = {0u, 1u, 0x7fu, 0x80u, 0xffu, 0x100u, 0x8080u,
                              0xffffu};
   for (uint16_t v : vals16) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "u8rt16");
      nir_def *in = agx_test_load_preamble(&b, 1, 16, 0);
      agx_test_store_preamble(&b, nir_u2u32(&b, nir_u2u8(&b, in)), 4);

      EXPECT_TRUE(agx_nir_fold_u8_roundtrip(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_FALSE(shader_has_alu_op(b.shader, nir_op_u2u8));

      b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
      nir_def_rewrite_uses(in, nir_imm_intN_t(&b, v, 16));
      EXPECT_EQ(eval_stored_u32(b.shader), (uint32_t)(v & 0xffu));
      ralloc_free(b.shader);
   }
}

TEST(FoldU8Roundtrip, UshrU2u16OfU8PreservesModulo16Shift)
{
   const uint8_t inputs[] = {0x00u, 0x01u, 0x5au, 0x80u, 0xf3u, 0xffu};
   const uint32_t shifts[] = {0u, 1u, 4u, 7u, 8u, 15u, 16u, 17u, 20u, 31u, 32u};

   for (uint8_t a : inputs) {
      for (uint32_t s : shifts) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "u8ushr");
         nir_def *in_a = agx_test_load_preamble(&b, 1, 8, 0);
         nir_def *in_s = agx_test_load_preamble(&b, 1, 32, 4);
         nir_def *res = nir_u2u32(&b, nir_ushr(&b, nir_u2u16(&b, in_a), in_s));
         agx_test_store_preamble(&b, res, 8);

         EXPECT_TRUE(agx_nir_fold_u8_roundtrip(b.shader));
         nir_opt_dce(b.shader);
         EXPECT_FALSE(shader_has_alu_op(b.shader, nir_op_u2u16));

         b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
         nir_def_rewrite_uses(in_a, nir_imm_intN_t(&b, a, 8));
         nir_def_rewrite_uses(in_s, nir_imm_int(&b, s));
         const uint32_t expected = (uint32_t)((uint16_t)a >> (s & 15u));
         EXPECT_EQ(eval_stored_u32(b.shader), expected)
            << "a=0x" << std::hex << (unsigned)a << " s=" << std::dec << s;
         ralloc_free(b.shader);
      }
   }
}

TEST(FoldU8Roundtrip, NegativeNonMatchingPatternsUntouched)
{
   /* Direct u2u32 of 8-bit load (no u2u8 downcast). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_direct");
      nir_def *in = agx_test_load_preamble(&b, 1, 8, 0);
      agx_test_store_preamble(&b, nir_u2u32(&b, in), 4);
      EXPECT_FALSE(agx_nir_fold_u8_roundtrip(b.shader));
      ralloc_free(b.shader);
   }

   /* u2f32(u2u8(a@32)) must stay intact for direct U8_TO_F / normflt. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_u2f");
      nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
      agx_test_store_preamble(&b, nir_u2f32(&b, nir_u2u8(&b, in)), 4);
      EXPECT_FALSE(agx_nir_fold_u8_roundtrip(b.shader));
      ralloc_free(b.shader);
   }

   /* Sign-extending i2i32(u2u8(a@32)) must not be zero-extended. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_i2i32");
      nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
      agx_test_store_preamble(&b, nir_i2i32(&b, nir_u2u8(&b, in)), 4);
      EXPECT_FALSE(agx_nir_fold_u8_roundtrip(b.shader));
      ralloc_free(b.shader);
   }

   /* u2u16(u2u8(a@32)) is deliberately left unfolded. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_u2u16");
      nir_def *in = agx_test_load_preamble(&b, 1, 32, 0);
      agx_test_store_preamble(&b, nir_u2u16(&b, nir_u2u8(&b, in)), 4);
      EXPECT_FALSE(agx_nir_fold_u8_roundtrip(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(FoldPacked3BitSigned, BothLanesBitExactForAllCombinations)
{
   for (unsigned lane = 0; lane < 2; ++lane) {
      for (unsigned q0 = 0; q0 < 4; ++q0) {
         for (unsigned h0 = 0; h0 < 2; ++h0) {
            for (unsigned q1 = 0; q1 < 4; ++q1) {
               for (unsigned h1 = 0; h1 < 2; ++h1) {
                  /* Populate unrelated bits with non-zero noise. */
                  const uint32_t a = 0x5afcfc00u | (q1 << 8) | q0;
                  const uint32_t b_val = 0xa5fefe00u | (h1 << 8) | h0;

                  nir_builder nb = nir_builder_init_simple_shader(
                     MESA_SHADER_COMPUTE, &agx_nir_options, "p3bit");
                  nir_def *in_a = agx_test_load_preamble(&nb, 1, 32, 0);
                  nir_def *in_b = agx_test_load_preamble(&nb, 1, 32, 4);

                  nir_def *qs = nir_iand_imm(&nb, in_a, 0x303);
                  nir_def *hi = nir_ishl_imm(
                     &nb, nir_ixor(&nb, nir_iand_imm(&nb, in_b, 0x101), nir_imm_int(&nb, 0x101)),
                     2);
                  nir_def *qs_lane = lane ? nir_ushr_imm(&nb, qs, 8) : qs;
                  nir_def *hi_lane = lane ? nir_ushr_imm(&nb, hi, 8) : hi;
                  nir_def *val = nir_fadd(
                     &nb, nir_u2f32(&nb, nir_u2u8(&nb, qs_lane)),
                     nir_fneg(&nb, nir_u2f32(&nb, nir_u2u8(&nb, hi_lane))));
                  agx_test_store_preamble(&nb, val, 8);

                  EXPECT_TRUE(agx_nir_fold_packed_3bit_signed(nb.shader));
                  nir_opt_dce(nb.shader);
                  EXPECT_FALSE(shader_has_alu_op(nb.shader, nir_op_fneg));
                  EXPECT_TRUE(shader_has_alu_op(nb.shader, nir_op_u2u16));

                  nb.cursor = nir_before_impl(nir_shader_get_entrypoint(nb.shader));
                  nir_def_rewrite_uses(in_a, nir_imm_int(&nb, a));
                  nir_def_rewrite_uses(in_b, nir_imm_int(&nb, b_val));
                  const uint32_t got = eval_stored_u32(nb.shader);

                  const int q = lane ? (int)q1 : (int)q0;
                  const int h = lane ? (int)h1 : (int)h0;
                  const float expected = (float)q - (float)(h ? 0 : 4);
                  EXPECT_EQ(got, float_bits(expected))
                     << "lane=" << lane << " q=" << q << " h=" << h;
                  ralloc_free(nb.shader);
               }
            }
         }
      }
   }
}

TEST(FoldPacked3BitSigned, NegativeWrongMaskShiftOrSignUntouched)
{
   /* Wrong low mask (0x0f0f instead of 0x0303). */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_mask");
      nir_def *in_a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *in_b = agx_test_load_preamble(&nb, 1, 32, 4);
      nir_def *qs = nir_iand_imm(&nb, in_a, 0x0f0f);
      nir_def *hi = nir_ishl_imm(
         &nb, nir_ixor(&nb, nir_iand_imm(&nb, in_b, 0x101), nir_imm_int(&nb, 0x101)), 2);
      nir_def *val = nir_fadd(&nb, nir_u2f32(&nb, nir_u2u8(&nb, qs)),
                              nir_fneg(&nb, nir_u2f32(&nb, nir_u2u8(&nb, hi))));
      agx_test_store_preamble(&nb, val, 8);
      EXPECT_FALSE(agx_nir_fold_packed_3bit_signed(nb.shader));
      ralloc_free(nb.shader);
   }

   /* Wrong shift (<< 3 instead of << 2). */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_shift");
      nir_def *in_a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *in_b = agx_test_load_preamble(&nb, 1, 32, 4);
      nir_def *qs = nir_iand_imm(&nb, in_a, 0x303);
      nir_def *hi = nir_ishl_imm(
         &nb, nir_ixor(&nb, nir_iand_imm(&nb, in_b, 0x101), nir_imm_int(&nb, 0x101)), 3);
      nir_def *val = nir_fadd(&nb, nir_u2f32(&nb, nir_u2u8(&nb, qs)),
                              nir_fneg(&nb, nir_u2f32(&nb, nir_u2u8(&nb, hi))));
      agx_test_store_preamble(&nb, val, 8);
      EXPECT_FALSE(agx_nir_fold_packed_3bit_signed(nb.shader));
      ralloc_free(nb.shader);
   }

   /* Addition instead of subtraction (no fneg). */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_add");
      nir_def *in_a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *in_b = agx_test_load_preamble(&nb, 1, 32, 4);
      nir_def *qs = nir_iand_imm(&nb, in_a, 0x303);
      nir_def *hi = nir_ishl_imm(
         &nb, nir_ixor(&nb, nir_iand_imm(&nb, in_b, 0x101), nir_imm_int(&nb, 0x101)), 2);
      nir_def *val = nir_fadd(&nb, nir_u2f32(&nb, nir_u2u8(&nb, qs)),
                              nir_u2f32(&nb, nir_u2u8(&nb, hi)));
      agx_test_store_preamble(&nb, val, 8);
      EXPECT_FALSE(agx_nir_fold_packed_3bit_signed(nb.shader));
      ralloc_free(nb.shader);
   }
}

TEST(FoldPacked3BitSigned, EndToEndCompileAcrossGenerations)
{
   const agx_chip chips[] = {AGX_CHIP_G15G, AGX_CHIP_G17P, AGX_CHIP_G17C,
                             AGX_CHIP_G18G};
   for (agx_chip chip : chips) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "p3_e2e");
      nb.shader->info.workgroup_size[0] = 32;
      nb.shader->info.workgroup_size[1] = 1;
      nb.shader->info.workgroup_size[2] = 1;

      nir_def *addr = agx_test_load_preamble(&nb, 1, 64, 0);
      nir_def *id = nir_channel(&nb, nir_load_local_invocation_id(&nb), 0);
      nir_def *off = nir_u2u64(&nb, nir_imul_imm(&nb, id, 16));
      nir_def *base = nir_iadd(&nb, addr, off);

      nir_def *raw = nir_load_global(&nb, 3, 32, base);
      nir_def *in_a = nir_channel(&nb, raw, 0);
      nir_def *in_b = nir_channel(&nb, raw, 1);
      nir_def *scale = nir_channel(&nb, raw, 2);

      nir_def *qs = nir_iand_imm(&nb, in_a, 0x303);
      nir_def *hi = nir_ishl_imm(
         &nb, nir_ixor(&nb, nir_iand_imm(&nb, in_b, 0x101), nir_imm_int(&nb, 0x101)),
         2);
      nir_def *v0 = nir_fmul(
         &nb, scale,
         nir_fadd(&nb, nir_u2f32(&nb, nir_u2u8(&nb, qs)),
                  nir_fneg(&nb, nir_u2f32(&nb, nir_u2u8(&nb, hi)))));
      nir_def *v1 = nir_fmul(
         &nb, scale,
         nir_fadd(&nb, nir_u2f32(&nb, nir_u2u8(&nb, nir_ushr_imm(&nb, qs, 8))),
                  nir_fneg(&nb, nir_u2f32(&nb, nir_u2u8(&nb, nir_ushr_imm(&nb, hi, 8))))));
      nir_store_global(&nb, nir_vec2(&nb, v0, v1), nir_iadd_imm(&nb, base, 4096));

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(nb.shader);
      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nb.shader, &key, &part));
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_GT(part.info.stats.instrs, 0u);
      free(part.binary);
      ralloc_free(nb.shader);
   }
}

} // namespace
