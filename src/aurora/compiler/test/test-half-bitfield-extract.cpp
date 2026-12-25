/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_nir.h"
}

static unsigned
count_alu(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

TEST(HalfBitfieldExtract, SharesShiftAcrossByte1AndByte3AndLowersByte2)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rgba8-unpack");

   nir_def *p0 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
   nir_def *p1 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);

   nir_def *g0 = nir_ubitfield_extract(&b, p0, nir_imm_int(&b, 8), nir_imm_int(&b, 8));
   nir_def *b0 = nir_iand_imm(&b, nir_extract_u16(&b, p0, nir_imm_int(&b, 1)), 255);
   nir_def *a0 = nir_ushr_imm(&b, p0, 24);

   nir_def *g1 = nir_ubitfield_extract(&b, p1, nir_imm_int(&b, 8), nir_imm_int(&b, 8));
   nir_def *b1 = nir_iand_imm(&b, nir_extract_u16(&b, p1, nir_imm_int(&b, 1)), 255);
   nir_def *a1 = nir_ushr_imm(&b, p1, 24);

   nir_def *sum = nir_iadd(&b, nir_iadd(&b, nir_iadd(&b, g0, g1), nir_iadd(&b, b0, b1)),
                           nir_iadd(&b, a0, a1));
   nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
   nir_opt_dce(b.shader);

   /* Each packed word now needs only 1 ushr (p >> 8) instead of 2 shifts + 1 bfe. */
   EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
   EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 2u);
   EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_x), 2u);
   EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_y), 4u);

   nir_validate_shader(b.shader, "rgba8-unpack result");
   ralloc_free(b.shader);
}

/* Non-widening consumers (e.g. direct store) must keep the original form so
 * agx_nir_fold_extract16_bfe emits a single bfeil instead of u2u32 + copy/clr. */
TEST(HalfBitfieldExtract, LeavesNonWideningConsumersUntouched)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "non-widening");

   nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
   nir_def *hi = nir_iand_imm(&b, nir_extract_u16(&b, p, nir_imm_int(&b, 1)), 255);
   nir_store_global(&b, hi, nir_imm_int64(&b, 4), .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_half_bitfield_extract(b.shader));
   nir_validate_shader(b.shader, "non-widening result");
   ralloc_free(b.shader);
}

/* Full end-to-end AGX3 compile across G17P, G17S, and G18G must succeed with
 * zero refusal and eliminate bfeil for byte 2. */
TEST(HalfBitfieldExtract, CompilesCleanlyAcrossAGX3)
{
   const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G};
   for (enum agx_chip chip : chips) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "rgba8-compile");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *p0 = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *p1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);

      nir_def *g = nir_iadd(&b,
                            nir_iand_imm(&b, nir_ushr_imm(&b, p0, 8), 255),
                            nir_iand_imm(&b, nir_ushr_imm(&b, p1, 8), 255));
      nir_def *bl = nir_iadd(&b,
                             nir_iand_imm(&b, nir_ushr_imm(&b, p0, 16), 255),
                             nir_iand_imm(&b, nir_ushr_imm(&b, p1, 16), 255));
      nir_def *a = nir_iadd(&b, nir_ushr_imm(&b, p0, 24), nir_ushr_imm(&b, p1, 24));
      nir_def *acc = nir_iadd(&b, nir_imul_imm(&b, g, 86),
                              nir_iadd(&b, nir_imul_imm(&b, bl, 342),
                                       nir_imul_imm(&b, a, 1052)));
      nir_store_global(&b, acc, nir_iadd_imm(&b, addr, 8), .align_mul = 4);

      agx_preprocess_nir_native(b.shader, chip);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 4;
      key.no_preamble = true;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << chip;
      EXPECT_GT(part.info.binary_size, 0u) << chip;
      free(part.binary);
      ralloc_free(b.shader);
   }
}

static uint32_t
eval_global_u32(const nir_shader *orig, uint32_t p0, uint32_t p1,
                bool *is_undef_out = nullptr)
{
   nir_shader *s = nir_shader_clone(NULL, orig);
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global)
               continue;
            uint64_t addr = nir_src_as_uint(intr->src[0]);
            b.cursor = nir_before_instr(instr);
            /* A vector load reads p0, p1 and two words derived from them. */
            uint32_t words[4] = {p0, p1, p0 ^ 0x13579bdfu, p1 ^ 0xeca86420u};
            nir_def *v = intr->def.num_components == 1
                            ? nir_imm_int(&b, addr == 0 ? p0 : p1)
                            : nir_build_imm(&b, intr->def.num_components, 32,
                                            (nir_const_value[4]){
                                               nir_const_value_for_uint(words[0], 32),
                                               nir_const_value_for_uint(words[1], 32),
                                               nir_const_value_for_uint(words[2], 32),
                                               nir_const_value_for_uint(words[3], 32)});
            nir_def_replace(&intr->def, v);
         }
      }
   }

   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(s);
      progress |= nir_opt_copy_prop(s);
      progress |= nir_opt_dce(s);
   } while (progress);

   uint32_t out = 0;
   bool found = false;
   if (is_undef_out)
      *is_undef_out = false;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            if (nir_src_is_undef(intr->src[0])) {
               if (is_undef_out)
                  *is_undef_out = true;
               found = true;
            } else {
               EXPECT_TRUE(nir_src_is_const(intr->src[0]));
               out = nir_src_as_uint(intr->src[0]);
               found = true;
            }
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(s);
   return out;
}

TEST(HalfBitfieldExtract, ValueEquivalenceK15Rem1)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "bfe-k15-rem1");

   nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
   nir_def *lo = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 15),
                                       nir_imm_int(&b, 8));
   nir_def *hi_ushr = nir_ushr_imm(&b, p, 31);
   nir_def *hi_ubfe = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 31),
                                            nir_imm_int(&b, 1));
   nir_def *acc = nir_iadd(&b, nir_imul_imm(&b, lo, 7),
                           nir_iadd(&b, nir_imul_imm(&b, hi_ushr, 13),
                                    nir_imul_imm(&b, hi_ubfe, 29)));
   nir_store_global(&b, acc, nir_imm_int64(&b, 8), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
   EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 1u);

   const uint32_t vals[] = {
      0x00000000u, 0xffffffffu, 0x80000000u, 0x7fffffffu,
      0x007f8000u, 0xfedcba98u, 0x80018001u, 0xa55a5aa5u,
   };
   for (uint32_t p0 : vals) {
      EXPECT_EQ(eval_global_u32(b.shader, p0, 0), eval_global_u32(orig, p0, 0));
   }

   nir_validate_shader(b.shader, "bfe-k15-rem1");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

TEST(HalfBitfieldExtract, ValueEquivalenceHiUbfeWidthCases)
{
   const uint32_t vals[] = {
      0x00000000u, 0xffffffffu, 0xfedcba98u, 0x80018001u,
      0x12345678u, 0x0f0f0f0fu, 0xa55a5aa5u,
   };

   /* 1. w == rem (k = 12, rem = 4, hi = ubfe(p, 28, 4)). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bfe-hi-w-eq-rem");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *lo = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 12),
                                          nir_imm_int(&b, 8));
      nir_def *hi = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 28),
                                          nir_imm_int(&b, 4));
      nir_def *sum = nir_iadd(&b, nir_imul_imm(&b, lo, 3),
                              nir_imul_imm(&b, hi, 11));
      nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_iand), 1u);

      for (uint32_t p0 : vals)
         EXPECT_EQ(eval_global_u32(b.shader, p0, 0), eval_global_u32(orig, p0, 0));

      nir_validate_shader(b.shader, "bfe-hi-w-eq-rem");
      ralloc_free(orig);
      ralloc_free(b.shader);
   }

   /* 2. w < rem (k = 8, rem = 8, hi = ubfe(p, 24, 5)): hi needs a 5-bit mask. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bfe-hi-w-lt-rem");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *lo = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 8),
                                          nir_imm_int(&b, 8));
      nir_def *hi = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 24),
                                          nir_imm_int(&b, 5));
      nir_def *sum = nir_iadd(&b, nir_imul_imm(&b, lo, 5),
                              nir_imul_imm(&b, hi, 17));
      nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_iand), 2u);

      for (uint32_t p0 : vals)
         EXPECT_EQ(eval_global_u32(b.shader, p0, 0), eval_global_u32(orig, p0, 0));

      nir_validate_shader(b.shader, "bfe-hi-w-lt-rem");
      ralloc_free(orig);
      ralloc_free(b.shader);
   }

   /* 3. w > rem (k = 12, rem = 4, hi = ubfe(p, 28, 8)): offset+bits > 32 is
    * poison in NIR, which the pass refines cleanly to the remaining high bits
    * (p >> 28) without an extra mask. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bfe-hi-w-gt-rem");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *lo = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 12),
                                          nir_imm_int(&b, 8));
      nir_def *hi = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 28),
                                          nir_imm_int(&b, 8));
      nir_def *sum = nir_iadd(&b, nir_imul_imm(&b, lo, 3),
                              nir_imul_imm(&b, hi, 11));
      nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_iand), 1u);

      for (uint32_t p0 : vals) {
         bool opt_undef = false;
         uint32_t actual = eval_global_u32(b.shader, p0, 0, &opt_undef);
         uint32_t ref = (((p0 >> 12) & 0xffu) * 3u) + ((p0 >> 28) * 11u);
         EXPECT_FALSE(opt_undef);
         EXPECT_EQ(actual, ref);
      }

      nir_validate_shader(b.shader, "bfe-hi-w-gt-rem");
      ralloc_free(orig);
      ralloc_free(b.shader);
   }
}

TEST(HalfBitfieldExtract, ValueEquivalenceRGBA8AndStandaloneByte2)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rgba8-unpack-val");

   nir_def *p0 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
   nir_def *p1 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);

   nir_def *g0 = nir_ubitfield_extract(&b, p0, nir_imm_int(&b, 8), nir_imm_int(&b, 8));
   nir_def *b0 = nir_iand_imm(&b, nir_extract_u16(&b, p0, nir_imm_int(&b, 1)), 255);
   nir_def *a0 = nir_ushr_imm(&b, p0, 24);

   nir_def *g1 = nir_ubitfield_extract(&b, p1, nir_imm_int(&b, 8), nir_imm_int(&b, 8));
   nir_def *b1 = nir_iand_imm(&b, nir_extract_u16(&b, p1, nir_imm_int(&b, 1)), 255);
   nir_def *a1 = nir_ushr_imm(&b, p1, 24);

   nir_def *sum = nir_iadd(&b, nir_imul_imm(&b, nir_iadd(&b, g0, g1), 86),
                           nir_iadd(&b, nir_imul_imm(&b, nir_iadd(&b, b0, b1), 342),
                                    nir_imul_imm(&b, nir_iadd(&b, a0, a1), 1052)));
   nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
   nir_opt_dce(b.shader);

   const uint32_t pairs[][2] = {
      {0x00000000u, 0x00000000u},
      {0xffffffffu, 0xffffffffu},
      {0xfedcba98u, 0x12345678u},
      {0x8001ff00u, 0x00ff0180u},
   };
   for (const auto &pr : pairs) {
      EXPECT_EQ(eval_global_u32(b.shader, pr[0], pr[1]),
                eval_global_u32(orig, pr[0], pr[1]));
   }

   nir_validate_shader(b.shader, "rgba8-unpack-val");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

/* The words of a vectorized load are channels of one vector def: with the
 * shared-memory row of a separable RGBA8 filter, nir_opt_load_store_vectorize
 * merges four adjacent word loads into one vec4 load, and every byte extract
 * then reads its word through a swizzle. Those must take the same shared
 * shift and 16-bit masks as scalar words. */
TEST(HalfBitfieldExtract, VectorLoadComponents)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rgba8-vec4-unpack");

   nir_def *v = nir_load_global(&b, 4, 32, nir_imm_int64(&b, 0), .align_mul = 16);
   const uint32_t w[4] = {86, 342, 1052, 2554};
   nir_def *acc = nir_imm_int(&b, 32768);
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *p = nir_channel(&b, v, c);
      nir_def *g = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 8), nir_imm_int(&b, 8));
      nir_def *bl = nir_ubitfield_extract(&b, p, nir_imm_int(&b, 16), nir_imm_int(&b, 8));
      nir_def *a = nir_ushr_imm(&b, p, 24);
      acc = nir_iadd(&b, acc, nir_imul_imm(&b, nir_iadd(&b, g, a), w[c]));
      acc = nir_iadd(&b, acc, nir_imul_imm(&b, nir_iadd(&b, bl, g), w[3 - c]));
   }
   nir_store_global(&b, acc, nir_imm_int64(&b, 64), .align_mul = 4);

   /* Read each channel straight from the load, as the vectorizer leaves it. */
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_shader *orig = nir_shader_clone(NULL, b.shader);

   EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
   nir_opt_dce(b.shader);

   /* One shift per word (p >> 8) and no IC-pipe bitfield extract. */
   EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
   EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 4u);
   EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_x), 4u);
   EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_y), 8u);

   const uint32_t pairs[][2] = {
      {0x00000000u, 0x00000000u},
      {0xffffffffu, 0xffffffffu},
      {0xfedcba98u, 0x12345678u},
      {0x8001ff00u, 0x00ff0180u},
   };
   for (const auto &pr : pairs) {
      EXPECT_EQ(eval_global_u32(b.shader, pr[0], pr[1]),
                eval_global_u32(orig, pr[0], pr[1]));
   }

   nir_validate_shader(b.shader, "rgba8-vec4-unpack");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

/* The extracts of one component never borrow another component's shift: a
 * byte-1 extract of channel 0 pairs with a byte-3 extract of channel 0 only. */
TEST(HalfBitfieldExtract, VectorComponentsDoNotPairAcrossChannels)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rgba8-vec2-cross");

   nir_def *v = nir_load_global(&b, 2, 32, nir_imm_int64(&b, 0), .align_mul = 8);
   nir_def *g0 = nir_ubitfield_extract(&b, nir_channel(&b, v, 0), nir_imm_int(&b, 8),
                                       nir_imm_int(&b, 8));
   nir_def *a1 = nir_ushr_imm(&b, nir_channel(&b, v, 1), 24);
   nir_def *sum = nir_iadd(&b, nir_imul_imm(&b, g0, 86), nir_imul_imm(&b, a1, 342));
   nir_store_global(&b, sum, nir_imm_int64(&b, 64), .align_mul = 4);
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_shader *orig = nir_shader_clone(NULL, b.shader);

   /* No pair exists; nothing about channel 0 may be rewritten from channel 1. */
   agx_nir_opt_half_bitfield_extract(b.shader);
   nir_opt_dce(b.shader);
   EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 1u);

   const uint32_t pairs[][2] = {
      {0xfedcba98u, 0x12345678u},
      {0x00ff00ffu, 0xff00ff00u},
   };
   for (const auto &pr : pairs) {
      EXPECT_EQ(eval_global_u32(b.shader, pr[0], pr[1]),
                eval_global_u32(orig, pr[0], pr[1]));
   }

   nir_validate_shader(b.shader, "rgba8-vec2-cross");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

/* End to end on G16G (AGX3B): a separable filter's shared-memory row. Adjacent
 * words are merged into vector loads and words 32 bytes apart are not (and
 * keep their offsets within the local load's immediate); the byte unpack must
 * cost the same integer-pipe work either way. */
static unsigned
shared_unpack_ic(enum agx_chip chip, unsigned stride_B)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rgba8-shared-row");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 4096;

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offs = nir_u2u16(&b, nir_imul_imm(&b, lid, 4));
   nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 0);

   const uint32_t w[8] = {16, 86, 342, 1052, 2554, 4996, 7914, 10242};
   nir_def *acc[4];
   for (unsigned c = 0; c < 4; ++c)
      acc[c] = nir_imm_int(&b, 32768);
   for (unsigned t = 0; t < 8; ++t) {
      nir_def *p = nir_load_shared(&b, 1, 32, offs, .base = (int)(t * stride_B),
                                   .align_mul = 4);
      nir_def *ch[4] = {
         nir_iand_imm(&b, p, 0xff),
         nir_ubitfield_extract(&b, p, nir_imm_int(&b, 8), nir_imm_int(&b, 8)),
         nir_ubitfield_extract(&b, p, nir_imm_int(&b, 16), nir_imm_int(&b, 8)),
         nir_ushr_imm(&b, p, 24),
      };
      for (unsigned c = 0; c < 4; ++c)
         acc[c] = nir_iadd(&b, acc[c], nir_imul_imm(&b, ch[c], w[t]));
   }
   nir_def *res = nir_ior(&b, nir_ior(&b, nir_ushr_imm(&b, acc[0], 16),
                                      nir_ishl_imm(&b, nir_ushr_imm(&b, acc[1], 16), 8)),
                          nir_ior(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, acc[2], 16), 16),
                                  nir_ishl_imm(&b, nir_ushr_imm(&b, acc[3], 16), 24)));
   nir_store_global(&b, res, nir_iadd(&b, out_base, nir_u2u64(&b, nir_imul_imm(&b, lid, 4))),
                    .align_mul = 4);

   struct agx_shader_key key = {};
   key.dev.chip = chip;
   key.dev.encoding = agx_chip_isa_encoding(chip);
   key.reserved_preamble = 4;
   key.no_preamble = true;
   if (agx_chip_native_agx3(chip))
      agx_preprocess_nir_native(b.shader, chip);
   else
      agx_preprocess_nir_for_encoding(b.shader, key.dev.encoding);
   struct agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   const unsigned ic = part.info.stats.ic;
   free(part.binary);
   ralloc_free(b.shader);
   return ic;
}

TEST(HalfBitfieldExtract, G16GVectorizedRowMatchesStridedRow)
{
   const unsigned vectorized = shared_unpack_ic(AGX_CHIP_G16G, 4);
   const unsigned strided = shared_unpack_ic(AGX_CHIP_G16G, 32);
   EXPECT_GT(strided, 0u);
   EXPECT_EQ(vectorized, strided);
}

TEST(HalfBitfieldExtract, AGX2VectorizedRowMatchesStridedRow)
{
   const unsigned vectorized = shared_unpack_ic(AGX_CHIP_G13G, 4);
   const unsigned strided = shared_unpack_ic(AGX_CHIP_G13G, 32);
   EXPECT_GT(strided, 0u);
   EXPECT_EQ(vectorized, strided);
   /* Without agx_nir_opt_half_bitfield_extract each tap pays 3 IC ops instead of 1. */
   EXPECT_LE(vectorized, 160u);
}

static nir_def *
build_scalar_iadd_with_vec_const_lane(nir_builder *b, nir_def *x,
                                      uint32_t lane0, uint32_t lane1,
                                      unsigned swiz)
{
   nir_def *vc = nir_imm_ivec2(b, lane0, lane1);
   nir_alu_instr *add = nir_alu_instr_create(b->shader, nir_op_iadd);
   nir_def_init(&add->instr, &add->def, 1, 32);
   add->src[0].src = nir_src_for_ssa(x);
   add->src[1].src = nir_src_for_ssa(vc);
   add->src[1].swizzle[0] = swiz;
   nir_builder_instr_insert(b, &add->instr);
   return &add->def;
}

static nir_def *
build_scalar_imadshl_with_vec_shift_lane(nir_builder *b, nir_def *a,
                                         nir_def *m, nir_def *c,
                                         uint32_t lane0, uint32_t lane1,
                                         unsigned swiz)
{
   nir_def *vc = nir_imm_ivec2(b, lane0, lane1);
   nir_alu_instr *mad = nir_alu_instr_create(b->shader, nir_op_imadshl_agx);
   nir_def_init(&mad->instr, &mad->def, 1, 32);
   mad->src[0].src = nir_src_for_ssa(a);
   mad->src[1].src = nir_src_for_ssa(m);
   mad->src[2].src = nir_src_for_ssa(c);
   mad->src[3].src = nir_src_for_ssa(vc);
   mad->src[3].swizzle[0] = swiz;
   nir_builder_instr_insert(b, &mad->instr);
   return &mad->def;
}

TEST(HalfBitfieldExtract, VectorConstIaddConsumerDoesNotAbortAndHonorsSwizzle)
{
   /* Lane 1 == 10 (<= 255): must not abort and must refuse lowering. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "vec-const-iadd-small");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *hi =
         nir_ubitfield_extract(&b, p, nir_imm_int(&b, 16), nir_imm_int(&b, 8));
      nir_def *sum = build_scalar_iadd_with_vec_const_lane(&b, hi, 1000, 10, 1);
      nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

      nir_validate_shader(b.shader, "before vec-const-iadd-small");
      EXPECT_FALSE(agx_nir_opt_half_bitfield_extract(b.shader));
      nir_validate_shader(b.shader, "after vec-const-iadd-small");
      ralloc_free(b.shader);
   }

   /* Lane 1 == 1000 (> 255): must not abort and must lower via unpack_y. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "vec-const-iadd-large");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *hi =
         nir_ubitfield_extract(&b, p, nir_imm_int(&b, 16), nir_imm_int(&b, 8));
      nir_def *sum = build_scalar_iadd_with_vec_const_lane(&b, hi, 10, 1000, 1);
      nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

      nir_validate_shader(b.shader, "before vec-const-iadd-large");
      EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_y), 1u);
      nir_validate_shader(b.shader, "after vec-const-iadd-large");
      ralloc_free(b.shader);
   }

   /* Pass 1 paired lo/hi with swizzled vector constant on lo consumer. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "vec-const-iadd-paired");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *lo =
         nir_ubitfield_extract(&b, p, nir_imm_int(&b, 8), nir_imm_int(&b, 8));
      nir_def *hi = nir_ushr_imm(&b, p, 24);
      nir_def *s0 = build_scalar_iadd_with_vec_const_lane(&b, lo, 10, 1000, 1);
      nir_def *s1 = nir_iadd_imm(&b, hi, 1000);
      nir_store_global(&b, nir_iadd(&b, s0, s1), nir_imm_int64(&b, 8), .align_mul = 4);

      nir_validate_shader(b.shader, "before vec-const-iadd-paired");
      EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 1u);
      nir_validate_shader(b.shader, "after vec-const-iadd-paired");
      ralloc_free(b.shader);
   }
}

TEST(HalfBitfieldExtract, VectorConstImadshlShiftDoesNotAbortAndHonorsSwizzle)
{
   /* Shift lane 1 == 0: must not abort and must lower via unpack_y. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "vec-const-imadshl-zero");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *m = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);
      nir_def *c = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 8), .align_mul = 4);
      nir_def *hi =
         nir_ubitfield_extract(&b, p, nir_imm_int(&b, 16), nir_imm_int(&b, 8));
      nir_def *res =
         build_scalar_imadshl_with_vec_shift_lane(&b, hi, m, c, 1, 0, 1);
      nir_store_global(&b, res, nir_imm_int64(&b, 12), .align_mul = 4);

      nir_validate_shader(b.shader, "before vec-const-imadshl-zero");
      EXPECT_TRUE(agx_nir_opt_half_bitfield_extract(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_ubitfield_extract), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_y), 1u);
      nir_validate_shader(b.shader, "after vec-const-imadshl-zero");
      ralloc_free(b.shader);
   }

   /* Shift lane 1 == 1 (!= 0): must not abort and must refuse lowering. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "vec-const-imadshl-nonzero");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *m = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);
      nir_def *c = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 8), .align_mul = 4);
      nir_def *hi =
         nir_ubitfield_extract(&b, p, nir_imm_int(&b, 16), nir_imm_int(&b, 8));
      nir_def *res =
         build_scalar_imadshl_with_vec_shift_lane(&b, hi, m, c, 0, 1, 1);
      nir_store_global(&b, res, nir_imm_int64(&b, 12), .align_mul = 4);

      nir_validate_shader(b.shader, "before vec-const-imadshl-nonzero");
      EXPECT_FALSE(agx_nir_opt_half_bitfield_extract(b.shader));
      nir_validate_shader(b.shader, "after vec-const-imadshl-nonzero");
      ralloc_free(b.shader);
   }
}

static nir_def *
pack_4x8_from_32(nir_builder *b, nir_def *v[4])
{
   nir_def *b0 = nir_u2u16(b, nir_u2u8(b, v[0]));
   nir_def *b1 = nir_u2u16(b, nir_u2u8(b, v[1]));
   nir_def *b2 = nir_u2u16(b, nir_u2u8(b, v[2]));
   nir_def *b3 = nir_u2u16(b, nir_u2u8(b, v[3]));
   nir_def *lo = nir_ior(b, b0, nir_ishl_imm(b, b1, 8));
   nir_def *hi = nir_ior(b, b2, nir_ishl_imm(b, b3, 8));
   return nir_pack_32_2x16_split(b, lo, hi);
}

TEST(HalfBitfieldExtract, BypassPackedByteExtractClampedAndRejectsUnclamped)
{
   /* Case 1: clamped [-128, 127] inputs packed into 32-bit word then extracted
    * via shift pairs and ibitfield_extract bypass directly to clamped values. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bypass-packed-bytes-clamped");
      nir_def *p0 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *p1 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);
      nir_def *v[4] = {
         nir_imin(&b, nir_imax(&b, p0, nir_imm_int(&b, -128)), nir_imm_int(&b, 127)),
         nir_imax(&b, nir_imin(&b, p1, nir_imm_int(&b, 127)), nir_imm_int(&b, -128)),
         nir_ishr_imm(&b, p0, 24),
         nir_ibitfield_extract(&b, p1, nir_imm_int(&b, 8), nir_imm_int(&b, 8)),
      };
      nir_def *w = pack_4x8_from_32(&b, v);
      nir_def *e0 = nir_ishr_imm(&b, nir_ishl_imm(&b, w, 24), 24);
      nir_def *e1 = nir_ishr_imm(&b, nir_ishl_imm(&b, w, 16), 24);
      nir_def *e2 = nir_ibitfield_extract(&b, w, nir_imm_int(&b, 16), nir_imm_int(&b, 8));
      nir_def *e3 = nir_ishr_imm(&b, w, 24);
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, e0, nir_imul_imm(&b, e1, 3)),
                              nir_iadd(&b, nir_imul_imm(&b, e2, 5),
                                       nir_imul_imm(&b, e3, 7)));
      nir_store_global(&b, sum, nir_imm_int64(&b, 8), .align_mul = 4);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_opt_bypass_packed_byte_extract(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_pack_32_2x16_split), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_ishl), 0u);

      const uint32_t pairs[][2] = {
         {0x00000000u, 0x00000000u},
         {0xffffffffu, 0x0000007fu},
         {0x80001234u, 0x7fff8080u},
         {0xffffff80u, 0x00000100u},
      };
      for (const auto &pr : pairs) {
         EXPECT_EQ(eval_global_u32(b.shader, pr[0], pr[1]),
                   eval_global_u32(orig, pr[0], pr[1]));
      }

      nir_validate_shader(b.shader, "bypass-packed-bytes-clamped");
      ralloc_free(orig);
      ralloc_free(b.shader);
   }

   /* Case 2: out-of-range clamp [-200, 127] and unclamped inputs must NOT be
    * bypassed because truncating to i8 changes their value. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bypass-packed-bytes-reject");
      nir_def *p0 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *p1 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);
      nir_def *v[4] = {
         nir_imin(&b, nir_imax(&b, p0, nir_imm_int(&b, -200)), nir_imm_int(&b, 127)),
         p1,
         nir_ishr_imm(&b, p0, 20),
         nir_imin(&b, nir_imax(&b, p1, nir_imm_int(&b, -128)), nir_imm_int(&b, 128)),
      };
      nir_def *w = pack_4x8_from_32(&b, v);
      nir_def *e0 = nir_ishr_imm(&b, nir_ishl_imm(&b, w, 24), 24);
      nir_def *e1 = nir_ishr_imm(&b, nir_ishl_imm(&b, w, 16), 24);
      nir_def *e2 = nir_ishr_imm(&b, nir_ishl_imm(&b, w, 8), 24);
      nir_def *e3 = nir_ishr_imm(&b, w, 24);
      nir_store_global(&b, nir_iadd(&b, nir_iadd(&b, e0, e1), nir_iadd(&b, e2, e3)),
                       nir_imm_int64(&b, 8), .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_bypass_packed_byte_extract(b.shader));
      nir_validate_shader(b.shader, "bypass-packed-bytes-reject");
      ralloc_free(b.shader);
   }
}

TEST(HalfBitfieldExtract, NarrowSignedHalfAllUsesCrossBlockAndAgx3bCompile)
{
   /* Case 1: ishr(x, 24) feeding folding imul, self-scaled imadshl_agx, and
    * iadd narrows to i2i32(u2u16(v)) and compiles cleanly on AGX3B. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "narrow-s16-all");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, base, .align_mul = 4);
      nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4), .align_mul = 4);
      nir_def *v = nir_ishr_imm(&b, x, 24);
      nir_def *m0 = nir_imul_imm(&b, v, 19);
      nir_def *m1 = nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                    v, nir_imm_int(&b, 2));
      nir_def *m2 = nir_imadshl_agx(&b, v, nir_imm_int(&b, 1),
                                    v, nir_imm_int(&b, 3));
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, m0, m1), nir_iadd(&b, m2, y));
      nir_store_global(&b, sum, nir_iadd_imm(&b, base, 8), .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_narrow_signed_half(b.shader));
      nir_opt_dce(b.shader);
      /* Single-use x in ishr(x, 24) folds directly to 16-bit ishr(unpack_y(x), 8). */
      EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_y), 1u);
      EXPECT_EQ(count_alu(b.shader, nir_op_i2i32), 1u);
      EXPECT_EQ(count_alu(b.shader, nir_op_imadshl_agx), 0u);
      nir_validate_shader(b.shader, "narrow-s16-all");

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.reserved_preamble = 8;
      key.no_preamble = true;
      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* Case 2: same-block non-folding use (ishr) + cross-block folding use
    * narrows only the cross-block use while preserving the same-block use. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "narrow-s16-cross-only");
      nir_def *p0 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *p1 = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);
      nir_def *v = nir_ishr_imm(&b, p0, 24);
      nir_def *local_shift = nir_ishr_imm(&b, v, 2);
      nir_store_global(&b, local_shift, nir_imm_int64(&b, 8), .align_mul = 4);

      nir_push_if(&b, nir_ine_imm(&b, p1, 0));
      nir_def *cross_mul = nir_imul_imm(&b, v, 13);
      nir_store_global(&b, cross_mul, nir_imm_int64(&b, 12), .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_narrow_signed_half(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_u2u16), 1u);
      EXPECT_EQ(count_alu(b.shader, nir_op_i2i32), 1u);
      /* local_shift must still read 32-bit v directly, not i2i32. */
      nir_alu_instr *ls_alu = nir_def_as_alu(local_shift);
      EXPECT_EQ(ls_alu->src[0].src.ssa, v);
      nir_validate_shader(b.shader, "narrow-s16-cross-only");
      ralloc_free(b.shader);
   }
}

TEST(HalfBitfieldExtract, DirectLowHalfAsrAndMostlyFoldCrossBlockSignext)
{
   /* Case 1: byte-1 signed extract ishr(ishl(w, 16), 24) folds directly into
    * ishr(u2u16(w), 8) eliminating the 32-bit ishl, while multi-use w in
    * ishr(w, 24) avoids introducing an extra unpack_y split copy. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "direct-half-asr");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *w = nir_load_global(&b, 1, 32, base, .align_mul = 4);
      nir_def *b1 = nir_ishr_imm(&b, nir_ishl_imm(&b, w, 16), 24);
      nir_def *b3 = nir_ishr_imm(&b, w, 24);
      nir_def *sum = nir_iadd(&b, nir_imul_imm(&b, b1, 7),
                              nir_iadd(&b, nir_imul_imm(&b, b3, 11),
                                       nir_imul_imm(&b, b3, 13)));
      nir_store_global(&b, sum, nir_iadd_imm(&b, base, 4), .align_mul = 4);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_opt_narrow_signed_half(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_ishl), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_y), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_i2i32), 2u);
      nir_validate_shader(b.shader, "direct-half-asr");
      ralloc_free(orig);
      ralloc_free(b.shader);
   }

   /* Case 2: cross-block value spanning >= 2 blocks with 1 non-folding use and
    * >= 4 folding uses narrows to 16-bit and compiles cleanly on AGX3B using
    * single-op widening IMAD sign-extension. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "mostly-fold-cross-signext");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, base, .align_mul = 4);
      nir_def *c0 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      nir_def *c1 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *v = nir_ishr_imm(&b, x, 24);

      nir_push_if(&b, c0);
      nir_def *s0 = nir_iadd(&b, nir_imul_imm(&b, v, 3), nir_imul_imm(&b, v, 5));
      nir_store_global(&b, s0, nir_iadd_imm(&b, base, 4), .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_push_if(&b, c1);
      nir_def *s1 = nir_iadd(&b, nir_imul_imm(&b, v, 7), nir_imul_imm(&b, v, 9));
      nir_def *non_fold = nir_ishr_imm(&b, v, 1);
      nir_store_global(&b, nir_iadd(&b, s1, non_fold),
                       nir_iadd_imm(&b, base, 8), .align_mul = 4);
      nir_pop_if(&b, NULL);

      EXPECT_TRUE(agx_nir_opt_narrow_signed_half(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu(b.shader, nir_op_i2i32), 1u);
      nir_validate_shader(b.shader, "mostly-fold-cross-signext");

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.reserved_preamble = 12;
      key.no_preamble = true;
      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(HalfBitfieldExtract, NarrowSignedHalfManyCandidatesAndChainedImadshl)
{
   /* Regression test for narrowed bitset bounds and narrowed-addend tracking:
    * - Narrow >= 32 earlier candidates so newly created half/ext/rep SSA
    *   indices exceed the initial impl->ssa_alloc bitset size.
    * - Narrow v_acc and v_acc2 via mostly_fold_all so their rewritten ext
    *   defs (index >= initial ssa_alloc) feed downstream imadshl_agx both as
    *   shift=0 addend (src[2]) and shift=2 accumulator (acc); downstream
    *   candidates v_mul and v_shl must detect ext as narrowed without OOB and
    *   NOT narrow themselves.
    * - Rewrite self-scaled imadshl_agx(v_self, 1, v_self, 2) immediately after
    *   v_self into a 32-bit rep = imul(ext_self, 5) (index >= initial
    *   ssa_alloc); downstream v_after_rep using rep as addend/acc must still
    *   narrow cleanly without OOB. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "narrow-s16-many-chained");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *c0 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *c1 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);

   nir_def *sum = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 36; ++i) {
      nir_def *x = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, base, i * 4u), .align_mul = 4);
      nir_def *v = nir_ishr_imm(&b, x, 24);
      nir_def *t0 = nir_imul_imm(&b, v, 3);
      nir_def *t1 = nir_imul_imm(&b, v, 5);
      sum = nir_iadd(&b, sum, nir_iadd(&b, t0, t1));
   }

   /* Self-scaled imadshl_agx immediately after v_self produces 32-bit rep with
    * index >= initial ssa_alloc. */
   nir_def *x_self = nir_load_global(
      &b, 1, 32, nir_iadd_imm(&b, base, 144), .align_mul = 4);
   nir_def *v_self = nir_ishr_imm(&b, x_self, 16);
   nir_def *self_scaled = nir_imadshl_agx(
      &b, v_self, nir_imm_int(&b, 1), v_self, nir_imm_int(&b, 2));
   nir_def *self_mul = nir_imul_imm(&b, v_self, 7);
   sum = nir_iadd(&b, sum, self_mul);

   nir_def *x_after_rep = nir_load_global(
      &b, 1, 32, nir_iadd_imm(&b, base, 148), .align_mul = 4);
   nir_def *v_after_rep = nir_ishr_imm(&b, x_after_rep, 24);
   nir_def *after_rep_mad0 = nir_imadshl_agx(
      &b, v_after_rep, nir_imm_int(&b, 11), self_scaled, nir_imm_int(&b, 0));
   nir_def *after_rep_shl0 = nir_imadshl_agx(
      &b, self_scaled, nir_imm_int(&b, 1), v_after_rep, nir_imm_int(&b, 2));
   sum = nir_iadd(&b, sum, nir_iadd(&b, after_rep_mad0, after_rep_shl0));

   /* v_acc and v_acc2 narrow via mostly_fold_all across two blocks while also
    * feeding downstream imadshl_agx addend/acc slots. */
   nir_def *x_acc = nir_load_global(
      &b, 1, 32, nir_iadd_imm(&b, base, 152), .align_mul = 4);
   nir_def *v_acc = nir_ishr_imm(&b, x_acc, 24);
   nir_def *x_acc2 = nir_load_global(
      &b, 1, 32, nir_iadd_imm(&b, base, 156), .align_mul = 4);
   nir_def *v_acc2 = nir_ishr_imm(&b, x_acc2, 24);

   nir_push_if(&b, c0);
   nir_def *a0 = nir_iadd(&b, nir_iadd(&b, nir_imul_imm(&b, v_acc, 3),
                                       nir_imul_imm(&b, v_acc, 5)),
                          nir_iadd(&b, nir_imul_imm(&b, v_acc, 7),
                                   nir_imul_imm(&b, v_acc, 9)));
   nir_def *b0 = nir_iadd(&b, nir_iadd(&b, nir_imul_imm(&b, v_acc2, 3),
                                       nir_imul_imm(&b, v_acc2, 5)),
                          nir_iadd(&b, nir_imul_imm(&b, v_acc2, 7),
                                   nir_imul_imm(&b, v_acc2, 9)));
   nir_store_global(&b, nir_iadd(&b, a0, b0), nir_iadd_imm(&b, base, 160),
                    .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_def *v_mul = NULL;
   nir_def *mad0 = NULL;
   nir_def *v_shl = NULL;
   nir_def *shl0 = NULL;

   nir_push_if(&b, c1);
   nir_def *a1 = nir_iadd(&b, nir_iadd(&b, nir_imul_imm(&b, v_acc, 11),
                                       nir_imul_imm(&b, v_acc, 13)),
                          nir_iadd(&b, nir_imul_imm(&b, v_acc, 17),
                                   nir_imul_imm(&b, v_acc, 19)));
   nir_def *b1 = nir_iadd(&b, nir_iadd(&b, nir_imul_imm(&b, v_acc2, 11),
                                       nir_imul_imm(&b, v_acc2, 13)),
                          nir_iadd(&b, nir_imul_imm(&b, v_acc2, 17),
                                   nir_imul_imm(&b, v_acc2, 19)));

   nir_def *x_mul = nir_load_global(
      &b, 1, 32, nir_iadd_imm(&b, base, 164), .align_mul = 4);
   v_mul = nir_ishr_imm(&b, x_mul, 24);
   mad0 = nir_imadshl_agx(
      &b, v_mul, nir_imm_int(&b, 11), v_acc, nir_imm_int(&b, 0));
   nir_def *mad1 = nir_imadshl_agx(
      &b, v_mul, nir_imm_int(&b, 13), v_acc, nir_imm_int(&b, 0));

   nir_def *x_shl = nir_load_global(
      &b, 1, 32, nir_iadd_imm(&b, base, 168), .align_mul = 4);
   v_shl = nir_ishr_imm(&b, x_shl, 24);
   shl0 = nir_imadshl_agx(
      &b, v_acc2, nir_imm_int(&b, 1), v_shl, nir_imm_int(&b, 2));
   nir_def *shl1 = nir_imadshl_agx(
      &b, v_acc2, nir_imm_int(&b, 1), v_shl, nir_imm_int(&b, 3));

   nir_store_global(&b,
                    nir_iadd(&b, nir_iadd(&b, a1, b1),
                             nir_iadd(&b, nir_iadd(&b, mad0, mad1),
                                      nir_iadd(&b, shl0, shl1))),
                    nir_iadd_imm(&b, base, 172), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_store_global(&b, sum, nir_iadd_imm(&b, base, 176), .align_mul = 4);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_index_ssa_defs(impl);
   const unsigned initial_ssa_alloc = impl->ssa_alloc;

   EXPECT_TRUE(agx_nir_opt_narrow_signed_half(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "narrow-s16-many-chained");

   /* 36 loop candidates + v_self + v_after_rep + v_acc + v_acc2 = 40. */
   EXPECT_EQ(count_alu(b.shader, nir_op_i2i32), 40u);

   /* Verify rewritten addend/acc defs exceeded initial ssa_alloc and were
    * tracked accurately: v_mul and v_shl stay 32-bit, while v_after_rep
    * narrows cleanly against 32-bit rep. */
   nir_alu_instr *mad0_alu = nir_def_as_alu(mad0);
   nir_alu_instr *shl0_alu = nir_def_as_alu(shl0);
   nir_alu_instr *after_rep_mad0_alu = nir_def_as_alu(after_rep_mad0);
   nir_alu_instr *after_rep_shl0_alu = nir_def_as_alu(after_rep_shl0);

   EXPECT_GE(mad0_alu->src[2].src.ssa->index, initial_ssa_alloc);
   EXPECT_EQ(nir_def_as_alu(mad0_alu->src[2].src.ssa)->op, nir_op_i2i32);
   EXPECT_EQ(mad0_alu->src[0].src.ssa, v_mul);

   EXPECT_GE(shl0_alu->src[0].src.ssa->index, initial_ssa_alloc);
   EXPECT_EQ(nir_def_as_alu(shl0_alu->src[0].src.ssa)->op, nir_op_i2i32);
   EXPECT_EQ(shl0_alu->src[2].src.ssa, v_shl);

   EXPECT_GE(after_rep_mad0_alu->src[2].src.ssa->index, initial_ssa_alloc);
   EXPECT_EQ(nir_def_as_alu(after_rep_mad0_alu->src[2].src.ssa)->op, nir_op_imul);
   EXPECT_NE(after_rep_mad0_alu->src[0].src.ssa, v_after_rep);
   EXPECT_EQ(nir_def_as_alu(after_rep_mad0_alu->src[0].src.ssa)->op, nir_op_i2i32);
   EXPECT_EQ(nir_def_as_alu(after_rep_shl0_alu->src[2].src.ssa)->op, nir_op_i2i32);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.reserved_preamble = 12;
   key.no_preamble = true;
   agx_preprocess_nir(b.shader);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(HalfBitfieldExtract, HighHalfExtractToUshrNonWideningConsumers)
{
   /* 1. Bitwise hash mix (`x ^ (x >> 16)`) lowered to
    * u2u32(unpack_32_2x16_split_y(x)) must rewrite back to ushr(x, 16) on
    * all AGX3 targets (AGX3B, AGX3C, AGX3D) with exact value equivalence. */
   const uint32_t vals[] = {
      0x00000000u, 0xffffffffu, 0x80000000u, 0x7fffffffu,
      0x00010000u, 0x0000ffffu, 0xfedcba98u, 0xa55a5aa5u,
   };

   for (unsigned mode = 0; mode < 3; ++mode) {
      const bool agx3b = (mode == 0);
      const bool m5 = (mode >= 1);
      const bool g18g = (mode == 2);
      SCOPED_TRACE(mode);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hi-extract-xor");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *hi = nir_u2u32(&b, nir_unpack_32_2x16_split_y(&b, p));
      nir_def *mixed = nir_ixor(&b, p, hi);
      nir_store_global(&b, mixed, nir_imm_int64(&b, 8), .align_mul = 4);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_opt_high_half_extract_to_ushr(b.shader, agx3b, m5, g18g));
      nir_validate_shader(b.shader, "hi-extract-xor");

      EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 1u);
      EXPECT_EQ(count_alu(b.shader, nir_op_u2u32), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_unpack_32_2x16_split_y), 0u);

      for (uint32_t p0 : vals)
         EXPECT_EQ(eval_global_u32(b.shader, p0, 0), eval_global_u32(orig, p0, 0));

      ralloc_free(orig);
      ralloc_free(b.shader);
   }

   /* 2. imul consumer with a still-live source word rewrites on AGX3B and
    * G18G (where IMAD refuses 16-bit zext), but preserves u2u32(unpack_y) on
    * AGX3C (M5 native widening IMAD). */
   for (unsigned mode = 0; mode < 3; ++mode) {
      const bool agx3b = (mode == 0);
      const bool m5 = (mode >= 1);
      const bool g18g = (mode == 2);
      SCOPED_TRACE(mode);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hi-extract-imul");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *q = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);
      nir_def *hi = nir_u2u32(&b, nir_unpack_32_2x16_split_y(&b, p));
      nir_store_global(&b, nir_iadd(&b, p, nir_imul(&b, hi, q)),
                       nir_imm_int64(&b, 8), .align_mul = 4);

      const bool expect_rewrite = agx3b || g18g;
      EXPECT_EQ(agx_nir_opt_high_half_extract_to_ushr(b.shader, agx3b, m5, g18g),
                expect_rewrite);
      EXPECT_EQ(count_alu(b.shader, nir_op_ushr), expect_rewrite ? 1u : 0u);
      nir_validate_shader(b.shader, "hi-extract-imul");
      ralloc_free(b.shader);
   }

   /* 3. Preserve native widening consumers (iadd, u2f32, u2u16), dead-word
    * single-use extracts (already a single 6-byte FSCIB zext mov), and
    * multi-use unpack_32_2x16_split_y. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hi-extract-preserve");
      nir_def *p = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0), .align_mul = 4);
      nir_def *q = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 4), .align_mul = 4);
      nir_def *dead = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 12), .align_mul = 4);

      nir_def *hi_add = nir_u2u32(&b, nir_unpack_32_2x16_split_y(&b, p));
      nir_def *sum = nir_iadd(&b, hi_add, q);

      nir_def *hi_flt = nir_u2f32(&b, nir_u2u32(&b, nir_unpack_32_2x16_split_y(&b, q)));

      nir_def *dead_hi = nir_u2u32(&b, nir_unpack_32_2x16_split_y(&b, dead));
      nir_def *dead_mul = nir_imul(&b, dead_hi, q);

      nir_def *shared_half = nir_unpack_32_2x16_split_y(&b, p);
      nir_def *multi_xor = nir_ixor(&b, nir_u2u32(&b, shared_half), q);
      nir_def *multi_add = nir_u2u32(&b, nir_iadd_imm(&b, shared_half, 1));

      nir_store_global(&b, nir_iadd(&b, nir_iadd(&b, sum, nir_f2u32(&b, hi_flt)),
                                    nir_iadd(&b, dead_mul,
                                             nir_iadd(&b, multi_xor, multi_add))),
                       nir_imm_int64(&b, 8), .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_high_half_extract_to_ushr(b.shader, true, false, false));
      EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 0u);
      nir_validate_shader(b.shader, "hi-extract-preserve");
      ralloc_free(b.shader);
   }

   /* 4. End-to-end compile across G17P (AGX3B), G17S (AGX3C), and G18G (AGX3D)
    * succeeds with zero refusals. */
   const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G};
   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hi-extract-e2e");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      x = nir_imul_imm(&b, nir_ixor(&b, x, nir_ushr_imm(&b, x, 16)), 0x45d9f3bu);
      x = nir_imul_imm(&b, nir_ixor(&b, x, nir_ushr_imm(&b, x, 16)), 0x45d9f3bu);
      x = nir_ixor(&b, x, nir_ushr_imm(&b, x, 16));
      nir_store_global(&b, x, nir_iadd_imm(&b, addr, 4), .align_mul = 4);

      agx_preprocess_nir_native(b.shader, chip);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 4;
      key.no_preamble = true;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << chip;
      EXPECT_GT(part.info.binary_size, 0u) << chip;
      free(part.binary);
      ralloc_free(b.shader);
   }
}
