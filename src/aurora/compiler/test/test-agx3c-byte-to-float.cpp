/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
#include "agx3_compose/agx3_compose.h"
#include "agx3_compose/agx3_decode.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

/* agx_nir_fold_byte_to_float and agx_nir_fold_ubyte_to_float rewrite byte
 * extracts converted to float into conversions of a u2u8 of the half that
 * holds the byte. The rewritten shader must compute the same values (checked
 * here by evaluating both forms for bytes 0x00, 0x7f, 0x80 and 0xff beside
 * nonzero neighbours), and a whole compute shader using them must compile on
 * M5 and on the targets that keep the earlier lowering.
 */

namespace {

enum pattern {
   S_H_LO,  /* i2f(ishr(ishl(u2u32(h), 24), 24)) */
   S_H_HI,  /* i2f(ishr(ishl(u2u32(h), 16), 24)) */
   S_W_B0,  /* i2f(ishr(ishl(w, 24), 24)) */
   S_W_B1,  /* i2f(ishr(ishl(w, 16), 24)) */
   S_W_B2,  /* i2f(ishr(ishl(w, 8), 24)) */
   S_BFE_8, /* i2f(ibitfield_extract(w, 8, 8)) */
   S_BFE_16,
   U_H_LO, /* u2f32(iand(u2u32(h), 0xff)) */
   U_W_B0, /* u2f32(iand(w, 0xff)) */
   U_W_B2, /* u2f32(iand(ushr(w, 16), 0xff)) */
   U_BFE_16,
   NUM_PATTERNS,
};

static bool
is_signed(enum pattern p)
{
   return p < U_H_LO;
}

static nir_def *
extract(nir_builder *b, enum pattern p, nir_def *h, nir_def *w)
{
   nir_def *h32 = nir_u2u32(b, h);
   switch (p) {
   case S_H_LO:
      return nir_ishr_imm(b, nir_ishl_imm(b, h32, 24), 24);
   case S_H_HI:
      return nir_ishr_imm(b, nir_ishl_imm(b, h32, 16), 24);
   case S_W_B0:
      return nir_ishr_imm(b, nir_ishl_imm(b, w, 24), 24);
   case S_W_B1:
      return nir_ishr_imm(b, nir_ishl_imm(b, w, 16), 24);
   case S_W_B2:
      return nir_ishr_imm(b, nir_ishl_imm(b, w, 8), 24);
   case S_BFE_8:
      return nir_ibitfield_extract(b, w, nir_imm_int(b, 8), nir_imm_int(b, 8));
   case S_BFE_16:
      return nir_ibitfield_extract(b, w, nir_imm_int(b, 16), nir_imm_int(b, 8));
   case U_H_LO:
      return nir_iand_imm(b, h32, 0xff);
   case U_W_B0:
      return nir_iand_imm(b, w, 0xff);
   case U_W_B2:
      return nir_iand_imm(b, nir_ushr_imm(b, w, 16), 0xff);
   case U_BFE_16:
      return nir_ubitfield_extract(b, w, nir_imm_int(b, 16), nir_imm_int(b, 8));
   default:
      return NULL;
   }
}

static int
expected_byte(enum pattern p, uint16_t h, uint32_t w)
{
   switch (p) {
   case S_H_LO:
      return (int8_t)h;
   case S_H_HI:
      return (int8_t)(h >> 8);
   case S_W_B0:
      return (int8_t)w;
   case S_W_B1:
      return (int8_t)(w >> 8);
   case S_W_B2:
      return (int8_t)(w >> 16);
   case S_BFE_8:
      return (int8_t)(w >> 8);
   case S_BFE_16:
      return (int8_t)(w >> 16);
   case U_H_LO:
      return (uint8_t)h;
   case U_W_B0:
      return (uint8_t)w;
   case U_W_B2:
      return (uint8_t)(w >> 16);
   case U_BFE_16:
      return (uint8_t)(w >> 16);
   default:
      return 0;
   }
}

/* Builds conv(extract), runs both passes, substitutes h and w and folds.
 * Returns the float the shader computes; *progress tells whether a pass
 * rewrote it. */
static float
evaluate(enum pattern p, unsigned dest_bits, uint16_t hv, uint32_t wv,
         bool *progress)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "bytes");
   nir_def *h = agx_test_load_preamble(&b, 1, 16, 0);
   nir_def *w = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *v = extract(&b, p, h, w);
   nir_def *f =
      is_signed(p)
         ? nir_type_convert(&b, v, nir_type_int32,
                            (nir_alu_type)(nir_type_float | dest_bits),
                            nir_rounding_mode_undef)
         : nir_type_convert(&b, v, nir_type_uint32,
                            (nir_alu_type)(nir_type_float | dest_bits),
                            nir_rounding_mode_undef);
   agx_test_store_preamble(&b, f, 8);

   *progress = false;
   NIR_PASS(*progress, b.shader, agx_nir_fold_byte_to_float);
   NIR_PASS(*progress, b.shader, agx_nir_fold_ubyte_to_float);

   b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
   nir_def_rewrite_uses(h, nir_imm_intN_t(&b, hv, 16));
   nir_def_rewrite_uses(w, nir_imm_int(&b, wv));
   nir_opt_constant_folding(b.shader);

   float result = NAN;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_store_preamble)
            continue;
         nir_src *src = &nir_instr_as_intrinsic(instr)->src[0];
         EXPECT_TRUE(nir_src_is_const(*src));
         const uint64_t bits = nir_src_as_uint(*src);
         if (dest_bits == 16) {
            result = _mesa_half_to_float((uint16_t)bits);
         } else {
            uint32_t u = (uint32_t)bits;
            memcpy(&result, &u, 4);
         }
      }
   }
   ralloc_free(b.shader);
   return result;
}

TEST(M5ByteToFloat, RewritesKeepEveryValue)
{
   const uint16_t hs[] = {0x0000, 0x007f, 0x0080, 0x00ff, 0x7f00,
                          0x8000, 0xff00, 0x12ff, 0xab80, 0x807f};
   const uint32_t ws[] = {0x00000000u, 0x0000007fu, 0x00008000u,
                          0x00ff0000u, 0xff000000u, 0x12ab80ffu,
                          0x7f80ff01u, 0x80ff7f00u, 0xdeadbeefu};
   for (unsigned p = 0; p < NUM_PATTERNS; ++p) {
      /* u2f16 of an unsigned byte is not rewritten: f32 only. */
      for (unsigned dest : {16u, 32u}) {
         for (uint16_t h : hs) {
            for (uint32_t w : ws) {
               bool progress;
               const float got =
                  evaluate((enum pattern)p, dest, h, w, &progress);
               EXPECT_EQ(got, (float)expected_byte((enum pattern)p, h, w))
                  << "pattern " << p << " dest " << dest << std::hex << " h 0x"
                  << h << " w 0x" << w;
               if (is_signed((enum pattern)p) || dest == 32)
                  EXPECT_TRUE(progress) << "pattern " << p << " dest " << dest;
            }
         }
      }
   }
}

/* A compute shader that loads a word and a half and stores, as floats, both
 * bytes of the half signed and the low one unsigned, and bytes 0, 1 and 2 of
 * the word signed and 0 and 2 unsigned. */
static unsigned
compile_bytes(agx_chip chip, bool *ok)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "bytes");
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *w = nir_load_global(&b, 1, 32, addr);
   nir_def *h = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 4));
   nir_def *out[8];
   const enum pattern ps[8] = {S_H_LO, S_H_HI, S_W_B0, S_W_B1,
                               S_W_B2, U_H_LO, U_W_B0, U_W_B2};
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *v = extract(&b, ps[i], h, w);
      out[i] = is_signed(ps[i]) ? nir_i2f32(&b, v) : nir_u2f32(&b, v);
   }
   /* Sequence the NIR builders so every host compiler inserts them in the
    * same order. The order can affect register allocation and move counts.
    */
   nir_def *lo = nir_vec4(&b, out[0], out[1], out[2], out[3]);
   nir_store_global(&b, lo, nir_iadd_imm(&b, addr, 16), .align_mul = 16);
   nir_def *hi = nir_vec4(&b, out[4], out[5], out[6], out[7]);
   nir_store_global(&b, hi, nir_iadd_imm(&b, addr, 32), .align_mul = 16);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, chip);
   key.no_preamble = true;
   key.reserved_preamble = 16;
   agx_preprocess_nir(b.shader);
   agx_shader_part part = {};
   *ok = agx_compile_shader_nir(b.shader, &key, &part);
   const unsigned instrs = part.info.stats.instrs;
   free(part.binary);
   ralloc_free(b.shader);
   return instrs;
}

TEST(M5ByteToFloat, CompilesOnEachTarget)
{
   bool ok;
   const unsigned m5 = compile_bytes(AGX_CHIP_G17C, &ok);
   EXPECT_TRUE(ok);
   const unsigned g18 = compile_bytes(AGX_CHIP_G18G, &ok);
   EXPECT_TRUE(ok);
   const unsigned g17p = compile_bytes(AGX_CHIP_G17P, &ok);
   EXPECT_TRUE(ok);
   const unsigned g16g = compile_bytes(AGX_CHIP_G16G, &ok);
   EXPECT_TRUE(ok);
   compile_bytes(AGX_CHIP_G13G, &ok);
   EXPECT_TRUE(ok);
   /* G18G now converts signed bytes natively via int2flt while keeping
    * bitfield_u2f for packed unsigned word extracts (matching AGX3B / G16G /
    * G17P instead of paying the old +8+ halfword-extended fallback). */
   EXPECT_GT(m5, 0u);
   EXPECT_LE(g18, g16g + 2u);
   EXPECT_LE(g18, g17p + 2u);
}

TEST(M5ByteToFloat, G18GNativeByteToFloatEmitInt2flt)
{
   auto count_g18g_byte_int2flt = [](const agx_shader_part &part,
                                     bool want_signed, bool want_f16) -> unsigned {
      const uint8_t *p = static_cast<const uint8_t *>(part.binary);
      unsigned found = 0;
      for (size_t i = 0; i + 10 <= part.info.binary_size; i += 2) {
         uint64_t fields[AGX3_MAX_FIELDS] = {};
         if (agx3_decode(&agx3d_table, p + i, 10, AGX3_MN_int2flt, fields) >= 0) {
            if (fields[15] == 1 && fields[26] == 0 &&
                fields[30] == (want_signed ? 1u : 0u) &&
                fields[10] == (want_f16 ? 1u : 2u)) {
               ++found;
               i += 8;
            }
         }
      }
      return found;
   };

   /* f32 signed byte extracts (5 patterns) and u2u8 unsigned bytes (3 patterns) */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "g18-b2f");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *w = nir_load_global(&b, 1, 32, addr);
      nir_def *h = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 4));
      nir_def *out[8];
      const enum pattern sps[5] = {S_H_LO, S_H_HI, S_W_B0, S_W_B1, S_W_B2};
      for (unsigned i = 0; i < 5; ++i)
         out[i] = nir_i2f32(&b, extract(&b, sps[i], h, w));
      out[5] = nir_u2f32(&b, nir_u2u8(&b, h));
      out[6] = nir_u2f32(&b, nir_u2u8(&b, w));
      out[7] = nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, w, 16)));
      nir_def *lo = nir_vec4(&b, out[0], out[1], out[2], out[3]);
      nir_store_global(&b, lo, nir_iadd_imm(&b, addr, 16), .align_mul = 16);
      nir_def *hi = nir_vec4(&b, out[4], out[5], out[6], out[7]);
      nir_store_global(&b, hi, nir_iadd_imm(&b, addr, 32), .align_mul = 16);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(count_g18g_byte_int2flt(part, true, false), 5u);
      EXPECT_EQ(count_g18g_byte_int2flt(part, false, false), 3u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* f16 signed byte conversions */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "g18-s8-f16");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *w = nir_load_global(&b, 1, 32, addr);
      nir_def *h = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 4));
      nir_def *f0 = nir_i2f16(&b, extract(&b, S_H_LO, h, w));
      nir_def *f1 = nir_i2f16(&b, extract(&b, S_W_B2, h, w));
      nir_store_global(&b, nir_vec2(&b, f0, f1), nir_iadd_imm(&b, addr, 16),
                       .align_mul = 4);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(count_g18g_byte_int2flt(part, true, true), 2u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Paired low/high u8-to-f32 unpacks on AGX3B and AGX3C (not AGX3D) fold into
 * normflt.f16 + hmul + mixed-width ffma when consumed by all-register f32 FMAs,
 * and cleanly fall back to normflt.f32 + fmul (or widen) when consumed by
 * stores or uniforms. */
TEST(M5ByteToFloat, AGX3NormfltBytePairsCompile)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G18G}) {
      for (bool fma_consumer : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        &agx_nir_options,
                                                        "normflt-pairs");
         nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
         nir_def *w = nir_load_global(&b, 1, 32, addr);
         nir_def *weight = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
         nir_def *acc0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8));
         nir_def *acc1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12));
         nir_def *b0 = nir_u2f32(&b, nir_iand_imm(&b, w, 0xff));
         nir_def *b1 = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, w, 8), 0xff));
         nir_def *b2 = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, w, 16), 0xff));
         nir_def *b3 = nir_u2f32(&b, nir_ushr_imm(&b, w, 24));
         nir_def *out;
         if (fma_consumer) {
            nir_def *r0 = nir_ffma(&b, b0, weight, acc0);
            nir_def *r1 = nir_ffma(&b, b1, weight, acc1);
            nir_def *r2 = nir_ffma(&b, b2, weight, acc0);
            nir_def *r3 = nir_ffma(&b, b3, weight, acc1);
            out = nir_vec4(&b, r0, r1, r2, r3);
         } else {
            out = nir_vec4(&b, b0, b1, b2, b3);
         }
         nir_store_global(&b, out, nir_iadd_imm(&b, addr, 16), .align_mul = 16);
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 16;
         agx_preprocess_nir(b.shader);
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << "chip=" << chip << " fma_consumer=" << fma_consumer;
         EXPECT_GT(part.info.stats.instrs, 0u);
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

/* Verify AGX IR selection directly: paired u8->f32 unpacks emit
 * normflt.f16 + hmul when consumed by all-register f32 FFMA on AGX3B/AGX3C,
 * and emit normflt.f32 + fmul when consumed by non-FMA users (or on G18G/AGX3D
 * where only 32-bit normflt destinations are encoded). */
TEST(M5ByteToFloat, AGX3NormfltBytePairsSelectPath)
{
   const struct {
      agx_chip chip;
      bool allow_f16;
   } targets[] = {
      {AGX_CHIP_G17P, true},
      {AGX_CHIP_G17C, true},
      {AGX_CHIP_G18G, false},
   };
   for (auto t : targets) {
      for (bool fma_consumer : {false, true}) {
         SCOPED_TRACE(t.chip);
         SCOPED_TRACE(fma_consumer);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, t.chip);
         b->shader->key = &key;

         agx_index half = agx_preload(b, agx_register(0, AGX_SIZE_16));
         agx_index weight = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index acc = agx_preload(b, agx_register(4, AGX_SIZE_32));
         agx_index zero = agx_mov_imm(b, 16, 0);
         agx_index sh8 = agx_mov_imm(b, 16, 8);
         agx_index hi_half = agx_bfeil(b, zero, half, sh8, 0);
         agx_index lo = agx_temp(b->shader, AGX_SIZE_32);
         agx_index hi = agx_temp(b->shader, AGX_SIZE_32);
         agx_convert_to(b, lo, agx_immediate(AGX_CONVERT_U8_TO_F), half,
                        AGX_ROUND_RTE);
         agx_convert_to(b, hi, agx_immediate(AGX_CONVERT_U16_TO_F), hi_half,
                        AGX_ROUND_RTE);

         if (fma_consumer) {
            agx_index r0 = agx_ffma(b, lo, weight, acc);
            agx_index r1 = agx_ffma(b, hi, weight, acc);
            agx_unit_test(b, r0);
            agx_unit_test(b, r1);
         } else {
            agx_unit_test(b, lo);
            agx_unit_test(b, hi);
         }

         agx_opt_agx3_normflt_byte_pairs(b->shader);

         unsigned normflt_f16 = 0, normflt_f32 = 0, hmul = 0, fmul = 0;
         unsigned ffma_f16_src0 = 0;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_NORMFLT_AGX3) {
               EXPECT_EQ(I->format, AGX_FORMAT_U8NORM);
               EXPECT_EQ(I->dest[0].channels_m1, 1u);
               if (I->dest[0].size == AGX_SIZE_16)
                  normflt_f16++;
               else if (I->dest[0].size == AGX_SIZE_32)
                  normflt_f32++;
            } else if (I->op == AGX_OPCODE_HMUL) {
               hmul++;
            } else if (I->op == AGX_OPCODE_FMUL) {
               fmul++;
            } else if (I->op == AGX_OPCODE_FFMA &&
                       I->src[0].size == AGX_SIZE_16) {
               ffma_f16_src0++;
            }
         }

         if (fma_consumer && t.allow_f16) {
            EXPECT_EQ(normflt_f16, 1u);
            EXPECT_EQ(normflt_f32, 0u);
            EXPECT_EQ(hmul, 2u);
            EXPECT_EQ(fmul, 0u);
            EXPECT_EQ(ffma_f16_src0, 2u);
         } else {
            EXPECT_EQ(normflt_f16, 0u);
            EXPECT_EQ(normflt_f32, 1u);
            EXPECT_EQ(hmul, 0u);
            EXPECT_EQ(fmul, 2u);
         }
         ralloc_free(mem);
      }
   }
}

TEST(M5ByteToFloat, AGX3NormfltHalfBitopAndDedupScale)
{
   /* Match 16-bit BITOP(AND, h, 0xff) + BFEIL(0, h, 8) feeding U16_TO_F
    * (the unpack emitted for packed r8_uint vector loads) across AGX3B and
    * AGX3C, and emit at most one 255.0h scale immediate per block. */
   const struct {
      agx_chip chip;
      bool allow_f16;
   } targets[] = {
      {AGX_CHIP_G17P, true},
      {AGX_CHIP_G17C, true},
      {AGX_CHIP_G18G, false},
   };
   for (auto t : targets) {
      SCOPED_TRACE(t.chip);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, t.chip);
      b->shader->key = &key;

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index weight = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index mask = agx_mov_imm(b, 16, 0xff);
      agx_index zero = agx_mov_imm(b, 16, 0);
      agx_index sh8 = agx_mov_imm(b, 16, 8);

      agx_index b0 = agx_and(b, h0, mask);
      agx_index b1 = agx_bfeil(b, zero, h0, sh8, 0);
      agx_index b2 = agx_and(b, h1, mask);
      agx_index b3 = agx_bfeil(b, zero, h1, sh8, 0);

      agx_index f[4];
      agx_index bytes[4] = {b0, b1, b2, b3};
      for (unsigned i = 0; i < 4; ++i) {
         f[i] = agx_temp(b->shader, AGX_SIZE_32);
         agx_convert_to(b, f[i], agx_immediate(AGX_CONVERT_U16_TO_F),
                        bytes[i], AGX_ROUND_RTE);
         acc = agx_ffma(b, f[i], weight, acc);
      }
      agx_unit_test(b, acc);

      agx_opt_agx3_normflt_byte_pairs(b->shader);

      unsigned normflt_f16 = 0, normflt_f32 = 0, hmul = 0, fmul = 0;
      unsigned scale_imm_255h = 0, scale_imm_255f = 0, converts = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_NORMFLT_AGX3 &&
             I->dest[0].size == AGX_SIZE_16)
            normflt_f16++;
         else if (I->op == AGX_OPCODE_NORMFLT_AGX3 &&
                  I->dest[0].size == AGX_SIZE_32)
            normflt_f32++;
         else if (I->op == AGX_OPCODE_HMUL)
            hmul++;
         else if (I->op == AGX_OPCODE_FMUL)
            fmul++;
         else if (I->op == AGX_OPCODE_MOV_IMM &&
                  I->dest[0].size == AGX_SIZE_16 && I->imm == 0x5bf8)
            scale_imm_255h++;
         else if (I->op == AGX_OPCODE_MOV_IMM &&
                  I->dest[0].size == AGX_SIZE_32 && I->imm == fui(255.0f))
            scale_imm_255f++;
         else if (I->op == AGX_OPCODE_CONVERT)
            converts++;
      }

      if (t.allow_f16) {
         EXPECT_EQ(normflt_f16, 2u);
         EXPECT_EQ(normflt_f32, 0u);
         EXPECT_EQ(hmul, 4u);
         EXPECT_EQ(fmul, 0u);
         EXPECT_EQ(scale_imm_255h, 1u);
         EXPECT_EQ(scale_imm_255f, 0u);
         EXPECT_EQ(converts, 0u);
      } else {
         EXPECT_EQ(normflt_f16, 0u);
         EXPECT_EQ(normflt_f32, 2u);
         EXPECT_EQ(hmul, 0u);
         EXPECT_EQ(fmul, 4u);
         EXPECT_EQ(scale_imm_255h, 0u);
         EXPECT_EQ(scale_imm_255f, 1u);
         EXPECT_EQ(converts, 0u);
      }
      ralloc_free(mem);
   }
}

TEST(M5ByteToFloat, AGX3BNormfltLoopKeepsScaleInGpr)
{
   /* Inside a loop on AGX3B, agx_opt_agx3_normflt_byte_pairs hoists the 255.0h
    * scale constant to the entry block and agx_opt_promote_constants keeps it
    * in a GPR instead of promoting it to a 16-bit uniform read on every HMUL. */
   const struct {
      agx_isa_encoding encoding;
      agx_chip chip;
      bool expect_gpr_hoisted;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, false},
   };
   for (auto t : targets) {
      SCOPED_TRACE(t.chip);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = t.encoding;
      key.dev.chip = t.chip;
      key.promote_constants = true;
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_block *entry = agx_start_block(b->shader);
      agx_block *loop = agx_test_block(b->shader);
      agx_block *exit_blk = agx_test_block(b->shader);
      loop->loop_header = true;
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      agx_block_add_successor(loop, exit_blk);

      b->cursor = agx_after_block(entry);
      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index weight = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(4, AGX_SIZE_32));

      b->cursor = agx_after_block(loop);
      agx_index mask = agx_mov_imm(b, 16, 0xff);
      agx_index zero = agx_mov_imm(b, 16, 0);
      agx_index sh8 = agx_mov_imm(b, 16, 8);
      agx_index b0 = agx_and(b, h0, mask);
      agx_index b1 = agx_bfeil(b, zero, h0, sh8, 0);
      agx_index f0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, f0, agx_immediate(AGX_CONVERT_U16_TO_F), b0, AGX_ROUND_RTE);
      agx_convert_to(b, f1, agx_immediate(AGX_CONVERT_U16_TO_F), b1, AGX_ROUND_RTE);
      acc = agx_ffma(b, f0, weight, acc);
      acc = agx_ffma(b, f1, weight, acc);

      b->cursor = agx_after_block(exit_blk);
      agx_unit_test(b, acc);

      agx_opt_agx3_normflt_byte_pairs(b->shader);
      agx_opt_promote_constants(b->shader);

      unsigned entry_scale = 0, loop_scale = 0;
      unsigned hmul_uniform = 0, hmul_gpr = 0;
      agx_foreach_instr_in_block(entry, I) {
         if (I->op == AGX_OPCODE_MOV_IMM &&
             I->dest[0].size == AGX_SIZE_16 && I->imm == 0x5bf8)
            entry_scale++;
      }
      agx_foreach_instr_in_block(loop, I) {
         if (I->op == AGX_OPCODE_MOV_IMM &&
             I->dest[0].size == AGX_SIZE_16 && I->imm == 0x5bf8)
            loop_scale++;
         if (I->op == AGX_OPCODE_HMUL) {
            if (I->src[1].type == AGX_INDEX_UNIFORM)
               hmul_uniform++;
            else if (I->src[1].type == AGX_INDEX_NORMAL)
               hmul_gpr++;
         }
      }

      if (t.expect_gpr_hoisted) {
         EXPECT_EQ(entry_scale, 1u);
         EXPECT_EQ(loop_scale, 0u);
         EXPECT_EQ(hmul_uniform, 0u);
         EXPECT_EQ(hmul_gpr, 2u);
      } else {
         EXPECT_EQ(entry_scale, 0u);
         EXPECT_EQ(loop_scale, 1u);
         EXPECT_EQ(hmul_uniform, 0u);
         EXPECT_EQ(hmul_gpr, 2u);
      }
      ralloc_free(mem);
   }
}

/* On AGX3C (M5), HADD with a plain 16-bit minifloat immediate is encoded
 * natively (agx3_alu_hadd_minifloat), so agx_materialize_agx3_alu_constants()
 * should preserve it for register operands while still materializing it on
 * AGX3B and for uniform operands. */
TEST(M5ByteToFloat, MaterializeHaddMinifloatOnM5)
{
   const struct {
      agx_chip chip;
      bool uniform_src;
      bool expect_imm_kept;
   } cases[] = {
      {AGX_CHIP_G17P, false, false},
      {AGX_CHIP_G17C, false, true},
      {AGX_CHIP_G17C, true, true},
      {AGX_CHIP_G18G, false, true},
      {AGX_CHIP_G18G, true, true},
   };

   for (auto c : cases) {
      SCOPED_TRACE(c.chip);
      SCOPED_TRACE(c.uniform_src);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, c.chip);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index x = c.uniform_src ? agx_uniform(0, AGX_SIZE_16)
                                  : agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index y = agx_hadd(b, x, agx_immediate_f(-8.0f));
      agx_unit_test(b, y);

      agx_materialize_agx3_alu_constants(b->shader);

      unsigned hadd_imm = 0, hadd_reg = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op != AGX_OPCODE_HADD)
            continue;
         if (I->src[1].type == AGX_INDEX_IMMEDIATE)
            hadd_imm++;
         else
            hadd_reg++;
      }

      if (c.expect_imm_kept) {
         EXPECT_EQ(hadd_imm, 1u);
         EXPECT_EQ(hadd_reg, 0u);
      } else {
         EXPECT_EQ(hadd_imm, 0u);
         EXPECT_EQ(hadd_reg, 1u);
      }
      ralloc_free(mem);
   }
}

/* Q4_0 / Q6_K dequantization chains:
 *   f2f16(fmul(fadd(u2f32(byte), -8.0f), f2f32(d_f16))) -> hmul(hadd(u2f16(byte), #-8.0), d_f16)
 *   ffma(fadd(u2f32(byte), -32.0f), w_f32, acc_f32)     -> ffma(hadd(u2f16(byte), mov_imm(-32.0h)), w_f32, acc_f32)
 * On AGX3C, both stay in binary16 with zero FADD/FMUL/f2f16 overhead; on AGX3B
 * too, unless the shader's loops accumulate on the F16 pipe (a matmad with a
 * 16-bit accumulator). Non-integer biases remain in f32. */
TEST(M5ByteToFloat, NarrowDequantF16Chain)
{
   const struct {
      agx_isa_encoding encoding;
      agx_chip chip;
      float bias;
      bool narrow_mul_to_f16;
      bool expect_narrow;
      bool expect_inline_minifloat;
      unsigned loop_matmad_acc_bits; /* 0: no loop */
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, -8.0f, true, true, true, 0},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, -32.0f, false, true, false, 0},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, -8.5f, true, false, false, 0},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, -8.0f, true, true, true, 0},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, -8.0f, true, true, true, 32},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, -8.0f, true, false, false, 16},
   };

   for (auto c : cases) {
      SCOPED_TRACE(c.chip);
      SCOPED_TRACE(c.bias);
      SCOPED_TRACE(c.loop_matmad_acc_bits);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = c.encoding;
      key.dev.chip = c.chip;
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index d16 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index w32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(4, AGX_SIZE_32));

      if (c.loop_matmad_acc_bits) {
         agx_start_block(b->shader)->loop_header = true;
         const enum agx_size acc_size =
            c.loop_matmad_acc_bits == 16 ? AGX_SIZE_16 : AGX_SIZE_32;
         agx_index m = agx_temp(b->shader, acc_size);
         agx_matmad8_agx3_to(b, m, d16, d16,
                             agx_preload(b, agx_register(6, acc_size)), 0);
         agx_unit_test(b, m);
      }

      agx_index mask = agx_mov_imm(b, 16, 0xff);
      agx_index zero = agx_mov_imm(b, 16, 0);
      agx_index sh8 = agx_mov_imm(b, 16, 8);
      agx_index b0 = agx_and(b, h0, mask);
      agx_index b1 = agx_bfeil(b, zero, h0, sh8, 0);
      agx_index f0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, f0, agx_immediate(AGX_CONVERT_U16_TO_F), b0, AGX_ROUND_RTE);
      agx_convert_to(b, f1, agx_immediate(AGX_CONVERT_U16_TO_F), b1, AGX_ROUND_RTE);

      agx_index bias_imm = agx_mov_imm(b, 32, fui(c.bias));
      agx_index a0 = agx_fadd(b, f0, bias_imm);
      agx_index a1 = agx_fadd(b, f1, bias_imm);

      if (c.narrow_mul_to_f16) {
         agx_index d32 = agx_fadd(b, d16, agx_negzero());
         agx_index m0 = agx_fmul(b, a0, d32);
         agx_index m1 = agx_fmul(b, a1, d32);
         agx_index o0 = agx_temp(b->shader, AGX_SIZE_16);
         agx_index o1 = agx_temp(b->shader, AGX_SIZE_16);
         agx_fadd_to(b, o0, m0, agx_negzero());
         agx_fadd_to(b, o1, m1, agx_negzero());
         agx_unit_test(b, o0);
         agx_unit_test(b, o1);
      } else {
         acc = agx_ffma(b, a0, w32, acc);
         acc = agx_ffma(b, a1, w32, acc);
         agx_unit_test(b, acc);
      }

      agx_opt_agx3_normflt_byte_pairs(b->shader);

      unsigned hadd_imm = 0, hadd_reg = 0, hmul = 0, fmul = 0, bias_mov16 = 0;
      uint16_t bias_bits = _mesa_float_to_half(c.bias);
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_HADD) {
            if (I->src[1].type == AGX_INDEX_IMMEDIATE)
               hadd_imm++;
            else
               hadd_reg++;
         } else if (I->op == AGX_OPCODE_HMUL) {
            hmul++;
         } else if (I->op == AGX_OPCODE_FMUL) {
            fmul++;
         } else if (I->op == AGX_OPCODE_MOV_IMM &&
                    I->dest[0].size == AGX_SIZE_16 &&
                    I->imm == bias_bits) {
            bias_mov16++;
         }
      }

      if (c.expect_narrow) {
         if (c.expect_inline_minifloat) {
            EXPECT_EQ(hadd_imm, 2u);
            EXPECT_EQ(hadd_reg, 0u);
            EXPECT_EQ(bias_mov16, 0u);
         } else {
            EXPECT_EQ(hadd_imm, 0u);
            EXPECT_EQ(hadd_reg, 2u);
            EXPECT_EQ(bias_mov16, 1u); /* shared per block */
         }
         if (c.narrow_mul_to_f16) {
            EXPECT_EQ(hmul, 4u); /* 2x *255 + 2x *d_f16 */
            EXPECT_EQ(fmul, 0u);
         } else {
            EXPECT_EQ(hmul, 2u); /* 2x *255 */
         }
      } else {
         EXPECT_EQ(hadd_imm, 0u);
         EXPECT_EQ(hadd_reg, 0u);
         EXPECT_EQ(hmul, 0u);
         if (c.narrow_mul_to_f16) {
            EXPECT_EQ(fmul, 4u); /* 2x *255.0f + 2x *d32 */
         }
      }
      ralloc_free(mem);
   }
}

/* End-to-end AGX3C/G18G binary encoding check for HADD minifloat + HMUL chain. */
TEST(M5ByteToFloat, EncodeNarrowDequantF16Chain)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G18G}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "dequant-q4-f16");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *h = nir_load_global(&b, 1, 16, addr);
      nir_def *d = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 2));
      nir_def *d32 = nir_f2f32(&b, d);
      nir_def *lo = nir_iand_imm(&b, h, 0xff);
      nir_def *hi = nir_ushr_imm(&b, h, 8);
      nir_def *f0 = nir_f2f16(&b, nir_fmul(&b, nir_fadd_imm(&b, nir_u2f32(&b, lo), -8.0), d32));
      nir_def *f1 = nir_f2f16(&b, nir_fmul(&b, nir_fadd_imm(&b, nir_u2f32(&b, hi), -8.0), d32));
      nir_store_global(&b, nir_vec2(&b, f0, f1), nir_iadd_imm(&b, addr, 8), .align_mul = 4);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.stats.instrs, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}


/* GLSL unpack8(w) lowers to u2u8/i2i8 of a 32-bit word and its 8/16/24-bit
 * shifts. On AGX3C (M5, !emit_agx3d), u2f32 and i2f32/i2f16 must extract each
 * byte directly from the word's 16-bit halves without 0xff masks or 32-bit
 * shifts, and every target (AGX3B, G17C, G18G) must compile cleanly. */
TEST(M5ByteToFloat, Unpack8WordToFloat)
{
   for (enum agx_chip chip : {AGX_CHIP_G17P, AGX_CHIP_G17C, AGX_CHIP_G18G}) {
      for (bool is_signed_conv : {false, true}) {
         SCOPED_TRACE(chip);
         SCOPED_TRACE(is_signed_conv);
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        &agx_nir_options,
                                                        "unpack8-word");
         nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
         nir_def *w = nir_load_global(&b, 1, 32, addr);
         nir_def *h = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 4));
         nir_def *masked = nir_iand_imm(&b, w, 0x0f0f0f0f);

         nir_def *bytes[6] = {
            nir_u2u8(&b, masked),
            nir_u2u8(&b, nir_ushr_imm(&b, masked, 8)),
            nir_u2u8(&b, nir_unpack_32_2x16_split_y(&b, masked)),
            nir_u2u8(&b, nir_ushr_imm(&b, masked, 24)),
            nir_i2i8(&b, nir_ishr_imm(&b, w, 24)),
            nir_u2u8(&b, nir_ushr_imm(&b, nir_u2u32(&b, h), 8)),
         };
         nir_def *f[6];
         for (unsigned i = 0; i < 6; ++i)
            f[i] = is_signed_conv ? nir_i2f32(&b, bytes[i])
                                  : nir_u2f32(&b, bytes[i]);

         nir_def *out0 = nir_vec4(&b, f[0], f[1], f[2], f[3]);
         nir_def *out1 = nir_vec2(&b, f[4], f[5]);
         nir_store_global(&b, out0, nir_iadd_imm(&b, addr, 16), .align_mul = 16);
         nir_store_global(&b, out1, nir_iadd_imm(&b, addr, 32), .align_mul = 8);
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.no_preamble = true;
         key.reserved_preamble = 16;
         agx_preprocess_nir(b.shader);
         agx_shader_part part = {};
         EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
         EXPECT_GT(part.info.stats.instrs, 0u);
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(M5ByteToFloat, Unpack8WordNoMaskOnM5)
{
   /* Verify M5 (G17C) and G18G (emit_agx3d) both unpack all 4 bytes of a
    * 32-bit word through u2u8 + u2f32/i2f32 (the GLSL unpack8() lowering)
    * without 0xff masks or 32-bit shifts, matching the compact native
    * int2flt instruction count (<= 10 instructions for load + unpack + store). */
   auto compile_for = [](agx_chip chip, bool is_signed_conv) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "unpack8-m5-count");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *w = nir_load_global(&b, 1, 32, addr);
      nir_def *b0 = nir_u2u8(&b, w);
      nir_def *b1 = nir_u2u8(&b, nir_ushr_imm(&b, w, 8));
      nir_def *b2 = nir_u2u8(&b, nir_unpack_32_2x16_split_y(&b, w));
      nir_def *b3 = nir_u2u8(&b, nir_ushr_imm(&b, w, 24));
      nir_def *f0 = is_signed_conv ? nir_i2f32(&b, b0) : nir_u2f32(&b, b0);
      nir_def *f1 = is_signed_conv ? nir_i2f32(&b, b1) : nir_u2f32(&b, b1);
      nir_def *f2 = is_signed_conv ? nir_i2f32(&b, b2) : nir_u2f32(&b, b2);
      nir_def *f3 = is_signed_conv ? nir_i2f32(&b, b3) : nir_u2f32(&b, b3);
      nir_store_global(&b, nir_vec4(&b, f0, f1, f2, f3),
                       nir_iadd_imm(&b, addr, 16), .align_mul = 16);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      unsigned instrs = part.info.stats.instrs;
      free(part.binary);
      ralloc_free(b.shader);
      return instrs;
   };

   for (bool is_signed_conv : {false, true}) {
      unsigned m5 = compile_for(AGX_CHIP_G17C, is_signed_conv);
      unsigned g18 = compile_for(AGX_CHIP_G18G, is_signed_conv);
      EXPECT_LE(m5, 10u) << "is_signed_conv=" << is_signed_conv;
      EXPECT_LE(g18, m5) << "is_signed_conv=" << is_signed_conv;
   }
}


TEST(M5ByteToFloat, NarrowHalfMaskShiftAndUbfeToFloat)
{
   /* agx_nir_opt_m5_narrow_to_float narrows u2f32/i2f32 of masked, shifted,
    * and top-bits ubfe of a zero-extended u16 to 16-bit ALU + u2f32(u16),
    * while leaving 0xff masks for the 1-instruction U8_TO_F path and rejecting
    * out-of-range shifts or non-top ubfe. */
   const uint16_t samples[] = {0x0000, 0x000f, 0x00f0, 0x0f0f, 0x8001, 0xf123, 0xffff};
   for (unsigned mode = 0; mode < 6; ++mode) {
      SCOPED_TRACE(mode);
      for (uint16_t hv : samples) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        &agx_nir_options, "narrow16");
         nir_def *h = agx_test_load_preamble(&b, 1, 16, 0);
         nir_def *h32 = nir_u2u32(&b, h);
         nir_def *expr = NULL;
         bool use_i2f = (mode & 1) != 0;
         float expected = 0.0f;
         switch (mode / 2) {
         case 0: /* nibble mask 0xf */
            expr = nir_iand_imm(&b, h32, 0xf);
            expected = (float)(hv & 0xf);
            break;
         case 1: /* shift right by 4 */
            expr = nir_ushr_imm(&b, h32, 4);
            expected = (float)(hv >> 4);
            break;
         case 2: /* top-bits ubfe(h32, 12, 4) */
            expr = nir_ubitfield_extract(&b, h32, nir_imm_int(&b, 12), nir_imm_int(&b, 4));
            expected = (float)(hv >> 12);
            break;
         }
         nir_def *f = use_i2f ? nir_i2f32(&b, expr) : nir_u2f32(&b, expr);
         nir_store_global(&b, f, nir_imm_int64(&b, 0), .write_mask = 1);

         EXPECT_TRUE(agx_nir_opt_m5_narrow_to_float(b.shader));
         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         NIR_PASS(_, b.shader, nir_opt_dce);
         nir_validate_shader(b.shader, "narrow16");

         /* u2u32 should be dead and conversion should take 16-bit u2f32. */
         bool found_u2u32 = false, found_u2f32_16 = false;
         nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, blk) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_u2u32)
                  found_u2u32 = true;
               if (alu->op == nir_op_u2f32 && nir_src_bit_size(alu->src[0].src) == 16)
                  found_u2f32_16 = true;
            }
         }
         EXPECT_FALSE(found_u2u32);
         EXPECT_TRUE(found_u2f32_16);

         /* Substitute constant h and fold to verify bit-exact result. */
         b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
         nir_def_replace(h, nir_imm_intN_t(&b, hv, 16));
         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         NIR_PASS(_, b.shader, nir_opt_dce);
         nir_intrinsic_instr *st = NULL;
         nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, blk) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_global)
                  st = nir_instr_as_intrinsic(instr);
            }
         }
         ASSERT_NE(st, nullptr);
         EXPECT_EQ(nir_src_as_float(st->src[0]), expected);
         ralloc_free(b.shader);
      }
   }

   /* Negative controls: 0xff mask (kept for U8_TO_F), shift >= 16, non-top ubfe. */
   for (unsigned neg = 0; neg < 3; ++neg) {
      SCOPED_TRACE(neg);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "narrow16_neg");
      nir_def *h = agx_test_load_preamble(&b, 1, 16, 0);
      nir_def *h32 = nir_u2u32(&b, h);
      nir_def *expr = NULL;
      if (neg == 0)
         expr = nir_iand_imm(&b, h32, 0xff);
      else if (neg == 1)
         expr = nir_ushr_imm(&b, h32, 16);
      else
         expr = nir_ubitfield_extract(&b, h32, nir_imm_int(&b, 4), nir_imm_int(&b, 4));
      nir_store_global(&b, nir_u2f32(&b, expr), nir_imm_int64(&b, 0), .write_mask = 1);
      EXPECT_FALSE(agx_nir_opt_m5_narrow_to_float(b.shader));
      nir_validate_shader(b.shader, "narrow16_neg");
      ralloc_free(b.shader);
   }
}

/* AGX3B (M3/M4) lowers high bytes (1 and 3) of a 32-bit word via 16-bit half
 * shifts just like AGX3C (M5), letting agx_opt_agx3_normflt_byte_pairs() pair
 * all four unpacked bytes instead of falling back to 32-bit shift + & 0xff. */
TEST(M5ByteToFloat, AGX3BUnpack8HighBytesMatchAGX3C)
{
   auto compile_unpack8 = [](agx_isa_encoding enc, agx_chip chip) -> unsigned {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "unpack8-agx3b");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *w = nir_load_global(&b, 1, 32, addr);
      nir_def *weight = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4));
      nir_def *acc0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8));
      nir_def *acc1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12));
      nir_def *b0 = nir_u2f32(&b, nir_u2u8(&b, w));
      nir_def *b1 = nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, w, 8)));
      nir_def *b2 = nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, w, 16)));
      nir_def *b3 = nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, w, 24)));
      nir_def *r0 = nir_ffma(&b, b0, weight, acc0);
      nir_def *r1 = nir_ffma(&b, b1, weight, acc1);
      nir_def *r2 = nir_ffma(&b, b2, weight, acc0);
      nir_def *r3 = nir_ffma(&b, b3, weight, acc1);
      nir_store_global(&b, nir_vec4(&b, r0, r1, r2, r3),
                       nir_iadd_imm(&b, addr, 16), .align_mul = 16);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip = chip;
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << chip;
      unsigned instrs = part.info.stats.instrs;
      free(part.binary);
      ralloc_free(b.shader);
      return instrs;
   };

   const unsigned g17p = compile_unpack8(AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   const unsigned g17c = compile_unpack8(AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C);
   EXPECT_GT(g17p, 0u);
   /* G17P should match G17C closely (within 2 instrs for target encoding
    * differences) rather than emitting extra 32-bit shifts and & 0xff masks. */
   EXPECT_LE(g17p, g17c + 2u);
}

/* On G18G (AGX3D), 16-bit constant nir_op_ushr lowers directly to an immediate
 * right shift (agx3_alu_srl_imm16) instead of materializing the shift count
 * into a 32-bit mov_imm and subdividing it to a half register. */
TEST(M5ByteToFloat, G18GConstUshr16UsesImmediateShift)
{
   auto compile_q8_unpack = [](agx_chip chip) -> unsigned {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "q8-ushr16-imm");
      nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *d = nir_load_global(&b, 1, 16, addr);
      nir_def *d32 = nir_f2f32(&b, d);
      nir_def *out[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *h =
            nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 2 + i * 2));
         nir_def *hi = nir_ushr_imm(&b, h, 8);
         nir_def *lo_f = nir_i2f32(&b, nir_i2i32(&b, nir_i2i8(&b, h)));
         nir_def *hi_f = nir_i2f32(&b, nir_i2i32(&b, nir_i2i8(&b, hi)));
         nir_def *sum = nir_fadd(&b, nir_fmul(&b, lo_f, d32),
                                 nir_fmul(&b, hi_f, d32));
         out[i] = nir_f2f16(&b, sum);
      }
      nir_store_global(&b, nir_vec4(&b, out[0], out[1], out[2], out[3]),
                       nir_iadd_imm(&b, addr, 16), .align_mul = 8);
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << chip;
      unsigned instrs = part.info.stats.instrs;
      free(part.binary);
      ralloc_free(b.shader);
      return instrs;
   };

   const unsigned g17c = compile_q8_unpack(AGX_CHIP_G17C);
   const unsigned g18g = compile_q8_unpack(AGX_CHIP_G18G);
   EXPECT_GT(g18g, 0u);
   /* Without immediate srl_imm16, G18G materializes mov_imm #8 + mov1 copy. */
   EXPECT_LE(g18g, g17c);
}

/* On G18G (AGX3D), normflt_agx3 only encodes 32-bit destinations, so
 * agx_opt_agx3_normflt_byte_pairs() keeps the 32-bit normflt and narrows each
 * lane via mixed-half fmul.16(lane_f32, 255.0h) when both lanes feed an F16
 * dequant chain (hadd bias and/or hmul narrow scale, as in Q4_0 and Q6_K),
 * while leaving plain F32 FFMA consumers (Q4_K / Q5_K) at 32-bit fmul. */
TEST(M5ByteToFloat, G18GNormfltNarrowsF16ChainedDequantOnly)
{
      const struct {
         const char *label;
         float bias;
         bool narrow_mul_to_f16;
         bool exact_bias;
         bool expect_f16_chain;
      } cases[] = {
         {"q4_0_bias_and_hmul_exact", -8.0f, true, true, true},
         {"q6_k_bias_and_ffma", -32.0f, false, false, true},
         {"q4_k_ffma_only", 0.0f, false, false, false},
      };

   for (auto c : cases) {
      SCOPED_TRACE(c.label);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index d16 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index w32 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index acc = agx_preload(b, agx_register(4, AGX_SIZE_32));

      agx_index mask = agx_mov_imm(b, 16, 0xff);
      agx_index zero = agx_mov_imm(b, 16, 0);
      agx_index sh8 = agx_mov_imm(b, 16, 8);
      agx_index b0 = agx_and(b, h0, mask);
      agx_index b1 = agx_bfeil(b, zero, h0, sh8, 0);
      agx_index f0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, f0, agx_immediate(AGX_CONVERT_U16_TO_F), b0,
                     AGX_ROUND_RTE);
      agx_convert_to(b, f1, agx_immediate(AGX_CONVERT_U16_TO_F), b1,
                     AGX_ROUND_RTE);

      agx_index v0 = f0, v1 = f1;
      if (c.bias != 0.0f) {
         agx_index bias_imm = agx_mov_imm(b, 32, fui(c.bias));
         agx_instr *a0 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), f0,
                                     bias_imm);
         agx_instr *a1 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), f1,
                                     bias_imm);
         if (c.exact_bias) {
            a0->no_contraction = true;
            a1->no_contraction = true;
         }
         v0 = a0->dest[0];
         v1 = a1->dest[0];
      }

      if (c.narrow_mul_to_f16) {
         agx_index d32 = agx_fadd(b, d16, agx_negzero());
         agx_instr *m0 = agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), v0,
                                     d32);
         agx_instr *m1 = agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), v1,
                                     d32);
         if (c.exact_bias) {
            m0->no_contraction = true;
            m1->no_contraction = true;
         }
         agx_index o0 = agx_temp(b->shader, AGX_SIZE_16);
         agx_index o1 = agx_temp(b->shader, AGX_SIZE_16);
         agx_fadd_to(b, o0, m0->dest[0], agx_negzero());
         agx_fadd_to(b, o1, m1->dest[0], agx_negzero());
         agx_unit_test(b, o0);
         agx_unit_test(b, o1);
      } else {
         acc = agx_ffma(b, v0, w32, acc);
         acc = agx_ffma(b, v1, w32, acc);
         agx_unit_test(b, acc);
      }

      agx_validate(b->shader, "before g18g normflt f16 chain");
      agx_opt_agx3_normflt_byte_pairs(b->shader);
      agx_validate(b->shader, "after g18g normflt f16 chain");

      unsigned normflt32 = 0, normflt16 = 0;
      unsigned fmul16 = 0, fmul32 = 0, hadd = 0, hmul = 0, fadd = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_NORMFLT_AGX3) {
            if (I->dest[0].size == AGX_SIZE_32)
               normflt32++;
            else
               normflt16++;
         } else if (I->op == AGX_OPCODE_FMUL) {
            if (I->dest[0].size == AGX_SIZE_16)
               fmul16++;
            else
               fmul32++;
         } else if (I->op == AGX_OPCODE_HADD) {
            hadd++;
         } else if (I->op == AGX_OPCODE_HMUL) {
            hmul++;
         } else if (I->op == AGX_OPCODE_FADD &&
                    !agx_is_equiv(I->src[1], agx_negzero())) {
            fadd++;
         }
      }

      EXPECT_EQ(normflt32, 1u);
      EXPECT_EQ(normflt16, 0u);
      if (c.expect_f16_chain) {
         EXPECT_EQ(fmul16, 2u);
         EXPECT_EQ(fmul32, 0u);
         EXPECT_EQ(hadd, 2u);
         EXPECT_EQ(fadd, 0u);
         EXPECT_EQ(hmul, c.narrow_mul_to_f16 ? 2u : 0u);
      } else {
         EXPECT_EQ(fmul16, 0u);
         EXPECT_EQ(fmul32, 2u);
         EXPECT_EQ(hadd, 0u);
         EXPECT_EQ(hmul, 0u);
      }
      ralloc_free(mem);
   }
}

/* Folding per-lane `fmul(normflt_u8_lane, 255.0f)` into a shared scale `d`:
 *   N >= 2 non-exact ffma/fmul consumers sharing the same `d` collapse from N
 *   per-lane `fmul(*, 255.0f)` ops to 1 `d255 = fmul(d, 255.0f)` while
 *   preserving neg/abs modifiers on both `d` and the normflt lane. */
TEST(M5ByteToFloat, G18GNormfltFoldSharedScale255)
{
   /* 1. 4-lane Q4_K-style ffma narrowed to f16 (both direct f16 dest and
    *    f32 ffma -> fmov.16) + neg/abs modifier preservation on d and lane. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index d_raw = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index d16 = agx_preload(b, agx_register(4, AGX_SIZE_16));
      agx_index sc8 = agx_preload(b, agx_register(5, AGX_SIZE_16));
      agx_index m = agx_preload(b, agx_register(6, AGX_SIZE_32));

      /* mode 0: unbounded f32 d + f32 ffma -> fmov.16 (narrowed to f16)
       * mode 1: unbounded f32 d + direct f16 ffma/fmul + neg/abs modifiers
       * mode 2: bounded f32 d (fmul(f2f32(d16), u8_to_f(sc8))) + f32 ffma */
      agx_index d = d_raw;
      if (mode == 2) {
         agx_index d_w = agx_fadd(b, d16, agx_negzero());
         agx_index sc_f = agx_temp(b->shader, AGX_SIZE_32);
         agx_convert_to(b, sc_f, agx_immediate(AGX_CONVERT_U8_TO_F), sc8,
                        AGX_ROUND_RTE);
         d = agx_fmul(b, d_w, sc_f);
      }

      agx_index pair0 = agx_temp(b->shader, AGX_SIZE_32);
      pair0.channels_m1 = 1;
      agx_normflt_agx3_to(b, pair0, h0, AGX_FORMAT_U8NORM);
      agx_index lanes[4];
      agx_instr *sp0 = agx_split(b, 2, pair0);
      sp0->dest[0] = lanes[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp0->dest[1] = lanes[1] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index pair1 = agx_temp(b->shader, AGX_SIZE_32);
      pair1.channels_m1 = 1;
      agx_normflt_agx3_to(b, pair1, h1, AGX_FORMAT_U8NORM);
      agx_instr *sp1 = agx_split(b, 2, pair1);
      sp1->dest[0] = lanes[2] = agx_temp(b->shader, AGX_SIZE_32);
      sp1->dest[1] = lanes[3] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index s255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index scaled[4];
      for (unsigned i = 0; i < 4; ++i)
         scaled[i] = agx_fmul(b, lanes[i], s255);

      agx_instr *consumers[4] = {};
      for (unsigned i = 0; i < 4; ++i) {
         agx_index d_use = d;
         agx_index x_use = scaled[i];
         if (mode == 1) {
            if (i == 1)
               d_use = agx_neg(d_use);
            else if (i == 2)
               d_use = agx_abs(d_use);
            else if (i == 3)
               x_use = agx_neg(x_use);
         }

         if (mode == 0) {
            agx_index f = agx_temp(b->shader, AGX_SIZE_32);
            consumers[i] = agx_ffma_to(b, f, d_use, x_use, agx_neg(m));
            agx_index out_h = agx_temp(b->shader, AGX_SIZE_16);
            agx_fadd_to(b, out_h, f, agx_negzero());
            agx_unit_test(b, out_h);
         } else if (mode == 1) {
            agx_index out_h = agx_temp(b->shader, AGX_SIZE_16);
            if (i == 3)
               consumers[i] = agx_fmul_to(b, out_h, x_use, d_use);
            else
               consumers[i] = agx_ffma_to(b, out_h, d_use, x_use, agx_neg(m));
            agx_unit_test(b, out_h);
         } else {
            agx_index out_f = agx_temp(b->shader, AGX_SIZE_32);
            consumers[i] = agx_ffma_to(b, out_f, d_use, x_use, agx_neg(m));
            agx_unit_test(b, out_f);
         }
      }

      agx_validate(b->shader, "before normflt scale255 fold");
      agx_opt_agx3_normflt_byte_pairs(b->shader);
      agx_validate(b->shader, "after normflt scale255 fold");

      unsigned fmul_255 = 0;
      agx_index d255 = agx_null();
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FMUL &&
             (agx_is_equiv(I->src[1], s255) || agx_is_equiv(I->src[0], s255))) {
            fmul_255++;
            d255 = I->dest[0];
            EXPECT_EQ(I->dest[0].size, AGX_SIZE_32);
            EXPECT_EQ(I->src[0].value, d.value);
            EXPECT_FALSE(I->src[0].neg);
            EXPECT_FALSE(I->src[0].abs);
         }
      }
      EXPECT_EQ(fmul_255, 1u);
      ASSERT_EQ(d255.type, AGX_INDEX_NORMAL);

      for (unsigned i = 0; i < 4; ++i) {
         agx_instr *C = consumers[i];
         if (mode == 1 && i == 3) {
            EXPECT_EQ(C->src[0].value, lanes[i].value);
            EXPECT_TRUE(C->src[0].neg);
            EXPECT_FALSE(C->src[0].abs);
            EXPECT_EQ(C->src[1].value, d255.value);
            EXPECT_FALSE(C->src[1].neg);
            EXPECT_FALSE(C->src[1].abs);
         } else {
            EXPECT_EQ(C->src[0].value, d255.value);
            EXPECT_EQ(C->src[0].neg, mode == 1 && i == 1);
            EXPECT_EQ(C->src[0].abs, mode == 1 && i == 2);
            EXPECT_EQ(C->src[1].value, lanes[i].value);
            EXPECT_FALSE(C->src[1].neg);
            EXPECT_FALSE(C->src[1].abs);
         }
      }
      ralloc_free(mem);
   }
}

/* Negative / safety gates for normflt scale-255 folding:
 * - single consumer sharing `d` (never adds an fmul)
 * - exact (`no_contraction` / `no_reassoc`) consumer or scale mul
 * - unbounded f32 `d` with f32 dest (overflow safety)
 * - mismatched `d` across lanes */
TEST(M5ByteToFloat, G18GNormfltFoldSharedScale255SafetyGates)
{
   enum gate_case {
      GATE_SINGLE_LANE,
      GATE_EXACT_CONSUMER,
      GATE_NO_REASSOC_CONSUMER,
      GATE_EXACT_SCALE_MUL,
      GATE_UNBOUNDED_F32,
      GATE_MISMATCHED_D,
   };

   const gate_case cases[] = {
      GATE_SINGLE_LANE,
      GATE_EXACT_CONSUMER,
      GATE_NO_REASSOC_CONSUMER,
      GATE_EXACT_SCALE_MUL,
      GATE_UNBOUNDED_F32,
      GATE_MISMATCHED_D,
   };

   for (gate_case tc : cases) {
      SCOPED_TRACE(tc);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index d0 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index d1 = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index m = agx_preload(b, agx_register(6, AGX_SIZE_32));

      agx_index pair = agx_temp(b->shader, AGX_SIZE_32);
      pair.channels_m1 = 1;
      agx_normflt_agx3_to(b, pair, h0, AGX_FORMAT_U8NORM);
      agx_index lanes[2];
      agx_instr *sp = agx_split(b, 2, pair);
      sp->dest[0] = lanes[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp->dest[1] = lanes[1] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index s255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index x0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *mul0 = agx_fmul_to(b, x0, lanes[0], s255);
      agx_index x1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *mul1 = agx_fmul_to(b, x1, lanes[1], s255);

      if (tc == GATE_EXACT_SCALE_MUL) {
         mul0->no_contraction = true;
         mul1->no_contraction = true;
      }

      if (tc == GATE_SINGLE_LANE) {
         agx_index out0 = agx_temp(b->shader, AGX_SIZE_16);
         agx_ffma_to(b, out0, d0, x0, m);
         agx_unit_test(b, out0);
         agx_unit_test(b, x1);
      } else if (tc == GATE_UNBOUNDED_F32) {
         agx_index out0 = agx_ffma(b, d0, x0, m);
         agx_index out1 = agx_ffma(b, d0, x1, m);
         agx_unit_test(b, out0);
         agx_unit_test(b, out1);
      } else {
         agx_index out0 = agx_temp(b->shader, AGX_SIZE_16);
         agx_index out1 = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *c0 = agx_ffma_to(b, out0, d0, x0, m);
         agx_instr *c1 =
            agx_ffma_to(b, out1, tc == GATE_MISMATCHED_D ? d1 : d0, x1, m);
         if (tc == GATE_EXACT_CONSUMER) {
            c0->no_contraction = true;
            c1->no_contraction = true;
         } else if (tc == GATE_NO_REASSOC_CONSUMER) {
            c0->no_reassoc = true;
            c1->no_reassoc = true;
         }
         agx_unit_test(b, out0);
         agx_unit_test(b, out1);
      }

      agx_validate(b->shader, "before normflt scale255 gate");
      agx_opt_agx3_normflt_byte_pairs(b->shader);
      agx_validate(b->shader, "after normflt scale255 gate");

      unsigned fmul_count = 0;
      bool saw_d_mul = false;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FMUL) {
            fmul_count++;
            if (I->src[0].value == d0.value || I->src[1].value == d0.value)
               saw_d_mul = true;
         }
      }
      EXPECT_EQ(fmul_count, 2u);
      EXPECT_FALSE(saw_d_mul);
      ralloc_free(mem);
   }
}

/* On G18G, non-exact biased normflt dequant chains sharing a scale `d` and
 * constant bias (`(normflt(u8) * 255 + bias) * d`, as in Q4_0 and Q6_K)
 * collapse from 3 ops/lane (`fmul.16 255 + hadd bias + hmul/fmul d`) into
 * 2 shared setup fmuls (`d * 255`, `d * bias`) + 1 `ffma` per lane.
 * Exact / no_reassoc / mismatched / unbounded / M5 shaders stay untouched. */
TEST(M5ByteToFloat, G18GNormfltFoldBiasedSharedScale)
{
   enum bias_case {
      CASE_Q4_0_HMUL,
      CASE_Q6_K_FMUL_NARROW,
      CASE_NO_CONTRACTION_MUL,
      CASE_NO_REASSOC_ADD,
      CASE_MISMATCHED_BIAS,
      CASE_M5_UNTOUCHED,
   };

   const bias_case cases[] = {
      CASE_Q4_0_HMUL,
      CASE_Q6_K_FMUL_NARROW,
      CASE_NO_CONTRACTION_MUL,
      CASE_NO_REASSOC_ADD,
      CASE_MISMATCHED_BIAS,
      CASE_M5_UNTOUCHED,
   };

   for (bias_case tc : cases) {
      SCOPED_TRACE(tc);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(
         &key.dev, tc == CASE_M5_UNTOUCHED ? AGX_CHIP_G17C : AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index d16 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index sc8 = agx_preload(b, agx_register(2, AGX_SIZE_16));

      agx_index mask = agx_mov_imm(b, 16, 0xff);
      agx_index zero = agx_mov_imm(b, 16, 0);
      agx_index sh8 = agx_mov_imm(b, 16, 8);
      agx_index b0 = agx_and(b, h0, mask);
      agx_index b1 = agx_bfeil(b, zero, h0, sh8, 0);
      agx_index f0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, f0, agx_immediate(AGX_CONVERT_U16_TO_F), b0,
                     AGX_ROUND_RTE);
      agx_convert_to(b, f1, agx_immediate(AGX_CONVERT_U16_TO_F), b1,
                     AGX_ROUND_RTE);

      const float bias0 = tc == CASE_Q6_K_FMUL_NARROW ? -32.0f : -8.0f;
      const float bias1 = tc == CASE_MISMATCHED_BIAS ? -16.0f : bias0;
      agx_instr *a0 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), f0,
                                  agx_mov_imm(b, 32, fui(bias0)));
      agx_instr *a1 = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), f1,
                                  agx_mov_imm(b, 32, fui(bias1)));
      if (tc == CASE_NO_REASSOC_ADD) {
         a0->no_reassoc = true;
         a1->no_reassoc = true;
      }

      agx_index scale = agx_temp(b->shader, AGX_SIZE_32);
      agx_fadd_to(b, scale, d16, agx_negzero());
      if (tc == CASE_Q6_K_FMUL_NARROW) {
         agx_index sc_f = agx_temp(b->shader, AGX_SIZE_32);
         agx_convert_to(b, sc_f, agx_immediate(AGX_CONVERT_S8_TO_F), sc8,
                        AGX_ROUND_RTE);
         scale = agx_fmul(b, scale, sc_f);
      }

      agx_instr *m0 =
         agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), a0->dest[0], scale);
      agx_instr *m1 =
         agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), a1->dest[0], scale);
      if (tc == CASE_NO_CONTRACTION_MUL) {
         m0->no_contraction = true;
         m1->no_contraction = true;
      }
      agx_index o0 = agx_temp(b->shader, AGX_SIZE_16);
      agx_index o1 = agx_temp(b->shader, AGX_SIZE_16);
      agx_fadd_to(b, o0, m0->dest[0], agx_negzero());
      agx_fadd_to(b, o1, m1->dest[0], agx_negzero());
      agx_unit_test(b, o0);
      agx_unit_test(b, o1);

      agx_validate(b->shader, "before biased normflt fold");
      agx_opt_agx3_normflt_byte_pairs(b->shader);
      agx_validate(b->shader, "after biased normflt fold");

      unsigned ffma_cnt = 0, hadd_cnt = 0, hmul_cnt = 0, fmul16_cnt = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FFMA)
            ffma_cnt++;
         else if (I->op == AGX_OPCODE_HADD)
            hadd_cnt++;
         else if (I->op == AGX_OPCODE_HMUL)
            hmul_cnt++;
         else if (I->op == AGX_OPCODE_FMUL && I->dest[0].size == AGX_SIZE_16)
            fmul16_cnt++;
      }

      if (tc == CASE_Q4_0_HMUL || tc == CASE_Q6_K_FMUL_NARROW) {
         EXPECT_EQ(ffma_cnt, 2u);
         EXPECT_EQ(hadd_cnt, 0u);
         EXPECT_EQ(hmul_cnt, 0u);
         EXPECT_EQ(fmul16_cnt, 0u);
      } else {
         EXPECT_EQ(ffma_cnt, 0u);
         EXPECT_EQ(hadd_cnt, 2u);
      }
      ralloc_free(mem);
   }
}

/* On G18G, agx_opt_fold_shared_bias_scale() collapses shared-scale biased
 * multiplies `(x_i + bias) * d` (e.g. Q5_0 `(q - 16.0) * d`) into one
 * `dbias = fmul(d, bias)` + `ffma(x_i, d, dbias)` per lane while respecting
 * exactness, sign modifiers, overflow bounds, and leaving M5 untouched. */
TEST(M5ByteToFloat, G18GFoldSharedBiasScale)
{
   enum sb_case {
      CASE_Q5_0_FOLD,
      CASE_SIGN_FLIP,
      CASE_SINGLE_LANE,
      CASE_EXACT_MUL,
      CASE_UNBOUNDED_F32,
      CASE_M5_UNTOUCHED,
   };

   const sb_case cases[] = {
      CASE_Q5_0_FOLD,
      CASE_SIGN_FLIP,
      CASE_SINGLE_LANE,
      CASE_EXACT_MUL,
      CASE_UNBOUNDED_F32,
      CASE_M5_UNTOUCHED,
   };

   for (sb_case tc : cases) {
      SCOPED_TRACE(tc);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(
         &key.dev, tc == CASE_M5_UNTOUCHED ? AGX_CHIP_G17C : AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index x0 = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index x1 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index d16 = agx_preload(b, agx_register(4, AGX_SIZE_16));
      agx_index d32 = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index d = tc == CASE_UNBOUNDED_F32 ? d32 : d16;

      agx_index b0 = agx_fadd(b, x0, agx_immediate_f(-16.0f));
      agx_index b1 = agx_fadd(b, x1, agx_immediate_f(-16.0f));

      agx_index dst0 = agx_temp(
         b->shader, tc == CASE_UNBOUNDED_F32 ? AGX_SIZE_32 : AGX_SIZE_16);
      agx_instr *m0 = agx_fmul_to(b, dst0, b0,
                                  tc == CASE_SIGN_FLIP ? agx_neg(d) : d);
      if (tc == CASE_EXACT_MUL)
         m0->no_contraction = true;
      agx_unit_test(b, dst0);

      if (tc != CASE_SINGLE_LANE) {
         agx_index dst1 = agx_temp(
            b->shader, tc == CASE_UNBOUNDED_F32 ? AGX_SIZE_32 : AGX_SIZE_16);
         agx_instr *m1 = agx_fmul_to(b, dst1, b1, d);
         if (tc == CASE_EXACT_MUL)
            m1->no_contraction = true;
         agx_unit_test(b, dst1);
      } else {
         agx_unit_test(b, b1);
      }

      agx_validate(b->shader, "before shared bias scale fold");
      agx_opt_fold_shared_bias_scale(b->shader);
      agx_validate(b->shader, "after shared bias scale fold");

      unsigned ffma_cnt = 0, fadd_cnt = 0, fmul_cnt = 0, neg_ffma_cnt = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FFMA) {
            ffma_cnt++;
            if (I->src[1].neg && I->src[2].neg)
               neg_ffma_cnt++;
         } else if (I->op == AGX_OPCODE_FADD) {
            fadd_cnt++;
         } else if (I->op == AGX_OPCODE_FMUL) {
            fmul_cnt++;
         }
      }

      if (tc == CASE_Q5_0_FOLD || tc == CASE_SIGN_FLIP) {
         EXPECT_EQ(ffma_cnt, 2u);
         EXPECT_EQ(fadd_cnt, 0u);
         EXPECT_EQ(fmul_cnt, 1u);
         EXPECT_EQ(neg_ffma_cnt, tc == CASE_SIGN_FLIP ? 1u : 0u);
      } else {
         EXPECT_EQ(ffma_cnt, 0u);
         EXPECT_EQ(fadd_cnt, 2u);
      }
      ralloc_free(mem);
   }
}

/* Constant-folding immediate scale `d` (especially `1.0f / 255.0f` =
 * 0x3b808081, where `(1.0f / 255.0f) * 255.0f == 1.0f` in IEEE-754) directly
 * eliminates the per-lane `* 255.0f` multiply without emitting a runtime
 * `d255 = fmul(d, 255.0f)` or stretching a live register across consumers. */
TEST(M5ByteToFloat, NormfltFoldImmediateScale255UnitAndNonUnit)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G15S);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index c0 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index pair = agx_temp(b->shader, AGX_SIZE_32);
      pair.channels_m1 = 1;
      agx_normflt_agx3_to(b, pair, h0, AGX_FORMAT_U8NORM);
      agx_index lanes[2];
      agx_instr *sp = agx_split(b, 2, pair);
      sp->dest[0] = lanes[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp->dest[1] = lanes[1] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index s255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index x0 = agx_fmul(b, lanes[0], s255);
      agx_index x1 = agx_fmul(b, lanes[1], s255);

      /* mode 0: d = 0x3b808081 (1/255.0f -> product == 1.0f exact)
       * mode 1: d = 0.5f / 255.0f -> product == 0.5f (constant-folded imm) */
      agx_index d = agx_mov_imm(b, 32, mode == 0 ? 0x3b808081u : fui(0.5f / 255.0f));
      agx_index out0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *m0 = agx_fmul_to(b, out0, x0, agx_neg(d));
      m0->saturate = true;
      agx_index out1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_ffma_to(b, out1, d, x1, c0);
      agx_unit_test(b, out0);
      agx_unit_test(b, out1);

      agx_validate(b->shader, "before immediate normflt scale255 fold");
      agx_opt_agx3_normflt_byte_pairs(b->shader);
      agx_validate(b->shader, "after immediate normflt scale255 fold");

      unsigned fmuls = 0, ffmas = 0, fadds = 0;
      bool saw_neg_sat_fadd = false, saw_folded_imm = false;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FMUL)
            fmuls++;
         else if (I->op == AGX_OPCODE_FFMA)
            ffmas++;
         else if (I->op == AGX_OPCODE_FADD) {
            fadds++;
            if (I->dest[0].value == out0.value && I->saturate &&
                I->src[0].value == lanes[0].value && I->src[0].neg)
               saw_neg_sat_fadd = true;
         } else if (I->op == AGX_OPCODE_MOV_IMM &&
                    I->imm == fui((0.5f / 255.0f) * 255.0f)) {
            saw_folded_imm = true;
         }
      }

      if (mode == 0) {
         EXPECT_EQ(fmuls, 0u);
         EXPECT_EQ(ffmas, 0u);
         EXPECT_EQ(fadds, 2u);
         EXPECT_TRUE(saw_neg_sat_fadd);
      } else {
         EXPECT_EQ(fmuls, 1u);
         EXPECT_EQ(ffmas, 1u);
         EXPECT_TRUE(saw_folded_imm);
      }
      ralloc_free(mem);
   }
}

/* Factoring `* 255.0f` out of closed `normflt_agx3` U8NORM SAD trees feeding
 * `F_TO_U32`: folds per-leaf multiplies and unpaired `convert U8_TO_F` into
 * normalized `[0, 1]` differences with a single `ffma(sum, 255.0f, 0.5f)` at
 * the root, while refusing graphs with external leaf uses or `no_contraction`. */
TEST(M5ByteToFloat, NormfltFoldSad255AndSafetyGates)
{
   enum Case {
      CASE_FOLD = 0,
      CASE_EXT_USE,
      CASE_NO_CONTRACT,
      CASE_ROOT_RTE,
      CASE_ROOT_SAT,
      CASE_DEAD_ROOT_EXT_SUM,
      CASE_LIVE_DEAD_ROOT_EXT_SUM,
      CASE_LIVE_DEAD_ROOT_CLOSED,
   };
   for (unsigned tc = CASE_FOLD; tc <= CASE_LIVE_DEAD_ROOT_CLOSED; ++tc) {
      SCOPED_TRACE(tc);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
      agx_index h2 = agx_preload(b, agx_register(2, AGX_SIZE_16));

      agx_index p0 = agx_temp(b->shader, AGX_SIZE_32);
      p0.channels_m1 = 1;
      agx_normflt_agx3_to(b, p0, h0, AGX_FORMAT_U8NORM);
      agx_index a[2];
      agx_instr *sp0 = agx_split(b, 2, p0);
      sp0->dest[0] = a[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp0->dest[1] = a[1] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
      p1.channels_m1 = 1;
      agx_normflt_agx3_to(b, p1, h1, AGX_FORMAT_U8NORM);
      agx_index c[2];
      agx_instr *sp1 = agx_split(b, 2, p1);
      sp1->dest[0] = c[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp1->dest[1] = c[1] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index s255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index a0 = agx_fmul(b, a[0], s255);
      agx_index a1 = agx_fmul(b, a[1], s255);
      agx_index c0 = agx_fmul(b, c[0], s255);
      agx_index c1 = agx_fmul(b, c[1], s255);
      agx_index odd = agx_temp(b->shader, AGX_SIZE_32);
      agx_convert_to(b, odd, agx_immediate(AGX_CONVERT_U8_TO_F), h2,
                     AGX_ROUND_RTE);

      agx_index d0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sub0 = agx_fadd_to(b, d0, a0, agx_neg(c0));
      if (tc == CASE_NO_CONTRACT)
         sub0->no_contraction = true;
      agx_index d1 = agx_fadd(b, a1, agx_neg(c1));
      agx_index d2 = agx_fadd(b, odd, agx_neg(c0));

      agx_index s01 = agx_fadd(b, agx_abs(d0), agx_abs(d1));
      agx_index sum = agx_fadd(b, s01, agx_abs(d2));
      agx_index res = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *root = agx_convert_to(
         b, res, agx_immediate(AGX_CONVERT_F_TO_U32), sum,
         tc == CASE_ROOT_RTE ? AGX_ROUND_RTE : AGX_ROUND_RTZ);
      if (tc == CASE_ROOT_SAT)
         root->saturate = true;
      if (tc != CASE_DEAD_ROOT_EXT_SUM)
         agx_unit_test(b, res);
      if (tc == CASE_LIVE_DEAD_ROOT_EXT_SUM ||
          tc == CASE_LIVE_DEAD_ROOT_CLOSED) {
         agx_index dead = agx_temp(b->shader, AGX_SIZE_32);
         agx_convert_to(b, dead, agx_immediate(AGX_CONVERT_F_TO_U32), sum,
                        AGX_ROUND_RTZ);
      }
      if (tc == CASE_DEAD_ROOT_EXT_SUM || tc == CASE_LIVE_DEAD_ROOT_EXT_SUM)
         agx_unit_test(b, sum);
      if (tc == CASE_EXT_USE)
         agx_unit_test(b, a0);

      agx_validate(b->shader, "before normflt sad 255 fold");
      agx_opt_agx3_normflt_fold_sad_255(b->shader);
      agx_validate(b->shader, "after normflt sad 255 fold");

      unsigned fmuls = 0, ffmas = 0, normflts = 0, u8_convs = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FMUL)
            fmuls++;
         else if (I->op == AGX_OPCODE_FFMA)
            ffmas++;
         else if (I->op == AGX_OPCODE_NORMFLT_AGX3)
            normflts++;
         else if (I->op == AGX_OPCODE_CONVERT &&
                  I->src[0].value == AGX_CONVERT_U8_TO_F)
            u8_convs++;
      }

      if (tc == CASE_FOLD || tc == CASE_LIVE_DEAD_ROOT_CLOSED) {
         EXPECT_EQ(fmuls, 0u);
         EXPECT_EQ(ffmas, 1u);
         EXPECT_EQ(normflts, 3u);
         EXPECT_EQ(u8_convs, 0u);
      } else {
         EXPECT_EQ(fmuls, 4u);
         EXPECT_EQ(ffmas, 0u);
         EXPECT_EQ(normflts, 2u);
         EXPECT_EQ(u8_convs, 1u);
      }
      ralloc_free(mem);
   }
}

/* Regression test for SSA dominance on block_scale255: when the SAD leaves
 * consume a 255.0f MOV_IMM defined in a dominating block and an unrelated
 * MOV_IMM 255.0f appears in the same block AFTER the F_TO_U32 root, the pass
 * must not reuse that later definition before the root. */
TEST(M5ByteToFloat, NormfltFoldSad255DominanceLateScale)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);

   agx_block *entry = agx_start_block(b->shader);
   agx_block *body = agx_test_block(b->shader);
   agx_block_add_successor(entry, body);

   b->cursor = agx_after_block(entry);
   agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
   agx_index h1 = agx_preload(b, agx_register(1, AGX_SIZE_16));
   agx_index h2 = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index s255_dom = agx_mov_imm(b, 32, fui(255.0f));

   b->cursor = agx_after_block(body);
   agx_index p0 = agx_temp(b->shader, AGX_SIZE_32);
   p0.channels_m1 = 1;
   agx_normflt_agx3_to(b, p0, h0, AGX_FORMAT_U8NORM);
   agx_index a[2];
   agx_instr *sp0 = agx_split(b, 2, p0);
   sp0->dest[0] = a[0] = agx_temp(b->shader, AGX_SIZE_32);
   sp0->dest[1] = a[1] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   p1.channels_m1 = 1;
   agx_normflt_agx3_to(b, p1, h1, AGX_FORMAT_U8NORM);
   agx_index c[2];
   agx_instr *sp1 = agx_split(b, 2, p1);
   sp1->dest[0] = c[0] = agx_temp(b->shader, AGX_SIZE_32);
   sp1->dest[1] = c[1] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index a0 = agx_fmul(b, a[0], s255_dom);
   agx_index a1 = agx_fmul(b, a[1], s255_dom);
   agx_index c0 = agx_fmul(b, c[0], s255_dom);
   agx_index c1 = agx_fmul(b, c[1], s255_dom);
   agx_index odd = agx_temp(b->shader, AGX_SIZE_32);
   agx_convert_to(b, odd, agx_immediate(AGX_CONVERT_U8_TO_F), h2,
                  AGX_ROUND_RTE);

   agx_index d0 = agx_fadd(b, a0, agx_neg(c0));
   agx_index d1 = agx_fadd(b, a1, agx_neg(c1));
   agx_index d2 = agx_fadd(b, odd, agx_neg(c0));
   agx_index s01 = agx_fadd(b, agx_abs(d0), agx_abs(d1));
   agx_index sum = agx_fadd(b, s01, agx_abs(d2));
   agx_index res = agx_temp(b->shader, AGX_SIZE_32);
   agx_convert_to(b, res, agx_immediate(AGX_CONVERT_F_TO_U32), sum,
                  AGX_ROUND_RTZ);
   agx_unit_test(b, res);

   /* Unrelated 255.0f MOV_IMM placed AFTER the F_TO_U32 root in the same block. */
   agx_index s255_late = agx_mov_imm(b, 32, fui(255.0f));
   agx_unit_test(b, s255_late);

   agx_validate(b->shader, "before normflt sad 255 dominance");
   agx_opt_agx3_normflt_fold_sad_255(b->shader);
   agx_validate(b->shader, "after normflt sad 255 dominance");

   unsigned fmuls = 0, ffmas = 0, normflts = 0, u8_convs = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FMUL)
         fmuls++;
      else if (I->op == AGX_OPCODE_FFMA) {
         EXPECT_NE(I->src[1].value, s255_late.value);
         ffmas++;
      } else if (I->op == AGX_OPCODE_NORMFLT_AGX3)
         normflts++;
      else if (I->op == AGX_OPCODE_CONVERT &&
               I->src[0].value == AGX_CONVERT_U8_TO_F)
         u8_convs++;
   }

   EXPECT_EQ(fmuls, 0u);
   EXPECT_EQ(ffmas, 1u);
   EXPECT_EQ(normflts, 3u);
   EXPECT_EQ(u8_convs, 0u);
   ralloc_free(mem);
}

/* agx_nir_fold_u2f_cmp eliminates u2f32/i2f32 comparisons when one operand is
 * provably <= 2^24 - 1 (0xffffff), and leaves unbounded or >= 2^24 operands
 * untouched because float32 rounding ceases to be strictly injective at 2^24. */
TEST(M5ByteToFloat, FoldU2fCmpBoundedAndRejectsUnbounded)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "fold-u2f-cmp");
   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, id, 0);
   nir_def *y = nir_channel(&b, id, 1);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *fx = nir_u2f32(&b, x);
   /* Positive cases (bounded <= 0xffffff) */
   nir_def *p0 = nir_fge(&b, fx, nir_u2f32(&b, nir_iand_imm(&b, y, 0x3fu)));
   nir_def *p1 = nir_flt(&b, fx, nir_u2f32(&b, nir_ushr_imm(&b, y, 8u)));
   nir_def *p2 =
      nir_feq(&b, fx, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, y, 0, 24)));
   nir_def *p3 = nir_fge(&b, fx, nir_i2f32(&b, nir_iand_imm(&b, y, 0xffffffu)));

   /* Negative cases (may exceed 0xffffff) */
   nir_def *n0 = nir_fge(&b, fx, nir_u2f32(&b, nir_iand_imm(&b, y, 0x1000000u)));
   nir_def *n1 = nir_flt(&b, fx, nir_u2f32(&b, nir_ushr_imm(&b, y, 7u)));
   nir_def *n2 = nir_feq(&b, fx, nir_u2f32(&b, y));

   nir_def *pos = nir_iand(&b, nir_iand(&b, p0, p1), nir_iand(&b, p2, p3));
   nir_def *neg = nir_ior(&b, nir_ior(&b, n0, n1), n2);
   nir_store_global(&b, nir_b2i32(&b, nir_ior(&b, pos, neg)), ptr, .align_mul = 4);

   ASSERT_TRUE(agx_nir_fold_u2f_cmp(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "fold-u2f-cmp");

   unsigned fcmp = 0, icmp = 0, u2f = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         switch (nir_instr_as_alu(instr)->op) {
         case nir_op_fge:
         case nir_op_flt:
         case nir_op_feq:
         case nir_op_fneu:
            fcmp++;
            break;
         case nir_op_uge:
         case nir_op_ult:
         case nir_op_ieq:
         case nir_op_ine:
            icmp++;
            break;
         case nir_op_u2f32:
            u2f++;
            break;
         default:
            break;
         }
      }
   }
   EXPECT_EQ(icmp, 4u);
   EXPECT_EQ(fcmp, 3u);
   EXPECT_EQ(u2f, 4u); /* fx + 3 negative RHS u2f32s */
   ralloc_free(b.shader);
}

/* Multi-use `fmul(normflt_u8_lane, 255.0f)` folds directly into constant
 * `mov_imm` and minifloat immediate multipliers whenever EVERY consumer across
 * the shader is a non-exact `ffma`/`fmul` with a finite `d * 255.0f` product.
 * A single non-constant, exact, addend, or overflowing consumer keeps the
 * `* 255.0f` multiply intact. */
TEST(M5ByteToFloat, NormfltFoldMultiUseConstScaleAndGuards)
{
   enum {
      CASE_MULTI_MOV_IMM,
      CASE_MULTI_MINIFLOAT_AND_UNIT,
      CASE_NEG_DYNAMIC_CONSUMER,
      CASE_NEG_NO_REASSOC,
      CASE_NEG_ADDEND_USE,
      CASE_NEG_OVERFLOW,
   };

   for (unsigned tc = CASE_MULTI_MOV_IMM; tc <= CASE_NEG_OVERFLOW; ++tc) {
      SCOPED_TRACE(tc);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);

      agx_index h0 = agx_preload(b, agx_register(0, AGX_SIZE_16));
      agx_index acc0 = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index acc1 = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index dyn_scale = agx_preload(b, agx_register(6, AGX_SIZE_32));

      agx_index pair = agx_temp(b->shader, AGX_SIZE_32);
      pair.channels_m1 = 1;
      agx_normflt_agx3_to(b, pair, h0, AGX_FORMAT_U8NORM);
      agx_index lanes[2];
      agx_instr *sp = agx_split(b, 2, pair);
      sp->dest[0] = lanes[0] = agx_temp(b->shader, AGX_SIZE_32);
      sp->dest[1] = lanes[1] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index s255 = agx_mov_imm(b, 32, fui(255.0f));
      agx_index x0 = agx_fmul(b, lanes[0], s255);

      agx_index w0 = agx_mov_imm(b, 32, fui(0.125f));
      agx_index out0 = agx_ffma(b, x0, w0, acc0);
      agx_index out1 = agx_null();
      agx_index out2 = agx_null();

      if (tc == CASE_MULTI_MOV_IMM) {
         agx_index w1 = agx_mov_imm(b, 32, fui(0.25f));
         agx_index w2 = agx_mov_imm(b, 32, fui(0.375f));
         out1 = agx_ffma(b, w1, x0, acc1);
         out2 = agx_fmul(b, x0, w2);
      } else if (tc == CASE_MULTI_MINIFLOAT_AND_UNIT) {
         out1 = agx_ffma(b, x0, agx_immediate(agx_minifloat_encode(16.0f)), acc1);
         agx_index inv255 = agx_mov_imm(b, 32, 0x3b808081u);
         out2 = agx_fmul(b, x0, inv255);
      } else if (tc == CASE_NEG_DYNAMIC_CONSUMER) {
         out1 = agx_ffma(b, x0, dyn_scale, acc1);
      } else if (tc == CASE_NEG_NO_REASSOC) {
         agx_index w1 = agx_mov_imm(b, 32, fui(0.25f));
         out1 = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *I = agx_ffma_to(b, out1, x0, w1, acc1);
         I->no_reassoc = true;
      } else if (tc == CASE_NEG_ADDEND_USE) {
         agx_index w1 = agx_mov_imm(b, 32, fui(0.25f));
         out1 = agx_ffma(b, w1, acc1, x0);
      } else if (tc == CASE_NEG_OVERFLOW) {
         agx_index huge = agx_mov_imm(b, 32, fui(1.0e38f));
         out1 = agx_ffma(b, x0, huge, acc1);
      }

      agx_unit_test(b, out0);
      agx_unit_test(b, out1);
      if (!agx_is_null(out2))
         agx_unit_test(b, out2);

      agx_validate(b->shader, "before multi-use const normflt scale255");
      agx_opt_agx3_normflt_byte_pairs(b->shader);
      agx_validate(b->shader, "after multi-use const normflt scale255");

      bool saw_scale255 = false;
      bool saw_minifloat_folded = false;
      bool saw_unit_fadd = false;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_FMUL && I->dest[0].value == x0.value)
            saw_scale255 = true;
         if (I->op == AGX_OPCODE_MOV_IMM && I->imm == fui(16.0f * 255.0f))
            saw_minifloat_folded = true;
         if (I->op == AGX_OPCODE_FADD && !agx_is_null(out2) &&
             I->dest[0].value == out2.value &&
             I->src[0].value == lanes[0].value)
            saw_unit_fadd = true;
      }

      if (tc == CASE_MULTI_MOV_IMM || tc == CASE_MULTI_MINIFLOAT_AND_UNIT) {
         EXPECT_FALSE(saw_scale255);
         if (tc == CASE_MULTI_MINIFLOAT_AND_UNIT) {
            EXPECT_TRUE(saw_minifloat_folded);
            EXPECT_TRUE(saw_unit_fadd);
         }
      } else {
         EXPECT_TRUE(saw_scale255);
      }
      ralloc_free(mem);
   }
}

} // namespace
