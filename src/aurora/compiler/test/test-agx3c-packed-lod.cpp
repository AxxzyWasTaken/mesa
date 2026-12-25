/* SPDX-License-Identifier: MIT */
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <string>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx3_tex_core.h"
#include "agx_test.h"
extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx3_transcode.h"
#include "aurora/isa/disasm.h"
}

TEST(M5PackedLOD, NativeSharedAndLiveLoadWords)
{
   uint8_t out[AGX3_TEX_MAX_LENGTH], len;
   const uint8_t shared[] = {
      0x27,0x02,0x00,0x3a,0x2d,0x00,0xaa,0x02,0x00,0x00,0x40,0x30,0x10,0x00,
   };
   ASSERT_TRUE(agx3_tex_pack_float_lod_m5(6,0,false,true,0,out,&len));
   ASSERT_EQ(len, sizeof(shared));
   EXPECT_EQ(memcmp(out, shared, len), 0);

   /* The device-half value is read again after sampling. Native preserves
    * it and waits its slot8 load directly, without a carrier or fence. */
   const uint8_t live_load[] = {
      0x2f,0x00,0x00,0x9a,0x29,0x00,0xaa,0x02,0x00,0x00,0x40,0x30,0x10,0x00,
   };
   ASSERT_TRUE(agx3_tex_pack_float_lod_m5(16,0,false,false,128,out,&len));
   ASSERT_EQ(len, sizeof(live_load));
   EXPECT_EQ(memcmp(out, live_load, len), 0);
   for (unsigned waits=0; waits<256; ++waits)
      EXPECT_TRUE(agx3_tex_pack_float_lod_m5(16,0,false,false,waits,out,&len));
   EXPECT_FALSE(agx3_tex_pack_float_lod_m5(128,0,false,false,0,out,&len));
   EXPECT_FALSE(agx3_tex_pack_float_lod_m5(16,1,false,false,0,out,&len));
}

TEST(M5PackedLOD, PureProducersShareThroughCSE)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   agx_index half = agx_temp(b->shader, AGX_SIZE_16);
   agx_preload_to(b, half, agx_register(6, AGX_SIZE_16));
   agx_index word[2];
   agx_instr *samples[2];
   for (unsigned i=0; i<2; ++i) {
      word[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_pack_sampler_lod_agx3_to(b, word[i], half);
      agx_index coords = agx_register(8, AGX_SIZE_32);
      coords.channels_m1 = 1;
      agx_index result = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      samples[i] = agx_texture_sample_to(
         b, result, coords, word[i], agx_zero(), agx_immediate(i),
         agx_zero(), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0,
         false, false, false, AGX_GATHER_NONE, false);
      samples[i]->memory_is_packed = true;
      samples[i]->mask = 15;
      agx_unit_test(b, result);
   }
   agx_opt_cse(b->shader);
   agx_dce(b->shader, true);
   unsigned packs = 0;
   agx_foreach_instr_global(b->shader, I)
      packs += I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3;
   EXPECT_EQ(packs, 1u);
   EXPECT_TRUE(agx_is_equiv(samples[0]->src[1], samples[1]->src[1]));
   EXPECT_EQ(samples[0]->src[1].size, AGX_SIZE_32);
   EXPECT_EQ(samples[1]->src[1].size, AGX_SIZE_32);
   ralloc_free(mem);
}

TEST(M5PackedLOD, ReusedWordPublishesWithoutDiscardingFirstUse)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.fs.ignore_tib_dependencies = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   agx_index input = agx_register(6, AGX_SIZE_16);
   input.discard = true;
   agx_pack_sampler_lod_agx3_to(b, agx_register(0, AGX_SIZE_32), input);
   for (unsigned i=0; i<2; ++i) {
      agx_index word = agx_register(0, AGX_SIZE_32);
      word.discard = i == 1;
      agx_index coords = agx_register(8 + i*4, AGX_SIZE_32);
      coords.channels_m1 = 1;
      coords.discard = true;
      agx_index result = agx_register(16 + i*8, AGX_SIZE_32);
      result.channels_m1 = 3;
      agx_instr *I = agx_texture_sample_to(
         b, result, coords, word, agx_zero(), agx_immediate(i),
         agx_zero(), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0,
         false, false, false, AGX_GATHER_NONE, false);
      I->memory_is_packed = true;
      I->mask = 15;
   }
   agx_stop(b);
   util_dynarray bin;
   util_dynarray_init(&bin, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin));
   /* Two independent eight-half groups retain both samples in flight. */
   EXPECT_EQ(b->shader->agx3_staging_halfs, 16u);
   const uint8_t first[] = {0x3b,0x80,0x21,0x04};
   const uint8_t *start = (const uint8_t *)bin.data;
   EXPECT_NE(std::search(start, start+bin.size, std::begin(first),
                        std::end(first)), start+bin.size);
   ralloc_free(mem);
}

TEST(M5PackedLOD, VertexImageReadPublishesCoordinates)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_VERTEX;
   agx_instr *I = agx_alloc_instr(b, AGX_OPCODE_IMAGE_LOAD, 1, 6);
   I->dest[0] = agx_register(16, AGX_SIZE_32);
   I->dest[0].channels_m1 = 3;
   I->src[0] = agx_register(4, AGX_SIZE_32);
   I->src[0].channels_m1 = 1;
   I->src[1] = agx_immediate(0);
   I->src[2] = agx_uniform(4, AGX_SIZE_64);
   I->src[3] = agx_register(24, AGX_SIZE_64);
   I->src[4] = agx_immediate(0);
   I->src[5] = agx_null();
   I->dim = AGX_DIM_2D;
   I->lod_mode = AGX_LOD_MODE_AUTO_LOD;
   I->mask = 15;
   agx_builder_insert(&b->cursor, I);
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &binary));
   EXPECT_TRUE(b->shader->agx3_staging_known);
   EXPECT_EQ(b->shader->agx3_staging_halfs, 4u);
   util_dynarray_fini(&binary);
   ralloc_free(mem);
}

TEST(M5PackedLOD, Bank8MinimumOwnsCompleteStagingRange)
{
   for (bool shadow : {false, true}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.fs.ignore_tib_dependencies = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_index coords = agx_register(8, AGX_SIZE_32);
      coords.channels_m1 = 2;
      agx_index result = agx_register(24, AGX_SIZE_32);
      result.channels_m1 = 3;
      agx_index bias_min = agx_register(0, AGX_SIZE_32);
      agx_index offset = agx_register(16, AGX_SIZE_32);
      offset.channels_m1 = shadow ? 1 : 0;
      agx_instr *I = agx_texture_sample_to(
         b, result, coords, bias_min, agx_zero(), agx_zero(),
         agx_zero(), offset, shadow ? AGX_DIM_2D_ARRAY : AGX_DIM_3D,
         AGX_LOD_MODE_AUTO_LOD_BIAS_MIN, 0, true, shadow, false,
         AGX_GATHER_NONE, false);
      I->mask = shadow ? 1 : 15;
      agx_stop(b);
      util_dynarray binary;
      util_dynarray_init(&binary, mem);
      EXPECT_TRUE(agx3_pack_binary(b->shader, &binary));
      EXPECT_TRUE(b->shader->agx3_staging_known);
      EXPECT_EQ(b->shader->agx3_staging_halfs, 10u);
      util_dynarray_fini(&binary);
      ralloc_free(mem);
   }

}

TEST(M5PackedLOD, LastUseSplitMovesHighHalfIntoSamplerBank)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   agx_shader_info info = {};
   b->shader->out = &info;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index pair = agx_temp(b->shader, AGX_SIZE_32);
   agx_preload_to(b, pair, agx_register(188, AGX_SIZE_32));
   agx_instr *split = agx_split(b, 2, pair);
   split->dest[0] = agx_temp(b->shader, AGX_SIZE_16);
   split->dest[1] = agx_temp(b->shader, AGX_SIZE_16);
   agx_index packed = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *pack = agx_pack_sampler_lod_agx3_to(b, packed, split->dest[0]);
   agx_unit_test(b, split->dest[1]);
   agx_unit_test(b, packed);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_LT(pack->src[0].value, 128u);
   ralloc_free(mem);
}

TEST(M5PackedLOD, LoopInvariantSingleUseScalarLodPacks)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *body = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   body->loop_header = true;
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   agx_index lod = agx_temp(b->shader, AGX_SIZE_16);
   agx_preload_to(b, lod, agx_register(6, AGX_SIZE_16));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));

   b->cursor = agx_after_block(body);
   agx_index result = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *sample = agx_texture_sample_to(
      b, result, coords, lod, agx_zero(), agx_immediate(0), agx_zero(),
      agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0, false, false, false,
      AGX_GATHER_NONE, false);
   sample->mask = 15;
   agx_unit_test(b, result);

   /* Single static use in a uniform loop is still live across the back-edge. */
   agx_lower_uniform_sources(b->shader);

   unsigned packs = 0;
   agx_foreach_instr_global(b->shader, I)
      packs += I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3;
   EXPECT_EQ(packs, 1u);
   EXPECT_TRUE(sample->memory_is_packed);
   EXPECT_EQ(sample->src[1].size, AGX_SIZE_32);
   ralloc_free(mem);

   /* A straight-line killed single-use scalar LOD stays on the direct path. */
   mem = ralloc_context(NULL);
   b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   lod = agx_temp(b->shader, AGX_SIZE_16);
   agx_preload_to(b, lod, agx_register(6, AGX_SIZE_16));
   coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));
   result = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   sample = agx_texture_sample_to(
      b, result, coords, lod, agx_zero(), agx_immediate(0), agx_zero(),
      agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0, false, false, false,
      AGX_GATHER_NONE, false);
   sample->mask = 15;
   agx_unit_test(b, result);

   agx_lower_uniform_sources(b->shader);

   packs = 0;
   agx_foreach_instr_global(b->shader, I)
      packs += I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3;
   EXPECT_EQ(packs, 0u);
   EXPECT_FALSE(sample->memory_is_packed);
   EXPECT_EQ(sample->src[1].size, AGX_SIZE_16);
   ralloc_free(mem);
}

TEST(M5PackedLOD, PostCseMergedScalarLodPacks)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));

   agx_instr *samples[2];
   for (unsigned i = 0; i < 2; ++i) {
      agx_index lod = agx_mov(b, agx_uniform(14, AGX_SIZE_16));
      agx_index result = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      samples[i] = agx_texture_sample_to(
         b, result, coords, lod, agx_zero(), agx_immediate(i), agx_zero(),
         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0, false, false, false,
         AGX_GATHER_NONE, false);
      samples[i]->mask = 15;
      agx_unit_test(b, result);
   }

   /* CSE merges the two single-use copies into one live SSA; the follow-up
    * lowering must pack both samples and share one producer in the block. */
   agx_opt_cse(b->shader);
   agx3_lower_m5_live_scalar_lods(b->shader);

   unsigned packs = 0;
   agx_foreach_instr_global(b->shader, I)
      packs += I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3;
   EXPECT_EQ(packs, 1u);
   EXPECT_TRUE(samples[0]->memory_is_packed);
   EXPECT_TRUE(samples[1]->memory_is_packed);
   EXPECT_TRUE(agx_is_equiv(samples[0]->src[1], samples[1]->src[1]));
   EXPECT_EQ(samples[0]->src[1].size, AGX_SIZE_32);
   ralloc_free(mem);
}

/* Instruction selection keeps a txl at level zero explicit wherever the native
 * form is the immediate level. In AGX3 fragment shaders that is level(0.0):
 * the implicit form would take the level from the derivatives. */
TEST(M5PackedLOD, LevelZeroIsExplicitWhereNative)
{
   agx_device_key m5 = {};
   m5.encoding = AGX_ISA_ENCODING_AGX3C;
   m5.chip = AGX_CHIP_G17S;
   agx_device_key g17p = {};
   g17p.encoding = AGX_ISA_ENCODING_AGX3B;
   g17p.chip = AGX_CHIP_G17P;
   agx_device_key g13 = {};
   g13.encoding = AGX_ISA_ENCODING_AGX2;
   g13.chip = AGX_CHIP_G13G;

   EXPECT_TRUE(agx_level_zero_is_explicit(&m5, MESA_SHADER_FRAGMENT, nir_texop_txl));
   EXPECT_TRUE(agx_level_zero_is_explicit(&g17p, MESA_SHADER_FRAGMENT, nir_texop_txl));
   EXPECT_TRUE(agx_level_zero_is_explicit(&m5, MESA_SHADER_VERTEX, nir_texop_txl));
   EXPECT_TRUE(agx_level_zero_is_explicit(&g17p, MESA_SHADER_VERTEX, nir_texop_txl));
   EXPECT_TRUE(agx_level_zero_is_explicit(&m5, MESA_SHADER_COMPUTE, nir_texop_txf));
   EXPECT_TRUE(agx_level_zero_is_explicit(&g13, MESA_SHADER_FRAGMENT, nir_texop_txl));
   /* Fragment texel fetches on AGX2/AGX3B/AGX3C, the other AGX2 stages, and
    * samples that have no explicit level. */
   EXPECT_FALSE(agx_level_zero_is_explicit(&m5, MESA_SHADER_FRAGMENT, nir_texop_txf));
   EXPECT_FALSE(agx_level_zero_is_explicit(&g17p, MESA_SHADER_FRAGMENT, nir_texop_txf));
   EXPECT_FALSE(agx_level_zero_is_explicit(&g13, MESA_SHADER_FRAGMENT, nir_texop_txf));
   EXPECT_FALSE(agx_level_zero_is_explicit(&g13, MESA_SHADER_VERTEX, nir_texop_txl));
   EXPECT_FALSE(agx_level_zero_is_explicit(&m5, MESA_SHADER_FRAGMENT, nir_texop_tex));
   EXPECT_FALSE(agx_level_zero_is_explicit(&m5, MESA_SHADER_FRAGMENT, nir_texop_txb));
}

/* An AGX3 fragment sample at explicit level 0 packs as the immediate-level
 * form, f139 = 2 with a zero level in f29 (the native compiler's level(0.0));
 * the implicit form it replaces is f139 = 0. Covers both colour and depth
 * comparison samples on AGX3B and AGX3C. */
TEST(M5PackedLOD, FragmentLevelZeroPacksAsTheImmediateLevel)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (bool shadow : {false, true}) {
         for (bool explicit_level : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "enc=" << enc << " shadow=" << shadow
                         << " explicit=" << explicit_level);
            void *mem = ralloc_context(NULL);
            agx_builder *b = agx_test_builder(mem);
            agx_shader_key key = {};
            key.dev.encoding = enc;
            key.dev.chip = enc == AGX_ISA_ENCODING_AGX3C ? AGX_CHIP_G17S
                                                         : AGX_CHIP_G17P;
            key.fs.ignore_tib_dependencies = true;
            b->shader->key = &key;
            b->shader->stage = MESA_SHADER_FRAGMENT;
            agx_index coords = agx_register(8, AGX_SIZE_32);
            coords.channels_m1 = 1;
            agx_index result = agx_register(16, AGX_SIZE_32);
            result.channels_m1 = 3;
            agx_index compare = shadow ? agx_register(12, AGX_SIZE_32)
                                       : agx_null();
            agx_instr *I = agx_texture_sample_to(
               b, result, coords, agx_immediate(0), agx_zero(),
               agx_immediate(0), agx_zero(), compare, AGX_DIM_2D,
               explicit_level ? AGX_LOD_MODE_LOD_MIN : AGX_LOD_MODE_AUTO_LOD,
               0, false, shadow, false, AGX_GATHER_NONE, false);
            I->mask = shadow ? 1 : 15;
            agx_stop(b);
            util_dynarray bin;
            util_dynarray_init(&bin, mem);
            ASSERT_TRUE(agx3_pack_binary(b->shader, &bin));

            const agx3_table *tbl =
               enc == AGX_ISA_ENCODING_AGX3C ? &agx3c_table : &agx3b_table;
            const uint8_t *code = (const uint8_t *)bin.data;
            unsigned samples = 0;
            for (size_t off = 0; off < bin.size;) {
               const char *display = NULL;
               const signed len = enc == AGX_ISA_ENCODING_AGX3C
                                     ? agx3c_instr_length(code + off,
                                                          bin.size - off,
                                                          &display)
                                     : agx3b_instr_length(code + off,
                                                          bin.size - off,
                                                          &display);
               ASSERT_GT(len, 0);
               uint64_t f[AGX3_MAX_FIELDS] = {};
               if (agx3_decode(tbl, code + off, (unsigned)len, AGX3_MN_smp,
                               f) >= 0) {
                  EXPECT_EQ(f[139], explicit_level ? 2u : 0u);
                  EXPECT_EQ(f[29], 0u);
                  EXPECT_EQ(f[143], shadow ? 1u : 0u);
                  samples++;
               }
               off += (unsigned)len;
            }
            EXPECT_EQ(samples, 1u);
            ralloc_free(mem);
         }
      }
   }
}

TEST(M5PackedLOD, G18GSharedPackedLod2DAnd3DTranscodeAndSkipRelay)
{
   for (bool is_3d : {false, true}) {
      for (bool bias : {false, true}) {
         for (bool binding_desc : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "3d=" << is_3d << " bias=" << bias
                         << " binding_desc=" << binding_desc);
            void *mem = ralloc_context(NULL);
            agx_builder *b = agx_test_builder(mem);
            agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
            key.dev.chip = AGX_CHIP_G18G;
            key.dev.emit_agx3d = true;
            key.fs.ignore_tib_dependencies = true;
            b->shader->key = &key;
            b->shader->stage = MESA_SHADER_FRAGMENT;

            agx_index input = agx_register(6, AGX_SIZE_16);
            input.discard = true;
            agx_pack_sampler_lod_agx3_to(b, agx_register(0, AGX_SIZE_32), input);

            for (unsigned i = 0; i < 2; ++i) {
               agx_index word = agx_register(0, AGX_SIZE_32);
               word.discard = (i == 1);
               agx_index coords = agx_register(8 + i * 8, AGX_SIZE_32);
               coords.channels_m1 = is_3d ? 2 : 1;
               coords.discard = true;
               agx_index result = agx_register(24 + i * 8, AGX_SIZE_32);
               result.channels_m1 = 3;
               agx_index tex = binding_desc ? agx_uniform(4, AGX_SIZE_64)
                                            : agx_immediate(i);
               agx_index smp = binding_desc ? agx_uniform(8, AGX_SIZE_64)
                                            : agx_zero();
               agx_instr *I = agx_texture_sample_to(
                  b, result, coords, word, agx_zero(), tex, smp, agx_null(),
                  is_3d ? AGX_DIM_3D : AGX_DIM_2D,
                  bias ? AGX_LOD_MODE_AUTO_LOD_BIAS : AGX_LOD_MODE_LOD_MIN,
                  0, false, false, false, AGX_GATHER_NONE, false);
               I->memory_is_packed = true;
               I->mask = 15;
            }
            agx_stop(b);

            util_dynarray bin;
            util_dynarray_init(&bin, mem);
            ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
               << agx3_last_pack_refusal();
            const char *why = NULL;
            unsigned fail_off = 0;
            ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
               << (why ? why : "?") << " at " << fail_off;

            /* One shared pack_smpir and two SMPs, with rotated blocks at
             * slot 1 (bank 0 -> level word at 4) and slot 2 (bank 8 -> 12).
             * No g17g_lod_relay register should be reserved above r19 (39). */
            EXPECT_LE(b->shader->max_reg, 39u);
            const uint8_t *code = (const uint8_t *)bin.data;
            unsigned packs = 0, samples = 0, lod_copies = 0;
            bool saw_bank4_cache = false, saw_bank12_discard = false;
            for (size_t off = 0; off < bin.size;) {
               const char *display = NULL;
               const signed len =
                  agx3d_instr_length(code + off, bin.size - off, &display);
               ASSERT_GT(len, 0);
               uint64_t f[AGX3_MAX_FIELDS] = {};
               if (agx3_decode(&agx3d_table, code + off, (unsigned)len,
                               AGX3_MN_pack_smpir, f) >= 0) {
                  packs++;
               } else if (agx3_decode(&agx3d_table, code + off, (unsigned)len,
                                      AGX3_MN_smp, f) >= 0) {
                  samples++;
               } else if (agx3_decode(&agx3d_table, code + off, (unsigned)len,
                                      AGX3_MN_copy, f) >= 0 &&
                          f[9] == 5 && f[16] == 0) {
                  lod_copies++;
                  if (f[5] == 4 && f[25] == 1 && f[27] == 0)
                     saw_bank4_cache = true;
                  if (f[5] == 12 && f[25] == 0 && f[27] == 1)
                     saw_bank12_discard = true;
               }
               off += (unsigned)len;
            }
            EXPECT_EQ(packs, 1u);
            EXPECT_EQ(samples, 2u);
            EXPECT_EQ(lod_copies, 2u);
            EXPECT_TRUE(saw_bank4_cache);
            EXPECT_TRUE(saw_bank12_discard);
            util_dynarray_fini(&bin);
            ralloc_free(mem);
         }
      }
   }
}

/* Two in-flight plain 2D samples with a level or bias each, in a program that
 * uses registers past half 126, so that no relay fits below half 128. */
TEST(M5PackedLOD, G18GPlainSamplesStageTheirLevelWithoutARelay)
{
   for (bool bias : {false, true}) {
      for (bool live : {false, true}) {
         SCOPED_TRACE(::testing::Message() << "bias=" << bias
                                           << " live=" << live);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
         key.dev.chip = AGX_CHIP_G18G;
         key.dev.emit_agx3d = true;
         key.fs.ignore_tib_dependencies = true;
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         b->shader->max_reg = 159;

         for (unsigned i = 0; i < 2; ++i) {
            agx_index lod = agx_register(6 + i, AGX_SIZE_16);
            lod.discard = !live;
            agx_index coords = agx_register(8 + i * 8, AGX_SIZE_32);
            coords.channels_m1 = 1;
            coords.discard = true;
            agx_index result = agx_register(24 + i * 8, AGX_SIZE_32);
            result.channels_m1 = 3;
            agx_instr *I = agx_texture_sample_to(
               b, result, coords, lod, agx_zero(), agx_immediate(i),
               agx_zero(), agx_null(), AGX_DIM_2D,
               bias ? AGX_LOD_MODE_AUTO_LOD_BIAS : AGX_LOD_MODE_LOD_MIN, 0,
               false, false, false, AGX_GATHER_NONE, false);
            I->mask = 15;
         }
         agx_stop(b);

         util_dynarray bin;
         util_dynarray_init(&bin, mem);

         /* Direct staging consumes its source, so a live one needs the relay. */
         if (live) {
            EXPECT_FALSE(agx3_pack_binary(b->shader, &bin));
            ralloc_free(mem);
            continue;
         }

         ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
            << agx3_last_pack_refusal();
         EXPECT_EQ(b->shader->max_reg, 159u);
         const char *why = NULL;
         unsigned fail_off = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
            << (why ? why : "?") << " at " << fail_off;

         /* Each level goes to word 4 of the block of its sample's slot. */
         const uint8_t *code = (const uint8_t *)bin.data;
         unsigned packs = 0;
         for (size_t off = 0; off < bin.size;) {
            const char *display = NULL;
            const signed len =
               agx3d_instr_length(code + off, bin.size - off, &display);
            ASSERT_GT(len, 0);
            uint64_t f[AGX3_MAX_FIELDS] = {};
            if (agx3_decode(&agx3d_table, code + off, (unsigned)len,
                            AGX3_MN_pack_smpir, f) >= 0) {
               EXPECT_EQ(f[5], 4u + 8u * packs);
               EXPECT_EQ(f[9], 5u);
               EXPECT_EQ(f[16], 6u + packs);
               EXPECT_EQ(f[27], 1u);
               packs++;
            }
            off += (unsigned)len;
         }
         EXPECT_EQ(packs, 2u);
         ralloc_free(mem);
      }
   }
}

TEST(M5PackedLOD, G18GLoopInvariantAndPostCseScalarLodPacks)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;

   /* Loop-invariant single-use scalar LOD packs on G18G. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->any_cf = true;

      agx_block *entry = agx_start_block(b->shader);
      agx_block *body = agx_test_block(b->shader);
      agx_block *exit = agx_test_block(b->shader);
      body->loop_header = true;
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, body);
      agx_block_add_successor(body, exit);

      b->cursor = agx_after_block(entry);
      agx_index lod = agx_temp(b->shader, AGX_SIZE_16);
      agx_preload_to(b, lod, agx_register(6, AGX_SIZE_16));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));

      b->cursor = agx_after_block(body);
      agx_index result = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *sample = agx_texture_sample_to(
         b, result, coords, lod, agx_zero(), agx_immediate(0), agx_zero(),
         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0, false, false, false,
         AGX_GATHER_NONE, false);
      sample->mask = 15;
      agx_unit_test(b, result);

      agx_lower_uniform_sources(b->shader);

      unsigned packs = 0;
      agx_foreach_instr_global(b->shader, I)
         packs += I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3;
      EXPECT_EQ(packs, 1u);
      EXPECT_TRUE(sample->memory_is_packed);
      EXPECT_EQ(sample->src[1].size, AGX_SIZE_32);
      ralloc_free(mem);
   }

   /* Straight-line killed single-use scalar LOD stays unpacked on G18G. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_index lod = agx_temp(b->shader, AGX_SIZE_16);
      agx_preload_to(b, lod, agx_register(6, AGX_SIZE_16));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));
      agx_index result = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *sample = agx_texture_sample_to(
         b, result, coords, lod, agx_zero(), agx_immediate(0), agx_zero(),
         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0, false, false, false,
         AGX_GATHER_NONE, false);
      sample->mask = 15;
      agx_unit_test(b, result);

      agx_lower_uniform_sources(b->shader);

      unsigned packs = 0;
      agx_foreach_instr_global(b->shader, I)
         packs += I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3;
      EXPECT_EQ(packs, 0u);
      EXPECT_FALSE(sample->memory_is_packed);
      EXPECT_EQ(sample->src[1].size, AGX_SIZE_16);
      ralloc_free(mem);
   }

   /* Post-CSE merged scalar LOD packs once and shares across samples on G18G. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));

      agx_instr *samples[2];
      for (unsigned i = 0; i < 2; ++i) {
         agx_index lod = agx_mov(b, agx_uniform(14, AGX_SIZE_16));
         agx_index result = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         samples[i] = agx_texture_sample_to(
            b, result, coords, lod, agx_zero(), agx_immediate(i), agx_zero(),
            agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0, false, false,
            false, AGX_GATHER_NONE, false);
         samples[i]->mask = 15;
         agx_unit_test(b, result);
      }

      agx_opt_cse(b->shader);
      agx3_lower_m5_live_scalar_lods(b->shader);

      unsigned packs = 0;
      agx_foreach_instr_global(b->shader, I)
         packs += I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3;
      EXPECT_EQ(packs, 1u);
      EXPECT_TRUE(samples[0]->memory_is_packed);
      EXPECT_TRUE(samples[1]->memory_is_packed);
      EXPECT_TRUE(agx_is_equiv(samples[0]->src[1], samples[1]->src[1]));
      ralloc_free(mem);
   }
}

/* Non-G18G AGX3C folds exact constant LODs/biases directly into SMP f29 across
 * compute (2D, 2D_ARRAY, 3D), fragment 2D_ARRAY, and immediate-offset samples,
 * while keeping non-exact values, runtime offsets, shadows, and G18G
 * (emit_agx3d) fail-closed. */
TEST(M5PackedLOD, FoldConstantLodsAcrossComputeArrayAndImmediateOffset)
{
   struct fold_case {
      const char *name;
      mesa_shader_stage stage;
      enum agx_dim dim;
      enum agx_lod_mode mode;
      uint16_t half_bits;
      bool shadow;
      bool offset;
      uint16_t offset_xyz;
      bool pre_packed;
      bool g18g;
      bool expect_fold;
      uint64_t expect_f139;
      uint64_t expect_f29;
   };
   const fold_case cases[] = {
      {"compute 2D txl 2.0", MESA_SHADER_COMPUTE, AGX_DIM_2D,
       AGX_LOD_MODE_LOD_MIN, 0x4000, false, false, 0, false, false, true, 2,
       128},
      {"compute 3D txl 1.5 (pre-packed)", MESA_SHADER_COMPUTE, AGX_DIM_3D,
       AGX_LOD_MODE_LOD_MIN, 0x3e00, false, false, 0, true, false, true, 2, 96},
      {"compute 2D_ARRAY txl 2.0", MESA_SHADER_COMPUTE, AGX_DIM_2D_ARRAY,
       AGX_LOD_MODE_LOD_MIN, 0x4000, false, false, 0, false, false, true, 2,
       128},
      {"fragment 2D_ARRAY txb -0.5", MESA_SHADER_FRAGMENT, AGX_DIM_2D_ARRAY,
       AGX_LOD_MODE_AUTO_LOD_BIAS, 0xb800, false, false, 0, false, false, true,
       1, (uint64_t)(-32 & 0xfff)},
      {"compute 2D txl 1.0 + imm offset", MESA_SHADER_COMPUTE, AGX_DIM_2D,
       AGX_LOD_MODE_LOD_MIN, 0x3c00, false, true, 0x11, false, false, true, 2,
       64},
      {"fragment 2D txb 1.0 + imm offset", MESA_SHADER_FRAGMENT, AGX_DIM_2D,
       AGX_LOD_MODE_AUTO_LOD_BIAS, 0x3c00, false, true, 0x11, false, false,
       true, 1, 64},
      /* Negative / fail-closed cases */
      {"non-exact 0.3 stays unpacked", MESA_SHADER_COMPUTE, AGX_DIM_2D,
       AGX_LOD_MODE_LOD_MIN, 0x34cd, false, false, 0, false, false, false, 0,
       0},
      {"runtime offset does not fold", MESA_SHADER_COMPUTE, AGX_DIM_2D,
       AGX_LOD_MODE_LOD_MIN, 0x4000, false, true, 0, false, false, false, 0, 0},
      {"shadow does not fold", MESA_SHADER_FRAGMENT, AGX_DIM_2D,
       AGX_LOD_MODE_LOD_MIN, 0x4000, true, false, 0, false, false, false, 0, 0},
      {"G18G compute 2D txl 2.0", MESA_SHADER_COMPUTE, AGX_DIM_2D,
       AGX_LOD_MODE_LOD_MIN, 0x4000, false, false, 0, false, true, true, 2,
       128},
      {"G18G compute 3D txl 1.5 (pre-packed)", MESA_SHADER_COMPUTE, AGX_DIM_3D,
       AGX_LOD_MODE_LOD_MIN, 0x3e00, false, false, 0, true, true, true, 2, 96},
      {"G18G compute 2D_ARRAY txl 2.0", MESA_SHADER_COMPUTE, AGX_DIM_2D_ARRAY,
       AGX_LOD_MODE_LOD_MIN, 0x4000, false, false, 0, false, true, true, 2,
       128},
      {"G18G fragment 2D_ARRAY txb -0.5", MESA_SHADER_FRAGMENT,
       AGX_DIM_2D_ARRAY, AGX_LOD_MODE_AUTO_LOD_BIAS, 0xb800, false, false, 0,
       false, true, true, 1, (uint64_t)(-32 & 0xfff)},
      {"G18G fragment 2D txl 1.0 + imm offset", MESA_SHADER_FRAGMENT,
       AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x3c00, false, true, 0x11, false, true,
       true, 2, 64},
      {"G18G compute 2D txl 1.0 + imm offset", MESA_SHADER_COMPUTE,
       AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x3c00, false, true, 0x11, false, true,
       true, 2, 64},
      {"G18G compute 2D_ARRAY txl 1.0 + imm offset", MESA_SHADER_COMPUTE,
       AGX_DIM_2D_ARRAY, AGX_LOD_MODE_LOD_MIN, 0x3c00, false, true, 0x11, false,
       true, true, 2, 64},
      {"G18G runtime offset fails closed", MESA_SHADER_COMPUTE, AGX_DIM_2D,
       AGX_LOD_MODE_LOD_MIN, 0x4000, false, true, 0, false, true, false, 0, 0},
      {"G18G shadow fails closed", MESA_SHADER_FRAGMENT, AGX_DIM_2D,
       AGX_LOD_MODE_LOD_MIN, 0x4000, true, false, 0, false, true, false, 0, 0},
   };

   for (const fold_case &c : cases) {
      SCOPED_TRACE(c.name);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = c.g18g ? AGX_CHIP_G18G : AGX_CHIP_G17S;
      key.dev.emit_agx3d = c.g18g;
      key.fs.ignore_tib_dependencies = true;
      b->shader->key = &key;
      b->shader->stage = c.stage;
      b->shader->nir = nir_shader_create(mem, c.stage, &agx_nir_options);

      const unsigned ncoords =
         (c.dim == AGX_DIM_2D_ARRAY || c.dim == AGX_DIM_3D) ? 3 : 2;
      agx_index coord_ch[3];
      for (unsigned i = 0; i < ncoords; ++i)
         coord_ch[i] = agx_preload(b, agx_register(8 + 2 * i, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, ncoords);
      agx_instr *collect = agx_collect_to(b, coords, ncoords);
      for (unsigned i = 0; i < ncoords; ++i)
         collect->src[i] = coord_ch[i];
      agx_index lod = agx_mov_imm(b, 16, c.half_bits);
      if (c.pre_packed) {
         agx_index packed = agx_temp(b->shader, AGX_SIZE_32);
         agx_pack_sampler_lod_agx3_to(b, packed, lod);
         lod = packed;
      }
      agx_index cmp_off = agx_null();
      if (c.shadow) {
         cmp_off = agx_temp(b->shader, AGX_SIZE_32);
         agx_preload_to(b, cmp_off, agx_register(16, AGX_SIZE_32));
      } else if (c.offset) {
         cmp_off = c.offset_xyz ? agx_immediate32(c.offset_xyz)
                                : agx_preload(b, agx_register(16, AGX_SIZE_32));
      }

      agx_index res = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *I = agx_texture_sample_to(
         b, res, coords, lod, agx_zero(), agx_immediate(0), agx_immediate(0),
         cmp_off, c.dim, c.mode, c.shadow ? 1 : 15, c.offset, c.shadow, false,
         AGX_GATHER_NONE, false);
      I->offset_xyz = c.offset_xyz;
      I->memory_is_packed = c.pre_packed;
      agx_device_store(b, res, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                       AGX_FORMAT_I32, c.shadow ? 1 : 15, 0, false);
      agx_stop(b);

      agx_lower_uniform_sources(b->shader);
      agx_dce(b->shader, true);

      if (c.expect_fold) {
         ASSERT_EQ(I->src[1].type, AGX_INDEX_IMMEDIATE);
         EXPECT_FALSE(I->memory_is_packed);
         unsigned packs = 0;
         agx_foreach_instr_global(b->shader, J)
            packs += J->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3;
         EXPECT_EQ(packs, 0u);

         /* Pack and verify decoded AGX3C SMP immediate-LOD fields. */
         agx_validate(b->shader, "agx3c folded constant lod");
         agx_ra(b->shader);
         ASSERT_FALSE(b->shader->ra_failed);
         agx_lower_pseudo(b->shader);
         util_dynarray bin = UTIL_DYNARRAY_INIT;
         ASSERT_TRUE(agx3_pack_binary(b->shader, &bin))
            << agx3_last_pack_refusal();
         if (c.g18g) {
            const char *why = NULL;
            unsigned fail_off = 0;
            ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_off))
               << (why ? why : "?") << " at " << fail_off;
         }
         const uint8_t *code = (const uint8_t *)bin.data;
         unsigned smps = 0;
         for (size_t off = 0; off < bin.size;) {
            const signed len =
               c.g18g ? agx3d_instr_length(code + off, bin.size - off, NULL)
                      : agx3c_instr_length(code + off, bin.size - off, NULL);
            ASSERT_GT(len, 0);
            uint64_t f[AGX3_MAX_FIELDS] = {0};
            if (agx3_decode(c.g18g ? &agx3d_table : &agx3c_table, code + off,
                            len, AGX3_MN_smp, f) >= 0) {
               EXPECT_EQ(f[139], c.expect_f139);
               EXPECT_EQ(f[29], c.expect_f29);
               if (c.offset_xyz) {
                  EXPECT_EQ(f[51], 1u);
                  EXPECT_EQ(f[43], c.offset_xyz);
               }
               smps++;
            }
            off += len;
         }
         EXPECT_EQ(smps, 1u);
         util_dynarray_fini(&bin);
      } else {
         EXPECT_EQ(I->src[1].type, AGX_INDEX_NORMAL);
      }

      ralloc_free(mem);
   }
}
