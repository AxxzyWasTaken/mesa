/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "agx_compile.h"

TEST(NativeForms, AGX3CCollectSplitFoldingFeedsRegisterAllocator)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_shader_info info = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   b->shader->key = &key;
   b->shader->out = &info;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index x = agx_mov_imm(b, 32, 0x11111111u);
   agx_index y = agx_mov_imm(b, 32, 0x22222222u);
   agx_index pair = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *collect = agx_collect_to(b, pair, 2);
   collect->src[0] = x;
   collect->src[1] = y;
   agx_instr *split = agx_split(b, 2, pair);
   split->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   split->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
   agx_index sum = agx_iadd(b, split->dest[0], split->dest[1], 0);
   agx_unit_test(b, sum);

   ASSERT_TRUE(agx_opt_collect_split(b->shader));
   agx_dce(b->shader, true);
   agx_foreach_instr_global(b->shader, I) {
      EXPECT_NE(I->op, AGX_OPCODE_COLLECT);
      EXPECT_NE(I->op, AGX_OPCODE_SPLIT);
   }
   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   ralloc_free(mem);
}

TEST(NativeForms, FragmentTrialCountsKilledVectorSplitOnce)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_context *ctx = b->shader;
   ctx->key = &key;
   ctx->stage = MESA_SHADER_FRAGMENT;

   agx_index result = agx_vec_temp(ctx, AGX_SIZE_32, 4);
   agx_device_load_to(b, result, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                      AGX_FORMAT_I32, 0xf, 0, false);
   agx_instr *split = agx_split(b, 4, result);
   for (unsigned i = 0; i < 4; ++i)
      split->dest[i] = agx_temp(ctx, AGX_SIZE_32);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, split->dest[i]);

   agx_compute_liveness(ctx);
   ASSERT_TRUE(split->src[0].kill);
   const unsigned base = agx_calc_register_demand(ctx, false);
   ctx->occupancy_remat_cap = 128;
   EXPECT_EQ(agx_calc_register_demand(ctx, false), base - 8);

   /* A second use of the vector requires distinct registers for its lanes. */
   agx_unit_test(b, result);
   agx_compute_liveness(ctx);
   ASSERT_FALSE(split->src[0].kill);
   EXPECT_EQ(agx_calc_register_demand(ctx, false), base);
   ralloc_free(mem);
}

TEST(NativeForms, Agx3cPrivateTexCoordsParity)
{
   const enum agx_chip agx3c_chips[] = {
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G17C,
      AGX_CHIP_G17D,
      AGX_CHIP_G18G,
   };
   for (enum agx_chip chip : agx3c_chips) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_FRAGMENT;
      ctx->allocated_vec = _mesa_hash_table_u64_create(ctx);

      agx_index u = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index v = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *collect = agx_collect_to(b, coords, 2);
      collect->src[0] = u;
      collect->src[1] = v;

      agx_instr *s0 = agx_texture_sample_to(
         b, agx_vec_temp(ctx, AGX_SIZE_32, 4), coords, agx_zero(), agx_zero(),
         agx_immediate(0), agx_immediate(0), agx_zero(), AGX_DIM_2D,
         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false, AGX_GATHER_NONE,
         false);
      agx_instr *s1 = agx_texture_sample_to(
         b, agx_vec_temp(ctx, AGX_SIZE_32, 4), coords, agx_zero(), agx_zero(),
         agx_immediate(1), agx_immediate(0), agx_zero(), AGX_DIM_2D,
         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false, AGX_GATHER_NONE,
         false);
      agx_unit_test(b, s0->dest[0]);
      agx_unit_test(b, s1->dest[0]);

      EXPECT_TRUE(agx3c_private_tex_coords(ctx)) << agx_chip_name(chip);
      EXPECT_NE(s0->src[0].value, coords.value) << agx_chip_name(chip);
      EXPECT_EQ(s1->src[0].value, coords.value) << agx_chip_name(chip);
      EXPECT_NE(s0->src[0].value, s1->src[0].value) << agx_chip_name(chip);
      ralloc_free(mem);
   }

   const enum agx_chip non_agx3c_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (enum agx_chip chip : non_agx3c_chips) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->stage = MESA_SHADER_FRAGMENT;
      ctx->allocated_vec = _mesa_hash_table_u64_create(ctx);

      agx_index u = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index v = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(ctx, AGX_SIZE_32, 2);
      agx_instr *collect = agx_collect_to(b, coords, 2);
      collect->src[0] = u;
      collect->src[1] = v;

      agx_instr *s0 = agx_texture_sample_to(
         b, agx_vec_temp(ctx, AGX_SIZE_32, 4), coords, agx_zero(), agx_zero(),
         agx_immediate(0), agx_immediate(0), agx_zero(), AGX_DIM_2D,
         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false, AGX_GATHER_NONE,
         false);
      agx_instr *s1 = agx_texture_sample_to(
         b, agx_vec_temp(ctx, AGX_SIZE_32, 4), coords, agx_zero(), agx_zero(),
         agx_immediate(1), agx_immediate(0), agx_zero(), AGX_DIM_2D,
         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false, AGX_GATHER_NONE,
         false);
      agx_unit_test(b, s0->dest[0]);
      agx_unit_test(b, s1->dest[0]);

      EXPECT_FALSE(agx3c_private_tex_coords(ctx)) << agx_chip_name(chip);
      EXPECT_EQ(s0->src[0].value, coords.value) << agx_chip_name(chip);
      EXPECT_EQ(s1->src[0].value, coords.value) << agx_chip_name(chip);
      ralloc_free(mem);
   }
}
