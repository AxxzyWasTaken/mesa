/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

namespace {

agx_builder *
make_g18g_compute(void *mem, agx_shader_key *key)
{
   agx_builder *b = agx_test_builder(mem);
   *key = (agx_shader_key){};
   key->dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key->dev.chip = AGX_CHIP_G18G;
   key->dev.emit_agx3d = true;
   key->has_scratch = true;
   b->shader->key = key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 64;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;
   b->shader->any_cf = true;
   b->cursor = agx_after_block(agx_start_block(b->shader));
   return b;
}

unsigned
count_reg16_movs(agx_context *ctx)
{
   unsigned n = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV && I->nr_dests == 1 && I->nr_srcs == 1 &&
          I->dest[0].type == AGX_INDEX_REGISTER &&
          I->src[0].type == AGX_INDEX_REGISTER &&
          I->dest[0].size == AGX_SIZE_16 && I->src[0].size == AGX_SIZE_16)
         n++;
   }
   return n;
}

} // namespace

TEST(RASplitPack, PacksLongLivedSingle16BitSplitsUnderPressure)
{
   /* 16 long-lived 16-bit single-dest splits (from 32-bit iadd) plus 42 live
    * 32-bit values have true demand ~100 halves (fits in the 104-half /
    * 1024-thread tier). Without odd-half packing, the 16 splits checkerboard
    * across 16 full 32-bit registers (32 halves) and overflow 104 halves. */
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = make_g18g_compute(mem, &key);

   agx_index base = agx_get_sr(b, 32, AGX_SR_THREAD_INDEX_IN_THREADGROUP);
   agx_index halves[16];
   for (unsigned i = 0; i < 16; ++i) {
      agx_index sum =
         agx_iadd(b, base, agx_immediate(i * 4 + 1), 0);
      agx_instr *sp = agx_split(b, 2, sum);
      halves[i] = agx_temp(b->shader, AGX_SIZE_16);
      sp->dest[0] = halves[i];
      sp->dest[1] = agx_null();
   }

   /* 42 live 32-bit values (84 halves) push peak right against the 104-half
    * occupancy tier ceiling. */
   agx_index wide[42];
   for (unsigned i = 0; i < 42; ++i)
      wide[i] = agx_iadd(b, base, agx_immediate(100 + i), 0);

   agx_instr *uses[16];
   for (unsigned i = 0; i < 16; ++i)
      uses[i] = agx_unit_test(b, halves[i]);
   for (unsigned i = 0; i < 42; ++i)
      agx_unit_test(b, wide[i]);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(b->shader->scratch_size_B, 0u);
   EXPECT_LE(b->shader->max_reg + 1u, 104u);

   unsigned odd_halves = 0;
   for (unsigned i = 0; i < 16; ++i) {
      ASSERT_EQ(uses[i]->src[0].type, AGX_INDEX_REGISTER);
      ASSERT_EQ(uses[i]->src[0].size, AGX_SIZE_16);
      if (uses[i]->src[0].value & 1u)
         odd_halves++;
   }
   EXPECT_GE(odd_halves, 7u);
   EXPECT_GT(count_reg16_movs(b->shader), 0u);

   ralloc_free(mem);
}

TEST(RASplitPack, SkipsPackingWhenLowPressure)
{
   /* Contrasting low-pressure shader: 8 long-lived 16-bit splits with only a
    * handful of 32-bit values (demand ~24 << 104). Must coalesce every split
    * with zero 16-bit mov overhead. */
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = make_g18g_compute(mem, &key);

   agx_index base = agx_get_sr(b, 32, AGX_SR_THREAD_INDEX_IN_THREADGROUP);
   agx_index halves[8];
   for (unsigned i = 0; i < 8; ++i) {
      agx_index sum = agx_iadd(b, base, agx_immediate(i * 4 + 1), 0);
      agx_instr *sp = agx_split(b, 2, sum);
      halves[i] = agx_temp(b->shader, AGX_SIZE_16);
      sp->dest[0] = halves[i];
      sp->dest[1] = agx_null();
   }

   for (unsigned i = 0; i < 8; ++i)
      agx_unit_test(b, halves[i]);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(count_reg16_movs(b->shader), 0u);

   ralloc_free(mem);
}

TEST(RASplitPack, SkipsEphemeralSplitsUnderPressure)
{
   /* Even under high register pressure, ephemeral 16-bit splits killed by the
    * immediately following instruction do not strand their odd mate and must
    * coalesce in place without emitting 16-bit mov copies. */
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = make_g18g_compute(mem, &key);

   agx_index base = agx_get_sr(b, 32, AGX_SR_THREAD_INDEX_IN_THREADGROUP);
   agx_index wide[48];
   for (unsigned i = 0; i < 48; ++i)
      wide[i] = agx_iadd(b, base, agx_immediate(100 + i), 0);

   /* 8 ephemeral single-dest 16-bit splits, each killed immediately. */
   for (unsigned i = 0; i < 8; ++i) {
      agx_index sum = agx_iadd(b, base, agx_immediate(i + 1), 0);
      agx_instr *sp = agx_split(b, 2, sum);
      agx_index h = agx_temp(b->shader, AGX_SIZE_16);
      sp->dest[0] = h;
      sp->dest[1] = agx_null();
      agx_unit_test(b, h);
   }

   for (unsigned i = 0; i < 48; ++i)
      agx_unit_test(b, wide[i]);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(count_reg16_movs(b->shader), 0u);

   ralloc_free(mem);
}

TEST(RASplitPack, PacksHighHalfSingleDestSplit)
{
   /* Single-live-dest split selecting the upper half (_, h = split s32) also
    * packs cleanly into a free half-reg mate and validates RA. */
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = make_g18g_compute(mem, &key);

   agx_index base = agx_get_sr(b, 32, AGX_SR_THREAD_INDEX_IN_THREADGROUP);
   agx_index halves[12];
   for (unsigned i = 0; i < 12; ++i) {
      agx_index sum = agx_iadd(b, base, agx_immediate(i * 4 + 1), 0);
      agx_instr *sp = agx_split(b, 2, sum);
      halves[i] = agx_temp(b->shader, AGX_SIZE_16);
      sp->dest[0] = agx_null();
      sp->dest[1] = halves[i];
   }

   agx_index wide[44];
   for (unsigned i = 0; i < 44; ++i)
      wide[i] = agx_iadd(b, base, agx_immediate(100 + i), 0);

   for (unsigned i = 0; i < 12; ++i)
      agx_unit_test(b, halves[i]);
   for (unsigned i = 0; i < 44; ++i)
      agx_unit_test(b, wide[i]);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(b->shader->scratch_size_B, 0u);
   EXPECT_LE(b->shader->max_reg + 1u, 104u);
   EXPECT_GT(count_reg16_movs(b->shader), 0u);

   ralloc_free(mem);
}

TEST(RASplitPack, SkipsPackingWhenLaterScalar16DefsFillOddHalves)
{
   /* When subsequent 1-half scalar ALU definitions (such as f16 accumulator
    * narrows after matmad16 in f16acc kernels) follow the splits in the same
    * block, RA fills the free odd halves rNh for free without emitting mov1. */
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = make_g18g_compute(mem, &key);

   agx_index base = agx_get_sr(b, 32, AGX_SR_THREAD_INDEX_IN_THREADGROUP);
   agx_index halves[8];
   for (unsigned i = 0; i < 8; ++i) {
      agx_index sum = agx_iadd(b, base, agx_immediate(i * 4 + 1), 0);
      agx_instr *sp = agx_split(b, 2, sum);
      halves[i] = agx_temp(b->shader, AGX_SIZE_16);
      sp->dest[0] = halves[i];
      sp->dest[1] = agx_null();
   }

   /* 40 live 32-bit values push peak near 104 halves, while 8 subsequent
    * 1-half scalar fadd narrows consume the 8 free odd halves for free. */
   agx_index wide[40];
   for (unsigned i = 0; i < 40; ++i)
      wide[i] = agx_iadd(b, base, agx_immediate(100 + i), 0);

   agx_index narrows[8];
   for (unsigned i = 0; i < 8; ++i) {
      narrows[i] = agx_temp(b->shader, AGX_SIZE_16);
      agx_fadd_to(b, narrows[i], wide[i], agx_negzero());
   }

   for (unsigned i = 0; i < 8; ++i)
      agx_unit_test(b, halves[i]);
   for (unsigned i = 0; i < 8; ++i)
      agx_unit_test(b, narrows[i]);
   for (unsigned i = 0; i < 40; ++i)
      agx_unit_test(b, wide[i]);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(b->shader->scratch_size_B, 0u);
   EXPECT_LE(b->shader->max_reg + 1u, 104u);
   EXPECT_EQ(count_reg16_movs(b->shader), 0u);

   ralloc_free(mem);
}

TEST(RASplitPack, DoesNotPackIntoNonSplitScalarMate)
{
   /* A single stranded 16-bit split must not pack into the odd mate of an
    * unrelated non-split 16-bit scalar (e.g. a CF nesting counter or f16
    * scalar value). */
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = make_g18g_compute(mem, &key);

   agx_index base = agx_get_sr(b, 32, AGX_SR_THREAD_INDEX_IN_THREADGROUP);
   agx_index scalar16 = agx_temp(b->shader, AGX_SIZE_16);
   agx_fadd_to(b, scalar16, base, agx_negzero());

   agx_index wide[48];
   for (unsigned i = 0; i < 48; ++i)
      wide[i] = agx_iadd(b, base, agx_immediate(100 + i), 0);

   agx_index sum = agx_iadd(b, base, agx_immediate(1), 0);
   agx_instr *sp = agx_split(b, 2, sum);
   agx_index h = agx_temp(b->shader, AGX_SIZE_16);
   sp->dest[0] = h;
   sp->dest[1] = agx_null();

   agx_unit_test(b, scalar16);
   agx_unit_test(b, h);
   for (unsigned i = 0; i < 48; ++i)
      agx_unit_test(b, wide[i]);
   agx_stop(b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(count_reg16_movs(b->shader), 0u);

   ralloc_free(mem);
}
