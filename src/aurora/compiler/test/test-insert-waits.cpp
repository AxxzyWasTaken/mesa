/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <chrono>
#include <string>
#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

static unsigned
count_waits_before(agx_block *block, agx_instr *stop)
{
   unsigned waits = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I == stop)
         break;
      if (I->op == AGX_OPCODE_WAIT)
         waits++;
   }
   return waits;
}

class InsertWaits : public testing::Test {
 protected:
   InsertWaits() { mem_ctx = ralloc_context(NULL); }
   ~InsertWaits() { ralloc_free(mem_ctx); }
   void *mem_ctx;
};

TEST_F(InsertWaits, ReorderableDeviceLoadStaysInFlightAcrossThreadgroupBarrier)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_block *blk = agx_start_block(b->shader);

   agx_index addr = agx_register(0, AGX_SIZE_64);
   agx_index off = agx_register(4, AGX_SIZE_32);
   agx_index dst = agx_register(6, AGX_SIZE_32);
   agx_index sum = agx_register(8, AGX_SIZE_32);

   agx_instr *ld =
      agx_device_load_to(b, dst, addr, off, AGX_FORMAT_I32, 0x1, 0, 0);
   ld->memory_can_reorder = true;
   agx_instr *barrier = agx_threadgroup_barrier(b);
   agx_instr *use = agx_iadd_to(b, sum, dst, off, 0);

   agx_insert_waits(b->shader);

   EXPECT_EQ(count_waits_before(blk, barrier), 0u);
   EXPECT_EQ(count_waits_before(blk, use), 1u);
}

TEST_F(InsertWaits, NonReorderableDeviceLoadDrainsAtThreadgroupBarrier)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_block *blk = agx_start_block(b->shader);

   agx_index addr = agx_register(0, AGX_SIZE_64);
   agx_index off = agx_register(4, AGX_SIZE_32);
   agx_index dst = agx_register(6, AGX_SIZE_32);
   agx_index sum = agx_register(8, AGX_SIZE_32);

   agx_instr *ld =
      agx_device_load_to(b, dst, addr, off, AGX_FORMAT_I32, 0x1, 0, 0);
   ld->memory_can_reorder = false;
   agx_instr *barrier = agx_threadgroup_barrier(b);
   agx_instr *use = agx_iadd_to(b, sum, dst, off, 0);

   agx_insert_waits(b->shader);

   EXPECT_EQ(count_waits_before(blk, barrier), 1u);
   EXPECT_EQ(count_waits_before(blk, use), 1u);
}

TEST_F(InsertWaits, ReorderableDeviceLoadDrainsAtMemoryBarrier)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_block *blk = agx_start_block(b->shader);

   agx_index addr = agx_register(0, AGX_SIZE_64);
   agx_index off = agx_register(4, AGX_SIZE_32);
   agx_index dst = agx_register(6, AGX_SIZE_32);
   agx_index sum = agx_register(8, AGX_SIZE_32);

   agx_instr *ld =
      agx_device_load_to(b, dst, addr, off, AGX_FORMAT_I32, 0x1, 0, 0);
   ld->memory_can_reorder = true;
   agx_instr *barrier = agx_memory_barrier(b);
   agx_instr *use = agx_iadd_to(b, sum, dst, off, 0);

   agx_insert_waits(b->shader);

   EXPECT_EQ(count_waits_before(blk, barrier), 1u);
   EXPECT_EQ(count_waits_before(blk, use), 1u);
}

static agx_instr *
emit_reg_load(agx_builder *b, unsigned reg_16)
{
   return agx_device_load_to(b, agx_register(reg_16, AGX_SIZE_32),
                             agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                             AGX_FORMAT_I32, 1, 0, false);
}

static unsigned
count_waits_before_first_alu(agx_block *blk)
{
   unsigned waits = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_WAIT)
         waits++;
      else if (I->op != AGX_OPCODE_DEVICE_LOAD)
         break;
   }
   return waits;
}

TEST_F(InsertWaits, SmartWaitsAvoidsMidBurstOverflowOnG14X)
{
   auto build_case = [&](enum agx_chip chip, mesa_shader_stage stage) {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->stage = stage;
      struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
      key->dev.chip = chip;
      b->shader->key = key;

      emit_reg_load(b, 0);
      for (unsigned i = 0; i < 8; ++i)
         emit_reg_load(b, 2 + 2 * i);
      emit_reg_load(b, 18);
      emit_reg_load(b, 20);

      agx_iadd_to(b, agx_register(30, AGX_SIZE_32),
                  agx_register(0, AGX_SIZE_32), agx_register(18, AGX_SIZE_32), 0);
      agx_iadd_to(b, agx_register(32, AGX_SIZE_32),
                  agx_register(30, AGX_SIZE_32), agx_register(20, AGX_SIZE_32), 0);

      for (unsigned i = 0; i < 70; ++i) {
         agx_iadd_to(b, agx_register(34, AGX_SIZE_32),
                     agx_register(34, AGX_SIZE_32), agx_immediate(1), 0);
      }

      for (unsigned i = 0; i < 8; ++i) {
         agx_iadd_to(b, agx_register(34, AGX_SIZE_32),
                     agx_register(34, AGX_SIZE_32),
                     agx_register(2 + 2 * i, AGX_SIZE_32), 0);
      }

      agx_insert_waits(b->shader);
      return b->shader;
   };

   agx_context *g13g = build_case(AGX_CHIP_G13G, MESA_SHADER_COMPUTE);
   agx_context *g13x = build_case(AGX_CHIP_G13X, MESA_SHADER_COMPUTE);
   agx_context *g14g = build_case(AGX_CHIP_G14G, MESA_SHADER_COMPUTE);
   agx_context *g14x = build_case(AGX_CHIP_G14X, MESA_SHADER_COMPUTE);
   agx_context *frag = build_case(AGX_CHIP_G14X, MESA_SHADER_FRAGMENT);
   agx_context *g13g_frag = build_case(AGX_CHIP_G13G, MESA_SHADER_FRAGMENT);
   agx_context *g13g_vert = build_case(AGX_CHIP_G13G, MESA_SHADER_VERTEX);
   agx_context *g15s_frag = build_case(AGX_CHIP_G15S, MESA_SHADER_FRAGMENT);

   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g13g)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g13x)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g14g)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g14x)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(frag)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g13g_frag)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g13g_vert)), 1u);
   EXPECT_TRUE(agx_shader_equal(g13g, g14x));
   EXPECT_TRUE(agx_shader_equal(g13x, g14x));
   EXPECT_TRUE(agx_shader_equal(g14g, g14x));
   EXPECT_TRUE(agx_shader_equal(frag, g13g_frag));
   EXPECT_TRUE(agx_shader_equal(g13g_vert, g13g_frag));
   EXPECT_GE(count_waits_before_first_alu(agx_start_block(g15s_frag)), 2u);
}

TEST_F(InsertWaits, SmartWaitsProtectsEarlierConsumerFromSlowerTexOp)
{
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      SCOPED_TRACE(stage);
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->stage = stage;
      struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
      key->dev.chip = AGX_CHIP_G13G;
      b->shader->key = key;
      agx_block *blk = agx_start_block(b->shader);

      agx_index coords = agx_register(40, AGX_SIZE_32);
      coords.channels_m1 = 1;

      /* ld0 is consumed immediately (early), ld1 is consumed later, and a newly
       * issued slower texture_sample is consumed in between: the texture op
       * must join ld1's slot rather than pulling ld0's earlier consumer onto
       * the slower texture op. */
      agx_instr *ld0 = emit_reg_load(b, 0);
      agx_instr *ld1 = emit_reg_load(b, 2);
      agx_instr *tex = agx_texture_sample_to(
         b, agx_register(8, AGX_SIZE_32), coords, agx_immediate(0),
         agx_immediate(0), agx_immediate(0), agx_immediate(0), agx_null(),
         AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1, false, false, false,
         AGX_GATHER_NONE, false);

      agx_instr *use0 = agx_iadd_to(b, agx_register(20, AGX_SIZE_32),
                                    agx_register(0, AGX_SIZE_32),
                                    agx_immediate(1), 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_iadd_to(b, agx_register(22, AGX_SIZE_32),
                     agx_register(22, AGX_SIZE_32), agx_immediate(1), 0);
      }
      agx_instr *use_tex = agx_iadd_to(b, agx_register(24, AGX_SIZE_32),
                                       agx_register(8, AGX_SIZE_32),
                                       agx_immediate(1), 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_iadd_to(b, agx_register(22, AGX_SIZE_32),
                     agx_register(22, AGX_SIZE_32), agx_immediate(1), 0);
      }
      agx_iadd_to(b, agx_register(26, AGX_SIZE_32),
                  agx_register(2, AGX_SIZE_32), agx_immediate(1), 0);

      agx_insert_waits(b->shader);

      EXPECT_NE(ld0->scoreboard, ld1->scoreboard);
      EXPECT_EQ(tex->scoreboard, ld1->scoreboard);
      EXPECT_EQ(count_waits_before(blk, use0), 1u);
      EXPECT_EQ(count_waits_before(blk, use_tex), 2u);
   }
}

TEST_F(InsertWaits, SmartWaitsLinearOnLongIndependentLoadBlock)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->stage = MESA_SHADER_COMPUTE;
   struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
   key->dev.chip = AGX_CHIP_G14X;
   b->shader->key = key;

   const unsigned num_loads = 512;
   for (unsigned i = 0; i < num_loads; ++i) {
      unsigned reg = (i % 64) * 2;
      emit_reg_load(b, reg);
      for (unsigned k = 0; k < 3; ++k) {
         agx_iadd_to(b, agx_register(140, AGX_SIZE_32),
                     agx_register(140, AGX_SIZE_32), agx_immediate(1), 0);
      }
   }
   for (unsigned r = 0; r < 64; ++r) {
      agx_iadd_to(b, agx_register(142, AGX_SIZE_32),
                  agx_register(142, AGX_SIZE_32),
                  agx_register(r * 2, AGX_SIZE_32), 0);
   }

   auto t0 = std::chrono::steady_clock::now();
   agx_insert_waits(b->shader);
   auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();

   EXPECT_LT(elapsed_ms, 200);

   unsigned pending[2] = {0, 0};
   unsigned total_waits = 0;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I->op == AGX_OPCODE_WAIT) {
         pending[I->scoreboard] = 0;
         total_waits++;
      } else if (I->op == AGX_OPCODE_DEVICE_LOAD) {
         pending[I->scoreboard]++;
         EXPECT_LE(pending[I->scoreboard], 8u);
      }
   }
   EXPECT_GT(total_waits, 0u);
}

enum class SampleCase { Independent, Dependent, Full, Boundary };

static void
check_masked_sample(void *mem_ctx, SampleCase scenario)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem_ctx, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   /* The coordinates die at the sample. Replacing them with its result
    * lets the floor overwrite the unused Y channel while X is pending.
    *
    * At the boundary, keep h0..95 live. Demand counts both the coordinates
    * and the result (108 halves). Sharing h96..103 keeps the shader in the
    * 104-half tier.
    */
   bool boundary = scenario == SampleCase::Boundary;
   unsigned base = boundary ? 96 : 0;
   agx_index phys = agx_register(base, AGX_SIZE_32);
   phys.channels_m1 = 1;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, phys);

   /* For a full file, block each remaining aligned vector with a scalar. */
   agx_index live[48];
   unsigned nr_live = boundary ? ARRAY_SIZE(live) :
                      (scenario == SampleCase::Full ? 12 : 1);
   for (unsigned i = 0; i < nr_live; ++i) {
      unsigned reg = boundary ? 2 * i : 8 * (i + 1);
      live[i] = agx_preload(b, agx_register(reg, AGX_SIZE_32));
   }

   agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, tex, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);
   agx_instr *split = agx_split(b, 4, tex);
   split->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned i = 1; i < 4; ++i)
      split->dest[i] = agx_null();

   agx_index tmp = agx_temp(b->shader, AGX_SIZE_32);
   agx_index input =
      scenario == SampleCase::Dependent ? split->dest[0] : live[0];
   agx_instr *alu = agx_floor_to(b, tmp, input);
   agx_instr *use = agx_unit_test(b, split->dest[0]);
   agx_unit_test(b, tmp);
   for (unsigned i = 0; i < nr_live; ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   agx_insert_waits(b->shader);
   agx_block *block = agx_start_block(b->shader);
   bool move = scenario == SampleCase::Independent;
   EXPECT_EQ(count_waits_before(block, alu), move ? 0u : 1u);
   EXPECT_EQ(count_waits_before(block, use), 1u);
   if (!move)
      EXPECT_EQ(use->src[0].value, base);
   EXPECT_LE(b->shader->max_reg + 1, 104u);
}

TEST_F(InsertWaits, MaskedSampleLeavesRoomForIndependentArithmetic)
{
   check_masked_sample(mem_ctx, SampleCase::Independent);
}

TEST_F(InsertWaits, MaskedSampleKeepsFirstFitForImmediateUse)
{
   check_masked_sample(mem_ctx, SampleCase::Dependent);
}

TEST_F(InsertWaits, MaskedSampleKeepsFirstFitWhenFull)
{
   check_masked_sample(mem_ctx, SampleCase::Full);
}

TEST_F(InsertWaits, MaskedSampleKeepsOccupancyAtBoundary)
{
   check_masked_sample(mem_ctx, SampleCase::Boundary);
}

TEST_F(InsertWaits, FragmentBalancesAcrossBothScoreboardSlots)
{
   for (unsigned nr_loads : {16u, 17u}) {
      SCOPED_TRACE(nr_loads);
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->stage = MESA_SHADER_FRAGMENT;
      struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
      key->dev.chip = AGX_CHIP_G14X;
      b->shader->key = key;

      agx_instr *last_ld = NULL;
      for (unsigned i = 0; i < nr_loads; ++i)
         last_ld = emit_reg_load(b, 2 * i);

      agx_index acc = agx_register(60, AGX_SIZE_32);
      for (unsigned i = 0; i < nr_loads; ++i) {
         agx_iadd_to(b, acc, acc, agx_register(2 * i, AGX_SIZE_32), 0);
      }

      agx_insert_waits(b->shader);
      agx_block *blk = agx_start_block(b->shader);

      /* 16 loads fill 8 + 8 across both slots with zero mid-burst stalls;
       * the 17th triggers exactly one overflow wait before issue. */
      EXPECT_EQ(count_waits_before(blk, last_ld), nr_loads <= 16u ? 0u : 1u);

      unsigned pending[2] = {0, 0};
      unsigned total_by_slot[2] = {0, 0};
      agx_foreach_instr_in_block(blk, I) {
         if (I->op == AGX_OPCODE_WAIT) {
            pending[I->scoreboard] = 0;
         } else if (I->op == AGX_OPCODE_DEVICE_LOAD) {
            pending[I->scoreboard]++;
            total_by_slot[I->scoreboard]++;
            EXPECT_LE(pending[I->scoreboard], 8u);
         }
      }
      if (nr_loads == 16u) {
         EXPECT_EQ(total_by_slot[0], 8u);
         EXPECT_EQ(total_by_slot[1], 8u);
      }
   }
}

TEST_F(InsertWaits, TextureAndImageLoadsThreadgroupAndMemoryBarriers)
{
   enum LoadKind { Sample, TexLoad, ImageReorder, ImageAlias };
   for (bool mem_barrier : {false, true}) {
      for (LoadKind kind : {Sample, TexLoad, ImageReorder, ImageAlias}) {
         SCOPED_TRACE(mem_barrier);
         SCOPED_TRACE(kind);
         agx_builder *b = agx_test_builder(mem_ctx);
         agx_block *blk = agx_start_block(b->shader);

         agx_index coords = agx_register(0, AGX_SIZE_32);
         coords.channels_m1 = 1;
         agx_index dst = agx_register(8, AGX_SIZE_32);
         agx_index sum = agx_register(16, AGX_SIZE_32);

         if (kind == Sample) {
            agx_texture_sample_to(b, dst, coords, agx_immediate(0),
                                  agx_immediate(0), agx_immediate(0),
                                  agx_immediate(0), agx_null(), AGX_DIM_2D,
                                  AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                                  false, AGX_GATHER_NONE, false);
         } else if (kind == TexLoad) {
            agx_texture_load_to(b, dst, coords, agx_immediate(0),
                                agx_immediate(0), agx_immediate(0),
                                agx_immediate(0), agx_null(), AGX_DIM_2D,
                                AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
         } else {
            agx_instr *im = agx_image_load_to(
               b, dst, coords, agx_immediate(0), agx_zero(), agx_immediate(0),
               agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
               0x1, false, false, false);
            im->memory_can_reorder = (kind == ImageReorder);
         }

         agx_instr *barrier =
            mem_barrier ? agx_memory_barrier(b) : agx_threadgroup_barrier(b);
         agx_instr *use = agx_iadd_to(b, sum, dst, agx_immediate(1), 0);

         agx_insert_waits(b->shader);

         const bool expect_drain = mem_barrier || kind == ImageAlias;
         EXPECT_EQ(count_waits_before(blk, barrier), expect_drain ? 1u : 0u);
         EXPECT_EQ(count_waits_before(blk, use), 1u);
      }
   }
}

TEST_F(InsertWaits, IsolatesThreadgroupBarrierDrainingAndCrossingSlots)
{
   for (bool smart : {false, true}) {
      SCOPED_TRACE(smart);
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->stage = MESA_SHADER_COMPUTE;
      if (smart) {
         struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
         key->dev.chip = AGX_CHIP_G14X;
         b->shader->key = key;
      }
      agx_block *blk = agx_start_block(b->shader);

      agx_index coords = agx_register(0, AGX_SIZE_32);
      coords.channels_m1 = 1;

      agx_instr *ro0 = emit_reg_load(b, 6);
      ro0->memory_can_reorder = true;
      agx_instr *rw0 = emit_reg_load(b, 8);
      rw0->memory_can_reorder = false;
      agx_instr *tex = agx_texture_load_to(
         b, agx_register(12, AGX_SIZE_32), coords, agx_immediate(0),
         agx_immediate(0), agx_immediate(0), agx_immediate(0), agx_null(),
         AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      agx_instr *rw1 = emit_reg_load(b, 20);
      rw1->memory_can_reorder = false;

      agx_instr *barrier = agx_threadgroup_barrier(b);
      agx_instr *use = agx_iadd_to(b, agx_register(30, AGX_SIZE_32),
                                   agx_register(6, AGX_SIZE_32),
                                   agx_register(12, AGX_SIZE_32), 0);
      agx_iadd_to(b, agx_register(32, AGX_SIZE_32),
                  agx_register(8, AGX_SIZE_32),
                  agx_register(20, AGX_SIZE_32), 0);

      agx_insert_waits(b->shader);

      EXPECT_EQ(ro0->scoreboard, tex->scoreboard);
      EXPECT_EQ(rw0->scoreboard, rw1->scoreboard);
      EXPECT_NE(ro0->scoreboard, rw0->scoreboard);
      /* Only the TG-draining slot waits at THREADGROUP_BARRIER; the read-only
       * slot stays in flight until `use` consumes r6 and r12. */
      EXPECT_EQ(count_waits_before(blk, barrier), 1u);
      EXPECT_EQ(count_waits_before(blk, use), 2u);
   }
}

TEST_F(InsertWaits, ExitBlockDrainsForNoStopAndSampleLoopOnly)
{
   enum ExitMode { OrdinaryStop, NoStop, SampleLoop, NoStopAlreadyConsumed };
   for (ExitMode mode :
        {OrdinaryStop, NoStop, SampleLoop, NoStopAlreadyConsumed}) {
      SCOPED_TRACE(mode);
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->stage = MESA_SHADER_FRAGMENT;
      struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
      key->dev.chip = AGX_CHIP_G13G;
      key->no_stop = (mode == NoStop || mode == NoStopAlreadyConsumed);
      key->fs.inside_sample_loop = (mode == SampleLoop);
      b->shader->key = key;
      agx_block *blk = agx_start_block(b->shader);

      if (mode == NoStopAlreadyConsumed) {
         emit_reg_load(b, 6);
         agx_iadd_to(b, agx_register(8, AGX_SIZE_32),
                     agx_register(6, AGX_SIZE_32), agx_immediate(1), 0);
      } else {
         agx_device_store(b, agx_register(6, AGX_SIZE_32),
                          agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                          AGX_FORMAT_I32, 1, 0, false);
      }
      if (mode == OrdinaryStop)
         agx_stop(b);

      agx_insert_waits(b->shader);

      unsigned total_waits = count_waits_before(blk, NULL);
      if (mode == OrdinaryStop)
         EXPECT_EQ(total_waits, 0u);
      else
         EXPECT_EQ(total_waits, 1u);
   }
}

TEST_F(InsertWaits, StackAdjustImageBarriersFlushAndPixBarriersDrain)
{
   enum BarrierKind {
      StackAdjust,
      ImageBarrier1,
      ImageBarrier2,
      ImageBarrier3,
      ImageBarrier4,
      FlushMemToTex,
      WaitPix,
      SignalPix,
      ImageBarrierTrain,
   };

   for (bool smart : {false, true}) {
      for (BarrierKind kind : {StackAdjust, ImageBarrier1, ImageBarrier2,
                               ImageBarrier3, ImageBarrier4, FlushMemToTex,
                               WaitPix, SignalPix, ImageBarrierTrain}) {
         SCOPED_TRACE(smart);
         SCOPED_TRACE(kind);
         agx_builder *b = agx_test_builder(mem_ctx);
         b->shader->stage = MESA_SHADER_FRAGMENT;
         struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
         key->dev.chip = smart ? AGX_CHIP_G14X : AGX_CHIP_G15S;
         if (kind == StackAdjust) {
            key->no_stop = true;
            key->fs.inside_sample_loop = true;
         }
         b->shader->key = key;
         agx_block *blk = agx_start_block(b->shader);

         if (kind == StackAdjust) {
            agx_stack_store(b, agx_register(4, AGX_SIZE_32), agx_immediate(16),
                            AGX_FORMAT_I32, 1);
         } else {
            agx_device_store(b, agx_register(4, AGX_SIZE_32),
                             agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                             AGX_FORMAT_I32, 1, 0, false);
         }

         agx_instr *bar = NULL;
         switch (kind) {
         case StackAdjust:
            bar = agx_stack_adjust(b, -48);
            break;
         case ImageBarrier1:
            bar = agx_image_barrier_1(b);
            break;
         case ImageBarrier2:
            bar = agx_image_barrier_2(b);
            break;
         case ImageBarrier3:
            bar = agx_image_barrier_3(b);
            break;
         case ImageBarrier4:
            bar = agx_image_barrier_4(b);
            break;
         case FlushMemToTex:
            bar = agx_flush_memory_to_texture(b);
            break;
         case WaitPix:
            bar = agx_wait_pix(b, 0xC);
            break;
         case SignalPix:
            bar = agx_signal_pix(b, 0xC);
            break;
         case ImageBarrierTrain:
            bar = agx_image_barrier_1(b);
            agx_image_barrier_2(b);
            agx_image_barrier_3(b);
            agx_image_barrier_4(b);
            agx_flush_memory_to_texture(b);
            break;
         }

         agx_insert_waits(b->shader);

         EXPECT_EQ(count_waits_before(blk, bar), 1u);
         EXPECT_EQ(count_waits_before(blk, NULL), 1u);
      }

      /* Ordinary AGX2 fragment shaders use WAIT_PIX/SIGNAL_PIX around tile
       * locks and blend/writeout. Read-only texture fetches must stay in
       * flight across WAIT_PIX and SIGNAL_PIX rather than stalling. */
      for (bool is_signal : {false, true}) {
         SCOPED_TRACE(smart);
         SCOPED_TRACE(is_signal);
         agx_builder *b = agx_test_builder(mem_ctx);
         b->shader->stage = MESA_SHADER_FRAGMENT;
         struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
         key->dev.chip = smart ? AGX_CHIP_G14X : AGX_CHIP_G15S;
         b->shader->key = key;
         agx_block *blk = agx_start_block(b->shader);

         agx_texture_sample_to(b, agx_register(0, AGX_SIZE_32),
                               agx_register(4, AGX_SIZE_32), agx_zero(),
                               agx_zero(), agx_zero(), agx_zero(), agx_zero(),
                               AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                               false, false, AGX_GATHER_NONE, false);
         agx_instr *pix =
            is_signal ? agx_signal_pix(b, 0xC) : agx_wait_pix(b, 0xC);
         agx_fadd_to(b, agx_register(8, AGX_SIZE_32),
                     agx_register(0, AGX_SIZE_32), agx_register(0, AGX_SIZE_32));

         agx_insert_waits(b->shader);

         EXPECT_EQ(count_waits_before(blk, pix), 0u);
         EXPECT_EQ(count_waits_before(blk, NULL), 1u);
      }
   }
}

/* A shader that reads the depth attachment it writes waits for those reads
 * before its depth, stencil and coverage operations, which no register
 * dependency orders behind them. */
TEST_F(InsertWaits, ReadsOfOwnDepthAreWaitedForBeforeZsAndCoverage)
{
   for (bool reads_own_zs : {false, true}) {
      for (bool zs : {false, true}) {
         SCOPED_TRACE(std::string(zs ? "zs_emit" : "sample_mask") +
                      " reads_own_zs " + std::to_string(reads_own_zs));
         agx_builder *b = agx_test_builder(mem_ctx);
         struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
         key->dev.chip = AGX_CHIP_G13G;
         key->fs.reads_own_zs = reads_own_zs;
         b->shader->key = key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_block *blk = agx_start_block(b->shader);

         const enum agx_opcode reads[] = {AGX_OPCODE_TEXTURE_SAMPLE,
                                          AGX_OPCODE_TEXTURE_LOAD,
                                          AGX_OPCODE_IMAGE_LOAD};
         agx_instr *read[ARRAY_SIZE(reads)];
         for (unsigned i = 0; i < ARRAY_SIZE(reads); ++i) {
            read[i] = agx_alloc_instr(b, reads[i], 1, 0);
            read[i]->dest[0] = agx_register(8 * i, AGX_SIZE_32);
            read[i]->dest[0].channels_m1 = 3;
            agx_builder_insert(&b->cursor, read[i]);
         }
         agx_instr *emit =
            zs ? agx_zs_emit(b, agx_immediate(0xff),
                             agx_register(40, AGX_SIZE_32), 1)
               : agx_sample_mask(b, agx_immediate(0xff), agx_immediate(1));

         agx_insert_waits(b->shader);

         unsigned reading = 0, waited = 0;
         for (agx_instr *I : read)
            reading |= BITFIELD_BIT(I->scoreboard);
         agx_foreach_instr_in_block(blk, I) {
            if (I == emit)
               break;
            if (I->op == AGX_OPCODE_WAIT)
               waited |= BITFIELD_BIT(I->scoreboard);
         }
         EXPECT_EQ(waited, reads_own_zs ? reading : 0u);
      }
   }
}

static unsigned
count_waits(agx_block *block)
{
   return count_waits_before(block, NULL);
}

TEST_F(InsertWaits, LoadStaysInFlightAcrossBranch)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *start = agx_start_block(ctx);
   agx_block *then_b = agx_test_block(ctx), *else_b = agx_test_block(ctx);
   agx_block *merge = agx_test_block(ctx);
   agx_block_add_successor(start, then_b);
   agx_block_add_successor(start, else_b);
   agx_block_add_successor(then_b, merge);
   agx_block_add_successor(else_b, merge);

   emit_reg_load(b, 10);

   b->cursor = agx_after_block(then_b);
   agx_iadd_to(b, agx_register(20, AGX_SIZE_32), agx_register(22, AGX_SIZE_32),
               agx_immediate(1), 0);

   b->cursor = agx_after_block(merge);
   agx_instr *use = agx_iadd_to(b, agx_register(20, AGX_SIZE_32),
                                agx_register(10, AGX_SIZE_32),
                                agx_immediate(1), 0);
   agx_insert_waits(ctx);

   EXPECT_EQ(count_waits(start), 0u);
   EXPECT_EQ(count_waits(then_b), 0u);
   EXPECT_EQ(count_waits(else_b), 0u);
   EXPECT_EQ(count_waits_before(merge, use), 1u);
}

/* Lanes that skip the first arm run the second one while the message of the
 * first is in flight. It counts against the limit, and must not be forgotten
 * by the merge just because one arm waited. */
TEST_F(InsertWaits, WaitInOneArmDoesNotCoverTheOther)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *start = agx_start_block(ctx);
   agx_block *then_b = agx_test_block(ctx), *else_b = agx_test_block(ctx);
   agx_block *merge = agx_test_block(ctx);
   agx_block_add_successor(start, then_b);
   agx_block_add_successor(start, else_b);
   agx_block_add_successor(then_b, merge);
   agx_block_add_successor(else_b, merge);

   emit_reg_load(b, 10);

   b->cursor = agx_after_block(then_b);
   agx_instr *early = agx_iadd_to(b, agx_register(20, AGX_SIZE_32),
                                  agx_register(10, AGX_SIZE_32),
                                  agx_immediate(1), 0);
   b->cursor = agx_after_block(merge);
   agx_instr *use = agx_iadd_to(b, agx_register(24, AGX_SIZE_32),
                                agx_register(10, AGX_SIZE_32),
                                agx_immediate(1), 0);
   agx_insert_waits(ctx);

   EXPECT_EQ(count_waits_before(then_b, early), 1u);
   EXPECT_EQ(count_waits_before(merge, use), 1u);
}

/* The read at the top of the body meets the load at its bottom in the next
 * iteration. */
TEST_F(InsertWaits, LoadIsWaitedForAcrossBackEdge)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *start = agx_start_block(ctx);
   agx_block *body = agx_test_block(ctx), *exit = agx_test_block(ctx);
   agx_block_add_successor(start, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(body);
   agx_instr *use = agx_iadd_to(b, agx_register(20, AGX_SIZE_32),
                                agx_register(10, AGX_SIZE_32),
                                agx_immediate(1), 0);
   emit_reg_load(b, 10);
   agx_insert_waits(ctx);

   EXPECT_EQ(count_waits(start), 0u);
   EXPECT_EQ(count_waits_before(body, use), 1u);
   EXPECT_EQ(count_waits(body), 1u);
}

/* No more than 8 messages may be pending on a slot, wherever they are from */
TEST_F(InsertWaits, PendingLimitHoldsAcrossBlocks)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *prev = agx_start_block(ctx);

   for (unsigned i = 0; i < 40; ++i) {
      emit_reg_load(b, 10 + i * 2);
      agx_block *next = agx_test_block(ctx);
      agx_block_add_successor(prev, next);
      b->cursor = agx_after_block(next);
      prev = next;
   }
   agx_insert_waits(ctx);

   unsigned pending[2] = {0, 0};
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_WAIT)
            pending[I->scoreboard] = 0;
         else if (I->op == AGX_OPCODE_DEVICE_LOAD)
            EXPECT_LE(++pending[I->scoreboard], 8u);
      }
   }
}

/* Threads leave the loop one after the other through the block that loads. The
 * others keep iterating, and the block runs again with the load in flight. */
TEST_F(InsertWaits, LoadInBreakBlockIsInFlightInTheLoop)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *start = agx_start_block(ctx);
   agx_block *header = agx_test_block(ctx), *brk = agx_test_block(ctx);
   agx_block *cont = agx_test_block(ctx), *exit = agx_test_block(ctx);
   agx_block_add_successor(start, header);
   agx_block_add_successor(header, cont);
   agx_block_add_successor(header, brk);
   agx_block_add_successor(cont, header);
   agx_block_add_successor(brk, exit);

   b->cursor = agx_after_block(cont);
   agx_instr *barrier = agx_memory_barrier(b);
   b->cursor = agx_after_block(brk);
   agx_instr *load = emit_reg_load(b, 10);
   b->cursor = agx_after_block(exit);
   agx_iadd_to(b, agx_register(20, AGX_SIZE_32), agx_register(10, AGX_SIZE_32),
               agx_immediate(1), 0);
   agx_insert_waits(ctx);

   EXPECT_GE(count_waits_before(cont, barrier), 1u);
   EXPECT_GE(count_waits_before(brk, load), 1u);
}

/* If all threads of the first arm jump away, the block that waits is skipped
 * and the other arm runs with the load in flight. */
TEST_F(InsertWaits, SkippedWaitDoesNotCount)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *start = agx_start_block(ctx);
   agx_block *arm = agx_test_block(ctx), *jump = agx_test_block(ctx);
   agx_block *rest = agx_test_block(ctx), *other = agx_test_block(ctx);
   agx_block *merge = agx_test_block(ctx);
   agx_block_add_successor(start, arm);
   agx_block_add_successor(start, other);
   agx_block_add_successor(arm, jump);
   agx_block_add_successor(arm, rest);
   agx_block_add_successor(jump, merge);
   agx_block_add_successor(rest, merge);
   agx_block_add_successor(other, merge);

   b->cursor = agx_after_block(arm);
   emit_reg_load(b, 10);
   b->cursor = agx_after_block(rest);
   agx_instr *use = agx_iadd_to(b, agx_register(20, AGX_SIZE_32),
                                agx_register(10, AGX_SIZE_32),
                                agx_immediate(1), 0);
   b->cursor = agx_after_block(other);
   agx_instr *write = agx_mov_imm_to(b, agx_register(10, AGX_SIZE_32), 1);
   agx_insert_waits(ctx);

   EXPECT_EQ(count_waits_before(rest, use), 1u);
   EXPECT_EQ(count_waits_before(other, write), 1u);
}

/* The same with the break block last. It has no logical edge to the header, but
 * it contains the jump that runs the loop again. */
TEST_F(InsertWaits, LoadInLastBlockOfLoopIsInFlightInTheLoop)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *start = agx_start_block(ctx);
   agx_block *header = agx_test_block(ctx), *cont = agx_test_block(ctx);
   agx_block *brk = agx_test_block(ctx), *exit = agx_test_block(ctx);
   agx_block_add_successor(start, header);
   agx_block_add_successor(header, cont);
   agx_block_add_successor(header, brk);
   agx_block_add_successor(cont, header);
   agx_block_add_successor(brk, exit);

   b->cursor = agx_after_block(cont);
   agx_instr *barrier = agx_memory_barrier(b);
   b->cursor = agx_after_block(brk);
   agx_instr *load = emit_reg_load(b, 10);
   agx_jmp_exec_any(b, header);
   b->cursor = agx_after_block(exit);
   agx_iadd_to(b, agx_register(20, AGX_SIZE_32), agx_register(10, AGX_SIZE_32),
               agx_immediate(1), 0);
   agx_insert_waits(ctx);

   EXPECT_GE(count_waits_before(cont, barrier), 1u);
   EXPECT_GE(count_waits_before(brk, load), 1u);
}

/* Threads that end leave their messages behind. The wait in the next block does
 * not count, as it is skipped if no thread is left in that arm. */
TEST_F(InsertWaits, MessagesOfEndedThreadsStayInFlight)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_context *ctx = b->shader;
   agx_block *start = agx_start_block(ctx);
   agx_block *arm = agx_test_block(ctx), *halt = agx_test_block(ctx);
   agx_block *rest = agx_test_block(ctx), *other = agx_test_block(ctx);
   agx_block *merge = agx_test_block(ctx);
   agx_block_add_successor(start, arm);
   agx_block_add_successor(start, other);
   agx_block_add_successor(arm, halt);
   agx_block_add_successor(arm, rest);
   agx_block_add_successor(rest, merge);
   agx_block_add_successor(other, merge);

   b->cursor = agx_after_block(halt);
   emit_reg_load(b, 10);
   agx_stop(b);
   b->cursor = agx_after_block(rest);
   agx_iadd_to(b, agx_register(20, AGX_SIZE_32), agx_register(10, AGX_SIZE_32),
               agx_immediate(1), 0);
   b->cursor = agx_after_block(other);
   agx_instr *write = agx_mov_imm_to(b, agx_register(10, AGX_SIZE_32), 1);
   agx_insert_waits(ctx);

   EXPECT_EQ(count_waits_before(other, write), 1u);
}
