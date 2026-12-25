/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"
#include "agx_test_check.h"

#include <gtest/gtest.h>

namespace {

struct frag_dense_shader {
   void *mem;
   agx_shader_key key;
   agx_builder *b;
   agx_block *entry;
   agx_block *body;
};

static void
frag_dense_init(frag_dense_shader *s, enum agx_isa_encoding encoding,
                enum agx_chip chip, bool loop, bool split_entry = false)
{
   s->mem = ralloc_context(NULL);
   s->key = {};
   s->key.dev.encoding = encoding;
   s->key.dev.chip = chip;

   s->b = agx_test_builder(s->mem);
   s->b->shader->key = &s->key;
   s->b->shader->out = rzalloc(s->mem, agx_shader_info);
   s->b->shader->stage = MESA_SHADER_FRAGMENT;
   s->b->shader->nir = rzalloc(s->mem, nir_shader);
   s->b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;
   s->entry = agx_start_block(s->b->shader);
   s->body = s->entry;
   if (loop) {
      s->body = agx_test_block(s->b->shader);
      agx_block *latch = agx_test_block(s->b->shader);
      agx_block *exit = agx_test_block(s->b->shader);
      s->body->loop_header = true;
      agx_block_add_successor(s->entry, s->body);
      agx_block_add_successor(s->body, latch);
      agx_block_add_successor(s->body, exit);
      agx_block_add_successor(latch, s->body);
   } else if (split_entry) {
      s->body = agx_test_block(s->b->shader);
      agx_block_add_successor(s->entry, s->body);
   }
}

static unsigned
samples_before_first_fadd(const agx_block *block)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FFMA)
         break;
      n += (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
            I->op == AGX_OPCODE_TEXTURE_LOAD ||
            I->op == AGX_OPCODE_IMAGE_LOAD);
   }
   return n;
}

static void
emit_serialized_scalar_samples(frag_dense_shader *s, unsigned n,
                               unsigned live_in_scalars, bool add_wait_pix,
                               bool add_discard, bool add_zs_emit,
                               bool add_mem_store = false)
{
   agx_builder *b = s->b;
   b->cursor = agx_after_block(s->entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index live[64];
   CHECK(live_in_scalars <= ARRAY_SIZE(live));
   for (unsigned i = 0; i < live_in_scalars; ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   b->cursor = agx_after_block(s->body);
   if (add_wait_pix)
      agx_wait_pix(b, 0x0001);

   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < n; ++i) {
      agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_load_to(b, s_dst, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i % 16), agx_zero(), agx_null(),
                          AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      sum = agx_fadd(b, sum, s_dst);
   }

   for (unsigned i = 0; i < live_in_scalars; ++i)
      sum = agx_fadd(b, sum, live[i]);

   if (add_discard) {
      agx_index mask = agx_mov_imm(b, 16, 0x1);
      agx_sample_mask_agx3(b, agx_immediate(1), mask, 0);
   }
   if (add_zs_emit) {
      agx_index z = agx_mov_imm(b, 32, 0x3f000000u);
      agx_zs_emit_agx3(b, z, 1);
   }
   if (add_mem_store) {
      agx_device_store(b, sum, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                       AGX_FORMAT_I32, 0x1, 0, false);
   }
   agx_unit_test(b, sum);
}

static void
emit_serialized_vec4_samples(frag_dense_shader *s, unsigned n,
                             unsigned live_in_scalars)
{
   agx_builder *b = s->b;
   b->cursor = agx_after_block(s->entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index live[64];
   CHECK(live_in_scalars <= ARRAY_SIZE(live));
   for (unsigned i = 0; i < live_in_scalars; ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   b->cursor = agx_after_block(s->body);
   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < n; ++i) {
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i % 16), agx_zero(), agx_null(),
                          AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
      agx_index t1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
      sum = agx_fadd(b, sum, agx_fadd(b, t0, t1));
   }

   for (unsigned i = 0; i < live_in_scalars; ++i)
      sum = agx_fadd(b, sum, live[i]);

   agx_unit_test(b, sum);
}

static struct agx_shader_info
make_info(unsigned gprs, unsigned instrs, unsigned native, unsigned stg,
          unsigned carriers, unsigned cf_drains, unsigned loop_cf_drains,
          unsigned tex, unsigned novl, unsigned ndist)
{
   struct agx_shader_info info = {};
   info.nr_gprs = gprs;
   info.stats.instrs = instrs;
   info.stats.native = native;
   info.stats.staging_copies = stg;
   info.stats.carriers = carriers;
   info.stats.cf_drains = cf_drains;
   info.stats.loop_cf_drains = loop_cf_drains;
   info.stats.texture_operations = tex;
   info.nonloop_sample_overlaps = novl;
   info.nonloop_sample_issue_dist = ndist;
   info.nonloop_mem_overlaps = novl;
   return info;
}

TEST(Agx3BFragDenseSampleSchedule, TierLimitPreservesGranulesAndOccupancySteps)
{
   EXPECT_EQ(agx3b_frag_dense_tier_limit(0), 0u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(16), 24u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(24), 24u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(28), 40u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(40), 40u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(44), 48u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(48), 48u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(64), 72u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(72), 72u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(92), 96u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(96), 96u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(100), 104u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(104), 104u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(108), 112u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(120), 128u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(136), 136u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(160), 160u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(184), 184u);
   EXPECT_EQ(agx3b_frag_dense_tier_limit(AGX3B_NUM_REGS + 2), 0u);
}

TEST(Agx3BFragDenseSampleSchedule, AcceptanceGateRejectsRegressionsAndSmallCarrierBloat)
{
   const struct agx_shader_info base =
      make_info(120, 1780, 1900, 90, 0, 0, 0, 47, 43, 429);

   /* Large overlap + issue-distance win with +1 non-CF wait carrier is accepted. */
   struct agx_shader_info big_win = base;
   big_win.stats.instrs = 1782;
   big_win.stats.native = 1903;
   big_win.stats.carriers = 1;
   big_win.nonloop_sample_overlaps = 115;
   big_win.nonloop_mem_overlaps = 115;
   big_win.nonloop_sample_issue_dist = 1027;
   EXPECT_TRUE(agx3b_frag_dense_sample_sched_better(&base, &big_win, 128));

   /* Ties keep baseline. */
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&base, &base, 128));

   /* Crossing the tier or sub-104 granule limit is rejected. */
   struct agx_shader_info over_tier = big_win;
   over_tier.nr_gprs = 130;
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&base, &over_tier, 128));

   const struct agx_shader_info small_base =
      make_info(48, 200, 210, 12, 0, 0, 0, 6, 4, 30);
   struct agx_shader_info over_granule = small_base;
   over_granule.nr_gprs = 50;
   over_granule.nonloop_sample_overlaps = 20;
   over_granule.nonloop_mem_overlaps = 20;
   over_granule.nonloop_sample_issue_dist = 120;
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&small_base, &over_granule, 48));

   /* Adding a wait carrier for a small overlap gain (< 16 overlaps) is rejected. */
   struct agx_shader_info small_carrier_bloat = base;
   small_carrier_bloat.stats.carriers = 1;
   small_carrier_bloat.nonloop_sample_overlaps = 51;
   small_carrier_bloat.nonloop_mem_overlaps = 51;
   small_carrier_bloat.nonloop_sample_issue_dist = 490;
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&base, &small_carrier_bloat, 128));

   /* Any control-flow drain or loop CF drain regression is rejected. */
   struct agx_shader_info cf_reg = big_win;
   cf_reg.stats.cf_drains = 1;
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&base, &cf_reg, 128));

   struct agx_shader_info lcf_reg = big_win;
   lcf_reg.stats.loop_cf_drains = 1;
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&base, &lcf_reg, 128));

   /* Any spill or scratch introduction is rejected. */
   struct agx_shader_info spill_reg = big_win;
   spill_reg.stats.spills = 1;
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&base, &spill_reg, 128));

   /* Distance-only reorders may not grow instructions or GPRs. */
   struct agx_shader_info dist_bloat = base;
   dist_bloat.nonloop_sample_issue_dist = 450;
   dist_bloat.stats.instrs = base.stats.instrs + 1;
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&base, &dist_bloat, 128));

   struct agx_shader_info dist_gpr_bloat = base;
   dist_gpr_bloat.nr_gprs = 122;
   dist_gpr_bloat.nonloop_sample_issue_dist = 450;
   EXPECT_FALSE(agx3b_frag_dense_sample_sched_better(&base, &dist_gpr_bloat, 128));

   struct agx_shader_info dist_clean = base;
   dist_clean.nonloop_sample_issue_dist = 450;
   EXPECT_TRUE(agx3b_frag_dense_sample_sched_better(&base, &dist_clean, 128));
}

TEST(Agx3BFragDenseSampleSchedule, Batches16TapShadowPcfBlockInside128hTier)
{
   frag_dense_shader s;
   frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, true);
   /* 51 live-in f32s = 102 halves + 4 halves coords = 106 halves baseline
    * demand, near the 112h step ceiling so default fragment ILP zeros slack. */
   emit_serialized_scalar_samples(&s, 16, 51, false, false, false);

   struct agx_sample_overlap_stats before = {};
   agx_measure_sample_overlaps(s.b->shader, &before);
   EXPECT_EQ(before.nonloop_overlaps, 0u);
   EXPECT_TRUE(before.has_nonloop_multi_sample);
   EXPECT_EQ(samples_before_first_fadd(s.body), 1u);

   s.b->shader->m5_dense_sample_cap = 128;
   agx_ilp_schedule(s.b->shader);

   struct agx_sample_overlap_stats after = {};
   agx_measure_sample_overlaps(s.b->shader, &after);
   EXPECT_GE(after.nonloop_overlaps, 40u);
   EXPECT_GE(samples_before_first_fadd(s.body), 4u);
   EXPECT_TRUE(s.body->no_hoist_loads);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 128u);
   EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
   ralloc_free(s.mem);
}

TEST(Agx3BFragDenseSampleSchedule, RecoversBatchingUnderPressureFirstMode)
{
   frag_dense_shader s;
   frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, true);
   /* Sub-peak 9-tap shadow PCF block (38 live-in f32s = 76h + coords = 80h)
    * running under AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST after a 104h tier lift. */
   emit_serialized_scalar_samples(&s, 9, 38, false, false, false);

   s.b->shader->sample_sched_mode = agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST;
   s.b->shader->m5_dense_sample_cap = 104;
   agx_ilp_schedule(s.b->shader);

   struct agx_sample_overlap_stats after = {};
   agx_measure_sample_overlaps(s.b->shader, &after);
   EXPECT_GE(after.nonloop_overlaps, 16u);
   EXPECT_GE(samples_before_first_fadd(s.body), 4u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
   ralloc_free(s.mem);
}

TEST(Agx3BFragDenseSampleSchedule, AdversarialTightVec4BlockNeverCrosses104hCliff)
{
   frag_dense_shader s;
   frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, true);
   /* 41 live-in f32s = 82h + 4h coords + 8h vec4 texel = 94h baseline demand.
    * Batching 4+ vec4 samples simultaneously would require 118+ halves and
    * blow past the 104h occupancy cliff. */
   emit_serialized_vec4_samples(&s, 6, 41);

   s.b->shader->m5_dense_sample_cap = 104;
   agx_ilp_schedule(s.b->shader);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
   ralloc_free(s.mem);
}

TEST(Agx3BFragDenseSampleSchedule, AdversarialSmallShaderPreserves48hGranule)
{
   frag_dense_shader s;
   frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, true);
   /* 14 live-in f32s = 28h + 4h coords + 8h vec4 texel = 40h baseline inside
    * the 48h AGX3B hardware granule. Capping at agx3b_frag_dense_tier_limit(46)
    * == 48 must never push RA above 48 halves. */
   emit_serialized_vec4_samples(&s, 6, 14);

   s.b->shader->m5_dense_sample_cap = agx3b_frag_dense_tier_limit(46);
   agx_ilp_schedule(s.b->shader);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 48u);
   EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
   ralloc_free(s.mem);
}

TEST(Agx3BFragDenseSampleSchedule, SkipsUnsafeFragmentBlocksAndLoops)
{
   /* Blocks with WAIT_PIX before samples, discard, zs_emit, interlocks,
    * memory stores, or inside loops must stay unscheduled under pressure-first
    * dense mode. */
   for (unsigned mode = 0; mode < 6; ++mode) {
      const bool loop = (mode == 0);
      const bool wait_pix = (mode == 1);
      const bool discard = (mode == 2);
      const bool zs_emit = (mode == 3);
      const bool interlock = (mode == 4);
      const bool mem_store = (mode == 5);

      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, loop, !loop);
      s.b->shader->any_interlock = interlock;
      emit_serialized_scalar_samples(&s, 6, 20, wait_pix, discard, zs_emit,
                                     mem_store);

      s.b->shader->sample_sched_mode = agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST;
      s.b->shader->m5_dense_sample_cap = 104;
      agx_ilp_schedule(s.b->shader);

      EXPECT_EQ(samples_before_first_fadd(s.body), 1u) << "mode=" << mode;
      EXPECT_FALSE(s.body->no_hoist_loads) << "mode=" << mode;
      ralloc_free(s.mem);
   }
}

} /* namespace */
