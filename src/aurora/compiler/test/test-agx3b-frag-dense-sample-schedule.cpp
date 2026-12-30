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
   s->key.dev.emit_agx3d = agx_chip_is_agx3d(chip);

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

TEST(Agx3BFragDenseSampleSchedule, SubpeakNeedsAnOpportunityBeforeRA)
{
   /* Pair overlap is saturated. The retry can still put the first use
    * farther away, even at full occupancy with no wait carriers.
    */
   auto base = make_info(48, 80, 80, 0, 0, 0, 0, 2, 1, 6);
   base.nonloop_mem_issue_dist = 6;
   auto cand = base;
   EXPECT_FALSE(agx3b_frag_subpeak_candidate(&base, &cand));
   cand.nonloop_sample_issue_dist = 9;
   EXPECT_TRUE(agx3b_frag_subpeak_candidate(&base, &cand));
   cand.nonloop_mem_issue_dist = 5;
   EXPECT_FALSE(agx3b_frag_subpeak_candidate(&base, &cand));

   cand = base;
   cand.loop_mem_overlaps = 1;
   EXPECT_TRUE(agx3b_frag_subpeak_candidate(&base, &cand));
   cand.nonloop_sample_overlaps = 0;
   EXPECT_FALSE(agx3b_frag_subpeak_candidate(&base, &cand));

   cand = base;
   base.stats.carriers = 1;
   EXPECT_TRUE(agx3b_frag_subpeak_candidate(&base, &cand));
   base.stats.carriers = 0;
   base.folded_waits = 1;
   EXPECT_TRUE(agx3b_frag_subpeak_candidate(&base, &cand));
   base.folded_waits = 0;
   base.nr_gprs = 104;
   EXPECT_FALSE(agx3b_frag_subpeak_candidate(&base, &cand));
   base.nr_gprs = 108;
   EXPECT_TRUE(agx3b_frag_subpeak_candidate(&base, &cand));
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

TEST(Agx3FragLatencyRecovery, TierLimitAndAcceptanceGate)
{
   /* AGX3B preserves sub-104 hardware granules and caps at AGX3B_NUM_REGS. */
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3B, 48), 48u);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3B, 96), 96u);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3B, 184), 184u);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3B,
                                        AGX3B_NUM_REGS + 2),
             0u);

   /* AGX3C tracks static occupancy tiers up to AGX3C_NUM_REGS (252h). */
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3C, 0), 0u);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3C, 64), 104u);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3C, 144), 144u);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3C, 184), 184u);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3C, 240),
             (unsigned)AGX3C_NUM_REGS);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX3C,
                                        AGX3C_NUM_REGS + 2),
             0u);
   EXPECT_EQ(agx3_frag_dense_tier_limit(AGX_ISA_ENCODING_AGX2, 64), 0u);

   /* Baseline with active CF drains (simulating a multi-pass shader). */
   struct agx_shader_info base =
      make_info(144, 6500, 7100, 140, 70, 13, 0, 134, 57, 577);
   base.nonloop_mem_overlaps = 116;
   base.loop_mem_overlaps = 8;
   base.nonloop_mem_issue_dist = 990;
   base.loop_mem_issue_dist = 132;

   /* Ties keep baseline. */
   EXPECT_FALSE(agx3_frag_latency_recovery_better(&base, &base, 144));

   /* Massive overlap + carrier-drop win with +2 non-loop cf_drains is accepted
    * when base already has cf_drains > 0, carriers drop >= 4*cfd_extra, and
    * total_ovl_gain >= 64*cfd_extra, with loop_cf_drains strictly unchanged. */
   struct agx_shader_info big_m5_win = base;
   big_m5_win.stats.instrs = 6650;
   big_m5_win.stats.native = 7240;
   big_m5_win.stats.staging_copies = 144;
   big_m5_win.stats.carriers = 58;
   big_m5_win.stats.cf_drains = 15;
   big_m5_win.nonloop_sample_overlaps = 89;
   big_m5_win.nonloop_sample_issue_dist = 1068;
   big_m5_win.nonloop_mem_overlaps = 457;
   big_m5_win.loop_mem_overlaps = 188;
   big_m5_win.nonloop_mem_issue_dist = 3941;
   big_m5_win.loop_mem_issue_dist = 2028;
   EXPECT_TRUE(agx3_frag_latency_recovery_better(&base, &big_m5_win, 144));

   /* Extra cf_drains is strictly forbidden when base->cf_drains == 0. */
   struct agx_shader_info zero_cfd_base = base;
   zero_cfd_base.stats.cf_drains = 0;
   struct agx_shader_info zero_cfd_cand = big_m5_win;
   zero_cfd_cand.stats.cf_drains = 1;
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&zero_cfd_base, &zero_cfd_cand, 144));

   /* Extra cf_drains > 2, insufficient carrier drop (< 4*extra), insufficient
    * overlap gain (< 64*extra), or any loop_cf_drains regression is rejected. */
   struct agx_shader_info too_many_cfd = big_m5_win;
   too_many_cfd.stats.cf_drains = 16;
   EXPECT_FALSE(agx3_frag_latency_recovery_better(&base, &too_many_cfd, 144));

   struct agx_shader_info weak_car_drop = big_m5_win;
   weak_car_drop.stats.carriers = 63; /* drop 7 < 4 * 2 */
   EXPECT_FALSE(agx3_frag_latency_recovery_better(&base, &weak_car_drop, 144));

   struct agx_shader_info weak_ovl_gain = big_m5_win;
   weak_ovl_gain.nonloop_sample_overlaps = 70;
   weak_ovl_gain.nonloop_mem_overlaps = 200;
   weak_ovl_gain.loop_mem_overlaps = 20; /* mem gain 96 < 64 * 2 */
   EXPECT_FALSE(agx3_frag_latency_recovery_better(&base, &weak_ovl_gain, 144));

   struct agx_shader_info lcfd_reg = big_m5_win;
   lcfd_reg.stats.loop_cf_drains = 1;
   EXPECT_FALSE(agx3_frag_latency_recovery_better(&base, &lcfd_reg, 144));

   /* Any spill or scratch introduction or tier-limit overflow is rejected. */
   struct agx_shader_info spill_reg = big_m5_win;
   spill_reg.stats.spills = 1;
   EXPECT_FALSE(agx3_frag_latency_recovery_better(&base, &spill_reg, 144));

   struct agx_shader_info scratch_reg = big_m5_win;
   scratch_reg.scratch_size = 16;
   EXPECT_FALSE(agx3_frag_latency_recovery_better(&base, &scratch_reg, 144));

   struct agx_shader_info over_tier = big_m5_win;
   over_tier.nr_gprs = 146;
   EXPECT_FALSE(agx3_frag_latency_recovery_better(&base, &over_tier, 144));

   /* Pure nonloop_mem_overlaps win (0 sample overlap gain) is accepted. */
   struct agx_shader_info devload_base =
      make_info(104, 616, 663, 38, 7, 1, 0, 12, 0, 39);
   devload_base.nonloop_mem_overlaps = 2;
   devload_base.nonloop_mem_issue_dist = 71;
   struct agx_shader_info devload_win = devload_base;
   devload_win.stats.instrs = 618;
   devload_win.stats.native = 665;
   devload_win.nonloop_mem_overlaps = 39;
   devload_win.nonloop_mem_issue_dist = 369;
   EXPECT_TRUE(
      agx3_frag_latency_recovery_better(&devload_base, &devload_win, 104));

   /* A small nonloop_mem_overlaps dip is accepted ONLY when sample overlap
    * gain >= 2 * mem_drop AND total memory issue distance strictly grows. */
   struct agx_shader_info mixed_base =
      make_info(184, 5969, 6122, 39, 20, 1, 0, 60, 0, 44);
   mixed_base.nonloop_mem_overlaps = 247;
   mixed_base.loop_mem_overlaps = 32;
   mixed_base.nonloop_mem_issue_dist = 1356;
   mixed_base.loop_mem_issue_dist = 489;

   struct agx_shader_info mixed_win = mixed_base;
   mixed_win.stats.instrs = 6060;
   mixed_win.stats.native = 6215;
   mixed_win.stats.carriers = 21;
   mixed_win.nonloop_sample_overlaps = 24; /* +24 >= 2 * 9 */
   mixed_win.nonloop_sample_issue_dist = 1800;
   mixed_win.nonloop_mem_overlaps = 238; /* -9 */
   mixed_win.nonloop_mem_issue_dist = 2649;
   EXPECT_TRUE(
      agx3_frag_latency_recovery_better(&mixed_base, &mixed_win, 184));

   struct agx_shader_info mixed_bad_dist = mixed_win;
   mixed_bad_dist.nonloop_mem_issue_dist = 1356; /* no mem dist gain */
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&mixed_base, &mixed_bad_dist, 184));

   struct agx_shader_info mixed_small_sov = mixed_win;
   mixed_small_sov.nonloop_sample_overlaps = 17; /* +17 < 2 * 9 */
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&mixed_base, &mixed_small_sov, 184));

   /* Distance-only reorders require zero instruction, staging, or GPR bloat. */
   struct agx_shader_info dist_clean = devload_base;
   dist_clean.nonloop_sample_issue_dist = 82;
   EXPECT_TRUE(
      agx3_frag_latency_recovery_better(&devload_base, &dist_clean, 104));

   struct agx_shader_info dist_bloat = dist_clean;
   dist_bloat.stats.instrs += 1;
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&devload_base, &dist_bloat, 104));

   struct agx_shader_info dist_gpr = dist_clean;
   dist_gpr.nr_gprs += 2;
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&devload_base, &dist_gpr, 104));

   /* Strong loop-MLP recovery: eliminating an in-loop wait carrier alongside a
    * large loop memory overlap and issue-distance gain (>= 10*extra overlaps,
    * >= 100*extra issue distance, nonloop_mem_overlaps non-decreasing)
    * justifies <= 2 extra non-loop cf_drains (when base already has cf_drains
    * > 0 and loop_cf_drains is unchanged) and up to 2*loop_carrier_drop extra
    * total carriers. */
   struct agx_shader_info loop_base =
      make_info(136, 1750, 1786, 40, 7, 5, 1, 20, 0, 10);
   loop_base.loop_carriers = 1;
   loop_base.nonloop_mem_overlaps = 100;
   loop_base.nonloop_mem_issue_dist = 900;
   loop_base.loop_mem_overlaps = 30;
   loop_base.loop_mem_issue_dist = 220;

   struct agx_shader_info loop_win = loop_base;
   loop_win.stats.instrs = 1765;
   loop_win.stats.native = 1805;
   loop_win.stats.carriers = 9; /* +2 <= 2 * loop_carrier_drop */
   loop_win.loop_carriers = 0;  /* -1 in-loop wait carrier */
   loop_win.stats.cf_drains = 7; /* +2 non-loop cf_drains */
   loop_win.loop_mem_overlaps = 50; /* +20 >= 10 * 2 */
   loop_win.loop_mem_issue_dist = 479; /* +259 >= 100 * 2 */
   EXPECT_TRUE(agx3_frag_latency_recovery_better(&loop_base, &loop_win, 136));

   /* Must drop effective in-loop carriers (counting loop_folded_waits too). */
   struct agx_shader_info loop_no_drop = loop_win;
   loop_no_drop.loop_carriers = 1;
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&loop_base, &loop_no_drop, 136));

   struct agx_shader_info loop_folded_wash = loop_win;
   loop_folded_wash.loop_folded_waits = 1;
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&loop_base, &loop_folded_wash, 136));

   /* Strict guards on loop_cf_drains, base.cf_drains, cfd_extra, non-loop
    * overlaps, loop overlap/distance thresholds, and total carrier slack. */
   struct agx_shader_info loop_lcfd_reg = loop_win;
   loop_lcfd_reg.stats.loop_cf_drains = 2;
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&loop_base, &loop_lcfd_reg, 136));

   struct agx_shader_info loop_zero_cfd_base = loop_base;
   loop_zero_cfd_base.stats.cf_drains = 0;
   struct agx_shader_info loop_zero_cfd_cand = loop_win;
   loop_zero_cfd_cand.stats.cf_drains = 1;
   EXPECT_FALSE(agx3_frag_latency_recovery_better(
      &loop_zero_cfd_base, &loop_zero_cfd_cand, 136));

   struct agx_shader_info loop_too_many_cfd = loop_win;
   loop_too_many_cfd.stats.cf_drains = 8;
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&loop_base, &loop_too_many_cfd, 136));

   struct agx_shader_info loop_weak_ovl = loop_win;
   loop_weak_ovl.loop_mem_overlaps = 49; /* +19 < 10 * 2 */
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&loop_base, &loop_weak_ovl, 136));

   struct agx_shader_info loop_weak_dist = loop_win;
   loop_weak_dist.loop_mem_issue_dist = 419; /* +199 < 100 * 2 */
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&loop_base, &loop_weak_dist, 136));

   struct agx_shader_info loop_nlm_drop = loop_win;
   loop_nlm_drop.nonloop_mem_overlaps = 99;
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&loop_base, &loop_nlm_drop, 136));

   struct agx_shader_info loop_too_many_car = loop_win;
   loop_too_many_car.stats.carriers = 10; /* +3 > 2 * 1 */
   EXPECT_FALSE(
      agx3_frag_latency_recovery_better(&loop_base, &loop_too_many_car, 136));
}

TEST(Agx3FragLatencyRecovery, Agx3CDenseSampleAndHighLiveInBackoff)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G}) {
      SCOPED_TRACE(agx_chip_name(chip));
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3C, chip, false, true);
      /* 58 live-in f32s = 116 halves + 4 halves coords = 120 halves live-in
       * demand under a 144h dense cap leaves only 24h room, exercising live-in
       * fwd_cap backoff on AGX3C / AGX3D PRESSURE_FIRST fragments. */
      emit_serialized_scalar_samples(&s, 10, 58, false, false, false);

      struct agx_sample_overlap_stats before = {};
      agx_measure_sample_overlaps(s.b->shader, &before);
      EXPECT_EQ(before.nonloop_overlaps, 0u);
      EXPECT_TRUE(before.has_nonloop_multi_sample);
      EXPECT_TRUE(before.has_multi_mem_block);

      s.b->shader->sample_sched_mode =
         agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST;
      s.b->shader->m5_dense_sample_cap = 144;
      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats after = {};
      agx_measure_sample_overlaps(s.b->shader, &after);
      EXPECT_GE(after.nonloop_overlaps, 16u);
      EXPECT_GE(samples_before_first_fadd(s.body), 4u);
      EXPECT_TRUE(s.body->no_hoist_loads);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 144u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }
}

TEST(Agx3FragLatencyRecovery,
     NoHoistTexPreservesBatchedSamplesWhileHoistingDeviceLoads)
{
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(agx_chip_name(c.chip));
      frag_dense_shader s;
      frag_dense_init(&s, c.enc, c.chip, false, true);

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      b->cursor = agx_after_block(s.body);
      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_load_to(b, s_dst, coords, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i), agx_zero(),
                             agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                             false, false);
         sum = agx_fadd(b, sum, s_dst);
      }
      /* Independent device loads after the sample chain. */
      agx_index d0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, d0, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                         AGX_FORMAT_I32, 0x1, 0, false);
      agx_index d1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, d1, agx_uniform(0, AGX_SIZE_64), agx_immediate(4),
                         AGX_FORMAT_I32, 0x1, 0, false);
      sum = agx_fadd(b, sum, agx_fadd(b, d0, d1));
      agx_unit_test(b, sum);

      s.b->shader->m5_dense_sample_cap = 104;
      agx_ilp_schedule(s.b->shader);
      EXPECT_TRUE(s.body->no_hoist_tex);
      EXPECT_FALSE(s.body->no_hoist_loads);
      const unsigned batched_before_hoist = samples_before_first_fadd(s.body);
      EXPECT_GE(batched_before_hoist, 4u);

      /* Record sample order before agx_hoist_loads(). */
      unsigned first_devload_before = ~0u, idx = 0;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD && first_devload_before == ~0u)
            first_devload_before = idx;
         idx++;
      }

      EXPECT_TRUE(agx_hoist_loads(s.b->shader));

      unsigned first_devload_after = ~0u;
      idx = 0;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD && first_devload_after == ~0u)
            first_devload_after = idx;
         idx++;
      }
      /* Device loads moved earlier while batched texture samples stayed grouped. */
      EXPECT_LT(first_devload_after, first_devload_before);
      EXPECT_GE(samples_before_first_fadd(s.body), batched_before_hoist);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }
}

TEST(Agx3FragLatencyRecovery, PlainCube184HalfBudgetVsCubeArray112)
{
   /* 1. Plain AGX_DIM_CUBE (6-src) in trial-gated dense mode uses RA's 184h
    *    AGX3B_CUBE_MAX_REGS budget, so a shader containing a plain cube sample
    *    and a high-live-in (>160h) multi-sample 2D block still batches cleanly
    *    inside 184h. */
   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index coords2 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index coords3 = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index cz = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_instr *c2 = agx_collect_to(b, coords2, 2);
      c2->src[0] = cx;
      c2->src[1] = cy;
      agx_instr *c3 = agx_collect_to(b, coords3, 3);
      c3->src[0] = cx;
      c3->src[1] = cy;
      c3->src[2] = cz;

      /* One plain cube sample in entry sets the shader's cube budget to 184h. */
      agx_index cube_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(b, cube_dst, coords3, agx_zero(), agx_zero(),
                            agx_immediate(0), agx_immediate(0), agx_null(),
                            AGX_DIM_CUBE, AGX_LOD_MODE_LOD_MIN, 0x1, false,
                            false, false, AGX_GATHER_NONE, false);

      /* 77 live-in f32s = 154h + 4h coords2 + 2h cube_dst = 160h live-in
       * demand; with sample dests, total demand sits above 160h and <= 184h. */
      agx_index live[77];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      b->cursor = agx_after_block(s.body);
      agx_index sum = cube_dst;
      for (unsigned i = 0; i < 6; ++i) {
         agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_load_to(b, s_dst, coords2, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i + 1), agx_zero(),
                             agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                             false, false);
         sum = agx_fadd(b, sum, s_dst);
      }
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         sum = agx_fadd(b, sum, live[i]);
      agx_unit_test(b, sum);

      EXPECT_EQ(agx3_register_budget(s.b->shader), 184u);
      s.b->shader->m5_dense_sample_cap = 184;
      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats after = {};
      agx_measure_sample_overlaps(s.b->shader, &after);
      EXPECT_GE(after.nonloop_overlaps, 6u);
      EXPECT_GE(samples_before_first_fadd(s.body), 3u);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 184u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }

   /* 2. Unreserved AGX_DIM_CUBE_ARRAY (6-src) retains its 112h
    *    AGX3B_CUBE_ARRAY_MAX_REGS ceiling even when m5_dense_sample_cap=184. */
   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index coords2 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index coords4 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index cz = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index cl = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_instr *c2 = agx_collect_to(b, coords2, 2);
      c2->src[0] = cx;
      c2->src[1] = cy;
      agx_instr *c4 = agx_collect_to(b, coords4, 4);
      c4->src[0] = cx;
      c4->src[1] = cy;
      c4->src[2] = cz;
      c4->src[3] = cl;

      agx_index cube_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(b, cube_dst, coords4, agx_zero(), agx_zero(),
                            agx_immediate(0), agx_immediate(0), agx_null(),
                            AGX_DIM_CUBE_ARRAY, AGX_LOD_MODE_LOD_MIN, 0x1,
                            false, false, false, AGX_GATHER_NONE, false);

      agx_index live[44];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      b->cursor = agx_after_block(s.body);
      agx_index sum = cube_dst;
      for (unsigned i = 0; i < 6; ++i) {
         agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_load_to(b, s_dst, coords2, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i + 1), agx_zero(),
                             agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                             false, false);
         sum = agx_fadd(b, sum, s_dst);
      }
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         sum = agx_fadd(b, sum, live[i]);
      agx_unit_test(b, sum);

      EXPECT_EQ(agx3_register_budget(s.b->shader), 112u);
      s.b->shader->m5_dense_sample_cap = 184;
      agx_ilp_schedule(s.b->shader);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 112u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }
}

TEST(Agx3FragLatencyRecovery,
     DefaultAgx3bPlainCubeUses184HalfBudgetVsCubeArray112)
{
   /* 1. Default AGX3B fragment ILP (m5_dense_sample_cap == 0) matches RA's
    *    agx3_register_budget() (184h) on plain 6-src AGX_DIM_CUBE shaders,
    *    so a 2D multi-sample block with live-in demand above 160h still
    *    batches cleanly inside the 184h step without spilling. */
   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index coords2 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index coords3 = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index cz = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_instr *c2 = agx_collect_to(b, coords2, 2);
      c2->src[0] = cx;
      c2->src[1] = cy;
      agx_instr *c3 = agx_collect_to(b, coords3, 3);
      c3->src[0] = cx;
      c3->src[1] = cy;
      c3->src[2] = cz;

      agx_index cube_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(b, cube_dst, coords3, agx_zero(), agx_zero(),
                            agx_immediate(0), agx_immediate(0), agx_null(),
                            AGX_DIM_CUBE, AGX_LOD_MODE_LOD_MIN, 0x1, false,
                            false, false, AGX_GATHER_NONE, false);

      /* 77 live-in f32s + coords2 + cube_dst = 160h live-in demand (> old
       * hardcoded 160h cap once sample dests are live, <= 184h budget). */
      agx_index live[77];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      b->cursor = agx_after_block(s.body);
      agx_index sum = cube_dst;
      for (unsigned i = 0; i < 6; ++i) {
         agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_load_to(b, s_dst, coords2, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i + 1), agx_zero(),
                             agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                             false, false);
         sum = agx_fadd(b, sum, s_dst);
      }
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         sum = agx_fadd(b, sum, live[i]);
      agx_unit_test(b, sum);

      EXPECT_EQ(agx3_register_budget(s.b->shader), 184u);
      EXPECT_EQ(s.b->shader->m5_dense_sample_cap, 0u);
      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats after = {};
      agx_measure_sample_overlaps(s.b->shader, &after);
      EXPECT_GE(after.nonloop_overlaps, 6u);
      EXPECT_GE(samples_before_first_fadd(s.body), 3u);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 184u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }

   /* 2. Unreserved 6-src AGX_DIM_CUBE_ARRAY and AUTO_LOD_BIAS_MIN cube samples
    *    still report a 112h hardware budget from agx3_register_budget(), so
    *    default AGX3B fragment ILP refuses to hoist once demand exceeds 112h. */
   for (bool bias_min : {false, true}) {
      SCOPED_TRACE(bias_min ? "cube_bias_min" : "cube_array");
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index coords2 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index coords_cube =
         agx_vec_temp(b->shader, AGX_SIZE_32, bias_min ? 3 : 4);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index cz = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index cl = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_instr *c2 = agx_collect_to(b, coords2, 2);
      c2->src[0] = cx;
      c2->src[1] = cy;
      agx_instr *cc = agx_collect_to(b, coords_cube, bias_min ? 3 : 4);
      cc->src[0] = cx;
      cc->src[1] = cy;
      cc->src[2] = cz;
      if (!bias_min)
         cc->src[3] = cl;

      agx_index cube_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_sample_to(
         b, cube_dst, coords_cube, agx_zero(), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(),
         bias_min ? AGX_DIM_CUBE : AGX_DIM_CUBE_ARRAY,
         bias_min ? AGX_LOD_MODE_AUTO_LOD_BIAS_MIN : AGX_LOD_MODE_LOD_MIN, 0x1,
         false, false, false, AGX_GATHER_NONE, false);

      agx_index live[58];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      b->cursor = agx_after_block(s.body);
      agx_index sum = cube_dst;
      for (unsigned i = 0; i < 6; ++i) {
         agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_load_to(b, s_dst, coords2, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i + 1), agx_zero(),
                             agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                             false, false);
         sum = agx_fadd(b, sum, s_dst);
      }
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         sum = agx_fadd(b, sum, live[i]);
      agx_unit_test(b, sum);

      EXPECT_EQ(agx3_register_budget(s.b->shader), 112u);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(samples_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }
}

TEST(Agx3FragLatencyRecovery,
     Agx3bNonSpillingZeroGrowthBatchesCoLocatedDeviceLoads)
{
   /* When a non-spilling AGX3B fragment block sits near the top of the 184h
    * step (zeroing both agx3b_frag_cap and agx3b_frag_subpeak_cap headroom) and
    * contains >= 2 samples alongside >= 2 device loads with no memory writes,
    * the zero-growth fallback batches co-located device loads as well as
    * samples without exceeding the 184h register ceiling. */
   frag_dense_shader s;
   frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);

   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   /* Place a small non-spilling peak block (~174h -> inside 184h, > 176h - 8h
    * so agx3b_frag_cap == 0 and agx3b_frag_subpeak_cap == 168h, while
    * agx3b_frag_spilling == false since 174 < 184 - 8 = 176) and put 2 samples
    * + 4 device loads in the same body block after an initial 10h live-temp
    * spike that drives step_ra_peak to ~174h (> agx3b_frag_subpeak_cap = 168h).
    * That forces the block into the non-spilling AGX3B zero-growth fallback,
    * where co-located device loads must batch alongside the samples without
    * growing block demand or spilling. */
   agx_index live[76];
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   b->cursor = agx_after_block(s.body);
   agx_index p[6];
   for (unsigned i = 0; i < 6; ++i)
      p[i] = agx_fadd(b, live[2 * i], live[2 * i + 1]);
   agx_index sum = agx_fadd(b, agx_fadd(b, p[0], p[1]),
                            agx_fadd(b, agx_fadd(b, p[2], p[3]),
                                     agx_fadd(b, p[4], p[5])));
   for (unsigned i = 0; i < 2; ++i) {
      agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_load_to(b, s_dst, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i + 1), agx_zero(), agx_null(),
                          AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      sum = agx_fadd(b, sum, s_dst);
   }
   for (unsigned i = 0; i < 4; ++i) {
      agx_index v = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64),
                         agx_immediate(i * 4), AGX_FORMAT_I32, 0x1, 0, false);
      sum = agx_fadd(b, sum, v);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      sum = agx_fadd(b, sum, live[i]);
   agx_unit_test(b, sum);

   struct agx_sample_overlap_stats before = {};
   agx_measure_sample_overlaps(s.b->shader, &before);
   EXPECT_EQ(before.nonloop_overlaps, 0u);
   EXPECT_EQ(before.nonloop_mem_overlaps, 0u);

   agx_ilp_schedule(s.b->shader);

   struct agx_sample_overlap_stats after = {};
   agx_measure_sample_overlaps(s.b->shader, &after);
   EXPECT_GE(after.nonloop_overlaps, 1u);
   EXPECT_GT(after.nonloop_mem_overlaps, after.nonloop_overlaps);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 184u);
   EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
   ralloc_free(s.mem);
}

TEST(Agx3FragLatencyRecovery,
     SpillHoistRecoveryGateCountsLoopSampleOverlapsAndForbidsCfDrains)
{
   struct agx_shader_info base =
      make_info(248, 8000, 12000, 100, 14, 4, 0, 32, 72, 460);
   base.stats.spills = 17;
   base.stats.fills = 17;
   base.scratch_size = 68;
   base.device_loads = 64;
   base.loop_sample_overlaps = 46;
   base.nonloop_mem_overlaps = 192;
   base.loop_mem_overlaps = 55;
   base.loop_carriers = 4;

   /* Ties keep baseline. */
   EXPECT_FALSE(agx3_frag_spill_hoist_recovery_better(&base, &base));

   /* Loop sample overlap gains count alongside loop memory overlap gains
    * toward the bounded loop_carriers slack (+loop_ovl_gain / 16). */
   struct agx_shader_info loop_sample_win = base;
   loop_sample_win.loop_sample_overlaps = base.loop_sample_overlaps + 16;
   loop_sample_win.loop_carriers = base.loop_carriers + 1;
   EXPECT_TRUE(agx3_frag_spill_hoist_recovery_better(&base, &loop_sample_win));

   struct agx_shader_info loop_carrier_over = base;
   loop_carrier_over.loop_sample_overlaps = base.loop_sample_overlaps + 15;
   loop_carrier_over.loop_carriers = base.loop_carriers + 1;
   EXPECT_FALSE(
      agx3_frag_spill_hoist_recovery_better(&base, &loop_carrier_over));

   /* Extra CF drains are strictly rejected even when carriers drop and
    * overlaps jump sharply. */
   struct agx_shader_info extra_cfd = base;
   extra_cfd.stats.cf_drains = base.stats.cf_drains + 1;
   extra_cfd.stats.carriers = base.stats.carriers - 4;
   extra_cfd.nonloop_sample_overlaps += 32;
   extra_cfd.loop_sample_overlaps += 16;
   extra_cfd.nonloop_mem_overlaps += 64;
   extra_cfd.loop_mem_overlaps += 32;
   EXPECT_FALSE(agx3_frag_spill_hoist_recovery_better(&base, &extra_cfd));

   /* Spill, fill, scratch, occupancy, and overlap regressions are rejected. */
   struct agx_shader_info bad = loop_sample_win;
   bad.stats.spills += 1;
   EXPECT_FALSE(agx3_frag_spill_hoist_recovery_better(&base, &bad));

   bad = loop_sample_win;
   bad.stats.fills += 1;
   EXPECT_FALSE(agx3_frag_spill_hoist_recovery_better(&base, &bad));

   bad = loop_sample_win;
   bad.scratch_size += 16;
   EXPECT_FALSE(agx3_frag_spill_hoist_recovery_better(&base, &bad));

   bad = loop_sample_win;
   bad.loop_sample_overlaps = base.loop_sample_overlaps - 1;
   bad.nonloop_mem_overlaps += 64;
   EXPECT_FALSE(agx3_frag_spill_hoist_recovery_better(&base, &bad));

   /* Per-byte spill volume and loop-local spill op count must not regress even
    * when aggregate spill/fill instruction counts and scratch size stay flat. */
   base.ra_spill_bytes = 64;
   base.loop_ra_spill_ops = 4;
   loop_sample_win.ra_spill_bytes = 64;
   loop_sample_win.loop_ra_spill_ops = 4;
   EXPECT_TRUE(agx3_frag_spill_hoist_recovery_better(&base, &loop_sample_win));

   bad = loop_sample_win;
   bad.ra_spill_bytes = base.ra_spill_bytes + 4;
   EXPECT_FALSE(agx3_frag_spill_hoist_recovery_better(&base, &bad));

   bad = loop_sample_win;
   bad.loop_ra_spill_ops = base.loop_ra_spill_ops + 1;
   EXPECT_FALSE(agx3_frag_spill_hoist_recovery_better(&base, &bad));
}

TEST(Agx3BFragDenseSampleSchedule,
     HighPressureSubpeakFlagRecoversStraightLineDevLoadOverlap)
{
   auto run_case = [](unsigned dense_cap, unsigned *out_mem_ovl,
                      unsigned *out_max_reg, unsigned *out_scratch) {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);
      agx_builder *b = s.b;

      /* High-pressure peak in entry (>= 184 halves) so agx3b_frag_spilling is
       * true and conservative trial[0] disables straight-line sub-peak growth. */
      b->cursor = agx_after_block(s.entry);
      agx_index peak_vals[94];
      for (unsigned i = 0; i < ARRAY_SIZE(peak_vals); ++i)
         peak_vals[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
      agx_index entry_acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < ARRAY_SIZE(peak_vals); ++i)
         entry_acc = agx_fadd(b, entry_acc, peak_vals[i]);

      /* Sub-peak straight-line block with 6 serialized non-coherent device
       * loads and minimal live-in pressure. */
      b->cursor = agx_after_block(s.body);
      agx_index sum = entry_acc;
      for (unsigned i = 0; i < 6; ++i) {
         agx_index v = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(i * 4), AGX_FORMAT_I32, 0x1, 0,
                            false);
         sum = agx_fadd(b, sum, v);
      }
      agx_unit_test(b, sum);

      s.b->shader->m5_hoist_window = 32;
      s.b->shader->m5_dense_sample_cap = dense_cap;
      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats st = {};
      agx_measure_sample_overlaps(s.b->shader, &st);
      *out_mem_ovl = st.nonloop_mem_overlaps;

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      *out_max_reg = s.b->shader->max_reg + 1u;
      *out_scratch = s.b->shader->scratch_size_B;
      ralloc_free(s.mem);
   };

   unsigned base_ovl = 0, base_reg = 0, base_sc = 0;
   run_case(0, &base_ovl, &base_reg, &base_sc);
   EXPECT_EQ(base_ovl, 0u);

   /* Unflagged m5_dense_sample_cap leaves baseline straight-line behavior
    * unchanged when m5_hoist_window > 0. */
   unsigned unflagged_ovl = 0, unflagged_reg = 0, unflagged_sc = 0;
   run_case(152, &unflagged_ovl, &unflagged_reg, &unflagged_sc);
   EXPECT_EQ(unflagged_ovl, 0u);

   /* AGX_DENSE_CAP_AGX3B_SUBPEAK recovers straight-line sub-peak device_load
    * batching cleanly without raising peak register count or spilling. */
   unsigned subpeak_ovl = 0, subpeak_reg = 0, subpeak_sc = 0;
   run_case(152 | AGX_DENSE_CAP_AGX3B_SUBPEAK, &subpeak_ovl, &subpeak_reg,
            &subpeak_sc);
   EXPECT_GE(subpeak_ovl, 6u);
   EXPECT_LE(subpeak_reg, base_reg);
   EXPECT_EQ(subpeak_sc, base_sc);
}

TEST(Agx3BFragDenseSampleSchedule, HighPressureSubpeakFlagSkipsOverCapPeakBlock)
{
   frag_dense_shader s;
   frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);
   agx_block *sub_blk = agx_test_block(s.b->shader);
   agx_block_add_successor(s.body, sub_blk);

   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   /* Carry 78 32-bit values (156 halves > 144 cap) into s.body so s.body is an
    * over-cap peak block, then collapse them down to 1 scalar entering sub_blk. */
   agx_index live[78];
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   b->cursor = agx_after_block(s.body);
   agx_index peak_sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_load_to(b, s_dst, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i), agx_zero(), agx_null(),
                          AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      peak_sum = agx_fadd(b, peak_sum, s_dst);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      peak_sum = agx_fadd(b, peak_sum, live[i]);

   b->cursor = agx_after_block(sub_blk);
   agx_index sub_sum = peak_sum;
   for (unsigned i = 0; i < 6; ++i) {
      agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_texture_load_to(b, s_dst, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i), agx_zero(), agx_null(),
                          AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      sub_sum = agx_fadd(b, sub_sum, s_dst);
   }
   agx_unit_test(b, sub_sum);

   s.b->shader->m5_dense_sample_cap = 144 | AGX_DENSE_CAP_AGX3B_SUBPEAK;
   agx_ilp_schedule(s.b->shader);

   /* Over-cap peak block (ra_peak > 144) is skipped while sub-peak block
    * (ra_peak <= 144) batches samples cleanly. */
   EXPECT_EQ(samples_before_first_fadd(s.body), 1u);
   EXPECT_FALSE(s.body->no_hoist_loads);
   EXPECT_GE(samples_before_first_fadd(sub_blk), 4u);
   EXPECT_TRUE(sub_blk->no_hoist_loads);
   ralloc_free(s.mem);
}

TEST(Agx3BFragDenseSampleSchedule,
     HighPressureSubpeakFlagRecoversLoopSampleOverlap)
{
   auto run_case = [](unsigned dense_cap, unsigned *out_batch,
                      unsigned *out_loop_ovl) {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, true);
      agx_builder *b = s.b;

      b->cursor = agx_after_block(s.entry);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      /* High-pressure peak (> 184 halves) in entry so program_ra_peak exceeds
       * AGX_ILP_AGX3B_MAX_HALVES while the loop body stays sub-peak. */
      agx_index peak_vals[94];
      for (unsigned i = 0; i < ARRAY_SIZE(peak_vals); ++i)
         peak_vals[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
      agx_index entry_acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < ARRAY_SIZE(peak_vals); ++i)
         entry_acc = agx_fadd(b, entry_acc, peak_vals[i]);

      b->cursor = agx_after_block(s.body);
      agx_index sum = entry_acc;
      for (unsigned i = 0; i < 4; ++i) {
         agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_texture_load_to(b, s_dst, coords, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i), agx_zero(),
                             agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                             false, false);
         sum = agx_fadd(b, sum, s_dst);
      }
      agx_unit_test(b, sum);

      s.b->shader->m5_dense_sample_cap = dense_cap;
      agx_ilp_schedule(s.b->shader);

      *out_batch = samples_before_first_fadd(s.body);
      struct agx_sample_overlap_stats st = {};
      agx_measure_sample_overlaps(s.b->shader, &st);
      *out_loop_ovl = st.loop_overlaps;
      ralloc_free(s.mem);
   };

   unsigned sub_batch = 0, sub_ovl = 0;
   run_case(152 | AGX_DENSE_CAP_AGX3B_SUBPEAK, &sub_batch, &sub_ovl);
   EXPECT_GE(sub_batch, 3u);
   EXPECT_GT(sub_ovl, 0u);
}

TEST(Agx3VertexLatencyRecovery,
     AcceptanceGateForbidsCarriersCfDrainsAndMemDistDrops)
{
   struct agx_shader_info base =
      make_info(136, 1200, 1240, 20, 4, 2, 0, 0, 0, 0);
   base.device_loads = 48;
   base.nonloop_mem_overlaps = 20;
   base.nonloop_mem_issue_dist = 180;

   /* Ties keep baseline. */
   EXPECT_FALSE(agx3_vertex_latency_recovery_better(&base, &base, 136));

   /* Pure non-loop memory overlap + issue-distance win inside the tier with
    * unchanged carriers and CF drains is accepted. */
   struct agx_shader_info clean_win = base;
   clean_win.stats.instrs = 1204;
   clean_win.stats.native = 1244;
   clean_win.nonloop_mem_overlaps = 68;
   clean_win.nonloop_mem_issue_dist = 640;
   EXPECT_TRUE(agx3_vertex_latency_recovery_better(&base, &clean_win, 136));

   /* Unlike fragment recovery, vertex recovery strictly forbids any CF drain
    * increase even when base already has cf_drains > 0 and carriers drop. */
   struct agx_shader_info extra_cfd = clean_win;
   extra_cfd.stats.cf_drains = 3;
   extra_cfd.stats.carriers = 0;
   extra_cfd.nonloop_mem_overlaps = 120;
   extra_cfd.nonloop_mem_issue_dist = 1200;
   EXPECT_TRUE(agx3_frag_latency_recovery_better(&base, &extra_cfd, 136));
   EXPECT_FALSE(agx3_vertex_latency_recovery_better(&base, &extra_cfd, 136));

   /* Vertex recovery strictly forbids any wait-carrier increase even for a
    * large overlap gain that fragment recovery accepts. */
   struct agx_shader_info extra_car = clean_win;
   extra_car.stats.carriers = 5;
   extra_car.nonloop_mem_overlaps = 100;
   extra_car.nonloop_mem_issue_dist = 960;
   EXPECT_TRUE(agx3_frag_latency_recovery_better(&base, &extra_car, 136));
   EXPECT_FALSE(agx3_vertex_latency_recovery_better(&base, &extra_car, 136));

   /* Memory issue distance must not regress even when raw overlaps grow. */
   struct agx_shader_info shorter_dist = clean_win;
   shorter_dist.nonloop_mem_issue_dist = 170;
   EXPECT_FALSE(agx3_vertex_latency_recovery_better(&base, &shorter_dist, 136));

   /* Tier-limit overflow or spill/scratch introduction is rejected. */
   struct agx_shader_info over_tier = clean_win;
   over_tier.nr_gprs = 138;
   EXPECT_FALSE(agx3_vertex_latency_recovery_better(&base, &over_tier, 136));

   struct agx_shader_info spill_reg = clean_win;
   spill_reg.stats.spills = 1;
   EXPECT_FALSE(agx3_vertex_latency_recovery_better(&base, &spill_reg, 136));

   struct agx_shader_info scratch_reg = clean_win;
   scratch_reg.scratch_size = 16;
   EXPECT_FALSE(agx3_vertex_latency_recovery_better(&base, &scratch_reg, 136));
}

TEST(Agx3VertexLatencyRecovery, DenseDevLoadBatchingOnVertexStage)
{
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(agx_chip_name(c.chip));
      frag_dense_shader s;
      frag_dense_init(&s, c.enc, c.chip, false, true);
      s.b->shader->stage = MESA_SHADER_VERTEX;
      s.b->shader->nir->info.stage = MESA_SHADER_VERTEX;

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index live[24];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      b->cursor = agx_after_block(s.body);
      agx_index sum = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 8; ++i) {
         agx_index v = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(i * 4), AGX_FORMAT_I32, 0x1, 0,
                            false);
         sum = agx_fadd(b, sum, v);
      }
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         sum = agx_fadd(b, sum, live[i]);
      agx_unit_test(b, sum);

      struct agx_sample_overlap_stats before = {};
      agx_measure_sample_overlaps(s.b->shader, &before);
      EXPECT_EQ(before.nonloop_mem_overlaps, 0u);
      EXPECT_TRUE(before.has_multi_mem_block);

      s.b->shader->sample_sched_mode =
         agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST;
      s.b->shader->m5_dense_sample_cap = 104;
      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats after = {};
      agx_measure_sample_overlaps(s.b->shader, &after);
      EXPECT_GE(after.nonloop_mem_overlaps, 12u);
      EXPECT_TRUE(s.body->no_hoist_loads);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }
}

TEST(Agx3SpillDenseCompute, AcceptanceGateRejectsSpillAndCarrierRegressions)
{
   struct agx_shader_info base =
      make_info(136, 1800, 1950, 40, 8, 2, 0, 28, 4, 48);
   base.stats.spills = 11;
   base.stats.fills = 11;
   base.ra_spill_bytes = 44;
   base.loop_ra_spill_ops = 0;
   base.scratch_size = 44;
   base.device_loads = 24;
   base.nonloop_mem_overlaps = 8;
   base.loop_sample_overlaps = 2;
   base.loop_mem_overlaps = 4;
   base.loop_carriers = 1;

   /* Ties keep baseline. */
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &base));

   /* Clean non-loop sample overlap + dist win inside tier with unchanged
    * spills/scratch is accepted (with bounded +1 carrier for >= 16 overlaps
    * and >= 64 issue-distance gain). */
   struct agx_shader_info win = base;
   win.nonloop_sample_overlaps = 24;
   win.nonloop_sample_issue_dist = 240;
   win.nonloop_mem_overlaps = 24;
   win.stats.carriers = 9;
   EXPECT_TRUE(agx3_cs_spill_dense_sched_better(&base, &win));

   /* Fewer spills with non-regressed overlaps is accepted. */
   struct agx_shader_info fewer_spills = base;
   fewer_spills.stats.spills = 10;
   EXPECT_TRUE(agx3_cs_spill_dense_sched_better(&base, &fewer_spills));

   /* Small overlap gain (< 16) cannot add a wait carrier. */
   struct agx_shader_info small_car = base;
   small_car.nonloop_sample_overlaps = 12;
   small_car.nonloop_sample_issue_dist = 140;
   small_car.stats.carriers = 9;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &small_car));

   /* Any spill, fill, spill-byte, loop-spill, scratch, drain, loop-carrier,
    * occupancy-tier, or overlap regression is strictly rejected. */
   struct agx_shader_info bad = win;
   bad.stats.spills = base.stats.spills + 1;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.stats.fills = base.stats.fills + 1;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.ra_spill_bytes = base.ra_spill_bytes + 4;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.loop_ra_spill_ops = base.loop_ra_spill_ops + 1;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.scratch_size = base.scratch_size + 16;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.stats.cf_drains = base.stats.cf_drains + 1;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.stats.loop_cf_drains = base.stats.loop_cf_drains + 1;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.loop_carriers = base.loop_carriers + 1;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.nr_gprs = 140;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.loop_sample_overlaps = base.loop_sample_overlaps - 1;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));

   bad = win;
   bad.loop_mem_overlaps = base.loop_mem_overlaps - 1;
   EXPECT_FALSE(agx3_cs_spill_dense_sched_better(&base, &bad));
}

TEST(Agx3SpillDenseCompute,
     BatchesChainedBindlessSamplesWithHighLiveInAndSubpeakSkip)
{
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(agx_chip_name(c.chip));

      /* Part A: High live-in (36 f32s = 72h + coords) + 16 independent chained
       * bindless device_load -> texture_load chains under PRESSURE_FIRST mode
       * (mirrors spilling compute shaders like 16-tap bindless sampling). */
      {
         frag_dense_shader s;
         frag_dense_init(&s, c.enc, c.chip, false, true);
         s.b->shader->stage = MESA_SHADER_COMPUTE;
         s.b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
         s.b->shader->nir->info.workgroup_size[0] = 64;
         s.b->shader->nir->info.workgroup_size[1] = 1;
         s.b->shader->nir->info.workgroup_size[2] = 1;

         agx_builder *b = s.b;
         b->cursor = agx_after_block(s.entry);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_instr *cc = agx_collect_to(b, coords, 2);
         cc->src[0] = cx;
         cc->src[1] = cy;

         agx_index live[36];
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

         b->cursor = agx_after_block(s.body);
         agx_index sum = agx_mov_imm(b, 32, 0);
         for (unsigned i = 0; i < 16; ++i) {
            agx_index desc = agx_temp(b->shader, AGX_SIZE_64);
            agx_device_load_to(b, desc, agx_uniform(0, AGX_SIZE_64),
                               agx_immediate(i * 8), AGX_FORMAT_I32, 0x3, 0,
                               false);
            agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_texture_load_to(b, s_dst, coords, agx_immediate(0), desc,
                                agx_immediate(0), agx_zero(), agx_null(),
                                AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1, false,
                                false);
            sum = agx_fadd(b, sum, s_dst);
         }
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            sum = agx_fadd(b, sum, live[i]);
         agx_unit_test(b, sum);

         struct agx_sample_overlap_stats before = {};
         agx_measure_sample_overlaps(s.b->shader, &before);
         EXPECT_EQ(before.nonloop_overlaps, 0u);
         EXPECT_EQ(before.nonloop_mem_overlaps, 0u);

         s.b->shader->sample_sched_mode =
            agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST;
         s.b->shader->m5_dense_sample_cap = 132;
         agx_ilp_schedule(s.b->shader);

         struct agx_sample_overlap_stats after = {};
         agx_measure_sample_overlaps(s.b->shader, &after);
         EXPECT_GE(after.nonloop_overlaps, 12u);
         EXPECT_GE(after.nonloop_mem_overlaps, 12u);

         agx_ra(s.b->shader);
         EXPECT_FALSE(s.b->shader->ra_failed);
         EXPECT_LE(s.b->shader->max_reg + 1u, 136u);
         EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
         ralloc_free(s.mem);
      }

      /* Part B: AGX_DENSE_CAP_SUBPEAK skips over-cap peak compute blocks while
       * batching sub-peak compute multi-sample blocks cleanly. */
      {
         frag_dense_shader s;
         frag_dense_init(&s, c.enc, c.chip, false, true);
         s.b->shader->stage = MESA_SHADER_COMPUTE;
         s.b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
         s.b->shader->nir->info.workgroup_size[0] = 64;
         s.b->shader->nir->info.workgroup_size[1] = 1;
         s.b->shader->nir->info.workgroup_size[2] = 1;
         agx_block *sub_blk = agx_test_block(s.b->shader);
         agx_block_add_successor(s.body, sub_blk);

         agx_builder *b = s.b;
         b->cursor = agx_after_block(s.entry);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_instr *cc = agx_collect_to(b, coords, 2);
         cc->src[0] = cx;
         cc->src[1] = cy;

         /* Carry 64 f32s (128h > 120 cap) into s.body, then collapse to 1
          * scalar before entering sub_blk. */
         agx_index live[64];
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

         b->cursor = agx_after_block(s.body);
         agx_index peak_sum = agx_mov_imm(b, 32, 0);
         for (unsigned i = 0; i < 4; ++i) {
            agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_texture_load_to(b, s_dst, coords, agx_immediate(0),
                                agx_immediate(0), agx_immediate(i), agx_zero(),
                                agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                                0x1, false, false);
            peak_sum = agx_fadd(b, peak_sum, s_dst);
         }
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            peak_sum = agx_fadd(b, peak_sum, live[i]);

         b->cursor = agx_after_block(sub_blk);
         agx_index sub_sum = peak_sum;
         for (unsigned i = 0; i < 6; ++i) {
            agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_texture_load_to(b, s_dst, coords, agx_immediate(0),
                                agx_immediate(0), agx_immediate(i), agx_zero(),
                                agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                                0x1, false, false);
            sub_sum = agx_fadd(b, sub_sum, s_dst);
         }
         agx_unit_test(b, sub_sum);

         s.b->shader->sample_sched_mode =
            agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST;
         s.b->shader->m5_dense_sample_cap = 120 | AGX_DENSE_CAP_SUBPEAK;
         agx_ilp_schedule(s.b->shader);

         EXPECT_EQ(samples_before_first_fadd(s.body), 1u);
         EXPECT_FALSE(s.body->no_hoist_loads);
         EXPECT_GE(samples_before_first_fadd(sub_blk), 3u);
         EXPECT_TRUE(sub_blk->no_hoist_loads);
         ralloc_free(s.mem);
      }
   }
}

TEST(Agx3FragSubpeakOverlap, M5HighPressureAndCliffBudgetSubpeakRecovery)
{
   enum agx_chip chips[] = {AGX_CHIP_G17S, AGX_CHIP_G18G};
   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(agx_chip_name(chip));

      /* Case A: High-pressure (>= 244h entry peak) M5/G18G fragment shader
       * with a sub-peak straight-line device_load block (240h RA demand,
       * above baseline spill_ceil=220h and zero-growth cap=236h, below
       * sub-peak dense_cap=244h). */
      {
         auto run_devload = [&](unsigned dense_cap, unsigned *out_mem_ovl,
                                unsigned *out_max_reg, unsigned *out_sc) {
            frag_dense_shader s;
            frag_dense_init(&s, AGX_ISA_ENCODING_AGX3C, chip, false, true);
            agx_builder *b = s.b;

            /* 121 live f32s (242h + acc/tmp = 246h >= 252 - 8) in entry
             * triggers m5_frag_spilling while fitting inside 248h RA budget. */
            b->cursor = agx_after_block(s.entry);
            agx_index peak_vals[121];
            for (unsigned i = 0; i < ARRAY_SIZE(peak_vals); ++i)
               peak_vals[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
            agx_index acc = agx_mov_imm(b, 32, 0);
            for (unsigned i = 0; i < ARRAY_SIZE(peak_vals); ++i)
               acc = agx_fadd(b, acc, peak_vals[i]);

            /* Keep 114 f32s (228h) + acc (2h) + load (2h) = 232h in s.body:
             * baseline spill_ceil = 252 - 32 = 220h gives 0 growth (cannot
             * overlap loads); subpeak dense_cap = 244 lifts spill_ceil to
             * MIN2(244, program_peak - 8 = 238) so load_growth = 6 batches the
             * 6 device loads cleanly without growing shader peak GPRs. */
            agx_index sub_live[114];
            for (unsigned i = 0; i < ARRAY_SIZE(sub_live); ++i)
               sub_live[i] = agx_mov_imm(b, 32, 0x40000000u + i);

            b->cursor = agx_after_block(s.body);
            agx_index sum = acc;
            for (unsigned i = 0; i < 6; ++i) {
               agx_index v = agx_temp(b->shader, AGX_SIZE_32);
               agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64),
                                  agx_immediate(i * 4), AGX_FORMAT_I32, 0x1, 0,
                                  false);
               sum = agx_fadd(b, sum, v);
            }
            for (unsigned i = 0; i < ARRAY_SIZE(sub_live); ++i)
               sum = agx_fadd(b, sum, sub_live[i]);
            agx_unit_test(b, sum);

            s.b->shader->m5_hoist_window = 32;
            s.b->shader->m5_dense_sample_cap = dense_cap;
            agx_ilp_schedule(s.b->shader);

            struct agx_sample_overlap_stats st = {};
            agx_measure_sample_overlaps(s.b->shader, &st);
            *out_mem_ovl = st.nonloop_mem_overlaps;

            agx_ra(s.b->shader);
            EXPECT_FALSE(s.b->shader->ra_failed);
            *out_max_reg = s.b->shader->max_reg + 1u;
            *out_sc = s.b->shader->scratch_size_B;
            ralloc_free(s.mem);
         };

         unsigned base_ovl = 0, base_reg = 0, base_sc = 0;
         run_devload(0, &base_ovl, &base_reg, &base_sc);
         EXPECT_EQ(base_ovl, 0u);

         unsigned sub_ovl = 0, sub_reg = 0, sub_sc = 0;
         run_devload(244 | AGX_DENSE_CAP_SUBPEAK, &sub_ovl, &sub_reg, &sub_sc);
         EXPECT_GE(sub_ovl, 4u);
         EXPECT_LE(sub_reg, base_reg);
         EXPECT_EQ(sub_sc, 0u);
      }

      /* Case B: Over-cap peak block (ra_peak > 224) is skipped while a 3-sample
       * low-SFU sub-peak block (ra_peak <= 224) batches under
       * AGX_DENSE_CAP_SUBPEAK on M5/G18G. */
      {
         frag_dense_shader s;
         frag_dense_init(&s, AGX_ISA_ENCODING_AGX3C, chip, false, true);
         agx_block *sub_blk = agx_test_block(s.b->shader);
         agx_block_add_successor(s.body, sub_blk);

         agx_builder *b = s.b;
         b->cursor = agx_after_block(s.entry);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_instr *cc = agx_collect_to(b, coords, 2);
         cc->src[0] = cx;
         cc->src[1] = cy;

         agx_index live[115];
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

         b->cursor = agx_after_block(s.body);
         agx_index peak_sum = agx_mov_imm(b, 32, 0);
         for (unsigned i = 0; i < 4; ++i) {
            agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_texture_load_to(b, s_dst, coords, agx_immediate(0),
                                agx_immediate(0), agx_immediate(i), agx_zero(),
                                agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                                0x1, false, false);
            peak_sum = agx_fadd(b, peak_sum, s_dst);
         }
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            peak_sum = agx_fadd(b, peak_sum, live[i]);

         b->cursor = agx_after_block(sub_blk);
         agx_index sub_sum = peak_sum;
         for (unsigned i = 0; i < 3; ++i) {
            agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_texture_load_to(b, s_dst, coords, agx_immediate(0),
                                agx_immediate(0), agx_immediate(i), agx_zero(),
                                agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                                0x1, false, false);
            sub_sum = agx_fadd(b, sub_sum, s_dst);
         }
         agx_unit_test(b, sub_sum);

         s.b->shader->m5_dense_sample_cap = 224 | AGX_DENSE_CAP_SUBPEAK;
         agx_ilp_schedule(s.b->shader);

         EXPECT_EQ(samples_before_first_fadd(s.body), 1u);
         EXPECT_FALSE(s.body->no_hoist_loads);
         EXPECT_GE(samples_before_first_fadd(sub_blk), 2u);
         EXPECT_TRUE(sub_blk->no_hoist_loads);
         ralloc_free(s.mem);
      }

      /* Case C: Cliff-rescued fragment shader (frag_register_budget = 192,
       * entry peak > 200h, sub-peak block with 6 samples) batches the sub-peak
       * block strictly below 176h without overflowing the 192h file budget. */
      {
         frag_dense_shader s;
         frag_dense_init(&s, AGX_ISA_ENCODING_AGX3C, chip, false, true);
         agx_block *sub_blk = agx_test_block(s.b->shader);
         agx_block_add_successor(s.body, sub_blk);

         agx_builder *b = s.b;
         b->cursor = agx_after_block(s.entry);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_instr *cc = agx_collect_to(b, coords, 2);
         cc->src[0] = cx;
         cc->src[1] = cy;

         agx_index live[98];
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

         b->cursor = agx_after_block(s.body);
         agx_index peak_sum = agx_mov_imm(b, 32, 0);
         for (unsigned i = 0; i < 4; ++i) {
            agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_texture_load_to(b, s_dst, coords, agx_immediate(0),
                                agx_immediate(0), agx_immediate(i), agx_zero(),
                                agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                                0x1, false, false);
            peak_sum = agx_fadd(b, peak_sum, s_dst);
         }
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            peak_sum = agx_fadd(b, peak_sum, live[i]);

         b->cursor = agx_after_block(sub_blk);
         agx_index sub_sum = peak_sum;
         for (unsigned i = 0; i < 6; ++i) {
            agx_index s_dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_texture_load_to(b, s_dst, coords, agx_immediate(0),
                                agx_immediate(0), agx_immediate(i), agx_zero(),
                                agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                                0x1, false, false);
            sub_sum = agx_fadd(b, sub_sum, s_dst);
         }
         agx_unit_test(b, sub_sum);

         s.b->shader->frag_register_budget = 192;
         s.b->shader->m5_dense_sample_cap = 176 | AGX_DENSE_CAP_SUBPEAK;
         agx_ilp_schedule(s.b->shader);

         EXPECT_EQ(samples_before_first_fadd(s.body), 1u);
         EXPECT_FALSE(s.body->no_hoist_loads);
         EXPECT_GE(samples_before_first_fadd(sub_blk), 3u);
         EXPECT_TRUE(sub_blk->no_hoist_loads);
         ralloc_free(s.mem);
      }
   }
}

TEST(AgxFlatVertexSamples, BatchesZeroAndOneLoadMultiTexBlocksAcrossAllGPUs)
{
   struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      unsigned tier_cap;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, 104},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 96},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 104},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, 104},
   };

   for (const auto &c : cases) {
      for (unsigned nr_loads = 0; nr_loads <= 1; ++nr_loads) {
         SCOPED_TRACE(std::string(agx_chip_name(c.chip)) +
                      " loads=" + std::to_string(nr_loads));
         frag_dense_shader s;
         frag_dense_init(&s, c.enc, c.chip, false, true);
         s.b->shader->stage = MESA_SHADER_VERTEX;
         s.b->shader->nir->info.stage = MESA_SHADER_VERTEX;

         agx_builder *b = s.b;
         b->cursor = agx_after_block(s.entry);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
         agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index cz = agx_preload(b, agx_register(4, AGX_SIZE_32));
         agx_instr *cc = agx_collect_to(b, coords, 3);
         cc->src[0] = cx;
         cc->src[1] = cy;
         cc->src[2] = cz;

         agx_index live[16];
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

         b->cursor = agx_after_block(s.body);
         agx_index sum = agx_mov_imm(b, 32, 0);
         if (nr_loads == 1) {
            agx_index v = agx_temp(b->shader, AGX_SIZE_32);
            agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64),
                               agx_immediate(0), AGX_FORMAT_I32, 0x1, 0, false);
            sum = agx_fadd(b, sum, v);
         }
         for (unsigned i = 0; i < 3; ++i) {
            agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
            agx_texture_load_to(b, texel, coords, agx_immediate(0),
                                agx_immediate(0), agx_immediate(i), agx_zero(),
                                agx_null(), AGX_DIM_3D, AGX_LOD_MODE_LOD_MIN,
                                0xf, false, false);
            agx_instr *sp = agx_split(b, 4, texel);
            for (unsigned ch = 0; ch < 4; ++ch)
               sp->dest[ch] = agx_temp(b->shader, AGX_SIZE_32);
            sum = agx_fadd(b, sum,
                           agx_fadd(b, agx_fadd(b, sp->dest[0], sp->dest[1]),
                                    agx_fadd(b, sp->dest[2], sp->dest[3])));
         }
         for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
            sum = agx_fadd(b, sum, live[i]);
         agx_unit_test(b, sum);

         struct agx_sample_overlap_stats before = {};
         agx_measure_sample_overlaps(s.b->shader, &before);
         EXPECT_EQ(before.nonloop_overlaps, 0u);

         agx_ilp_schedule(s.b->shader);

         struct agx_sample_overlap_stats after = {};
         agx_measure_sample_overlaps(s.b->shader, &after);
         EXPECT_GE(after.nonloop_overlaps, 2u);
         EXPECT_GE(samples_before_first_fadd(s.body), 2u);

         agx_ra(s.b->shader);
         EXPECT_FALSE(s.b->shader->ra_failed);
         EXPECT_LE(s.b->shader->max_reg + 1u, c.tier_cap);
         EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
         ralloc_free(s.mem);
      }
   }

   /* Fail-closed: straight-line 3-sample vertex blocks writing memory stay
    * serialized (bypassing flat_vertex_samples). */
   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, true);
      s.b->shader->stage = MESA_SHADER_VERTEX;
      s.b->shader->nir->info.stage = MESA_SHADER_VERTEX;
      emit_serialized_scalar_samples(&s, 3, 16, false, false, false, true);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(samples_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }
}

static void
emit_2d_array_gather_pcf_taps(frag_dense_shader *s, unsigned n,
                              unsigned live_in_scalars)
{
   agx_builder *b = s->b;
   b->cursor = agx_after_block(s->entry);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index layer = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index frac_x = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index frac_y = agx_preload(b, agx_register(8, AGX_SIZE_32));

   agx_index live[64];
   CHECK(live_in_scalars <= ARRAY_SIZE(live));
   for (unsigned i = 0; i < live_in_scalars; ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   b->cursor = agx_after_block(s->body);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < n; ++i) {
      agx_index tap_x = agx_fadd(b, cx, agx_mov_imm(b, 32, 0x3d000000u + i));
      agx_index tap_y = agx_fadd(b, cy, agx_mov_imm(b, 32, 0x3d800000u + i));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *cc = agx_collect_to(b, coords, 3);
      cc->src[0] = tap_x;
      cc->src[1] = tap_y;
      cc->src[2] = layer;

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, texel, coords, agx_immediate(0),
                            agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_null(), AGX_DIM_2D_ARRAY,
                            AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
                            AGX_GATHER_R, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

      /* Consume all four gather channels, then run independent per-tap
       * threshold/weight ALU before reducing down to a single scalar. */
      agx_index d0 = agx_fadd(b, sp->dest[0], agx_mov_imm(b, 32, 0x3f800000u));
      agx_index d1 = agx_fadd(b, sp->dest[1], agx_mov_imm(b, 32, 0x3f800000u));
      agx_index d2 = agx_fadd(b, sp->dest[2], agx_mov_imm(b, 32, 0x3f800000u));
      agx_index d3 = agx_fadd(b, sp->dest[3], agx_mov_imm(b, 32, 0x3f800000u));
      agx_index w0 = agx_ffma(b, frac_x, tap_x, frac_y);
      agx_index w1 = agx_ffma(b, frac_y, tap_y, w0);
      agx_index w2 = agx_fadd(b, w0, w1);
      agx_index w3 = agx_fadd(b, w1, tap_x);
      agx_index c0 = agx_fadd(b, d0, w0);
      agx_index c1 = agx_fadd(b, d1, w1);
      agx_index c2 = agx_fadd(b, d2, w2);
      agx_index c3 = agx_fadd(b, d3, w3);
      agx_index m0 = agx_ffma(b, frac_x, agx_fadd(b, c0, c1), c0);
      agx_index m1 = agx_ffma(b, frac_x, agx_fadd(b, c2, c3), c2);
      acc = agx_fadd(b, acc, agx_ffma(b, frac_y, agx_fadd(b, m0, m1), m0));
   }

   for (unsigned i = 0; i < live_in_scalars; ++i)
      acc = agx_fadd(b, acc, live[i]);
   agx_unit_test(b, acc);
}

TEST(Agx3bFragDenseSampleSchedule, Gather2DArrayDrainAndMidPressureSubpeak)
{
   /* Straight-line 6-tap 2D_ARRAY gather block: trial[0] stays conservative,
    * while trial-gated AGX_DENSE_CAP_AGX3B_SUBPEAK batches gathers and drains
    * completed taps' independent threshold/reduction ALU inside 128 halves. */
   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);
      emit_2d_array_gather_pcf_taps(&s, 6, 36);

      agx_ilp_schedule(s.b->shader);
      struct agx_sample_overlap_stats trial0 = {};
      agx_measure_sample_overlaps(s.b->shader, &trial0);
      EXPECT_EQ(trial0.nonloop_overlaps, 0u);
      ralloc_free(s.mem);
   }

   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true);
      emit_2d_array_gather_pcf_taps(&s, 6, 36);

      s.b->shader->m5_dense_sample_cap = 128u | AGX_DENSE_CAP_AGX3B_SUBPEAK;
      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats after = {};
      agx_measure_sample_overlaps(s.b->shader, &after);
      EXPECT_GE(after.nonloop_overlaps, 4u);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 128u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }

   /* Loop-body 4-tap 2D_ARRAY gather block under mid-pressure (128h)
    * AGX_DENSE_CAP_AGX3B_SUBPEAK: subpeak cap uses the full trial dense cap
    * rather than subtracting 16h, unlocking loop overlap inside 128 halves. */
   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, true, false);
      emit_2d_array_gather_pcf_taps(&s, 4, 34);

      s.b->shader->m5_dense_sample_cap = 128u | AGX_DENSE_CAP_AGX3B_SUBPEAK;
      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats after = {};
      agx_measure_sample_overlaps(s.b->shader, &after);
      EXPECT_GE(after.loop_overlaps, 2u);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 128u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }
}

TEST(Agx3bComputeDenseSample, TrailingWriteReductionLoopVsInterleavedCopyLoop)
{
   /* Case A: Compute reduction loop with 12 independent TEXTURE_LOADs, one
    * scalar DEVICE_LOAD, reduction ALU, and a single trailing IMAGE_WRITE at
    * the end of the loop body. Because no sample follows a write, it must NOT
    * be clamped to copy-loop mode (4 samples) and should overlap deeply inside
    * the 104-half top occupancy tier. */
   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15S, true, false);
      s.b->shader->stage = MESA_SHADER_COMPUTE;
      s.b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      s.b->shader->nir->info.workgroup_size[0] = 16;
      s.b->shader->nir->info.workgroup_size[1] = 16;
      s.b->shader->nir->info.workgroup_size[2] = 1;

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index ptr = agx_preload(b, agx_register(0, AGX_SIZE_64));
      agx_index cx = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      b->cursor = agx_after_block(s.body);
      agx_index param = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, param, ptr, agx_zero(), AGX_FORMAT_I32, 0x1, 0, 0);
      agx_index acc = param;
      for (unsigned i = 0; i < 12; ++i) {
         agx_index ox = agx_iadd(b, cx, agx_immediate(i), 0);
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = ox;
         col->src[1] = cy;
         agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_texture_load_to(b, dst, c, agx_immediate(0), agx_immediate(0),
                             agx_immediate(0), agx_zero(), agx_null(),
                             AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                             false);
         agx_instr *sp = agx_split(b, 4, dst);
         for (unsigned k = 0; k < 4; ++k)
            sp->dest[k] = agx_temp(b->shader, AGX_SIZE_32);
         acc = agx_fadd(b, acc, agx_fadd(b, sp->dest[0], sp->dest[1]));
      }
      agx_image_write(b, acc, coords, agx_zero(),
                      agx_uniform(8, AGX_SIZE_64),
                      agx_register(28, AGX_SIZE_32), AGX_DIM_2D, false);

      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats stats = {};
      agx_measure_sample_overlaps(s.b->shader, &stats);
      EXPECT_GE(stats.loop_overlaps, 36u);

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }

   /* Case B: Interleaved copy loop (sample followed by image_write, then more
    * samples) stays in bounded copy-loop mode cleanly without spilling. */
   {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15S, true, false);
      s.b->shader->stage = MESA_SHADER_COMPUTE;
      s.b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      s.b->shader->nir->info.workgroup_size[0] = 16;
      s.b->shader->nir->info.workgroup_size[1] = 16;
      s.b->shader->nir->info.workgroup_size[2] = 1;

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index cx = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(6, AGX_SIZE_32));

      b->cursor = agx_after_block(s.body);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index ox = agx_iadd(b, cx, agx_immediate(i), 0);
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = ox;
         col->src[1] = cy;
         agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
         agx_texture_load_to(b, dst, c, agx_immediate(0), agx_immediate(0),
                             agx_immediate(0), agx_zero(), agx_null(),
                             AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                             false);
         agx_image_write(b, dst, c, agx_zero(),
                         agx_uniform(8, AGX_SIZE_64),
                         agx_register(28, AGX_SIZE_32), AGX_DIM_2D, false);
      }

      agx_ilp_schedule(s.b->shader);
      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
      EXPECT_EQ(s.b->shader->scratch_size_B, 0u);
      ralloc_free(s.mem);
   }
}

TEST(Agx3bComputeDenseSample, DrainFlagRecoversHighPressureOverlapInTier)
{
   /* Straight-line 12-tap compute texture block with 34 live-in f32s (68h)
    * under AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST: AGX_DENSE_CAP_DRAIN batches
    * multi-tap waves while draining completed taps to stay within 104 halves
    * and zero spills. */
   auto run = [&](unsigned dense_cap, unsigned *out_ovl, unsigned *out_reg,
                  unsigned *out_sc) {
      frag_dense_shader s;
      frag_dense_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15S, false, true);
      s.b->shader->stage = MESA_SHADER_COMPUTE;
      s.b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      s.b->shader->nir->info.workgroup_size[0] = 64;
      s.b->shader->nir->info.workgroup_size[1] = 1;
      s.b->shader->nir->info.workgroup_size[2] = 1;

      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.entry);
      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index live[34];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      b->cursor = agx_after_block(s.body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 12; ++i) {
         agx_index ox = agx_fadd(b, cx, agx_mov_imm(b, 32, 0x3d000000u + i));
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = ox;
         col->src[1] = cy;
         agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
         agx_texture_sample_to(b, dst, c, agx_immediate(0), agx_immediate(0),
                               agx_immediate(0), agx_zero(), agx_null(),
                               AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0, false,
                               false, false, AGX_GATHER_NONE, false)->mask = 0xf;
         agx_instr *sp = agx_split(b, 4, dst);
         for (unsigned k = 0; k < 4; ++k)
            sp->dest[k] = agx_temp(b->shader, AGX_SIZE_16);
         agx_index w0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
         agx_index w1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
         agx_index w = agx_fadd(b, w0, w1);
         agx_index next_acc = agx_temp(b->shader, AGX_SIZE_32);
         agx_fadd_to(b, next_acc, acc, w);
         acc = next_acc;
      }
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         acc = agx_fadd(b, acc, live[i]);
      agx_unit_test(b, acc);

      s.b->shader->sample_sched_mode =
         agx_context::AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST;
      s.b->shader->m5_dense_sample_cap = dense_cap;
      agx_ilp_schedule(s.b->shader);

      struct agx_sample_overlap_stats stats = {};
      agx_measure_sample_overlaps(s.b->shader, &stats);
      *out_ovl = stats.nonloop_overlaps;

      agx_ra(s.b->shader);
      EXPECT_FALSE(s.b->shader->ra_failed);
      *out_reg = s.b->shader->max_reg + 1u;
      *out_sc = s.b->shader->scratch_size_B;
      ralloc_free(s.mem);
   };

   unsigned base_ovl = 0, base_reg = 0, base_sc = 0;
   unsigned drain_ovl = 0, drain_reg = 0, drain_sc = 0;
   run(0, &base_ovl, &base_reg, &base_sc);
   run(104u | AGX_DENSE_CAP_DRAIN, &drain_ovl, &drain_reg, &drain_sc);
   EXPECT_GT(drain_ovl, base_ovl);
   EXPECT_GE(drain_ovl, 12u);
   EXPECT_LE(drain_reg, 104u);
   EXPECT_EQ(drain_sc, 0u);
}

} /* namespace */
