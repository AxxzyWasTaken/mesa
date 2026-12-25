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
    *    inside 184h (unlike trial[0]'s conservative 160h cube cap). */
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

} /* namespace */
