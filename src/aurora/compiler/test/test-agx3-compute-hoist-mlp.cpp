/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

extern "C" {
#include "agx_compile.h"
#include "agx_compiler.h"
}

namespace {

static struct agx_shader_info
make_compute_info(unsigned nr_gprs, unsigned loop_device_loads,
                  unsigned loop_mem_overlaps, unsigned loop_mem_issue_dist)
{
   struct agx_shader_info info = {};
   info.nr_gprs = nr_gprs;
   info.loop_device_loads = loop_device_loads;
   info.loop_mem_overlaps = loop_mem_overlaps;
   info.loop_mem_issue_dist = loop_mem_issue_dist;
   return info;
}

TEST(Agx3ComputeHoistMlp, ProtectsSingleTierCollapseRejectsMultiTierAndSmallDrop)
{
   /* Positive 1 (mxfp4 n=8 shape): single occupancy step 248g (384 thr) ->
    * 232g (448 thr, +16.7% < 20%) collapsing loop_mem_overlaps 3.6x and
    * loop_mem_issue_dist 6.0x must be rejected. */
   struct agx_shader_info mxfp4_hoisted =
      make_compute_info(248, 672, 5895, 44106);
   struct agx_shader_info mxfp4_unhoisted =
      make_compute_info(232, 672, 1622, 7291);
   EXPECT_TRUE(
      agx3_compute_unhoist_collapses_loop_mlp(&mxfp4_hoisted, &mxfp4_unhoisted));

   /* Positive 2 (FA576 nb=1 shape): 160g (640 thr) -> 144g (704 thr, +10.0%)
    * collapsing loop_mem_overlaps 833 -> 19 and issue_dist 5780 -> 191. */
   struct agx_shader_info fa_hoisted = make_compute_info(160, 140, 833, 5780);
   struct agx_shader_info fa_unhoisted = make_compute_info(144, 140, 19, 191);
   EXPECT_TRUE(
      agx3_compute_unhoist_collapses_loop_mlp(&fa_hoisted, &fa_unhoisted));

   /* Positive 3: exact threshold boundary (ldl=64, lm_ovl=512 -> 256,
    * lm_dist=3000 -> 1000, 384 -> 448 thr). */
   struct agx_shader_info edge_hoisted = make_compute_info(248, 64, 512, 3000);
   struct agx_shader_info edge_unhoisted = make_compute_info(232, 64, 256, 1000);
   EXPECT_TRUE(
      agx3_compute_unhoist_collapses_loop_mlp(&edge_hoisted, &edge_unhoisted));

   /* Negative 1 (iq4_xs n=4 shape): +2 occupancy steps (232g/448 -> 184g/576,
    * +28.6% >= 20%) must still allow unhoisting. */
   struct agx_shader_info multi_hoisted =
      make_compute_info(232, 184, 2450, 15918);
   struct agx_shader_info multi_unhoisted =
      make_compute_info(184, 184, 500, 2000);
   EXPECT_FALSE(
      agx3_compute_unhoist_collapses_loop_mlp(&multi_hoisted, &multi_unhoisted));

   /* Negative 2: exact 20% occupancy lift boundary (160g/640 -> 136g/768,
    * 768 * 5 == 640 * 6) must allow unhoisting. */
   struct agx_shader_info pct20_hoisted = make_compute_info(160, 200, 2000, 12000);
   struct agx_shader_info pct20_unhoisted = make_compute_info(136, 200, 400, 2000);
   EXPECT_FALSE(
      agx3_compute_unhoist_collapses_loop_mlp(&pct20_hoisted, &pct20_unhoisted));

   /* Negative 3: spilling hoisted or unhoisted shader (e.g. q6_K n=8) must
    * still allow unhoisting to eliminate spills. */
   struct agx_shader_info spill_hoisted = mxfp4_hoisted;
   spill_hoisted.stats.spills = 10;
   EXPECT_FALSE(
      agx3_compute_unhoist_collapses_loop_mlp(&spill_hoisted, &mxfp4_unhoisted));

   struct agx_shader_info scratch_hoisted = mxfp4_hoisted;
   scratch_hoisted.scratch_size = 16;
   EXPECT_FALSE(agx3_compute_unhoist_collapses_loop_mlp(&scratch_hoisted,
                                                        &mxfp4_unhoisted));

   /* Negative 4: loop_device_loads below 64 or loop_mem_overlaps below 512. */
   struct agx_shader_info low_ldl = make_compute_info(248, 63, 512, 3000);
   EXPECT_FALSE(
      agx3_compute_unhoist_collapses_loop_mlp(&low_ldl, &edge_unhoisted));

   struct agx_shader_info low_ovl = make_compute_info(248, 64, 511, 3000);
   EXPECT_FALSE(
      agx3_compute_unhoist_collapses_loop_mlp(&low_ovl, &edge_unhoisted));

   /* Negative 5: overlap drop < 2x or issue-distance drop < 3x (iq4_xs n=5
    * shape: 15086 -> 5077 is 2.97x < 3x). */
   struct agx_shader_info small_ovl_drop = make_compute_info(232, 64, 257, 1000);
   EXPECT_FALSE(
      agx3_compute_unhoist_collapses_loop_mlp(&edge_hoisted, &small_ovl_drop));

   struct agx_shader_info small_dist_drop = make_compute_info(232, 64, 256, 1001);
   EXPECT_FALSE(
      agx3_compute_unhoist_collapses_loop_mlp(&edge_hoisted, &small_dist_drop));

   /* Negative 6: same or lower occupancy or null/zero-GPR inputs. */
   struct agx_shader_info same_occ = make_compute_info(240, 672, 100, 100);
   EXPECT_FALSE(
      agx3_compute_unhoist_collapses_loop_mlp(&mxfp4_hoisted, &same_occ));
   EXPECT_FALSE(agx3_compute_unhoist_collapses_loop_mlp(NULL, &mxfp4_unhoisted));
   EXPECT_FALSE(agx3_compute_unhoist_collapses_loop_mlp(&mxfp4_hoisted, NULL));
}

} // namespace
