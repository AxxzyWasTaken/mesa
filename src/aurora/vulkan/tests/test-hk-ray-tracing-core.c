/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for hk_ray_tracing_core launch group decomposition and the
 * 2D 8x4 / 1D 32x1 invocation-id mapping shared with hk_ray_tracing_pipeline.c
 * and libagx/trace_rays.h across direct and indirect dispatch paths.
 */

#undef NDEBUG
#include "hk_ray_tracing_core.h"
#include "aurora/libagx/trace_rays.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef ARRAY_SIZE
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#endif

/* The block must be the one that the grid helper of an indirect dispatch
 * publishes for the same group counts (hk_build_g17p_grid_helper()): each
 * count times the workgroup size, in 32 bits, and the size. A trace that is
 * empty on an axis has no threads on it either way. */
static void
check_geometry(uint32_t w, uint32_t h, uint32_t d)
{
   const uint32_t local[3] = {
      HK_RT_WORKGROUP_SIZE_X,
      HK_RT_WORKGROUP_SIZE_Y,
      HK_RT_WORKGROUP_SIZE_Z,
   };
   uint32_t groups[3], geometry[6];
   hk_rt_launch_group_count(w, h, d, groups);
   libagx_trace_rays_write_geometry(geometry,
                                    libagx_trace_rays_group_count(w, h), d);
   for (unsigned i = 0; i < 3; ++i) {
      assert(geometry[i] == groups[i] * local[i]);
      assert(geometry[3 + i] == local[i]);
   }
   if (!w || !h || !d)
      assert(!geometry[0] || !geometry[1] || !geometry[2]);
}

static void
check_groups(uint32_t w, uint32_t h, uint32_t d,
             uint32_t exp_x, uint32_t exp_y, uint32_t exp_z)
{
   uint32_t out[3] = {0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu};
   hk_rt_launch_group_count(w, h, d, out);
   assert(out[0] == exp_x);
   assert(out[1] == exp_y);
   assert(out[2] == exp_z);

   /* The indirect kernels must produce the identical grid. */
   const uint2 ind = libagx_trace_rays_group_count(w, h);
   assert(ind.x == exp_x);
   assert(ind.y == exp_y);

   /* Multi-kernel indirect select setup must route the exact grid only to the
    * selected raygen kernel. */
   const uint32_t handles[3] = {11u, 22u, 33u};
   VkDispatchIndirectCommand sel[3];
   libagx_trace_rays_write_groups(sel, handles, 3, handles[1], ind, d);
   assert(sel[0].x == 0 && sel[0].y == 0 && sel[0].z == 0);
   assert(sel[1].x == exp_x && sel[1].y == exp_y && sel[1].z == exp_z);
   assert(sel[2].x == 0 && sel[2].y == 0 && sel[2].z == 0);

   check_geometry(w, h, d);
}

/* Verify that every (x, y, z) in [0, w) x [0, h) x [0, d) is visited exactly
 * once by the shader's 2D 8x4 tile or 1D 32x1 strip mapping over the
 * threadgroup grid produced by both direct hk_rt_launch_group_count() and
 * indirect libagx_trace_rays_group_count(). */
static void
check_bijection(uint32_t w, uint32_t h, uint32_t d)
{
   uint32_t groups[3];
   hk_rt_launch_group_count(w, h, d, groups);

   const uint2 ind = libagx_trace_rays_group_count(w, h);
   assert(ind.x == groups[0] && ind.y == groups[1] && d == groups[2]);

   const size_t total = (size_t)w * (size_t)h * (size_t)d;
   const size_t launched = (size_t)groups[0] * (size_t)groups[1] *
                           (size_t)groups[2] * HK_RT_WORKGROUP_SIZE_X;
   assert(launched >= total);

   uint8_t *seen = calloc(total ? total : 1, 1);
   assert(seen != NULL);

   size_t in_bounds = 0, oob = 0;
   const bool tile_2d = h > 1;
   for (uint32_t gz = 0; gz < groups[2]; ++gz) {
      for (uint32_t gy = 0; gy < groups[1]; ++gy) {
         for (uint32_t gx = 0; gx < groups[0]; ++gx) {
            for (uint32_t lid = 0; lid < HK_RT_WORKGROUP_SIZE_X; ++lid) {
               const uint32_t x = tile_2d
                  ? ((gx << HK_RT_TILE_2D_X_LOG2) +
                     (lid & (HK_RT_TILE_2D_X - 1)))
                  : ((gx << HK_RT_WORKGROUP_SIZE_X_LOG2) + lid);
               const uint32_t y = tile_2d
                  ? ((gy << HK_RT_TILE_2D_Y_LOG2) +
                     (lid >> HK_RT_TILE_2D_X_LOG2))
                  : gy;
               const uint32_t z = gz;

               if (x >= w || y >= h || z >= d) {
                  oob++;
                  continue;
               }

               const size_t idx =
                  ((size_t)z * (size_t)h + (size_t)y) * (size_t)w + (size_t)x;
               assert(seen[idx] == 0);
               seen[idx] = 1;
               in_bounds++;
            }
         }
      }
   }

   assert(in_bounds == total);
   assert(oob == launched - total);
   for (size_t i = 0; i < total; ++i)
      assert(seen[i] == 1);

   free(seen);
}

/* Group indices and slot stages, as creation and the binary/cache loader
 * check them (hk_rt_group_indices_valid(), hk_rt_group_stages_valid()). */
static void
check_group_validation(void)
{
   const VkShaderStageFlagBits stages[] = {
      VK_SHADER_STAGE_RAYGEN_BIT_KHR,       VK_SHADER_STAGE_MISS_BIT_KHR,
      VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,  VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
      VK_SHADER_STAGE_INTERSECTION_BIT_KHR, VK_SHADER_STAGE_CALLABLE_BIT_KHR,
   };
   const uint32_t n = ARRAY_SIZE(stages);
   const uint32_t unused = VK_SHADER_UNUSED_KHR;
   const struct hk_ray_tracing_group valid[] = {
      {.recursive_index = 0, .ahit_index = unused, .isec_index = unused},
      {.recursive_index = 1, .ahit_index = unused, .isec_index = unused},
      {.recursive_index = 5, .ahit_index = unused, .isec_index = unused},
      {.recursive_index = 2, .ahit_index = 3, .isec_index = unused},
      {.recursive_index = 2, .ahit_index = 3, .isec_index = 4},
      {.recursive_index = unused, .ahit_index = unused, .isec_index = 4},
      {.recursive_index = unused, .ahit_index = unused, .isec_index = unused},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(valid); ++i) {
      assert(hk_rt_group_indices_valid(&valid[i], n));
      assert(hk_rt_group_stages_valid(&valid[i], n, stages));
   }

   /* Every slot: one past the end, further, and the largest index that is
    * not VK_SHADER_UNUSED_KHR. */
   const uint32_t past[] = {n, n + 1, unused - 1};
   for (unsigned i = 0; i < ARRAY_SIZE(past); ++i) {
      for (unsigned slot = 0; slot < 3; ++slot) {
         struct hk_ray_tracing_group g = valid[4];
         uint32_t *index = slot == 0   ? &g.recursive_index
                           : slot == 1 ? &g.ahit_index
                                       : &g.isec_index;
         *index = past[i];
         assert(!hk_rt_group_indices_valid(&g, n));
         assert(!hk_rt_group_stages_valid(&g, n, stages));
      }
   }

   /* No index is in range of an empty stage array. */
   assert(!hk_rt_group_indices_valid(&valid[0], 0));
   assert(hk_rt_group_indices_valid(&valid[6], 0));

   /* In range, but a shader of a stage the slot does not take. */
   const struct hk_ray_tracing_group wrong[] = {
      {.recursive_index = 3, .ahit_index = unused, .isec_index = unused},
      {.recursive_index = 4, .ahit_index = unused, .isec_index = unused},
      {.recursive_index = 2, .ahit_index = 0, .isec_index = unused},
      {.recursive_index = 2, .ahit_index = 4, .isec_index = unused},
      {.recursive_index = 2, .ahit_index = 3, .isec_index = 2},
      {.recursive_index = 2, .ahit_index = 3, .isec_index = 3},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(wrong); ++i) {
      assert(hk_rt_group_indices_valid(&wrong[i], n));
      assert(!hk_rt_group_stages_valid(&wrong[i], n, stages));
   }
}

static void
check_null_inputs(void)
{
   const struct hk_ray_tracing_group active = {
      .recursive_index = 0,
      .ahit_index = VK_SHADER_UNUSED_KHR,
      .isec_index = VK_SHADER_UNUSED_KHR,
   };
   const struct hk_ray_tracing_group empty = {
      .recursive_index = VK_SHADER_UNUSED_KHR,
      .ahit_index = VK_SHADER_UNUSED_KHR,
      .isec_index = VK_SHADER_UNUSED_KHR,
   };
   const VkShaderStageFlagBits stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
   const struct hk_rt_stack_sizes sizes = {.raygen = 64};
   uint32_t max_frame = 0xdeadbeefu;

   assert(!hk_rt_group_from_create_info(
      NULL, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0,
      VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR));
   assert(!hk_rt_group_indices_valid(NULL, 1));
   assert(!hk_rt_group_stages_valid(NULL, 1, &stage));
   assert(!hk_rt_group_stages_valid(&active, 1, NULL));
   assert(hk_rt_group_stages_valid(&empty, 0, NULL));
   hk_rt_write_group_handle(NULL, (struct hk_ray_tracing_group_handle){7});
   assert(hk_rt_pipeline_stack_size(NULL, 2, true) == 0);
   assert(hk_rt_continuation_stack_size(NULL, 2, true, 16, &max_frame) == 0);
   assert(max_frame == 0);
   assert(hk_rt_group_stack_size(NULL, &active,
                                 VK_SHADER_GROUP_SHADER_GENERAL_KHR, 64) == 0);
   assert(hk_rt_group_stack_size(&sizes, NULL,
                                 VK_SHADER_GROUP_SHADER_GENERAL_KHR, 64) == 0);
   hk_rt_launch_group_count(16, 16, 1, NULL);
}

static void
check_stage_bitmask(void)
{
   const VkShaderStageFlagBits bad_stages[] = {
      (VkShaderStageFlagBits)(VK_SHADER_STAGE_RAYGEN_BIT_KHR |
                              VK_SHADER_STAGE_FRAGMENT_BIT),
      (VkShaderStageFlagBits)VK_SHADER_STAGE_ALL,
      (VkShaderStageFlagBits)(VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                              VK_SHADER_STAGE_MISS_BIT_KHR),
      (VkShaderStageFlagBits)(VK_SHADER_STAGE_INTERSECTION_BIT_KHR |
                              VK_SHADER_STAGE_COMPUTE_BIT),
      (VkShaderStageFlagBits)0,
   };
   const uint32_t n = ARRAY_SIZE(bad_stages);
   const uint32_t u = VK_SHADER_UNUSED_KHR;

   const struct hk_ray_tracing_group cases[] = {
      {.recursive_index = 0, .ahit_index = u, .isec_index = u},
      {.recursive_index = 1, .ahit_index = u, .isec_index = u},
      {.recursive_index = u, .ahit_index = 2, .isec_index = u},
      {.recursive_index = u, .ahit_index = u, .isec_index = 3},
      {.recursive_index = 4, .ahit_index = u, .isec_index = u},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      assert(hk_rt_group_indices_valid(&cases[i], n));
      assert(!hk_rt_group_stages_valid(&cases[i], n, bad_stages));
   }
}

static void
check_rebase_overflow(void)
{
   const uint32_t u = VK_SHADER_UNUSED_KHR;
   const struct hk_ray_tracing_group src = {
      .recursive_index = 5,
      .ahit_index = 0xfffffffeU,
      .isec_index = u,
   };

   /* 0xfffffffc + 5 wraps modulo 2^32 to 1; 0xfffffffc + 0xfffffffe wraps to
    * 0xfffffffa. Neither may become a small in-range index or UNUSED. */
   const struct hk_ray_tracing_group wrapped =
      hk_rt_group_rebase(src, 0xfffffffcu);
   assert(wrapped.recursive_index == u - 1u);
   assert(wrapped.ahit_index == u - 1u);
   assert(wrapped.isec_index == u);
   assert(!hk_rt_group_indices_valid(&wrapped, 16));

   /* Landing exactly on VK_SHADER_UNUSED_KHR (0xffffffff) must also saturate
    * to u - 1 rather than silently erasing the active shader slot. */
   const struct hk_ray_tracing_group exact =
      hk_rt_group_rebase(src, u - 5u);
   assert(exact.recursive_index == u - 1u);
   assert(!hk_rt_group_indices_valid(&exact, 16));

   /* Non-overflowing rebase remains exact. */
   const struct hk_ray_tracing_group normal = {
      .recursive_index = 2,
      .ahit_index = 3,
      .isec_index = u,
   };
   const struct hk_ray_tracing_group ok = hk_rt_group_rebase(normal, 10);
   assert(ok.recursive_index == 12);
   assert(ok.ahit_index == 13);
   assert(ok.isec_index == u);
}

static void
check_pipeline_stack_overflow(void)
{
   /* intersection + any_hit overflow */
   const struct hk_rt_stack_sizes isec_ovf = {
      .intersection = 0xc0000000u,
      .any_hit = 0x80000000u,
   };
   assert(hk_rt_pipeline_stack_size(&isec_ovf, 1, false) == UINT32_MAX);

   /* (recursion_depth - 1) * deeper_level overflow */
   const struct hk_rt_stack_sizes depth_ovf = {
      .closest_hit = 0x40000000u,
   };
   assert(hk_rt_pipeline_stack_size(&depth_ovf, 8, false) == UINT32_MAX);

   /* 31 * callable overflow, only when a callable calls another */
   const struct hk_rt_stack_sizes call_ovf = {
      .callable = 0x10000000u,
   };
   assert(hk_rt_pipeline_stack_size(&call_ovf, 0, true) == UINT32_MAX);
   assert(hk_rt_pipeline_stack_size(&call_ovf, 0, false) == 0x10000000u);

   /* outer-caller align16 + return-record overflow when callables nest */
   const struct hk_rt_stack_sizes outer_ovf = {
      .raygen = 0xfffffff8u,
      .callable = 16,
   };
   assert(hk_rt_pipeline_stack_size(&outer_ovf, 0, true) == UINT32_MAX);

   /* unaligned callable rounding up to overflow when callables nest */
   const struct hk_rt_stack_sizes call_align_ovf = {
      .callable = 0xfffffff1u,
   };
   assert(hk_rt_pipeline_stack_size(&call_align_ovf, 0, true) == UINT32_MAX);

   /* total sum overflow */
   const struct hk_rt_stack_sizes sum_ovf = {
      .raygen = 0xf0000000u,
      .miss = 0x20000000u,
   };
   assert(hk_rt_pipeline_stack_size(&sum_ovf, 1, false) == UINT32_MAX);
}

static void
check_pipeline_stack_callables(void)
{
   /* dEQP-VK.subgroups.ballot_broadcast.ray_tracing.subgroupbroadcast_dvec4:
    * every stage keeps a 4 KiB dvec4[128] array in its frame, and the
    * callable calls no other callable. */
   const struct hk_rt_stack_sizes sizes = {
      .raygen = 4128,
      .any_hit = 4128,
      .closest_hit = 4128,
      .miss = 4096,
      .intersection = 4128,
      .callable = 4096,
   };

   /* raygen + intersection + any-hit + one callable */
   assert(hk_rt_pipeline_stack_size(&sizes, 1, false) == 16480);
   /* 31 callables once a callable calls another: intersection and any-hit
    * cannot execute callables, so the deepest outer caller is closest-hit
    * (raygen + align16(closest_hit) + 16 + 31 * align16(callable)). */
   assert(hk_rt_pipeline_stack_size(&sizes, 1, true) ==
          4128 + 4128 + HK_RT_RETURN_RECORD_SIZE + 31 * 4096);
   /* every further level adds a closest-hit frame */
   assert(hk_rt_pipeline_stack_size(&sizes, 3, false) == 16480 + 2 * 4128);

   /* Unaligned outer caller raygen (depth 0 and depth 1 with empty hit/miss)
    * must include align16(raygen) + 16-byte return record. */
   const struct hk_rt_stack_sizes unaligned_rg = {
      .raygen = 20,
      .callable = 32,
   };
   assert(hk_rt_pipeline_stack_size(&unaligned_rg, 0, false) == 20 + 32);
   assert(hk_rt_pipeline_stack_size(&unaligned_rg, 0, true) ==
          32 + HK_RT_RETURN_RECORD_SIZE + 31 * 32);
   assert(hk_rt_pipeline_stack_size(&unaligned_rg, 1, true) ==
          32 + HK_RT_RETURN_RECORD_SIZE + 31 * 32);

   /* Unaligned outer caller closest-hit/miss at depth 1 and depth 3. */
   const struct hk_rt_stack_sizes unaligned_trace = {
      .raygen = 20,
      .closest_hit = 24,
      .miss = 12,
      .callable = 32,
   };
   assert(hk_rt_pipeline_stack_size(&unaligned_trace, 1, true) ==
          20 + 32 + HK_RT_RETURN_RECORD_SIZE + 31 * 32);
   assert(hk_rt_pipeline_stack_size(&unaligned_trace, 3, true) ==
          20 + 2 * 24 + 32 + HK_RT_RETURN_RECORD_SIZE + 31 * 32);

   /* Per-level 16-byte alignment when callables nest, without inflating
    * non-nesting callables. */
   const struct hk_rt_stack_sizes unaligned_call = {
      .raygen = 16,
      .callable = 36,
   };
   assert(hk_rt_pipeline_stack_size(&unaligned_call, 0, false) == 16 + 36);
   assert(hk_rt_pipeline_stack_size(&unaligned_call, 0, true) ==
          16 + HK_RT_RETURN_RECORD_SIZE + 31 * 48);

   /* Zero-scratch raygen still reserves the outer caller's return record. */
   const struct hk_rt_stack_sizes zero_rg = {
      .callable = 16,
   };
   assert(hk_rt_pipeline_stack_size(&zero_rg, 0, true) ==
          HK_RT_RETURN_RECORD_SIZE + 31 * 16);

   /* Large intersection + any-hit path still wins when bigger than the
    * nested callable path. */
   const struct hk_rt_stack_sizes big_isec = {
      .raygen = 64,
      .intersection = 4096,
      .any_hit = 4096,
      .callable = 32,
   };
   assert(hk_rt_pipeline_stack_size(&big_isec, 1, true) == 64 + 4096 + 4096);

   /* no callable stage, no callable frame or outer-caller overhead */
   const struct hk_rt_stack_sizes no_callable = {.raygen = 64, .miss = 32};
   assert(hk_rt_pipeline_stack_size(&no_callable, 1, false) == 96);
   assert(hk_rt_pipeline_stack_size(&no_callable, 1, true) == 96);
}

static void
check_pipeline_stack_intersection(void)
{
   /* The any-hit frame starts at the next multiple of 16 bytes above the
    * intersection shader's. */
   const struct hk_rt_stack_sizes sizes = {
      .raygen = 8,
      .any_hit = 36,
      .closest_hit = 96,
      .intersection = 52,
   };
   assert(hk_rt_pipeline_stack_size(&sizes, 1, false) == 8 + 64 + 36);
   assert(hk_rt_pipeline_stack_size(&sizes, 2, false) == 8 + 64 + 36 + 96);
}

static void
check_cont_stack_overflow(void)
{
   uint32_t max_frame = 0;

   /* align16(0xfffffff1u) wraps to 0 in 32-bit arithmetic. */
   const struct hk_rt_stack_sizes align_ovf = {
      .raygen = 0xfffffff1u,
   };
   assert(hk_rt_continuation_stack_size(&align_ovf, 0, false, 0, &max_frame) ==
          UINT32_MAX);
   assert(max_frame == UINT32_MAX);

   /* traversing_frame + traversal overflow */
   const struct hk_rt_stack_sizes trav_ovf = {
      .intersection = 0x70000000u,
      .any_hit = 0x70000000u,
   };
   assert(hk_rt_continuation_stack_size(&trav_ovf, 1, false, 0x70000000u,
                                        &max_frame) == UINT32_MAX);
   assert(max_frame == UINT32_MAX);

   /* recursion_depth * (chit_miss + return_record) overflow */
   const struct hk_rt_stack_sizes rec_ovf = {
      .closest_hit = 0x20000000u,
   };
   assert(hk_rt_continuation_stack_size(&rec_ovf, 16, false, 0, &max_frame) ==
          UINT32_MAX);
   assert(max_frame == 0x20000000u);

   /* 31 * (callable + return_record) overflow */
   const struct hk_rt_stack_sizes call_ovf = {
      .callable = 0x10000000u,
   };
   assert(hk_rt_continuation_stack_size(&call_ovf, 1, true, 0, &max_frame) ==
          UINT32_MAX);
   assert(max_frame == 0x10000000u);
}

static void
check_cont_null_max_frame(void)
{
   const struct hk_rt_stack_sizes sizes = {
      .raygen = 48,
      .closest_hit = 32,
      .miss = 16,
   };
   uint32_t leaf = 0;
   const uint32_t with_ptr =
      hk_rt_continuation_stack_size(&sizes, 2, false, 0, &leaf);
   const uint32_t without_ptr =
      hk_rt_continuation_stack_size(&sizes, 2, false, 0, NULL);
   assert(with_ptr > 0);
   assert(without_ptr == with_ptr);
}

/* The ranges must select for every handle what a search through the entries
 * does, and never need more ranges than runs of equal targets. */
static void
check_handle_ranges(const uint32_t (*entries)[2], uint32_t count,
                    uint32_t expected)
{
   struct hk_rt_handle_range r[16];
   assert(count <= 16);
   for (uint32_t i = 0; i < count; ++i)
      r[i] = (struct hk_rt_handle_range){.first = entries[i][0],
                                         .target = entries[i][1]};
   const uint32_t n = hk_rt_merge_handle_ranges(r, count);
   assert(n == expected);
   for (uint32_t i = 0; i < n; ++i) {
      assert(r[i].first <= r[i].last);
      assert(!i || r[i - 1].last < r[i].first);
   }
   for (uint32_t i = 0; i < 3 * count; ++i) {
      const uint32_t handle = entries[i / 3][0] + i % 3 - 1;
      uint32_t want = UINT32_MAX, got = UINT32_MAX;
      for (uint32_t j = count; j-- > 0;)
         want = entries[j][0] == handle ? entries[j][1] : want;
      for (uint32_t j = 0; j < n; ++j)
         got = handle >= r[j].first && handle <= r[j].last ? r[j].target : got;
      assert(got == want);
   }
}

#define CHECK_RANGES(expected, ...)                                            \
   check_handle_ranges((const uint32_t[][2]){__VA_ARGS__},                     \
                       sizeof((const uint32_t[][2]){__VA_ARGS__}) / 8, expected)

static void
check_total_scratch_overflow(void)
{
   uint32_t base = 0xdeadbeefu, total = 0xdeadbeefu;

   /* Saturated UINT32_MAX stack plus existing scratch must be rejected instead
    * of wrapping around 32-bit addition. */
   assert(!hk_rt_total_scratch_size(64, UINT32_MAX, false, &base, &total));
   assert(base == 0xdeadbeefu && total == 0xdeadbeefu);
   assert(!hk_rt_total_scratch_size(0, UINT32_MAX, false, &base, &total));
   assert(!hk_rt_total_scratch_size(0x80000000u, 0x80000000u, false, &base,
                                    &total));
   assert(!hk_rt_total_scratch_size(UINT32_MAX - 7u, 16, true, &base, &total));
   assert(!hk_rt_total_scratch_size(UINT32_MAX - 16u, 32, true, &base, &total));

   /* Valid aligned and unaligned combinations succeed without wraparound. */
   assert(hk_rt_total_scratch_size(17, 64, true, &base, &total));
   assert(base == 32 && total == 96);
   assert(hk_rt_total_scratch_size(17, 64, false, &base, &total));
   assert(base == 17 && total == 81);
   assert(hk_rt_total_scratch_size(0x80000000u, 0x7ffffffeu, false, NULL, NULL));
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-null-inputs"))
         check_null_inputs();
      else if (!strcmp(argv[1], "--check-stage-bitmask"))
         check_stage_bitmask();
      else if (!strcmp(argv[1], "--check-rebase-overflow"))
         check_rebase_overflow();
      else if (!strcmp(argv[1], "--check-pipeline-stack-overflow"))
         check_pipeline_stack_overflow();
      else if (!strcmp(argv[1], "--check-pipeline-stack-callables"))
         check_pipeline_stack_callables();
      else if (!strcmp(argv[1], "--check-pipeline-stack-intersection"))
         check_pipeline_stack_intersection();
      else if (!strcmp(argv[1], "--check-cont-stack-overflow"))
         check_cont_stack_overflow();
      else if (!strcmp(argv[1], "--check-cont-null-max-frame"))
         check_cont_null_max_frame();
      else if (!strcmp(argv[1], "--check-total-scratch-overflow"))
         check_total_scratch_overflow();
      else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      return 0;
   }

   check_group_validation();
   check_null_inputs();
   check_stage_bitmask();
   check_rebase_overflow();
   check_pipeline_stack_overflow();
   check_pipeline_stack_callables();
   check_pipeline_stack_intersection();
   check_cont_stack_overflow();
   check_cont_null_max_frame();
   check_total_scratch_overflow();

   /* Zero dimensions produce zero workgroups on the zero axis. */
   check_groups(0, 0, 0, 0, 0, 0);
   check_groups(0, 1080, 1, 0, 270, 1);
   check_groups(1920, 0, 1, 60, 0, 1);
   check_groups(1920, 1080, 0, 240, 270, 0);

   /* 1D launches (height == 1) use flat 32x1 strips. */
   check_groups(1, 1, 1, 1, 1, 1);
   check_groups(31, 1, 1, 1, 1, 1);
   check_groups(32, 1, 1, 1, 1, 1);
   check_groups(33, 1, 1, 2, 1, 1);
   check_groups(100, 1, 7, 4, 1, 7);

   /* 2D/3D launches (height > 1) use 8x4 tiles, including partial edge tiles
    * at heights 2 (partial single tile row), 4 (full single tile row), and 5
    * (first two-row launch with a 1-pixel partial bottom edge). */
   check_groups(1, 2, 1, 1, 1, 1);
   check_groups(7, 2, 1, 1, 1, 1);
   check_groups(8, 2, 1, 1, 1, 1);
   check_groups(9, 2, 1, 2, 1, 1);
   check_groups(17, 2, 2, 3, 1, 2);

   check_groups(1, 4, 1, 1, 1, 1);
   check_groups(7, 4, 1, 1, 1, 1);
   check_groups(8, 4, 1, 1, 1, 1);
   check_groups(9, 4, 1, 2, 1, 1);
   check_groups(17, 4, 2, 3, 1, 2);

   check_groups(1, 5, 1, 1, 2, 1);
   check_groups(7, 5, 1, 1, 2, 1);
   check_groups(8, 5, 1, 1, 2, 1);
   check_groups(9, 5, 1, 2, 2, 1);
   check_groups(17, 5, 2, 3, 2, 2);

   check_groups(17, 9, 3, 3, 3, 3);
   check_groups(1920, 1080, 1, 240, 270, 1);
   check_groups(2560, 1440, 1, 320, 360, 1);

   /* Top-of-range non-wrapping arithmetic. */
   check_groups(0xffffffffu, 1, 1, 0x08000000u, 1, 1);
   check_groups(0xffffffffu, 0xffffffffu, 1, 0x20000000u, 0x40000000u, 1);
   check_groups(0xffffffe0u, 1, 1, 0x07ffffffu, 1, 1);
   check_groups(0xfffffff8u, 0xfffffffcu, 2, 0x1fffffffu, 0x3fffffffu, 2);

   /* Exact bijective coverage of shader launch IDs across 1D, 2D, and 3D. */
   check_bijection(0, 5, 1);
   check_bijection(5, 0, 1);
   check_bijection(1, 1, 1);
   check_bijection(31, 1, 1);
   check_bijection(32, 1, 1);
   check_bijection(65, 1, 3);

   /* Exhaustive partial edge tile matrix at heights 2, 4, and 5 across
    * partial and tile-aligned widths and 2D/3D depths. */
   const uint32_t edge_widths[] = {1, 7, 8, 9, 15, 16, 17, 31, 32, 33};
   const uint32_t edge_heights[] = {2, 4, 5};
   for (unsigned hi = 0; hi < sizeof(edge_heights) / sizeof(edge_heights[0]); ++hi) {
      for (unsigned wi = 0; wi < sizeof(edge_widths) / sizeof(edge_widths[0]); ++wi) {
         check_bijection(edge_widths[wi], edge_heights[hi], 1);
         check_bijection(edge_widths[wi], edge_heights[hi], 2);
      }
   }

   check_bijection(5, 3, 1);
   check_bijection(17, 9, 3);
   check_bijection(64, 36, 2);

   assert(hk_rt_merge_handle_ranges(NULL, 0) == 0);
   CHECK_RANGES(1, {7, 0});
   /* One shader for all groups, in any order. */
   CHECK_RANGES(1, {5, 2}, {6, 2}, {7, 2}, {8, 2});
   CHECK_RANGES(1, {8, 2}, {5, 2}, {7, 2}, {6, 2});
   /* Handles in between belong to other groups. */
   CHECK_RANGES(2, {5, 2}, {6, 2}, {8, 2});
   CHECK_RANGES(4, {5, 0}, {6, 1}, {7, 0}, {8, 1});
   CHECK_RANGES(3, {9, 1}, {4, 0}, {5, 0}, {6, 1}, {7, 1});
   /* Repeated handles mean the first group. */
   CHECK_RANGES(1, {5, 3}, {5, 4}, {5, 5});
   CHECK_RANGES(3, {4, 1}, {5, 3}, {6, 1}, {5, 1});
   CHECK_RANGES(2, {0xffffffffu, 0}, {0xfffffffeu, 0}, {1, 0});

   printf("HK_RAY_TRACING_CORE_PASS\n");
   return 0;
}
