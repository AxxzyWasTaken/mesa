/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* What the trace-rays kernels in draws.cl write, shared with the host tests. */
#pragma once

#include "compiler/libcl/libcl.h"

#ifdef __OPENCL_VERSION__
#include "compiler/libcl/libcl_vk.h"
#define LIBAGX_UINT2(x, y) (uint2)(x, y)
#else
#include <stdbool.h>
#include "vulkan/vulkan_core.h"

typedef struct {
   uint32_t x, y;
} uint2;
#define LIBAGX_UINT2(x, y) (uint2){x, y}
#endif

/* Same non-wrapping round-up as hk_rt_launch_group_count: 8x4 tiles for
 * 2D/3D launches (height > 1) and flat 32-lane strips for 1D launches. */
static inline uint2
libagx_trace_rays_group_count(uint32_t width, uint32_t height)
{
   if (height > 1u) {
      return LIBAGX_UINT2(
         (width >> 3u) + ((width & 7u) ? 1u : 0u),
         (height >> 2u) + ((height & 3u) ? 1u : 0u)
      );
   }
   return LIBAGX_UINT2(
      (width >> 5u) + ((width & 31u) ? 1u : 0u),
      height
   );
}

/* One indirect dispatch per kernel: the launch for the kernel whose raygen
 * handle is `selected`, zero for every other kernel. */
static inline void
libagx_trace_rays_write_groups(GLOBAL VkDispatchIndirectCommand *out_groups,
                               CONST uint32_t *handles, uint32_t kernel_count,
                               uint32_t selected, uint2 groups_xy,
                               uint32_t depth)
{
   for (uint32_t k = 0; k < kernel_count; ++k) {
      const bool run = handles[k] == selected;
      out_groups[k] = (VkDispatchIndirectCommand){
         .x = run ? groups_xy.x : 0u,
         .y = run ? groups_xy.y : 0u,
         .z = run ? depth : 0u,
      };
   }
}

/* The launch as an AGX_CDM_MODE_INDIRECT_LOCAL launch reads it: the grid in
 * threads, then the workgroup size. */
static inline void
libagx_trace_rays_write_geometry(GLOBAL uint32_t *out_geometry,
                                 uint2 groups_xy, uint32_t depth)
{
   out_geometry[0] = groups_xy.x << 5u;
   out_geometry[1] = groups_xy.y;
   out_geometry[2] = depth;
   out_geometry[3] = 32u;
   out_geometry[4] = 1u;
   out_geometry[5] = 1u;
}

/* Write a kernel's 11-word launch template `t` with the sizes of this launch
 * to words 1 to 11 of `slot`. Words 0 and 12 belong to the host. */
static inline void
libagx_trace_rays_write_launch(GLOBAL uint32_t *slot, CONST uint32_t *t,
                               uint32_t groups_x, uint32_t groups_y,
                               uint32_t depth)
{
   uint32_t word0 = t[0];
   if (groups_y < 2u && depth < 2u)
      word0 &= 0xfff1ffffu;
   slot[1] = word0;
   slot[2] = t[1];
   slot[3] = t[2];
   slot[4] = t[3];
   slot[5] = groups_x << 5u;
   slot[6] = groups_y;
   slot[7] = depth;
   slot[8] = t[7];
   slot[9] = t[8];
   slot[10] = t[9];
   slot[11] = t[10];
}
