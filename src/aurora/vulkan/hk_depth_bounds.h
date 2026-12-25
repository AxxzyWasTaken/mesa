/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_DEPTH_BOUNDS_H
#define HK_DEPTH_BOUNDS_H

#include <stdbool.h>
#include "vk_graphics_state.h"

/* Whether the depth bounds test can discard a sample.
 *
 * The test compares the stored depth, not the fragment's, and fails a sample
 * whose stored depth is below min or above max (Vulkan 1.4, "Depth Bounds
 * Test"). Without VK_EXT_depth_range_unrestricted, which Borealis does not
 * support, stored depth is in [0, 1] whatever the attachment's format:
 * viewport depth ranges, depth clamp ranges, clear values and buffer copies
 * must be in [0, 1], and a fragment or image copy that writes anything else
 * writes poison. Bounds that cover [0, 1] therefore pass every sample, and a
 * draw that has them neither reads depth nor orders any other test. (A NaN
 * passes any bounds: neither comparison is true.)
 */
static inline bool
hk_depth_bounds_test_active(const struct vk_depth_stencil_state *ds)
{
   return ds->depth.bounds_test.enable &&
          !(ds->depth.bounds_test.min <= 0.0f &&
            ds->depth.bounds_test.max >= 1.0f);
}

#endif /* HK_DEPTH_BOUNDS_H */
