/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Which pixels a viewport shows. The hardware does not cut primitives at the
 * edges of the viewport, so the drivers clip the scissor to it. The scissor is
 * in whole pixels, but the edges of the viewport can be between two pixels.
 */

#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#include "util/macros.h"

#ifdef __cplusplus
extern "C" {
#endif

/* How far the positions that can draw a pixel are away from its edges, in 1/256
 * pixel. The viewport shows a pixel if it reaches one of them.
 *
 * A filled triangle draws a pixel only if it covers one of its samples. All of
 * them can be outside of a viewport that contains a part of the pixel. Such a
 * pixel must stay hidden, or triangles that go past the viewport fill it. Use
 * agx_pixel_inset_samples() for them.
 *
 * Points, lines and conservative rasterization can draw a pixel without a
 * covered sample. They need each pixel that the viewport touches, so the inset
 * is zero.
 *
 * With more than one sample, an edge can also be between the samples of a
 * pixel. The scissor has to show such a pixel, with all of its samples.
 */
struct agx_pixel_inset {
   uint8_t left, right, top, bottom;
};

/* The inset of the samples in a PPP_MULTISAMPLECTL value, which has one byte
 * per sample: x in the low and y in the high four bits, in 1/16 pixel. */
static inline struct agx_pixel_inset
agx_pixel_inset_samples(uint64_t ppp_multisamplectl, unsigned nr_samples)
{
   struct agx_pixel_inset inset = {255, 255, 255, 255};

   for (unsigned i = 0; i < nr_samples; ++i) {
      const uint8_t sample = ppp_multisamplectl >> (i * 8);
      const uint8_t x = (sample & 0xf) * 16, y = (sample >> 4) * 16;

      inset.left = MIN2(inset.left, x);
      inset.right = MIN2(inset.right, 255 - x);
      inset.top = MIN2(inset.top, y);
      inset.bottom = MIN2(inset.bottom, 255 - y);
   }

   return inset;
}

static inline bool
agx_pixel_inset_equal(struct agx_pixel_inset a, struct agx_pixel_inset b)
{
   return a.left == b.left && a.right == b.right && a.top == b.top &&
          a.bottom == b.bottom;
}

/* The hardware rounds window coordinates to 1/256 pixel, and halves up. Do the
 * same with the edges of the viewport: a flipped viewport can start at 99.99994
 * instead of 100, and the row above must stay hidden, as stippled lines do not
 * count it (libagx_line_stipple_visible_col()).
 */
static inline float
agx_snap_viewport_coord(float v)
{
   return floorf(v * 256.0f + 0.5f) / 256.0f;
}

/* Whether an edge of a viewport is between two pixels. For all other edges the
 * inset makes no difference in agx_viewport_pixel_range(). */
static inline bool
agx_viewport_edge_is_fractional(float v)
{
   const float edge = agx_snap_viewport_coord(v);
   return edge != floorf(edge);
}

/* Clamp in float before the conversion to unsigned, so that negative, huge and
 * non-finite edges cannot wrap or trigger undefined behaviour. */
static inline unsigned
agx_clamp_viewport_coord(float v, unsigned limit)
{
   if (!(v > 0.0f))
      return 0;
   if (v >= (float)limit)
      return limit;
   return (unsigned)v;
}

/* The rows or columns of a framebuffer that a viewport shows, from *min to
 * *max - 1. The viewport is between @a and @b, in any order. @inset_low is the
 * left or top and @inset_high the right or bottom of an agx_pixel_inset.
 *
 * A position on the lower edge is inside and one on the upper edge is not, as
 * with the edges of a triangle.
 */
static inline void
agx_viewport_pixel_range(float a, float b, uint8_t inset_low,
                         uint8_t inset_high, unsigned limit, unsigned *min,
                         unsigned *max)
{
   a = agx_snap_viewport_coord(a);
   b = agx_snap_viewport_coord(b);

   const float first = inset_low / 256.0f, last = (255 - inset_high) / 256.0f;
   *min = agx_clamp_viewport_coord(ceilf(MIN2(a, b) - last), limit);
   *max = agx_clamp_viewport_coord(ceilf(MAX2(a, b) - first), limit);
}

#ifdef __cplusplus
} /* extern "C" */
#endif
