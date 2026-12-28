/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Which pixels a viewport shows, and which viewports the hardware can take.
 *
 * The hardware does not cut primitives at the edges of the viewport, so the
 * drivers clip the scissor to it. The scissor is in whole pixels, but the edges
 * of the viewport can be between two pixels.
 */

#pragma once

#include <assert.h>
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
 * pixel. The scissor has to show such a pixel, with all of its samples. The
 * fragment shader hides those outside of the viewport: see agx_viewport_cut.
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

/* The samples that the scissor shows although they are outside of the viewport.
 *
 * Only the first and last column and row that the viewport shows can have them:
 * its edge is between two samples of these pixels. Each entry has the position
 * of one of those, in framebuffer coordinates, and a mask of the samples that a
 * filled triangle must not draw there. The fragment prolog or epilog kills them
 * (agx_fs_prolog_key::viewport_cuts), and reads this as four 32-bit words.
 *
 * If the viewport shows no pixel, no position is in between the first and the
 * last one.
 */
struct agx_viewport_cut {
   struct {
      uint16_t pixel, hidden;
   } edge[4]; /* first column, first row, last column, last row */
};
static_assert(sizeof(struct agx_viewport_cut) == 16, "read by shaders");

/* The viewport is from @x0 to @x1 and from @y0 to @y1, in any order, and
 * @ppp_multisamplectl has the positions of the samples, as in
 * agx_pixel_inset_samples(). */
static inline struct agx_viewport_cut
agx_viewport_cut(float x0, float x1, float y0, float y1,
                 uint64_t ppp_multisamplectl, unsigned nr_samples,
                 unsigned width, unsigned height)
{
   const struct agx_pixel_inset inset =
      agx_pixel_inset_samples(ppp_multisamplectl, nr_samples);
   struct agx_viewport_cut cut = {{{0, 0}, {0, 0}, {0, 0}, {0, 0}}};

   for (unsigned axis = 0; axis < 2; ++axis) {
      const float a = agx_snap_viewport_coord(axis ? y0 : x0);
      const float b = agx_snap_viewport_coord(axis ? y1 : x1);
      const float low = MIN2(a, b), high = MAX2(a, b);
      unsigned min, max;

      agx_viewport_pixel_range(a, b, axis ? inset.top : inset.left,
                               axis ? inset.bottom : inset.right,
                               axis ? height : width, &min, &max);
      if (min >= max) {
         cut.edge[axis].pixel = UINT16_MAX;
         continue;
      }

      cut.edge[axis].pixel = min;
      cut.edge[2 + axis].pixel = max - 1;

      for (unsigned i = 0; i < nr_samples; ++i) {
         const unsigned sample = ppp_multisamplectl >> (i * 8 + axis * 4);
         const float offset = (sample & 0xf) / 16.0f;

         if (min + offset < low)
            cut.edge[axis].hidden |= 1u << i;
         if (max - 1 + offset >= high)
            cut.edge[2 + axis].hidden |= 1u << i;
      }
   }

   return cut;
}

static inline bool
agx_viewport_cut_hides(const struct agx_viewport_cut *cut)
{
   return cut->edge[0].hidden || cut->edge[1].hidden || cut->edge[2].hidden ||
          cut->edge[3].hidden;
}

/* The hardware keeps window coordinates in a range that ends at
 * AGX_MAX_WINDOW_COORD. It moves a corner that lies further out back to the
 * end, which bends the edges that meet there, and drops the triangle if the
 * corner is too far to the right of the range or below it.
 *
 * Before that it cuts primitives at a guard band around the viewport. That is
 * between a sixth and a quarter of the viewport's size on each side, so this
 * counts on a quarter. No corner gets out of the range if the guard band does
 * not, and with a viewport inside of the largest framebuffer, 16384 pixels, it
 * never does.
 */
#define AGX_MIN_WINDOW_COORD  (-4096.0f)
#define AGX_MAX_WINDOW_COORD  20480.0f
#define AGX_MAX_HW_VIEWPORT   16384.0f
#define AGX_GUARD_BAND        1.5f /* in normalized device coordinates */

/* One axis of a viewport, as the hardware gets it. If the guard band of the
 * viewport would get out of the range of window coordinates, that is not the
 * viewport of the application but the largest one that fits, and the last vertex
 * stage has to make up for it:
 *
 *    position = position * pos_scale + w * pos_offset
 *
 * The clipping then happens at the guard band of the viewport that the hardware
 * has, which contains every framebuffer.
 */
struct agx_viewport_axis {
   float translate, scale;
   float pos_scale, pos_offset;
};

static inline bool
agx_viewport_transform_fits(float translate, float scale)
{
   const float reach = AGX_GUARD_BAND * fabsf(scale);

   return translate - reach >= AGX_MIN_WINDOW_COORD &&
          translate + reach <= AGX_MAX_WINDOW_COORD;
}

static inline bool
agx_viewport_axis_fits(float start, float size)
{
   const float scale = 0.5f * size;

   return agx_viewport_transform_fits(start + scale, scale);
}

static inline struct agx_viewport_axis
agx_viewport_axis_unchanged(float start, float size)
{
   const float scale = 0.5f * size;

   return (struct agx_viewport_axis){start + scale, scale, 1.0f, 0.0f};
}

static inline struct agx_viewport_axis
agx_viewport_transform(float translate, float scale)
{
   if (likely(agx_viewport_transform_fits(translate, scale)))
      return (struct agx_viewport_axis){translate, scale, 1.0f, 0.0f};

   const float center = 0.5f * AGX_MAX_HW_VIEWPORT;
   return (struct agx_viewport_axis){
      .translate = center,
      .scale = center,
      .pos_scale = scale / center,
      .pos_offset = (translate - center) / center,
   };
}

static inline struct agx_viewport_axis
agx_viewport_axis(float start, float size)
{
   const float scale = 0.5f * size;

   return agx_viewport_transform(start + scale, scale);
}

/* What the last vertex stage needs to know of a viewport, in the layout that
 * agx_nir_lower_viewport_remap() reads. */
struct agx_viewport_remap {
   float scale[2], offset[2];
};

static inline struct agx_viewport_remap
agx_viewport_remap(struct agx_viewport_axis x, struct agx_viewport_axis y)
{
   return (struct agx_viewport_remap){
      .scale = {x.pos_scale, y.pos_scale},
      .offset = {x.pos_offset, y.pos_offset},
   };
}

#ifdef __cplusplus
} /* extern "C" */
#endif
