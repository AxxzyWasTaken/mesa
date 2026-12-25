/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_viewport.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* The sample positions that the drivers use, for 1, 2, 4 and 8 samples, and
 * custom ones: two samples in the left, and two in the lower half. */
static const struct {
   const char *name;
   uint64_t positions;
   unsigned count;
} samples[] = {
   {"1x", 0x88, 1},       {"2x", 0x44cc, 2},
   {"4x", 0xeaa26e26, 4}, {"8x", 0x1ffb71d3359db759, 8},
   {"left", 0xc141, 2},   {"bottom", 0xf8c0, 2},
};

static bool
check(const char *name, float a, float b, unsigned limit, unsigned min,
      unsigned max, unsigned want_min, unsigned want_max)
{
   if (min == want_min && max == want_max)
      return true;
   fprintf(stderr, "FAIL %s: %.9g to %.9g, limit %u: [%u, %u), want [%u, %u)\n",
           name, a, b, limit, min, max, want_min, want_max);
   return false;
}

/* Points, lines and conservative rasterization: each pixel that the viewport
 * touches. */
static bool
test_whole_pixels(void)
{
   static const struct {
      float start, size;
      unsigned limit, min, max;
   } tests[] = {
      /* Whole edges, positive and flipped. */
      {0.0f, 64.0f, 1024, 0, 64},
      {64.0f, -64.0f, 1024, 0, 64},
      {-10.0f, 50.0f, 1024, 0, 40},
      {-50.0f, 10.0f, 1024, 0, 0},
      {2000.0f, 10.0f, 1024, 1024, 1024},
      /* Edges between two pixels. */
      {0.0f, 100.7f, 1024, 0, 101},
      {0.0f, 100.5f, 1024, 0, 101},
      {0.0f, 100.2f, 1024, 0, 101},
      {100.7f, 10.0f, 1024, 100, 111},
      {100.3f, 99.7f, 1024, 100, 200},
      {0.2f, 0.3f, 1024, 0, 1},
      {100.7f, -100.7f, 1024, 0, 101},
      {100.2f, -100.2f, 1024, 0, 101},
      {100.7f, -10.0f, 1024, 90, 101},
      /* The start plus the size is 99.99994. */
      {1112.7f, -1012.7f, 1024, 100, 1024},
      {1112.7f, -1012.7f, 16384, 100, 1113},
      /* Less than 1/512 pixel before and after a whole pixel, exactly that, and
       * more. */
      {99.999f, 100.0f, 1024, 100, 200},
      {100.0f - 1.0f / 512.0f, 100.0f, 1024, 100, 200},
      {99.997f, 100.0f, 1024, 99, 200},
      {100.001f, 100.0f, 1024, 100, 200},
      {100.0f + 1.0f / 512.0f, 100.0f, 1024, 100, 201},
      {100.003f, 100.0f, 1024, 100, 201},
      /* At the limit. */
      {-10.0f, 10.3f, 1024, 0, 1},
      {-10.0f, 9.7f, 1024, 0, 0},
      {0.0f, 100.7f, 0, 0, 0},
      {0.0f, 100.7f, 100, 0, 100},
      {1023.7f, 10.0f, 1024, 1023, 1024},
      {1023.999f, 10.0f, 1024, 1024, 1024},
      {0.0f, 16383.2f, 16384, 0, 16384},
      {16383.2f, 0.5f, 16384, 16383, 16384},
      {16383.7f, 10.0f, 16384, 16383, 16384},
      /* Empty. */
      {0.0f, 0.0f, 1024, 0, 0},
      {10.0f, 0.0f, 1024, 10, 10},
      {10.5f, 0.0f, 1024, 10, 11},
      /* Not finite, or huge. */
      {NAN, 10.0f, 1024, 0, 0},
      {10.0f, NAN, 1024, 0, 0},
      {-INFINITY, 10.0f, 1024, 0, 0},
      {INFINITY, 10.0f, 1024, 1024, 1024},
      {1e30f, 10.0f, 1024, 1024, 1024},
      {-1e30f, 2e30f, 1024, 0, 1024},
   };
   bool ok = true;

   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      const float a = tests[i].start, b = a + tests[i].size;
      unsigned min, max;
      agx_viewport_pixel_range(a, b, 0, 0, tests[i].limit, &min, &max);
      ok &= check("whole pixels", a, b, tests[i].limit, min, max, tests[i].min,
                  tests[i].max);
   }
   return ok;
}

/* Filled triangles with one sample per pixel, which is in its center. */
static bool
test_centers(void)
{
   static const struct {
      float start, size;
      unsigned limit, min, max;
   } tests[] = {
      /* The viewport of the bug report shows none of the center of row 10. */
      {10.7f, 78.8f, 128, 11, 89},
      {10.3f, 78.8f, 128, 10, 89},
      {0.0f, 100.7f, 1024, 0, 101},
      {0.0f, 100.2f, 1024, 0, 100},
      {100.7f, -100.7f, 1024, 0, 101},
      {100.2f, -100.2f, 1024, 0, 100},
      /* A center on the lower edge is inside, and one on the upper edge is
       * not, in both directions. */
      {10.5f, 10.0f, 1024, 10, 20},
      {20.5f, -10.0f, 1024, 10, 20},
      /* The same after rounding to 1/256 pixel. */
      {10.501f, 10.0f, 1024, 10, 20},
      {10.503f, 10.0f, 1024, 11, 21},
      {10.499f, 10.0f, 1024, 10, 20},
      {10.497f, 10.0f, 1024, 10, 20},
      /* No center at all. */
      {10.6f, 0.8f, 1024, 11, 11},
      {10.5f, 0.0f, 1024, 10, 10},
      {0.6f, 0.3f, 1024, 1, 1},
      {1023.7f, 10.0f, 1024, 1024, 1024},
      {-10.0f, 10.3f, 1024, 0, 0},
      /* Whole edges, as for whole pixels. */
      {0.0f, 64.0f, 1024, 0, 64},
      {64.0f, -64.0f, 1024, 0, 64},
      {1112.7f, -1012.7f, 16384, 100, 1113},
      /* Not finite, or huge. */
      {NAN, 10.0f, 1024, 0, 0},
      {-INFINITY, 10.0f, 1024, 0, 0},
      {INFINITY, 10.0f, 1024, 1024, 1024},
      {-1e30f, 2e30f, 1024, 0, 1024},
   };
   const struct agx_pixel_inset center = agx_pixel_inset_samples(0x88, 1);
   bool ok = true;

   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      const float a = tests[i].start, b = a + tests[i].size;
      unsigned x[2], y[2];
      agx_viewport_pixel_range(a, b, center.left, center.right, tests[i].limit,
                               &x[0], &x[1]);
      agx_viewport_pixel_range(a, b, center.top, center.bottom, tests[i].limit,
                               &y[0], &y[1]);
      ok &= check("centers, x", a, b, tests[i].limit, x[0], x[1], tests[i].min,
                  tests[i].max);
      ok &= check("centers, y", a, b, tests[i].limit, y[0], y[1], tests[i].min,
                  tests[i].max);
   }
   return ok;
}

/* Every pair of edges in a few pixels, against the definition: the first and the
 * last pixel shown are the first and the last with a sample in the viewport.
 * @a and @b are in 1/256 pixel. */
static bool
test_samples(void)
{
   const int limit = 6;
   bool ok = true;

   for (unsigned s = 0; s < 2 * ARRAY_SIZE(samples); ++s) {
      const char *name = samples[s / 2].name;
      const uint64_t positions = samples[s / 2].positions;
      const unsigned count = samples[s / 2].count;
      const bool y = s & 1;

      const struct agx_pixel_inset inset =
         agx_pixel_inset_samples(positions, count);
      const uint8_t low = y ? inset.top : inset.left;
      const uint8_t high = y ? inset.bottom : inset.right;
      unsigned partial = 0;

      for (int a = -300; a < 1200; a += 3) {
         for (int b = a; b < 1900; b += 7) {
            unsigned first = limit, end = 0;
            for (int p = 0; p < limit; ++p) {
               unsigned inside = 0;
               for (unsigned i = 0; i < count; ++i) {
                  const unsigned pos = positions >> (i * 8 + y * 4) & 0xf;
                  const int at = p * 256 + (int)pos * 16;
                  inside += at >= a && at < b;
               }
               if (inside) {
                  first = MIN2(first, p);
                  end = p + 1;
               }
               partial += inside && inside < count;
            }

            for (unsigned flip = 0; flip < 2; ++flip) {
               const float from = (flip ? b : a) / 256.0f;
               const float to = (flip ? a : b) / 256.0f;
               unsigned min, max, whole_min, whole_max;
               agx_viewport_pixel_range(from, to, low, high, limit, &min, &max);
               agx_viewport_pixel_range(from, to, 0, 0, limit, &whole_min,
                                        &whole_max);
               if (end) {
                  ok &= check(name, from, to, limit, min, max, first, end);
               } else if (min < max) {
                  /* A viewport can be so small that it fits between two samples
                   * of one pixel. */
                  ok &= low + high != 255 && b - a < 256 &&
                        check(name, from, to, limit, min, max, min, min + 1);
               }

               /* It never shows a pixel that the viewport does not touch, and
                * without an edge between two pixels it is the same for all
                * primitives. */
               ok &= min >= whole_min && max <= whole_max;
               if (!agx_viewport_edge_is_fractional(from) &&
                   !agx_viewport_edge_is_fractional(to))
                  ok &= min == whole_min && max == whole_max;

               if (!ok)
                  return false;
            }
         }
      }
      /* Unless all samples have the same coordinate, some pixels are only
       * partly in the viewport. */
      assert((partial > 0) == (low + high != 255));
   }
   return ok;
}

/* The samples that the fragment shader hides in a pixel. */
static unsigned
hidden_samples(const struct agx_viewport_cut *cut, unsigned x, unsigned y)
{
   unsigned hidden = 0;
   for (unsigned e = 0; e < 4; ++e)
      hidden |= cut->edge[e].pixel == (e & 1 ? y : x) ? cut->edge[e].hidden : 0;
   return hidden;
}

/* Viewports of all sizes and places, against the definition: of a pixel that
 * the scissor shows, the samples in the viewport are left. In 1/256 pixel. */
static bool
test_cuts(void)
{
   static const int ranges[][2] = {
      {0, 1024}, {90, 1000}, {-300, 700}, {200, 1400}, {330, 420}, {512, 512},
   };
   const int width = 5, height = 4;

   for (unsigned s = 0; s < ARRAY_SIZE(samples); ++s) {
      const uint64_t positions = samples[s].positions;
      const unsigned count = samples[s].count;
      const struct agx_pixel_inset inset =
         agx_pixel_inset_samples(positions, count);
      unsigned partial = 0, cuts = 0, uncut = 0;

      for (int a = -300; a < 1400; a += 9) {
         for (int size = 0; size < 1500; size = size * 5 / 4 + 7) {
            for (unsigned i = 0; i < 4 * ARRAY_SIZE(ranges); ++i) {
               /* The axes swap roles, and the viewport can be flipped. */
               const bool swap = i & 1, flip = i & 2;
               const int first[2] = {a, a + size};
               const int *const x = swap ? ranges[i / 4] : first;
               const int *const y = swap ? first : ranges[i / 4];
               const float x0 = x[0] / 256.0f, x1 = x[1] / 256.0f;
               const float y0 = y[flip] / 256.0f, y1 = y[!flip] / 256.0f;
               const struct agx_viewport_cut cut = agx_viewport_cut(
                  x0, x1, y0, y1, positions, count, width, height);

               unsigned minx, maxx, miny, maxy;
               agx_viewport_pixel_range(x0, x1, inset.left, inset.right, width,
                                        &minx, &maxx);
               agx_viewport_pixel_range(y0, y1, inset.top, inset.bottom, height,
                                        &miny, &maxy);

               bool hides = false;
               for (unsigned py = miny; py < maxy; ++py) {
                  for (unsigned px = minx; px < maxx; ++px) {
                     unsigned inside = 0;
                     for (unsigned j = 0; j < count; ++j) {
                        const unsigned pos = positions >> (j * 8) & 0xff;
                        const int sx = px * 256 + (int)(pos & 0xf) * 16;
                        const int sy = py * 256 + (int)(pos >> 4) * 16;
                        if (sx >= x[0] && sx < x[1] && sy >= y[0] && sy < y[1])
                           inside |= 1u << j;
                     }

                     const unsigned all = (1u << count) - 1;
                     const unsigned left =
                        all & ~hidden_samples(&cut, px, py);
                     if (left != inside) {
                        fprintf(stderr,
                                "FAIL %s: %.9g to %.9g, %.9g to %.9g: pixel "
                                "%u, %u has samples %#x, want %#x\n",
                                samples[s].name, x0, x1, y0, y1, px, py, left,
                                inside);
                        return false;
                     }
                     partial += inside && inside != all;
                     hides |= inside != all;
                  }
               }

               /* A draw without such a pixel keeps its shaders. */
               if (minx < maxx && miny < maxy &&
                   agx_viewport_cut_hides(&cut) != hides) {
                  fprintf(stderr,
                          "FAIL %s: %.9g to %.9g, %.9g to %.9g: hides\n",
                          samples[s].name, x0, x1, y0, y1);
                  return false;
               }
               cuts += hides;
               uncut += !hides;
            }
         }
      }

      /* Nothing is left to do with only one sample. */
      assert((partial > 0) == (count > 1));
      assert((cuts > 0) == (count > 1) && uncut > 0);
   }
   return true;
}

static void
test_inset(void)
{
   const struct agx_pixel_inset zero = {0};

   for (unsigned s = 0; s < ARRAY_SIZE(samples); ++s) {
      const struct agx_pixel_inset inset =
         agx_pixel_inset_samples(samples[s].positions, samples[s].count);
      assert(agx_pixel_inset_equal(inset, inset));
      assert(!agx_pixel_inset_equal(inset, zero));
   }

   const struct agx_pixel_inset left = agx_pixel_inset_samples(0xc141, 2);
   assert(left.left == 16 && left.right == 255 - 16);
   assert(left.top == 64 && left.bottom == 255 - 192);

   assert(!agx_viewport_edge_is_fractional(0.0f));
   assert(!agx_viewport_edge_is_fractional(-3.0f));
   assert(!agx_viewport_edge_is_fractional(99.999f));
   assert(!agx_viewport_edge_is_fractional(1e30f));
   assert(agx_viewport_edge_is_fractional(99.997f));
   assert(agx_viewport_edge_is_fractional(-0.5f));
   assert(agx_viewport_edge_is_fractional(16383.2f));
}

/* A corner in clip space, with the position in pixels that the viewport of the
 * application gives it. */
struct corner {
   double x, y, w;
};

/* What the vertex shader writes for x or y, given in pixels. */
static float
to_clip(double x, float w, float start, float size)
{
   const double scale = 0.5 * size;
   return (float)((x - (start + scale)) / scale * w);
}

/* One edge of a triangle as the A18 Pro draws it (#4085): cut at the guard band
 * of the viewport, then moved into the range of window coordinates. Returns
 * false if the hardware loses the triangle. If @remap, with the viewport of
 * agx_viewport_axis(), else with the one of the application. */
static bool
draw_edge(const float vp[4], const struct corner in[2], bool remap,
          struct corner out[2])
{
   const struct agx_viewport_axis app[2] = {
      {vp[0] + 0.5f * vp[2], 0.5f * vp[2], 1.0f, 0.0f},
      {vp[1] + 0.5f * vp[3], 0.5f * vp[3], 1.0f, 0.0f},
   };
   const struct agx_viewport_axis hw[2] = {
      remap ? agx_viewport_axis(vp[0], vp[2]) : app[0],
      remap ? agx_viewport_axis(vp[1], vp[3]) : app[1],
   };

   double clip[2][3];
   for (unsigned i = 0; i < 2; ++i) {
      const float w = in[i].w;
      const float pos[2] = {
         to_clip(in[i].x, w, vp[0], vp[2]),
         to_clip(in[i].y, w, vp[1], vp[3]),
      };
      /* What agx_nir_lower_viewport_remap() does. */
      for (unsigned c = 0; c < 2; ++c)
         clip[i][c] = fmaf(pos[c], hw[c].pos_scale, w * hw[c].pos_offset);
      clip[i][2] = w;
   }

   double t[2] = {0.0, 1.0};
   for (unsigned plane = 0; plane < 4; ++plane) {
      const double sign = plane & 1 ? -1.0 : 1.0;
      double d[2];
      for (unsigned i = 0; i < 2; ++i)
         d[i] = AGX_GUARD_BAND * clip[i][2] + sign * clip[i][plane / 2];
      if (d[0] < 0.0 && d[1] < 0.0)
         return true; /* Only the rest of the triangle is left. */
      if (d[0] < 0.0)
         t[0] = MAX2(t[0], d[0] / (d[0] - d[1]));
      if (d[1] < 0.0)
         t[1] = MIN2(t[1], d[0] / (d[0] - d[1]));
   }
   if (t[0] >= t[1])
      return true; /* The same, past a corner of the guard band. */

   for (unsigned i = 0; i < 2; ++i) {
      double at[3];
      for (unsigned c = 0; c < 3; ++c)
         at[c] = clip[0][c] + t[i] * (clip[1][c] - clip[0][c]);

      double window[2];
      for (unsigned c = 0; c < 2; ++c) {
         window[c] = hw[c].translate + hw[c].scale * at[c] / at[2];
         if (window[c] >= 28672.0)
            return false;
         window[c] =
            CLAMP(window[c], AGX_MIN_WINDOW_COORD, AGX_MAX_WINDOW_COORD);
      }
      out[i] = (struct corner){window[0], window[1], at[2]};
   }
   return true;
}

/* How far, in pixels, the edge is off anywhere in a framebuffer. */
static double
edge_error(const float vp[4], const struct corner wanted[2], bool remap)
{
   /* The positions are floats, so that is where the corners really are. */
   struct corner in[2];
   for (unsigned i = 0; i < 2; ++i) {
      const double w = in[i].w = wanted[i].w;
      const double sx = 0.5 * vp[2], sy = 0.5 * vp[3];
      in[i].x = vp[0] + sx + sx * to_clip(wanted[i].x, w, vp[0], vp[2]) / w;
      in[i].y = vp[1] + sy + sy * to_clip(wanted[i].y, w, vp[1], vp[3]) / w;
   }

   struct corner out[2] = {in[0], in[1]};
   if (!draw_edge(vp, in, remap, out))
      return INFINITY;

   /* The distance from the right line, at the ends of the part of the drawn edge
    * inside of the framebuffer. */
   const double dx = in[1].x - in[0].x, dy = in[1].y - in[0].y;
   const double ex = out[1].x - out[0].x, ey = out[1].y - out[0].y;
   double t[2] = {0.0, 1.0};
   for (unsigned c = 0; c < 2; ++c) {
      const double start = c ? out[0].y : out[0].x, d = c ? ey : ex;
      if (d == 0.0) {
         if (start < 0.0 || start > 16384.0)
            return 0.0;
         continue;
      }
      const double a = -start / d, b = (16384.0 - start) / d;
      t[0] = MAX2(t[0], MIN2(a, b));
      t[1] = MIN2(t[1], MAX2(a, b));
   }
   if (t[0] >= t[1])
      return 0.0;

   double error = 0.0;
   for (unsigned i = 0; i < 2; ++i) {
      const double x = out[0].x + t[i] * ex, y = out[0].y + t[i] * ey;
      error = MAX2(error, fabs((x - in[0].x) * dy - (y - in[0].y) * dx) /
                             hypot(dx, dy));
   }
   return error;
}

/* The corners of the measurements in #4085, and what the hardware does with the
 * viewport of the application. */
static bool
test_far_corners(void)
{
   static const struct {
      float vp[4];
      struct corner far;
      double becomes; /* 0: lost */
   } tests[] = {
      {{0, 0, 32768, 256}, {20000, 0, 1}, 20000},
      {{0, 0, 32768, 256}, {20480, 0, 1}, 20480},
      {{0, 0, 32768, 256}, {20600, 0, 1}, 20480},
      {{0, 0, 32768, 256}, {24576, 0, 1}, 20480},
      {{0, 0, 32768, 256}, {27648, 0, 1}, 20480},
      {{0, 0, 32768, 256}, {28672, 0, 1}, 0},
      {{0, 0, 32768, 256}, {32768, 0, 1}, 0},
      {{-4096, 0, 32768, 256}, {-4096, 0, 1}, -4096},
      {{-4200, 0, 32768, 256}, {-4200, 0, 1}, -4096},
      {{-16384, 0, 32768, 256}, {-16384, 0, 1}, -4096},
   };
   bool ok = true;

   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      for (unsigned axis = 0; axis < 2; ++axis) {
         const float *v = tests[i].vp;
         float vp[4] = {v[axis], v[!axis], v[2 + axis], v[2 + !axis]};
         const double x = tests[i].far.x;
         struct corner edge[2] = {{x, 0, 1}, {x < 0 ? 16384 : 0, 96, 1}};
         if (axis) {
            edge[0] = (struct corner){edge[0].y, edge[0].x, 1};
            edge[1] = (struct corner){edge[1].y, edge[1].x, 1};
         }

         struct corner out[2];
         const bool drawn = draw_edge(vp, edge, false, out);
         const double got = !drawn ? 0 : axis ? out[0].y : out[0].x;
         const double error = edge_error(vp, edge, true);
         if (fabs(got - tests[i].becomes) > 0.01 || error > 1.0 / 256.0) {
            fprintf(stderr, "FAIL corner at %g: %g, want %g; off by %g px\n", x,
                    got, tests[i].becomes, error);
            ok = false;
         }
      }
   }
   return ok;
}

/* Edges through viewports of all sizes and places, also with perspective. */
static bool
test_far_edges(void)
{
   static const float sizes[] = {1,     255.5f, 3840,  7680,
                                 11520, 16384,  24576, 32768};
   static const float starts[] = {-28000, -14848, -4096, -3840.25f,
                                  0,      100.5f, 8192,  12000};
   unsigned wrong_before = 0, draws = 0;
   double worst = 0.0;

   for (unsigned i = 0; i < 64 * 64; ++i) {
      const float w = sizes[i % 8], h = sizes[i / 8 % 8];
      const float x = starts[i / 64 % 8], y = starts[i / 512 % 8];
      const bool flip = i % 3 == 0;
      const float vp[4] = {x, flip ? y + h : y, w, flip ? -h : h};

      for (unsigned j = 0; j < 24; ++j) {
         /* Corners up to three times the viewport away from its middle. */
         struct corner edge[2];
         for (unsigned k = 0; k < 2; ++k) {
            const unsigned r = (i * 24 + j) * 2 + k;
            edge[k].x = x + w * (0.5 + 3.0 * ((r * 7919u) % 2001 / 1000.0 - 1));
            edge[k].y = y + h * (0.5 + 3.0 * ((r * 6101u) % 1999 / 999.0 - 1));
            edge[k].w = 1.0 + (r * 31u) % 5;
         }
         if (hypot(edge[1].x - edge[0].x, edge[1].y - edge[0].y) < 0.01)
            continue;

         ++draws;
         wrong_before += edge_error(vp, edge, false) > 1.0 / 256.0;
         worst = MAX2(worst, edge_error(vp, edge, true));
      }
   }

   printf("viewport: %u edges, %u wrong without the remap, %g px off with it\n",
          draws, wrong_before, worst);
   return wrong_before > 0 && worst <= 1.0 / 256.0;
}

/* The hardware gets a viewport inside of the largest framebuffer unchanged. */
static bool
test_ordinary_viewports(void)
{
   for (unsigned a = 0; a <= 16384; a += 61) {
      for (unsigned b = a; b <= 16384; b += 67) {
         for (unsigned flip = 0; flip < 2; ++flip) {
            const float start = flip ? b : a;
            const float size = flip ? -(float)(b - a) : (float)(b - a);
            const struct agx_viewport_axis axis =
               agx_viewport_axis(start, size);
            if (!agx_viewport_axis_fits(start, size) ||
                axis.translate != start + 0.5f * size ||
                axis.scale != 0.5f * size || axis.pos_scale != 1.0f ||
                axis.pos_offset != 0.0f) {
               fprintf(stderr, "FAIL viewport at %g, size %g\n", start, size);
               return false;
            }
         }
      }
   }

   /* The largest one, and the first ones that are too large. */
   return agx_viewport_axis_fits(0.0f, 16384.0f) &&
          !agx_viewport_axis_fits(-1.0f, 16384.0f) &&
          !agx_viewport_axis_fits(0.0f, 16385.0f) &&
          agx_viewport_axis_fits(-1920.0f, 7680.0f) &&
          !agx_viewport_axis_fits(-3840.0f, 11520.0f);
}

int
main(void)
{
   test_inset();
   bool ok = test_whole_pixels();
   ok &= test_centers();
   ok &= test_samples();
   ok &= test_cuts();
   ok &= test_ordinary_viewports();
   ok &= test_far_corners();
   ok &= test_far_edges();
   if (!ok)
      return 1;
   puts("viewport: whole pixels, centers, samples, cuts and far corners "
        "passed");
   return 0;
}
