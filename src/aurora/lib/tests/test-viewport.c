/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_viewport.h"

#undef NDEBUG
#include <assert.h>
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

int
main(void)
{
   test_inset();
   bool ok = test_whole_pixels();
   ok &= test_centers();
   ok &= test_samples();
   if (!ok)
      return 1;
   puts("viewport: whole pixels, centers and samples passed");
   return 0;
}
