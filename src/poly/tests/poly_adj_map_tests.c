/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG

#include <assert.h>
#include <stdbool.h>

#include "poly/geometry.h"

/* poly_map_adj_vertex() against the Vulkan vertex order of each adjacency
 * topology ("Barycentric Interpolation"; odd strip triangles follow the
 * provoking mode). */
static void
check(enum mesa_prim prim, bool first, const unsigned *expected, unsigned n)
{
   for (unsigned i = 0; i < n; ++i)
      assert(poly_map_adj_vertex(i, prim, first) == expected[i]);
}

int
main(void)
{
   static const unsigned lines[] = {1, 2, 5, 6, 9, 10};
   static const unsigned line_strip[] = {1, 2, 2, 3, 3, 4};
   static const unsigned tris[] = {0, 2, 4, 6, 8, 10};
   static const unsigned strip_first[] = {0, 2, 4, 2, 6, 4, 4, 6, 8, 6, 10, 8};
   static const unsigned strip_last[] = {0, 2, 4, 4, 2, 6, 4, 6, 8, 8, 6, 10};

   for (unsigned first = 0; first < 2; ++first) {
      check(MESA_PRIM_LINES_ADJACENCY, first, lines, 6);
      check(MESA_PRIM_LINE_STRIP_ADJACENCY, first, line_strip, 6);
      check(MESA_PRIM_TRIANGLES_ADJACENCY, first, tris, 6);
   }

   check(MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, true, strip_first, 12);
   check(MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, false, strip_last, 12);
   return 0;
}
