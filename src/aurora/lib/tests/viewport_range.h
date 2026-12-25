/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The primitives of aurora-viewport-range and aurora-gl-viewport-range, and
 * what they have to look like: corners far outside of the framebuffer, some
 * with different w or behind the viewer, and every pixel checked on its own.
 *
 * Each pixel has the interpolated place of the corners in the first two
 * channels, the depth in the third, and 1 in the last one if it is drawn.
 *
 * With the argument "list", the tests print the wrong pixels, at most LIST_MAX
 * of a primitive.
 */

#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

/* The target. It has three bands, one for each draw of a primitive, and the one
 * in the middle is for the viewport to test. */
#define SIZE       384
#define BAND       (SIZE / 3)
#define SHAPES     8
#define POINT_SIZE 9.0f
#define CLIP_X     100.0
#define LIST_MAX   300

struct viewport {
   float x, y, width, height;
};

enum primitive {
   TRIANGLES,
   LINES,
   POINTS,
};

struct look {
   enum primitive primitive;
   bool clip; /* at CLIP_X, by a clip distance */
   bool conservative;
   unsigned samples;
   bool list;
};

struct result {
   unsigned missing, extra, moved, depth;
   unsigned ordinary; /* of these pixels, in the ordinary viewports */
   double worst;
};

static double
cross(const double a[3], const double b[3], double x, double y)
{
   return ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) /
          hypot(b[0] - a[0], b[1] - a[1]);
}

/* The weight of each corner at a point, in clip space, where a corner can also
 * be behind the viewer. All have the sign of the return value if the point is
 * inside of the triangle and in front of the viewer. distance: how far that
 * point is inside of the opposite edge, in pixels. */
static double
weights(const double c[3][3], double x, double y, double weight[3],
        double distance[3])
{
   double line[3][3], sum = 0;
   for (unsigned i = 0; i < 3; ++i) {
      const double *a = c[(i + 1) % 3], *b = c[(i + 2) % 3];
      const double ww = a[2] * b[2];
      line[i][0] = ww * (a[1] - b[1]);
      line[i][1] = ww * (b[0] - a[0]);
      line[i][2] = ww * (a[0] * b[1] - a[1] * b[0]);
   }
   const double turn =
      c[0][2] * (line[0][0] * c[0][0] + line[0][1] * c[0][1] + line[0][2]) < 0
         ? -1
         : 1;
   for (unsigned i = 0; i < 3; ++i) {
      weight[i] = line[i][0] * x + line[i][1] * y + line[i][2];
      distance[i] = turn * weight[i] / hypot(line[i][0], line[i][1]);
      sum += weight[i];
   }
   return sum;
}

/* How far a point is inside of the triangle, in pixels. */
static double
inside_triangle(const double c[3][3], double x, double y)
{
   double weight[3], distance[3];
   weights(c, x, y, weight, distance);
   return fmin(distance[0], fmin(distance[1], distance[2]));
}

/* How far a point is from the line through a and b, along the shorter direction
 * of the line, which is how lines without a width are drawn. */
static double
from_line(const double a[3], const double b[3], double x, double y)
{
   const double dx = b[0] - a[0], dy = b[1] - a[1];
   const double major = fmax(fabs(dx), fabs(dy)) / hypot(dx, dy);
   return fabs(cross(a, b, x, y)) / major;
}

/* The place of the corners, interpolated with perspective. That is not the
 * place of the pixel if the corners differ in w. line: 0 to 2 for the one that
 * starts at this corner, or -1 for the triangle. */
static void
expected(const double c[3][3], int line, double x, double y, double at[2])
{
   double weight[3] = {0}, distance[3];
   double sum;
   if (line < 0) {
      sum = weights(c, x, y, weight, distance);
   } else {
      const unsigned next = (line + 1) % 3;
      const double *a = c[line], *b = c[next];
      const double dx = b[0] - a[0], dy = b[1] - a[1];
      const double t =
         ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy);
      weight[line] = (1 - t) / a[2];
      weight[next] = t / b[2];
      sum = weight[line] + weight[next];
   }

   for (unsigned j = 0; j < 2; ++j) {
      at[j] = 0;
      for (unsigned i = 0; i < 3; ++i)
         at[j] += weight[i] * c[i][j] / sum;
   }
}

/* How many pixels away from here the interpolated position belongs. */
static double
moved(const double c[3][3], int line, double x, double y, const float *got)
{
   double at[2], right[2], below[2];
   expected(c, line, x, y, at);
   expected(c, line, x + 1, y, right);
   expected(c, line, x, y + 1, below);

   double step = 1;
   for (unsigned i = 0; i < 2; ++i)
      step = fmax(step, fmax(fabs(right[i] - at[i]), fabs(below[i] - at[i])));
   return fmax(fabs(got[0] - at[0]), fabs(got[1] - at[1])) / step;
}

static void
list_pixel(const double c[3][3], unsigned before, unsigned i, const char *what,
           double off, const float *p)
{
   if (before >= LIST_MAX)
      return;
   if (!before)
      printf("   corners (x, y, w): %.9g %.9g %.9g, %.9g %.9g %.9g, %.9g %.9g "
             "%.9g\n",
             c[0][0], c[0][1], c[0][2], c[1][0], c[1][1], c[1][2], c[2][0],
             c[2][1], c[2][2]);
   printf("   pixel %u %u %s: %.3f pixels off, drew %.9g %.9g %.9g %g\n",
          i % SIZE, i / SIZE, what, off, p[0], p[1], p[2], p[3]);
}

static struct result
check_pixels(const struct look *look, const float (*pixels)[4],
             const double corner[3][3])
{
   struct result r = {0};

   for (unsigned i = 0; i < SIZE * SIZE; ++i) {
      const double x = i % SIZE + 0.5, y = i / SIZE + 0.5;
      const float *p = pixels[i];
      const bool drawn = p[3] != 0.0f;
      double inside, slack = 0.06, tolerance = 0.25, off = INFINITY;
      double depth_x = x;

      if (look->primitive == POINTS) {
         inside = -INFINITY;
         for (unsigned c = 0; c < 3; ++c) {
            const double d = POINT_SIZE / 2 - fmax(fabs(x - corner[c][0]),
                                                   fabs(y - corner[c][1]));
            if (d > inside) {
               inside = d;
               depth_x = corner[c][0];
               off = fmax(fabs(p[0] - corner[c][0]), fabs(p[1] - corner[c][1]));
            }
         }
      } else if (look->primitive == LINES) {
         /* Where two lines cross, either is right. */
         inside = -INFINITY;
         for (unsigned c = 0; c < 3; ++c) {
            const double d =
               0.5 - from_line(corner[c], corner[(c + 1) % 3], x, y);
            inside = fmax(inside, d);
            if (d > -1)
               off = fmin(off, moved(corner, c, x, y, p));
         }
         slack = 0.2;
         tolerance = 1.0;
      } else {
         inside = inside_triangle(corner, x, y);
         off = moved(corner, -1, x, y, p);
         if (look->clip)
            inside = fmin(inside, x - CLIP_X);
         /* Pixels at an edge get a mixed color. */
         if (look->samples > 1)
            slack = 0.8;
         /* Every pixel that the triangle touches is drawn. */
         if (look->conservative) {
            inside += 0.75;
            slack = 0.75;
            tolerance = 1.0;
         }
      }

      if (fabs(inside) < slack)
         continue;
      const bool ordinary_band = i / SIZE / BAND != 1;
      const unsigned before = r.extra + r.missing + r.moved + r.depth;
      if (inside < 0 || !drawn) {
         if (look->list && (inside > 0 || drawn))
            list_pixel(corner, before, i, drawn ? "too many" : "missing", off,
                       p);
         r.extra += inside < 0 && drawn;
         r.missing += inside > 0;
         r.ordinary += ordinary_band && (inside > 0 || drawn);
         continue;
      }
      const bool moved_here = !(off <= tolerance);
      const bool depth_here = !(fabs(p[2] - (0.5 + depth_x * 1e-6)) <= 2e-6);
      if (look->list && (moved_here || depth_here))
         list_pixel(corner, before, i, moved_here ? "position" : "depth", off,
                    p);
      r.moved += moved_here;
      r.depth += depth_here;
      r.ordinary += ordinary_band && (moved_here || depth_here);
      r.worst = fmax(r.worst, off);
   }

   return r;
}

/* How many of the clip-space positions that the last vertex stage has put into
 * a buffer are wrong. A viewport must not change them. z_from: the depth in
 * clip space, divided by w, that a window depth of zero has. */
static unsigned
check_captured(const float (*positions)[4], unsigned count,
               const struct viewport *vp, const double corner[3][3],
               double z_from)
{
   unsigned wrong = 0;

   for (unsigned i = 0; i < count; ++i) {
      const double *c = corner[i % 3];
      const double depth = 0.5 + c[0] * 1e-6;
      const double want[4] = {
         ((c[0] - vp->x) / vp->width * 2 - 1) * c[2],
         ((c[1] - vp->y) / vp->height * 2 - 1) * c[2],
         (z_from + depth * (1 - z_from)) * c[2],
         c[2],
      };
      bool ok = true;
      for (unsigned j = 0; j < 4; ++j)
         ok &=
            fabs(positions[i][j] - want[j]) <= 1e-5 * fmax(1.0, fabs(want[j]));
      wrong += !ok;
   }
   return wrong;
}

static uint32_t seed;

static double
random_in(double low, double high)
{
   seed = seed * 1664525u + 1013904223u;
   return low + (high - low) * ((seed >> 8) / (double)(1 << 24));
}

/* A primitive with an edge through the target and corners up to one and a half
 * times the viewport away, so that some get out of the range of the hardware.
 * Points have two in the target. The center of the third is next to it, but
 * inside of the viewport, so the part of the point in the target has to be
 * there. It is next to the band in the middle: the ordinary viewports end at
 * the edge of the target. */
static void
shape(enum primitive primitive, const struct viewport *vp, unsigned index,
      double corner[3][3])
{
   seed = index * 7919u + 17u;
   const double x = random_in(120, 260), y = random_in(140, 244);
   const double angle = random_in(0, 2 * M_PI);
   const double reach = 1.5 * fmax(fabs(vp->width), fabs(vp->height));

   for (unsigned i = 0; i < 3; ++i) {
      /* Two against each other, and the third at a right angle. */
      const double a = angle + M_PI * (i == 2 ? 0.5 : i);
      const double far = random_in(0.3, 1.0) * reach;
      double at[2] = {x + cos(a) * far, y + sin(a) * far};
      if (primitive == POINTS) {
         at[0] = random_in(20, 100) + 120 * i;
         at[1] = random_in(20, 360);
         if (i == 2) {
            const bool left = index & 2 && vp->x < -POINT_SIZE;
            at[0] = left ? -2.25 : SIZE + 2.25;
            at[1] = random_in(BAND + POINT_SIZE, 2 * BAND - POINT_SIZE);
         }
      }
      /* The shader gets floats, so these are the real places. */
      corner[i][0] = (float)at[0];
      corner[i][1] = (float)at[1];
      corner[i][2] = index & 1 ? (float)random_in(1, 4) : 1.0;
   }

   /* The first corner behind the viewer. The triangle then starts at the edge
    * between the others and goes on away from this corner without an end, so
    * both ends of the edge through the target are on the same side of it. */
   if (index % 4 == 3 && primitive == TRIANGLES) {
      const double near = random_in(0.2, 0.5) * reach;
      const double far = near * random_in(1.5, 2.0);
      corner[0][0] = (float)(x + cos(angle) * far);
      corner[0][1] = (float)(y + sin(angle) * far);
      corner[0][2] = -corner[0][2];
      corner[1][0] = (float)(x + cos(angle) * near);
      corner[1][1] = (float)(y + sin(angle) * near);
   }
}
