/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the bounds test of the gen1 instance push program on the CPU, from its
 * op table, and compare it with the same test done in double precision.
 *
 * The program enters an instance when the object-space ray passes the bounds
 * of its geometry. The triangles behind them are tested watertightly, so the
 * bounds must be too: a ray that passes the bounds moved outward by the error
 * of the triangle test has to enter, or a hit on an edge is lost. A ray that
 * misses them by many times that error must not enter.
 *
 * The rest of the program reads two more results of these ops: the larger of
 * the x and y direction, and the error itself.
 *
 * The check is checked by giving the program constants that move the bounds
 * too little and too far. Both must be reported.
 */

#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "agx3_rt_gen1_instance_push.h"
#include "agx3_rt_gen1_instance_push_ops.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define OPS agx3_rt_gen1_instance_push_ops

/* Rays of each kind */
#define NUM_RAYS 40000u

/* Where the program keeps its values, in 16-bit register halves. */
static const uint8_t reg_origin[3] = {10, 14, 0};
static const uint8_t reg_dir[3] = {12, 16, 2};
static const uint8_t reg_lo[3] = {42, 28, 30};
static const uint8_t reg_hi[3] = {32, 34, 62};
#define REG_T_MIN     46
#define REG_T_MAX     4
#define REG_LONGER_XY 24
#define REG_ERROR     36
#define REG_ENTER     38

/* Dwords of the constants */
#define CONST_OUTWARD 0

struct machine {
   uint16_t half[256];
   uint32_t constants[28];
   uint32_t random;
};

struct ray {
   float origin[3], dir[3], lo[3], hi[3], t_min, t_max;
};

enum scene {
   SCENE_INSIDE, /* aimed at a point in the box */
   SCENE_EDGE,   /* aimed at a face, an edge or a corner */
   SCENE_FLAT,   /* the same, on a box without thickness */
   SCENE_AXIS,   /* the same, with some directions +0 or -0 */
   SCENE_POINT,  /* the box is one point, and the ray starts there */
   SCENE_PAST,   /* aimed near the box */
   NUM_SCENES,
};

static uint32_t
next_random(uint32_t *state)
{
   *state ^= *state << 13;
   *state ^= *state >> 17;
   *state ^= *state << 5;
   return *state;
}

static double
uniform(uint32_t *state, double lo, double hi)
{
   return lo + (hi - lo) * (next_random(state) / 4294967296.0);
}

static uint64_t
field(const struct agx3_rt_gen1_native_op *op, unsigned id)
{
   for (unsigned i = 0; i < op->nfields; ++i) {
      if (op->fields[i].field == id)
         return op->fields[i].value;
   }
   return 0;
}

/* An operand is a block of fields: immediate, register, uniform, ..., class at
 * 8, size at 9, absolute value at 13, negate at 14. */
static bool
read_bits(const struct machine *m, const struct agx3_rt_gen1_native_op *op,
          unsigned block, uint32_t *value)
{
   const unsigned size = field(op, block + 9);
   switch (field(op, block + 8)) {
   case 0:
   case 1:
      *value = field(op, block);
      return true;
   case 2: {
      const unsigned r = field(op, block + 1);
      *value = m->half[r] | (size == 2 ? (uint32_t)m->half[r + 1] << 16 : 0);
      return size == 1 || size == 2;
   }
   case 3: {
      const unsigned u = field(op, block + 2);
      if (u < 8 || (u - 8) / 2 >= ARRAY_SIZE(m->constants) || u % 2)
         return false;
      *value = m->constants[(u - 8) / 2];
      return size == 2;
   }
   default:
      return false;
   }
}

static bool
read_float(const struct machine *m, const struct agx3_rt_gen1_native_op *op,
           unsigned block, float *value)
{
   uint32_t bits;
   const unsigned class = field(op, block + 8);
   if ((class != 2 && class != 3) || field(op, block + 9) != 2 ||
       !read_bits(m, op, block, &bits))
      return false;
   *value = uif(bits);
   if (field(op, block + 13))
      *value = fabsf(*value);
   if (field(op, block + 14))
      *value = -*value;
   return true;
}

static void
write_reg(struct machine *m, unsigned r, unsigned size, uint32_t value)
{
   m->half[r] = value;
   if (size == 2)
      m->half[r + 1] = value >> 16;
}

static bool
step(struct machine *m, const struct agx3_rt_gen1_native_op *op)
{
   float a, b, c;
   switch (op->name) {
   case AGX3_MN_f32rcp: {
      if (!read_float(m, op, 17, &a))
         return false;
      /* The hardware may be off by one in the last place. */
      uint32_t bits = fui(1.0f / a);
      if (isfinite(uif(bits)) && uif(bits) != 0.0f)
         bits += (int)(next_random(&m->random) % 3) - 1;
      write_reg(m, field(op, 2), field(op, 10), bits);
      return true;
   }
   case AGX3_MN_f32add:
      if (!read_float(m, op, 17, &a) || !read_float(m, op, 34, &b))
         return false;
      write_reg(m, field(op, 2), field(op, 10), fui(a + b));
      return true;
   case AGX3_MN_f32mul:
      if (!read_float(m, op, 17, &a) || !read_float(m, op, 34, &b))
         return false;
      write_reg(m, field(op, 2), field(op, 10), fui(a * b));
      return true;
   case AGX3_MN_f32fma:
      if (!read_float(m, op, 17, &a) || !read_float(m, op, 34, &b) ||
          !read_float(m, op, 51, &c))
         return false;
      write_reg(m, field(op, 2), field(op, 10), fui(fmaf(a, b, c)));
      return true;
   case AGX3_MN_fsel: {
      uint32_t if_true, if_false;
      bool pass;
      if (field(op, 0) || !read_float(m, op, 34, &a) ||
          !read_float(m, op, 51, &b) || !read_bits(m, op, 68, &if_true) ||
          !read_bits(m, op, 85, &if_false))
         return false;
      switch (field(op, 110)) {
      case 1:
         pass = a < b;
         break;
      case 2:
         pass = a > b;
         break;
      case 3:
         pass = a < b || isnan(b);
         break;
      case 6:
         pass = a <= b;
         break;
      case 7:
         pass = a > b || isnan(b);
         break;
      default:
         return false;
      }
      write_reg(m, field(op, 3), field(op, 11), pass ? if_true : if_false);
      return true;
   }
   default:
      return false;
   }
}

/* The bounds test is what the first branch, for groups without an instance to
 * test, skips. */
static bool
find_bounds_test(unsigned *first, unsigned *end)
{
   for (unsigned i = 0; i < ARRAY_SIZE(OPS); ++i) {
      if (OPS[i].target != UINT32_MAX) {
         *first = i + 1;
         *end = OPS[i].target;
         return OPS[i].name == AGX3_MN_bn && *end > *first &&
                *end < ARRAY_SIZE(OPS);
      }
   }
   return false;
}

static struct ray
make_ray(enum scene scene, uint32_t *random)
{
   struct ray ray;
   double target[3], dir[3], length = 0;
   const double size = pow(10, uniform(random, -2, 3));
   const double away = pow(10, uniform(random, -2, 4));
   const unsigned thin = next_random(random) % 3;

   for (unsigned i = 0; i < 3; ++i) {
      const double center = uniform(random, -1, 1) * away;
      double half = size * uniform(random, 0.1, 1);
      if (scene == SCENE_POINT || (scene == SCENE_FLAT && i == thin))
         half = 0;
      ray.lo[i] = center - half;
      ray.hi[i] = center + half;

      double at = uniform(random, 0, 1);
      if (scene != SCENE_INSIDE && scene != SCENE_PAST) {
         const unsigned side = next_random(random) % 3;
         at = side == 2 ? at : side;
      } else if (scene == SCENE_PAST) {
         at = uniform(random, -2, 3);
      }
      target[i] = ray.lo[i] + at * ((double)ray.hi[i] - ray.lo[i]);

      dir[i] = uniform(random, -1, 1);
      if ((scene == SCENE_AXIS || scene == SCENE_POINT) && i != thin &&
          next_random(random) % 2)
         dir[i] = next_random(random) % 2 ? 0.0 : -0.0;
      length += dir[i] * dir[i];
   }

   const double scale = pow(10, uniform(random, -2, 2)) / sqrt(length);
   const double distance =
      scene == SCENE_POINT ? 0 : pow(10, uniform(random, -3, 4)) / scale;
   for (unsigned i = 0; i < 3; ++i) {
      ray.dir[i] = dir[i] * scale;
      ray.origin[i] = target[i] - ray.dir[i] * distance;
   }
   ray.t_min = next_random(random) % 2 ? 0 : distance * uniform(random, 0, 1.2);
   ray.t_max = next_random(random) % 2
                  ? INFINITY
                  : ray.t_min + distance * uniform(random, 0, 2);
   return ray;
}

/* The error of the watertight triangle test: 5 * 2^-24 times the extent of the
 * box around the ray origin on the longest axis of the ray, plus the larger
 * one of the other two. */
static double
triangle_error(const struct ray *ray)
{
   double extent[3];
   unsigned k = 0;
   for (unsigned i = 0; i < 3; ++i) {
      extent[i] = MAX2(fabs((double)ray->lo[i] - ray->origin[i]),
                       fabs((double)ray->hi[i] - ray->origin[i]));
      if (fabsf(ray->dir[i]) > fabsf(ray->dir[k]))
         k = i;
   }
   return 5 * 0x1p-24 *
          (extent[k] + MAX2(extent[(k + 1) % 3], extent[(k + 2) % 3]));
}

static bool
passes(const struct ray *ray, double outward)
{
   double near = ray->t_min, far = ray->t_max;
   for (unsigned i = 0; i < 3; ++i) {
      const double lo = (double)ray->lo[i] - ray->origin[i] - outward;
      const double hi = (double)ray->hi[i] - ray->origin[i] + outward;
      if (ray->dir[i] == 0) {
         if (lo > 0 || hi < 0)
            return false;
         continue;
      }
      const double a = lo / ray->dir[i], b = hi / ray->dir[i];
      near = MAX2(near, MIN2(a, b));
      far = MIN2(far, MAX2(a, b));
   }
   return near <= far;
}

struct counts {
   unsigned lost, entered_far, wrong_dir, wrong_error, entered, passed;
};

static bool
run(uint32_t outward, struct counts *counts)
{
   const uint8_t *data;
   size_t length;
   unsigned first, end;
   struct machine m = {.random = 0x2545f491};
   uint32_t random = 0x9e3779b9;

   *counts = (struct counts){0};
   agx3_rt_gen1_instance_push_constants(&data, &length);
   if (length != sizeof(m.constants) || !find_bounds_test(&first, &end))
      return false;
   memcpy(m.constants, data, length);
   if (outward)
      m.constants[CONST_OUTWARD] = outward;

   for (unsigned n = 0; n < NUM_SCENES * NUM_RAYS; ++n) {
      const struct ray ray = make_ray(n / NUM_RAYS, &random);
      memset(m.half, 0, sizeof(m.half));
      for (unsigned i = 0; i < 3; ++i) {
         write_reg(&m, reg_origin[i], 2, fui(ray.origin[i]));
         write_reg(&m, reg_dir[i], 2, fui(ray.dir[i]));
         write_reg(&m, reg_lo[i], 2, fui(ray.lo[i]));
         write_reg(&m, reg_hi[i], 2, fui(ray.hi[i]));
      }
      write_reg(&m, REG_T_MIN, 2, fui(ray.t_min));
      write_reg(&m, REG_T_MAX, 2, fui(ray.t_max));

      for (unsigned i = first; i < end; ++i) {
         if (!step(&m, &OPS[i])) {
            fprintf(stderr, "op %u: this test does not know it\n", i);
            return false;
         }
      }

      const bool enter = m.half[REG_ENTER];
      const float longer =
         uif(m.half[REG_LONGER_XY] | (uint32_t)m.half[REG_LONGER_XY + 1] << 16);
      const float error =
         uif(m.half[REG_ERROR] | (uint32_t)m.half[REG_ERROR + 1] << 16);
      const double exact = triangle_error(&ray);

      /* A part in 10^9 is for the rounding of the reference. */
      const bool must_enter = passes(&ray, exact * (1 - 1e-9));
      counts->passed += must_enter;
      counts->entered += enter;
      counts->lost += must_enter && !enter;
      counts->entered_far += enter && !passes(&ray, exact * 8);
      counts->wrong_dir +=
         fui(longer) !=
         fui(fabsf(ray.dir[0]) < fabsf(ray.dir[1]) ? ray.dir[1] : ray.dir[0]);
      counts->wrong_error +=
         !(error >= exact * (1 - 1e-9) && error <= exact * (1 + 0x1p-20));
   }
   return true;
}

int
main(void)
{
   struct counts c;
   bool ok = true;

   if (!run(0, &c)) {
      fprintf(stderr, "the bounds test did not run\n");
      return 1;
   }
   printf("%u rays: %u pass the exact test, %u enter\n", NUM_SCENES * NUM_RAYS,
          c.passed, c.entered);
   if (c.lost || c.entered_far || c.wrong_dir || c.wrong_error) {
      fprintf(stderr,
              "%u rays do not enter though they pass, %u enter though they "
              "miss by far, %u wrong directions, %u wrong errors\n",
              c.lost, c.entered_far, c.wrong_dir, c.wrong_error);
      ok = false;
   }

   if (!run(fui(0.5f), &c) || !c.lost) {
      fprintf(stderr, "bounds moved too little were not reported\n");
      ok = false;
   }
   if (!run(fui(32.0f), &c) || !c.entered_far) {
      fprintf(stderr, "bounds moved too far were not reported\n");
      ok = false;
   }

   printf("agx3_rt_gen1_instance_push: %s\n", ok ? "PASS" : "FAIL");
   return ok ? 0 : 1;
}
