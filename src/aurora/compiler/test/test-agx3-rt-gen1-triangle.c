/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the part of the gen1 triangle program that a lane does by itself on the
 * CPU, from its op table: from the loaded leaf, ray and control word to the
 * distance of each of the leaf's two triangles. Compare the distances with
 * ones worked out in double precision, for rays of every main axis, with both
 * face culls, every opacity override, the opacity culls and SkipTriangles.
 *
 * A ray so near an edge or the end of its range that rounding decides is only
 * counted. The ownership rules of a hit exactly on an edge are not in the
 * table (see prepare_policy()), but that such a hit reaches them is checked.
 *
 * The check is checked by giving the program constants that swap the face
 * culls, swap the opacity culls and accept culled triangles. All must be
 * reported.
 */

#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "agx3_rt_gen1_triangle.h"
#include "agx3_rt_gen1_triangle_ops.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define OPS agx3_rt_gen1_triangle_ops

#define NUM_RAYS 50000u

/* Where the program keeps its values, in 16-bit register halves. The ray's
 * main axis comes first, then the two others in the order that keeps the
 * winding. */
static const uint8_t reg_origin[3] = {38, 48, 44};
static const uint8_t reg_dir[3] = {40, 50, 46};
static const uint8_t reg_vertex[3] = {0, 10, 18}; /* v0, v1, v2, v3 */
#define REG_CONTROL  26
#define REG_T_MIN    28
#define REG_T_MAX    34
#define REG_RAY_BITS 36
#define REG_LEAF     64
#define REG_NEAREST  70
#define REG_OPAQUE   75
static const uint8_t reg_distance[2] = {68, 50};

/* Dwords of the constants */
#define CONST_CULL_A      5
#define CONST_NO_HIT      9
#define CONST_CULL_B      11
#define CONST_SKIP_QUEUED 20
#define CONST_SKIP_OPAQUE 21

#define RAY_CULL_POSITIVE (1u << 18) /* normal along the ray */
#define RAY_CULL_NEGATIVE (1u << 19)

#define LEAF_OPAQUE     8
#define LEAF_NOT_OPAQUE 16

#define CONTROL_FORCE_OPAQUE    0x4800u
#define CONTROL_FORCE_NO_OPAQUE 0x9000u
#define CONTROL_CULL_OPAQUE     (1u << 17)
#define CONTROL_CULL_NO_OPAQUE  (1u << 18)
#define CONTROL_SKIP_TRIANGLES  (1u << 30)

struct machine {
   uint16_t half[256];
   uint32_t constants[23];
   uint32_t random;
   bool predicate;
   unsigned exact; /* one bit per triangle whose exact edge test ran */
};

struct scene {
   float origin[3], dir[3], vertex[4][3], t_min, t_max;
   uint32_t control, leaf, ray_bits;
   bool grid; /* small whole numbers, which the program does not round */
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
 * 8, size at 9, absolute value at 13, negate at 14. Uniform u(4 + n) is half n
 * of the constants. */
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
      if (u < 4 || (u - 4) / 2 >= ARRAY_SIZE(m->constants) ||
          (size == 2 && u % 2))
         return false;
      *value = m->constants[(u - 4) / 2];
      if (size == 1)
         *value = u % 2 ? *value >> 16 : *value & 0xffff;
      return size == 1 || size == 2;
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
   if (field(op, block + 9) != 2 || !read_bits(m, op, block, &bits))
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

static uint32_t
read_reg32(const struct machine *m, unsigned r)
{
   return m->half[r] | (uint32_t)m->half[r + 1] << 16;
}

/* fsel and isel write a predicate, a register at 17 or one at 3. */
static bool
write_select(struct machine *m, const struct agx3_rt_gen1_native_op *op,
             uint32_t value)
{
   switch (field(op, 0)) {
   case 0:
      write_reg(m, field(op, 3), field(op, 11), value);
      return true;
   case 1:
      write_reg(m, field(op, 17), field(op, 25), value);
      return true;
   case 2:
      m->predicate = value != 0;
      return field(op, 32) == 0;
   default:
      return false;
   }
}

static bool
step(struct machine *m, const struct agx3_rt_gen1_native_op *op)
{
   float a, b, c;
   uint32_t x, y, if_true, if_false;
   bool pass;

   switch (op->name) {
   case AGX3_MN_f32rcp: {
      if (!read_float(m, op, 17, &a))
         return false;
      /* The hardware may be off by one in the last place where it rounds. */
      uint32_t bits = fui(1.0f / a);
      if (isfinite(uif(bits)) && uif(bits) != 0.0f &&
          fmaf(a, uif(bits), -1.0f) != 0.0f)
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
   case AGX3_MN_bit_and:
   case AGX3_MN_bit_or:
   case AGX3_MN_bit_xor:
      if (!read_bits(m, op, 15, &x) || !read_bits(m, op, 29, &y))
         return false;
      write_reg(m, field(op, 2), field(op, 10),
                op->name == AGX3_MN_bit_and  ? x & y
                : op->name == AGX3_MN_bit_or ? x | y
                                             : x ^ y);
      return true;
   case AGX3_MN_fsel:
      if (!read_float(m, op, 34, &a) || !read_float(m, op, 51, &b) ||
          !read_bits(m, op, 68, &if_true) || !read_bits(m, op, 85, &if_false))
         return false;
      switch (field(op, 110)) {
      case 0:
         pass = a == b;
         break;
      case 1:
         pass = a < b;
         break;
      case 2:
         pass = a > b;
         break;
      case 3:
         pass = a < b || isnan(b);
         break;
      default:
         return false;
      }
      return write_select(m, op, pass ? if_true : if_false);
   case AGX3_MN_isel:
      if (!read_bits(m, op, 34, &x) || !read_bits(m, op, 49, &y) ||
          !read_bits(m, op, 64, &if_true) || !read_bits(m, op, 81, &if_false))
         return false;
      switch (field(op, 106)) {
      case 0:
      case 4:
         pass = x == y;
         break;
      case 3:
         pass = (x & y) != 0;
         break;
      default:
         return false;
      }
      return write_select(m, op, pass ? if_true : if_false);
   case AGX3_MN_cndst:
   case AGX3_MN_cndend:
   case AGX3_MN_lddev:
   case AGX3_MN_ldscs:
      /* One lane: the branch after a cndst does its work. The loads among
       * these ops fill registers that later ones use. */
      return true;
   default:
      return false;
   }
}

/* The lane works by itself from the first reciprocal, after the loads, up to
 * the first integer compare, which starts the split by opacity. */
static bool
find_lane_part(unsigned *first, unsigned *end)
{
   *first = 0;
   while (*first < ARRAY_SIZE(OPS) && OPS[*first].name != AGX3_MN_f32rcp)
      ++*first;
   *end = *first;
   while (*end < ARRAY_SIZE(OPS) && OPS[*end].name != AGX3_MN_icmp)
      ++*end;
   return *end < ARRAY_SIZE(OPS);
}

static unsigned
main_axis(const float dir[3])
{
   unsigned k = 0;
   for (unsigned i = 1; i < 3; ++i) {
      if (fabsf(dir[i]) > fabsf(dir[k]))
         k = i;
   }
   return k;
}

static struct scene
make_scene(uint32_t *random)
{
   struct scene s = {.grid = next_random(random) % 4 == 0};
   const double size = s.grid ? 1 : pow(10, uniform(random, -2, 1));
   const double t = s.grid ? (int)(next_random(random) % 5)
                           : pow(10, uniform(random, -1, 2));
   double side[3][3];

   do {
      for (unsigned i = 0; i < 3; ++i) {
         s.dir[i] = s.grid ? (int)(next_random(random) % 3) - 1
                           : uniform(random, -1, 1);
         s.origin[i] = s.grid ? (int)(next_random(random) % 7) - 3
                              : uniform(random, -10, 10);
         for (unsigned j = 0; j < 3; ++j) {
            side[j][i] = s.grid ? (int)(next_random(random) % 5) - 2
                                : uniform(random, -1, 1) * size;
         }
      }
   } while (!s.dir[main_axis(s.dir)]);

   /* v3 continues the plane of the others, or leaves it. */
   const double bend = next_random(random) % 2;
   const double u = s.grid ? 0 : uniform(random, -0.3, 1.3);
   const double v = s.grid ? 0 : uniform(random, -0.3, 1.3);
   for (unsigned i = 0; i < 3; ++i) {
      const double corner = s.origin[i] + s.dir[i] * t - side[0][i] * u -
                            side[1][i] * v;
      s.vertex[0][i] = corner;
      s.vertex[1][i] = corner + side[0][i];
      s.vertex[2][i] = corner + side[1][i];
      s.vertex[3][i] = corner + side[0][i] + side[1][i] + side[2][i] * bend;
   }

   static const uint32_t force[] = {0, 0, CONTROL_FORCE_OPAQUE,
                                    CONTROL_FORCE_NO_OPAQUE};
   static const uint32_t cull[] = {0, 0, 0, 0, CONTROL_CULL_OPAQUE,
                                   CONTROL_CULL_NO_OPAQUE,
                                   CONTROL_SKIP_TRIANGLES};
   static const uint32_t face[] = {0, 0, RAY_CULL_POSITIVE, RAY_CULL_NEGATIVE};
   s.control = 0x0142 | force[next_random(random) % ARRAY_SIZE(force)] |
               cull[next_random(random) % ARRAY_SIZE(cull)];
   s.ray_bits = face[next_random(random) % ARRAY_SIZE(face)];
   s.leaf = (next_random(random) % 2 ? LEAF_OPAQUE : LEAF_NOT_OPAQUE) |
            next_random(random) << 8;
   s.t_min = next_random(random) % 2 ? 0 : t * uniform(random, 0, 1.5);
   s.t_max = next_random(random) % 2 ? INFINITY : t * uniform(random, 0.5, 2);
   return s;
}

enum verdict {
   VERDICT_MISS,
   VERDICT_HIT,
   VERDICT_NEAR, /* rounding decides */
   VERDICT_TIE,  /* the ray crosses an edge or a vertex exactly */
};

/* What the ray does with one triangle, before its range ends at t_max. */
static enum verdict
reference(const struct scene *s, const unsigned axis[3], const float *a,
          const float *b, const float *c, double *distance, double *error)
{
   const float *vertex[3] = {a, b, c};
   double x[3], y[3], z[3], extent = 0, depth = 0;
   for (unsigned i = 0; i < 3; ++i) {
      double p[3];
      for (unsigned j = 0; j < 3; ++j)
         p[j] = (double)vertex[i][axis[j]] - s->origin[axis[j]];
      z[i] = p[0] / s->dir[axis[0]];
      x[i] = p[1] - s->dir[axis[1]] * z[i];
      y[i] = p[2] - s->dir[axis[2]] * z[i];
      depth = MAX2(depth, fabs(z[i]));
      extent = MAX2(extent, MAX2(fabs(p[0]), MAX2(fabs(p[1]), fabs(p[2]))));
   }

   double edge[3], area = 0;
   unsigned negative = 0, positive = 0, zero = 0, near = 0;
   /* An edge function is a difference of products of two lengths. */
   const double length_error = 8 * 0x1p-24 * extent;
   for (unsigned i = 0; i < 3; ++i) {
      const unsigned j = (i + 1) % 3, k = (i + 2) % 3;
      edge[i] = x[j] * y[k] - x[k] * y[j];
      area += edge[i];
      const double bound =
         length_error * (fabs(x[j]) + fabs(y[k]) + fabs(x[k]) + fabs(y[j]) +
                         4 * length_error);
      negative += edge[i] < 0;
      positive += edge[i] > 0;
      zero += edge[i] == 0;
      near += fabs(edge[i]) <= bound;
      *error = i ? MAX2(*error, bound) : bound;
   }
   if (s->grid && fabsf(s->dir[axis[0]]) == 1 && zero)
      return negative && positive ? VERDICT_MISS : VERDICT_TIE;
   if (near)
      return VERDICT_NEAR;
   if (negative && positive)
      return VERDICT_MISS;

   *distance = (edge[0] * z[0] + edge[1] * z[1] + edge[2] * z[2]) / area;
   *error = depth * (32 * 0x1p-24 + 8 * *error / fabs(area));
   /* Seen along the ray, the axes keep the winding. */
   const uint32_t face = area > 0 ? RAY_CULL_POSITIVE : RAY_CULL_NEGATIVE;
   if (s->ray_bits & face)
      return VERDICT_MISS;
   if (fabs(*distance - s->t_min) <= *error ||
       fabs(*distance - s->t_max) <= *error)
      return VERDICT_NEAR;
   return *distance > s->t_min ? VERDICT_HIT : VERDICT_MISS;
}

struct counts {
   unsigned hit, miss, near, tie;
   unsigned lost, extra, wrong_distance, wrong_nearest, wrong_opacity;
   unsigned tie_missed;
};

static bool
run(const uint32_t *constants, struct counts *counts)
{
   unsigned first, end;
   struct machine m = {.random = 0x2545f491};
   uint32_t random = 0x9e3779b9;

   *counts = (struct counts){0};
   if (!find_lane_part(&first, &end))
      return false;
   memcpy(m.constants, constants, sizeof(m.constants));

   for (unsigned n = 0; n < NUM_RAYS; ++n) {
      const struct scene s = make_scene(&random);
      const unsigned k = main_axis(s.dir);
      const bool flip = s.dir[k] < 0;
      const unsigned axis[3] = {k, (k + (flip ? 2 : 1)) % 3,
                                (k + (flip ? 1 : 2)) % 3};

      memset(m.half, 0, sizeof(m.half));
      m.exact = 0;
      for (unsigned i = 0; i < 3; ++i) {
         write_reg(&m, reg_origin[i], 2, fui(s.origin[axis[i]]));
         write_reg(&m, reg_dir[i], 2, fui(s.dir[axis[i]]));
         for (unsigned v = 0; v < 4; ++v)
            write_reg(&m, reg_vertex[i] + 2 * v, 2, fui(s.vertex[v][axis[i]]));
      }
      write_reg(&m, REG_CONTROL, 2, s.control);
      write_reg(&m, REG_T_MIN, 2, fui(s.t_min));
      write_reg(&m, REG_T_MAX, 2, fui(s.t_max));
      write_reg(&m, REG_RAY_BITS, 2,
                s.ray_bits | axis[0] | axis[1] << 20 | axis[2] << 22);
      write_reg(&m, REG_LEAF, 2, s.leaf);

      unsigned branches = 0;
      for (unsigned i = first; i < end; ++i) {
         if (OPS[i].name == AGX3_MN_bn) {
            m.exact |= m.predicate << branches++;
            if (!m.predicate)
               i = OPS[i].target - 1;
            continue;
         }
         if (!step(&m, &OPS[i])) {
            fprintf(stderr, "op %u: this test does not know it\n", i);
            return false;
         }
      }
      if (branches != 2) {
         fprintf(stderr, "%u branches, not one per triangle\n", branches);
         return false;
      }

      const uint32_t force =
         s.control & (CONTROL_FORCE_OPAQUE | CONTROL_FORCE_NO_OPAQUE);
      const bool opaque = force ? force == CONTROL_FORCE_OPAQUE
                                : (s.leaf & 0x1f) == LEAF_OPAQUE;
      const bool culled =
         s.control & (CONTROL_SKIP_TRIANGLES |
                      (opaque ? CONTROL_CULL_OPAQUE : CONTROL_CULL_NO_OPAQUE));
      counts->wrong_opacity += (m.half[REG_OPAQUE] != 0) != opaque;

      double nearest = INFINITY, nearest_error = 0;
      bool decided = true;
      for (unsigned t = 0; t < 2; ++t) {
         /* A is (v0, v1, v2) and B is (v2, v1, v3). */
         double distance = INFINITY, error = 0;
         const enum verdict verdict =
            reference(&s, axis, s.vertex[t ? 2 : 0], s.vertex[1],
                      s.vertex[t ? 3 : 2], &distance, &error);
         const float got = uif(read_reg32(&m, reg_distance[t]));

         switch (verdict) {
         case VERDICT_TIE:
            counts->tie++;
            counts->tie_missed += !(m.exact & BITFIELD_BIT(t));
            decided = false;
            break;
         case VERDICT_NEAR:
            counts->near++;
            decided = false;
            break;
         case VERDICT_MISS:
            counts->miss++;
            counts->extra += got != INFINITY;
            break;
         case VERDICT_HIT:
            counts->hit++;
            if (got == INFINITY)
               counts->lost++;
            else
               counts->wrong_distance += !(fabs(got - distance) <= error);
            if (distance < nearest) {
               nearest = distance;
               nearest_error = error;
            }
            break;
         }
      }
      if (decided) {
         const float got = uif(read_reg32(&m, REG_NEAREST));
         if (culled || !(nearest < s.t_max))
            counts->wrong_nearest += got != INFINITY;
         else
            counts->wrong_nearest += !(fabs(got - nearest) <= nearest_error);
      }
   }
   return true;
}

static bool
good(const struct counts *c)
{
   return !c->lost && !c->extra && !c->wrong_distance && !c->wrong_nearest &&
          !c->wrong_opacity && !c->tie_missed;
}

int
main(void)
{
   const uint8_t *data;
   size_t length;
   uint32_t constants[23], broken[23];
   struct counts c;
   bool ok = true;

   agx3_rt_gen1_triangle_constants(&data, &length);
   if (length != sizeof(constants)) {
      fprintf(stderr, "%zu bytes of constants\n", length);
      return 1;
   }
   memcpy(constants, data, length);

   if (!run(constants, &c)) {
      fprintf(stderr, "the triangle test did not run\n");
      return 1;
   }
   printf("%u triangles: %u hit, %u missed, %u too near to tell, %u hit on an "
          "edge\n",
          2 * NUM_RAYS, c.hit, c.miss, c.near, c.tie);
   if (!good(&c) || c.hit < NUM_RAYS / 10 || c.miss < NUM_RAYS / 10 ||
       c.tie < NUM_RAYS / 100) {
      fprintf(stderr,
              "%u hits lost, %u misses hit, %u wrong distances, %u wrong "
              "nearest distances, %u wrong opacities, %u hits on an edge "
              "without the exact test\n",
              c.lost, c.extra, c.wrong_distance, c.wrong_nearest,
              c.wrong_opacity, c.tie_missed);
      ok = false;
   }

   memcpy(broken, constants, length);
   SWAP(broken[CONST_CULL_A], broken[CONST_CULL_B]);
   if (!run(broken, &c) || !c.lost || !c.extra) {
      fprintf(stderr, "swapped face culls were not reported\n");
      ok = false;
   }
   memcpy(broken, constants, length);
   SWAP(broken[CONST_SKIP_QUEUED], broken[CONST_SKIP_OPAQUE]);
   if (!run(broken, &c) || !c.wrong_nearest) {
      fprintf(stderr, "swapped opacity culls were not reported\n");
      ok = false;
   }
   memcpy(broken, constants, length);
   broken[CONST_NO_HIT] = fui(1.0f);
   if (!run(broken, &c) || !c.extra) {
      fprintf(stderr, "a culled triangle at distance 1 was not reported\n");
      ok = false;
   }

   printf("agx3_rt_gen1_triangle: %s\n", ok ? "PASS" : "FAIL");
   return ok ? 0 : 1;
}
