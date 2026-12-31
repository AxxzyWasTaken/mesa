/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Runs whole ray tracing kernels on the CPU, with a made-up scene, and compares
 * them to the same pipeline written in C.  Only the back end is replaced. */
#include "hk_bvh.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_nir_ray_tracing.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_shader.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_constant_expressions.h"
#include "spirv/spirv.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_instance.h"
#include "vk_nir.h"
#include "vk_pipeline_layout.h"
#include "vk_shader_module.h"

#include <math.h>
#include <stdalign.h>
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static struct hk_instance instance;
static struct hk_device dev;
static struct hk_physical_device pdev;
static struct vk_pipeline_layout *layout;

/* ------------------------------------------------------------------------ */
/* The pipeline, in NIR and in C                                             */
/* ------------------------------------------------------------------------ */

static struct {
   /* Length of the closest-hit shaders and of the loop in raygen. */
   unsigned callee_length, raygen_length;
   /* Every trace uses the same payload variable. */
   bool one_payload;
   /* Some callees see a larger payload, with a 64-bit member. */
   bool wide;
   /* There is a group with an intersection shader. */
   bool boxes;
   /* Intersection and any-hit shaders keep an array in scratch and use all of
    * the hit attributes.  Every intersection shader reports this many hits. */
   bool locals;
   unsigned reports;
   /* The ray flags make boxes opaque: no any-hit shader runs for them. */
   bool opaque_boxes;
   /* Raygen casts no ray but the one at a box. */
   bool one_ray;
   /* Rays meet a BVH in memory, which shader code walks. */
   bool software;
   /* Deep pipelines run as continuations. */
   unsigned depth;
   /* Which stages the two groups for boxes have in common. */
   unsigned sharing;
   /* The hit groups come from a pipeline library. */
   bool library;
   /* Raygen casts no ray, but runs callable shaders that call each other. */
   bool callables;
   /* Deep recursive callable stack-sizing modes (1: split multi-call spill,
    * 2: unaligned leaf larger than caller, 3: null-record push at depth 31). */
   unsigned deep_callables;
   /* The record that the innermost of them calls is all zero. */
   bool null_record;
   /* Narrow shared-site payload copy + pure-triangle SSA barycentrics test. */
   bool narrow_shared;
   /* Pure-triangle recursive continuation barycentrics spill/restore test. */
   bool recursive_bary;
} test;

struct payload {
   uint32_t x, y;
   uint64_t extra;
};

/* Records of the hit shader binding table. */
enum { TRIANGLES, NO_ANY_HIT, BOXES, MORE_BOXES };

/* The two groups for boxes.  The intersection shaders are alike, and so are the
 * first and the third any-hit shader. */
static const struct {
   const char *name;
   uint8_t box[2];
   int8_t any_hit[2]; /* or -1 */
   /* How many functions the intersection shaders need.  One is enough if its
    * reports call the same any-hit shader for both groups. */
   unsigned functions;
} sharings[] = {
   {"nothing", {0, 1}, {0, -1}, 2},
   {"box, only the first has an any-hit shader", {0, 0}, {0, -1}, 2},
   {"box, only the second has an any-hit shader", {0, 0}, {-1, 0}, 2},
   {"box, two any-hit shaders", {0, 0}, {0, 1}, 2},
   {"box, two any-hit shaders in reverse", {0, 0}, {1, 0}, 2},
   {"box and any-hit shader", {0, 0}, {0, 0}, 1},
   {"box, two any-hit shaders that are alike", {0, 0}, {0, 2}, 1},
   {"box, no any-hit shader", {0, 0}, {-1, -1}, 1},
};

static uint32_t result;

/* What an intersection shader finds in its array after each of its reports. */
#define MAX_REPORTS 2
static uint32_t found[MAX_REPORTS], expected_found[MAX_REPORTS];

/* An instance of one box. */
static struct {
   alignas(64) struct hk_bvh_header header;
   struct hk_bvh_box_node root;
   struct hk_bvh_instance_node instance;
} tlas;
static struct {
   alignas(64) struct hk_bvh_header header;
   struct hk_bvh_box_node root;
   struct hk_bvh_aabb_node box;
} blas;

static uint32_t
mix(uint32_t h)
{
   h ^= h >> 15;
   h *= 0x2c1b3c6du;
   h ^= h >> 12;
   return h;
}

/* What a ray meets depends on its origin. Bit 0: anything at all. Bit 1: a
 * second candidate, unless it is a box. */
static uint32_t
scene(uint32_t origin)
{
   return mix(origin + 77);
}

static uint32_t
primitive(uint32_t h, unsigned candidate)
{
   return mix(h + candidate) >> 8;
}

static uint32_t
long_code(uint32_t x, uint32_t y, uint32_t seed, unsigned length)
{
   for (unsigned i = 0; i < length; ++i)
      x = (x * (seed + 2 * i + 1)) ^ (y + i);
   return x;
}

/* Both arrays start right after the hit attributes, at the same offset in their
 * frames.  The size of neither is a multiple of 16 bytes. */
#define LOCALS 5
#define BOX_SEED 0x51e40000u
#define ANY_HIT_SEED 0xdead0000u
#define ATTRIBUTES (HK_RAY_HIT_ATTRIBS_SIZE / 4)

static void
fill_locals(uint32_t *array, uint32_t seed, uint32_t prim)
{
   for (unsigned i = 0; i < LOCALS; ++i)
      array[i] = seed + i;
   array[prim >> 4 & 3] = prim * 7;
}

static uint32_t
sum_locals(const uint32_t *array, uint32_t prim)
{
   uint32_t sum = array[LOCALS - 1];
   for (unsigned i = 0; i < 4; ++i)
      sum += array[(prim + i) & 3] * (2 * i + 3);
   return sum;
}

static uint32_t
sum_attributes(const uint32_t *attributes)
{
   uint32_t sum = 0;
   for (unsigned i = 0; i < ATTRIBUTES; ++i)
      sum += attributes[i] * (2 * i + 1);
   /* The any-hit shader decides by the low bits, where the weights cancel. */
   return sum ^ sum >> 6;
}

static bool
any_hit(struct payload *p, int which, uint32_t prim, const uint32_t *attributes,
        bool *terminate)
{
   if (which == 1) {
      prim = prim * 5 + 3;
   } else if (test.locals) {
      uint32_t array[LOCALS];
      fill_locals(array, ANY_HIT_SEED, prim);
      if (attributes)
         prim += sum_attributes(attributes);
      prim += sum_locals(array, prim);
   }
   p->y += prim;
   if (prim & 2)
      return false;
   *terminate = prim & 4;
   return true;
}

/* The intersection shader.  Leaves the attributes of the hit it settles on. */
static bool
box(struct payload *p, uint32_t prim, int any, uint32_t *attributes,
    bool *terminate)
{
   if (!(prim & 8))
      return false;

   uint32_t array[LOCALS], sum = 0;
   bool hit = false;
   fill_locals(array, BOX_SEED, prim);
   for (unsigned r = 0; r < test.reports; ++r) {
      uint32_t now[ATTRIBUTES];
      for (unsigned i = 0; i < ATTRIBUTES; ++i)
         now[i] = (prim * 3 + sum) ^ i << 8 * r;
      if (any < 0 || any_hit(p, any, prim, now, terminate)) {
         hit = true;
         memcpy(attributes, now, sizeof(now));
      }
      if (*terminate)
         break;
      if (test.locals)
         expected_found[r] = sum = sum_locals(array, prim);
   }
   return hit;
}

static void
place_box(uint32_t h)
{
   const float nan = NAN;
   const struct hk_bvh_box_node root = {
      .bounds = {{{-1, -1, 1}, {1, 1, 2}}, {{nan, nan, nan}, {nan, nan, nan}}},
      .children = {HK_BVH_INVALID_NODE, HK_BVH_INVALID_NODE},
   };
   const mat3x4 identity = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}};

   tlas.root = blas.root = root;
   if (h & 1) {
      tlas.root.children[0] =
         ((uintptr_t)&tlas.instance - (uintptr_t)&tlas) | hk_bvh_node_instance;
      blas.root.children[0] =
         ((uintptr_t)&blas.box - (uintptr_t)&blas) | hk_bvh_node_aabb;
   }
   tlas.instance = (struct hk_bvh_instance_node){
      .bvh_ptr = (uintptr_t)&blas,
      .custom_instance_and_mask = 0xff000000,
      .sbt_offset_and_flags = HK_INSTANCE_NO_FORCE_NOT_OPAQUE,
      .wto_matrix = identity, .otw_matrix = identity,
   };
   blas.box = (struct hk_bvh_aabb_node){
      .bounds = root.bounds[0], .primitive_id = primitive(h, 0),
   };
}

static void
trace(struct payload *p, uint32_t flags, uint32_t sbt, uint32_t miss,
      uint32_t origin)
{
   const uint32_t h = scene(origin);
   const bool opaque = flags & SpvRayFlagsOpaqueKHRMask;
   const bool boxes = sbt >= BOXES;
   const int any = opaque             ? -1
                   : boxes            ? sharings[test.sharing].any_hit[sbt - BOXES]
                   : sbt == TRIANGLES ? 0
                                      : -1;
   bool hit = false, terminate = false;
   uint32_t prim = 0, attributes[ATTRIBUTES];

   if (h & 1) {
      const unsigned count = boxes || opaque ? 1 : 1 + (h >> 1 & 1);
      for (unsigned i = 0; i < count && !terminate; ++i) {
         const uint32_t candidate = primitive(h, i);
         if (boxes ? box(p, candidate, any, attributes, &terminate)
                   : any < 0 || any_hit(p, any, candidate, NULL, &terminate)) {
            hit = true;
            prim = candidate;
         }
      }
   }

   if (!hit) {
      p->x = (p->x ^ (miss ? 0x5555 : 0x1234)) + p->y;
      if (test.wide && miss)
         p->extra = p->extra * 3 + p->x;
   } else if (!(flags & SpvRayFlagsSkipClosestHitShaderKHRMask)) {
      if (boxes)
         p->x += test.locals ? sum_attributes(attributes) : attributes[0];
      p->x = long_code(p->x + p->y, prim, 0x1235 + 0x1000 * MIN2(sbt, BOXES),
                       test.callee_length);
      if (test.wide && sbt != TRIANGLES)
         p->extra ^= (uint64_t)p->x << 32 | prim;
   }
}

static struct payload
payload(uint32_t x, uint32_t y)
{
   return (struct payload){x, y, x * UINT64_C(0x100000001) + y};
}

static uint32_t
use(uint32_t acc, unsigned factor, const struct payload *p, bool wide)
{
   const uint32_t extra = wide ? p->extra ^ p->extra >> 32 : 0;
   return acc * factor + (p->x ^ p->y ^ extra);
}

static uint32_t
run_reference(uint32_t launch)
{
   const bool wide_p = test.wide && test.one_payload;
   const uint32_t box_flags = test.opaque_boxes ? SpvRayFlagsOpaqueKHRMask : 0;
   uint32_t acc = launch * 7 + 1;
   struct payload p, q;
   if (test.one_ray) {
      if (test.software)
         place_box(scene(acc + 5));
      q = payload(acc, 6);
      trace(&q, box_flags, BOXES + (acc >> 1 & 1), 1, acc + 5);
      return use(acc, 39, &q, test.wide);
   }
   for (unsigned i = 0; i < 3; ++i) {
      acc = long_code(acc, i, 0x777, test.raygen_length);
      p = payload(acc, i);
      trace(&p, 0, TRIANGLES, 0, acc);
      acc = use(acc, 31, &p, wide_p);
   }
   if (acc & 1) {
      q = payload(acc, 5);
      trace(&q, SpvRayFlagsSkipClosestHitShaderKHRMask, TRIANGLES, 1, acc ^ 9);
      acc = use(acc, 33, &q, test.wide);
   }
   q = payload(acc, test.one_payload ? 0 : p.y);
   trace(&q, 0, NO_ANY_HIT, 1, acc + 3);
   acc = use(acc, 35, &q, test.wide);
   if (test.boxes) {
      q = payload(acc, 6);
      trace(&q, box_flags, BOXES + (acc >> 1 & 1), 1, acc + 5);
      acc = use(acc, 39, &q, test.wide);
   }
   p = payload(acc, q.y);
   trace(&p, SpvRayFlagsOpaqueKHRMask, TRIANGLES, 0, acc + 4);
   return use(acc, 37, &p, wide_p);
}

/* Each callable shader but the last calls the one in the next record, and needs
 * what it had before that call afterwards. */
#define CALLABLES 3

static uint32_t
callable(uint32_t x, unsigned record)
{
   if (record == CALLABLES - 1)
      return test.null_record ? x : x * 9 + 2;
   const uint32_t y = callable(x * 5 + record + 1, record + 1);
   return (x ^ y * 3) + 0x100 * (record + 1);
}

static uint32_t
run_callables_reference(uint32_t launch)
{
   uint32_t acc = launch * 7 + 1;
   for (unsigned i = 0; i < CALLABLES; ++i)
      acc = acc * 31 + callable(acc, i);
   return acc;
}

#define DEEP_CALLABLE_SPILLS 12
#define DEEP_LEAF_LOCALS 9

static uint32_t
deep_leaf_reference(uint32_t val, unsigned locals_count)
{
   uint32_t arr[DEEP_LEAF_LOCALS];
   for (unsigned i = 0; i < locals_count; ++i)
      arr[i] = ANY_HIT_SEED + i;
   arr[(val >> 4) & 3] = val * 7;
   uint32_t sum = arr[locals_count - 1];
   for (unsigned i = 0; i < 4; ++i)
      sum += arr[(val + i) & 3] * (2 * i + 3);
   return val ^ sum;
}

static uint32_t
deep_callable_reference(unsigned depth, uint32_t val)
{
   if (test.deep_callables == 1) {
      if (depth < 29) {
         uint32_t spilled[DEEP_CALLABLE_SPILLS];
         for (unsigned k = 0; k < DEEP_CALLABLE_SPILLS; ++k)
            spilled[k] = val * (2 * k + 3) + (depth ^ (k * 17));
         uint32_t sub = deep_callable_reference(depth + 1, val * 5 + depth + 1);
         uint32_t acc = sub;
         for (unsigned k = 0; k < DEEP_CALLABLE_SPILLS; ++k)
            acc = (acc * 13 + spilled[k]) ^ (k + 1);
         return deep_leaf_reference(acc, LOCALS);
      }
      return deep_leaf_reference(val, LOCALS);
   }
   if (test.deep_callables == 2) {
      if (depth < 30)
         return deep_callable_reference(depth + 1, val * 5 + depth + 1) ^ (depth + 1);
      return deep_leaf_reference(val, DEEP_LEAF_LOCALS);
   }
   /* mode 3: depth 0..29 recurse into record 0; depth 30 (31st callable frame)
    * calls all-zero record 1, leaving payload untouched. */
   if (depth < 30)
      return deep_callable_reference(depth + 1, val * 5 + depth + 1) + 0x100;
   return val + 7;
}

static uint32_t
run_deep_callables_reference(uint32_t launch)
{
   uint32_t acc = launch * 7 + 1;
   uint32_t rg[LOCALS];
   fill_locals(rg, BOX_SEED, acc);
   uint32_t out = deep_callable_reference(0, acc);
   return out ^ sum_locals(rg, acc);
}

static const struct glsl_type *
payload_type(bool wide)
{
   return wide ? glsl_vector_type(GLSL_TYPE_UINT64, 2)
               : glsl_vector_type(GLSL_TYPE_UINT, 2);
}

static void
store_payload(nir_builder *b, nir_variable *var, bool wide, nir_def *x,
              nir_def *y, nir_def *extra)
{
   if (wide)
      nir_store_var(b, var, nir_vec2(b, nir_pack_64_2x32_split(b, x, y), extra), 3);
   else
      nir_store_var(b, var, nir_vec2(b, x, y), 3);
}

static struct payload_defs { nir_def *x, *y, *extra; }
load_payload(nir_builder *b, nir_variable *var, bool wide)
{
   nir_def *v = nir_load_var(b, var);
   nir_def *first = nir_channel(b, v, 0);
   if (!wide)
      return (struct payload_defs){first, nir_channel(b, v, 1), NULL};
   return (struct payload_defs){nir_unpack_64_2x32_split_x(b, first),
                                nir_unpack_64_2x32_split_y(b, first),
                                nir_channel(b, v, 1)};
}

static nir_def *
emit_long_code(nir_builder *b, nir_def *x, nir_def *y, uint32_t seed,
               unsigned length)
{
   for (unsigned i = 0; i < length; ++i) {
      x = nir_ixor(b, nir_imul_imm(b, x, seed + 2 * i + 1),
                   nir_iadd_imm(b, y, i));
   }
   return x;
}

/* Fill a payload, trace, and mix what comes back into acc. */
static nir_def *
emit_trace(nir_builder *b, nir_variable *var, bool wide, nir_def *acc,
           nir_def *y, unsigned factor, uint32_t flags, uint32_t sbt,
           uint32_t miss, nir_def *origin)
{
   nir_def *extra = nir_iadd(b,
      nir_imul_imm(b, nir_u2u64(b, acc), UINT64_C(0x100000001)), nir_u2u64(b, y));
   store_payload(b, var, wide, acc, y, extra);

   /* The two groups for boxes take turns. */
   nir_def *record = nir_imm_int(b, sbt);
   if (sbt == BOXES)
      record = nir_iadd(b, record, nir_ubitfield_extract_imm(b, acc, 1, 1));

   nir_def *zero = nir_imm_float(b, 0.0f);
   if (test.software)
      origin = zero;
   nir_trace_ray(b, nir_imm_int64(b, test.software ? (uintptr_t)&tlas
                                                   : 0x100000000ull),
                 nir_imm_int(b, flags),
                 nir_imm_int(b, sbt == BOXES ? 0x7f : 0xff), record,
                 nir_imm_int(b, 0), nir_imm_int(b, miss),
                 nir_vec3(b, origin, zero, zero), nir_imm_float(b, 0.001f),
                 nir_imm_vec3(b, 0.f, 0.f, 1.f), nir_imm_float(b, 100.f),
                 &nir_build_deref_var(b, var)->def);

   struct payload_defs p = load_payload(b, var, wide);
   nir_def *v = nir_ixor(b, p.x, p.y);
   if (wide) {
      v = nir_ixor(b, v, nir_ixor(b, nir_unpack_64_2x32_split_x(b, p.extra),
                                  nir_unpack_64_2x32_split_y(b, p.extra)));
   }
   return nir_iadd(b, nir_imul_imm(b, acc, factor), v);
}

static void
emit_raygen(nir_builder *b)
{
   const bool wide = test.wide, wide_p = test.wide && test.one_payload;
   nir_variable *p = nir_variable_create(b->shader, nir_var_shader_call_data_out,
                                         payload_type(wide_p), "p");
   nir_variable *q = test.one_payload ? p :
      nir_variable_create(b->shader, nir_var_shader_call_data_out,
                          payload_type(wide), "q");
   nir_variable *acc = nir_local_variable_create(b->impl, glsl_uint_type(), "acc");
   nir_variable *i = nir_local_variable_create(b->impl, glsl_uint_type(), "i");

   nir_store_var(b, acc,
      nir_iadd_imm(b, nir_imul_imm(
         b, nir_channel(b, nir_load_ray_launch_id(b), 0), 7), 1), 1);
   const uint32_t box_flags = test.opaque_boxes ? SpvRayFlagsOpaqueKHRMask : 0;
   if (test.one_ray) {
      nir_def *a = nir_load_var(b, acc);
      a = emit_trace(b, q, wide, a, nir_imm_int(b, 6), 39, box_flags, BOXES, 1,
                     nir_iadd_imm(b, a, 5));
      nir_store_global(b, a, nir_imm_int64(b, (uintptr_t)&result), .align_mul = 4);
      return;
   }

   nir_store_var(b, i, nir_imm_int(b, 0), 1);
   nir_push_loop(b);
   {
      nir_def *n = nir_load_var(b, i);
      nir_break_if(b, nir_uge_imm(b, n, 3));
      nir_def *a = emit_long_code(b, nir_load_var(b, acc), n, 0x777,
                                  test.raygen_length);
      nir_store_var(b, acc, emit_trace(b, p, wide_p, a, n, 31, 0, TRIANGLES, 0, a), 1);
      nir_store_var(b, i, nir_iadd_imm(b, nir_load_var(b, i), 1), 1);
   }
   nir_pop_loop(b, NULL);

   nir_def *a = nir_load_var(b, acc);
   nir_push_if(b, nir_test_mask(b, a, 1));
   {
      nir_store_var(b, acc,
         emit_trace(b, q, wide, a, nir_imm_int(b, 5), 33,
                    SpvRayFlagsSkipClosestHitShaderKHRMask, TRIANGLES, 1,
                    nir_ixor(b, a, nir_imm_int(b, 9))), 1);
   }
   nir_pop_if(b, NULL);

   /* p outlives the trace that q belongs to. */
   a = nir_load_var(b, acc);
   a = emit_trace(b, q, wide, a, test.one_payload ? nir_imm_int(b, 0) :
                                    load_payload(b, p, wide_p).y,
                  35, 0, NO_ANY_HIT, 1, nir_iadd_imm(b, a, 3));
   if (test.boxes) {
      a = emit_trace(b, q, wide, a, nir_imm_int(b, 6), 39, box_flags, BOXES, 1,
                     nir_iadd_imm(b, a, 5));
   }
   a = emit_trace(b, p, wide_p, a, load_payload(b, q, wide).y, 37,
                  SpvRayFlagsOpaqueKHRMask, TRIANGLES, 0, nir_iadd_imm(b, a, 4));
   nir_store_global(b, a, nir_imm_int64(b, (uintptr_t)&result), .align_mul = 4);
}

static nir_variable *
emit_fill_locals(nir_builder *b, uint32_t seed, nir_def *prim)
{
   nir_variable *array = nir_local_variable_create(
      b->impl, glsl_array_type(glsl_uint_type(), LOCALS, 0), "array");
   nir_deref_instr *deref = nir_build_deref_var(b, array);
   for (unsigned i = 0; i < LOCALS; ++i)
      nir_store_deref(b, nir_build_deref_array_imm(b, deref, i),
                      nir_imm_int(b, seed + i), 1);
   nir_store_deref(b,
      nir_build_deref_array(b, deref, nir_ubitfield_extract_imm(b, prim, 4, 2)),
      nir_imul_imm(b, prim, 7), 1);
   return array;
}

static nir_def *
emit_sum_locals(nir_builder *b, nir_variable *array, nir_def *prim)
{
   nir_deref_instr *deref = nir_build_deref_var(b, array);
   nir_def *sum = nir_load_deref(b, nir_build_deref_array_imm(b, deref, LOCALS - 1));
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *index = nir_iand_imm(b, nir_iadd_imm(b, prim, i), 3);
      nir_def *local = nir_load_deref(b, nir_build_deref_array(b, deref, index));
      sum = nir_iadd(b, sum, nir_imul_imm(b, local, 2 * i + 3));
   }
   return sum;
}

static nir_def *
emit_sum_attributes(nir_builder *b, nir_variable *attribute)
{
   nir_deref_instr *deref = nir_build_deref_var(b, attribute);
   nir_def *sum = nir_imm_int(b, 0);
   for (unsigned i = 0; i < ATTRIBUTES; ++i) {
      nir_def *word = nir_load_deref(b, nir_build_deref_array_imm(b, deref, i));
      sum = nir_iadd(b, sum, nir_imul_imm(b, word, 2 * i + 1));
   }
   return nir_ixor(b, sum, nir_ushr_imm(b, sum, 6));
}

static void
emit_reports(nir_builder *b, nir_variable *attribute, nir_def *prim)
{
   nir_variable *array = emit_fill_locals(b, BOX_SEED, prim);
   nir_def *sum = nir_imm_int(b, 0);
   for (unsigned r = 0; r < test.reports; ++r) {
      nir_def *word = nir_iadd(b, nir_imul_imm(b, prim, 3), sum);
      for (unsigned i = 0; i < ATTRIBUTES; ++i) {
         nir_store_deref(b,
            nir_build_deref_array_imm(b, nir_build_deref_var(b, attribute), i),
            nir_ixor(b, word, nir_imm_int(b, i << 8 * r)), 1);
      }
      nir_report_ray_intersection(b, 1, nir_imm_float(b, 1.0f / (r + 1)),
                                  nir_imm_int(b, 3));
      sum = emit_sum_locals(b, array, prim);
      nir_store_global(b, sum, nir_imm_int64(b, (uintptr_t)&found[r]),
                       .align_mul = 4);
   }
}

static void
emit_callee(nir_builder *b, mesa_shader_stage stage, unsigned which)
{
   nir_def *prim = stage == MESA_SHADER_MISS ? NULL : nir_load_primitive_id(b);
   nir_variable *attribute = NULL;
   if (stage == MESA_SHADER_INTERSECTION ||
       (stage == MESA_SHADER_CLOSEST_HIT && which == BOXES) ||
       (stage == MESA_SHADER_ANY_HIT && which == 0 && test.locals)) {
      attribute = nir_variable_create(
         b->shader, nir_var_ray_hit_attrib,
         test.locals ? glsl_array_type(glsl_uint_type(), ATTRIBUTES, 0)
                     : glsl_uint_type(), "attribute");
   }
   if (stage == MESA_SHADER_INTERSECTION) {
      nir_push_if(b, nir_test_mask(b, prim, 8));
      if (test.locals) {
         emit_reports(b, attribute, prim);
      } else {
         nir_store_var(b, attribute, nir_imul_imm(b, prim, 3), 1);
         nir_report_ray_intersection(b, 1, nir_imm_float(b, 1.0f), nir_imm_int(b, 3));
      }
      nir_pop_if(b, NULL);
      return;
   }

   const bool wide = test.wide && stage != MESA_SHADER_ANY_HIT && which;
   nir_variable *in = nir_variable_create(b->shader, nir_var_shader_call_data_in,
                                          payload_type(wide), "in");
   struct payload_defs p = load_payload(b, in, wide);
   nir_def *x = p.x, *y = p.y, *extra = p.extra;

   if (stage == MESA_SHADER_ANY_HIT) {
      if (which == 1) {
         prim = nir_iadd_imm(b, nir_imul_imm(b, prim, 5), 3);
      } else if (test.locals) {
         /* Triangles share this shader and have fewer attributes. */
         nir_variable *array = emit_fill_locals(b, ANY_HIT_SEED, prim);
         nir_push_if(b, nir_ieq_imm(b, nir_load_ray_hit_kind(b), 3));
         nir_def *sum = nir_iadd(b, prim, emit_sum_attributes(b, attribute));
         nir_pop_if(b, NULL);
         prim = nir_if_phi(b, sum, prim);
         prim = nir_iadd(b, prim, emit_sum_locals(b, array, prim));
      }
      store_payload(b, in, false, x, nir_iadd(b, y, prim), NULL);
      nir_push_if(b, nir_test_mask(b, prim, 2));
      nir_ignore_ray_intersection(b);
      nir_jump(b, nir_jump_halt);
      nir_pop_if(b, NULL);
      nir_push_if(b, nir_test_mask(b, prim, 4));
      nir_terminate_ray(b);
      nir_jump(b, nir_jump_halt);
      nir_pop_if(b, NULL);
      return;
   }
   if (stage == MESA_SHADER_MISS) {
      if (test.depth) {
         /* Never runs: only a pipeline whose shaders can recurse is deep. */
         nir_push_if(b, nir_flt_imm(b, nir_load_ray_t_min(b), 0.0));
         emit_trace(b,
                    nir_local_variable_create(b->impl, payload_type(false),
                                              "again"),
                    false, x, y, 1, 0, TRIANGLES, 0, nir_imm_float(b, 0.0f));
         nir_pop_if(b, NULL);
      }
      x = nir_iadd(b, nir_ixor(b, x, nir_imm_int(b, which ? 0x5555 : 0x1234)), y);
      if (wide)
         extra = nir_iadd(b, nir_imul_imm(b, extra, 3), nir_u2u64(b, x));
   } else {
      if (attribute) {
         x = nir_iadd(b, x, test.locals ? emit_sum_attributes(b, attribute)
                                        : nir_load_var(b, attribute));
      }
      x = emit_long_code(b, nir_iadd(b, x, y), prim, 0x1235 + 0x1000 * which,
                         test.callee_length);
      if (wide)
         extra = nir_ixor(b, extra, nir_pack_64_2x32_split(b, prim, x));
   }
   store_payload(b, in, wide, x, y, extra);
}

static nir_def *
emit_callable_call(nir_builder *b, nir_variable *data, nir_def *x,
                   unsigned record)
{
   nir_store_var(b, data, x, 1);
   nir_execute_callable(b, nir_imm_int(b, record),
                        &nir_build_deref_var(b, data)->def);
   return nir_load_var(b, data);
}

static void
emit_callables(nir_builder *b, mesa_shader_stage stage, unsigned which)
{
   nir_variable *out = nir_variable_create(b->shader, nir_var_shader_call_data_out,
                                           glsl_uint_type(), "out");
   if (stage == MESA_SHADER_RAYGEN) {
      nir_def *acc = nir_iadd_imm(b, nir_imul_imm(
         b, nir_channel(b, nir_load_ray_launch_id(b), 0), 7), 1);
      for (unsigned i = 0; i < CALLABLES; ++i) {
         nir_def *y = emit_callable_call(b, out, acc, i);
         acc = nir_iadd(b, nir_imul_imm(b, acc, 31), y);
      }
      nir_store_global(b, acc, nir_imm_int64(b, (uintptr_t)&result),
                       .align_mul = 4);
      return;
   }

   CHECK(stage == MESA_SHADER_CALLABLE);
   nir_variable *in = nir_variable_create(b->shader, nir_var_shader_call_data_in,
                                          glsl_uint_type(), "in");
   nir_def *x = nir_load_var(b, in);
   if (which == CALLABLES - 1) {
      x = nir_iadd_imm(b, nir_imul_imm(b, x, 9), 2);
   } else {
      nir_def *y = emit_callable_call(
         b, out, nir_iadd_imm(b, nir_imul_imm(b, x, 5), which + 1), which + 1);
      x = nir_iadd_imm(b, nir_ixor(b, x, nir_imul_imm(b, y, 3)),
                       0x100 * (which + 1));
   }
   nir_store_var(b, in, x, 1);
}

static nir_def *
emit_deep_callable_call(nir_builder *b, nir_variable *data, nir_def *depth,
                        nir_def *val, unsigned record)
{
   nir_store_var(b, data, nir_vec2(b, depth, val), 3);
   nir_execute_callable(b, nir_imm_int(b, record),
                        &nir_build_deref_var(b, data)->def);
   return nir_channel(b, nir_load_var(b, data), 1);
}

static nir_def *
emit_deep_leaf_locals(nir_builder *b, nir_def *val, unsigned locals_count)
{
   nir_variable *array = nir_local_variable_create(
      b->impl, glsl_array_type(glsl_uint_type(), locals_count, 0), "leaf_arr");
   nir_deref_instr *deref = nir_build_deref_var(b, array);
   for (unsigned i = 0; i < locals_count; ++i)
      nir_store_deref(b, nir_build_deref_array_imm(b, deref, i),
                      nir_imm_int(b, ANY_HIT_SEED + i), 1);
   nir_store_deref(b,
      nir_build_deref_array(b, deref, nir_ubitfield_extract_imm(b, val, 4, 2)),
      nir_imul_imm(b, val, 7), 1);
   nir_def *sum =
      nir_load_deref(b, nir_build_deref_array_imm(b, deref, locals_count - 1));
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *index = nir_iand_imm(b, nir_iadd_imm(b, val, i), 3);
      nir_def *local = nir_load_deref(b, nir_build_deref_array(b, deref, index));
      sum = nir_iadd(b, sum, nir_imul_imm(b, local, 2 * i + 3));
   }
   return nir_ixor(b, val, sum);
}

static void
emit_deep_callables(nir_builder *b, mesa_shader_stage stage, unsigned which)
{
   const struct glsl_type *pair = glsl_vector_type(GLSL_TYPE_UINT, 2);
   nir_variable *out =
      nir_variable_create(b->shader, nir_var_shader_call_data_out, pair, "out");

   if (stage == MESA_SHADER_RAYGEN) {
      nir_def *acc = nir_iadd_imm(b, nir_imul_imm(
         b, nir_channel(b, nir_load_ray_launch_id(b), 0), 7), 1);
      /* Unaligned 20-byte local scratch frame on the outer caller. */
      nir_variable *rg = emit_fill_locals(b, BOX_SEED, acc);
      nir_def *res = emit_deep_callable_call(b, out, nir_imm_int(b, 0), acc, 0);
      res = nir_ixor(b, res, emit_sum_locals(b, rg, acc));
      nir_store_global(b, res, nir_imm_int64(b, (uintptr_t)&result),
                       .align_mul = 4);
      return;
   }

   CHECK(stage == MESA_SHADER_CALLABLE);
   nir_variable *in =
      nir_variable_create(b->shader, nir_var_shader_call_data_in, pair, "in");
   nir_def *in_v = nir_load_var(b, in);
   nir_def *depth = nir_channel(b, in_v, 0);
   nir_def *val = nir_channel(b, in_v, 1);

   if (which == 1) {
      const unsigned locals_count =
         test.deep_callables == 2 ? DEEP_LEAF_LOCALS : LOCALS;
      nir_def *res = emit_deep_leaf_locals(b, val, locals_count);
      nir_store_var(b, in, nir_vec2(b, depth, res), 3);
      return;
   }

   CHECK(which == 0);
   if (test.deep_callables == 1) {
      /* Split multi-call callable: Call 0 spills 12 live uint32s across the
       * recursive call while Call 1 keeps nothing live afterwards, leaving
       * nir_lower_shader_calls' final scratch_size at Call 1's small frame. */
      nir_push_if(b, nir_ult_imm(b, depth, 29));
      nir_def *spilled[DEEP_CALLABLE_SPILLS];
      for (unsigned k = 0; k < DEEP_CALLABLE_SPILLS; ++k) {
         spilled[k] = nir_iadd(b, nir_imul_imm(b, val, 2 * k + 3),
                               nir_ixor(b, depth, nir_imm_int(b, k * 17)));
      }
      nir_def *sub = emit_deep_callable_call(
         b, out, nir_iadd_imm(b, depth, 1),
         nir_iadd(b, nir_imul_imm(b, val, 5), nir_iadd_imm(b, depth, 1)), 0);
      nir_def *acc = sub;
      for (unsigned k = 0; k < DEEP_CALLABLE_SPILLS; ++k) {
         acc = nir_ixor(b, nir_iadd(b, nir_imul_imm(b, acc, 13), spilled[k]),
                        nir_imm_int(b, k + 1));
      }
      nir_def *res_rec = emit_deep_callable_call(b, out, nir_imm_int(b, 0), acc, 1);
      nir_push_else(b, NULL);
      nir_def *res_base = emit_deep_callable_call(b, out, depth, val, 1);
      nir_pop_if(b, NULL);
      nir_store_var(b, in, nir_vec2(b, depth, nir_if_phi(b, res_rec, res_base)), 3);
   } else if (test.deep_callables == 2) {
      nir_push_if(b, nir_ult_imm(b, depth, 30));
      nir_def *sub = emit_deep_callable_call(
         b, out, nir_iadd_imm(b, depth, 1),
         nir_iadd(b, nir_imul_imm(b, val, 5), nir_iadd_imm(b, depth, 1)), 0);
      nir_def *res_rec = nir_ixor(b, sub, nir_iadd_imm(b, depth, 1));
      nir_push_else(b, NULL);
      nir_def *res_base = emit_deep_callable_call(b, out, depth, val, 1);
      nir_pop_if(b, NULL);
      nir_store_var(b, in, nir_vec2(b, depth, nir_if_phi(b, res_rec, res_base)), 3);
   } else {
      nir_push_if(b, nir_ult_imm(b, depth, 30));
      nir_def *sub = emit_deep_callable_call(
         b, out, nir_iadd_imm(b, depth, 1),
         nir_iadd(b, nir_imul_imm(b, val, 5), nir_iadd_imm(b, depth, 1)), 0);
      nir_def *res_rec = nir_iadd_imm(b, sub, 0x100);
      nir_push_else(b, NULL);
      nir_def *res_null =
         emit_deep_callable_call(b, out, depth, nir_iadd_imm(b, val, 7), 1);
      nir_pop_if(b, NULL);
      nir_store_var(b, in, nir_vec2(b, depth, nir_if_phi(b, res_rec, res_null)), 3);
   }
}

static void
emit_narrow_shared(nir_builder *b, mesa_shader_stage stage, unsigned which)
{
   const struct glsl_type *uvec4 = glsl_vector_type(GLSL_TYPE_UINT, 4);
   if (stage == MESA_SHADER_RAYGEN) {
      nir_variable *p =
         nir_variable_create(b->shader, nir_var_shader_call_data_out, uvec4, "p");
      nir_variable *q =
         nir_variable_create(b->shader, nir_var_shader_call_data_out, uvec4, "q");
      /* Trailing 16-dword dynamic local array placed after both payloads. */
      nir_variable *trailing = nir_local_variable_create(
         b->impl, glsl_array_type(glsl_uint_type(), 16, 0), "trailing");
      nir_deref_instr *td = nir_build_deref_var(b, trailing);

      nir_def *launch = nir_channel(b, nir_load_ray_launch_id(b), 0);
      nir_def *acc = nir_iadd_imm(b, nir_imul_imm(b, launch, 7), 1);
      for (unsigned i = 0; i < 16; ++i) {
         nir_store_deref(b, nir_build_deref_array_imm(b, td, i),
                         nir_iadd_imm(b, acc, i * 13 + 5), 0x1);
      }
      nir_def *zero = nir_imm_float(b, 0.0f);
      nir_def *dir = nir_imm_vec3(b, 0.0f, 0.0f, 1.0f);

      /* Two trace sites with distinct payloads (p and q) so shared-site must
       * copy through the narrowed window. w0 is read-only input, w1 is
       * hit-only conditional output (miss leaves raygen's pre-trace value!),
       * w2 is dead, w3 is read-write. */
      for (unsigned s = 0; s < 2; ++s) {
         nir_variable *pv = s == 0 ? p : q;
         nir_def *in0 = nir_iadd_imm(b, acc, s * 17 + 3);
         nir_def *in1 = nir_ixor(b, acc, nir_imm_int(b, 0xabc0u + s));
         nir_def *in2 = nir_imul_imm(b, acc, 0xdead);
         nir_def *in3 = nir_iadd_imm(b, acc, 0x200 + s);
         nir_store_var(b, pv, nir_vec4(b, in0, in1, in2, in3), 0xf);
         nir_trace_ray(b, nir_imm_int64(b, 0x100000000ull),
                       nir_imm_int(b, SpvRayFlagsOpaqueKHRMask),
                       nir_imm_int(b, 0xff), nir_imm_int(b, 0),
                       nir_imm_int(b, 0), nir_imm_int(b, 0),
                       nir_vec3(b, nir_iadd_imm(b, acc, s), zero, zero),
                       nir_imm_float(b, 0.001f), dir, nir_imm_float(b, 100.0f),
                       &nir_build_deref_var(b, pv)->def);
         nir_def *out = nir_load_var(b, pv);
         acc = nir_iadd(b, nir_imul_imm(b, acc, 31),
                        nir_ixor(b, nir_channel(b, out, 1),
                                 nir_channel(b, out, 3)));
      }
      nir_def *tval = nir_load_deref(
         b, nir_build_deref_array(b, td, nir_iand_imm(b, acc, 15)));
      nir_store_global(b, nir_ixor(b, acc, tval),
                       nir_imm_int64(b, (uintptr_t)&result), .align_mul = 4);
      return;
   }

   nir_variable *in =
      nir_variable_create(b->shader, nir_var_shader_call_data_in, uvec4, "in");
   nir_def *pv = nir_load_var(b, in);
   nir_def *w0 = nir_channel(b, pv, 0);
   nir_def *w3 = nir_channel(b, pv, 3);

   if (stage == MESA_SHADER_MISS) {
      /* Miss reads w0 and w3, writes ONLY w3 (leaves w1 untouched!). */
      nir_def *new_w3 = nir_iadd(b, nir_ixor(b, w3, nir_imm_int(b, 0x55aa)), w0);
      nir_store_var(b, in, nir_vec4(b, w0, nir_channel(b, pv, 1),
                                    nir_imm_int(b, 0x7777), new_w3), 0x8);
      return;
   }

   CHECK(stage == MESA_SHADER_CLOSEST_HIT);
   nir_variable *bary_var = nir_variable_create(
      b->shader, nir_var_ray_hit_attrib, glsl_vector_type(GLSL_TYPE_UINT, 2),
      "bary");
   nir_def *bary = nir_load_var(b, bary_var);
   nir_def *prim = nir_load_primitive_id(b);
   nir_def *long_v = emit_long_code(b, nir_iadd(b, w0, w3), prim, 0x1235,
                                    test.callee_length);
   nir_def *new_w1 = nir_ixor(b, nir_channel(b, bary, 0),
                              nir_imul_imm(b, nir_channel(b, bary, 1), 3));
   nir_def *new_w2 = nir_imul_imm(b, prim, 99); /* dead store! */
   nir_def *new_w3 = nir_iadd(b, long_v, new_w1);
   nir_store_var(b, in, nir_vec4(b, w0, new_w1, new_w2, new_w3), 0xe);
}

static uint32_t
run_narrow_shared_reference(uint32_t launch)
{
   uint32_t acc = launch * 7 + 1;
   uint32_t trailing[16];
   for (unsigned i = 0; i < 16; ++i)
      trailing[i] = acc + i * 13 + 5;

   for (unsigned s = 0; s < 2; ++s) {
      uint32_t w0 = acc + s * 17 + 3;
      uint32_t w1 = acc ^ (0xabc0u + s);
      uint32_t w3 = acc + 0x200 + s;
      uint32_t h = scene(acc + s);
      if (h & 1) {
         uint32_t prim = primitive(h, 0);
         uint32_t b0 = prim ^ 0x1357u;
         uint32_t b1 = prim * 7u + 3u;
         uint32_t long_v = long_code(w0 + w3, prim, 0x1235, test.callee_length);
         w1 = b0 ^ (b1 * 3u);
         w3 = long_v + w1;
      } else {
         w3 = (w3 ^ 0x55aau) + w0;
      }
      acc = acc * 31u + (w1 ^ w3);
   }
   return acc ^ trailing[acc & 15];
}

static void
emit_recursive_bary(nir_builder *b, mesa_shader_stage stage)
{
   const struct glsl_type *uvec2 = glsl_vector_type(GLSL_TYPE_UINT, 2);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *dir = nir_imm_vec3(b, 0.0f, 0.0f, 1.0f);

   if (stage == MESA_SHADER_RAYGEN) {
      nir_variable *p =
         nir_variable_create(b->shader, nir_var_shader_call_data_out, uvec2, "p");
      nir_def *launch = nir_channel(b, nir_load_ray_launch_id(b), 0);
      nir_def *seed = nir_iadd_imm(b, nir_imul_imm(b, launch, 11), 3);
      nir_store_var(b, p, nir_vec2(b, nir_imm_int(b, 0), seed), 0x3);
      nir_trace_ray(b, nir_imm_int64(b, 0x100000000ull),
                    nir_imm_int(b, SpvRayFlagsOpaqueKHRMask),
                    nir_imm_int(b, 0xff), nir_imm_int(b, 0),
                    nir_imm_int(b, 0), nir_imm_int(b, 0),
                    nir_vec3(b, seed, zero, zero),
                    nir_imm_float(b, 0.001f), dir, nir_imm_float(b, 100.0f),
                    &nir_build_deref_var(b, p)->def);
      nir_def *out = nir_load_var(b, p);
      nir_store_global(b, nir_channel(b, out, 1),
                       nir_imm_int64(b, (uintptr_t)&result), .align_mul = 4);
      return;
   }

   nir_variable *in =
      nir_variable_create(b->shader, nir_var_shader_call_data_in, uvec2, "in");
   nir_def *pv = nir_load_var(b, in);
   nir_def *depth = nir_channel(b, pv, 0);
   nir_def *val = nir_channel(b, pv, 1);

   if (stage == MESA_SHADER_MISS) {
      nir_store_var(b, in, nir_vec2(b, depth, nir_ixor(b, val, nir_imm_int(b, 0x4242))),
                    0x2);
      return;
   }

   CHECK(stage == MESA_SHADER_CLOSEST_HIT);
   nir_variable *bary_var = nir_variable_create(
      b->shader, nir_var_ray_hit_attrib, uvec2, "bary");
   nir_def *bary = nir_load_var(b, bary_var);
   nir_def *b0 = nir_channel(b, bary, 0);
   nir_def *b1 = nir_channel(b, bary, 1);

   nir_variable *sub =
      nir_variable_create(b->shader, nir_var_shader_call_data_out, uvec2, "sub");
   nir_push_if(b, nir_ieq_imm(b, depth, 0));
   nir_store_var(b, sub, nir_vec2(b, nir_imm_int(b, 1), nir_iadd_imm(b, val, 19)),
                 0x3);
   nir_trace_ray(b, nir_imm_int64(b, 0x100000000ull),
                 nir_imm_int(b, SpvRayFlagsOpaqueKHRMask),
                 nir_imm_int(b, 0xff), nir_imm_int(b, 0),
                 nir_imm_int(b, 0), nir_imm_int(b, 0),
                 nir_vec3(b, nir_iadd_imm(b, val, 19), zero, zero),
                 nir_imm_float(b, 0.001f), dir, nir_imm_float(b, 100.0f),
                 &nir_build_deref_var(b, sub)->def);
   nir_def *child = nir_channel(b, nir_load_var(b, sub), 1);
   /* Use parent's barycentrics AFTER nested trace (must survive spill!). */
   nir_def *rec_res = nir_iadd(b, nir_imul_imm(b, b0, 5),
                               nir_ixor(b, b1, child));
   nir_push_else(b, NULL);
   nir_def *leaf_res = nir_ixor(b, b0, nir_iadd(b, b1, val));
   nir_pop_if(b, NULL);
   nir_store_var(b, in, nir_vec2(b, depth, nir_if_phi(b, rec_res, leaf_res)), 0x2);
}

static uint32_t
run_recursive_bary_trace(uint32_t depth, uint32_t val)
{
   uint32_t h = scene(val);
   if (!(h & 1))
      return val ^ 0x4242u;
   uint32_t prim = primitive(h, 0);
   uint32_t b0 = prim ^ 0x1357u;
   uint32_t b1 = prim * 7u + 3u;
   if (depth == 0) {
      uint32_t child = run_recursive_bary_trace(1, val + 19u);
      return b0 * 5u + (b1 ^ child);
   }
   return b0 ^ (b1 + val);
}

VkResult __wrap_vk_pipeline_shader_stage_to_nir(
   struct vk_device *dev, VkPipelineCreateFlags2KHR flags,
   const VkPipelineShaderStageCreateInfo *stage,
   const struct spirv_to_nir_options *spirv_options,
   const nir_shader_compiler_options *nir_options, void *ctx, nir_shader **out);

VkResult
__wrap_vk_pipeline_shader_stage_to_nir(
   struct vk_device *vk_dev, VkPipelineCreateFlags2KHR flags,
   const VkPipelineShaderStageCreateInfo *info,
   const struct spirv_to_nir_options *spirv_options,
   const nir_shader_compiler_options *nir_options, void *ctx, nir_shader **out)
{
   const mesa_shader_stage stage = vk_to_mesa_shader_stage(info->stage);
   nir_builder b = nir_builder_init_simple_shader(stage, nir_options, "stage");
   if (test.narrow_shared)
      emit_narrow_shared(&b, stage, info->pName[0] - '0');
   else if (test.recursive_bary)
      emit_recursive_bary(&b, stage);
   else if (test.deep_callables)
      emit_deep_callables(&b, stage, info->pName[0] - '0');
   else if (test.callables)
      emit_callables(&b, stage, info->pName[0] - '0');
   else if (stage == MESA_SHADER_RAYGEN)
      emit_raygen(&b);
   else
      emit_callee(&b, stage, info->pName[0] - '0');
   nir_validate_shader(b.shader, "shared site fixture");
   ralloc_steal(ctx, b.shader);
   *out = b.shader;
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------ */
/* NIR interpreter                                                           */
/* ------------------------------------------------------------------------ */

struct interp {
   nir_const_value (*vals)[NIR_MAX_VEC_COMPONENTS];
   uint8_t *scratch;
   uint32_t scratch_size;
   struct hk_root_descriptor_table root;
   uint32_t workgroup[3], local_index;
   const nir_block *prev;
   nir_jump_type jump;
   bool jumping;

   /* The ray in flight. */
   uint32_t scene;
   unsigned candidate, candidates, committed;
   uint32_t committed_primitive;
   bool boxes, opaque;
};

static nir_const_value *
value(struct interp *s, nir_src src)
{
   return s->vals[src.ssa->index];
}

static uint64_t
as_uint(struct interp *s, nir_src src)
{
   return nir_const_value_as_uint(value(s, src)[0], src.ssa->bit_size);
}

static void
move(void *memory, nir_const_value *v, unsigned bit_size, unsigned mask,
     bool store)
{
   u_foreach_bit(c, mask) {
      void *at = (uint8_t *)memory + c * bit_size / 8;
      if (store)
         memcpy(at, &v[c], bit_size / 8);
      else
         memcpy(&v[c], at, bit_size / 8);
   }
}

static void
run_ray_query(struct interp *s, nir_intrinsic_instr *intr, nir_const_value *dest)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_rq_initialize: {
      s->opaque = as_uint(s, intr->src[2]) & SpvRayFlagsOpaqueKHRMask;
      s->scene = scene(value(s, intr->src[4])[0].u32);
      s->boxes = as_uint(s, intr->src[3]) == 0x7f;
      s->candidate = UINT32_MAX;
      s->candidates = !(s->scene & 1) ? 0 : s->boxes ? 1 :
                      s->opaque ? 0 : 1 + (s->scene >> 1 & 1);
      s->committed = (s->scene & 1) && s->opaque && !s->boxes;
      s->committed_primitive = primitive(s->scene, 0);
      break;
   }
   case nir_intrinsic_rq_proceed:
      dest[0].b = ++s->candidate < s->candidates;
      break;
   case nir_intrinsic_rq_confirm_intersection:
   case nir_intrinsic_rq_generate_intersection:
      CHECK(s->candidate < s->candidates);
      CHECK(s->boxes == (intr->intrinsic == nir_intrinsic_rq_generate_intersection));
      s->committed = s->boxes ? 2 : 1;
      s->committed_primitive = primitive(s->scene, s->candidate);
      break;
   case nir_intrinsic_rq_terminate:
      s->candidates = 0;
      break;
   case nir_intrinsic_rq_load: {
      const bool committed = nir_intrinsic_committed(intr);
      memset(dest, 0, sizeof(*dest) * intr->def.num_components);
      switch (nir_intrinsic_ray_query_value(intr)) {
      case nir_ray_query_value_intersection_type:
         dest[0].u32 = committed ? s->committed : s->boxes;
         break;
      case nir_ray_query_value_intersection_primitive_index:
         dest[0].u32 = committed ? s->committed_primitive
                                 : primitive(s->scene, s->candidate);
         break;
      case nir_ray_query_value_intersection_barycentrics: {
         const uint32_t p = committed ? s->committed_primitive
                                      : primitive(s->scene, s->candidate);
         dest[0].u32 = p ^ 0x1357u;
         dest[1].u32 = p * 7u + 3u;
         break;
      }
      case nir_ray_query_value_intersection_t:
         dest[0].f32 = committed && !s->committed ? 100.0f : 1.0f;
         break;
      case nir_ray_query_value_intersection_candidate_aabb_opaque:
         dest[0].b = s->opaque;
         break;
      default:
         break;
      }
      break;
   }
   default:
      UNREACHABLE("not a ray query");
   }
}

/* The kernel has to stay inside the scratch it reserves. */
static void *
scratch(struct interp *s, nir_src offset, const nir_def *value)
{
   const uint64_t at = as_uint(s, offset);
   CHECK(at + value->num_components * value->bit_size / 8 <= s->scratch_size);
   return s->scratch + at;
}

static void
run_intrinsic(struct interp *s, nir_intrinsic_instr *intr)
{
   nir_const_value *dest =
      nir_intrinsic_infos[intr->intrinsic].has_dest ? s->vals[intr->def.index] : NULL;
   const unsigned comps = dest ? BITFIELD_MASK(intr->def.num_components) : 0;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_root_agx:
      dest[0].u64 = (uintptr_t)&s->root;
      break;
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
      move((void *)(uintptr_t)as_uint(s, intr->src[0]), dest, intr->def.bit_size,
           comps, false);
      break;
   case nir_intrinsic_store_global:
      move((void *)(uintptr_t)as_uint(s, intr->src[1]), value(s, intr->src[0]),
           intr->src[0].ssa->bit_size, nir_intrinsic_write_mask(intr), true);
      break;
   case nir_intrinsic_load_scratch:
      move(scratch(s, intr->src[0], &intr->def), dest, intr->def.bit_size,
           comps, false);
      break;
   case nir_intrinsic_store_scratch:
      move(scratch(s, intr->src[1], intr->src[0].ssa), value(s, intr->src[0]),
           intr->src[0].ssa->bit_size, nir_intrinsic_write_mask(intr), true);
      break;
   case nir_intrinsic_load_workgroup_id:
      for (unsigned c = 0; c < 3; ++c)
         dest[c].u32 = s->workgroup[c];
      break;
   case nir_intrinsic_load_local_invocation_index:
      dest[0].u32 = s->local_index;
      break;
   case nir_intrinsic_rq_initialize:
   case nir_intrinsic_rq_proceed:
   case nir_intrinsic_rq_confirm_intersection:
   case nir_intrinsic_rq_generate_intersection:
   case nir_intrinsic_rq_terminate:
   case nir_intrinsic_rq_load:
      run_ray_query(s, intr, dest);
      break;
   default:
      fprintf(stderr, "unexpected %s\n", nir_intrinsic_infos[intr->intrinsic].name);
      abort();
   }
}

static void
run_block(struct interp *s, nir_block *block)
{
   nir_const_value phis[256][NIR_MAX_VEC_COMPONENTS];
   unsigned count = 0;
   nir_foreach_phi(phi, block) {
      CHECK(count < ARRAY_SIZE(phis));
      memcpy(phis[count++], value(s, nir_phi_get_src_from_block(phi, (nir_block *)s->prev)->src),
             sizeof(phis[0]));
   }
   count = 0;
   nir_foreach_phi(phi, block)
      memcpy(s->vals[phi->def.index], phis[count++], sizeof(phis[0]));

   s->prev = block;
   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_phi:
      case nir_instr_type_undef:
      case nir_instr_type_deref:
         break;
      case nir_instr_type_load_const: {
         nir_load_const_instr *load = nir_instr_as_load_const(instr);
         memcpy(s->vals[load->def.index], load->value,
                sizeof(load->value[0]) * load->def.num_components);
         break;
      }
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
         nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
         unsigned bits = nir_alu_type_get_type_size(nir_op_infos[alu->op].output_type)
                            ? 0 : alu->def.bit_size;
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
            if (!bits && !nir_alu_type_get_type_size(nir_op_infos[alu->op].input_types[i]))
               bits = alu->src[i].src.ssa->bit_size;
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
               src[i][c] = value(s, alu->src[i].src)[alu->src[i].swizzle[c]];
            srcs[i] = src[i];
         }
         nir_const_value out[NIR_MAX_VEC_COMPONENTS] = {0};
         nir_eval_const_opcode(alu->op, out, NULL, alu->def.num_components,
                               bits ? bits : 32, srcs, 0);
         memcpy(s->vals[alu->def.index], out, sizeof(out));
         break;
      }
      case nir_instr_type_intrinsic:
         run_intrinsic(s, nir_instr_as_intrinsic(instr));
         break;
      case nir_instr_type_jump:
         s->jumping = true;
         s->jump = nir_instr_as_jump(instr)->type;
         break;
      default:
         CHECK(!"unexpected instruction");
      }
   }
}

static void
run_list(struct interp *s, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         run_block(s, nir_cf_node_as_block(node));
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         run_list(s, value(s, nif->condition)[0].b ? &nif->then_list
                                                   : &nif->else_list);
      } else {
         nir_loop *loop = nir_cf_node_as_loop(node);
         CHECK(!nir_loop_has_continue_construct(loop));
         for (unsigned n = 0;; ++n) {
            CHECK(n < 1000);
            run_list(s, &loop->body);
            if (s->jumping && s->jump == nir_jump_break)
               break;
            CHECK(!s->jumping || s->jump == nir_jump_continue);
            s->jumping = false;
         }
         s->jumping = false;
      }
      if (s->jumping)
         return;
   }
}

/* ------------------------------------------------------------------------ */

static nir_shader *kernel;

static struct interp *
create_interp(void)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(kernel);
   nir_index_ssa_defs(impl);
   struct interp *s = calloc(1, sizeof(*s));
   CHECK(s);
   s->vals = calloc(impl->ssa_alloc, sizeof(*s->vals));
   CHECK(s->vals);
   s->scratch_size = kernel->scratch_size;
   s->scratch = calloc(1, MAX2(s->scratch_size, 1u));
   CHECK(s->scratch);
   return s;
}

static void
run_launch(struct interp *s, const VkTraceRaysIndirectCommand2KHR *command,
           unsigned x)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(kernel);
   if (s->scratch_size)
      memset(s->scratch, 0xa5, s->scratch_size);
   memset(s->vals, 0xa5, impl->ssa_alloc * sizeof(*s->vals));
   s->root.cs.trace_rays_addr = (uintptr_t)command;
   s->workgroup[0] = x / 8;
   s->local_index = x % 8;
   s->jumping = false;
   result = 0;
   run_list(s, &impl->body);
}

static void
destroy_interp(struct interp *s)
{
   free(s->scratch);
   free(s->vals);
   free(s);
}

VkResult __wrap_hk_compile_shader(
   struct hk_device *dev, struct vk_shader_compile_info *info,
   const struct vk_graphics_pipeline_state *state,
   const struct vk_features *features, const VkAllocationCallbacks *alloc,
   struct hk_api_shader **out);

VkResult
__wrap_hk_compile_shader(struct hk_device *hk, struct vk_shader_compile_info *info,
                         const struct vk_graphics_pipeline_state *state,
                         const struct vk_features *features,
                         const VkAllocationCallbacks *alloc,
                         struct hk_api_shader **out)
{
   kernel = info->nir;
   *out = calloc(1, sizeof(**out));
   CHECK(*out);
   return VK_SUCCESS;
}

void __wrap_hk_api_shader_destroy(struct vk_device *dev, struct vk_shader *shader,
                                  const VkAllocationCallbacks *alloc);
void
__wrap_hk_api_shader_destroy(struct vk_device *vk_dev, struct vk_shader *shader,
                             const VkAllocationCallbacks *alloc)
{
   free(container_of(shader, struct hk_api_shader, vk));
}

/* The functions of intersection shaders in the last kernel. */
static unsigned box_functions;

bool __real_nir_inline_functions(nir_shader *nir);
bool __wrap_nir_inline_functions(nir_shader *nir);
bool
__wrap_nir_inline_functions(nir_shader *nir)
{
   box_functions = 0;
   nir_foreach_function(function, nir) {
      box_functions += function->name &&
                       !strncmp(function->name, "intersection.", 13);
   }
   return __real_nir_inline_functions(nir);
}

static unsigned
count_intrinsics(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         count += instr->type == nir_instr_type_intrinsic &&
                  nir_instr_as_intrinsic(instr)->intrinsic == op;
      }
   }
   return count;
}

/* Stores to arrays that are still in scratch. */
static unsigned
count_indexed_stores(nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         count += intr->intrinsic == nir_intrinsic_store_scratch &&
                  !nir_src_is_const(intr->src[1]);
      }
   }
   return count;
}

static unsigned failures;

static void
check_pipeline(unsigned launches, unsigned expected_sites)
{
   static const uint32_t code[5] = {SpvMagicNumber, 0x00010400, 0, 1, 0};

   VkShaderModule module;
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(code), .pCode = code,
   };
   CHECK(vk_common_CreateShaderModule(hk_device_to_handle(&dev), &module_info,
                                      NULL, &module) == VK_SUCCESS);
#define STAGE(bit, name) {                                                     \
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,            \
      .stage = VK_SHADER_STAGE_##bit##_BIT_KHR, .module = module, .pName = name}
#define GROUP(kind, general, chit, ahit, isec) {                                     \
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,     \
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_##kind##_KHR,                   \
      .generalShader = general, .closestHitShader = chit, .anyHitShader = ahit, \
      .intersectionShader = isec}
   const uint32_t none = VK_SHADER_UNUSED_KHR;
   /* The last five stages and the last two groups are for boxes. */
   const VkPipelineShaderStageCreateInfo stages[] = {
      STAGE(RAYGEN, "0"), STAGE(MISS, "0"), STAGE(MISS, "1"),
      STAGE(CLOSEST_HIT, "0"), STAGE(CLOSEST_HIT, "1"), STAGE(ANY_HIT, "0"),
      STAGE(CLOSEST_HIT, "2"), STAGE(INTERSECTION, "0"), STAGE(INTERSECTION, "0"),
      STAGE(ANY_HIT, "1"), STAGE(ANY_HIT, "0"),
   };
   const uint32_t box_stages[] = {7, 8}, any_hit_stages[] = {5, 9, 10};
   VkRayTracingShaderGroupCreateInfoKHR groups[] = {
      GROUP(GENERAL, 0, none, none, none), GROUP(GENERAL, 1, none, none, none),
      GROUP(GENERAL, 2, none, none, none),
      GROUP(TRIANGLES_HIT_GROUP, none, 3, 5, none),
      GROUP(TRIANGLES_HIT_GROUP, none, 4, none, none),
      GROUP(PROCEDURAL_HIT_GROUP, none, 6, none, none),
      GROUP(PROCEDURAL_HIT_GROUP, none, 6, none, none),
   };
   const unsigned stage_count = ARRAY_SIZE(stages) - (test.boxes ? 0 : 5);
   const unsigned group_count = ARRAY_SIZE(groups) - (test.boxes ? 0 : 2);
   for (unsigned i = 0; i < 2; ++i) {
      VkRayTracingShaderGroupCreateInfoKHR *group = &groups[5 + i];
      const int any = sharings[test.sharing].any_hit[i];
      group->intersectionShader = box_stages[sharings[test.sharing].box[i]];
      group->anyHitShader = any < 0 ? none : any_hit_stages[any];
   }
   VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = stage_count, .pStages = stages,
      .groupCount = group_count, .pGroups = groups,
      .maxPipelineRayRecursionDepth = MAX2(test.depth, 1),
      .layout = vk_pipeline_layout_to_handle(layout),
   };

   /* The stages and groups of a library go after those of the pipeline that
    * links it.  Raygen and the miss shaders stay there, so that both have the
    * same order as without a library. */
   VkPipeline library = VK_NULL_HANDLE;
   const VkPipelineLibraryCreateInfoKHR libraries = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
      .libraryCount = 1, .pLibraries = &library,
   };
   const VkRayTracingPipelineInterfaceCreateInfoKHR interface = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR,
      .maxPipelineRayPayloadSize = sizeof(struct payload),
      .maxPipelineRayHitAttributeSize = HK_RAY_HIT_ATTRIBS_SIZE,
   };
   if (test.library) {
      const unsigned own = 3;
      for (unsigned i = own; i < group_count; ++i) {
         groups[i].closestHitShader -= own;
         if (groups[i].anyHitShader != none)
            groups[i].anyHitShader -= own;
         if (groups[i].intersectionShader != none)
            groups[i].intersectionShader -= own;
      }
      info.pLibraryInterface = &interface;
      VkRayTracingPipelineCreateInfoKHR library_info = info;
      library_info.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
      library_info.stageCount -= own;
      library_info.pStages += own;
      library_info.groupCount -= own;
      library_info.pGroups += own;
      CHECK(hk_CreateRayTracingPipelinesKHR(hk_device_to_handle(&dev),
                                            VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                            &library_info, NULL,
                                            &library) == VK_SUCCESS);
      info.stageCount = info.groupCount = own;
      info.pLibraryInfo = &libraries;
   }

   VkPipeline handle;
   kernel = NULL;
   box_functions = 0;
   CHECK(hk_CreateRayTracingPipelinesKHR(hk_device_to_handle(&dev), VK_NULL_HANDLE,
                                         VK_NULL_HANDLE, 1, &info, NULL,
                                         &handle) == VK_SUCCESS);
   CHECK(kernel);
   nir_validate_shader(kernel, "ray tracing kernel");
   CHECK(count_intrinsics(kernel, nir_intrinsic_rq_initialize) == expected_sites);

   if (library) {
      struct hk_ray_tracing_pipeline *p = hk_ray_tracing_pipeline_from_handle(library);
      p->base.ops->destroy(&dev.vk, &p->base, NULL);
   }

   bool failed = false;
   const unsigned expected_functions =
      test.boxes ? sharings[test.sharing].functions : 0;
   if (box_functions != expected_functions) {
      fprintf(stderr, "%u functions for intersection shaders, expected %u\n",
              box_functions, expected_functions);
      failed = true;
   }

   /* One of these is in each function of an intersection shader.  The others
    * are in the any-hit shader, which may be gone if nothing can call it. */
   if (test.locals)
      CHECK(count_indexed_stores(kernel) >= box_functions + !test.opaque_boxes);

   if (test.software) {
      /* The kernel's own variables, like the stack of the BVH walk, go above
       * the frames of the stages. */
      NIR_PASS(_, kernel, nir_lower_vars_to_explicit_types,
               nir_var_function_temp, glsl_get_natural_size_align_bytes);
      NIR_PASS(_, kernel, nir_lower_explicit_io, nir_var_function_temp,
               nir_address_format_32bit_offset);
   }

   const struct hk_ray_tracing_pipeline *pipeline =
      hk_ray_tracing_pipeline_from_handle(handle);
   uint8_t records[ARRAY_SIZE(groups)][64] = {0};
   for (unsigned i = 0; i < group_count; ++i)
      memcpy(records[i], &pipeline->groups[i].handle, sizeof(pipeline->groups[i].handle));
   const VkTraceRaysIndirectCommand2KHR command = {
      .raygenShaderRecordAddress = (uintptr_t)records[0],
      .raygenShaderRecordSize = 64,
      .missShaderBindingTableAddress = (uintptr_t)records[1],
      .missShaderBindingTableSize = 128, .missShaderBindingTableStride = 64,
      .hitShaderBindingTableAddress = (uintptr_t)records[3],
      .hitShaderBindingTableSize = 256, .hitShaderBindingTableStride = 64,
      .width = 1024, .height = 4, .depth = 1,
   };

   struct interp *s = create_interp();
   for (unsigned x = 0; x < launches; ++x) {
      memset(found, 0, sizeof(found));
      memset(expected_found, 0, sizeof(expected_found));
      const uint32_t expected = run_reference(x);
      run_launch(s, &command, x);
      const bool locals_differ = memcmp(found, expected_found, sizeof(found));
      if (result != expected || locals_differ) {
         fprintf(stderr, "launch %u: %08x, expected %08x (length %u, one payload %u, "
                         "wide %u, boxes %u, opaque %u, one ray %u, software %u, "
                         "depth %u)\n", x, result, expected,
                 test.callee_length, test.one_payload, test.wide, test.boxes,
                 test.opaque_boxes, test.one_ray, test.software, test.depth);
         if (locals_differ) {
            fprintf(stderr, "  after its reports the intersection shader found "
                            "%08x %08x in its array, expected %08x %08x\n",
                    found[0], found[1], expected_found[0], expected_found[1]);
         }
         failed = true;
         break;
      }
   }
   if (failed) {
      fprintf(stderr, "  chip %u, locals %u, library %u, groups for boxes share: %s\n",
              dev.dev.chip, test.locals, test.library, sharings[test.sharing].name);
      ++failures;
   }
   destroy_interp(s);

   ralloc_free(kernel);
   struct hk_ray_tracing_pipeline *p = hk_ray_tracing_pipeline_from_handle(handle);
   p->base.ops->destroy(&dev.vk, &p->base, NULL);
   vk_common_DestroyShaderModule(hk_device_to_handle(&dev), module, NULL);
}

/* A call through an all-zero record does nothing: the callable shader that made
 * it goes on.  No shader traces, so no declared depth makes a continuation. */
static void
check_callables(unsigned depth, bool null_record)
{
   static const uint32_t code[5] = {SpvMagicNumber, 0x00010400, 0, 1, 0};

   memset(&test, 0, sizeof(test));
   test.callables = true;
   test.null_record = null_record;
   test.depth = depth;

   VkShaderModule module;
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(code), .pCode = code,
   };
   CHECK(vk_common_CreateShaderModule(hk_device_to_handle(&dev), &module_info,
                                      NULL, &module) == VK_SUCCESS);
   const uint32_t none = VK_SHADER_UNUSED_KHR;
   const VkPipelineShaderStageCreateInfo stages[] = {
      STAGE(RAYGEN, "0"), STAGE(CALLABLE, "0"), STAGE(CALLABLE, "1"),
      STAGE(CALLABLE, "2"),
   };
   const VkRayTracingShaderGroupCreateInfoKHR groups[] = {
      GROUP(GENERAL, 0, none, none, none), GROUP(GENERAL, 1, none, none, none),
      GROUP(GENERAL, 2, none, none, none), GROUP(GENERAL, 3, none, none, none),
   };
   static_assert(ARRAY_SIZE(groups) == 1 + CALLABLES, "a group per record");
   const VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = ARRAY_SIZE(stages), .pStages = stages,
      .groupCount = ARRAY_SIZE(groups), .pGroups = groups,
      .maxPipelineRayRecursionDepth = depth,
      .layout = vk_pipeline_layout_to_handle(layout),
   };
   VkPipeline handle;
   kernel = NULL;
   CHECK(hk_CreateRayTracingPipelinesKHR(hk_device_to_handle(&dev), VK_NULL_HANDLE,
                                         VK_NULL_HANDLE, 1, &info, NULL,
                                         &handle) == VK_SUCCESS);
   CHECK(kernel);
   nir_validate_shader(kernel, "callable kernel");

   struct hk_ray_tracing_pipeline *pipeline =
      hk_ray_tracing_pipeline_from_handle(handle);
   uint8_t records[ARRAY_SIZE(groups)][64] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(groups) - null_record; ++i)
      memcpy(records[i], &pipeline->groups[i].handle, sizeof(pipeline->groups[i].handle));
   const VkTraceRaysIndirectCommand2KHR command = {
      .raygenShaderRecordAddress = (uintptr_t)records[0],
      .raygenShaderRecordSize = 64,
      .callableShaderBindingTableAddress = (uintptr_t)records[1],
      .callableShaderBindingTableSize = CALLABLES * 64,
      .callableShaderBindingTableStride = 64,
      .width = 1024, .height = 4, .depth = 1,
   };

   struct interp *s = create_interp();
   for (unsigned x = 0; x < 64; ++x) {
      const uint32_t expected = run_callables_reference(x);
      run_launch(s, &command, x);
      if (result != expected) {
         fprintf(stderr, "launch %u: %08x, expected %08x (callables, chip %u, "
                         "depth %u, %s record)\n", x, result, expected,
                 dev.dev.chip, depth, null_record ? "all-zero" : "real");
         ++failures;
         break;
      }
   }
   destroy_interp(s);

   ralloc_free(kernel);
   pipeline->base.ops->destroy(&dev.vk, &pipeline->base, NULL);
   vk_common_DestroyShaderModule(hk_device_to_handle(&dev), module, NULL);
}

/* Full 31-level non-continuation callable dispatch: verifies max-frame
 * aggregation across multi-call splits, per-level 16-byte alignment, and
 * outer-caller push overhead without any out-of-bounds scratch accesses. */
static void
check_deep_callables(unsigned mode)
{
   static const uint32_t code[5] = {SpvMagicNumber, 0x00010400, 0, 1, 0};

   memset(&test, 0, sizeof(test));
   test.deep_callables = mode;
   test.depth = 1;

   VkShaderModule module;
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(code), .pCode = code,
   };
   CHECK(vk_common_CreateShaderModule(hk_device_to_handle(&dev), &module_info,
                                      NULL, &module) == VK_SUCCESS);
   const uint32_t none = VK_SHADER_UNUSED_KHR;
   const VkPipelineShaderStageCreateInfo stages[] = {
      STAGE(RAYGEN, "0"), STAGE(CALLABLE, "0"), STAGE(CALLABLE, "1"),
   };
   const VkRayTracingShaderGroupCreateInfoKHR groups[] = {
      GROUP(GENERAL, 0, none, none, none),
      GROUP(GENERAL, 1, none, none, none),
      GROUP(GENERAL, 2, none, none, none),
   };
   const VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = ARRAY_SIZE(stages), .pStages = stages,
      .groupCount = ARRAY_SIZE(groups), .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = vk_pipeline_layout_to_handle(layout),
   };
   VkPipeline handle;
   kernel = NULL;
   CHECK(hk_CreateRayTracingPipelinesKHR(hk_device_to_handle(&dev), VK_NULL_HANDLE,
                                         VK_NULL_HANDLE, 1, &info, NULL,
                                         &handle) == VK_SUCCESS);
   CHECK(kernel);
   nir_validate_shader(kernel, "deep callable kernel");

   struct hk_ray_tracing_pipeline *pipeline =
      hk_ray_tracing_pipeline_from_handle(handle);
   if (mode == 2) {
      /* Leaf callable has 36 bytes (9 uints) of scratch; aligned to 16 + 16
       * return record gives 64 bytes per level. */
      CHECK(pipeline->stack_sizes.callable >= 64);
      CHECK((pipeline->stack_sizes.callable & 15) == 0);
   }

   uint8_t records[ARRAY_SIZE(groups)][64] = {0};
   /* Mode 3 leaves callable record 1 all-zero so depth 31 pushes a null call. */
   for (unsigned i = 0; i < ARRAY_SIZE(groups) - (mode == 3); ++i)
      memcpy(records[i], &pipeline->groups[i].handle, sizeof(pipeline->groups[i].handle));
   const VkTraceRaysIndirectCommand2KHR command = {
      .raygenShaderRecordAddress = (uintptr_t)records[0],
      .raygenShaderRecordSize = 64,
      .callableShaderBindingTableAddress = (uintptr_t)records[1],
      .callableShaderBindingTableSize = 2 * 64,
      .callableShaderBindingTableStride = 64,
      .width = 1024, .height = 4, .depth = 1,
   };

   struct interp *s = create_interp();
   for (unsigned x = 0; x < 16; ++x) {
      const uint32_t expected = run_deep_callables_reference(x);
      run_launch(s, &command, x);
      if (result != expected) {
         fprintf(stderr, "launch %u: %08x, expected %08x (deep callables mode %u, chip %u)\n",
                 x, result, expected, mode, dev.dev.chip);
         ++failures;
         break;
      }
   }
   destroy_interp(s);

   ralloc_free(kernel);
   pipeline->base.ops->destroy(&dev.vk, &pipeline->base, NULL);
   vk_common_DestroyShaderModule(hk_device_to_handle(&dev), module, NULL);
}

/* An any-hit shader must leave the locals of the intersection shader that
 * reported the hit alone.  It does not run for opaque boxes, so those are a
 * control. */
static void
check_locals(void)
{
   for (unsigned variant = 0; variant < 16; ++variant) {
      memset(&test, 0, sizeof(test));
      test.boxes = test.locals = true;
      test.opaque_boxes = variant & 1;
      test.wide = variant & 2;
      test.reports = variant & 4 ? 2 : 1;
      test.one_ray = variant & 8;

      test.callee_length = 4;
      check_pipeline(256, test.one_ray ? 1 : 5);

      test.depth = 4;
      check_pipeline(256, 1);
      test.depth = 0;

      if (!test.one_ray && test.reports == 2) {
         test.callee_length = 4000;
         check_pipeline(64, 1);
      }
   }
}

static void
check_software_locals(void)
{
   for (unsigned variant = 0; variant < 4; ++variant) {
      memset(&test, 0, sizeof(test));
      test.boxes = test.locals = test.one_ray = test.software = true;
      test.opaque_boxes = variant & 1;
      test.wide = variant & 2;
      test.reports = 1;
      test.callee_length = 4;
      check_pipeline(256, 0);
   }
}

/* Each group for boxes gets its own any-hit shader, or none, from an
 * intersection shader that both of them use. */
static void
check_shared_boxes(void)
{
   const bool software = dev.dev.chip == AGX_CHIP_G13G;
   for (unsigned sharing = 1; sharing < ARRAY_SIZE(sharings); ++sharing) {
      for (unsigned variant = 0; variant < 4; ++variant) {
         memset(&test, 0, sizeof(test));
         test.sharing = sharing;
         test.boxes = true;
         test.locals = variant & 1;
         test.library = variant & 2;
         test.one_ray = test.software = software;
         test.reports = 1;

         test.callee_length = 4;
         check_pipeline(256, software ? 0 : 5);
         if (software)
            continue;

         test.depth = 4;
         check_pipeline(256, 1);
         test.depth = 0;

         test.callee_length = 4000;
         check_pipeline(64, 1);
      }
   }
}

/* Verify shared-site payload window narrowing, conditional copy-back
 * soundness, and zero-scratch SSA triangle barycentrics end-to-end. */
static void
check_narrow_shared_site(void)
{
   static const uint32_t code[5] = {SpvMagicNumber, 0x00010400, 0, 1, 0};

   memset(&test, 0, sizeof(test));
   test.narrow_shared = true;
   test.callee_length = 12000;

   VkShaderModule module;
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(code), .pCode = code,
   };
   CHECK(vk_common_CreateShaderModule(hk_device_to_handle(&dev), &module_info,
                                      NULL, &module) == VK_SUCCESS);
   const uint32_t none = VK_SHADER_UNUSED_KHR;
   const VkPipelineShaderStageCreateInfo stages[] = {
      STAGE(RAYGEN, "0"), STAGE(CLOSEST_HIT, "0"), STAGE(MISS, "0"),
   };
   const VkRayTracingShaderGroupCreateInfoKHR groups[] = {
      GROUP(GENERAL, 0, none, none, none),
      GROUP(TRIANGLES_HIT_GROUP, none, 1, none, none),
      GROUP(GENERAL, 2, none, none, none),
   };
   const VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = ARRAY_SIZE(stages), .pStages = stages,
      .groupCount = ARRAY_SIZE(groups), .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = vk_pipeline_layout_to_handle(layout),
   };
   VkPipeline handle;
   kernel = NULL;
   CHECK(hk_CreateRayTracingPipelinesKHR(hk_device_to_handle(&dev), VK_NULL_HANDLE,
                                         VK_NULL_HANDLE, 1, &info, NULL,
                                         &handle) == VK_SUCCESS);
   CHECK(kernel);
   nir_validate_shader(kernel, "narrow shared site");

   /* Shared site must activate (1 trace), barycentrics must NEVER be written
    * to scratch, and window must NOT duplicate the 64 B trailing local array. */
   unsigned traces = 0, bary_stores = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(kernel)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rq_initialize)
            traces++;
         if (intr->intrinsic == nir_intrinsic_rq_load &&
             nir_intrinsic_ray_query_value(intr) ==
                nir_ray_query_value_intersection_barycentrics) {
            nir_foreach_use(u, &intr->def) {
               nir_instr *parent = nir_src_use_instr(u);
               if (parent->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(parent)->intrinsic ==
                      nir_intrinsic_store_scratch)
                  bary_stores++;
            }
         }
      }
   }
   CHECK(traces == 1);
   CHECK(bary_stores == 0);

   struct hk_ray_tracing_pipeline *pipeline =
      hk_ray_tracing_pipeline_from_handle(handle);
   /* Without narrowing, window alone is 96 B (two payloads + 64 B trailing
    * array, stack_size >= 240 B); narrowed window is 16 B (stack_size <= 160 B). */
   CHECK(pipeline->stack_size <= 160);

   uint8_t records[ARRAY_SIZE(groups)][64] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(groups); ++i)
      memcpy(records[i], &pipeline->groups[i].handle,
             sizeof(pipeline->groups[i].handle));
   const VkTraceRaysIndirectCommand2KHR command = {
      .raygenShaderRecordAddress = (uintptr_t)records[0],
      .raygenShaderRecordSize = 64,
      .missShaderBindingTableAddress = (uintptr_t)records[2],
      .missShaderBindingTableSize = 64,
      .missShaderBindingTableStride = 64,
      .hitShaderBindingTableAddress = (uintptr_t)records[1],
      .hitShaderBindingTableSize = 64,
      .hitShaderBindingTableStride = 64,
      .width = 1024, .height = 4, .depth = 1,
   };

   struct interp *s = create_interp();
   for (unsigned x = 0; x < 64; ++x) {
      const uint32_t expected = run_narrow_shared_reference(x);
      run_launch(s, &command, x);
      if (result != expected) {
         fprintf(stderr, "launch %u: %08x, expected %08x (narrow shared, chip %u)\n",
                 x, result, expected, dev.dev.chip);
         ++failures;
         break;
      }
   }
   destroy_interp(s);

   ralloc_free(kernel);
   pipeline->base.ops->destroy(&dev.vk, &pipeline->base, NULL);
   vk_common_DestroyShaderModule(hk_device_to_handle(&dev), module, NULL);
}

/* Verify pure-triangle recursive closest-hit in continuation mode preserves
 * parent barycentrics across a nested trace that hits a different triangle. */
static void
check_recursive_barycentrics(void)
{
   static const uint32_t code[5] = {SpvMagicNumber, 0x00010400, 0, 1, 0};

   memset(&test, 0, sizeof(test));
   test.recursive_bary = true;

   VkShaderModule module;
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(code), .pCode = code,
   };
   CHECK(vk_common_CreateShaderModule(hk_device_to_handle(&dev), &module_info,
                                      NULL, &module) == VK_SUCCESS);
   const uint32_t none = VK_SHADER_UNUSED_KHR;
   const VkPipelineShaderStageCreateInfo stages[] = {
      STAGE(RAYGEN, "0"), STAGE(CLOSEST_HIT, "0"), STAGE(MISS, "0"),
   };
   const VkRayTracingShaderGroupCreateInfoKHR groups[] = {
      GROUP(GENERAL, 0, none, none, none),
      GROUP(TRIANGLES_HIT_GROUP, none, 1, none, none),
      GROUP(GENERAL, 2, none, none, none),
   };
   const VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = ARRAY_SIZE(stages), .pStages = stages,
      .groupCount = ARRAY_SIZE(groups), .pGroups = groups,
      .maxPipelineRayRecursionDepth = 4,
      .layout = vk_pipeline_layout_to_handle(layout),
   };
   VkPipeline handle;
   kernel = NULL;
   CHECK(hk_CreateRayTracingPipelinesKHR(hk_device_to_handle(&dev), VK_NULL_HANDLE,
                                         VK_NULL_HANDLE, 1, &info, NULL,
                                         &handle) == VK_SUCCESS);
   CHECK(kernel);
   nir_validate_shader(kernel, "recursive barycentrics");

   struct hk_ray_tracing_pipeline *pipeline =
      hk_ray_tracing_pipeline_from_handle(handle);
   uint8_t records[ARRAY_SIZE(groups)][64] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(groups); ++i)
      memcpy(records[i], &pipeline->groups[i].handle,
             sizeof(pipeline->groups[i].handle));
   const VkTraceRaysIndirectCommand2KHR command = {
      .raygenShaderRecordAddress = (uintptr_t)records[0],
      .raygenShaderRecordSize = 64,
      .missShaderBindingTableAddress = (uintptr_t)records[2],
      .missShaderBindingTableSize = 64,
      .missShaderBindingTableStride = 64,
      .hitShaderBindingTableAddress = (uintptr_t)records[1],
      .hitShaderBindingTableSize = 64,
      .hitShaderBindingTableStride = 64,
      .width = 1024, .height = 4, .depth = 1,
   };

   struct interp *s = create_interp();
   for (unsigned x = 0; x < 64; ++x) {
      const uint32_t expected = run_recursive_bary_trace(0, x * 11u + 3u);
      run_launch(s, &command, x);
      if (result != expected) {
         fprintf(stderr, "launch %u: %08x, expected %08x (recursive bary, chip %u)\n",
                 x, result, expected, dev.dev.chip);
         ++failures;
         break;
      }
   }
   destroy_interp(s);

   ralloc_free(kernel);
   pipeline->base.ops->destroy(&dev.vk, &pipeline->base, NULL);
   vk_common_DestroyShaderModule(hk_device_to_handle(&dev), module, NULL);
}

static void VKAPI_CALL
get_properties(VkPhysicalDevice physical, VkPhysicalDeviceProperties *props)
{
   memset(props, 0, sizeof(*props));
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   instance.vk.app_info.api_version = VK_API_VERSION_1_4;
   pdev.vk.instance = &instance.vk;
   dev.vk.physical = &pdev.vk;
   dev.dev.chip = AGX_CHIP_G17C;
   dev.m5_native_as = true;
   dev.vk.alloc = *vk_default_allocator();
   dev.vk.robustness_state = (struct vk_pipeline_robustness_state){
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
   };
   dev.vk.enabled_features.rayTracingPipeline = true;
   dev.vk.enabled_features.shaderInt64 = true;
   pdev.vk.supported_features = dev.vk.enabled_features;
   pdev.vk.dispatch_table.GetPhysicalDeviceProperties = get_properties;
   pdev.vk.properties.subgroupSize = 32;
   pdev.vk.properties.minSubgroupSize = 32;
   pdev.vk.properties.maxSubgroupSize = 32;
   layout = vk_pipeline_layout_zalloc(
      &dev.vk, sizeof(*layout),
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      });
   CHECK(layout);

   for (unsigned gen1 = 0; gen1 < 2; ++gen1) {
      dev.dev.chip = gen1 ? AGX_CHIP_G17P : AGX_CHIP_G17C;
      dev.m5_native_as = !gen1;
      dev.gen1_native_rq = gen1;

      /* The older format only differs in how rays are cast. */
      for (unsigned variant = 0; variant < 8; variant += gen1 ? 7 : 1) {
         memset(&test, 0, sizeof(test));
         test.one_payload = variant & 1;
         test.wide = variant & 2;
         test.boxes = variant & 4;
         test.reports = 1;

         /* Short hit shaders are inlined at each trace site. */
         test.callee_length = 4;
         check_pipeline(256, test.boxes ? 5 : 4);

         /* Long ones share a site. */
         test.callee_length = 4000;
         check_pipeline(64, 1);
      }

      check_locals();
      check_shared_boxes();
      check_narrow_shared_site();
      check_recursive_barycentrics();

      for (unsigned null_record = 0; null_record < 2; ++null_record) {
         check_callables(1, null_record);
         check_callables(31, null_record);
      }
      for (unsigned mode = 1; mode <= 3; ++mode)
         check_deep_callables(mode);

      if (gen1)
         continue;

      /* But not if that repeats even more of raygen. */
      memset(&test, 0, sizeof(test));
      test.callee_length = 4000;
      test.raygen_length = 2000;
      check_pipeline(16, 1);
      test.raygen_length = 40000;
      check_pipeline(16, 4);
   }

   /* G18G (M6): verify per-raygen shared trace sites stay functionally
    * identical to the C reference across payload layouts and box groups. */
   dev.dev.chip = AGX_CHIP_G18G;
   dev.m5_native_as = true;
   dev.gen1_native_rq = false;
   for (unsigned variant = 0; variant < 8; ++variant) {
      memset(&test, 0, sizeof(test));
      test.one_payload = variant & 1;
      test.wide = variant & 2;
      test.boxes = variant & 4;
      test.reports = 1;

      test.callee_length = 4;
      check_pipeline(64, test.boxes ? 5 : 4);

      test.callee_length = 4000;
      check_pipeline(64, 1);
   }
   memset(&test, 0, sizeof(test));
   test.callee_length = 4000;
   test.raygen_length = 2000;
   check_pipeline(16, 1);
   test.raygen_length = 40000;
   check_pipeline(16, 4);

   dev.dev.chip = AGX_CHIP_G13G;
   dev.m5_native_as = dev.gen1_native_rq = false;
   check_software_locals();
   check_shared_boxes();

   hk_rt_device_finish(&dev);
   vk_pipeline_layout_unref(&dev.vk, layout);
   vk_object_base_finish(&dev.vk.base);
   vk_object_base_finish(&pdev.vk.base);
   glsl_type_singleton_decref();
   if (failures) {
      fprintf(stderr, "FAIL: %u kernels\n", failures);
      return 1;
   }
   puts("PASS: ray tracing kernels compute the same as the C code");
   return 0;
}
