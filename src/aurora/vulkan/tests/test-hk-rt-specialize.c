/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* What a linked pipeline knows about its shaders and trace calls must not change
 * what it computes, only how much work that is.  Runs whole ray tracing kernels
 * on the CPU, compares them to the same pipeline written in C, and counts. */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_nir_ray_tracing.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_rt_payload.h"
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

#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #x);               \
         print_test();                                                         \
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

#define OPAQUE    SpvRayFlagsOpaqueKHRMask
#define TERMINATE SpvRayFlagsTerminateOnFirstHitKHRMask
#define SKIP_CHIT SpvRayFlagsSkipClosestHitShaderKHRMask

#define NO_NULL(stage)                                                         \
   VK_PIPELINE_CREATE_RAY_TRACING_NO_NULL_##stage##_SHADERS_BIT_KHR

/* Records of the hit shader binding table. */
enum { GROUP_ANY_HIT, GROUP_CASTS, GROUP_BOX, GROUP_NULL, HIT_GROUPS };

enum presence { ABSENT, EMPTY, REAL };

struct ray {
   uint32_t flags, sbt, miss;
};

#define MAX_RAYS  4
#define MAX_LEVEL 3

/* How a shader gets from a constant, like a specialization constant, to the
 * condition of a trace or call.  From GATE_DERIVED on, that is
 *
 *    uint mode = 0;
 *    if (ON)
 *       mode = 2;
 *    if (mode == 2)
 *       trace();
 *
 * or the mode selects an element of a constant array, which is compared. */
enum gate {
   GATE_DIRECT,      /* if (ON) trace(); */
   GATE_DERIVED,
   GATE_CHAIN,       /* a mode that depends on another, and so on */
   GATE_ARRAY,
   GATE_SMALL_TABLE, /* another index into the array is dynamic */
   GATE_TABLE,       /* the same, with an array that becomes constant data */
   GATES,
};
#define CHAIN_LENGTH 5

/* Records of the callable shader binding table. */
#define CALLABLES 2

static struct test {
   unsigned depth;
   VkPipelineCreateFlags flags;
   struct ray rays[MAX_RAYS];
   unsigned ray_count;
   /* The ray flags are loaded from memory. */
   bool dynamic_flags;
   /* Raygen indexes an array in its frame. */
   bool dynamic_array;
   enum presence any_hit, closest_hit;
   /* The second miss shader does nothing. */
   bool empty_miss;
   /* There is a group for boxes, whose intersection shader never reports. */
   bool boxes;
   /* What the closest-hit shader of GROUP_CASTS casts. */
   bool casts;
   struct ray nested;
   /* But a constant turns that off, like a specialization constant could. */
   bool casts_disabled;
   /* Raygen runs the first callable shader. */
   bool calls;
   /* Raygen and the first miss shader cast a nested ray too, and the first
    * callable shader calls the second, unless a constant turns that off. */
   bool others, others_disabled;
   /* The way from all these constants to the conditions. */
   enum gate gate;
   /* Closest-hit shaders read the word nobody else reads. */
   bool reads_unused;
   /* Any-hit shader only inspects candidates (no payload/global writes). */
   bool pure_any_hit;
   /* Any-hit shader writes to a global counter instead of the payload. */
   bool ahit_global_store;
   /* Bitmask of gl_ObjectToWorldEXT / gl_WorldToObjectEXT columns loaded in
    * closest-hit. */
   uint32_t otw_col_mask;
   uint32_t wto_col_mask;
   /* Link raygen and miss shaders with hit groups from another library. */
   bool libraries;
} test;

static uint32_t ahit_side_effect;
static uint32_t test_instance_record[48] __attribute__((aligned(64)));

#define MC_MAX_GROUPS   40
#define MC_CUSTOM_INDEX 0x0013579bu
#define MC_INSTANCE_ID  0x002468acu

enum mc_kind {
   MC_NULL,
   MC_STUB,
   MC_CLUSTER_A,
   MC_CLUSTER_B,
   MC_CLUSTER_C,
   MC_CLUSTER_D,
   MC_CONT_STUB,
   MC_CONT_FULL,
};

static struct {
   bool active;
   uint32_t group_count;
   enum mc_kind kinds[MC_MAX_GROUPS];
   VkPipelineCreateFlags flags;
} mc;
static const uint32_t test_wto_words[12] = {
   0x3f800000u, 0xbf000000u, 0x3e800000u,
   0x3f400000u, 0x40000000u, 0xbe800000u,
   0x3f000000u, 0x3e800000u, 0x40400000u,
   0xc0a00000u, 0x40e00000u, 0x41200000u,
};
static const uint32_t test_otw_words[12] = {
   0x3f800000u, 0x3e800000u, 0xbf000000u,
   0x40000000u, 0x3f400000u, 0x3e000000u,
   0xbf800000u, 0x40400000u, 0x3f000000u,
   0x41200000u, 0xc0a00000u, 0x40e00000u,
};

static void
print_test(void)
{
   fprintf(stderr, "depth %u, flags %x, dynamic flags %u, dynamic array %u, "
           "any hit %u, closest hit %u, empty miss %u, boxes %u, casts %u "
           "(%x %u %u, disabled %u), calls %u, others %u (disabled %u), gate %u, "
           "reads unused %u, libraries %u, rays",
           test.depth, test.flags, test.dynamic_flags, test.dynamic_array,
           test.any_hit, test.closest_hit, test.empty_miss, test.boxes,
           test.casts, test.nested.flags, test.nested.sbt, test.nested.miss,
           test.casts_disabled, test.calls, test.others, test.others_disabled,
           test.gate, test.reads_unused, test.libraries);
   for (unsigned i = 0; i < test.ray_count; ++i) {
      fprintf(stderr, " (%x %u %u)", test.rays[i].flags, test.rays[i].sbt,
              test.rays[i].miss);
   }
   fprintf(stderr, "\n");
}

/* Payload words, by who reads them. */
enum {
   ALL,         /* everyone */
   RESULT,      /* the caller */
   UNUSED_OUT,  /* nobody: hit and miss shaders write it */
   UNUSED_IN,   /* only closest-hit shaders, if test.reads_unused */
   KEPT,        /* the caller, who also wrote it */
   FOR_MISS,    /* miss shaders */
   FOR_ANY_HIT, /* any-hit shaders */
   WORDS,
};

/* These constants are in a kernel only if it stores the word. */
#define UNUSED_OUT_MAGIC 0x0dead003u
#define UNUSED_IN_MAGIC  0x0dead001u
#define KEPT_MAGIC       0x0a11fe01u

#define TABLE 32

/* The index of the ray that a miss shader casts. */
#define MISS_INDEX 7

static uint32_t result;

/* What the reference did. */
static struct {
   /* Rays cast, and those of which only a hit or a miss matters. */
   unsigned rays, first_hits;
   /* Entries of hit and miss shaders that may cast rays. */
   unsigned casting;
   /* Entries of callable shaders. */
   unsigned calls;
} reference;

static uint32_t
mix(uint32_t h)
{
   h ^= h >> 15;
   h *= 0x2c1b3c6du;
   h ^= h >> 12;
   return h;
}

/* What a ray meets depends on its origin: up to two triangles, the closest one
 * last. */
static unsigned
triangles(uint32_t origin)
{
   const uint32_t h = mix(origin + 77);
   return h & 1 ? 1 + (h >> 1 & 1) : 0;
}

static uint32_t
primitive(uint32_t origin, unsigned candidate)
{
   return mix(mix(origin + 77) + candidate) >> 8;
}

static bool
runs_closest_hit(void)
{
   return test.closest_hit == REAL;
}

/* The array that a mode selects from, if any. */
static unsigned
gate_elements(void)
{
   return test.gate == GATE_TABLE ? 16 : test.gate >= GATE_ARRAY ? 4 : 0;
}

/* These have nothing in common that would replace the array by a formula. */
static uint32_t
gate_element(unsigned i)
{
   return mix(i + 1);
}

/* What the dynamic index into the array adds to a value of the shader. */
static uint32_t
pass_gate(uint32_t x)
{
   return test.gate >= GATE_SMALL_TABLE ? x + gate_element(x % gate_elements()) : x;
}

static uint32_t cast(const struct ray *ray, uint32_t acc, uint32_t i,
                     uint32_t level);

/* A hit or miss shader goes through a gate, to cast a ray if that is open. */
static uint32_t
recast(uint32_t x, uint32_t i, uint32_t level, bool casts)
{
   x = pass_gate(x);
   if (casts) {
      ++reference.casting;
      if (level < MAX_LEVEL && x & 3)
         x = cast(&test.nested, x, i, level + 1) + i;
   }
   return x;
}

static uint32_t
call(uint32_t x, unsigned record)
{
   ++reference.calls;
   if (record)
      return x * 13 + 5;
   x = pass_gate(x * 11 + 3);
   return test.others && !test.others_disabled ? x ^ call(x, 1) : x;
}

static void
trace(uint32_t *p, const struct ray *ray, uint32_t origin, uint32_t level)
{
   const bool skips = ray->flags & SKIP_CHIT || !runs_closest_hit();
   ++reference.rays;
   reference.first_hits += ray->flags & TERMINATE || skips;

   const bool any = test.any_hit == REAL && ray->sbt == GROUP_ANY_HIT &&
                    !(ray->flags & OPAQUE);
   const unsigned count = ray->sbt == GROUP_BOX ? 0 : triangles(origin);
   bool hit = false, terminate = false;
   uint32_t prim = 0;
   for (unsigned i = 0; i < count && !terminate; ++i) {
      const uint32_t candidate = primitive(origin, i);
      if (any) {
         if (!test.pure_any_hit && !test.ahit_global_store)
            p[ALL] += candidate ^ p[FOR_ANY_HIT];
         if (candidate & 2)
            continue;
         terminate = candidate & 4;
      }
      hit = true;
      prim = candidate;
      terminate |= !!(ray->flags & TERMINATE);
      if (skips && (!any || test.pure_any_hit))
         terminate = true;
   }

   if (!hit) {
      if (ray->miss && test.empty_miss)
         return;
      uint32_t x = (p[ALL] ^ (ray->miss ? 0x5555 : 0x1234)) + p[FOR_MISS];
      p[RESULT] = ray->miss;
      if (!ray->miss)
         x = recast(x, MISS_INDEX, level,
                    test.others && !test.others_disabled && test.depth > 1);
      p[ALL] = x;
   } else if (!skips && ray->sbt != GROUP_NULL) {
      const bool casts = ray->sbt == GROUP_CASTS;
      uint32_t x = p[ALL] * (casts ? 7 : 5) + prim;
      if (test.reads_unused)
         x ^= p[UNUSED_IN];
      u_foreach_bit(c, test.otw_col_mask) {
         for (unsigned r = 0; r < 3; ++r)
            x = x * 13 + test_otw_words[c * 3 + r];
      }
      u_foreach_bit(c, test.wto_col_mask) {
         for (unsigned r = 0; r < 3; ++r)
            x = x * 17 + test_wto_words[c * 3 + r];
      }
      p[RESULT] = prim >> 3;
      if (casts)
         x = recast(x, prim, level, test.casts && !test.casts_disabled);
      p[ALL] = x;
   }
}

/* Fill a payload, trace, and mix what comes back into acc. */
static uint32_t
cast(const struct ray *ray, uint32_t acc, uint32_t i, uint32_t level)
{
   uint32_t p[WORDS] = {
      [ALL] = acc, [RESULT] = i, [UNUSED_IN] = acc ^ UNUSED_IN_MAGIC,
      [KEPT] = acc ^ KEPT_MAGIC, [FOR_MISS] = acc + i, [FOR_ANY_HIT] = i * 5,
   };
   trace(p, ray, acc + i * 9, level);
   return acc * 31 + (p[ALL] ^ p[RESULT] ^ p[KEPT] * 3);
}

static uint32_t
run_reference(uint32_t launch)
{
   uint32_t acc = launch * 7 + 1, table[TABLE];
   for (unsigned i = 0; i < TABLE; ++i)
      table[i] = acc * (i + 3);
   for (unsigned i = 0; i < test.ray_count; ++i)
      acc = cast(&test.rays[i], acc, i, 1);
   acc = pass_gate(acc);
   if (test.others && !test.others_disabled)
      acc = cast(&test.nested, acc, MAX_RAYS, 1);
   if (test.calls)
      acc = acc * 31 + call(acc, 0);
   return test.dynamic_array ? acc ^ table[acc % TABLE] : acc;
}

static nir_def *
get(nir_builder *b, nir_variable *array, unsigned i)
{
   return nir_load_deref(
      b, nir_build_deref_array_imm(b, nir_build_deref_var(b, array), i));
}

static void
set(nir_builder *b, nir_variable *array, unsigned i, nir_def *v)
{
   nir_store_deref(
      b, nir_build_deref_array_imm(b, nir_build_deref_var(b, array), i), v, 1);
}

static nir_def *
look_up(nir_builder *b, nir_variable *array, nir_def *i)
{
   return nir_load_deref(
      b, nir_build_deref_array(b, nir_build_deref_var(b, array), i));
}

/* Whether the constant `on` is true, by way of the gate.  See pass_gate() for
 * what happens to x. */
static nir_def *
emit_gate(nir_builder *b, bool on, nir_def **x)
{
   nir_def *open = nir_ieq_imm(b, nir_imm_int(b, on), 1);
   if (test.gate == GATE_DIRECT)
      return open;

   nir_variable *array = NULL;
   if (gate_elements()) {
      array = nir_local_variable_create(
         b->impl, glsl_array_type(glsl_uint_type(), gate_elements(), 0), "modes");
      for (unsigned i = 0; i < gate_elements(); ++i)
         set(b, array, i, nir_imm_int(b, gate_element(i)));
   }

   for (unsigned i = 0; i < (test.gate == GATE_CHAIN ? CHAIN_LENGTH : 1); ++i) {
      nir_variable *mode =
         nir_local_variable_create(b->impl, glsl_uint_type(), "mode");
      nir_store_var(b, mode, nir_imm_int(b, 0), 1);
      nir_push_if(b, open);
      nir_store_var(b, mode, nir_imm_int(b, 2), 1);
      nir_pop_if(b, NULL);
      nir_def *v = nir_load_var(b, mode);
      open = array ? nir_ieq_imm(b, look_up(b, array, v), gate_element(2))
                   : nir_ieq_imm(b, v, 2);
   }
   if (test.gate >= GATE_SMALL_TABLE) {
      *x = nir_iadd(b, *x, look_up(b, array,
                                   nir_umod_imm(b, *x, gate_elements())));
   }
   return open;
}

static nir_variable *
create_payload(nir_builder *b, nir_variable_mode mode)
{
   return nir_variable_create(b->shader, mode,
                              glsl_array_type(glsl_uint_type(), WORDS, 0),
                              "payload");
}

static nir_def *
emit_cast(nir_builder *b, nir_variable *p, const struct ray *ray, nir_def *acc,
          nir_def *i, nir_def *level)
{
   set(b, p, ALL, acc);
   set(b, p, RESULT, i);
   set(b, p, UNUSED_IN, nir_ixor(b, acc, nir_imm_int(b, UNUSED_IN_MAGIC)));
   set(b, p, KEPT, nir_ixor(b, acc, nir_imm_int(b, KEPT_MAGIC)));
   set(b, p, FOR_MISS, nir_iadd(b, acc, i));
   set(b, p, FOR_ANY_HIT, nir_imul_imm(b, i, 5));

   nir_def *flags = nir_imm_int(b, ray->flags);
   if (test.dynamic_flags) {
      flags = nir_load_global(b, 1, 32,
                              nir_imm_int64(b, (uintptr_t)&ray->flags));
   }
   nir_trace_ray(b, nir_imm_int64(b, 0x100000000ull), flags,
                 nir_imm_int(b, ray->sbt == GROUP_BOX ? 0x7f : 0xff),
                 nir_imm_int(b, ray->sbt), nir_imm_int(b, 0),
                 nir_imm_int(b, ray->miss),
                 nir_vec3(b, nir_iadd(b, acc, nir_imul_imm(b, i, 9)), level,
                          nir_imm_int(b, 0)),
                 nir_imm_float(b, 0.001f), nir_imm_vec3(b, 0.f, 0.f, 1.f),
                 nir_imm_float(b, 100.f), &nir_build_deref_var(b, p)->def);

   nir_def *v = nir_ixor(b, nir_ixor(b, get(b, p, ALL), get(b, p, RESULT)),
                         nir_imul_imm(b, get(b, p, KEPT), 3));
   return nir_iadd(b, nir_imul_imm(b, acc, 31), v);
}

/* recast().  Without `exists`, the shader has no trace behind the gate. */
static nir_def *
emit_recast(nir_builder *b, nir_def *x, nir_def *i, bool exists, bool disabled)
{
   nir_def *open = emit_gate(b, !disabled, &x);
   if (!exists)
      return x;

   nir_variable *q = create_payload(b, nir_var_shader_call_data_out);
   nir_def *before = x;
   nir_if *enabled = nir_push_if(b, open);
   nir_def *level = nir_channel(b, nir_load_ray_world_origin(b), 1);
   nir_push_if(b, nir_iand(b, nir_ult_imm(b, level, MAX_LEVEL),
                           nir_test_mask(b, x, 3)));
   nir_def *y = nir_iadd(b, i, emit_cast(b, q, &test.nested, x, i,
                                         nir_iadd_imm(b, level, 1)));
   nir_pop_if(b, NULL);
   x = nir_if_phi(b, y, x);
   nir_pop_if(b, enabled);
   return nir_if_phi(b, x, before);
}

static nir_def *
emit_call(nir_builder *b, nir_def *x, unsigned record)
{
   nir_variable *data = nir_variable_create(
      b->shader, nir_var_shader_call_data_out, glsl_uint_type(), "data");
   nir_store_var(b, data, x, 1);
   nir_execute_callable(b, nir_imm_int(b, record),
                        &nir_build_deref_var(b, data)->def);
   return nir_load_var(b, data);
}

static void
emit_callable(nir_builder *b, unsigned record)
{
   nir_variable *data = nir_variable_create(
      b->shader, nir_var_shader_call_data_in, glsl_uint_type(), "data");
   nir_def *x = nir_load_var(b, data);
   if (record) {
      x = nir_iadd_imm(b, nir_imul_imm(b, x, 13), 5);
   } else {
      x = nir_iadd_imm(b, nir_imul_imm(b, x, 11), 3);
      nir_def *open = emit_gate(b, !test.others_disabled, &x);
      if (test.others) {
         nir_push_if(b, open);
         nir_def *y = nir_ixor(b, x, emit_call(b, x, 1));
         nir_pop_if(b, NULL);
         x = nir_if_phi(b, y, x);
      }
   }
   nir_store_var(b, data, x, 1);
}

static void
emit_raygen(nir_builder *b)
{
   nir_variable *p = create_payload(b, nir_var_shader_call_data_out);
   nir_def *acc = nir_iadd_imm(
      b, nir_imul_imm(b, nir_channel(b, nir_load_ray_launch_id(b), 0), 7), 1);

   nir_variable *table = NULL;
   if (test.dynamic_array) {
      table = nir_local_variable_create(
         b->impl, glsl_array_type(glsl_uint_type(), TABLE, 0), "table");
      for (unsigned i = 0; i < TABLE; ++i)
         set(b, table, i, nir_imul_imm(b, acc, i + 3));
   }
   for (unsigned i = 0; i < test.ray_count; ++i) {
      acc = emit_cast(b, p, &test.rays[i], acc, nir_imm_int(b, i),
                      nir_imm_int(b, 1));
   }
   nir_def *open = emit_gate(b, !test.others_disabled, &acc);
   if (test.others) {
      nir_push_if(b, open);
      nir_def *v = emit_cast(b, p, &test.nested, acc, nir_imm_int(b, MAX_RAYS),
                             nir_imm_int(b, 1));
      nir_pop_if(b, NULL);
      acc = nir_if_phi(b, v, acc);
   }
   if (test.calls)
      acc = nir_iadd(b, nir_imul_imm(b, acc, 31), emit_call(b, acc, 0));
   if (table)
      acc = nir_ixor(b, acc, look_up(b, table, nir_umod_imm(b, acc, TABLE)));
   nir_store_global(b, acc, nir_imm_int64(b, (uintptr_t)&result), .align_mul = 4);
}

static void
emit_callee(nir_builder *b, mesa_shader_stage stage, unsigned which)
{
   /* The box shader decides against each hit. */
   if (stage == MESA_SHADER_INTERSECTION)
      return;

   nir_variable *p = create_payload(b, nir_var_shader_call_data_in);
   nir_def *x = get(b, p, ALL);
   if (stage == MESA_SHADER_MISS) {
      if (which && test.empty_miss)
         return;
      x = nir_iadd(b, nir_ixor(b, x, nir_imm_int(b, which ? 0x5555 : 0x1234)),
                   get(b, p, FOR_MISS));
      set(b, p, RESULT, nir_imm_int(b, which));
      if (!which) {
         /* At depth 1, only a ray that is turned off is valid here. */
         x = emit_recast(b, x, nir_imm_int(b, MISS_INDEX),
                         test.others && (test.depth > 1 || test.others_disabled),
                         test.others_disabled);
      }
   } else if (stage == MESA_SHADER_ANY_HIT) {
      if (test.any_hit == EMPTY)
         return;
      nir_def *prim = nir_load_primitive_id(b);
      if (test.pure_any_hit) {
         /* Read payload and use a local temp without mutating payload or
          * global memory: still pure for TerminateOnFirstHitKHR promotion. */
         nir_variable *tmp =
            nir_local_variable_create(b->impl, glsl_uint_type(), "tmp");
         nir_store_var(b, tmp, nir_ixor(b, prim, get(b, p, FOR_ANY_HIT)), 1);
         (void)nir_load_var(b, tmp);
      } else if (test.ahit_global_store) {
         nir_store_global(b, prim,
                          nir_imm_int64(b, (uintptr_t)&ahit_side_effect),
                          .align_mul = 4);
      } else {
         set(b, p, ALL,
             nir_iadd(b, x, nir_ixor(b, prim, get(b, p, FOR_ANY_HIT))));
      }
      nir_push_if(b, nir_test_mask(b, prim, 2));
      nir_ignore_ray_intersection(b);
      nir_jump(b, nir_jump_halt);
      nir_pop_if(b, NULL);
      nir_push_if(b, nir_test_mask(b, prim, 4));
      nir_terminate_ray(b);
      nir_jump(b, nir_jump_halt);
      nir_pop_if(b, NULL);
      return;
   } else {
      if (test.closest_hit == EMPTY)
         return;
      const bool casts = which == GROUP_CASTS;
      nir_def *prim = nir_load_primitive_id(b);
      x = nir_iadd(b, nir_imul_imm(b, x, casts ? 7 : 5), prim);
      if (test.reads_unused)
         x = nir_ixor(b, x, get(b, p, UNUSED_IN));
      u_foreach_bit(c, test.otw_col_mask) {
         nir_def *col = nir_load_ray_object_to_world(b, .column = c);
         for (unsigned r = 0; r < 3; ++r)
            x = nir_iadd(b, nir_imul_imm(b, x, 13), nir_channel(b, col, r));
      }
      u_foreach_bit(c, test.wto_col_mask) {
         nir_def *col = nir_load_ray_world_to_object(b, .column = c);
         for (unsigned r = 0; r < 3; ++r)
            x = nir_iadd(b, nir_imul_imm(b, x, 17), nir_channel(b, col, r));
      }
      set(b, p, RESULT, nir_ushr_imm(b, prim, 3));
      if (casts)
         x = emit_recast(b, x, prim, test.casts, test.casts_disabled);
   }
   set(b, p, UNUSED_OUT, nir_ixor(b, x, nir_imm_int(b, UNUSED_OUT_MAGIC)));
   set(b, p, ALL, x);
}

VkResult __wrap_vk_pipeline_shader_stage_to_nir(
   struct vk_device *dev, VkPipelineCreateFlags2KHR flags,
   const VkPipelineShaderStageCreateInfo *stage,
   const struct spirv_to_nir_options *spirv_options,
   const nir_shader_compiler_options *nir_options, void *ctx, nir_shader **out);

static void emit_mc_stage(nir_builder *b, mesa_shader_stage stage,
                          unsigned which);

VkResult
__wrap_vk_pipeline_shader_stage_to_nir(
   struct vk_device *vk_dev, VkPipelineCreateFlags2KHR flags,
   const VkPipelineShaderStageCreateInfo *info,
   const struct spirv_to_nir_options *spirv_options,
   const nir_shader_compiler_options *nir_options, void *ctx, nir_shader **out)
{
   const mesa_shader_stage stage = vk_to_mesa_shader_stage(info->stage);
   nir_builder b = nir_builder_init_simple_shader(stage, nir_options, "stage");
   if (mc.active) {
      emit_mc_stage(&b, stage, (unsigned)strtoul(info->pName, NULL, 10));
   } else if (stage == MESA_SHADER_RAYGEN) {
      emit_raygen(&b);
   } else if (stage == MESA_SHADER_CALLABLE) {
      emit_callable(&b, info->pName[0] - '0');
   } else {
      emit_callee(&b, stage, info->pName[0] - '0');
   }
   nir_validate_shader(b.shader, "specialize fixture");
   ralloc_steal(ctx, b.shader);
   *out = b.shader;
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------ */
/* NIR interpreter                                                           */
/* ------------------------------------------------------------------------ */

static nir_shader *kernel;

/* What the kernel did. */
struct counts {
   unsigned instrs, iterations, scratch_words, candidates, first_hits, rays;
   unsigned committed_prim_loads, committed_bary_loads, committed_geo_loads;
};

struct interp {
   nir_const_value (*vals)[NIR_MAX_VEC_COMPONENTS];
   uint8_t scratch[16384];
   struct hk_root_descriptor_table root;
   uint32_t workgroup[3], local_index;
   const nir_block *prev;
   nir_jump_type jump;
   bool jumping;
   unsigned loops;
   struct counts counts;

   /* The ray in flight. */
   uint32_t origin, flags;
   unsigned candidate, candidates, committed;
   uint32_t committed_primitive;
   uint32_t mc_geo, mc_bary_u, mc_bary_v, mc_tmax;
   bool mc_front;
   bool box;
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
      s->flags = as_uint(s, intr->src[2]);
      s->origin = value(s, intr->src[4])[0].u32;
      s->box = as_uint(s, intr->src[3]) == 0x7f;
      s->counts.rays++;
      s->counts.first_hits += !!(s->flags & TERMINATE);

      if (mc.active) {
         s->candidate = UINT32_MAX;
         s->candidates = 0;
         s->committed = 1;
         s->mc_geo = s->origin;
         s->committed_primitive = mix(s->origin + 17) & 0xffffu;
         s->mc_bary_u = 0x3e800000u + (s->origin & 0xffu) * 0x100u;
         s->mc_bary_v = 0x3e000000u + ((s->origin * 3u) & 0xffu) * 0x100u;
         s->mc_tmax = 0x40000000u + (s->origin & 0x7fu) * 0x200u;
         s->mc_front = (s->origin & 1u) == 0;
         break;
      }

      unsigned count = s->box ? 1 : triangles(s->origin);
      if (s->flags & (s->box ? SpvRayFlagsSkipAABBsKHRMask
                             : SpvRayFlagsSkipTrianglesKHRMask))
         count = 0;
      s->candidate = UINT32_MAX;
      s->candidates = count;
      s->committed = 0;
      if (!s->box && count && s->flags & OPAQUE) {
         s->candidates = 0;
         s->committed = 1;
         /* Any hit is not the closest hit. */
         s->committed_primitive =
            primitive(s->origin, s->flags & TERMINATE ? 0 : count - 1);
      }
      break;
   }
   case nir_intrinsic_rq_proceed:
      dest[0].b = ++s->candidate < s->candidates;
      s->counts.candidates += dest[0].b;
      break;
   case nir_intrinsic_rq_confirm_intersection:
      CHECK(s->candidate < s->candidates && !s->box);
      s->committed = 1;
      s->committed_primitive = primitive(s->origin, s->candidate);
      if (s->flags & TERMINATE)
         s->candidates = 0;
      break;
   case nir_intrinsic_rq_generate_intersection:
      CHECK(!"no shader reports a hit");
      break;
   case nir_intrinsic_rq_terminate:
      s->candidates = 0;
      break;
   case nir_intrinsic_rq_load: {
      const bool committed = nir_intrinsic_committed(intr);
      memset(dest, 0, sizeof(*dest) * intr->def.num_components);
      switch (nir_intrinsic_ray_query_value(intr)) {
      case nir_ray_query_value_intersection_type:
         dest[0].u32 = committed ? s->committed : s->box;
         break;
      case nir_ray_query_value_intersection_primitive_index:
         if (committed)
            s->counts.committed_prim_loads++;
         dest[0].u32 = committed ? s->committed_primitive
                                 : primitive(s->origin, s->candidate);
         break;
      case nir_ray_query_value_intersection_geometry_index:
         if (committed)
            s->counts.committed_geo_loads++;
         dest[0].u32 = mc.active ? s->mc_geo : 0;
         break;
      case nir_ray_query_value_intersection_barycentrics:
         if (committed)
            s->counts.committed_bary_loads++;
         if (mc.active) {
            dest[0].u32 = s->mc_bary_u;
            dest[1].u32 = s->mc_bary_v;
         }
         break;
      case nir_ray_query_value_intersection_front_face:
         dest[0].b = mc.active ? s->mc_front : false;
         break;
      case nir_ray_query_value_intersection_instance_custom_index:
         dest[0].u32 = mc.active ? MC_CUSTOM_INDEX : 0;
         break;
      case nir_ray_query_value_intersection_instance_id:
         dest[0].u32 = mc.active ? MC_INSTANCE_ID : 0;
         break;
      case nir_ray_query_value_intersection_t:
         if (mc.active)
            dest[0].u32 = s->mc_tmax;
         else
            dest[0].f32 = committed && !s->committed ? 100.0f : 1.0f;
         break;
      case nir_ray_query_value_intersection_instance_address:
         dest[0].u64 = (uintptr_t)test_instance_record;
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
   case nir_intrinsic_load_constant: {
      const uint64_t offset = as_uint(s, intr->src[0]);
      CHECK(offset + intr->def.num_components * intr->def.bit_size / 8 <=
            nir_intrinsic_range(intr));
      CHECK(nir_intrinsic_base(intr) + nir_intrinsic_range(intr) <=
            kernel->constant_data_size);
      move((uint8_t *)kernel->constant_data + nir_intrinsic_base(intr) + offset,
           dest, intr->def.bit_size, comps, false);
      break;
   }
   case nir_intrinsic_store_global:
      move((void *)(uintptr_t)as_uint(s, intr->src[1]), value(s, intr->src[0]),
           intr->src[0].ssa->bit_size, nir_intrinsic_write_mask(intr), true);
      break;
   case nir_intrinsic_load_scratch:
      CHECK(as_uint(s, intr->src[0]) + 128 <= sizeof(s->scratch));
      move(s->scratch + as_uint(s, intr->src[0]), dest, intr->def.bit_size,
           comps, false);
      s->counts.scratch_words +=
         DIV_ROUND_UP(intr->def.num_components * intr->def.bit_size, 32);
      break;
   case nir_intrinsic_store_scratch: {
      const unsigned mask = nir_intrinsic_write_mask(intr);
      CHECK(as_uint(s, intr->src[1]) + 128 <= sizeof(s->scratch));
      move(s->scratch + as_uint(s, intr->src[1]), value(s, intr->src[0]),
           intr->src[0].ssa->bit_size, mask, true);
      s->counts.scratch_words +=
         DIV_ROUND_UP(util_bitcount(mask) * intr->src[0].ssa->bit_size, 32);
      break;
   }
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
      memcpy(phis[count++],
             value(s, nir_phi_get_src_from_block(phi, (nir_block *)s->prev)->src),
             sizeof(phis[0]));
   }
   count = 0;
   nir_foreach_phi(phi, block)
      memcpy(s->vals[phi->def.index], phis[count++], sizeof(phis[0]));

   s->prev = block;
   nir_foreach_instr(instr, block) {
      s->counts.instrs += instr->type == nir_instr_type_alu ||
                          instr->type == nir_instr_type_intrinsic;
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
            /* The scheduler of a kernel with continuations is the only loop
             * that is not in another one. */
            s->counts.iterations += !s->loops;
            s->loops++;
            run_list(s, &loop->body);
            s->loops--;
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
   CHECK(!kernel);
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

/* Whether some instruction has this constant. */
static bool
kernel_has(uint32_t constant)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(kernel)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_load_const)
            continue;
         nir_load_const_instr *load = nir_instr_as_load_const(instr);
         for (unsigned c = 0; c < load->def.num_components; ++c) {
            if (load->def.bit_size == 32 && load->value[c].u32 == constant)
               return true;
         }
      }
   }
   return false;
}

struct outcome {
   struct counts counts;
   /* Static instructions of the kernel. */
   unsigned size;
   unsigned global_vec4_loads, global_vec3_loads;
   unsigned committed_prim_loads;
   bool stores_unused_out, stores_unused_in, stores_kept;
};

#define LAUNCHES 64

static void
destroy(VkPipeline handle)
{
   struct hk_ray_tracing_pipeline *p = hk_ray_tracing_pipeline_from_handle(handle);
   p->base.ops->destroy(&dev.vk, &p->base, NULL);
}

static VkPipeline
create(const VkRayTracingPipelineCreateInfoKHR *info)
{
   VkPipeline handle;
   CHECK(hk_CreateRayTracingPipelinesKHR(hk_device_to_handle(&dev), VK_NULL_HANDLE,
                                         VK_NULL_HANDLE, 1, info, NULL,
                                         &handle) == VK_SUCCESS);
   return handle;
}

static struct outcome
run_kernel(VkPipeline handle)
{
   CHECK(kernel);
   nir_validate_shader(kernel, "ray tracing kernel");

   const struct hk_ray_tracing_pipeline *pipeline =
      hk_ray_tracing_pipeline_from_handle(handle);
   uint8_t records[3 + HIT_GROUPS][64] = {0}, callables[CALLABLES][64] = {0};
   /* The groups of callable shaders are the last ones. */
   const unsigned first_callable =
      pipeline->group_count - (test.calls ? CALLABLES : 0);
   CHECK(first_callable <= ARRAY_SIZE(records));
   for (unsigned i = 0; i < pipeline->group_count; ++i) {
      memcpy(i < first_callable ? records[i] : callables[i - first_callable],
             &pipeline->groups[i].handle, sizeof(pipeline->groups[i].handle));
   }
   const VkTraceRaysIndirectCommand2KHR command = {
      .raygenShaderRecordAddress = (uintptr_t)records[0],
      .raygenShaderRecordSize = 64,
      .missShaderBindingTableAddress = (uintptr_t)records[1],
      .missShaderBindingTableSize = 128, .missShaderBindingTableStride = 64,
      .hitShaderBindingTableAddress = (uintptr_t)records[3],
      .hitShaderBindingTableSize = HIT_GROUPS * 64, .hitShaderBindingTableStride = 64,
      .callableShaderBindingTableAddress = (uintptr_t)callables,
      .callableShaderBindingTableSize = sizeof(callables),
      .callableShaderBindingTableStride = 64,
      .width = 1024, .height = 4, .depth = 1,
   };

   struct outcome outcome = {
      .stores_unused_out = kernel_has(UNUSED_OUT_MAGIC),
      .stores_unused_in = kernel_has(UNUSED_IN_MAGIC),
      .stores_kept = kernel_has(KEPT_MAGIC),
   };
   nir_function_impl *impl = nir_shader_get_entrypoint(kernel);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         outcome.size += instr->type == nir_instr_type_alu ||
                         instr->type == nir_instr_type_intrinsic;
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global &&
                intr->def.bit_size == 32) {
               if (intr->def.num_components == 4 &&
                   nir_intrinsic_align_mul(intr) >= 16)
                  outcome.global_vec4_loads++;
               else if (intr->def.num_components == 3)
                  outcome.global_vec3_loads++;
            } else if (intr->intrinsic == nir_intrinsic_rq_load &&
                       nir_intrinsic_committed(intr) &&
                       nir_intrinsic_ray_query_value(intr) ==
                          nir_ray_query_value_intersection_primitive_index) {
               outcome.committed_prim_loads++;
            }
         }
      }
   }

   nir_index_ssa_defs(impl);
   struct interp *s = calloc(1, sizeof(*s));
   CHECK(s);
   s->vals = calloc(impl->ssa_alloc, sizeof(*s->vals));
   CHECK(s->vals);
   memset(&reference, 0, sizeof(reference));
   for (unsigned x = 0; x < LAUNCHES; ++x) {
      memset(s->scratch, 0xa5, sizeof(s->scratch));
      memset(s->vals, 0xa5, impl->ssa_alloc * sizeof(*s->vals));
      s->root.cs.trace_rays_addr = (uintptr_t)&command;
      s->workgroup[0] = x / 8;
      s->local_index = x % 8;
      s->jumping = false;
      result = 0;
      run_list(s, &impl->body);
      const uint32_t expected = run_reference(x);
      if (result != expected) {
         fprintf(stderr, "launch %u: %08x, expected %08x\n", x, result, expected);
         print_test();
         abort();
      }
   }
   outcome.counts = s->counts;
   CHECK(s->counts.rays == reference.rays);
   free(s->vals);
   free(s);
   ralloc_free(kernel);
   kernel = NULL;
   return outcome;
}

/* A library with the raygen and miss shaders of a test. */
static struct {
   VkPipeline pipeline;
   struct test test;
} callers;

static bool
same_callers(const struct test *a, const struct test *b)
{
   return callers.pipeline && a->depth == b->depth && a->flags == b->flags &&
          a->ray_count == b->ray_count && a->dynamic_flags == b->dynamic_flags &&
          a->dynamic_array == b->dynamic_array &&
          a->empty_miss == b->empty_miss && a->calls == b->calls &&
          a->others == b->others && a->others_disabled == b->others_disabled &&
          a->gate == b->gate &&
          !memcmp(&a->nested, &b->nested, sizeof(a->nested)) &&
          !memcmp(a->rays, b->rays, sizeof(a->rays));
}

static void
destroy_callers(void)
{
   if (callers.pipeline)
      destroy(callers.pipeline);
   callers.pipeline = VK_NULL_HANDLE;
}

/* Build the pipeline that `test` describes, and compare it to the reference. */
static struct outcome
check_pipeline(void)
{
   static const uint32_t code[5] = {SpvMagicNumber, 0x00010400, 0, 1, 0};

   VkShaderModule module;
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(code), .pCode = code,
   };
   CHECK(vk_common_CreateShaderModule(hk_device_to_handle(&dev), &module_info,
                                      NULL, &module) == VK_SUCCESS);
   const uint32_t none = VK_SHADER_UNUSED_KHR;
   VkPipelineShaderStageCreateInfo stages[7 + CALLABLES];
   VkRayTracingShaderGroupCreateInfoKHR groups[3 + HIT_GROUPS + CALLABLES];
   unsigned stage_count = 0, group_count = 0;
#define STAGE(bit, name) (stages[stage_count] = (VkPipelineShaderStageCreateInfo){ \
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,            \
      .stage = VK_SHADER_STAGE_##bit##_BIT_KHR, .module = module, .pName = name}, \
      stage_count++)
#define GROUP(kind, general, chit, ahit, isec) (groups[group_count++] =        \
   (VkRayTracingShaderGroupCreateInfoKHR){                                     \
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,     \
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_##kind##_KHR,                   \
      .generalShader = general, .closestHitShader = chit, .anyHitShader = ahit, \
      .intersectionShader = isec})
   const uint32_t raygen = STAGE(RAYGEN, "0");
   const uint32_t miss_0 = STAGE(MISS, "0");
   const uint32_t miss_1 = STAGE(MISS, "1");
   GROUP(GENERAL, raygen, none, none, none);
   GROUP(GENERAL, miss_0, none, none, none);
   GROUP(GENERAL, miss_1, none, none, none);
   const unsigned first_hit_stage = stage_count, first_hit_group = group_count;

   uint32_t chits[] = {none, none}, ahit = none;
   if (test.closest_hit != ABSENT) {
      chits[0] = STAGE(CLOSEST_HIT, "0");
      chits[1] = STAGE(CLOSEST_HIT, "1");
   }
   if (test.any_hit != ABSENT)
      ahit = STAGE(ANY_HIT, "0");
   GROUP(TRIANGLES_HIT_GROUP, none, chits[0], ahit, none);
   GROUP(TRIANGLES_HIT_GROUP, none, chits[1], none, none);
   if (test.boxes) {
      const uint32_t isec = STAGE(INTERSECTION, "0");
      GROUP(PROCEDURAL_HIT_GROUP, none, chits[0], none, isec);
      GROUP(TRIANGLES_HIT_GROUP, none, none, none, none);
   }
   if (test.calls) {
      const uint32_t callable_0 = STAGE(CALLABLE, "0");
      const uint32_t callable_1 = STAGE(CALLABLE, "1");
      GROUP(GENERAL, callable_0, none, none, none);
      GROUP(GENERAL, callable_1, none, none, none);
   }

   kernel = NULL;
   const VkRayTracingPipelineInterfaceCreateInfoKHR interface = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR,
      .maxPipelineRayPayloadSize = WORDS * 4,
      .maxPipelineRayHitAttributeSize = 8,
   };
   VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .flags = test.flags,
      .stageCount = stage_count, .pStages = stages,
      .groupCount = group_count, .pGroups = groups,
      .maxPipelineRayRecursionDepth = test.depth,
      .layout = vk_pipeline_layout_to_handle(layout),
   };
   struct outcome outcome;
   if (test.libraries) {
      info.pLibraryInterface = &interface;
      info.flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;

      /* Link the raygen shader of the last pipeline again if it is the same:
       * nothing that was found out for that may stick to it. */
      if (!same_callers(&callers.test, &test)) {
         destroy_callers();
         info.stageCount = first_hit_stage;
         info.groupCount = first_hit_group;
         callers.pipeline = create(&info);
         callers.test = test;
      }

      for (unsigned i = first_hit_group; i < group_count; ++i) {
         uint32_t *indices[] = {&groups[i].generalShader,
                                &groups[i].closestHitShader,
                                &groups[i].anyHitShader,
                                &groups[i].intersectionShader};
         for (unsigned j = 0; j < ARRAY_SIZE(indices); ++j) {
            if (*indices[j] != none)
               *indices[j] -= first_hit_stage;
         }
      }
      info.stageCount = stage_count - first_hit_stage;
      info.pStages = stages + first_hit_stage;
      info.groupCount = group_count - first_hit_group;
      info.pGroups = groups + first_hit_group;
      const VkPipeline hits = create(&info);

      /* A library does not know what it will be linked with. */
      CHECK(!kernel);

      const VkPipeline parts[] = {callers.pipeline, hits};
      const VkPipelineLibraryCreateInfoKHR libraries = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
         .libraryCount = ARRAY_SIZE(parts), .pLibraries = parts,
      };
      info.flags &= ~VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
      info.stageCount = info.groupCount = 0;
      info.pLibraryInfo = &libraries;
      const VkPipeline linked = create(&info);
      outcome = run_kernel(linked);
      destroy(linked);
      destroy(hits);
   } else {
      const VkPipeline handle = create(&info);
      outcome = run_kernel(handle);
      destroy(handle);
   }
   vk_common_DestroyShaderModule(hk_device_to_handle(&dev), module, NULL);
   return outcome;
}

static struct outcome
report(const char *name)
{
   const struct outcome o = check_pipeline();
   const float n = LAUNCHES;
   printf("%-34s depth %u: size %5u | per launch: %7.1f instrs, %5.1f iterations, "
          "%6.1f scratch words, %4.2f candidates, %4.2f of %4.2f rays first-hit\n",
          name, test.depth, o.size, o.counts.instrs / n, o.counts.iterations / n,
          o.counts.scratch_words / n, o.counts.candidates / n,
          o.counts.first_hits / n, o.counts.rays / n);
   return o;
}

/* The trace and the resume of each ray, the start, the end, hit and miss shaders
 * that cast rays, but no others, and the start and the resume of each call. */
static void
check_iterations(const struct outcome *o)
{
   if (test.depth > 1) {
      CHECK(o->counts.iterations <=
            2 * reference.rays + reference.casting + 2 * reference.calls +
            2 * LAUNCHES);
   }
}

static void
reset(unsigned depth)
{
   memset(&test, 0, sizeof(test));
   test.depth = depth;
   test.closest_hit = REAL;
   test.ray_count = 3;
   test.rays[1] = (struct ray){.sbt = GROUP_CASTS, .miss = 1};
   test.rays[2] = (struct ray){.sbt = GROUP_ANY_HIT, .miss = 1};
}

static void
set_flags(uint32_t flags)
{
   for (unsigned i = 0; i < test.ray_count; ++i)
      test.rays[i].flags = flags;
}

static void
check_counts(unsigned depth)
{
   struct outcome o;

   reset(depth);
   test.any_hit = REAL;
   o = report("any-hit shader");
   check_iterations(&o);
   CHECK(o.counts.candidates && !o.counts.first_hits && o.stores_kept);

   /* Impure any-hit shaders (payload or global stores) must never promote
    * SkipClosestHitShader rays to TerminateOnFirstHitKHR. */
   reset(depth);
   test.any_hit = REAL;
   set_flags(SKIP_CHIT);
   const struct outcome impure_skip = report("impure any-hit, skip chit");
   check_iterations(&impure_skip);
   CHECK(!impure_skip.counts.first_hits);

   reset(depth);
   test.any_hit = REAL;
   test.ahit_global_store = true;
   set_flags(SKIP_CHIT);
   o = report("global-store any-hit, skip chit");
   check_iterations(&o);
   CHECK(!o.counts.first_hits);

   /* Pure cutout any-hit shaders (read-only + local temp + ignore/terminate)
    * promote SkipClosestHitShader and no-CHIT rays to TerminateOnFirstHitKHR,
    * cutting candidate visits while matching the reference exactly. */
   reset(depth);
   test.any_hit = REAL;
   test.pure_any_hit = true;
   set_flags(SKIP_CHIT);
   o = report("pure any-hit, skip chit");
   check_iterations(&o);
   CHECK(o.counts.first_hits == o.counts.rays);
   CHECK(o.counts.candidates < impure_skip.counts.candidates);

   reset(depth);
   test.any_hit = REAL;
   test.pure_any_hit = true;
   test.closest_hit = ABSENT;
   o = report("pure any-hit, no closest-hit");
   check_iterations(&o);
   CHECK(o.counts.first_hits == o.counts.rays);

   reset(depth);
   test.any_hit = REAL;
   test.pure_any_hit = true;
   test.dynamic_flags = true;
   test.rays[0].flags = SKIP_CHIT;
   test.rays[1].flags = 0;
   test.rays[2].flags = SKIP_CHIT;
   o = report("pure any-hit, dynamic flags");
   check_iterations(&o);
   CHECK(o.counts.first_hits == reference.first_hits &&
         o.counts.first_hits < o.counts.rays);

   /* Native gl_ObjectToWorldEXT lowers to 16-byte aligned vec4 loads (3 per
    * closest-hit stage for all four columns after CSE, 1-2 for a single
    * column) with zero unaligned vec3 loads. The test pipeline has two
    * closest-hit stages. */
   reset(depth);
   test.ray_count = 1;
   test.rays[0] = (struct ray){.flags = OPAQUE, .sbt = GROUP_ANY_HIT, .miss = 0};
   test.otw_col_mask = 0xf;
   o = report("native otw full matrix");
   check_iterations(&o);
   CHECK(o.global_vec3_loads == 0);
   CHECK(o.global_vec4_loads == 6);

   test.otw_col_mask = 1u << 3;
   o = report("native otw single col 3");
   check_iterations(&o);
   CHECK(o.global_vec3_loads == 0);
   CHECK(o.global_vec4_loads == 2);

   test.otw_col_mask = 1u << 1;
   o = report("native otw single col 1");
   check_iterations(&o);
   CHECK(o.global_vec3_loads == 0);
   CHECK(o.global_vec4_loads == 4);
   /* Both closest-hit stages read primitive_id: common hit-field hoisting must
    * emit a single committed primitive_index load before the CHIT switch. */
   CHECK(o.committed_prim_loads == 1);

   /* Native gl_WorldToObjectEXT lowers to column-exact 16-byte aligned vec4
    * loads (3 per closest-hit stage for all 4 columns, 1 for col 0 or 3). */
   test.otw_col_mask = 0;
   test.wto_col_mask = 0xf;
   o = report("native wto full matrix");
   check_iterations(&o);
   CHECK(o.global_vec3_loads == 0);
   CHECK(o.global_vec4_loads == 6);
   CHECK(o.committed_prim_loads == 1);

   test.wto_col_mask = 1u << 0;
   o = report("native wto single col 0");
   check_iterations(&o);
   CHECK(o.global_vec3_loads == 0);
   CHECK(o.global_vec4_loads == 2);

   test.wto_col_mask = 1u << 3;
   o = report("native wto single col 3");
   check_iterations(&o);
   CHECK(o.global_vec3_loads == 0);
   CHECK(o.global_vec4_loads == 2);

   /* Without that, all geometry is opaque. */
   reset(depth);
   const struct outcome plain = report("no any-hit shader");
   check_iterations(&plain);
   CHECK(!plain.counts.candidates && !plain.counts.first_hits);
   CHECK(plain.stores_kept);
   CHECK(!plain.stores_unused_in && !plain.stores_unused_out);

   test.any_hit = EMPTY;
   o = report("empty any-hit shader");
   CHECK(!o.counts.candidates && o.size <= plain.size);

   /* A shadow ray only needs to know whether there is a hit. */
   reset(depth);
   set_flags(OPAQUE | SKIP_CHIT);
   const struct outcome shadow = report("shadow rays");
   check_iterations(&shadow);
   CHECK(shadow.counts.first_hits == shadow.counts.rays);
   CHECK(shadow.size < plain.size);

   test.dynamic_flags = true;
   o = report("shadow rays, dynamic flags");
   CHECK(o.counts.first_hits == o.counts.rays);

   test.rays[1].flags = OPAQUE;
   o = report("some shadow rays, dynamic flags");
   CHECK(o.counts.first_hits == reference.first_hits &&
         o.counts.first_hits < o.counts.rays);

   reset(depth);
   test.closest_hit = ABSENT;
   o = report("no closest-hit shader");
   check_iterations(&o);
   CHECK(o.counts.first_hits == o.counts.rays && o.size < plain.size);
   test.closest_hit = EMPTY;
   o = report("empty closest-hit shaders");
   CHECK(o.counts.first_hits == o.counts.rays && o.size < plain.size);

   reset(depth);
   test.empty_miss = true;
   o = report("one empty miss shader");
   check_iterations(&o);
   CHECK(o.size < plain.size);

   /* Every record has a shader. */
   reset(depth);
   test.flags = NO_NULL(MISS) | NO_NULL(CLOSEST_HIT);
   o = report("no null shaders");
   CHECK(o.size <= plain.size);

   /* Boxes that are never hit are not looked at. */
   reset(depth);
   test.boxes = true;
   test.rays[2].sbt = GROUP_BOX;
   o = report("empty intersection shader");
   CHECK(!o.counts.candidates);

   /* An access that could be to any word keeps them all. */
   reset(depth);
   test.dynamic_array = true;
   o = report("array in raygen");
   check_iterations(&o);

   if (depth == 1)
      return;

   reset(depth);
   test.casts = true;
   test.nested = (struct ray){.flags = OPAQUE | SKIP_CHIT, .miss = 1};
   o = report("shadow rays from hits");
   check_iterations(&o);
   CHECK(o.counts.first_hits == reference.first_hits);
   CHECK(!o.stores_unused_in && !o.stores_unused_out);

   test.nested = (struct ray){.sbt = GROUP_CASTS, .miss = 1};
   o = report("reflections from hits");
   check_iterations(&o);
   CHECK(!o.counts.first_hits);
   CHECK(!o.stores_unused_in && !o.stores_unused_out);

   /* Rays that are turned off cost nothing. */
   test.casts_disabled = true;
   o = report("rays from hits, disabled");
   check_iterations(&o);
   CHECK(o.size <= plain.size && !reference.casting);
}

/* However many steps lie between a constant and the condition of a trace or a
 * call: if it is off, the pipeline is created, and is what it would be without
 * that code.  If it is on, the shader still casts or calls. */
static void
check_gates(unsigned depth)
{
   static const char *const names[GATES] = {
      [GATE_DIRECT] = "constant", [GATE_DERIVED] = "derived",
      [GATE_CHAIN] = "chain", [GATE_ARRAY] = "array",
      [GATE_SMALL_TABLE] = "small table", [GATE_TABLE] = "table",
   };
   char name[64];

   for (enum gate gate = 0; gate < GATES; ++gate) {
      reset(depth);
      test.gate = gate;
      test.nested = (struct ray){.sbt = GROUP_CASTS};

      if (depth > 1) {
         snprintf(name, sizeof(name), "%s, no rays from hits", names[gate]);
         const struct outcome without = report(name);

         test.casts = test.casts_disabled = true;
         snprintf(name, sizeof(name), "%s, rays from hits off", names[gate]);
         const struct outcome off = report(name);
         check_iterations(&off);
         CHECK(off.size <= without.size && !reference.casting);

         test.casts_disabled = false;
         snprintf(name, sizeof(name), "%s, rays from hits on", names[gate]);
         const struct outcome on = report(name);
         check_iterations(&on);
         CHECK(on.counts.rays > off.counts.rays && reference.casting);
      }

      /* If hits cast rays, the other shaders are split at their calls too. */
      test.calls = true;
      for (unsigned casts = 0; casts < (depth > 1 ? 2 : 1); ++casts) {
         test.casts = casts;
         test.others = false;
         snprintf(name, sizeof(name), "%s, no others", names[gate]);
         const struct outcome without = report(name);
         check_iterations(&without);

         test.others = test.others_disabled = true;
         snprintf(name, sizeof(name), "%s, others off", names[gate]);
         const struct outcome off = report(name);
         check_iterations(&off);
         CHECK(off.size <= without.size);
         CHECK(off.counts.rays == without.counts.rays);
         CHECK(reference.calls == LAUNCHES);

         test.others_disabled = false;
         snprintf(name, sizeof(name), "%s, others on", names[gate]);
         const struct outcome on = report(name);
         check_iterations(&on);
         CHECK(on.counts.rays > off.counts.rays);
         CHECK(reference.calls == 2 * LAUNCHES);
      }
   }
}

/* The linked pipelines must differ although they share a library. */
static void
check_libraries(unsigned depth)
{
   reset(depth);
   test.libraries = true;
   set_flags(0);
   for (unsigned i = 0; i < 6; ++i) {
      /* The first raygen shader is linked without a reader of one word, then
       * with one; without closest-hit shaders, then with them; and so on. */
      test.reads_unused = i & 1;
      test.closest_hit = i == 2 ? EMPTY : REAL;
      test.any_hit = i == 4 ? REAL : ABSENT;
      const struct outcome o = check_pipeline();
      CHECK(o.stores_unused_in == (i & 1));
      CHECK(!o.stores_unused_out);
      CHECK(o.counts.first_hits == (i == 2 ? o.counts.rays : 0));
      CHECK(!!o.counts.candidates == (i == 4));
   }
}

static uint32_t
draw(uint32_t *seed, uint32_t n)
{
   *seed = mix(*seed + 0x9e3779b9u);
   return (*seed >> 4) % n;
}

static struct ray
draw_ray(uint32_t *seed)
{
   static const uint32_t flags[] = {
      0, OPAQUE, SKIP_CHIT, OPAQUE | SKIP_CHIT, TERMINATE,
      OPAQUE | TERMINATE, OPAQUE | TERMINATE | SKIP_CHIT,
   };
   return (struct ray){
      .flags = flags[draw(seed, ARRAY_SIZE(flags))],
      .sbt = draw(seed, test.boxes ? HIT_GROUPS : 2),
      .miss = draw(seed, 2),
   };
}

static void
check_random(unsigned count)
{
   uint32_t seed = 9;
   for (unsigned i = 0; i < count; ++i) {
      memset(&test, 0, sizeof(test));
      test.depth = draw(&seed, 2) ? 4 : 1;
      test.boxes = draw(&seed, 2);
      test.any_hit = draw(&seed, 3);
      test.closest_hit = draw(&seed, 4) ? REAL : draw(&seed, 2);
      test.empty_miss = draw(&seed, 2);
      test.dynamic_flags = draw(&seed, 3) == 0;
      test.dynamic_array = draw(&seed, 4) == 0;
      test.reads_unused = draw(&seed, 2);
      /* A library has at least one shader. */
      test.libraries = draw(&seed, 2) &&
         (test.boxes || test.any_hit != ABSENT || test.closest_hit != ABSENT);
      test.ray_count = 1 + draw(&seed, MAX_RAYS);
      const struct ray common = draw_ray(&seed);
      const bool alike = draw(&seed, 2);
      for (unsigned r = 0; r < test.ray_count; ++r) {
         test.rays[r] = draw_ray(&seed);
         if (alike)
            test.rays[r].flags = common.flags;
      }
      test.casts = test.depth > 1 && draw(&seed, 2);
      test.nested = draw_ray(&seed);
      test.casts_disabled = draw(&seed, 4) == 0;
      if (draw(&seed, 2))
         test.flags |= NO_NULL(MISS);
      /* GROUP_NULL has no closest-hit shader. */
      if (draw(&seed, 2) && test.closest_hit != ABSENT && !test.boxes)
         test.flags |= NO_NULL(CLOSEST_HIT);
      test.gate = i % GATES;

      const struct outcome o = check_pipeline();
      check_iterations(&o);
      if (test.any_hit != REAL) {
         CHECK(!o.counts.candidates);
         CHECK(o.counts.first_hits == reference.first_hits);
      }
   }
}

/* ------------------------------------------------------------------------ */
/* The payload analysis on its own                                           */
/* ------------------------------------------------------------------------ */

static nir_builder
begin(mesa_shader_stage stage)
{
   static const nir_shader_compiler_options options = {0};
   return nir_builder_init_simple_shader(stage, &options, "payload");
}

static nir_def *
at(nir_builder *b, bool payload, unsigned word)
{
   return payload ? nir_iadd_imm(b, nir_load_shader_call_data_offset_lvp(b), word * 4)
                  : nir_imm_int(b, word * 4);
}

static void
store_words(nir_builder *b, bool payload, unsigned word, unsigned count)
{
   nir_store_scratch(b, nir_imm_zero(b, count, 32), at(b, payload, word),
                     .align_mul = 16, .align_offset = word * 4 % 16,
                     .write_mask = BITFIELD_MASK(count));
}

static void
use_words(nir_builder *b, bool payload, unsigned word, unsigned mask)
{
   nir_def *v = nir_load_scratch(b, 4, 32, at(b, payload, word), .align_mul = 4);
   u_foreach_bit(c, mask)
      nir_store_global(b, nir_channel(b, v, c), nir_imm_int64(b, 64), .align_mul = 4);
}

static void
emit_plain_trace(nir_builder *b, nir_def *payload)
{
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *vec = nir_imm_zero(b, 3, 32);
   nir_trace_ray(b, nir_imm_int64(b, 0), zero, zero, zero, zero, zero, vec, zero,
                 vec, zero, payload);
}

/* The words that the stage stores to its frame or its payload. */
static uint32_t
stored_words(nir_shader *nir)
{
   uint32_t words = 0;
   nir_validate_shader(nir, "payload");
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_scratch)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_scalar s = nir_get_scalar(intr->src[1].ssa, 0);
         uint32_t offset = 0;
         while (nir_scalar_is_alu(s)) {
            CHECK(nir_scalar_alu_op(s) == nir_op_iadd);
            nir_scalar c = nir_scalar_chase_alu_src(s, 1);
            offset += nir_scalar_as_uint(c);
            s = nir_scalar_chase_alu_src(s, 0);
         }
         if (nir_scalar_is_const(s))
            offset += nir_scalar_as_uint(s);
         words |= nir_intrinsic_write_mask(intr) << (offset / 4);
      }
   }
   return words;
}

/* Raygen stores words 0 to 9 and passes 2 and up.  It reads word 4 later, and a
 * closest-hit shader, which stores its words 0 to 7, reads its word 1. */
static void
check_payload(bool dynamic_hit, bool dynamic_raygen, bool forwards,
              bool callable, uint32_t raygen_words, uint32_t hit_words)
{
   nir_builder raygen = begin(MESA_SHADER_RAYGEN);
   store_words(&raygen, false, 0, 4);
   store_words(&raygen, false, 4, 4);
   store_words(&raygen, false, 8, 2);
   emit_plain_trace(&raygen, nir_imm_int(&raygen, 2 * 4));
   if (callable)
      nir_execute_callable(&raygen, nir_imm_int(&raygen, 0), nir_imm_int(&raygen, 0));
   use_words(&raygen, false, 4, 0x1);
   if (dynamic_raygen) {
      nir_def *index = nir_channel(&raygen, nir_load_ray_launch_id(&raygen), 0);
      nir_def *v = nir_load_scratch(&raygen, 1, 32,
                                    nir_ishl_imm(&raygen, index, 2), .align_mul = 4);
      nir_store_global(&raygen, v, nir_imm_int64(&raygen, 64), .align_mul = 4);
   }

   nir_builder hit = begin(MESA_SHADER_CLOSEST_HIT);
   use_words(&hit, true, 0, 0x2);
   store_words(&hit, true, 0, 4);
   if (forwards)
      emit_plain_trace(&hit, nir_load_shader_call_data_offset_lvp(&hit));
   store_words(&hit, true, 4, 4);
   if (dynamic_hit) {
      nir_def *offset = nir_iadd(&hit, nir_load_shader_call_data_offset_lvp(&hit),
                                 nir_ishl_imm(&hit, nir_load_primitive_id(&hit), 2));
      nir_def *v = nir_load_scratch(&hit, 1, 32, offset, .align_mul = 4);
      nir_store_global(&hit, v, nir_imm_int64(&hit, 64), .align_mul = 4);
   }

   nir_builder call = begin(MESA_SHADER_CALLABLE);
   use_words(&call, true, 0, 0x1);
   store_words(&call, true, 0, 4);

   struct hk_rt_payload_use *use = calloc(1, sizeof(*use));
   CHECK(use);
   hk_rt_payload_gather(raygen.shader, use);
   hk_rt_payload_gather(hit.shader, use);
   if (callable)
      hk_rt_payload_gather(call.shader, use);
   hk_rt_payload_remove_dead_stores(raygen.shader, use);
   hk_rt_payload_remove_dead_stores(hit.shader, use);
   CHECK(!hk_rt_payload_remove_dead_stores(call.shader, use));
   CHECK(stored_words(raygen.shader) == raygen_words);
   CHECK(stored_words(hit.shader) == hit_words);
   CHECK(stored_words(call.shader) == 0xf);

   free(use);
   ralloc_free(raygen.shader);
   ralloc_free(hit.shader);
   ralloc_free(call.shader);
}

static void
check_payloads(void)
{
   /* Word 3 is what the hit shader reads and word 4 what comes back in its word
    * 2. The hit shader's word 1 also counts, as it reads that itself: another
    * shader could have passed it on. */
   check_payload(false, false, false, false, 0x018, 0x06);
   check_payload(false, false, true, false, 0x018, 0x06);
   /* The callable reads word 0. */
   check_payload(false, false, false, true, 0x019, 0x06);
   /* An index could mean any word of the payload, or of the frame. */
   check_payload(true, false, false, false, 0x3fc, 0xff);
   check_payload(false, true, false, false, 0x3ff, 0xff);
}

/* ------------------------------------------------------------------------ */
/* Multi-CHIT clustering, LUT remapping, and subtree hit-field hoisting      */
/* ------------------------------------------------------------------------ */

static uint32_t
mc_material_tag(unsigned sbt_idx)
{
   return 0x51000000u + sbt_idx * 0x101u;
}

static uint32_t
mc_reference(unsigned launch_x, unsigned sbt_idx, enum mc_kind kind,
             unsigned arm_idx)
{
   uint32_t x = 0x10203040u ^ (launch_x * 37u);
   if (kind == MC_NULL)
      return x;
   if (kind == MC_STUB)
      return (x ^ MC_CUSTOM_INDEX) + (0x100u + arm_idx * 17u);

   const uint32_t tag = mc_material_tag(sbt_idx);
   const uint32_t prim = mix(launch_x + 17) & 0xffffu;
   const uint32_t geo = launch_x;
   const uint32_t bu = 0x3e800000u + (launch_x & 0xffu) * 0x100u;
   const uint32_t bv = 0x3e000000u + ((launch_x * 3u) & 0xffu) * 0x100u;
   const uint32_t tmax = 0x40000000u + (launch_x & 0x7fu) * 0x200u;
   const uint32_t hk = (launch_x & 1u) == 0 ? 0xfeu : 0xffu;

   switch (kind) {
   case MC_CLUSTER_A: {
      uint32_t a = (x + tag) * 5u;
      a = (a ^ prim) + (geo << 3);
      a = (a + bu) ^ (bv * 3u);
      a = (a * 7u) + tmax + hk;
      for (unsigned c = 0; c < 3; ++c) {
         for (unsigned r = 0; r < 3; ++r)
            a = a * 11u + test_wto_words[c * 3 + r];
      }
      a ^= (0x110000u + arm_idx * 97u);
      a = ((a << 2) ^ (a >> 5)) + 0x9e3779b9u;
      return a * 13u + 7u;
   }
   case MC_CLUSTER_B: {
      uint32_t a = (geo ^ x) - (prim >> 1);
      a = (a | (bu & 0xffffu)) + (bv >> 4);
      a = (a - tag) ^ (hk << 4) ^ tmax;
      for (unsigned c = 0; c < 2; ++c) {
         for (unsigned r = 0; r < 3; ++r)
            a = (a ^ test_wto_words[c * 3 + r]) - 3u;
      }
      a += (0x220000u + arm_idx * 131u);
      return ((a >> 3) + (a & 0xfffu)) ^ 0x517cc1b7u;
   }
   case MC_CLUSTER_C: {
      uint32_t a = (tmax - x) ^ (hk * 19u);
      a = (a - bu) + (bv ^ prim) + (geo * 9u);
      a = (a ^ tag) * 17u;
      for (unsigned r = 0; r < 3; ++r)
         a = (a + test_wto_words[2 * 3 + r]) ^ 0x1357u;
      a -= (0x330000u + arm_idx * 157u);
      return (a * 23u) - (a >> 7);
   }
   case MC_CLUSTER_D: {
      uint32_t a = (hk + x) + (tmax << 1);
      a = (a & 0x7fffffffu) + (tag ^ prim) + (geo >> 1);
      a = (a + (bu ^ bv)) * 29u;
      for (unsigned r = 0; r < 3; ++r)
         a = a + (test_wto_words[3 * 3 + r] & 0xffffu);
      a ^= (0x440000u + arm_idx * 193u);
      return (a + 0x2468ace1u) * 31u;
   }
   default:
      UNREACHABLE("invalid cluster");
   }
}

static void
emit_mc_stage(nir_builder *b, mesa_shader_stage stage, unsigned which)
{
   if (stage == MESA_SHADER_RAYGEN) {
      nir_variable *p = nir_variable_create(b->shader,
                                            nir_var_shader_call_data_out,
                                            glsl_uint_type(), "mc_payload");
      nir_def *lx = nir_channel(b, nir_load_ray_launch_id(b), 0);
      nir_def *init = nir_ixor(b, nir_imm_int(b, 0x10203040u),
                               nir_imul_imm(b, lx, 37u));
      nir_store_var(b, p, init, 1);
      nir_trace_ray(b, nir_imm_int64(b, 0x100000000ull), nir_imm_int(b, OPAQUE),
                    nir_imm_int(b, 0xff), nir_imm_int(b, 0), nir_imm_int(b, 1),
                    nir_imm_int(b, 0),
                    nir_vec3(b, lx, nir_imm_int(b, 0), nir_imm_int(b, 0)),
                    nir_imm_float(b, 0.001f), nir_imm_vec3(b, 0.f, 0.f, 1.f),
                    nir_imm_float(b, 100.f), &nir_build_deref_var(b, p)->def);
      nir_store_global(b, nir_load_var(b, p),
                       nir_imm_int64(b, (uintptr_t)&result), .align_mul = 4);
      return;
   }

   if (stage == MESA_SHADER_MISS)
      return;

   CHECK(stage == MESA_SHADER_CLOSEST_HIT && which < mc.group_count);
   const enum mc_kind kind = mc.kinds[which];
   CHECK(kind != MC_NULL);

   nir_variable *p = nir_variable_create(b->shader,
                                         nir_var_shader_call_data_in,
                                         glsl_uint_type(), "mc_payload");
   nir_def *x = nir_load_var(b, p);
   if (kind == MC_STUB) {
      nir_def *custom = nir_load_ray_instance_custom_index(b);
      nir_def *out =
         nir_iadd_imm(b, nir_ixor(b, x, custom), 0x100u + which * 17u);
      nir_store_var(b, p, out, 1);
      return;
   }
   if (kind == MC_CONT_STUB) {
      nir_variable *sub = nir_variable_create(b->shader,
                                              nir_var_shader_call_data_out,
                                              glsl_uint_type(), "mc_sub");
      nir_store_var(b, sub, nir_ior_imm(b, x, 1u), 1);
      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, x, 1u), 0u));
      nir_trace_ray(b, nir_imm_int64(b, 0x100000000ull),
                    nir_imm_int(b, OPAQUE), nir_imm_int(b, 0xff),
                    nir_imm_int(b, 0), nir_imm_int(b, 1), nir_imm_int(b, 0),
                    nir_vec3(b, nir_imm_int(b, 1), nir_imm_int(b, 1),
                             nir_imm_int(b, 0)),
                    nir_imm_float(b, 0.001f), nir_imm_vec3(b, 0.f, 0.f, 1.f),
                    nir_imm_float(b, 100.f), &nir_build_deref_var(b, sub)->def);
      nir_pop_if(b, NULL);
      nir_store_var(b, p,
                    nir_iadd_imm(b, nir_ixor(b, nir_load_var(b, sub),
                                             nir_imm_int(b, 0x55aau)),
                                 which),
                    1);
      return;
   }
   if (kind == MC_CONT_FULL) {
      nir_def *geo = nir_load_ray_geometry_index(b);
      nir_def *inst_id = nir_load_instance_id(b);
      nir_def *custom = nir_load_ray_instance_custom_index(b);
      nir_variable *sub = nir_variable_create(b->shader,
                                              nir_var_shader_call_data_out,
                                              glsl_uint_type(), "mc_sub");
      nir_store_var(b, sub, nir_ior_imm(b, x, 1u), 1);
      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, x, 1u), 0u));
      nir_trace_ray(b, nir_imm_int64(b, 0x100000000ull),
                    nir_imm_int(b, OPAQUE), nir_imm_int(b, 0xff),
                    nir_imm_int(b, 0), nir_imm_int(b, 1), nir_imm_int(b, 0),
                    nir_vec3(b, nir_imm_int(b, 1), nir_imm_int(b, 1),
                             nir_imm_int(b, 0)),
                    nir_imm_float(b, 0.001f), nir_imm_vec3(b, 0.f, 0.f, 1.f),
                    nir_imm_float(b, 100.f), &nir_build_deref_var(b, sub)->def);
      nir_pop_if(b, NULL);
      nir_def *acc = nir_iadd(b, nir_iadd(b, nir_load_var(b, sub), geo),
                              inst_id);
      nir_store_var(b, p, nir_ixor(b, acc, custom), 1);
      return;
   }

   nir_variable *bary_var = nir_variable_create(
      b->shader, nir_var_ray_hit_attrib, glsl_vec2_type(), "bary");
   nir_def *out = NULL;
   switch (kind) {
   case MC_CLUSTER_A: {
      nir_def *tag =
         nir_load_global(b, 1, 32, nir_load_shader_record_ptr(b), .align_mul = 4);
      nir_def *prim = nir_load_primitive_id(b);
      nir_def *geo = nir_load_ray_geometry_index(b);
      nir_def *bary = nir_load_var(b, bary_var);
      nir_def *bu = nir_channel(b, bary, 0);
      nir_def *bv = nir_channel(b, bary, 1);
      nir_def *tmax = nir_load_ray_t_max(b);
      nir_def *hk = nir_load_ray_hit_kind(b);
      nir_def *a = nir_imul_imm(b, nir_iadd(b, x, tag), 5u);
      a = nir_iadd(b, nir_ixor(b, a, prim), nir_ishl_imm(b, geo, 3));
      a = nir_ixor(b, nir_iadd(b, a, bu), nir_imul_imm(b, bv, 3u));
      a = nir_iadd(b, nir_iadd(b, nir_imul_imm(b, a, 7u), tmax), hk);
      for (unsigned c = 0; c < 3; ++c) {
         nir_def *col = nir_load_ray_world_to_object(b, .column = c);
         for (unsigned r = 0; r < 3; ++r)
            a = nir_iadd(b, nir_imul_imm(b, a, 11u), nir_channel(b, col, r));
      }
      a = nir_ixor(b, a, nir_imm_int(b, 0x110000u + which * 97u));
      a = nir_iadd_imm(b, nir_ixor(b, nir_ishl_imm(b, a, 2), nir_ushr_imm(b, a, 5)),
                       0x9e3779b9u);
      out = nir_iadd_imm(b, nir_imul_imm(b, a, 13u), 7u);
      break;
   }
   case MC_CLUSTER_B: {
      nir_def *geo = nir_load_ray_geometry_index(b);
      nir_def *prim = nir_load_primitive_id(b);
      nir_def *bary = nir_load_var(b, bary_var);
      nir_def *bu = nir_channel(b, bary, 0);
      nir_def *bv = nir_channel(b, bary, 1);
      nir_def *tag =
         nir_load_global(b, 1, 32, nir_load_shader_record_ptr(b), .align_mul = 4);
      nir_def *hk = nir_load_ray_hit_kind(b);
      nir_def *tmax = nir_load_ray_t_max(b);
      nir_def *a = nir_isub(b, nir_ixor(b, geo, x), nir_ushr_imm(b, prim, 1));
      a = nir_iadd(b, nir_ior(b, a, nir_iand_imm(b, bu, 0xffffu)),
                   nir_ushr_imm(b, bv, 4));
      a = nir_ixor(b, nir_ixor(b, nir_isub(b, a, tag), nir_ishl_imm(b, hk, 4)),
                   tmax);
      for (unsigned c = 0; c < 2; ++c) {
         nir_def *col = nir_load_ray_world_to_object(b, .column = c);
         for (unsigned r = 0; r < 3; ++r)
            a = nir_iadd_imm(b, nir_ixor(b, a, nir_channel(b, col, r)), -3);
      }
      a = nir_iadd_imm(b, a, 0x220000u + which * 131u);
      out = nir_ixor(b,
                     nir_iadd(b, nir_ushr_imm(b, a, 3), nir_iand_imm(b, a, 0xfffu)),
                     nir_imm_int(b, 0x517cc1b7u));
      break;
   }
   case MC_CLUSTER_C: {
      nir_def *tmax = nir_load_ray_t_max(b);
      nir_def *hk = nir_load_ray_hit_kind(b);
      nir_def *bary = nir_load_var(b, bary_var);
      nir_def *bu = nir_channel(b, bary, 0);
      nir_def *bv = nir_channel(b, bary, 1);
      nir_def *prim = nir_load_primitive_id(b);
      nir_def *geo = nir_load_ray_geometry_index(b);
      nir_def *tag =
         nir_load_global(b, 1, 32, nir_load_shader_record_ptr(b), .align_mul = 4);
      nir_def *a = nir_ixor(b, nir_isub(b, tmax, x), nir_imul_imm(b, hk, 19u));
      a = nir_iadd(b, nir_iadd(b, nir_isub(b, a, bu), nir_ixor(b, bv, prim)),
                   nir_imul_imm(b, geo, 9u));
      a = nir_imul_imm(b, nir_ixor(b, a, tag), 17u);
      nir_def *col = nir_load_ray_world_to_object(b, .column = 2);
      for (unsigned r = 0; r < 3; ++r)
         a = nir_ixor(b, nir_iadd(b, a, nir_channel(b, col, r)),
                      nir_imm_int(b, 0x1357u));
      a = nir_isub(b, a, nir_imm_int(b, 0x330000u + which * 157u));
      out = nir_isub(b, nir_imul_imm(b, a, 23u), nir_ushr_imm(b, a, 7));
      break;
   }
   case MC_CLUSTER_D: {
      nir_def *hk = nir_load_ray_hit_kind(b);
      nir_def *tmax = nir_load_ray_t_max(b);
      nir_def *tag =
         nir_load_global(b, 1, 32, nir_load_shader_record_ptr(b), .align_mul = 4);
      nir_def *prim = nir_load_primitive_id(b);
      nir_def *geo = nir_load_ray_geometry_index(b);
      nir_def *bary = nir_load_var(b, bary_var);
      nir_def *bu = nir_channel(b, bary, 0);
      nir_def *bv = nir_channel(b, bary, 1);
      nir_def *a = nir_iadd(b, nir_iadd(b, hk, x), nir_ishl_imm(b, tmax, 1));
      a = nir_iadd(b, nir_iadd(b, nir_iand_imm(b, a, 0x7fffffffu),
                               nir_ixor(b, tag, prim)),
                   nir_ushr_imm(b, geo, 1));
      a = nir_imul_imm(b, nir_iadd(b, a, nir_ixor(b, bu, bv)), 29u);
      nir_def *col = nir_load_ray_world_to_object(b, .column = 3);
      for (unsigned r = 0; r < 3; ++r)
         a = nir_iadd(b, a, nir_iand_imm(b, nir_channel(b, col, r), 0xffffu));
      a = nir_ixor(b, a, nir_imm_int(b, 0x440000u + which * 193u));
      out = nir_imul_imm(b, nir_iadd_imm(b, a, 0x2468ace1u), 31u);
      break;
   }
   default:
      UNREACHABLE("invalid cluster");
   }
   nir_store_var(b, p, out, 1);
}

static void
run_mc_launch(struct interp *s, nir_function_impl *impl,
              const VkTraceRaysIndirectCommand2KHR *command, unsigned x)
{
   memset(s->scratch, 0xa5, sizeof(s->scratch));
   memset(s->vals, 0xa5, impl->ssa_alloc * sizeof(*s->vals));
   memset(&s->counts, 0, sizeof(s->counts));
   s->root.cs.trace_rays_addr = (uintptr_t)command;
   s->workgroup[0] = x / 8;
   s->local_index = x % 8;
   s->jumping = false;
   result = 0;
   run_list(s, &impl->body);
}

static void
run_mc_case(const char *name, const enum mc_kind *kinds, uint32_t group_count,
            VkPipelineCreateFlags flags, unsigned expect_prim_loads,
            unsigned expect_bary_loads, unsigned max_geo_loads)
{
   static const uint32_t code[5] = {SpvMagicNumber, 0x00010400, 0, 1, 0};
   CHECK(group_count > 0 && group_count <= MC_MAX_GROUPS);

   memset(&mc, 0, sizeof(mc));
   mc.active = true;
   mc.group_count = group_count;
   mc.flags = flags;
   memcpy(mc.kinds, kinds, group_count * sizeof(*kinds));

   VkShaderModule module;
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(code), .pCode = code,
   };
   CHECK(vk_common_CreateShaderModule(hk_device_to_handle(&dev), &module_info,
                                      NULL, &module) == VK_SUCCESS);

   const uint32_t none = VK_SHADER_UNUSED_KHR;
   VkPipelineShaderStageCreateInfo stages[2 + MC_MAX_GROUPS];
   VkRayTracingShaderGroupCreateInfoKHR groups[2 + MC_MAX_GROUPS];
   char names[MC_MAX_GROUPS][8];
   unsigned stage_count = 0, group_count_all = 0;

   stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR, .module = module, .pName = "0",
   };
   stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_MISS_BIT_KHR, .module = module, .pName = "0",
   };
   groups[group_count_all++] = (VkRayTracingShaderGroupCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
      .generalShader = 0, .closestHitShader = none,
      .anyHitShader = none, .intersectionShader = none,
   };
   groups[group_count_all++] = (VkRayTracingShaderGroupCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
      .generalShader = 1, .closestHitShader = none,
      .anyHitShader = none, .intersectionShader = none,
   };

   for (uint32_t i = 0; i < group_count; ++i) {
      uint32_t chit = none;
      if (kinds[i] != MC_NULL) {
         snprintf(names[i], sizeof(names[i]), "%u", i);
         chit = stage_count;
         stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
            .module = module, .pName = names[i],
         };
      }
      groups[group_count_all++] = (VkRayTracingShaderGroupCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
         .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
         .generalShader = none, .closestHitShader = chit,
         .anyHitShader = none, .intersectionShader = none,
      };
   }

   kernel = NULL;
   const VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .flags = flags,
      .stageCount = stage_count, .pStages = stages,
      .groupCount = group_count_all, .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = vk_pipeline_layout_to_handle(layout),
   };
   const VkPipeline handle = create(&info);
   CHECK(kernel);
   nir_validate_shader(kernel, "multi-chit kernel");

   unsigned static_prim = 0, static_bary = 0, static_geo = 0, static_size = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(kernel);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         static_size += instr->type == nir_instr_type_alu ||
                        instr->type == nir_instr_type_intrinsic;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rq_load &&
             nir_intrinsic_committed(intr)) {
            switch (nir_intrinsic_ray_query_value(intr)) {
            case nir_ray_query_value_intersection_primitive_index:
               static_prim++;
               break;
            case nir_ray_query_value_intersection_barycentrics:
               static_bary++;
               break;
            case nir_ray_query_value_intersection_geometry_index:
               static_geo++;
               break;
            default:
               break;
            }
         }
      }
   }

   printf("multi-chit %-24s (gen1=%u): size %5u | static rq_load prim=%u bary=%u geo=%u\n",
          name, dev.gen1_native_rq, static_size, static_prim, static_bary, static_geo);
   CHECK(static_prim == expect_prim_loads);
   CHECK(static_bary == expect_bary_loads);
   CHECK(static_geo <= max_geo_loads);

   const struct hk_ray_tracing_pipeline *pipeline =
      hk_ray_tracing_pipeline_from_handle(handle);
   uint8_t rg_rec[64] = {0}, miss_rec[64] = {0};
   uint8_t hit_recs[MC_MAX_GROUPS + 6][64] = {0};
   memcpy(rg_rec, &pipeline->groups[0].handle, sizeof(pipeline->groups[0].handle));
   memcpy(miss_rec, &pipeline->groups[1].handle, sizeof(pipeline->groups[1].handle));

   uint32_t max_handle = 0;
   for (uint32_t i = 0; i < group_count; ++i) {
      memcpy(hit_recs[i], &pipeline->groups[2 + i].handle,
             sizeof(pipeline->groups[2 + i].handle));
      const uint32_t tag = mc_material_tag(i);
      memcpy(hit_recs[i] + 32, &tag, sizeof(tag));
      if (pipeline->groups[2 + i].handle.index > max_handle)
         max_handle = pipeline->groups[2 + i].handle.index;
   }

   const bool allow_oob = !(flags & NO_NULL(CLOSEST_HIT));
   const uint32_t oob_handles[5] = {
      0u, 1u, max_handle + 1u, max_handle + 33u, 0xffffffffu,
   };
   const uint32_t total_probes = group_count + (allow_oob ? 5u : 0u);
   if (allow_oob) {
      for (uint32_t p = 0; p < 5; ++p) {
         memcpy(hit_recs[group_count + p], &oob_handles[p], sizeof(oob_handles[p]));
         const uint32_t tag = mc_material_tag(group_count + p);
         memcpy(hit_recs[group_count + p] + 32, &tag, sizeof(tag));
      }
   }

   nir_index_ssa_defs(impl);
   struct interp *s = calloc(1, sizeof(*s));
   CHECK(s);
   s->vals = calloc(impl->ssa_alloc, sizeof(*s->vals));
   CHECK(s->vals);

   /* 1. Dynamic SBT table (single_hit == false) covering all handles + OOB. */
   const VkTraceRaysIndirectCommand2KHR dyn_cmd = {
      .raygenShaderRecordAddress = (uintptr_t)rg_rec,
      .raygenShaderRecordSize = 64,
      .missShaderBindingTableAddress = (uintptr_t)miss_rec,
      .missShaderBindingTableSize = 64, .missShaderBindingTableStride = 64,
      .hitShaderBindingTableAddress = (uintptr_t)hit_recs,
      .hitShaderBindingTableSize = total_probes * 64u,
      .hitShaderBindingTableStride = 64,
      .width = 1024, .height = 4, .depth = 1,
   };
   for (uint32_t i = 0; i < total_probes; ++i) {
      run_mc_launch(s, impl, &dyn_cmd, i);
      const enum mc_kind k = i < group_count ? kinds[i] : MC_NULL;
      const uint32_t expected = mc_reference(i, i, k, i);
      if (result != expected) {
         fprintf(stderr, "multi-chit %s dyn probe %u (kind %u): %08x != %08x\n",
                 name, i, k, result, expected);
         abort();
      }
      if (k == MC_STUB || k == MC_NULL) {
         CHECK(s->counts.committed_prim_loads == 0);
         CHECK(s->counts.committed_bary_loads == 0);
      } else {
         CHECK(s->counts.committed_prim_loads == 1);
         CHECK(s->counts.committed_bary_loads == 1);
      }
   }

   /* 2. single_hit fast path (hitShaderBindingTableSize == 64): verify exact
    * output AND zero speculative geometry/prim/bary loads on stub/null/OOB. */
   bool tested_kind[6] = {false};
   for (uint32_t i = 0; i < total_probes; ++i) {
      const enum mc_kind k = i < group_count ? kinds[i] : MC_NULL;
      const bool is_oob = i >= group_count;
      if (!is_oob && tested_kind[k])
         continue;
      if (is_oob && i != group_count + 4)
         continue;
      tested_kind[k] = true;

      const VkTraceRaysIndirectCommand2KHR single_cmd = {
         .raygenShaderRecordAddress = (uintptr_t)rg_rec,
         .raygenShaderRecordSize = 64,
         .missShaderBindingTableAddress = (uintptr_t)miss_rec,
         .missShaderBindingTableSize = 64, .missShaderBindingTableStride = 64,
         .hitShaderBindingTableAddress = (uintptr_t)hit_recs[i],
         .hitShaderBindingTableSize = 64, .hitShaderBindingTableStride = 64,
         .width = 1024, .height = 4, .depth = 1,
      };
      const unsigned launch_x = 13 + i;
      run_mc_launch(s, impl, &single_cmd, launch_x);
      const uint32_t expected = mc_reference(launch_x, i, k, i);
      if (result != expected) {
         fprintf(stderr, "multi-chit %s single_hit probe %u (kind %u): %08x != %08x\n",
                 name, i, k, result, expected);
         abort();
      }
      if (k == MC_STUB || k == MC_NULL) {
         CHECK(s->counts.committed_prim_loads == 0);
         CHECK(s->counts.committed_bary_loads == 0);
         CHECK(s->counts.committed_geo_loads == 0);
      } else {
         CHECK(s->counts.committed_prim_loads == 1);
         CHECK(s->counts.committed_bary_loads == 1);
         CHECK(s->counts.committed_geo_loads == 1);
      }
   }

   free(s->vals);
   free(s);
   ralloc_free(kernel);
   kernel = NULL;
   destroy(handle);
   vk_common_DestroyShaderModule(hk_device_to_handle(&dev), module, NULL);
   mc.active = false;
}

static void
check_multi_chit_clustering(void)
{
   /* 1. 19-CHIT scattered switch + arm 0 stub (4 disconnected Cluster A islands
    * plus scattered B/C/D clusters), both with and without NO_NULL. */
   static const enum mc_kind cp19[19] = {
      MC_STUB,
      MC_CLUSTER_B, MC_CLUSTER_A, MC_CLUSTER_A,
      MC_CLUSTER_B, MC_CLUSTER_B,
      MC_CLUSTER_A, MC_CLUSTER_A, MC_CLUSTER_A,
      MC_CLUSTER_D, MC_CLUSTER_C,
      MC_CLUSTER_A, MC_CLUSTER_A, MC_CLUSTER_A,
      MC_CLUSTER_C, MC_CLUSTER_D,
      MC_CLUSTER_A, MC_CLUSTER_A, MC_CLUSTER_A,
   };
   run_mc_case("cp19_no_null", cp19, ARRAY_SIZE(cp19), NO_NULL(CLOSEST_HIT),
               1, 1, 2);
   run_mc_case("cp19_nullable", cp19, ARRAY_SIZE(cp19), 0, 1, 1, 2);

   /* 2. Fail-closed internal null gaps (handles 1, 4, 6, 8 have no CHIT). */
   static const enum mc_kind gaps12[12] = {
      MC_STUB, MC_NULL, MC_CLUSTER_A, MC_CLUSTER_B,
      MC_NULL, MC_CLUSTER_A, MC_NULL, MC_CLUSTER_B,
      MC_NULL, MC_CLUSTER_A, MC_CLUSTER_B, MC_CLUSTER_A,
   };
   run_mc_case("gaps12_fail_closed", gaps12, ARRAY_SIZE(gaps12), 0, 1, 1, 2);

   /* 3. Stub arm in the middle of handle order: clustering isolates it to the
    * edge so the remaining 8 rich arms share a single hoisted hit-field load. */
   static const enum mc_kind mid9[9] = {
      MC_CLUSTER_A, MC_CLUSTER_B, MC_CLUSTER_A, MC_CLUSTER_B,
      MC_STUB,
      MC_CLUSTER_A, MC_CLUSTER_B, MC_CLUSTER_A, MC_CLUSTER_B,
   };
   run_mc_case("mid9_stub_center", mid9, ARRAY_SIZE(mid9), 0, 1, 1, 2);

   /* 4a. 4-bit LUT upper boundary: 15 active stages + 2 internal null gaps. */
   static const enum mc_kind lut15[17] = {
      MC_CLUSTER_A, MC_CLUSTER_B, MC_STUB, MC_NULL,
      MC_CLUSTER_C, MC_CLUSTER_A, MC_CLUSTER_B, MC_CLUSTER_A,
      MC_CLUSTER_D, MC_NULL, MC_CLUSTER_A, MC_CLUSTER_C,
      MC_CLUSTER_B, MC_CLUSTER_A, MC_CLUSTER_D, MC_CLUSTER_A,
      MC_CLUSTER_B,
   };
   run_mc_case("lut4bit_15stages", lut15, ARRAY_SIZE(lut15), 0, 1, 1, 2);

   /* 4b. 8-bit LUT lower boundary: 16 active stages + 2 internal null gaps. */
   static const enum mc_kind lut16[18] = {
      MC_CLUSTER_A, MC_CLUSTER_B, MC_STUB, MC_NULL,
      MC_CLUSTER_C, MC_CLUSTER_A, MC_CLUSTER_B, MC_CLUSTER_A,
      MC_CLUSTER_D, MC_NULL, MC_CLUSTER_A, MC_CLUSTER_C,
      MC_CLUSTER_B, MC_CLUSTER_A, MC_CLUSTER_D, MC_CLUSTER_A,
      MC_CLUSTER_B, MC_CLUSTER_A,
   };
   run_mc_case("lut8bit_16stages", lut16, ARRAY_SIZE(lut16), 0, 1, 1, 2);

   /* 4c. Span > 32 fallback to hk_rt_select_target (34 stages + 2 gaps = 36). */
   enum mc_kind span36[36];
   for (unsigned i = 0; i < 36; ++i) {
      if (i == 0)
         span36[i] = MC_STUB;
      else if (i == 10 || i == 25)
         span36[i] = MC_NULL;
      else
         span36[i] = MC_CLUSTER_A + (i % 4);
   }
   run_mc_case("span36_fallback", span36, ARRAY_SIZE(span36), 0, 1, 1, 2);

   /* 5. 3-arm chain peel_last: stub at index 2 is peeled first so indices 0
    * and 1 share a single hoisted primitive_id / barycentrics load. */
   static const enum mc_kind peel3[3] = {
      MC_CLUSTER_A, MC_CLUSTER_A, MC_STUB,
   };
   run_mc_case("peel3_stub_last", peel3, ARRAY_SIZE(peel3),
               NO_NULL(CLOSEST_HIT), 1, 1, 2);

   /* 6. Continuation mode (HK_NATIVE_COMMIT_ENTER_CHIT) with mixed non-leaf
    * CHITs on single_hit: the stub non-leaf reads no hit fields while the
    * sibling non-leaf reads geometry_index and instance state. Verify
    * single_hit never passes an undef preloaded instance/geometry pointer into
    * hk_rt_cont_enter()'s union other_fields load. */
   for (unsigned no_null = 0; no_null < 2; ++no_null) {
      static const uint32_t code[5] = {SpvMagicNumber, 0x00010400, 0, 1, 0};
      static const enum mc_kind cont_kinds[2] = {MC_CONT_STUB, MC_CONT_FULL};
      memset(&mc, 0, sizeof(mc));
      mc.active = true;
      mc.group_count = 2;
      mc.flags = no_null ? NO_NULL(CLOSEST_HIT) : 0;
      memcpy(mc.kinds, cont_kinds, sizeof(cont_kinds));

      VkShaderModule module;
      const VkShaderModuleCreateInfo module_info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(code), .pCode = code,
      };
      CHECK(vk_common_CreateShaderModule(hk_device_to_handle(&dev),
                                         &module_info, NULL, &module) ==
            VK_SUCCESS);

      const uint32_t none = VK_SHADER_UNUSED_KHR;
      const VkPipelineShaderStageCreateInfo stages[4] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR, .module = module, .pName = "0"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_MISS_BIT_KHR, .module = module, .pName = "0"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, .module = module, .pName = "0"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, .module = module, .pName = "1"},
      };
      const VkRayTracingShaderGroupCreateInfoKHR groups[4] = {
         {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
          .generalShader = 0, .closestHitShader = none,
          .anyHitShader = none, .intersectionShader = none},
         {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
          .generalShader = 1, .closestHitShader = none,
          .anyHitShader = none, .intersectionShader = none},
         {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
          .generalShader = none, .closestHitShader = 2,
          .anyHitShader = none, .intersectionShader = none},
         {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
          .generalShader = none, .closestHitShader = 3,
          .anyHitShader = none, .intersectionShader = none},
      };
      kernel = NULL;
      const VkRayTracingPipelineCreateInfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .flags = mc.flags,
         .stageCount = ARRAY_SIZE(stages), .pStages = stages,
         .groupCount = ARRAY_SIZE(groups), .pGroups = groups,
         .maxPipelineRayRecursionDepth = 4,
         .layout = vk_pipeline_layout_to_handle(layout),
      };
      const VkPipeline handle = create(&info);
      CHECK(kernel);
      nir_validate_shader(kernel, "cont mixed nonleaf kernel");

      const struct hk_ray_tracing_pipeline *pipeline =
         hk_ray_tracing_pipeline_from_handle(handle);
      uint8_t rg_rec[64] = {0}, miss_rec[64] = {0}, hit_recs[2][64] = {0};
      memcpy(rg_rec, &pipeline->groups[0].handle,
             sizeof(pipeline->groups[0].handle));
      memcpy(miss_rec, &pipeline->groups[1].handle,
             sizeof(pipeline->groups[1].handle));
      memcpy(hit_recs[0], &pipeline->groups[2].handle,
             sizeof(pipeline->groups[2].handle));
      memcpy(hit_recs[1], &pipeline->groups[3].handle,
             sizeof(pipeline->groups[3].handle));

      nir_function_impl *impl = nir_shader_get_entrypoint(kernel);
      nir_index_ssa_defs(impl);
      struct interp *s = calloc(1, sizeof(*s));
      CHECK(s);
      s->vals = calloc(impl->ssa_alloc, sizeof(*s->vals));
      CHECK(s->vals);

      for (unsigned g = 0; g < 2; ++g) {
         const VkTraceRaysIndirectCommand2KHR single_cmd = {
            .raygenShaderRecordAddress = (uintptr_t)rg_rec,
            .raygenShaderRecordSize = 64,
            .missShaderBindingTableAddress = (uintptr_t)miss_rec,
            .missShaderBindingTableSize = 64, .missShaderBindingTableStride = 64,
            .hitShaderBindingTableAddress = (uintptr_t)hit_recs[g],
            .hitShaderBindingTableSize = 64, .hitShaderBindingTableStride = 64,
            .width = 1024, .height = 4, .depth = 1,
         };
         const unsigned lx = g == 0 ? 0u : 2u;
         run_mc_launch(s, impl, &single_cmd, lx);
         const uint32_t x = 0x10203040u ^ (lx * 37u);
         const uint32_t sub = x | 1u;
         uint32_t expected;
         if (g == 0) {
            const uint32_t inner = sub ^ 0x55aau;
            expected = inner ^ 0x55aau;
         } else {
            const uint32_t inner = (sub + 1u + MC_INSTANCE_ID) ^ MC_CUSTOM_INDEX;
            expected = (inner + lx + MC_INSTANCE_ID) ^ MC_CUSTOM_INDEX;
         }
         if (result != expected) {
            fprintf(stderr,
                    "cont mixed nonleaf (no_null=%u g=%u): %08x != %08x\n",
                    no_null, g, result, expected);
            abort();
         }
      }

      free(s->vals);
      free(s);
      ralloc_free(kernel);
      kernel = NULL;
      destroy(handle);
      vk_common_DestroyShaderModule(hk_device_to_handle(&dev), module, NULL);
      mc.active = false;
   }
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

   check_payloads();

   memset(test_instance_record, 0, sizeof(test_instance_record));
   memcpy((uint8_t *)test_instance_record + 16, test_wto_words,
          sizeof(test_wto_words));
   test_instance_record[24] = MC_CUSTOM_INDEX;
   test_instance_record[25] = MC_INSTANCE_ID;
   const uint64_t otw_rel = 128;
   memcpy((uint8_t *)test_instance_record + 104, &otw_rel, sizeof(otw_rel));
   memcpy((uint8_t *)test_instance_record + 128, test_otw_words,
          sizeof(test_otw_words));

   /* The older format only differs in how rays are cast. */
   for (unsigned gen1 = 0; gen1 < 2; ++gen1) {
      dev.dev.chip = gen1 ? AGX_CHIP_G17P : AGX_CHIP_G17C;
      dev.m5_native_as = !gen1;
      dev.gen1_native_rq = gen1;

      /* Inlined, and with continuations. */
      check_counts(1);
      check_counts(4);
      check_gates(1);
      check_gates(4);
      check_libraries(1);
      check_libraries(4);
      check_random(gen1 ? 100 : 400);
      destroy_callers();
      check_multi_chit_clustering();
   }

   puts("PASS: specialized kernels compute the same with less work");
   hk_rt_device_finish(&dev);
   vk_pipeline_layout_unref(&dev.vk, layout);
   vk_object_base_finish(&dev.vk.base);
   vk_object_base_finish(&pdev.vk.base);
   glsl_type_singleton_decref();
   return 0;
}
