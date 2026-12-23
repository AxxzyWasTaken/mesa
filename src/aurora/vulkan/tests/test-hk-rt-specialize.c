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
   /* Closest-hit shaders read the word nobody else reads. */
   bool reads_unused;
   /* Link raygen and miss shaders with hit groups from another library. */
   bool libraries;
} test;

static void
print_test(void)
{
   fprintf(stderr, "depth %u, flags %x, dynamic flags %u, dynamic array %u, "
           "any hit %u, closest hit %u, empty miss %u, boxes %u, casts %u "
           "(%x %u %u, disabled %u), reads unused %u, libraries %u, rays",
           test.depth, test.flags, test.dynamic_flags, test.dynamic_array,
           test.any_hit, test.closest_hit, test.empty_miss, test.boxes,
           test.casts, test.nested.flags, test.nested.sbt, test.nested.miss,
           test.casts_disabled, test.reads_unused, test.libraries);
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

static uint32_t result;

/* What the reference did. */
static struct {
   /* Rays cast, and those of which only a hit or a miss matters. */
   unsigned rays, first_hits;
   /* Entries of closest-hit shaders that may cast rays. */
   unsigned casting_hits;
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

static uint32_t cast(const struct ray *ray, uint32_t acc, uint32_t i,
                     uint32_t level);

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
         p[ALL] += candidate ^ p[FOR_ANY_HIT];
         if (candidate & 2)
            continue;
         terminate = candidate & 4;
      }
      hit = true;
      prim = candidate;
      terminate |= !!(ray->flags & TERMINATE);
   }

   if (!hit) {
      if (ray->miss && test.empty_miss)
         return;
      p[ALL] = (p[ALL] ^ (ray->miss ? 0x5555 : 0x1234)) + p[FOR_MISS];
      p[RESULT] = ray->miss;
   } else if (!skips && ray->sbt != GROUP_NULL) {
      const bool casts = ray->sbt == GROUP_CASTS;
      uint32_t x = p[ALL] * (casts ? 7 : 5) + prim;
      if (test.reads_unused)
         x ^= p[UNUSED_IN];
      p[RESULT] = prim >> 3;
      if (casts && test.casts && !test.casts_disabled) {
         ++reference.casting_hits;
         if (level < MAX_LEVEL && x & 3)
            x = cast(&test.nested, x, prim, level + 1) + prim;
      }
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
   if (table) {
      acc = nir_ixor(b, acc, nir_load_deref(b, nir_build_deref_array(
         b, nir_build_deref_var(b, table), nir_umod_imm(b, acc, TABLE))));
   }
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
   } else if (stage == MESA_SHADER_ANY_HIT) {
      if (test.any_hit == EMPTY)
         return;
      nir_def *prim = nir_load_primitive_id(b);
      set(b, p, ALL, nir_iadd(b, x, nir_ixor(b, prim, get(b, p, FOR_ANY_HIT))));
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
      set(b, p, RESULT, nir_ushr_imm(b, prim, 3));
      if (casts && test.casts) {
         nir_variable *q = create_payload(b, nir_var_shader_call_data_out);
         nir_def *hit = x;
         nir_if *enabled =
            nir_push_if(b, nir_ieq_imm(b, nir_imm_int(b, test.casts_disabled), 0));
         nir_def *level = nir_channel(b, nir_load_ray_world_origin(b), 1);
         nir_push_if(b, nir_iand(b, nir_ult_imm(b, level, MAX_LEVEL),
                                 nir_test_mask(b, x, 3)));
         nir_def *y = nir_iadd(b, prim, emit_cast(b, q, &test.nested, x, prim,
                                                  nir_iadd_imm(b, level, 1)));
         nir_pop_if(b, NULL);
         x = nir_if_phi(b, y, x);
         nir_pop_if(b, enabled);
         x = nir_if_phi(b, x, hit);
      }
   }
   set(b, p, UNUSED_OUT, nir_ixor(b, x, nir_imm_int(b, UNUSED_OUT_MAGIC)));
   set(b, p, ALL, x);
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
   if (stage == MESA_SHADER_RAYGEN)
      emit_raygen(&b);
   else
      emit_callee(&b, stage, info->pName[0] - '0');
   nir_validate_shader(b.shader, "specialize fixture");
   ralloc_steal(ctx, b.shader);
   *out = b.shader;
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------ */
/* NIR interpreter                                                           */
/* ------------------------------------------------------------------------ */

/* What the kernel did. */
struct counts {
   unsigned instrs, iterations, scratch_words, candidates, first_hits, rays;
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
         dest[0].u32 = committed ? s->committed_primitive
                                 : primitive(s->origin, s->candidate);
         break;
      case nir_ray_query_value_intersection_t:
         dest[0].f32 = committed && !s->committed ? 100.0f : 1.0f;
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

static nir_shader *kernel;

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
   uint8_t records[3 + HIT_GROUPS][64] = {0};
   CHECK(pipeline->group_count <= ARRAY_SIZE(records));
   for (unsigned i = 0; i < pipeline->group_count; ++i)
      memcpy(records[i], &pipeline->groups[i].handle, sizeof(pipeline->groups[i].handle));
   const VkTraceRaysIndirectCommand2KHR command = {
      .raygenShaderRecordAddress = (uintptr_t)records[0],
      .raygenShaderRecordSize = 64,
      .missShaderBindingTableAddress = (uintptr_t)records[1],
      .missShaderBindingTableSize = 128, .missShaderBindingTableStride = 64,
      .hitShaderBindingTableAddress = (uintptr_t)records[3],
      .hitShaderBindingTableSize = HIT_GROUPS * 64, .hitShaderBindingTableStride = 64,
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
          a->empty_miss == b->empty_miss &&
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
   VkPipelineShaderStageCreateInfo stages[8];
   VkRayTracingShaderGroupCreateInfoKHR groups[3 + HIT_GROUPS];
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
         uint32_t *indices[] = {&groups[i].closestHitShader,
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

/* The trace and the resume of each ray, the start, the end, and closest-hit
 * shaders that cast rays, but no other hit or miss shader. */
static void
check_iterations(const struct outcome *o)
{
   if (test.depth > 1) {
      CHECK(o->counts.iterations <=
            2 * reference.rays + reference.casting_hits + 2 * LAUNCHES);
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
   CHECK(o.size <= plain.size && !reference.casting_hits);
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

   /* The older format only differs in how rays are cast. */
   for (unsigned gen1 = 0; gen1 < 2; ++gen1) {
      dev.dev.chip = gen1 ? AGX_CHIP_G17P : AGX_CHIP_G17C;
      dev.m5_native_as = !gen1;
      dev.gen1_native_rq = dev.gen1_rq_instances = gen1;

      /* Inlined, and with continuations. */
      check_counts(1);
      check_counts(4);
      check_libraries(1);
      check_libraries(4);
      check_random(gen1 ? 100 : 400);
      destroy_callers();
   }

   puts("PASS: specialized kernels compute the same with less work");
   hk_rt_device_finish(&dev);
   vk_pipeline_layout_unref(&dev.vk, layout);
   vk_object_base_finish(&dev.vk.base);
   vk_object_base_finish(&pdev.vk.base);
   glsl_type_singleton_decref();
   return 0;
}
