/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Runs whole ray tracing kernels on the CPU, with a made-up scene, and compares
 * them to the same pipeline written in C.  Only the back end is replaced. */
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
} test;

struct payload {
   uint32_t x, y;
   uint64_t extra;
};

/* Records of the hit shader binding table. */
enum { TRIANGLES, NO_ANY_HIT, BOXES, BOXES_NO_ANY_HIT };

static uint32_t result;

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

static bool
any_hit(struct payload *p, uint32_t prim, bool *terminate)
{
   p->y += prim;
   if (prim & 2)
      return false;
   *terminate = prim & 4;
   return true;
}

static void
trace(struct payload *p, uint32_t flags, uint32_t sbt, uint32_t miss,
      uint32_t origin)
{
   const uint32_t h = scene(origin);
   const bool opaque = flags & SpvRayFlagsOpaqueKHRMask;
   const bool boxes = sbt >= BOXES;
   const bool any = sbt == TRIANGLES || sbt == BOXES;
   bool hit = false, terminate = false;
   uint32_t prim = 0;

   if (h & 1) {
      const unsigned count = boxes || opaque ? 1 : 1 + (h >> 1 & 1);
      for (unsigned i = 0; i < count && !terminate; ++i) {
         const uint32_t candidate = primitive(h, i);
         if (boxes && !(candidate & 8))
            continue;
         if (opaque || !any || any_hit(p, candidate, &terminate)) {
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
         p->x += prim * 3;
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
   uint32_t acc = launch * 7 + 1;
   struct payload p, q;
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
      trace(&q, 0, BOXES + (acc >> 1 & 1), 1, acc + 5);
      acc = use(acc, 39, &q, test.wide);
   }
   p = payload(acc, q.y);
   trace(&p, SpvRayFlagsOpaqueKHRMask, TRIANGLES, 0, acc + 4);
   return use(acc, 37, &p, wide_p);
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
   nir_trace_ray(b, nir_imm_int64(b, 0x100000000ull), nir_imm_int(b, flags),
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
      a = emit_trace(b, q, wide, a, nir_imm_int(b, 6), 39, 0, BOXES, 1,
                     nir_iadd_imm(b, a, 5));
   }
   a = emit_trace(b, p, wide_p, a, load_payload(b, q, wide).y, 37,
                  SpvRayFlagsOpaqueKHRMask, TRIANGLES, 0, nir_iadd_imm(b, a, 4));
   nir_store_global(b, a, nir_imm_int64(b, (uintptr_t)&result), .align_mul = 4);
}

static void
emit_callee(nir_builder *b, mesa_shader_stage stage, unsigned which)
{
   nir_def *prim = stage == MESA_SHADER_MISS ? NULL : nir_load_primitive_id(b);
   nir_variable *attribute = NULL;
   if (stage == MESA_SHADER_INTERSECTION ||
       (stage == MESA_SHADER_CLOSEST_HIT && which == BOXES)) {
      attribute = nir_variable_create(b->shader, nir_var_ray_hit_attrib,
                                      glsl_uint_type(), "attribute");
   }
   if (stage == MESA_SHADER_INTERSECTION) {
      nir_push_if(b, nir_test_mask(b, prim, 8));
      nir_store_var(b, attribute, nir_imul_imm(b, prim, 3), 1);
      nir_report_ray_intersection(b, 1, nir_imm_float(b, 1.0f), nir_imm_int(b, 3));
      nir_pop_if(b, NULL);
      return;
   }

   const bool wide = test.wide && stage != MESA_SHADER_ANY_HIT && which;
   nir_variable *in = nir_variable_create(b->shader, nir_var_shader_call_data_in,
                                          payload_type(wide), "in");
   struct payload_defs p = load_payload(b, in, wide);
   nir_def *x = p.x, *y = p.y, *extra = p.extra;

   if (stage == MESA_SHADER_ANY_HIT) {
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
      x = nir_iadd(b, nir_ixor(b, x, nir_imm_int(b, which ? 0x5555 : 0x1234)), y);
      if (wide)
         extra = nir_iadd(b, nir_imul_imm(b, extra, 3), nir_u2u64(b, x));
   } else {
      if (attribute)
         x = nir_iadd(b, x, nir_load_var(b, attribute));
      x = emit_long_code(b, nir_iadd(b, x, y), prim, 0x1235 + 0x1000 * which,
                         test.callee_length);
      if (wide)
         extra = nir_ixor(b, extra, nir_pack_64_2x32_split(b, prim, x));
   }
   store_payload(b, in, wide, x, y, extra);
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
   uint8_t scratch[4096];
   struct hk_root_descriptor_table root;
   uint32_t workgroup[3], local_index;
   const nir_block *prev;
   nir_jump_type jump;
   bool jumping;

   /* The ray in flight. */
   uint32_t scene;
   unsigned candidate, candidates, committed;
   uint32_t committed_primitive;
   bool boxes;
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
      const bool opaque = as_uint(s, intr->src[2]) & SpvRayFlagsOpaqueKHRMask;
      s->scene = scene(value(s, intr->src[4])[0].u32);
      s->boxes = as_uint(s, intr->src[3]) == 0x7f;
      s->candidate = UINT32_MAX;
      s->candidates = !(s->scene & 1) || opaque ? 0 :
                      s->boxes ? 1 : 1 + (s->scene >> 1 & 1);
      s->committed = (s->scene & 1) && opaque;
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
      CHECK(as_uint(s, intr->src[0]) + 16 <= sizeof(s->scratch));
      move(s->scratch + as_uint(s, intr->src[0]), dest, intr->def.bit_size,
           comps, false);
      break;
   case nir_intrinsic_store_scratch:
      CHECK(as_uint(s, intr->src[1]) + 16 <= sizeof(s->scratch));
      move(s->scratch + as_uint(s, intr->src[1]), value(s, intr->src[0]),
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
   /* The last three stages and the last two groups are for boxes. The groups
    * have intersection stages that are alike but different any-hit shaders. */
   const VkPipelineShaderStageCreateInfo stages[] = {
      STAGE(RAYGEN, "0"), STAGE(MISS, "0"), STAGE(MISS, "1"),
      STAGE(CLOSEST_HIT, "0"), STAGE(CLOSEST_HIT, "1"), STAGE(ANY_HIT, "0"),
      STAGE(CLOSEST_HIT, "2"), STAGE(INTERSECTION, "0"), STAGE(INTERSECTION, "0"),
   };
   const VkRayTracingShaderGroupCreateInfoKHR groups[] = {
      GROUP(GENERAL, 0, none, none, none), GROUP(GENERAL, 1, none, none, none),
      GROUP(GENERAL, 2, none, none, none),
      GROUP(TRIANGLES_HIT_GROUP, none, 3, 5, none),
      GROUP(TRIANGLES_HIT_GROUP, none, 4, none, none),
      GROUP(PROCEDURAL_HIT_GROUP, none, 6, 5, 7),
      GROUP(PROCEDURAL_HIT_GROUP, none, 6, none, 8),
   };
   const unsigned stage_count = ARRAY_SIZE(stages) - (test.boxes ? 0 : 3);
   const unsigned group_count = ARRAY_SIZE(groups) - (test.boxes ? 0 : 2);
   const VkRayTracingPipelineCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = stage_count, .pStages = stages,
      .groupCount = group_count, .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = vk_pipeline_layout_to_handle(layout),
   };
   VkPipeline handle;
   kernel = NULL;
   CHECK(hk_CreateRayTracingPipelinesKHR(hk_device_to_handle(&dev), VK_NULL_HANDLE,
                                         VK_NULL_HANDLE, 1, &info, NULL,
                                         &handle) == VK_SUCCESS);
   CHECK(kernel);
   nir_validate_shader(kernel, "ray tracing kernel");
   CHECK(count_intrinsics(kernel, nir_intrinsic_rq_initialize) == expected_sites);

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

   nir_function_impl *impl = nir_shader_get_entrypoint(kernel);
   nir_index_ssa_defs(impl);
   struct interp *s = calloc(1, sizeof(*s));
   s->vals = calloc(impl->ssa_alloc, sizeof(*s->vals));
   CHECK(s && s->vals);
   for (unsigned x = 0; x < launches; ++x) {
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
         fprintf(stderr, "launch %u: %08x, expected %08x (length %u, one payload %u, "
                         "wide %u, boxes %u)\n", x, result, expected,
                 test.callee_length, test.one_payload, test.wide, test.boxes);
         abort();
      }
   }
   free(s->vals);
   free(s);

   ralloc_free(kernel);
   struct hk_ray_tracing_pipeline *p = hk_ray_tracing_pipeline_from_handle(handle);
   p->base.ops->destroy(&dev.vk, &p->base, NULL);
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
      dev.gen1_native_rq = dev.gen1_rq_instances = gen1;

      /* The older format only differs in how rays are cast. */
      for (unsigned variant = 0; variant < 8; variant += gen1 ? 7 : 1) {
         memset(&test, 0, sizeof(test));
         test.one_payload = variant & 1;
         test.wide = variant & 2;
         test.boxes = variant & 4;

         /* Short hit shaders are inlined at each trace site. */
         test.callee_length = 4;
         check_pipeline(256, test.boxes ? 5 : 4);

         /* Long ones share a site. */
         test.callee_length = 4000;
         check_pipeline(64, 1);
      }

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

   hk_rt_device_finish(&dev);
   vk_pipeline_layout_unref(&dev.vk, layout);
   vk_object_base_finish(&dev.vk.base);
   vk_object_base_finish(&pdev.vk.base);
   glsl_type_singleton_decref();
   puts("PASS: kernels with and without a shared trace site compute the same");
   return 0;
}
