/*
 * Copyright © 2021 Google
 * Copyright © 2024 Valve Corporation
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_ray_tracing_pipeline for Honeykrisp.
 *
 * Ported from lavapipe's src/gallium/frontends/lavapipe/lvp_ray_tracing_pipeline.c,
 * which is the same monolithic shape: every stage is inlined into one compute
 * megakernel and the shader binding table picks between the inlined copies with
 * an equality test on a group index.  hk's software traversal
 * (hk_nir_ray_tracing.c) is already a port of lavapipe's, so the two halves fit
 * without reinterpretation.
 *
 * Two departures from lavapipe's single megakernel, both for throughput:
 *
 *  - On G17P and M5, one kernel is compiled PER RAY-GENERATION GROUP rather
 *    than one for the whole pipeline.  A trace runs exactly one raygen, so
 *    inlining every raygen into one kernel only makes each dispatch pay for the
 *    union: its code size, its register count (the occupancy of every trace was
 *    that of the worst raygen) and its scratch (the stack was sized for the
 *    largest raygen frame).  hk_cmd_trace_rays.c selects the kernel on the GPU
 *    from the SBT.
 *
 *  - On all chips, a stage that several groups name (a hit group with and
 *    without an any-hit shader commonly share one closest-hit) is inlined once
 *    per call site, guarded by the disjunction of the groups' handle tests,
 *    instead of once per group.  This is pure NIR control flow with no
 *    chip-specific encoding requirement; the shader record pointer is loaded
 *    from the SBT entry before the group dispatch.
 *
 * The one real divergence is how the trace-rays record reaches the shader.
 * lavapipe binds it as an internal SSBO; hk has no internal descriptor set, so
 * the record's device address is published in the compute root descriptor table
 * (hk_root_descriptor_table::cs.trace_rays_addr) and the shader reads it with
 * the same load_root_agx + load_global construction hk_nir_lower_descriptors.c
 * uses for every other root sysval.
 */

#include "hk_ray_tracing_pipeline.h"
#include "hk_rt_dedup.h"
#include "hk_rt_inlining.h"
#include "hk_rt_payload.h"
#include "aurora/lib/agx_bo.h"

#include "hk_buffer.h"
#include "hk_bvh.h"
#include "hk_cmd_buffer.h"
#include "hk_agx3_as_format.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_nir_agx3c_rt_packet.h"
#include "hk_nir_ray_tracing.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_nir.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_shader_module.h"

#include "aurora/compiler/agx_nir.h"
#include "util/blob.h"
#include "util/hash_table.h"
#include "util/mesa-blake3.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_serialize.h"
#include "vk_descriptor_set_layout.h"

#include "spirv/spirv.h"

#include "util/u_debug.h"
#include "util/set.h"
#include "util/u_dynarray.h"

/* ------------------------------------------------------------------------ */
/* Stage NIR refcounting                                                     */
/* ------------------------------------------------------------------------ */

static struct hk_rt_stage_nir *
hk_rt_stage_nir_create_meta(mesa_shader_stage stage_type)
{
   struct hk_rt_stage_nir *stage = calloc(1, sizeof(*stage));
   if (!stage)
      return NULL;

   stage->ref_cnt = 1;
   stage->stage = stage_type;
   return stage;
}

/* Whether running this shader of a hit or miss group changes nothing, so that a
 * group which names it behaves like one that names none.  Accepting the hit is
 * what an absent any-hit shader does, and an intersection shader without a
 * report never hits.  A loop might not end, so it counts as an effect. */
static bool
hk_rt_stage_is_noop(nir_shader *nir)
{
   switch (nir->info.stage) {
   case MESA_SHADER_ANY_HIT:
   case MESA_SHADER_CLOSEST_HIT:
   case MESA_SHADER_MISS:
   case MESA_SHADER_INTERSECTION:
      break;
   default:
      return false;
   }

   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      if (block->cf_node.parent->type == nir_cf_node_loop)
         return false;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            return false;
         if (instr->type == nir_instr_type_intrinsic &&
             !(nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic]
                  .flags & NIR_INTRINSIC_CAN_ELIMINATE))
            return false;
      }
   }
   return true;
}

static struct hk_rt_stage_nir *
hk_rt_stage_nir_create(nir_shader *nir)
{
   struct hk_rt_stage_nir *stage =
      hk_rt_stage_nir_create_meta(nir->info.stage);
   if (!stage)
      return NULL;

   stage->nir = nir;
   stage->noop = hk_rt_stage_is_noop(nir);
   return stage;
}

static void
hk_rt_stage_nir_ref(struct hk_rt_stage_nir **dst, struct hk_rt_stage_nir *src)
{
   if (src)
      p_atomic_inc(&src->ref_cnt);
   *dst = src;
}

static void
hk_rt_stage_nir_unref(struct hk_rt_stage_nir *stage)
{
   if (!stage)
      return;

   if (p_atomic_dec_zero(&stage->ref_cnt)) {
      ralloc_free(stage->nir);
      free(stage);
   }
}

/* Executable RT pipelines never merge into another pipeline once compiled.
 * Release retained stage NIR immediately so host RAM does not pin every
 * stage's IR tree for the pipeline's lifetime, preserving only stage metadata
 * for stack-size queries and executable binary export. Imported library stages
 * are unreferenced and replaced with a metadata-only shell so destroying the
 * source library frees its NIR promptly while live libraries keep theirs. */
static void
hk_rt_pipeline_release_stage_nir(struct hk_ray_tracing_pipeline *pipeline)
{
   if (!pipeline->stages)
      return;

   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      struct hk_rt_stage_nir *s = pipeline->stages[i];
      if (!s || !s->nir)
         continue;

      if (p_atomic_read(&s->ref_cnt) == 1) {
         ralloc_free(s->nir);
         s->nir = NULL;
      } else {
         struct hk_rt_stage_nir *meta = hk_rt_stage_nir_create_meta(s->stage);
         if (meta) {
            meta->bcsel_exp = s->bcsel_exp;
            meta->used_hit_fields = s->used_hit_fields;
            meta->used_hit_fields_valid = s->used_hit_fields_valid;
            meta->noop = s->noop;
            pipeline->stages[i] = meta;
            hk_rt_stage_nir_unref(s);
         }
      }
   }
}

/* ------------------------------------------------------------------------ */
/* Reading the trace-rays record                                             */
/* ------------------------------------------------------------------------ */

/*
 * The megakernel's only driver-private input.  hk_cmd_trace_rays.c publishes a
 * VkTraceRaysIndirectCommand2KHR and puts its address here; every shader-binding
 * table pointer, stride and the launch size come out of that one record, so the
 * indirect entry points can hand the shader the application's own buffer
 * unchanged.
 */
static nir_def *
hk_load_trace_rays_record(nir_builder *b)
{
   nir_def *root = nir_load_root_agx(b);
   nir_def *addr = nir_iadd_imm(
      b, root, hk_root_descriptor_offset(cs.trace_rays_addr));

   return nir_load_global_constant(b, 1, 64, addr, .align_mul = 8,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
hk_load_trace_ray_command_field(nir_builder *b, uint32_t command_offset,
                                uint32_t num_components, uint32_t bit_size)
{
   nir_def *record = hk_load_trace_rays_record(b);

   return nir_load_global_constant(
      b, num_components, bit_size, nir_iadd_imm(b, record, command_offset),
      .align_mul = MIN2(bit_size / 8, 8),
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                ACCESS_CAN_SPECULATE);
}

struct hk_sbt_entry {
   nir_def *value;
   nir_def *shader_record_ptr;
};

static struct hk_sbt_entry
hk_load_sbt_entry_at_addr(nir_builder *b, nir_def *addr)
{
   /* Every SBT record is aligned to shaderGroupHandleAlignment (32 bytes). */
   nir_def *handle_addr = nir_iadd_imm(
      b, addr, offsetof(struct hk_ray_tracing_group_handle, index));
   nir_def *value = nir_load_global_constant(
      b, 1, 32, handle_addr, .align_mul = 4,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   return (struct hk_sbt_entry){
      .value = value,
      .shader_record_ptr =
         nir_iadd_imm(b, addr, HK_RAY_TRACING_GROUP_HANDLE_SIZE),
   };
}

/*
 * Fetch one shader binding table record.  `command_offset` names the region
 * inside VkTraceRaysIndirectCommand2KHR; `index` is the record index inside it,
 * or NULL for the ray-generation region, which has exactly one record and no
 * stride.
 *
 * The record is laid out as the specification requires: the opaque group handle
 * first (HK_RAY_TRACING_GROUP_HANDLE_SIZE bytes), the application's shader
 * record data immediately after it.
 */
static struct hk_sbt_entry
hk_load_sbt_entry(nir_builder *b, nir_def *index, uint32_t command_offset)
{
   nir_def *addr = hk_load_trace_ray_command_field(b, command_offset, 1, 64);

   if (index) {
      /* A stride is a VkDeviceSize but is bounded by maxShaderGroupStride, so
       * the high 32 bits cannot contribute. */
      nir_def *stride = hk_load_trace_ray_command_field(
         b, hk_rt_sbt_stride_offset(command_offset), 1, 32);
      addr = nir_iadd(b, addr, nir_u2u64(b, nir_imul(b, index, stride)));
   }

   return hk_load_sbt_entry_at_addr(b, addr);
}

/* ------------------------------------------------------------------------ */
/* Per-stage preparation                                                     */
/* ------------------------------------------------------------------------ */

/*
 * Ray payloads (nir_var_shader_call_data_in) and hit attributes
 * (nir_var_ray_hit_attrib) both live in the invocation's scratch stack.  A
 * payload is addressed relative to the caller's frame, which the megakernel
 * tracks in state->shader_call_data_offset; a hit attribute always sits at the
 * current stack pointer.  Rewriting both to function_temp derefs lets
 * nir_lower_explicit_io turn them into plain scratch access, which the final
 * lowering then biases by the live stack pointer.
 */
static bool
hk_lower_ray_tracing_derefs(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;

   nir_builder _b = nir_builder_at(nir_before_impl(impl));
   nir_builder *b = &_b;

   nir_def *arg_offset = nir_load_shader_call_data_offset_lvp(b);

   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;

         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (!nir_deref_mode_is_one_of(deref, nir_var_shader_call_data_in |
                                                 nir_var_ray_hit_attrib))
            continue;

         const bool is_shader_call_data =
            nir_deref_mode_is(deref, nir_var_shader_call_data_in);

         deref->modes = nir_var_function_temp;
         progress = true;

         if (deref->deref_type == nir_deref_type_var) {
            b->cursor = nir_before_instr(&deref->instr);
            nir_def *offset =
               is_shader_call_data ? arg_offset : nir_imm_int(b, 0);
            nir_deref_instr *replacement = nir_build_deref_cast(
               b, offset, nir_var_function_temp, deref->var->type, 0);
            nir_def_replace(&deref->def, &replacement->def);
         }
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/*
 * The ray state a stage reads is the state of the trace that invoked it, and
 * the megakernel restores that state after the inlined call returns.  Hoisting
 * the reads to the top of the stage guarantees they happen before anything the
 * stage itself does can perturb it.
 */
static bool
hk_move_ray_tracing_intrinsic(nir_builder *b, nir_intrinsic_instr *instr,
                              void *data)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_shader_record_ptr:
   case nir_intrinsic_load_ray_flags:
   case nir_intrinsic_load_ray_object_origin:
   case nir_intrinsic_load_ray_world_origin:
   case nir_intrinsic_load_ray_t_min:
   case nir_intrinsic_load_ray_object_direction:
   case nir_intrinsic_load_ray_world_direction:
   case nir_intrinsic_load_ray_t_max:
      nir_instr_move(nir_before_impl(b->impl), &instr->instr);
      return true;
   default:
      return false;
   }
}

/* ------------------------------------------------------------------------ */
/* The megakernel compiler                                                   */
/* ------------------------------------------------------------------------ */

struct hk_ray_traversal_state {
   nir_variable *origin;
   nir_variable *dir;
   nir_variable *inv_dir;
   nir_variable *bvh_base;
   nir_variable *current_node;
   nir_variable *stack_base;
   nir_variable *stack_ptr;
   nir_variable *stack;
   nir_variable *hit;

   nir_variable *instance_addr;
   nir_variable *sbt_offset_and_flags;
};

struct hk_rt_shader_state {
   nir_variable *bvh_base;
   nir_variable *flags;
   nir_variable *cull_mask;
   nir_variable *sbt_offset;
   nir_variable *sbt_stride;
   nir_variable *miss_index;
   nir_variable *origin;
   nir_variable *tmin;
   nir_variable *dir;
   nir_variable *tmax;

   nir_variable *instance_addr;
   nir_variable *instance_id;
   nir_variable *instance_custom_index;
   nir_variable *primitive_addr;
   nir_variable *tri_pos[3];
   nir_variable *primitive_id;
   nir_variable *geometry_id_and_flags;
   nir_variable *hit_kind;
   nir_variable *sbt_index;

   nir_variable *shader_record_ptr;
   nir_variable *stack_ptr;
   nir_variable *shader_call_data_offset;
   nir_variable *launch_id_var;

   nir_variable *accept;
   nir_variable *terminate;
   nir_variable *opaque;

   nir_variable *single_hit;
   nir_variable *hit_base_value;
   nir_variable *hit_base_record_ptr;

   struct hk_ray_traversal_state traversal;
};

enum hk_rt_hit_field {
   HK_RT_HIT_FIELD_INSTANCE_ADDR = BITFIELD_BIT(0),
   HK_RT_HIT_FIELD_INSTANCE_ID = BITFIELD_BIT(1),
   HK_RT_HIT_FIELD_INSTANCE_CUSTOM_INDEX = BITFIELD_BIT(2),
   HK_RT_HIT_FIELD_PRIMITIVE_ID = BITFIELD_BIT(3),
   HK_RT_HIT_FIELD_GEOMETRY_INDEX = BITFIELD_BIT(4),
   HK_RT_HIT_FIELD_TMAX = BITFIELD_BIT(5),
   HK_RT_HIT_FIELD_HIT_KIND = BITFIELD_BIT(6),
   HK_RT_HIT_FIELD_BARYCENTRICS = BITFIELD_BIT(7),
   HK_RT_HIT_FIELD_TRI_POS = BITFIELD_BIT(8),
   HK_RT_HIT_FIELD_ALL = BITFIELD_MASK(9),
};

struct hk_rt_callable_context;
struct hk_rt_callable_part {
   nir_shader *nir;
   struct hk_rt_callable_context *context;
   unsigned pc, resume_base;
   /* What the stage reads of the hit it runs for. */
   uint32_t used_hit_fields;
};

struct hk_rt_callable_context {
   nir_variable *pc, *called;
   struct util_dynarray parts;
   /* Parts that the traversal state runs itself, never the scheduler. */
   struct util_dynarray leaves;
   struct hash_table *entries;
};

/* A callable return record precedes the callee's scratch frame: resume pc and
 * caller stack pointer. */
#define HK_RT_CALLABLE_RETURN_SIZE 16

struct hk_rt_const_slice {
   uint32_t offset;
   uint32_t size;
};

/* The sources of trace_ray, hit parameters and ray, in order. */
#define HK_RT_TRACE_ARGS 11

struct hk_rt_site_args {
   nir_variable *vars[HK_RT_TRACE_ARGS];
   /* Bit i: every trace site passes values[i] as argument i. */
   uint32_t constant;
   uint32_t values[HK_RT_TRACE_ARGS];
   /* Ray flag bits known at every site. */
   uint32_t flag_ones, flag_zeros;
};

/* A kernel that needs more instructions than this with every call inlined is
 * built from continuations instead. */
#define HK_RT_MAX_INLINED_INSTRS (1u << 20)

/* What the function of a stage is built from.  An intersection shader's reports
 * call the any-hit shader of its hit group, so each any-hit shader that it is
 * paired with takes a function of its own.  `ahit` is NULL if the hit group has
 * none, and for all other stages. */
struct hk_rt_function_key {
   const nir_shader *stage, *ahit;
};

DERIVE_HASH_TABLE(hk_rt_function_key);

struct hk_rt_compiler {
   struct hk_ray_tracing_pipeline *pipeline;
   VkPipelineCreateFlags2KHR flags;
   bool position_fetch;
   bool uses_tri_pos;
   bool native_agx;
   bool callable_dispatch;
   bool has_hit_object_frame;
   bool global_stack;
   bool const_data_oom;
   bool has_chit;
   bool has_miss;
   bool used_single_hit;

   struct {
      uint32_t miss_index;
      nir_variable *value;
      nir_variable *record_ptr;
   } const_miss[8];
   unsigned const_miss_count;

   struct hk_rt_shader_state state;
   nir_variable *native_query;
   /* Hit kind reported by the intersection shader of a committed generated
    * (procedural) hit; triangle hits derive theirs from the facing bit. */
   nir_variable *native_hit_kind;
   nir_variable *native_hit_attribs;

   /* By trace depth, then hk_rt_function_key. */
   struct hash_table **functions;
   struct hash_table *function_depths;
   struct hash_table *callable_parts;
   struct hash_table *callable_functions;
   struct hk_rt_callable_context **callable_contexts;
   /* Megakernel variables backed by a descriptor binding (hk_rt_binding_var). */
   struct set *binding_vars;
   /* Per-stage constant_data base offsets (stored as offset + 1) and merged
    * slices for content deduplication across stages and split parts. */
   struct hash_table *stage_const_offsets;
   struct util_dynarray const_slices;
   uint32_t max_depth;

   /* Continuation mode (hk_rt_cont_split): every stage is called at depth 0
    * and only from the scheduler loop, whose pc and parts live in `cont`. */
   bool continuation;
   /* Some part traces a ray, so the scheduler needs its traversal state. */
   bool cont_traces;
   struct hk_rt_callable_context *cont;
   nir_variable *cont_stack_limit;
   uint32_t cont_stack_size, cont_max_frame;

   /* Shared trace site (hk_rt_share_trace_sites): only raygen is split into
    * parts, which a loop around one trace site runs.  Every frame has a fixed
    * place: raygen's, the callee's at callee_base, and at payload_window,
    * relative to the callee, the payload of the trace in progress. */
   bool shared_site;
   uint32_t callee_base, payload_window, raygen_locals;
   uint32_t shared_stack_size;
   struct hk_rt_site_args site_args;
   /* Payload offset in raygen's frame, by call index. */
   struct util_dynarray site_payloads;

   struct hk_rt_stack_sizes sizes;
};

static uint32_t
hk_rt_function_stack_size(struct hk_rt_compiler *compiler,
                          nir_function *function)
{
   for (unsigned depth = 0; depth <= compiler->max_depth; ++depth) {
      hash_table_foreach (compiler->functions[depth], entry) {
         if (entry->data == function) {
            const struct hk_rt_function_key *key = entry->key;
            return key->stage->scratch_size;
         }
      }
   }
   return 0;
}

static void
hk_ray_tracing_state_init(nir_shader *nir, struct hk_rt_compiler *compiler)
{
   struct hk_rt_shader_state *state = &compiler->state;

#define VAR(field, type, name)                                                 \
   state->field = nir_variable_create(nir, nir_var_shader_temp, type, name)

   VAR(bvh_base, glsl_uint64_t_type(), "bvh_base");
   VAR(flags, glsl_uint_type(), "flags");
   VAR(cull_mask, glsl_uint_type(), "cull_mask");
   VAR(sbt_offset, glsl_uint_type(), "sbt_offset");
   VAR(sbt_stride, glsl_uint_type(), "sbt_stride");
   VAR(miss_index, glsl_uint_type(), "miss_index");
   VAR(origin, glsl_vec_type(3), "origin");
   VAR(tmin, glsl_float_type(), "tmin");
   VAR(dir, glsl_vec_type(3), "dir");
   VAR(tmax, glsl_float_type(), "tmax");

   VAR(instance_addr, glsl_uint64_t_type(), "instance_addr");
   VAR(primitive_id, glsl_uint_type(), "primitive_id");
   VAR(geometry_id_and_flags, glsl_uint_type(), "geometry_id_and_flags");
   VAR(hit_kind, glsl_uint_type(), "hit_kind");
   VAR(sbt_index, glsl_uint_type(), "sbt_index");

   VAR(shader_record_ptr, glsl_uint64_t_type(), "shader_record_ptr");
   VAR(stack_ptr, glsl_uint_type(), "stack_ptr");
   VAR(shader_call_data_offset, glsl_uint_type(), "shader_call_data_offset");

   VAR(accept, glsl_bool_type(), "accept");
   VAR(terminate, glsl_bool_type(), "terminate");
   VAR(opaque, glsl_bool_type(), "opaque");

   if (compiler->native_agx) {
      if (compiler->uses_tri_pos) {
         const struct glsl_type *vec3 = glsl_vector_type(GLSL_TYPE_FLOAT, 3);
         VAR(tri_pos[0], vec3, "tri_pos0");
         VAR(tri_pos[1], vec3, "tri_pos1");
         VAR(tri_pos[2], vec3, "tri_pos2");
      }
      VAR(instance_id, glsl_uint_type(), "instance_id");
      VAR(instance_custom_index, glsl_uint_type(), "instance_custom_index");
   } else if (compiler->position_fetch) {
      VAR(primitive_addr, glsl_uint64_t_type(), "primitive_addr");
   }

   VAR(single_hit, glsl_bool_type(), "rt.single_hit");
   VAR(hit_base_value, glsl_uint_type(), "rt.hit_base_value");
   VAR(hit_base_record_ptr, glsl_uint64_t_type(), "rt.hit_base_record_ptr");

#undef VAR
}

static uint32_t
hk_rt_stage_scan_hit_fields(const nir_shader *nir, bool pre_deref_lowering)
{
   uint32_t fields = 0;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               if (pre_deref_lowering &&
                   nir_deref_mode_is(nir_instr_as_deref(instr),
                                     nir_var_ray_hit_attrib)) {
                  fields |= HK_RT_HIT_FIELD_BARYCENTRICS;
               }
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_ray_world_to_object:
            case nir_intrinsic_load_ray_object_to_world:
            case nir_intrinsic_load_ray_object_origin:
            case nir_intrinsic_load_ray_object_direction:
               fields |= HK_RT_HIT_FIELD_INSTANCE_ADDR;
               break;
            case nir_intrinsic_load_instance_id:
               fields |= HK_RT_HIT_FIELD_INSTANCE_ID;
               break;
            case nir_intrinsic_load_ray_instance_custom_index:
               fields |= HK_RT_HIT_FIELD_INSTANCE_CUSTOM_INDEX;
               break;
            case nir_intrinsic_load_primitive_id:
               fields |= HK_RT_HIT_FIELD_PRIMITIVE_ID;
               break;
            case nir_intrinsic_load_ray_geometry_index:
               fields |= HK_RT_HIT_FIELD_GEOMETRY_INDEX;
               break;
            case nir_intrinsic_load_ray_t_max:
               fields |= HK_RT_HIT_FIELD_TMAX;
               break;
            case nir_intrinsic_load_ray_hit_kind:
               fields |= HK_RT_HIT_FIELD_HIT_KIND;
               break;
            case nir_intrinsic_load_ray_triangle_vertex_positions:
               fields |= HK_RT_HIT_FIELD_TRI_POS;
               break;
            case nir_intrinsic_load_scratch:
               if (!pre_deref_lowering)
                  fields |= HK_RT_HIT_FIELD_BARYCENTRICS;
               break;
            default:
               break;
            }
         }
      }
   }

   return fields;
}

static uint32_t
hk_rt_stage_hit_fields(const struct hk_rt_stage_nir *stage)
{
   return stage->used_hit_fields_valid
             ? stage->used_hit_fields
             : hk_rt_stage_scan_hit_fields(stage->nir, false);
}

static bool
hk_rt_pipeline_uses_tri_pos(const struct hk_ray_tracing_pipeline *pipeline)
{
   for (uint32_t i = 0; i < pipeline->stage_count; ++i) {
      const struct hk_rt_stage_nir *stage = pipeline->stages[i];
      if (!stage)
         continue;
      if (hk_rt_stage_hit_fields(stage) & HK_RT_HIT_FIELD_TRI_POS)
         return true;
      if (!stage->nir)
         continue;
      nir_foreach_function_impl(impl, stage->nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_hit_object_load &&
                   nir_intrinsic_hit_object_value(intr) ==
                      nir_hit_object_value_triangle_vertex_positions)
                  return true;
            }
         }
      }
   }
   return false;
}

static struct hk_sbt_entry
hk_load_hit_sbt_entry(nir_builder *b, struct hk_rt_compiler *compiler,
                      nir_def *sbt_index)
{
   struct hk_rt_shader_state *state = &compiler->state;
   if (!state->single_hit)
      return hk_load_sbt_entry(b, sbt_index, HK_RT_CMD_HIT_ADDRESS);

   compiler->used_single_hit = true;
   nir_if *nif = nir_push_if(b, nir_load_var(b, state->single_hit));
   nif->control = nir_selection_control_dont_flatten;
   nir_def *fast_val = nir_load_var(b, state->hit_base_value);
   nir_def *fast_ptr = nir_load_var(b, state->hit_base_record_ptr);
   nir_push_else(b, NULL);
   struct hk_sbt_entry dyn =
      hk_load_sbt_entry(b, sbt_index, HK_RT_CMD_HIT_ADDRESS);
   nir_pop_if(b, NULL);
   return (struct hk_sbt_entry){
      .value = nir_if_phi(b, fast_val, dyn.value),
      .shader_record_ptr = nir_if_phi(b, fast_ptr, dyn.shader_record_ptr),
   };
}

static bool
hk_rt_const_u32(nir_def *def, uint32_t *out)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   if (nir_scalar_is_const(s)) {
      *out = (uint32_t)nir_scalar_as_uint(s);
      return true;
   }
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(s0) && nir_scalar_is_const(s1)) {
         *out = (uint32_t)(nir_scalar_as_uint(s0) & nir_scalar_as_uint(s1));
         return true;
      }
   }
   return false;
}

static struct hk_sbt_entry
hk_load_miss_sbt_entry(nir_builder *b, struct hk_rt_compiler *compiler,
                       nir_def *miss_index)
{
   uint32_t idx = 0;
   if (hk_rt_const_u32(miss_index, &idx)) {
      for (unsigned i = 0; i < compiler->const_miss_count; ++i) {
         if (compiler->const_miss[i].miss_index == idx) {
            return (struct hk_sbt_entry){
               .value = nir_load_var(b, compiler->const_miss[i].value),
               .shader_record_ptr =
                  nir_load_var(b, compiler->const_miss[i].record_ptr),
            };
         }
      }
      if (compiler->const_miss_count < ARRAY_SIZE(compiler->const_miss)) {
         const unsigned slot = compiler->const_miss_count++;
         compiler->const_miss[slot].miss_index = idx;
         compiler->const_miss[slot].value = nir_variable_create(
            b->shader, nir_var_shader_temp, glsl_uint_type(), "rt.miss_val");
         compiler->const_miss[slot].record_ptr = nir_variable_create(
            b->shader, nir_var_shader_temp, glsl_uint64_t_type(),
            "rt.miss_ptr");
         return (struct hk_sbt_entry){
            .value = nir_load_var(b, compiler->const_miss[slot].value),
            .shader_record_ptr =
               nir_load_var(b, compiler->const_miss[slot].record_ptr),
         };
      }
   }

   return hk_load_sbt_entry(b, miss_index, HK_RT_CMD_MISS_ADDRESS);
}

static void
hk_ray_traversal_state_init(nir_function_impl *impl,
                            struct hk_ray_traversal_state *state)
{
   state->origin =
      nir_local_variable_create(impl, glsl_vec_type(3), "traversal.origin");
   state->dir =
      nir_local_variable_create(impl, glsl_vec_type(3), "traversal.dir");
   state->inv_dir =
      nir_local_variable_create(impl, glsl_vec_type(3), "traversal.inv_dir");
   state->bvh_base = nir_local_variable_create(impl, glsl_uint64_t_type(),
                                               "traversal.bvh_base");
   state->current_node = nir_local_variable_create(impl, glsl_uint_type(),
                                                   "traversal.current_node");
   state->stack_base =
      nir_local_variable_create(impl, glsl_uint_type(), "traversal.stack_base");
   state->stack_ptr =
      nir_local_variable_create(impl, glsl_uint_type(), "traversal.stack_ptr");
   state->stack = nir_local_variable_create(
      impl,
      glsl_array_type(glsl_uint_type(), HK_MAX_TLAS_DEPTH + HK_MAX_BLAS_DEPTH,
                      0),
      "traversal.stack");
   state->hit =
      nir_local_variable_create(impl, glsl_bool_type(), "traversal.hit");

   state->instance_addr = nir_local_variable_create(impl, glsl_uint64_t_type(),
                                                    "traversal.instance_addr");
   state->sbt_offset_and_flags = nir_local_variable_create(
      impl, glsl_uint_type(), "traversal.sbt_offset_and_flags");
}

/*
 * Inline one application stage as a NIR function of the megakernel, creating
 * the function on first use so a stage referenced by several groups is emitted
 * once.
 */
static bool
hk_rt_has_binding(const nir_variable *var)
{
   return !var->data.bindless &&
          (var->data.mode & (nir_var_image | nir_var_uniform |
                             nir_var_mem_ssbo | nir_var_mem_ubo));
}

/* Permissive qualifiers hold on a merged descriptor binding only when every
 * declaration asserts them (bitwise AND); restrictive qualifiers must hold if
 * any declaration requests them (bitwise OR). ACCESS_CAN_REORDER is always
 * cleared so nir_opt_access() re-infers it for the whole megakernel.
 *
 * nir_variable_data::access currently stores the low 9 bits of
 * enum gl_access_qualifier, where the permissive flags are RESTRICT,
 * NON_READABLE, NON_WRITEABLE, and NON_TEMPORAL; higher permissive flags are
 * listed as well so the split remains sound if that bitfield widens. */
static const uint32_t hk_rt_permissive_access =
   ACCESS_RESTRICT |
   ACCESS_NON_READABLE |
   ACCESS_NON_WRITEABLE |
   ACCESS_NON_TEMPORAL |
   ACCESS_CAN_SPECULATE |
   ACCESS_IN_BOUNDS |
   ACCESS_SMEM_AMD |
   ACCESS_ISTREAM_PAN |
   ACCESS_ESTREAM_PAN |
   ACCESS_BUFFER_DESCRIPTOR_AGX |
   ACCESS_BUFFER_BINDING_AGX |
   ACCESS_UBO_GRANULE_64_AGX |
   ACCESS_ROBUST_PER_ELEMENT |
   ACCESS_COMPOSITE_PART;

static enum gl_access_qualifier
hk_rt_sanitize_binding_access(enum gl_access_qualifier access)
{
   access &= ~ACCESS_CAN_REORDER;
   if (access & (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC))
      access &= ~ACCESS_CAN_SPECULATE;
   if (access & ACCESS_ROBUST_PER_COMPONENT)
      access &= ~ACCESS_ROBUST_PER_ELEMENT;
   return access;
}

static void
hk_rt_merge_binding_var(nir_variable *shared, const nir_variable *var)
{
   const uint32_t shared_access = shared->data.access;
   const uint32_t var_access = var->data.access;
   const uint32_t permissive =
      (shared_access & var_access) & hk_rt_permissive_access;
   const uint32_t restrictive =
      (shared_access | var_access) &
      ~(hk_rt_permissive_access | (uint32_t)ACCESS_CAN_REORDER);

   shared->data.access =
      hk_rt_sanitize_binding_access(
         (enum gl_access_qualifier)(permissive | restrictive));
   shared->data.read_only &= var->data.read_only;

   if (!(shared->data.access & ACCESS_NON_WRITEABLE)) {
      if (shared->data.resource_type == nir_resource_type_read_only_image)
         shared->data.resource_type = nir_resource_type_read_write_image;
      else if (shared->data.resource_type ==
               nir_resource_type_read_only_storage_buffer)
         shared->data.resource_type =
            nir_resource_type_read_write_storage_buffer;
   } else if (shared->data.resource_type == 0) {
      shared->data.resource_type = var->data.resource_type;
   }
}

/* Reconcile deref intrinsics after all RT stages are inlined so per-intrinsic
 * access qualifiers never retain permissive bits lost during binding merging
 * (or drop memory-model restrictive qualifiers added by another stage). */
static void
hk_rt_reconcile_binding_access(nir_shader *shader,
                               const struct set *binding_vars)
{
   if (!binding_vars || binding_vars->entries == 0)
      return;

   const enum gl_access_qualifier binding_permissive_mask =
      ACCESS_RESTRICT | ACCESS_NON_READABLE | ACCESS_NON_WRITEABLE;
   const enum gl_access_qualifier binding_restrictive_mask =
      ACCESS_COHERENT | ACCESS_VOLATILE;

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_has_access(intr) ||
                nir_intrinsic_infos[intr->intrinsic].num_srcs == 0)
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (!deref)
               continue;
            nir_variable *var = nir_deref_instr_get_variable(deref);
            if (!var || !_mesa_set_search(binding_vars, var))
               continue;

            enum gl_access_qualifier access = nir_intrinsic_access(intr);
            access &= ~ACCESS_CAN_REORDER;
            access &= ~(binding_permissive_mask & ~var->data.access);
            access |= var->data.access & binding_restrictive_mask;
            if (access & (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_ATOMIC))
               access &= ~ACCESS_CAN_SPECULATE;
            nir_intrinsic_set_access(intr, access);
         }
      }
   }
}

/* Every inlined function that names a descriptor binding shares one megakernel
 * variable for it: the stages, and the parts a callable is split into at its
 * calls, access the same memory, and both NIR's access inference and
 * hk_nir_forward_image_stores reason per variable. Declarations of a binding
 * with another type keep their own variable. */
static nir_variable *
hk_rt_binding_var(struct hk_rt_compiler *compiler, const nir_variable *var)
{
   if (!hk_rt_has_binding(var))
      return NULL;
   set_foreach(compiler->binding_vars, entry) {
      nir_variable *shared = (nir_variable *)entry->key;
      if (shared->data.mode == var->data.mode &&
          shared->data.descriptor_set == var->data.descriptor_set &&
          shared->data.binding == var->data.binding &&
          shared->type == var->type &&
          shared->data.image.format == var->data.image.format) {
         hk_rt_merge_binding_var(shared, var);
         return shared;
      }
   }
   return NULL;
}

/* Append a stage's constant_data blob into the megakernel's constant_data with
 * 16-byte alignment, deduplicating both per stage pointer (same stage inlined
 * across depths) and by identical byte slice (continuation/callable parts or
 * distinct stages sharing a lookup table). */
static uint32_t
hk_rt_merge_stage_constants(nir_shader *megakernel,
                            struct hk_rt_compiler *compiler,
                            nir_shader *stage)
{
   if (!stage->constant_data_size || !stage->constant_data)
      return 0;

   struct hash_entry *entry =
      _mesa_hash_table_search(compiler->stage_const_offsets, stage);
   if (entry)
      return (uint32_t)((uintptr_t)entry->data - 1u);

   util_dynarray_foreach(&compiler->const_slices, struct hk_rt_const_slice, s) {
      if (s->size == stage->constant_data_size &&
          memcmp((const uint8_t *)megakernel->constant_data + s->offset,
                 stage->constant_data, s->size) == 0) {
         _mesa_hash_table_insert(compiler->stage_const_offsets, stage,
                                 (void *)(uintptr_t)(s->offset + 1u));
         return s->offset;
      }
   }

   const uint32_t old_size = megakernel->constant_data_size;
   const uint32_t max_size = (uint32_t)INT32_MAX - HK_MIN_UBO_ALIGNMENT;
   if (old_size > max_size - 15u) {
      compiler->const_data_oom = true;
      return 0;
   }
   const uint32_t offset = ALIGN_POT(old_size, 16u);
   if (stage->constant_data_size > max_size - offset) {
      compiler->const_data_oom = true;
      return 0;
   }
   const uint32_t new_size = offset + stage->constant_data_size;
   void *new_data = rerzalloc_size(megakernel, megakernel->constant_data,
                                   old_size, new_size);
   if (!new_data) {
      compiler->const_data_oom = true;
      return 0;
   }
   memcpy((uint8_t *)new_data + offset, stage->constant_data,
          stage->constant_data_size);
   megakernel->constant_data = new_data;
   megakernel->constant_data_size = new_size;

   struct hk_rt_const_slice slice = {
      .offset = offset,
      .size = stage->constant_data_size,
   };
   util_dynarray_append(&compiler->const_slices, slice);
   _mesa_hash_table_insert(compiler->stage_const_offsets, stage,
                           (void *)(uintptr_t)(offset + 1u));
   return offset;
}

/* Call a stage.  `ahit` is the other half of its hk_rt_function_key. */
static void
hk_rt_call_function(nir_builder *b, struct hk_rt_compiler *compiler,
                    nir_shader *stage, const nir_shader *ahit, bool trace_call)
{
   assert(!ahit || stage->info.stage == MESA_SHADER_INTERSECTION);

   /* The backend has no recursive call instruction. Reuse each function only
    * within the same trace depth so the inliner sees an acyclic call graph.
    * Callable and any-hit calls stay at the invoking trace depth. Continuation
    * parts are leaves called once from the scheduler, so one copy serves
    * every depth. */
   unsigned depth = 0;
   if (!compiler->continuation) {
      struct hash_entry *caller = _mesa_hash_table_search(
         compiler->function_depths, b->impl->function);
      depth = caller ? (uintptr_t)caller->data : 0;
      depth += trace_call;
      if (depth > compiler->max_depth)
         return; /* Execution beyond the declared maximum depth is undefined. */
   }
   nir_function *function;
   const struct hk_rt_function_key key = {.stage = stage, .ahit = ahit};
   struct hash_entry *entry =
      _mesa_hash_table_search(compiler->functions[depth], &key);
   if (entry) {
      function = entry->data;
   } else {
      nir_function_impl *stage_entrypoint = nir_shader_get_entrypoint(stage);
      nir_function_impl *copy = nir_function_impl_clone(b->shader,
                                                        stage_entrypoint);

      struct hash_table *var_remap = _mesa_pointer_hash_table_create(NULL);
      bool merged_constants = false;
      uint32_t const_offset = 0;

      nir_foreach_block (block, copy) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_constant &&
                   stage->constant_data_size > 0) {
                  if (!merged_constants) {
                     const_offset =
                        hk_rt_merge_stage_constants(b->shader, compiler, stage);
                     merged_constants = true;
                  }
                  if (!compiler->const_data_oom && const_offset > 0) {
                     nir_intrinsic_set_base(
                        intr, nir_intrinsic_base(intr) + (int)const_offset);
                  }
               }
               continue;
            }
            if (instr->type != nir_instr_type_deref)
               continue;

            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var ||
                deref->var->data.mode == nir_var_function_temp)
               continue;

            struct hash_entry *var_entry =
               _mesa_hash_table_search(var_remap, deref->var);
            if (!var_entry) {
               nir_variable *new_var = hk_rt_binding_var(compiler, deref->var);
               if (!new_var) {
                  new_var = nir_variable_clone(deref->var, b->shader);
                  nir_shader_add_variable(b->shader, new_var);
                  if (hk_rt_has_binding(new_var)) {
                     new_var->data.access =
                        hk_rt_sanitize_binding_access(new_var->data.access);
                     _mesa_set_add(compiler->binding_vars, new_var);
                  }
               }
               var_entry = _mesa_hash_table_insert(var_remap, deref->var,
                                                   new_var);
            }
            deref->var = var_entry->data;
         }
      }

      function = nir_function_create(
         b->shader, ralloc_asprintf(b->shader, "%s.depth%u",
            _mesa_shader_stage_to_string(stage->info.stage), depth));
      nir_function_set_impl(function, copy);

      ralloc_free(var_remap);

      _mesa_hash_table_insert(compiler->functions[depth],
                              ralloc_memdup(compiler->functions[depth], &key,
                                            sizeof(key)), function);
      _mesa_hash_table_insert(compiler->function_depths, function,
                             (void *)(uintptr_t)depth);
      struct hash_entry *part =
         _mesa_hash_table_search(compiler->callable_parts, stage);
      if (part)
         _mesa_hash_table_insert(compiler->callable_functions, function,
                                part->data);
   }

   nir_build_call(b, function, 0, NULL);

   switch (stage->info.stage) {
   case MESA_SHADER_RAYGEN:
      compiler->sizes.raygen =
         MAX2(compiler->sizes.raygen, stage->scratch_size);
      break;
   case MESA_SHADER_ANY_HIT:
      compiler->sizes.any_hit =
         MAX2(compiler->sizes.any_hit, stage->scratch_size);
      break;
   case MESA_SHADER_CLOSEST_HIT:
      compiler->sizes.closest_hit =
         MAX2(compiler->sizes.closest_hit, stage->scratch_size);
      break;
   case MESA_SHADER_MISS:
      compiler->sizes.miss = MAX2(compiler->sizes.miss, stage->scratch_size);
      break;
   case MESA_SHADER_INTERSECTION:
      compiler->sizes.intersection =
         MAX2(compiler->sizes.intersection, stage->scratch_size);
      break;
   case MESA_SHADER_CALLABLE:
      compiler->sizes.callable =
         MAX2(compiler->sizes.callable,
              stage->scratch_size + (compiler->callable_dispatch
                 ? HK_RT_CALLABLE_RETURN_SIZE : 0));
      break;
   default:
      UNREACHABLE("Invalid ray tracing stage");
   }
}

/* Call any stage but an intersection shader (hk_rt_emit_isec_call). */
static void
hk_call_ray_tracing_stage(nir_builder *b, struct hk_rt_compiler *compiler,
                          nir_shader *stage, bool trace_call)
{
   assert(stage->info.stage != MESA_SHADER_INTERSECTION);
   hk_rt_call_function(b, compiler, stage, NULL, trace_call);
}

/*
 * Which stage of a shader group a call site dispatches through.
 * HK_RT_GROUP_RECURSIVE is the group's callable stage (general or closest-hit),
 * filtered by `stage_filter`; the other two are reached from inside traversal.
 */
enum hk_rt_group_stage {
   HK_RT_GROUP_RECURSIVE,
   HK_RT_GROUP_AHIT,
   HK_RT_GROUP_ISEC,
};

struct hk_rt_stage_call {
   nir_shader *stage;
   /* The any-hit shader paired with an intersection shader's group, else NULL:
    * reportIntersectionEXT lowering binds it to the intersection body. */
   nir_shader *ahit;
   uint32_t used_hit_fields;
};

/* The stage that `group` runs through `which`, or VK_SHADER_UNUSED_KHR if that
 * would have no effect. */
static uint32_t
hk_rt_group_stage_index(const struct hk_ray_tracing_pipeline *pipeline,
                        const struct hk_ray_tracing_group *group,
                        enum hk_rt_group_stage which)
{
   const uint32_t index = which == HK_RT_GROUP_AHIT   ? group->ahit_index
                          : which == HK_RT_GROUP_ISEC ? group->isec_index
                                                      : group->recursive_index;
   return index != VK_SHADER_UNUSED_KHR && pipeline->stages[index]->noop
             ? VK_SHADER_UNUSED_KHR
             : index;
}

static bool
hk_rt_pipeline_runs(const struct hk_ray_tracing_pipeline *pipeline,
                    enum hk_rt_group_stage which, mesa_shader_stage stage_filter)
{
   for (uint32_t i = 0; i < pipeline->group_count; ++i) {
      const uint32_t index =
         hk_rt_group_stage_index(pipeline, &pipeline->groups[i], which);
      if (index != VK_SHADER_UNUSED_KHR &&
          (which != HK_RT_GROUP_RECURSIVE ||
           pipeline->stages[index]->nir->info.stage == stage_filter))
         return true;
   }
   return false;
}

/* Whether an any-hit shader has no observable side effects outside deciding
 * whether to accept, ignore, or terminate the current candidate. Such a shader
 * may read memory, textures, or payload and write only its own local frame,
 * never the incoming payload or global/buffer/image/shared memory. When every
 * reachable any-hit shader is pure and no closest-hit shader can run, promoting
 * the ray to TerminateOnFirstHitKHR preserves the exact hit/miss outcome under
 * Vulkan's unspecified traversal order while enabling hardware first-hit early
 * exit and stopping candidate traversal after the first accepted hit. */
static bool
hk_rt_stage_ahit_pure(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_ANY_HIT)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            switch (instr->type) {
            case nir_instr_type_alu:
            case nir_instr_type_tex:
            case nir_instr_type_load_const:
            case nir_instr_type_undef:
            case nir_instr_type_deref:
            case nir_instr_type_phi:
               break;
            case nir_instr_type_jump: {
               nir_jump_instr *jump = nir_instr_as_jump(instr);
               if (jump->type != nir_jump_break &&
                   jump->type != nir_jump_continue &&
                   jump->type != nir_jump_return &&
                   jump->type != nir_jump_halt)
                  return false;
               break;
            }
            case nir_instr_type_intrinsic: {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (nir_intrinsic_has_access(intr) &&
                   (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
                  return false;

               switch (intr->intrinsic) {
               case nir_intrinsic_ignore_ray_intersection:
               case nir_intrinsic_terminate_ray:
                  break;
               case nir_intrinsic_store_scratch: {
                  /* Constant scratch offsets address this stage's own frame;
                   * incoming payload stores add load_shader_call_data_offset
                   * and are rejected. */
                  nir_scalar off =
                     nir_scalar_chase_movs(nir_get_scalar(intr->src[1].ssa, 0));
                  if (!nir_scalar_is_const(off))
                     return false;
                  break;
               }
               case nir_intrinsic_store_deref: {
                  nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
                  if (!deref || !nir_deref_mode_is(deref, nir_var_function_temp))
                     return false;
                  break;
               }
               default:
                  if (!(nir_intrinsic_infos[intr->intrinsic].flags &
                        NIR_INTRINSIC_CAN_ELIMINATE))
                     return false;
                  break;
               }
               break;
            }
            default:
               return false;
            }
         }
      }
   }
   return true;
}

static bool
hk_rt_pipeline_ahit_pure(const struct hk_ray_tracing_pipeline *pipeline)
{
   for (uint32_t i = 0; i < pipeline->group_count; ++i) {
      const uint32_t index =
         hk_rt_group_stage_index(pipeline, &pipeline->groups[i],
                                 HK_RT_GROUP_AHIT);
      if (index == VK_SHADER_UNUSED_KHR)
         continue;
      if (!hk_rt_stage_ahit_pure(pipeline->stages[index]->nir))
         return false;
   }
   return true;
}

/* Whether the application promises that a record never lacks this shader.  Its
 * groups may name one that hk_rt_group_stage_index() drops, and those records
 * have none after all. */
static bool
hk_rt_never_null(const struct hk_rt_compiler *compiler,
                 enum hk_rt_group_stage which, mesa_shader_stage stage_filter)
{
   VkPipelineCreateFlags2KHR flag;
   if (which == HK_RT_GROUP_AHIT) {
      stage_filter = MESA_SHADER_ANY_HIT;
      flag = VK_PIPELINE_CREATE_2_RAY_TRACING_NO_NULL_ANY_HIT_SHADERS_BIT_KHR;
   } else if (which == HK_RT_GROUP_ISEC) {
      stage_filter = MESA_SHADER_INTERSECTION;
      flag = VK_PIPELINE_CREATE_2_RAY_TRACING_NO_NULL_INTERSECTION_SHADERS_BIT_KHR;
   } else if (stage_filter == MESA_SHADER_CLOSEST_HIT) {
      flag = VK_PIPELINE_CREATE_2_RAY_TRACING_NO_NULL_CLOSEST_HIT_SHADERS_BIT_KHR;
   } else if (stage_filter == MESA_SHADER_MISS) {
      flag = VK_PIPELINE_CREATE_2_RAY_TRACING_NO_NULL_MISS_SHADERS_BIT_KHR;
   } else {
      return false;
   }
   if (!(compiler->flags & flag))
      return false;

   const struct hk_ray_tracing_pipeline *pipeline = compiler->pipeline;
   for (uint32_t i = 0; i < pipeline->stage_count; ++i) {
      if (pipeline->stages[i]->noop &&
          pipeline->stages[i]->nir->info.stage == stage_filter)
         return false;
   }
   return true;
}

/*
 * Collect the distinct stage bodies the pipeline's groups select through
 * `which`.  Several groups commonly name the same stage; emitting one inlined
 * copy per call site instead of one per group keeps a closest-hit shared by N
 * hit groups from appearing N times at every traceRayEXT.  The groups are
 * indistinguishable inside the stage: the shader record pointer was already
 * taken from the SBT record itself, not from the group.
 *
 * `ranges` receives the group handles that select each call. Both arrays must
 * hold group_count entries.
 */
static unsigned
hk_rt_collect_stage_calls(struct hk_rt_compiler *compiler,
                          enum hk_rt_group_stage which,
                          mesa_shader_stage stage_filter,
                          struct hk_rt_stage_call *calls,
                          struct hk_rt_handle_range *ranges,
                          uint32_t *range_count)
{
   unsigned count = 0;
   uint32_t handles = 0;

   for (uint32_t i = 0; i < compiler->pipeline->group_count; i++) {
      const struct hk_ray_tracing_group *group = compiler->pipeline->groups + i;
      const uint32_t index =
         hk_rt_group_stage_index(compiler->pipeline, group, which);
      if (index == VK_SHADER_UNUSED_KHR)
         continue;

      const struct hk_rt_stage_nir *s = compiler->pipeline->stages[index];
      nir_shader *stage = s->nir;
      if (which == HK_RT_GROUP_RECURSIVE && stage->info.stage != stage_filter)
         continue;

      nir_shader *ahit = NULL;
      uint32_t hit_fields = hk_rt_stage_hit_fields(s);
      const uint32_t ahit_index =
         hk_rt_group_stage_index(compiler->pipeline, group, HK_RT_GROUP_AHIT);
      if (which == HK_RT_GROUP_ISEC && ahit_index != VK_SHADER_UNUSED_KHR) {
         const struct hk_rt_stage_nir *ahit_stage =
            compiler->pipeline->stages[ahit_index];
         ahit = ahit_stage->nir;
         hit_fields |= hk_rt_stage_hit_fields(ahit_stage);
      }

      unsigned j;
      for (j = 0; j < count; ++j) {
         if (calls[j].stage == stage && calls[j].ahit == ahit)
            break;
      }

      if (j == count) {
         calls[count++] = (struct hk_rt_stage_call){
            .stage = stage,
            .ahit = ahit,
            .used_hit_fields = hit_fields,
         };
      } else {
         calls[j].used_hit_fields |= hit_fields;
      }
      ranges[handles++] = (struct hk_rt_handle_range){
         .first = group->handle.index, .target = j,
      };
   }

   *range_count = hk_rt_merge_handle_ranges(ranges, handles);
   return count;
}

/* Whether `key`, which is in [lo, hi], is in the range; NULL if it always is. */
static nir_def *
hk_rt_in_range(nir_builder *b, nir_def *key, const struct hk_rt_handle_range *r,
               uint32_t lo, uint32_t hi)
{
   const bool above = lo >= r->first, below = hi <= r->last;

   if (above && below)
      return NULL;
   if (r->first == r->last)
      return nir_ieq_imm(b, key, r->first);
   if (above)
      return nir_ult_imm(b, key, r->last + 1);
   if (below)
      return nir_uge_imm(b, key, r->first);
   return nir_ult_imm(b, nir_iadd_imm(b, key, -(int64_t)r->first),
                      r->last - r->first + 1);
}

typedef void (*hk_rt_target_cb)(nir_builder *b, uint32_t target, void *data);

/* Up to this many ranges are tested one after the other. */
#define HK_RT_SWITCH_CHAIN 3

/* Compact structural signature used to cluster similar RT stages in a
 * multi-arm dispatch switch so prefix hoisting (agx_nir_opt_hoist_if_loads)
 * and tail merging (agx_nir_opt_tail_merge_if) see homogeneous subtrees. */
#define HK_RT_SIG_LEAD  96
#define HK_RT_SIG_TRAIL 32
#define HK_RT_SIG_MAX_OPS 4096

struct hk_rt_stage_sig {
   uint32_t orig_index;
   uint32_t used_hit_fields;
   uint32_t op_count;
   uint8_t tier; /* 0 = outlier lacking majority_fields, 1 = majority tier */
   uint8_t lead_len;
   uint8_t trail_len;
   uint32_t lead[HK_RT_SIG_LEAD];
   uint32_t trail[HK_RT_SIG_TRAIL];
};

static uint32_t
hk_rt_instr_sig_token(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov)
         return 0;
      const uint32_t bs = alu->def.bit_size == 16   ? 1u
                          : alu->def.bit_size == 64 ? 2u
                          : alu->def.bit_size == 1  ? 3u
                                                    : 0u;
      return (1u << 28) | ((uint32_t)alu->op << 8) | (bs << 4) |
             ((alu->def.num_components - 1u) & 0xfu);
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      uint32_t extra = 0;
      if (nir_intrinsic_infos[intr->intrinsic].has_dest) {
         const uint32_t bs = intr->def.bit_size == 16   ? 1u
                             : intr->def.bit_size == 64 ? 2u
                             : intr->def.bit_size == 1  ? 3u
                                                        : 0u;
         extra = (bs << 2) | ((intr->def.num_components - 1u) & 0x3u);
      }
      if (nir_intrinsic_has_atomic_op(intr))
         extra |= (((uint32_t)nir_intrinsic_atomic_op(intr) + 1u) & 0x1fu) << 4;
      else if (intr->intrinsic == nir_intrinsic_load_deref ||
               intr->intrinsic == nir_intrinsic_store_deref) {
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (deref)
            extra |= ((uint32_t)deref->modes & 0x1fu) << 4;
      }
      return (2u << 28) | ((uint32_t)intr->intrinsic << 10) | (extra & 0x3ffu);
   }
   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      return (3u << 28) | ((uint32_t)tex->op << 12) |
             ((uint32_t)tex->sampler_dim << 4) | (tex->is_shadow ? 2u : 0u) |
             (tex->is_array ? 1u : 0u);
   }
   default:
      return 0;
   }
}

static void
hk_rt_sig_push_lead(struct hk_rt_stage_sig *sig, uint32_t tok)
{
   if (sig->lead_len < HK_RT_SIG_LEAD)
      sig->lead[sig->lead_len++] = tok;
}

static void
hk_rt_sig_push_trail(struct hk_rt_stage_sig *sig, uint32_t tok)
{
   if (sig->trail_len < HK_RT_SIG_TRAIL)
      sig->trail[sig->trail_len++] = tok;
}

static void
hk_rt_sig_walk_forward(struct exec_list *list,
                       struct hk_rt_stage_sig *sig)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (sig->op_count >= HK_RT_SIG_MAX_OPS && sig->lead_len >= HK_RT_SIG_LEAD)
         return;
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            const uint32_t tok = hk_rt_instr_sig_token(instr);
            if (!tok)
               continue;
            if (sig->op_count < HK_RT_SIG_MAX_OPS)
               sig->op_count++;
            hk_rt_sig_push_lead(sig, tok);
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         hk_rt_sig_push_lead(sig, (4u << 28) | 1u);
         hk_rt_sig_walk_forward(&nif->then_list, sig);
         if (!nir_cf_list_is_empty_block(&nif->else_list)) {
            hk_rt_sig_push_lead(sig, (4u << 28) | 2u);
            hk_rt_sig_walk_forward(&nif->else_list, sig);
         }
         hk_rt_sig_push_lead(sig, (4u << 28) | 3u);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         hk_rt_sig_push_lead(sig, (4u << 28) | 4u);
         hk_rt_sig_walk_forward(&loop->body, sig);
         hk_rt_sig_push_lead(sig, (4u << 28) | 5u);
         break;
      }
      default:
         break;
      }
   }
}

static void
hk_rt_sig_walk_backward(struct exec_list *list,
                        struct hk_rt_stage_sig *sig)
{
   foreach_list_typed_reverse(nir_cf_node, node, node, list) {
      if (sig->trail_len >= HK_RT_SIG_TRAIL)
         return;
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr_reverse(instr, block) {
            const uint32_t tok = hk_rt_instr_sig_token(instr);
            if (!tok)
               continue;
            hk_rt_sig_push_trail(sig, tok);
            if (sig->trail_len >= HK_RT_SIG_TRAIL)
               return;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         hk_rt_sig_push_trail(sig, (4u << 28) | 3u);
         if (!nir_cf_list_is_empty_block(&nif->else_list)) {
            hk_rt_sig_walk_backward(&nif->else_list, sig);
            hk_rt_sig_push_trail(sig, (4u << 28) | 2u);
         }
         hk_rt_sig_walk_backward(&nif->then_list, sig);
         hk_rt_sig_push_trail(sig, (4u << 28) | 1u);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         hk_rt_sig_push_trail(sig, (4u << 28) | 5u);
         hk_rt_sig_walk_backward(&loop->body, sig);
         hk_rt_sig_push_trail(sig, (4u << 28) | 4u);
         break;
      }
      default:
         break;
      }
   }
}

static void
hk_rt_build_stage_sig(const struct hk_rt_stage_call *call, uint32_t orig_index,
                      struct hk_rt_stage_sig *sig)
{
   memset(sig, 0, sizeof(*sig));
   sig->orig_index = orig_index;
   sig->used_hit_fields = call->used_hit_fields;
   sig->tier = 1;
   if (call->stage) {
      nir_function_impl *impl = nir_shader_get_entrypoint(call->stage);
      if (impl) {
         hk_rt_sig_walk_forward(&impl->body, sig);
         hk_rt_sig_walk_backward(&impl->body, sig);
      }
   }
   if (call->ahit) {
      hk_rt_sig_push_lead(sig, (4u << 28) | 6u);
      nir_function_impl *impl = nir_shader_get_entrypoint(call->ahit);
      if (impl)
         hk_rt_sig_walk_forward(&impl->body, sig);
   }
}

static int
hk_rt_stage_sig_cmp(const void *va, const void *vb)
{
   const struct hk_rt_stage_sig *a = va;
   const struct hk_rt_stage_sig *b = vb;
   if (a->tier != b->tier)
      return a->tier < b->tier ? -1 : 1;

   const unsigned min_lead = MIN2(a->lead_len, b->lead_len);
   for (unsigned i = 0; i < min_lead; ++i) {
      if (a->lead[i] != b->lead[i])
         return a->lead[i] < b->lead[i] ? -1 : 1;
   }
   if (a->lead_len != b->lead_len)
      return a->lead_len < b->lead_len ? -1 : 1;

   const unsigned min_trail = MIN2(a->trail_len, b->trail_len);
   for (unsigned i = 0; i < min_trail; ++i) {
      if (a->trail[i] != b->trail[i])
         return a->trail[i] < b->trail[i] ? -1 : 1;
   }
   if (a->trail_len != b->trail_len)
      return a->trail_len < b->trail_len ? -1 : 1;

   if (a->used_hit_fields != b->used_hit_fields)
      return a->used_hit_fields < b->used_hit_fields ? -1 : 1;
   if (a->op_count != b->op_count)
      return a->op_count < b->op_count ? -1 : 1;
   return a->orig_index < b->orig_index ? -1 : (a->orig_index > b->orig_index ? 1 : 0);
}

static uint16_t
hk_rt_sig_similarity(const struct hk_rt_stage_sig *a,
                     const struct hk_rt_stage_sig *b)
{
   if (a->tier != b->tier)
      return 0;

   unsigned lcp = 0;
   const unsigned min_lead = MIN2(a->lead_len, b->lead_len);
   while (lcp < min_lead && a->lead[lcp] == b->lead[lcp])
      lcp++;

   unsigned lcs = 0;
   const unsigned min_trail = MIN2(a->trail_len, b->trail_len);
   while (lcs < min_trail && a->trail[lcs] == b->trail[lcs])
      lcs++;

   return (uint16_t)(2u * lcp + lcs);
}

static bool
hk_rt_ranges_contiguous(const struct hk_rt_handle_range *r, uint32_t n,
                        uint32_t lo, uint32_t hi)
{
   if (!n || lo < r[0].first || hi > r[n - 1].last)
      return false;
   for (uint32_t i = 1; i < n; ++i) {
      if (r[i - 1].last + 1 != r[i].first)
         return false;
   }
   return true;
}

static nir_def *
hk_rt_select_word(nir_builder *b, nir_def *idx, const uint32_t *words,
                  unsigned lo, unsigned hi)
{
   if (hi - lo == 1)
      return nir_imm_int(b, words[lo]);
   const unsigned mid = lo + (hi - lo) / 2;
   nir_def *a = hk_rt_select_word(b, idx, words, lo, mid);
   nir_def *c = hk_rt_select_word(b, idx, words, mid, hi);
   return nir_bcsel(b, nir_ult_imm(b, idx, mid), a, c);
}

/* Set `out` to the target of the range `key` is in, if any.  Like above, but
 * selects among a few ranges without branches. */
static void
hk_rt_select_target(nir_builder *b, nir_variable *out, nir_def *key,
                    const struct hk_rt_handle_range *r, uint32_t n, uint32_t lo,
                    uint32_t hi)
{
   if (n > 8) {
      const uint32_t mid = n / 2, split = r[mid].first;
      nir_push_if(b, nir_ult_imm(b, key, split));
      hk_rt_select_target(b, out, key, r, mid, lo, split - 1);
      nir_push_else(b, NULL);
      hk_rt_select_target(b, out, key, r + mid, n - mid, split, hi);
      nir_pop_if(b, NULL);
      return;
   }

   nir_def *target = nir_load_var(b, out);
   for (uint32_t i = 0; i < n; ++i) {
      nir_def *in = hk_rt_in_range(b, key, &r[i], lo, hi);
      nir_def *value = nir_imm_int(b, r[i].target);
      target = in ? nir_bcsel(b, in, value, target) : value;
   }
   nir_store_var(b, out, target, 0x1);
}

typedef void (*hk_rt_call_cb)(nir_builder *b, struct hk_rt_compiler *compiler,
                              const struct hk_rt_stage_call *call,
                              const void *data);

struct hk_rt_dispatch {
   struct hk_rt_compiler *compiler;
   const struct hk_rt_stage_call *calls;
   hk_rt_call_cb emit;
   const void *data;
};

static void
hk_rt_emit_dispatch_target(nir_builder *b, uint32_t target, void *data)
{
   const struct hk_rt_dispatch *dispatch = data;
   dispatch->emit(b, dispatch->compiler, &dispatch->calls[target],
                  dispatch->data);
}

/* Let each of the sorted ranges also take the handles up to the next one, and
 * merge the ranges that then touch and select the same target.  n > 0. */
static uint32_t
hk_rt_fill_handle_gaps(struct hk_rt_handle_range *r, uint32_t n)
{
   uint32_t m = 1;
   for (uint32_t i = 1; i < n; ++i) {
      if (r[m - 1].target == r[i].target) {
         r[m - 1].last = r[i].last;
      } else {
         r[m - 1].last = r[i].first - 1;
         r[m++] = r[i];
      }
   }
   return m;
}

/* The hit that a native trace committed. */
struct hk_rt_committed_hit {
   nir_def *q, *type;
   /* The geometry index and instance address, if the hit-record lookup loaded them. */
   nir_def *sbt_geo;
   nir_def *sbt_instance;
   uint32_t preloaded_fields;
   bool has_isec;
};

/* What the native stage emitters load hit state from. */
struct hk_rt_native_hit {
   nir_def *query;
   nir_def *shader_record_ptr;
   /* Geometry index and instance address, if known. */
   nir_def *geometry;
   nir_def *instance_addr;
   /* Type of the committed hit. */
   nir_def *type;
   uint32_t preloaded_fields;
   bool has_isec;
};

static nir_def *hk_rt_native_load_hit_fields(nir_builder *,
                                             struct hk_rt_compiler *,
                                             nir_def *, bool, bool, uint32_t,
                                             nir_def *, nir_def *, uint32_t);
static void hk_rt_native_load_committed(nir_builder *, struct hk_rt_compiler *,
                                        const struct hk_rt_committed_hit *,
                                        uint32_t);
static void hk_rt_emit_native_ahit(nir_builder *, struct hk_rt_compiler *,
                                   const struct hk_rt_stage_call *,
                                   const void *);
static void hk_rt_emit_native_isec(nir_builder *, struct hk_rt_compiler *,
                                   const struct hk_rt_stage_call *,
                                   const void *);
static void hk_rt_emit_native_chit(nir_builder *, struct hk_rt_compiler *,
                                   const struct hk_rt_stage_call *,
                                   const void *);

static uint32_t
hk_rt_dispatch_subtree_fields(const struct hk_rt_dispatch *dispatch,
                              const struct hk_rt_handle_range *r, uint32_t n,
                              uint32_t preloaded)
{
   if (!n)
      return 0;
   uint32_t common = dispatch->calls[r[0].target].used_hit_fields;
   for (uint32_t i = 1; i < n; ++i)
      common &= dispatch->calls[r[i].target].used_hit_fields;
   if (dispatch->emit == hk_rt_emit_native_isec) {
      common &= ~(HK_RT_HIT_FIELD_TMAX | HK_RT_HIT_FIELD_HIT_KIND |
                  HK_RT_HIT_FIELD_BARYCENTRICS);
   }
   return common & ~preloaded;
}

static bool
hk_rt_dispatch_hoist_subtree(nir_builder *b,
                             const struct hk_rt_dispatch *dispatch,
                             const struct hk_rt_handle_range *r, uint32_t n,
                             struct hk_rt_dispatch *out_dispatch,
                             struct hk_rt_native_hit *out_hit)
{
   const struct hk_rt_native_hit *hit = dispatch->data;
   const bool hoist_record_ptr =
      dispatch->emit != hk_rt_emit_native_isec && hit->shader_record_ptr != NULL;
   const uint32_t common_fields =
      hk_rt_dispatch_subtree_fields(dispatch, r, n, hit->preloaded_fields);
   if (!hoist_record_ptr && !common_fields)
      return false;

   *out_hit = *hit;
   *out_dispatch = *dispatch;
   out_dispatch->data = out_hit;

   if (hoist_record_ptr) {
      nir_store_var(b, dispatch->compiler->state.shader_record_ptr,
                    out_hit->shader_record_ptr, 0x1);
      out_hit->shader_record_ptr = NULL;
   }

   if (common_fields) {
      if (dispatch->emit == hk_rt_emit_native_ahit) {
         out_hit->geometry = hk_rt_native_load_hit_fields(
            b, dispatch->compiler, out_hit->query, false, true, common_fields,
            out_hit->geometry, out_hit->instance_addr,
            out_hit->preloaded_fields);
      } else if (dispatch->emit == hk_rt_emit_native_isec) {
         out_hit->geometry = hk_rt_native_load_hit_fields(
            b, dispatch->compiler, out_hit->query, false, false, common_fields,
            out_hit->geometry, out_hit->instance_addr,
            out_hit->preloaded_fields);
      } else {
         const struct hk_rt_committed_hit committed = {
            .q = out_hit->query,
            .type = out_hit->type,
            .sbt_geo = out_hit->geometry,
            .sbt_instance = out_hit->instance_addr,
            .preloaded_fields = out_hit->preloaded_fields,
            .has_isec = out_hit->has_isec,
         };
         hk_rt_native_load_committed(b, dispatch->compiler, &committed,
                                     common_fields);
      }
      out_hit->preloaded_fields |= common_fields;
   }
   return true;
}

/*
 * Emit each range's target once, run by the invocations whose `key` is in the
 * range. `key` is in [lo, hi].  This is a binary search: a subgroup that agrees
 * on the key makes log2(n) decisions instead of one per target, and nesting
 * stays shallow for pipelines with hundreds of shaders.
 *
 * When `hoist_dispatch` is non-NULL, contiguous subtrees hoist hit fields
 * shared by all arms in the subtree, peel small low-field outlier groups at the
 * boundary so the remaining majority arms share one hoisted hit-field load, and
 * split along similarity valleys (via `adj_sim`) within a balanced window so
 * structurally similar stages stay grouped in pure subtrees.
 */
static void
hk_rt_emit_switch_ex(nir_builder *b, nir_def *key,
                     const struct hk_rt_handle_range *r, uint32_t n,
                     uint32_t lo, uint32_t hi, hk_rt_target_cb emit, void *data,
                     const uint16_t *adj_sim,
                     const struct hk_rt_dispatch *hoist_dispatch)
{
   if (!n)
      return;

   struct hk_rt_dispatch sub_dispatch;
   struct hk_rt_native_hit sub_hit;
   const bool contiguous = n > 1 && hk_rt_ranges_contiguous(r, n, lo, hi);
   if (hoist_dispatch && contiguous &&
       hk_rt_dispatch_hoist_subtree(b, hoist_dispatch, r, n, &sub_dispatch,
                                    &sub_hit)) {
      hoist_dispatch = &sub_dispatch;
      data = &sub_dispatch;
   }

   if (n > HK_RT_SWITCH_CHAIN) {
      uint32_t mid = n / 2;
      bool peeled = false;
      if (hoist_dispatch && contiguous) {
         const uint32_t max_peel = MIN2(4u, MAX2(1u, n / 4u));
         const uint32_t preloaded =
            ((const struct hk_rt_native_hit *)hoist_dispatch->data)
               ->preloaded_fields;
         unsigned best_bits = 0;
         for (uint32_t k = 1; k <= max_peel && n - k >= 2; ++k) {
            const uint32_t rest = hk_rt_dispatch_subtree_fields(
               hoist_dispatch, r + k, n - k, preloaded);
            const unsigned bits = util_bitcount(rest);
            if (bits > best_bits) {
               best_bits = bits;
               mid = k;
               peeled = true;
            }
         }
         if (!peeled) {
            for (uint32_t k = 1; k <= max_peel && n - k >= 2; ++k) {
               const uint32_t rest = hk_rt_dispatch_subtree_fields(
                  hoist_dispatch, r, n - k, preloaded);
               const unsigned bits = util_bitcount(rest);
               if (bits > best_bits) {
                  best_bits = bits;
                  mid = n - k;
                  peeled = true;
               }
            }
         }
      }
      if (!peeled && adj_sim) {
         const uint32_t lo_mid = MAX2(1u, n / 4u);
         const uint32_t hi_mid = MIN2(n - 1u, n - n / 4u);
         uint16_t best_sim = UINT16_MAX;
         uint32_t best_dist = UINT32_MAX;
         for (uint32_t m = lo_mid; m <= hi_mid; ++m) {
            const uint16_t sim = adj_sim[m - 1];
            const uint32_t dist = m > n / 2 ? m - n / 2 : n / 2 - m;
            if (sim < best_sim || (sim == best_sim && dist < best_dist)) {
               best_sim = sim;
               best_dist = dist;
               mid = m;
            }
         }
      }
      const uint32_t split = r[mid].first;
      nir_push_if(b, nir_ult_imm(b, key, split));
      hk_rt_emit_switch_ex(b, key, r, mid, lo, split - 1, emit, data, adj_sim,
                           hoist_dispatch);
      nir_push_else(b, NULL);
      hk_rt_emit_switch_ex(b, key, r + mid, n - mid, split, hi, emit, data,
                           adj_sim ? adj_sim + mid : NULL, hoist_dispatch);
      nir_pop_if(b, NULL);
      return;
   }

   /* For a 3-range chain, peel the last range instead of the first when
    * pairing r[0] and r[1] unlocks more common hit fields or higher similarity
    * than pairing r[1] and r[2]. */
   if (n == 3) {
      bool peel_last = false;
      unsigned bits_first = 0, bits_last = 0;
      if (hoist_dispatch && contiguous) {
         const uint32_t preloaded =
            ((const struct hk_rt_native_hit *)hoist_dispatch->data)
               ->preloaded_fields;
         bits_first = util_bitcount(
            hk_rt_dispatch_subtree_fields(hoist_dispatch, r + 1, 2, preloaded));
         bits_last = util_bitcount(
            hk_rt_dispatch_subtree_fields(hoist_dispatch, r, 2, preloaded));
      }
      if (bits_last > bits_first)
         peel_last = true;
      else if (bits_last == bits_first && adj_sim && adj_sim[0] > adj_sim[1])
         peel_last = true;

      if (peel_last) {
         nir_def *in = hk_rt_in_range(b, key, &r[2], lo, hi);
         if (!in) {
            emit(b, r[2].target, data);
            return;
         }
         nir_push_if(b, in);
         emit(b, r[2].target, data);
         nir_push_else(b, NULL);
         hk_rt_emit_switch_ex(b, key, r, 2, lo,
                              hi <= r[2].last ? r[2].first - 1 : hi, emit, data,
                              adj_sim, hoist_dispatch);
         nir_pop_if(b, NULL);
         return;
      }
   }

   nir_def *in = hk_rt_in_range(b, key, r, lo, hi);
   if (!in) {
      emit(b, r->target, data);
      return;
   }
   nir_push_if(b, in);
   emit(b, r->target, data);
   if (n > 1) {
      nir_push_else(b, NULL);
      hk_rt_emit_switch_ex(b, key, r + 1, n - 1,
                           lo >= r->first ? r->last + 1 : lo, hi, emit, data,
                           adj_sim ? adj_sim + 1 : NULL, hoist_dispatch);
   }
   nir_pop_if(b, NULL);
}

static void
hk_rt_emit_switch(nir_builder *b, nir_def *key,
                  const struct hk_rt_handle_range *r, uint32_t n, uint32_t lo,
                  uint32_t hi, hk_rt_target_cb emit, void *data)
{
   hk_rt_emit_switch_ex(b, key, r, n, lo, hi, emit, data, NULL, NULL);
}

/* Map `handle` in [ranges[0].first, ranges[n-1].last] to its target call index
 * using a branchless packed 4- or 8-bit immediate table when the handle span is
 * compact (<= 32 handles, <= 255 distinct targets). Returns true if the LUT was
 * emitted, setting `*out_in_span` if an enclosing guard `if` was pushed. */
static bool
hk_rt_remap_handle_lut(nir_builder *b, nir_def *handle,
                       struct hk_rt_handle_range *ranges, uint32_t *n_io,
                       uint32_t count, uint32_t *lo_io, uint32_t *hi_io,
                       nir_def **out_key, nir_def **out_in_span)
{
   const uint32_t n = *n_io;
   *out_in_span = NULL;
   if (!n || !count || count > 255 || (count == 1 && n <= 2))
      return false;

   const uint32_t first = ranges[0].first;
   const uint32_t last = ranges[n - 1].last;
   const uint64_t span64 = (uint64_t)last - (uint64_t)first + 1u;
   if (span64 > 32)
      return false;

   const uint32_t span = (uint32_t)span64;
   const unsigned bits = count <= 15 ? 4u : 8u;
   const unsigned bits_log2 = bits == 4u ? 2u : 3u;
   const unsigned per_word = 32u / bits;
   const unsigned per_word_log2 = bits == 4u ? 3u : 2u;
   const unsigned num_words = DIV_ROUND_UP(span, per_word);
   const uint32_t mask = (1u << bits) - 1u;

   uint32_t words[8] = {0};
   bool filled[32] = {false};
   for (uint32_t i = 0; i < span; ++i)
      words[i >> per_word_log2] |=
         count << ((i & (per_word - 1u)) << bits_log2);

   for (uint32_t i = 0; i < n; ++i) {
      for (uint64_t h = ranges[i].first; h <= ranges[i].last; ++h) {
         const uint32_t idx = (uint32_t)(h - first);
         const unsigned w = idx >> per_word_log2;
         const unsigned sh = (idx & (per_word - 1u)) << bits_log2;
         words[w] &= ~(mask << sh);
         words[w] |= (ranges[i].target & mask) << sh;
         filled[idx] = true;
      }
   }

   bool has_gaps = false;
   for (uint32_t i = 0; i < span; ++i) {
      if (!filled[i]) {
         has_gaps = true;
         break;
      }
   }

   const struct hk_rt_handle_range span_range = {.first = first, .last = last};
   nir_def *in_span = hk_rt_in_range(b, handle, &span_range, *lo_io, *hi_io);
   if (in_span)
      nir_push_if(b, in_span);
   *out_in_span = in_span;

   nir_def *idx = first ? nir_iadd_imm(b, handle, -(int64_t)first) : handle;
   nir_def *word =
      num_words == 1
         ? nir_imm_int(b, words[0])
         : hk_rt_select_word(b, nir_ushr_imm(b, idx, per_word_log2), words, 0,
                             num_words);
   nir_def *shift =
      nir_ishl_imm(b, nir_iand_imm(b, idx, per_word - 1u), bits_log2);
   *out_key = nir_iand_imm(b, nir_ushr(b, word, shift), mask);

   for (uint32_t i = 0; i < count; ++i)
      ranges[i] = (struct hk_rt_handle_range){i, i, i};
   *n_io = count;
   *lo_io = 0;
   *hi_io = has_gaps ? count : count - 1;
   return true;
}

/* Run the stage that the group with this handle has for `which`, if any.
 * `emit` builds each distinct stage's call, once. */
static void
hk_rt_emit_stage_dispatch(nir_builder *b, struct hk_rt_compiler *compiler,
                          nir_def *handle, enum hk_rt_group_stage which,
                          mesa_shader_stage stage_filter, hk_rt_call_cb emit,
                          const void *data)
{
   struct hk_rt_stage_call calls[MAX2(compiler->pipeline->group_count, 1u)];
   struct hk_rt_handle_range ranges[MAX2(compiler->pipeline->group_count, 1u)];
   uint32_t n;
   const uint32_t count = hk_rt_collect_stage_calls(
      compiler, which, stage_filter, calls, ranges, &n);
   struct hk_rt_dispatch dispatch = {compiler, calls, emit, data};
   uint32_t lo = 0, hi = UINT32_MAX;

   /* Every record names one of the calls: no handle outside the ranges is
    * looked up, so none needs to be told apart from them. */
   const bool never_null = n && hk_rt_never_null(compiler, which, stage_filter);
   if (never_null) {
      n = hk_rt_fill_handle_gaps(ranges, n);
      lo = ranges[0].first;
      hi = ranges[n - 1].last;
   }

   const bool hoist_native_hit =
      count > 1 &&
      (emit == hk_rt_emit_native_ahit || emit == hk_rt_emit_native_chit ||
       emit == hk_rt_emit_native_isec);

   /* Cluster structurally similar stages together when count > 2 so the binary
    * switch puts homogeneous prefix/tail families into contiguous subtrees and
    * isolates minimal-field stub arms at the edge for subtree hit-field
    * hoisting. */
   struct hk_rt_stage_sig *sigs = NULL;
   struct hk_rt_stage_sig *sorted_sigs = NULL;
   uint16_t *adj_sim = NULL;
   bool clustered = false;
   if (count > 2 && n > 1) {
      sigs = calloc(count, sizeof(*sigs));
      sorted_sigs = calloc(count, sizeof(*sorted_sigs));
      if (sigs && sorted_sigs) {
         const uint32_t field_mask =
            emit == hk_rt_emit_native_isec
               ? ~(HK_RT_HIT_FIELD_TMAX | HK_RT_HIT_FIELD_HIT_KIND |
                   HK_RT_HIT_FIELD_BARYCENTRICS)
               : ~0u;
         uint32_t root_common = calls[0].used_hit_fields & field_mask;
         for (uint32_t i = 0; i < count; ++i) {
            hk_rt_build_stage_sig(&calls[i], i, &sigs[i]);
            root_common &= calls[i].used_hit_fields & field_mask;
         }

         uint32_t majority_fields = 0;
         if (hoist_native_hit) {
            const uint32_t max_outliers = MIN2(4u, MAX2(1u, count / 4u));
            const uint32_t min_maj = MAX2(2u, count - max_outliers);
            const uint32_t candidates = ~root_common & field_mask;
            u_foreach_bit(bit, candidates) {
               const uint32_t bit_mask = 1u << bit;
               uint32_t hits = 0;
               for (uint32_t i = 0; i < count; ++i)
                  hits += (calls[i].used_hit_fields & bit_mask) != 0;
               if (hits >= min_maj)
                  majority_fields |= bit_mask;
            }
            if (majority_fields) {
               uint32_t n_maj = 0;
               for (uint32_t i = 0; i < count; ++i) {
                  if ((calls[i].used_hit_fields & majority_fields) ==
                      majority_fields)
                     n_maj++;
               }
               if (n_maj >= 2 && n_maj < count) {
                  for (uint32_t i = 0; i < count; ++i) {
                     sigs[i].tier =
                        ((calls[i].used_hit_fields & majority_fields) ==
                         majority_fields)
                           ? 1
                           : 0;
                  }
               } else {
                  majority_fields = 0;
               }
            }
         }

         memcpy(sorted_sigs, sigs, count * sizeof(*sigs));
         qsort(sorted_sigs, count, sizeof(*sorted_sigs), hk_rt_stage_sig_cmp);

         bool is_identity = true;
         for (uint32_t i = 0; i < count; ++i) {
            if (sorted_sigs[i].orig_index != i) {
               is_identity = false;
               break;
            }
         }

         if (!is_identity) {
            uint32_t before_score = 0;
            if (n == count) {
               for (uint32_t i = 0; i + 1 < n; ++i) {
                  before_score += hk_rt_sig_similarity(&sigs[ranges[i].target],
                                                       &sigs[ranges[i + 1].target]);
               }
            } else {
               for (uint32_t i = 0; i + 1 < count; ++i)
                  before_score += hk_rt_sig_similarity(&sigs[i], &sigs[i + 1]);
            }

            uint32_t after_score = 0;
            for (uint32_t i = 0; i + 1 < count; ++i) {
               after_score +=
                  hk_rt_sig_similarity(&sorted_sigs[i], &sorted_sigs[i + 1]);
            }

            /* Check whether tier-0 outliers were not already cleanly isolated
             * at the start or end of the switch. */
            bool unlocks_hit_fields = false;
            if (majority_fields) {
               const uint32_t max_peel = MIN2(4u, MAX2(1u, count / 4u));
               uint32_t lead_t0 = 0, trail_t0 = 0, total_t0 = 0;
               const uint32_t seq_n = n == count ? n : count;
               for (uint32_t i = 0; i < seq_n; ++i) {
                  const uint32_t tid = n == count ? ranges[i].target : i;
                  if (sigs[tid].tier == 0)
                     total_t0++;
               }
               while (lead_t0 < seq_n &&
                      sigs[n == count ? ranges[lead_t0].target : lead_t0].tier == 0)
                  lead_t0++;
               while (trail_t0 < seq_n &&
                      sigs[n == count ? ranges[seq_n - 1 - trail_t0].target
                                      : seq_n - 1 - trail_t0].tier == 0)
                  trail_t0++;
               const bool already_isolated =
                  (lead_t0 == total_t0 && lead_t0 <= max_peel) ||
                  (trail_t0 == total_t0 && trail_t0 <= max_peel);
               unlocks_hit_fields =
                  total_t0 > 0 && total_t0 <= max_peel && !already_isolated;
            }

            const uint64_t span64 =
               (uint64_t)ranges[n - 1].last - (uint64_t)ranges[0].first + 1u;
            const bool can_lut = span64 <= 32 && count <= 255;
            const bool profitable =
               unlocks_hit_fields ||
               (n != count && after_score > before_score) ||
               (can_lut && after_score >= before_score + 16) ||
               (!can_lut && after_score >= before_score + 64);

            if (profitable) {
               struct hk_rt_stage_call *orig_calls =
                  malloc(count * sizeof(*orig_calls));
               uint32_t *inv = malloc(count * sizeof(*inv));
               if (orig_calls && inv) {
                  memcpy(orig_calls, calls, count * sizeof(*calls));
                  for (uint32_t i = 0; i < count; ++i) {
                     calls[i] = orig_calls[sorted_sigs[i].orig_index];
                     inv[sorted_sigs[i].orig_index] = i;
                  }
                  for (uint32_t i = 0; i < n; ++i)
                     ranges[i].target = inv[ranges[i].target];
                  memcpy(sigs, sorted_sigs, count * sizeof(*sigs));
                  clustered = true;
               }
               free(inv);
               free(orig_calls);
            }
         }
      }
   }

   nir_def *key = handle;
   nir_def *in_span = NULL;
   if (n != count || clustered) {
      /* Some stage has more than one range, or clustering permuted target IDs:
       * map the handle to a contiguous call index first. */
      if (!hk_rt_remap_handle_lut(b, handle, ranges, &n, count, &lo, &hi, &key,
                                  &in_span)) {
         nir_variable *call =
            nir_local_variable_create(b->impl, glsl_uint_type(), "rt.call");
         nir_store_var(b, call, nir_imm_int(b, count), 0x1);
         hk_rt_select_target(b, call, handle, ranges, n, lo, hi);
         for (uint32_t i = 0; i < count; ++i)
            ranges[i] = (struct hk_rt_handle_range){i, i, i};

         key = nir_load_var(b, call);
         n = count;
         lo = 0;
         hi = never_null ? count - 1 : count;
      }
   }

   if (sigs && n > 1) {
      adj_sim = calloc(n - 1, sizeof(*adj_sim));
      if (adj_sim) {
         for (uint32_t i = 0; i + 1 < n; ++i) {
            adj_sim[i] = hk_rt_sig_similarity(&sigs[ranges[i].target],
                                              &sigs[ranges[i + 1].target]);
         }
      }
   }

   /* Ask once if there may be a stage at all. Every way through the switch
    * then runs one, unless there are handles without a stage in between, and
    * the compiler can move what all the stages do in front of the switch
    * (agx_nir_opt_hoist_if_loads). It also saves the last test of each chain. */
   nir_def *any = NULL;
   if (n > 1) {
      const struct hk_rt_handle_range all = {
         .first = ranges[0].first,
         .last = ranges[n - 1].last,
      };
      any = hk_rt_in_range(b, key, &all, lo, hi);
      lo = all.first;
      hi = all.last;
   }
   if (any)
      nir_push_if(b, any);

   hk_rt_emit_switch_ex(b, key, ranges, n, lo, hi, hk_rt_emit_dispatch_target,
                        &dispatch, adj_sim,
                        hoist_native_hit ? &dispatch : NULL);
   if (any)
      nir_pop_if(b, NULL);
   if (in_span)
      nir_pop_if(b, NULL);

   free(adj_sim);
   free(sorted_sigs);
   free(sigs);
}

static void
hk_rt_emit_call(nir_builder *b, struct hk_rt_compiler *compiler,
                const struct hk_rt_stage_call *call, const void *data)
{
   const bool *in_traversal = data;
   hk_call_ray_tracing_stage(b, compiler, call->stage, *in_traversal);
}

/* Preserve invocation state across nested calls. SSA/DCE eliminates fields
 * that the caller never reads after the return; no fixed spill frame is added. */
struct hk_rt_saved_state {
   nir_variable *vars[28];
   nir_def *values[28];
   unsigned count;
};

static struct hk_rt_saved_state
hk_rt_save_state(nir_builder *b, struct hk_rt_shader_state *state)
{
   struct hk_rt_saved_state saved = {0};
   nir_variable *vars[] = {
      state->bvh_base,
      state->flags,
      state->cull_mask,
      state->sbt_offset,
      state->sbt_stride,
      state->miss_index,
      state->origin,
      state->tmin,
      state->dir,
      state->tmax,
      state->instance_addr,
      state->instance_id,
      state->instance_custom_index,
      state->primitive_id,
      state->geometry_id_and_flags,
      state->hit_kind,
      state->sbt_index,
      state->shader_record_ptr,
      state->stack_ptr,
      state->shader_call_data_offset,
      state->accept,
      state->terminate,
      state->opaque,
      state->primitive_addr,
      state->tri_pos[0],
      state->tri_pos[1],
      state->tri_pos[2],
   };
   static_assert(ARRAY_SIZE(vars) <= ARRAY_SIZE(saved.vars),
                 "hk_rt_saved_state capacity");
   for (unsigned i = 0; i < ARRAY_SIZE(vars); ++i) {
      if (!vars[i])
         continue;
      saved.vars[saved.count] = vars[i];
      saved.values[saved.count++] = nir_load_var(b, vars[i]);
   }
   return saved;
}

static void
hk_rt_restore_state(nir_builder *b, const struct hk_rt_saved_state *saved)
{
   for (unsigned i = 0; i < saved->count; ++i)
      nir_store_var(b, saved->vars[i], saved->values[i],
                    BITFIELD_MASK(saved->values[i]->num_components));
}

static void
hk_execute_callable_inline(nir_builder *b, struct hk_rt_compiler *compiler,
                    nir_intrinsic_instr *instr)
{
   struct hk_rt_shader_state *state = &compiler->state;
   struct hk_rt_saved_state saved = hk_rt_save_state(b, state);

   nir_def *sbt_index = instr->src[0].ssa;
   nir_def *payload = instr->src[1].ssa;

   struct hk_sbt_entry callable_entry =
      hk_load_sbt_entry(b, sbt_index, HK_RT_CMD_CALLABLE_ADDRESS);
   nir_store_var(b, state->shader_record_ptr,
                 callable_entry.shader_record_ptr, 0x1);

   const uint32_t stack_size =
      hk_rt_function_stack_size(compiler, b->impl->function);
   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size),
                 0x1);

   nir_store_var(b, state->shader_call_data_offset,
                 nir_iadd_imm(b, payload, -(int32_t)stack_size), 0x1);

   hk_rt_emit_stage_dispatch(b, compiler, callable_entry.value,
                             HK_RT_GROUP_RECURSIVE, MESA_SHADER_CALLABLE,
                             hk_rt_emit_call, &(const bool){false});

   hk_rt_restore_state(b, &saved);
}

static bool
hk_callable_dispatch_needed(const struct hk_ray_tracing_pipeline *pipeline)
{
   for (unsigned i = 0; i < pipeline->stage_count; ++i) {
      nir_shader *stage = pipeline->stages[i]->nir;
      if (stage->info.stage != MESA_SHADER_CALLABLE)
         continue;
      nir_foreach_block(block, nir_shader_get_entrypoint(stage)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_execute_callable)
               return true;
         }
      }
   }
   return false;
}

static bool
hk_rt_cont_has_intrinsic(nir_shader *nir, nir_intrinsic_op op)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            return true;
      }
   }
   return false;
}

/* Return records do not hold the payload offset and shader record pointer of the
 * caller. Stages read both at their entry, so a part that resumes one finds
 * them in its frame if it needs them. */
static ASSERTED bool
hk_rt_resumes_from_frame(nir_shader *resume)
{
   return !hk_rt_cont_has_intrinsic(resume, nir_intrinsic_load_shader_record_ptr) &&
          !hk_rt_cont_has_intrinsic(resume,
                                    nir_intrinsic_load_shader_call_data_offset_lvp);
}

/* Split callable stages at shader calls. The resulting functions are leaves
 * of the C/NIR call graph; a per-invocation dispatcher selects their entry and
 * resume parts. In particular, a dynamic SBT index must not make the inliner
 * recurse through every callable (including itself). */
static struct hk_rt_callable_context *
hk_callable_context(nir_builder *b, struct hk_rt_compiler *compiler)
{
   struct hash_entry *caller = _mesa_hash_table_search(
      compiler->function_depths, b->impl->function);
   unsigned depth = caller ? (uintptr_t)caller->data : 0;
   struct hk_rt_callable_context **slot = &compiler->callable_contexts[depth];
   if (*slot)
      return *slot;

   struct hk_rt_callable_context *ctx =
      rzalloc(b->shader, struct hk_rt_callable_context);
   *slot = ctx;
   ctx->pc = nir_variable_create(b->shader, nir_var_shader_temp,
                                 glsl_uint_type(), "callable.pc");
   ctx->called = nir_variable_create(b->shader, nir_var_shader_temp,
                                     glsl_bool_type(), "callable.called");
   util_dynarray_init(&ctx->parts, ctx);
   ctx->entries = _mesa_pointer_hash_table_create(ctx);
   const nir_lower_shader_calls_options options = {
      .address_format = nir_address_format_32bit_offset,
      .stack_alignment = 16,
      .localized_loads = true,
   };
   for (unsigned i = 0; i < compiler->pipeline->stage_count; ++i) {
      nir_shader *stage = compiler->pipeline->stages[i]->nir;
      if (stage->info.stage != MESA_SHADER_CALLABLE ||
          _mesa_hash_table_search(ctx->entries, stage))
         continue;
      nir_shader *entry = nir_shader_clone(ctx, stage);
      nir_shader **resumes = NULL;
      unsigned count = 0;
      nir_lower_shader_calls(entry, &options, &resumes, &count, ctx);
      unsigned first = util_dynarray_num_elements(&ctx->parts,
                                                  struct hk_rt_callable_part *) + 1;
      _mesa_hash_table_insert(ctx->entries, stage, (void *)(uintptr_t)first);
      for (unsigned j = 0; j <= count; ++j) {
         struct hk_rt_callable_part *part =
            rzalloc(ctx, struct hk_rt_callable_part);
         *part = (struct hk_rt_callable_part){
            .nir = j ? resumes[j - 1] : entry,
            .context = ctx, .pc = first + j, .resume_base = first + 1,
         };
         assert(!j || hk_rt_resumes_from_frame(part->nir));
         util_dynarray_append(&ctx->parts, part);
         _mesa_hash_table_insert(compiler->callable_parts, part->nir, part);
      }
   }
   return ctx;
}

/*
 * Entry pc of the group whose handle is `handle`, or 0 if that has no shader of
 * this stage.  A balanced search over the sorted handles: a pipeline with
 * thousands of groups costs log2(n) compares and no block holds a select per
 * group.
 */
static nir_def *
hk_rt_entry_pc(nir_builder *b, struct hk_rt_compiler *compiler,
               const struct hk_rt_callable_context *ctx, nir_def *handle,
               mesa_shader_stage stage)
{
   const struct hk_ray_tracing_pipeline *pipeline = compiler->pipeline;
   struct hk_rt_handle_range *t =
      malloc(MAX2(pipeline->group_count, 1) * sizeof(*t));
   uint32_t n = 0;

   for (unsigned i = 0; t && i < pipeline->group_count; ++i) {
      const struct hk_ray_tracing_group *g = pipeline->groups + i;
      if (g->recursive_index == VK_SHADER_UNUSED_KHR)
         continue;
      const nir_shader *nir = pipeline->stages[g->recursive_index]->nir;
      if (nir->info.stage != stage)
         continue;
      struct hash_entry *entry = _mesa_hash_table_search(ctx->entries, nir);
      if (entry)
         t[n++] = (struct hk_rt_handle_range){
            .first = g->handle.index, .target = (uintptr_t)entry->data,
         };
   }
   n = hk_rt_merge_handle_ranges(t, n);

   nir_variable *out =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rt.entry_pc");
   nir_store_var(b, out, nir_imm_int(b, 0), 0x1);
   hk_rt_select_target(b, out, handle, t, n, 0, UINT32_MAX);
   free(t);
   return nir_load_var(b, out);
}

struct hk_rt_run_part {
   struct hk_rt_compiler *compiler;
   struct hk_rt_callable_part *const *parts;
};

static void
hk_rt_emit_part(nir_builder *b, uint32_t target, void *data)
{
   const struct hk_rt_run_part *run = data;
   hk_call_ray_tracing_stage(b, run->compiler, run->parts[target]->nir, false);
}

/* Run the part whose pc is `cur`, which must be a part's.  Parts are numbered
 * consecutively. */
static void
hk_rt_run_part(nir_builder *b, struct hk_rt_compiler *compiler,
               const struct hk_rt_callable_context *ctx, nir_def *cur)
{
   struct hk_rt_callable_part *const *parts = util_dynarray_begin(&ctx->parts);
   const uint32_t n = util_dynarray_num_elements(&ctx->parts,
                                                 struct hk_rt_callable_part *);
   if (!n)
      return;

   struct hk_rt_handle_range pcs[n];
   for (uint32_t i = 0; i < n; ++i)
      pcs[i] = (struct hk_rt_handle_range){parts[i]->pc, parts[i]->pc, i};
   hk_rt_emit_switch(b, cur, pcs, n, parts[0]->pc, parts[n - 1]->pc,
                     hk_rt_emit_part,
                     &(struct hk_rt_run_part){compiler, parts});
}

static void
hk_callable_push(nir_builder *b, struct hk_rt_compiler *compiler,
                  struct hk_rt_callable_context *ctx, nir_def *sbt_index,
                  nir_def *payload, unsigned frame_size, unsigned resume_pc)
{
   struct hk_rt_shader_state *state = &compiler->state;
   struct hk_sbt_entry entry =
      hk_load_sbt_entry(b, sbt_index, HK_RT_CMD_CALLABLE_ADDRESS);
   nir_def *sp = nir_load_var(b, state->stack_ptr);
   unsigned delta = ALIGN_POT(frame_size, 16) + HK_RT_CALLABLE_RETURN_SIZE;
   nir_def *next_sp = nir_iadd_imm(b, sp, delta);
   nir_def *record = nir_iadd_imm(b, next_sp, -HK_RT_CALLABLE_RETURN_SIZE);
   nir_store_scratch(b, nir_vec2(b, nir_imm_int(b, resume_pc), sp), record,
                     .align_mul = 16, .write_mask = 3);
   nir_store_var(b, state->stack_ptr, next_sp, 1);
   nir_store_var(b, state->shader_call_data_offset,
                 nir_iadd_imm(b, payload, -(int)delta), 1);
   nir_store_var(b, state->shader_record_ptr, entry.shader_record_ptr, 1);
   nir_def *pc = hk_rt_entry_pc(b, compiler, ctx, entry.value,
                                MESA_SHADER_CALLABLE);
   nir_store_var(b, ctx->pc, pc, 1);
   /* A record without a shader does nothing: the caller resumes at once. */
   nir_store_var(b, ctx->called, nir_ine_imm(b, pc, 0), 1);
}

static void
hk_callable_pop(nir_builder *b, struct hk_rt_compiler *compiler,
                 struct hk_rt_callable_context *ctx)
{
   struct hk_rt_shader_state *state = &compiler->state;
   nir_def *record = nir_iadd_imm(b, nir_load_var(b, state->stack_ptr),
                                 -HK_RT_CALLABLE_RETURN_SIZE);
   nir_def *saved = nir_load_scratch(b, 2, 32, record, .align_mul = 16);
   nir_store_var(b, ctx->pc, nir_channel(b, saved, 0), 1);
   nir_store_var(b, state->stack_ptr, nir_channel(b, saved, 1), 1);
}

static void
hk_execute_callable(nir_builder *b, struct hk_rt_compiler *compiler,
                    nir_intrinsic_instr *instr)
{
   if (!compiler->callable_dispatch) {
      hk_execute_callable_inline(b, compiler, instr);
      return;
   }

   struct hk_rt_saved_state saved = hk_rt_save_state(b, &compiler->state);
   struct hk_rt_callable_context *ctx = hk_callable_context(b, compiler);
   hk_callable_push(b, compiler, ctx, instr->src[0].ssa, instr->src[1].ssa,
      hk_rt_function_stack_size(compiler, b->impl->function), 0);
   nir_push_loop(b);
   nir_def *pc = nir_load_var(b, ctx->pc);
   nir_break_if(b, nir_ieq_imm(b, pc, 0));
   nir_store_var(b, ctx->called, nir_imm_false(b), 1);
   hk_rt_run_part(b, compiler, ctx, pc);
   nir_push_if(b, nir_inot(b, nir_load_var(b, ctx->called)));
   hk_callable_pop(b, compiler, ctx);
   nir_pop_if(b, NULL);
   nir_pop_loop(b, NULL);
   hk_rt_restore_state(b, &saved);
}

struct hk_lower_isec_state {
   struct hk_rt_compiler *compiler;
   nir_shader *ahit;
};

static nir_deref_instr *
hk_native_hit_attrib(nir_builder *b, struct hk_rt_compiler *compiler, unsigned word)
{
   return nir_build_deref_array_imm(
      b, nir_build_deref_var(b, compiler->native_hit_attribs), word);
}

/*
 * reportIntersectionEXT inside an intersection shader.  The hit is accepted
 * only if it is inside the current [tmin, tmax] window and the ray has not
 * already been terminated; an any-hit shader in the same group then gets to
 * veto it, and ignoreIntersectionEXT rolls the state back.
 */
static void
hk_native_commit_report(nir_builder *b, struct hk_rt_compiler *compiler,
                        nir_def *distance, nir_def *hit_kind)
{
   nir_def *q = &nir_build_deref_var(b, compiler->native_query)->def;
   nir_rq_generate_intersection(b, q, distance);
   nir_store_var(b, compiler->native_hit_kind, hit_kind, 1);

   /* Later candidates overwrite the frame whether or not they are committed,
    * so the committed hit keeps its own copy of the attributes. This runs in
    * the intersection stage, whose scratch hk_lower_ray_tracing_instr() biases
    * by the stack pointer, so the offsets are frame-relative. */
   for (unsigned i = 0; i < HK_RAY_HIT_ATTRIBS_SIZE / 4; ++i) {
      nir_store_deref(b, hk_native_hit_attrib(b, compiler, i),
                      nir_load_scratch(b, 1, 32, nir_imm_int(b, 4 * i),
                                       .align_mul = 4), 0x1);
   }
}

/*
 * Call the any-hit shader on a hit that an intersection shader reports.  The
 * intersection shader goes on afterwards with its locals, so the any-hit shader
 * gets a frame above them, with a copy of the hit attributes, which it can only
 * read.  Like the offsets in hk_native_commit_report(), the ones here are
 * relative to the intersection shader's frame.
 */
static void
hk_rt_call_any_hit_from_isec(nir_builder *b, struct hk_rt_compiler *compiler,
                             nir_shader *ahit)
{
   struct hk_rt_shader_state *state = &compiler->state;
   const uint32_t isec_size =
      hk_rt_function_stack_size(compiler, b->impl->function);
   assert(isec_size >= HK_RAY_HIT_ATTRIBS_SIZE);

   /* Without locals on both sides, they can use the same frame. */
   if (isec_size == HK_RAY_HIT_ATTRIBS_SIZE ||
       ahit->scratch_size == HK_RAY_HIT_ATTRIBS_SIZE) {
      hk_call_ray_tracing_stage(b, compiler, ahit, false);
      return;
   }

   const uint32_t frame = ALIGN_POT(isec_size, 16);
   for (unsigned i = 0; i < HK_RAY_HIT_ATTRIBS_SIZE; i += 4) {
      nir_store_scratch(
         b, nir_load_scratch(b, 1, 32, nir_imm_int(b, i), .align_mul = 4),
         nir_imm_int(b, frame + i), .align_mul = 4, .write_mask = 0x1);
   }

   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
   nir_def *payload = nir_load_var(b, state->shader_call_data_offset);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, frame), 0x1);
   nir_store_var(b, state->shader_call_data_offset,
                 nir_iadd_imm(b, payload, -(int32_t)frame), 0x1);

   hk_call_ray_tracing_stage(b, compiler, ahit, false);

   nir_store_var(b, state->stack_ptr, stack_ptr, 0x1);
   nir_store_var(b, state->shader_call_data_offset, payload, 0x1);
}

static bool
hk_lower_isec_intrinsic(nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   if (instr->intrinsic != nir_intrinsic_report_ray_intersection)
      return false;

   struct hk_lower_isec_state *isec_state = data;
   struct hk_rt_compiler *compiler = isec_state->compiler;
   struct hk_rt_shader_state *state = &compiler->state;

   b->cursor = nir_after_instr(&instr->instr);

   nir_def *t = instr->src[0].ssa;
   nir_def *hit_kind = instr->src[1].ssa;

   nir_def *prev_accept = nir_load_var(b, state->accept);
   nir_def *prev_tmax = nir_load_var(b, state->tmax);
   nir_def *prev_hit_kind = nir_load_var(b, state->hit_kind);

   nir_variable *commit =
      nir_local_variable_create(b->impl, glsl_bool_type(), "commit");
   nir_store_var(b, commit, nir_imm_false(b), 0x1);

   nir_def *in_range =
      nir_iand(b, nir_fge(b, t, nir_load_var(b, state->tmin)),
               nir_fge(b, nir_load_var(b, state->tmax), t));
   nir_def *terminated = nir_iand(b, nir_load_var(b, state->terminate),
                                  nir_load_var(b, state->accept));
   nir_push_if(b, nir_iand(b, in_range, nir_inot(b, terminated)));
   {
      nir_store_var(b, state->accept, nir_imm_true(b), 0x1);

      nir_store_var(b, state->tmax, t, 1);
      nir_store_var(b, state->hit_kind, hit_kind, 1);

      if (isec_state->ahit) {
         nir_def *prev_terminate = nir_load_var(b, state->terminate);
         nir_store_var(b, state->terminate, nir_imm_false(b), 0x1);

         nir_push_if(b, nir_inot(b, nir_load_var(b, state->opaque)));
         {
            hk_rt_call_any_hit_from_isec(b, compiler, isec_state->ahit);
         }
         nir_pop_if(b, NULL);

         nir_def *terminate = nir_load_var(b, state->terminate);
         nir_store_var(b, state->terminate,
                       nir_ior(b, terminate, prev_terminate), 0x1);

         /* Commit before terminateRay returns from the intersection stage. */
         if (compiler->native_agx) {
            nir_push_if(b, nir_load_var(b, state->accept));
            hk_native_commit_report(b, compiler, t, hit_kind);
            nir_pop_if(b, NULL);
         }
         nir_push_if(b, terminate);
         nir_jump(b, nir_jump_return);
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_load_var(b, state->accept));
      {
         if (compiler->native_agx && !isec_state->ahit)
            hk_native_commit_report(b, compiler, t, hit_kind);
         nir_store_var(b, commit, nir_imm_true(b), 0x1);
      }
      nir_push_else(b, NULL);
      {
         nir_store_var(b, state->accept, prev_accept, 0x1);
         nir_store_var(b, state->tmax, prev_tmax, 1);
         nir_store_var(b, state->hit_kind, prev_hit_kind, 1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_def_replace(&instr->def, nir_load_var(b, commit));

   return true;
}

/* Call an intersection shader from traversal, with its reports bound to the
 * any-hit shader of the hit groups that `call` stands for. */
static void
hk_rt_emit_isec_call(nir_builder *b, struct hk_rt_compiler *compiler,
                     const struct hk_rt_stage_call *call, const void *data)
{
   hk_rt_call_function(b, compiler, call->stage, call->ahit, true);

   /* Only a function that this call created still has reports. */
   struct hk_lower_isec_state isec_state = {
      .compiler = compiler,
      .ahit = call->ahit,
   };
   nir_shader_intrinsics_pass(b->shader, hk_lower_isec_intrinsic,
                              nir_metadata_none, &isec_state);
}

static nir_def *
hk_hit_sbt_index(nir_builder *b, struct hk_rt_shader_state *state,
                 nir_def *geometry_id_and_flags)
{
   nir_def *geometry_id = nir_iand_imm(b, geometry_id_and_flags, 0xfffffff);

   return nir_iadd(
      b,
      nir_iadd(b, nir_load_var(b, state->sbt_offset),
               nir_iand_imm(b, nir_load_var(b, state->traversal.sbt_offset_and_flags),
                            0xffffff)),
      nir_imul(b, nir_load_var(b, state->sbt_stride), geometry_id));
}

static void
hk_handle_aabb_intersection(nir_builder *b,
                            struct hk_leaf_intersection *intersection,
                            const struct hk_ray_traversal_args *args,
                            const struct hk_ray_flags *ray_flags)
{
   struct hk_rt_compiler *compiler = args->data;
   struct hk_rt_shader_state *state = &compiler->state;

   /* No intersection shader anywhere in the pipeline means an AABB can never
    * produce a hit.  Emitting nothing is not a silent drop: a procedural
    * geometry with no intersection shader has no defined intersection. */
   if (!hk_rt_pipeline_runs(compiler->pipeline, HK_RT_GROUP_ISEC,
                            MESA_SHADER_NONE))
      return;

   nir_store_var(b, state->accept, nir_imm_false(b), 0x1);
   nir_store_var(b, state->terminate, ray_flags->terminate_on_first_hit, 0x1);
   nir_store_var(b, state->opaque, intersection->opaque, 0x1);

   nir_def *prev_instance_addr = nir_load_var(b, state->instance_addr);
   nir_def *prev_primitive_id = nir_load_var(b, state->primitive_id);
   nir_def *prev_geometry_id_and_flags =
      nir_load_var(b, state->geometry_id_and_flags);

   nir_store_var(b, state->instance_addr,
                 nir_load_var(b, state->traversal.instance_addr), 0x1);
   nir_store_var(b, state->primitive_id, intersection->primitive_id, 0x1);
   nir_store_var(b, state->geometry_id_and_flags,
                 intersection->geometry_id_and_flags, 0x1);

   nir_def *sbt_index =
      hk_hit_sbt_index(b, state, intersection->geometry_id_and_flags);

   struct hk_sbt_entry isec_entry =
      hk_load_sbt_entry(b, sbt_index, HK_RT_CMD_HIT_ADDRESS);
   nir_store_var(b, state->shader_record_ptr, isec_entry.shader_record_ptr,
                 0x1);

   hk_rt_emit_stage_dispatch(b, compiler, isec_entry.value, HK_RT_GROUP_ISEC,
                             MESA_SHADER_NONE, hk_rt_emit_isec_call, NULL);

   nir_push_if(b, nir_load_var(b, state->accept));
   {
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      nir_store_var(b, state->traversal.hit, nir_imm_true(b), 0x1);

      nir_break_if(b, nir_load_var(b, state->terminate));
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, state->instance_addr, prev_instance_addr, 0x1);
      nir_store_var(b, state->primitive_id, prev_primitive_id, 0x1);
      nir_store_var(b, state->geometry_id_and_flags,
                    prev_geometry_id_and_flags, 0x1);
   }
   nir_pop_if(b, NULL);
}

static void
hk_handle_triangle_intersection(nir_builder *b,
                                struct hk_triangle_intersection *intersection,
                                const struct hk_ray_traversal_args *args,
                                const struct hk_ray_flags *ray_flags)
{
   struct hk_rt_compiler *compiler = args->data;
   struct hk_rt_shader_state *state = &compiler->state;

   nir_store_var(b, state->accept, nir_imm_true(b), 0x1);
   nir_store_var(b, state->terminate, ray_flags->terminate_on_first_hit, 0x1);

   /* The hit attribute lives at the top of the caller's frame, which is where
    * an any-hit shader's hitAttributeEXT deref was rewritten to point. */
   nir_def *barycentrics_offset = nir_load_var(b, state->stack_ptr);

   nir_def *prev_tmax = nir_load_var(b, state->tmax);
   nir_def *prev_instance_addr = nir_load_var(b, state->instance_addr);
   nir_def *prev_primitive_id = nir_load_var(b, state->primitive_id);
   nir_def *prev_geometry_id_and_flags =
      nir_load_var(b, state->geometry_id_and_flags);
   nir_def *prev_hit_kind = nir_load_var(b, state->hit_kind);
   nir_def *prev_barycentrics =
      nir_load_scratch(b, 2, 32, barycentrics_offset);

   nir_store_var(b, state->tmax, intersection->t, 0x1);
   nir_store_var(b, state->instance_addr,
                 nir_load_var(b, state->traversal.instance_addr), 0x1);
   nir_store_var(b, state->primitive_id, intersection->base.primitive_id, 0x1);
   nir_store_var(b, state->geometry_id_and_flags,
                 intersection->base.geometry_id_and_flags, 0x1);
   nir_store_var(b, state->hit_kind,
                 nir_bcsel(b, intersection->frontface, nir_imm_int(b, 0xFE),
                           nir_imm_int(b, 0xFF)),
                 0x1);

   nir_def *prev_primitive_addr = NULL;
   if (state->primitive_addr) {
      prev_primitive_addr = nir_load_var(b, state->primitive_addr);
      nir_store_var(b, state->primitive_addr, intersection->base.node_addr,
                    0x1);
   }

   nir_store_scratch(b, intersection->barycentrics, barycentrics_offset);

   nir_def *sbt_index =
      hk_hit_sbt_index(b, state, intersection->base.geometry_id_and_flags);

   nir_push_if(b, nir_inot(b, intersection->base.opaque));
   {
      struct hk_sbt_entry ahit_entry =
         hk_load_sbt_entry(b, sbt_index, HK_RT_CMD_HIT_ADDRESS);
      nir_store_var(b, state->shader_record_ptr,
                    ahit_entry.shader_record_ptr, 0x1);

      hk_rt_emit_stage_dispatch(b, compiler, ahit_entry.value,
                                HK_RT_GROUP_AHIT, MESA_SHADER_NONE,
                                hk_rt_emit_call, &(const bool){true});
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_load_var(b, state->accept));
   {
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      nir_store_var(b, state->traversal.hit, nir_imm_true(b), 0x1);

      nir_break_if(b, nir_load_var(b, state->terminate));
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, state->tmax, prev_tmax, 0x1);
      nir_store_var(b, state->instance_addr, prev_instance_addr, 0x1);
      nir_store_var(b, state->primitive_id, prev_primitive_id, 0x1);
      nir_store_var(b, state->geometry_id_and_flags,
                    prev_geometry_id_and_flags, 0x1);
      nir_store_var(b, state->hit_kind, prev_hit_kind, 0x1);
      nir_store_scratch(b, prev_barycentrics, barycentrics_offset);
      if (state->primitive_addr)
         nir_store_var(b, state->primitive_addr, prev_primitive_addr, 0x1);
   }
   nir_pop_if(b, NULL);
}

/* Compute the hit SBT index from the ray query.  Returns the geometry index.
 * When `out_instance` is non-NULL, also fetches the instance address before
 * `instance_sbt_index` so Gen1 SCS load reuse shares the same node pointer. */
static nir_def *
hk_rt_native_load_sbt_index(nir_builder *b, struct hk_rt_compiler *compiler,
                            nir_def *q, bool committed,
                            nir_def *preloaded_geo,
                            nir_def **out_instance)
{
   struct hk_rt_shader_state *state = &compiler->state;
   nir_def *sbt_geo = preloaded_geo;
   if (!sbt_geo) {
      sbt_geo = nir_rq_load(b, 1, 32, q, .committed = committed,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index);
   }
   if (out_instance) {
      *out_instance = nir_rq_load(b, 1, 64, q, .committed = committed,
         .ray_query_value = nir_ray_query_value_intersection_instance_address);
   }
   nir_def *sbt = nir_rq_load(b, 1, 32, q, .committed = committed,
      .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
   nir_store_var(b, state->traversal.sbt_offset_and_flags, sbt, 1);
   nir_store_var(b, state->sbt_index,
                 hk_hit_sbt_index(b, state, sbt_geo), 1);
   return sbt_geo;
}

static bool
hk_rt_collect_field_ranges(const struct hk_rt_handle_range *ranges, uint32_t n,
                           const struct hk_rt_stage_call *calls,
                           uint32_t field_mask,
                           struct hk_rt_handle_range *out, uint32_t max_out,
                           uint32_t *out_n)
{
   uint32_t m = 0;
   for (uint32_t i = 0; i < n; ++i) {
      if (!(calls[ranges[i].target].used_hit_fields & field_mask))
         continue;
      if (m > 0 && out[m - 1].last + 1 == ranges[i].first) {
         out[m - 1].last = ranges[i].last;
      } else if (m < max_out) {
         out[m++] = ranges[i];
      } else {
         return false;
      }
   }
   *out_n = m;
   return m > 0;
}

static bool
hk_rt_merged_ranges_equal(const struct hk_rt_handle_range *a, uint32_t na,
                          const struct hk_rt_handle_range *b, uint32_t nb)
{
   if (na != nb)
      return false;
   for (uint32_t i = 0; i < na; ++i) {
      if (a[i].first != b[i].first || a[i].last != b[i].last)
         return false;
   }
   return true;
}

static nir_def *
hk_rt_in_merged_ranges(nir_builder *b, nir_def *key,
                       const struct hk_rt_handle_range *merged, uint32_t n)
{
   nir_def *in_any = nir_imm_false(b);
   for (uint32_t i = 0; i < n; ++i) {
      nir_def *in = hk_rt_in_range(b, key, &merged[i], 0, UINT32_MAX);
      if (!in)
         return NULL;
      in_any = nir_ior(b, in_any, in);
   }
   return in_any;
}

/* Resolve the hit SBT entry for native traversal in a single uniform
 * single_hit branch (marked dont_flatten so agx_nir_opt_flatten_loads does not
 * speculatively issue both the instance SBT index load and the hit SBT load
 * when single_hit is true). Preserves the geometry index and instance address
 * loaded during dynamic SBT lookup for stages that read them, guarding the
 * single_hit fast path strictly to handle ranges whose stages use each field
 * so stub and null hit groups never pay for speculative loads. */
static struct hk_sbt_entry
hk_rt_native_load_hit_sbt_entry(nir_builder *b, struct hk_rt_compiler *compiler,
                                nir_def *q, bool committed,
                                enum hk_rt_group_stage which,
                                mesa_shader_stage stage_filter,
                                bool allow_preload, bool partial_preload,
                                nir_def **out_geo, nir_def **out_instance)
{
   struct hk_rt_shader_state *state = &compiler->state;
   if (out_geo)
      *out_geo = NULL;
   if (out_instance)
      *out_instance = NULL;

   const uint32_t max_groups = MAX2(compiler->pipeline->group_count, 1u);
   struct hk_rt_stage_call calls[max_groups];
   struct hk_rt_handle_range ranges[max_groups];
   uint32_t n = 0;
   uint32_t count = 0;
   uint32_t any_fields = 0;
   if (allow_preload && (out_geo || out_instance)) {
      count = hk_rt_collect_stage_calls(compiler, which, stage_filter, calls,
                                        ranges, &n);
      for (uint32_t i = 0; i < count; ++i)
         any_fields |= calls[i].used_hit_fields;
   }

   const uint32_t geo_mask =
      HK_RT_HIT_FIELD_GEOMETRY_INDEX |
      (state->primitive_addr ? HK_RT_HIT_FIELD_TRI_POS : 0);
   const uint32_t inst_mask =
      HK_RT_HIT_FIELD_INSTANCE_ADDR | HK_RT_HIT_FIELD_INSTANCE_ID |
      HK_RT_HIT_FIELD_INSTANCE_CUSTOM_INDEX |
      (state->primitive_addr ? HK_RT_HIT_FIELD_TRI_POS : 0);

   uint32_t geo_arms = 0, inst_arms = 0;
   for (uint32_t i = 0; i < count; ++i) {
      geo_arms += (calls[i].used_hit_fields & geo_mask) != 0;
      inst_arms += (calls[i].used_hit_fields & inst_mask) != 0;
   }

   /* On the dynamic path, geometry_index is already loaded unconditionally to
    * compute the SBT index, so preserve it whenever any reachable stage uses
    * it. Preload instance_address alongside instance_sbt_index when every
    * stage or a majority of >= 2 stages reads instance state. */
   const bool want_geo_dyn = out_geo && count > 0 && (any_fields & geo_mask);
   const bool want_inst_dyn =
      out_instance && compiler->native_agx && count > 0 &&
      (inst_arms == count || (inst_arms >= 2 && inst_arms * 2 >= count));

   if (!state->single_hit) {
      nir_def *geo = hk_rt_native_load_sbt_index(
         b, compiler, q, committed, NULL, want_inst_dyn ? out_instance : NULL);
      if (out_geo)
         *out_geo = geo;
      return hk_load_sbt_entry(b, nir_load_var(b, state->sbt_index),
                               HK_RT_CMD_HIT_ADDRESS);
   }

   /* On the single_hit fast path, partial-subset handle guarding is only safe
    * when callers dispatch strictly per stage (so stages outside the guard
    * never consume the undef phi). Continuation entry loads the union of all
    * non-leaf stages' hit fields, so restrict it to all-stage fields. */
   const bool want_geo =
      partial_preload ? want_geo_dyn : (out_geo && count > 0 && geo_arms == count);
   const bool want_inst =
      partial_preload
         ? want_inst_dyn
         : (out_instance && compiler->native_agx && count > 0 &&
            inst_arms == count);

   compiler->used_single_hit = true;
   const bool never_null =
      (want_geo || want_inst) && n > 0 &&
      hk_rt_never_null(compiler, which, stage_filter);
   if (never_null)
      n = hk_rt_fill_handle_gaps(ranges, n);

   struct hk_rt_handle_range geo_merged[8], inst_merged[8];
   uint32_t geo_n = 0, inst_n = 0;
   const bool geo_uncond = want_geo && n > 0 && never_null && geo_arms == count;
   const bool inst_uncond =
      want_inst && n > 0 && never_null && inst_arms == count;
   const bool preload_geo =
      want_geo && n > 0 &&
      (geo_uncond || hk_rt_collect_field_ranges(ranges, n, calls, geo_mask,
                                                geo_merged,
                                                ARRAY_SIZE(geo_merged),
                                                &geo_n));
   const bool preload_inst =
      want_inst && n > 0 &&
      (inst_uncond || hk_rt_collect_field_ranges(ranges, n, calls, inst_mask,
                                                 inst_merged,
                                                 ARRAY_SIZE(inst_merged),
                                                 &inst_n));

   nir_if *nif = nir_push_if(b, nir_load_var(b, state->single_hit));
   nif->control = nir_selection_control_dont_flatten;
   nir_def *fast_val = nir_load_var(b, state->hit_base_value);
   nir_def *fast_ptr = nir_load_var(b, state->hit_base_record_ptr);
   nir_def *fast_geo = NULL;
   nir_def *fast_inst = NULL;

   const bool share_guard =
      preload_geo && preload_inst &&
      ((geo_uncond && inst_uncond) ||
       (!geo_uncond && !inst_uncond &&
        hk_rt_merged_ranges_equal(geo_merged, geo_n, inst_merged, inst_n)));
   if (share_guard) {
      nir_def *in_any =
         geo_uncond ? NULL
                    : hk_rt_in_merged_ranges(b, fast_val, geo_merged, geo_n);
      nir_def *undef_geo = NULL, *undef_inst = NULL;
      if (in_any) {
         undef_geo = nir_undef(b, 1, 32);
         undef_inst = nir_undef(b, 1, 64);
         nir_push_if(b, in_any);
      }
      fast_geo = nir_rq_load(b, 1, 32, q, .committed = committed,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index);
      fast_inst = nir_rq_load(b, 1, 64, q, .committed = committed,
         .ray_query_value = nir_ray_query_value_intersection_instance_address);
      if (in_any) {
         nir_pop_if(b, NULL);
         fast_geo = nir_if_phi(b, fast_geo, undef_geo);
         fast_inst = nir_if_phi(b, fast_inst, undef_inst);
      }
   } else {
      if (preload_geo) {
         nir_def *in_geo =
            geo_uncond ? NULL
                       : hk_rt_in_merged_ranges(b, fast_val, geo_merged, geo_n);
         nir_def *undef_geo = NULL;
         if (in_geo) {
            undef_geo = nir_undef(b, 1, 32);
            nir_push_if(b, in_geo);
         }
         fast_geo = nir_rq_load(b, 1, 32, q, .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_geometry_index);
         if (in_geo) {
            nir_pop_if(b, NULL);
            fast_geo = nir_if_phi(b, fast_geo, undef_geo);
         }
      }
      if (preload_inst) {
         nir_def *in_inst =
            inst_uncond
               ? NULL
               : hk_rt_in_merged_ranges(b, fast_val, inst_merged, inst_n);
         nir_def *undef_inst = NULL;
         if (in_inst) {
            undef_inst = nir_undef(b, 1, 64);
            nir_push_if(b, in_inst);
         }
         fast_inst = nir_rq_load(b, 1, 64, q, .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_instance_address);
         if (in_inst) {
            nir_pop_if(b, NULL);
            fast_inst = nir_if_phi(b, fast_inst, undef_inst);
         }
      }
   }

   nir_push_else(b, NULL);
   nir_def *dyn_inst = NULL;
   nir_def *dyn_geo = hk_rt_native_load_sbt_index(
      b, compiler, q, committed, NULL, preload_inst ? &dyn_inst : NULL);
   struct hk_sbt_entry dyn =
      hk_load_sbt_entry(b, nir_load_var(b, state->sbt_index),
                        HK_RT_CMD_HIT_ADDRESS);
   nir_pop_if(b, nif);

   if (preload_geo)
      *out_geo = nir_if_phi(b, fast_geo, dyn_geo);
   if (preload_inst)
      *out_instance = nir_if_phi(b, fast_inst, dyn_inst);

   return (struct hk_sbt_entry){
      .value = nir_if_phi(b, fast_val, dyn.value),
      .shader_record_ptr = nir_if_phi(b, fast_ptr, dyn.shader_record_ptr),
   };
}

/* Load only the native hit-state fields in `used_fields` from the ray query.
 * Reuses `preloaded_geo`, `preloaded_instance`, and `preloaded_fields` when
 * the caller already fetched them during SBT lookup or common-field hoisting. */
static nir_def *
hk_rt_native_load_hit_fields(nir_builder *b, struct hk_rt_compiler *compiler,
                             nir_def *q, bool committed, bool triangle_only,
                             uint32_t used_fields, nir_def *preloaded_geo,
                             nir_def *preloaded_instance,
                             uint32_t preloaded_fields)
{
   struct hk_rt_shader_state *state = &compiler->state;

   nir_def *instance =
      (preloaded_fields & HK_RT_HIT_FIELD_INSTANCE_ADDR)
         ? nir_load_var(b, state->instance_addr)
         : preloaded_instance;
   if (used_fields & HK_RT_HIT_FIELD_INSTANCE_ADDR) {
      if (!instance) {
         instance = nir_rq_load(b, 1, 64, q, .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_instance_address);
      }
      if (!(preloaded_fields & HK_RT_HIT_FIELD_INSTANCE_ADDR))
         nir_store_var(b, state->instance_addr, instance, 1);
   }
   if (used_fields & (HK_RT_HIT_FIELD_INSTANCE_ID |
                      HK_RT_HIT_FIELD_INSTANCE_CUSTOM_INDEX)) {
      if (compiler->native_agx && instance) {
         nir_def *zero = nir_imm_int(b, 0);
         nir_def *loaded_id = NULL, *loaded_custom = NULL;
         nir_push_if(b, nir_ine_imm(b, instance, 0));
         if (used_fields & HK_RT_HIT_FIELD_INSTANCE_ID) {
            loaded_id = nir_load_global(
               b, 1, 32, nir_iadd_imm(b, instance, 100), .align_mul = 4,
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         }
         if (used_fields & HK_RT_HIT_FIELD_INSTANCE_CUSTOM_INDEX) {
            nir_def *raw = nir_load_global(
               b, 1, 32, nir_iadd_imm(b, instance, 96), .align_mul = 4,
               .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
            loaded_custom = nir_iand_imm(b, raw, 0xffffff);
         }
         nir_pop_if(b, NULL);
         if (used_fields & HK_RT_HIT_FIELD_INSTANCE_ID) {
            nir_store_var(b, state->instance_id,
                          nir_if_phi(b, loaded_id, zero), 1);
         }
         if (used_fields & HK_RT_HIT_FIELD_INSTANCE_CUSTOM_INDEX) {
            nir_store_var(b, state->instance_custom_index,
                          nir_if_phi(b, loaded_custom, zero), 1);
         }
      } else {
         if (used_fields & HK_RT_HIT_FIELD_INSTANCE_ID) {
            nir_store_var(b, state->instance_id,
               nir_rq_load(b, 1, 32, q, .committed = committed,
                  .ray_query_value = nir_ray_query_value_intersection_instance_id), 1);
         }
         if (used_fields & HK_RT_HIT_FIELD_INSTANCE_CUSTOM_INDEX) {
            nir_store_var(b, state->instance_custom_index,
               nir_rq_load(b, 1, 32, q, .committed = committed,
                  .ray_query_value = nir_ray_query_value_intersection_instance_custom_index), 1);
         }
      }
   }
   nir_def *primitive =
      (preloaded_fields & HK_RT_HIT_FIELD_PRIMITIVE_ID)
         ? nir_load_var(b, state->primitive_id)
         : NULL;
   if (used_fields & HK_RT_HIT_FIELD_PRIMITIVE_ID) {
      if (!primitive) {
         primitive = nir_rq_load(b, 1, 32, q, .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_primitive_index);
      }
      if (!(preloaded_fields & HK_RT_HIT_FIELD_PRIMITIVE_ID))
         nir_store_var(b, state->primitive_id, primitive, 1);
   }
   nir_def *geometry =
      preloaded_geo ? preloaded_geo
      : (preloaded_fields & HK_RT_HIT_FIELD_GEOMETRY_INDEX)
           ? nir_load_var(b, state->geometry_id_and_flags)
           : NULL;
   if (used_fields & HK_RT_HIT_FIELD_GEOMETRY_INDEX) {
      if (!geometry) {
         geometry = nir_rq_load(b, 1, 32, q, .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_geometry_index);
      }
      if (!(preloaded_fields & HK_RT_HIT_FIELD_GEOMETRY_INDEX))
         nir_store_var(b, state->geometry_id_and_flags, geometry, 1);
   }
   if (used_fields & HK_RT_HIT_FIELD_TMAX) {
      nir_def *distance = nir_rq_load(b, 1, 32, q, .committed = committed,
         .ray_query_value = nir_ray_query_value_intersection_t);
      nir_store_var(b, state->tmax, distance, 1);
   }
   const bool need_tri_block =
      (used_fields & (HK_RT_HIT_FIELD_HIT_KIND | HK_RT_HIT_FIELD_BARYCENTRICS)) ||
      (state->tri_pos[0] && (used_fields & HK_RT_HIT_FIELD_TRI_POS));
   if (need_tri_block) {
      if (!triangle_only) {
         nir_def *type = nir_rq_load(b, 1, 32, q, .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_type);
         nir_push_if(b, nir_ieq_imm(b, type, committed ? 1 : 0));
      }
      if (used_fields & HK_RT_HIT_FIELD_HIT_KIND) {
         nir_def *front = nir_rq_load(b, 1, 1, q, .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_front_face);
         nir_store_var(b, state->hit_kind,
            nir_bcsel(b, front, nir_imm_int(b, 0xfe), nir_imm_int(b, 0xff)), 1);
      }
      if (used_fields & HK_RT_HIT_FIELD_BARYCENTRICS) {
         nir_def *bary = nir_rq_load(b, 2, 32, q, .committed = committed,
            .ray_query_value = nir_ray_query_value_intersection_barycentrics);
         nir_store_scratch(b, bary, nir_load_var(b, state->stack_ptr),
                           .align_mul = 8, .write_mask = 3);
      }
      if (state->tri_pos[0] && (used_fields & HK_RT_HIT_FIELD_TRI_POS)) {
         for (unsigned col = 0; col < 3; ++col) {
            nir_def *pos = nir_rq_load(b, 3, 32, q, .committed = committed,
               .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions,
               .column = col);
            nir_store_var(b, state->tri_pos[col], pos, 0x7);
         }
      }
      if (!triangle_only)
         nir_pop_if(b, NULL);
   }
   return geometry;
}

/* Load native hit state straight from the ray query so we reuse the instance
 * node pointer and IDs traversal already fetched instead of chasing the TLAS
 * instance pointer table again.  Any-hit must see candidate state before
 * application acceptance. */
static void
hk_rt_native_load_hit_state(nir_builder *b, struct hk_rt_compiler *compiler,
                            nir_def *q, bool committed, bool triangle_only,
                            uint32_t used_fields)
{
   nir_def *geometry = hk_rt_native_load_hit_fields(
      b, compiler, q, committed, triangle_only, used_fields, NULL, NULL, 0);
   hk_rt_native_load_sbt_index(b, compiler, q, committed, geometry, NULL);
}

enum hk_native_commit_mode {
   /* Load the hit into the shader state. */
   HK_NATIVE_COMMIT_LOAD_ALL,
   /* Call the closest-hit shader. */
   HK_NATIVE_COMMIT_DISPATCH_CHIT,
   /* Call it, or have the scheduler do so (hk_rt_cont_enter). */
   HK_NATIVE_COMMIT_ENTER_CHIT,
};

/* Load what a closest-hit shader reads of the hit. */
static void
hk_rt_native_load_committed(nir_builder *b, struct hk_rt_compiler *compiler,
                            const struct hk_rt_committed_hit *hit,
                            uint32_t fields)
{
   struct hk_rt_shader_state *state = &compiler->state;

   hk_rt_native_load_hit_fields(b, compiler, hit->q, true, !hit->has_isec,
                                fields, hit->sbt_geo, hit->sbt_instance,
                                hit->preloaded_fields);
   if (!hit->has_isec ||
       !(fields & (HK_RT_HIT_FIELD_HIT_KIND | HK_RT_HIT_FIELD_BARYCENTRICS)))
      return;

   nir_push_if(b, nir_ieq_imm(b, hit->type, 2));
   if (fields & HK_RT_HIT_FIELD_HIT_KIND) {
      nir_store_var(b, state->hit_kind,
                    nir_load_var(b, compiler->native_hit_kind), 1);
   }
   if (fields & HK_RT_HIT_FIELD_BARYCENTRICS) {
      nir_def *frame = nir_load_var(b, state->stack_ptr);
      for (unsigned w = 0; w < HK_RAY_HIT_ATTRIBS_SIZE / 4; ++w) {
         nir_store_scratch(b,
            nir_load_deref(b, hk_native_hit_attrib(b, compiler, w)),
            nir_iadd_imm(b, frame, 4 * w), .align_mul = 4, .write_mask = 0x1);
      }
   }
   nir_pop_if(b, NULL);
}

static void hk_rt_cont_enter(nir_builder *, struct hk_rt_compiler *,
                             struct hk_sbt_entry, mesa_shader_stage,
                             const struct hk_rt_committed_hit *);
static void hk_rt_dispatch_closest_hit(nir_builder *, struct hk_rt_compiler *);
static void hk_rt_dispatch_miss(nir_builder *, struct hk_rt_compiler *,
                                nir_def *);

/* Each of these loads the hit fields that its stage uses inside the matched
 * branch, so groups without a shader and lightweight stages pay for no unused
 * loads, and hit state is live only there. */
static void
hk_rt_emit_native_ahit(nir_builder *b, struct hk_rt_compiler *compiler,
                       const struct hk_rt_stage_call *call, const void *data)
{
   const struct hk_rt_native_hit *hit = data;
   if (hit->shader_record_ptr) {
      nir_store_var(b, compiler->state.shader_record_ptr,
                    hit->shader_record_ptr, 1);
   }
   const uint32_t fields = call->used_hit_fields & ~hit->preloaded_fields;
   if (fields) {
      hk_rt_native_load_hit_fields(b, compiler, hit->query, false, true, fields,
                                   hit->geometry, hit->instance_addr,
                                   hit->preloaded_fields);
   }
   hk_call_ray_tracing_stage(b, compiler, call->stage, true);
}

static void
hk_rt_emit_native_isec(nir_builder *b, struct hk_rt_compiler *compiler,
                       const struct hk_rt_stage_call *call, const void *data)
{
   const struct hk_rt_native_hit *hit = data;
   /* Intersection candidates are AABBs: tmax is the closest hit so far, and
    * reportIntersectionEXT overwrites hit_kind/attribs before any paired
    * any-hit runs. */
   const uint32_t fields =
      call->used_hit_fields &
      ~(HK_RT_HIT_FIELD_TMAX | HK_RT_HIT_FIELD_HIT_KIND |
        HK_RT_HIT_FIELD_BARYCENTRICS | hit->preloaded_fields);
   if (fields) {
      hk_rt_native_load_hit_fields(b, compiler, hit->query, false, false,
                                   fields, hit->geometry, hit->instance_addr,
                                   hit->preloaded_fields);
   }
   hk_rt_emit_isec_call(b, compiler, call, NULL);
}

static void
hk_rt_emit_native_chit(nir_builder *b, struct hk_rt_compiler *compiler,
                       const struct hk_rt_stage_call *call, const void *data)
{
   const struct hk_rt_native_hit *hit = data;
   const struct hk_rt_committed_hit committed = {
      .q = hit->query, .type = hit->type, .sbt_geo = hit->geometry,
      .sbt_instance = hit->instance_addr,
      .preloaded_fields = hit->preloaded_fields,
      .has_isec = hit->has_isec,
   };

   if (hit->shader_record_ptr) {
      nir_store_var(b, compiler->state.shader_record_ptr,
                    hit->shader_record_ptr, 0x1);
   }
   const uint32_t fields = call->used_hit_fields & ~hit->preloaded_fields;
   if (fields)
      hk_rt_native_load_committed(b, compiler, &committed, fields);
   hk_call_ray_tracing_stage(b, compiler, call->stage, true);
}

/* Native AS buffers use the captured Apple layout. Reuse the Vulkan query
 * lowering for traversal; software hk_bvh traversal cannot interpret them. */
static nir_variable *
hk_trace_ray_native(nir_builder *b, struct hk_rt_compiler *compiler,
                    nir_def *as, nir_def *flags, nir_def *mask,
                    nir_def *origin, nir_def *tmin, nir_def *dir,
                    nir_def *tmax, enum hk_native_commit_mode commit_mode)
{
   struct hk_rt_shader_state *state = &compiler->state;
   const bool pipeline_skip_aabbs =
      (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR) != 0;
   const bool pipeline_skip_triangles =
      (compiler->flags &
       VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR) != 0;
   bool has_isec = !pipeline_skip_aabbs &&
      hk_rt_pipeline_runs(compiler->pipeline, HK_RT_GROUP_ISEC, MESA_SHADER_NONE);
   bool has_ahit = !pipeline_skip_triangles &&
      hk_rt_pipeline_runs(compiler->pipeline, HK_RT_GROUP_AHIT, MESA_SHADER_NONE);
   bool drain_only = false;
   nir_def *query_flags = hk_m5_rt_trace_ray_query_flags(
      b, flags, pipeline_skip_aabbs, pipeline_skip_triangles, &has_isec,
      &has_ahit, true, &drain_only);

   /* Without side-effecting candidate shaders, a ray that runs no closest-hit
    * shader only tells whether it hit anything, so the first accepted hit will
    * do (including when all reachable any-hit shaders are pure cutout tests). */
   nir_def *first_hit =
      nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   if (!has_isec && (!has_ahit || hk_rt_pipeline_ahit_pure(compiler->pipeline)) &&
       commit_mode != HK_NATIVE_COMMIT_LOAD_ALL) {
      query_flags = hk_m5_rt_any_hit_query_flags(b, flags, query_flags,
                                                 !compiler->has_chit);
      first_hit =
         nir_test_mask(b, query_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   }

   /* On native RT targets (agx3b Gen1 and agx3c M5) without intersection
    * shaders, give each TraceRay site its own function-local query variable so
    * per-site visibility_only, flag, candidate, and hit-field facts are
    * preserved independently across sequential rays. When intersection shaders
    * are present (lowered inside separate callee functions), keep the shared
    * shader-scope query variable. */
   nir_variable *query;
   if (compiler->native_agx && !has_isec) {
      query = nir_local_variable_create(b->impl, glsl_uint64_t_type(),
                                        "rt.query");
      query->data.ray_query = true;
   } else {
      if (!compiler->native_query) {
         compiler->native_query = nir_variable_create(
            b->shader, nir_var_shader_temp, glsl_uint64_t_type(), "rt.query");
         compiler->native_query->data.ray_query = true;
      }
      query = compiler->native_query;
   }
   if (has_isec && !compiler->native_hit_kind) {
      compiler->native_hit_kind = nir_variable_create(b->shader,
         nir_var_shader_temp, glsl_uint_type(), "rt.procedural_hit_kind");
      compiler->native_hit_attribs = nir_variable_create(b->shader,
         nir_var_shader_temp,
         glsl_array_type(glsl_uint_type(), HK_RAY_HIT_ATTRIBS_SIZE / 4, 0),
         "rt.procedural_hit_attribs");
   }
   nir_def *q = &nir_build_deref_var(b, query)->def;
   nir_rq_initialize(b, q, as, query_flags, mask, origin, tmin, dir, tmax);
   if (drain_only) {
      nir_push_loop(b);
      nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, q)));
      nir_pop_loop(b, NULL);
   } else if (!has_isec && !has_ahit) {
      /* hk_m5_rt_trace_ray_query_flags() already forces SkipAABBsKHR whenever
       * !has_isec, so both agx3b Gen1 and agx3c M5 only yield triangle
       * candidates here. */
      nir_push_loop(b);
      nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, q)));
      {
         nir_rq_confirm_intersection(b, q);
         nir_push_if(b, first_hit);
         nir_rq_terminate(b, q);
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   } else if (!has_isec) {
      /* SkipAABBsKHR is already forced in query_flags whenever !has_isec. */
      nir_push_loop(b);
      nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, q)));
      {
         nir_store_var(b, state->terminate, first_hit, 1);
         nir_def *sbt_geo = NULL, *sbt_inst = NULL;
         struct hk_sbt_entry hit_entry = hk_rt_native_load_hit_sbt_entry(
            b, compiler, q, false, HK_RT_GROUP_AHIT, MESA_SHADER_NONE, true,
            true, &sbt_geo, &sbt_inst);
         nir_store_var(b, state->accept, nir_imm_true(b), 1);
         hk_rt_emit_stage_dispatch(
            b, compiler, hit_entry.value, HK_RT_GROUP_AHIT, MESA_SHADER_NONE,
            hk_rt_emit_native_ahit, &(const struct hk_rt_native_hit){
               .query = q, .shader_record_ptr = hit_entry.shader_record_ptr,
               .geometry = sbt_geo, .instance_addr = sbt_inst,
            });
         nir_push_if(b, nir_load_var(b, state->accept));
         {
            nir_rq_confirm_intersection(b, q);
            nir_push_if(b, nir_load_var(b, state->terminate));
            nir_rq_terminate(b, q);
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   } else {
      nir_push_loop(b);
      nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, q)));
      {
         nir_def *candidate_type = nir_rq_load(b, 1, 32, q, .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_type);
         nir_def *best = nir_rq_load(b, 1, 32, q, .committed = true,
            .ray_query_value = nir_ray_query_value_intersection_t);
         nir_store_var(b, state->terminate, first_hit, 1);
         nir_def *sbt_geo = NULL;
         struct hk_sbt_entry hit_entry = hk_rt_native_load_hit_sbt_entry(
            b, compiler, q, false, HK_RT_GROUP_ISEC, MESA_SHADER_NONE, false,
            false, &sbt_geo, NULL);
         nir_store_var(b, state->shader_record_ptr, hit_entry.shader_record_ptr, 1);
         const struct hk_rt_native_hit candidate = {
            .query = q, .shader_record_ptr = hit_entry.shader_record_ptr,
            .geometry = sbt_geo,
         };
         nir_push_if(b, nir_ieq_imm(b, candidate_type, 1));
         {
            nir_store_var(b, state->accept, nir_imm_false(b), 1);
            nir_store_var(b, state->tmax, best, 1);
            nir_store_var(b, state->opaque, nir_rq_load(b, 1, 1, q,
               .committed = false,
               .ray_query_value = nir_ray_query_value_intersection_candidate_aabb_opaque), 1);
            hk_rt_emit_stage_dispatch(b, compiler, hit_entry.value,
                                      HK_RT_GROUP_ISEC, MESA_SHADER_NONE,
                                      hk_rt_emit_native_isec, &candidate);
         }
         nir_push_else(b, NULL);
         {
            nir_store_var(b, state->accept, nir_imm_true(b), 1);
            if (has_ahit) {
               hk_rt_emit_stage_dispatch(b, compiler, hit_entry.value,
                                         HK_RT_GROUP_AHIT, MESA_SHADER_NONE,
                                         hk_rt_emit_native_ahit, &candidate);
            }
            nir_push_if(b, nir_load_var(b, state->accept));
            nir_rq_confirm_intersection(b, q);
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
         nir_push_if(b, nir_iand(b, nir_load_var(b, state->accept),
                                 nir_load_var(b, state->terminate)));
         nir_rq_terminate(b, q);
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);
   }
   /* A miss after rejected candidates keeps the original ray maximum. */
   nir_store_var(b, state->tmax, tmax, 1);
   nir_def *type = nir_rq_load(b, 1, 32, q, .committed = true,
                               .ray_query_value = nir_ray_query_value_intersection_type);
   nir_def *hit = nir_ine_imm(b, type, 0);
   nir_store_var(b, state->traversal.hit, hit, 1);
   nir_def *load_hit = hit;
   if (commit_mode != HK_NATIVE_COMMIT_LOAD_ALL &&
       (!compiler->has_chit ||
        (hk_m5_rt_analyze_flags(nir_get_scalar(flags, 0)).ones &
         SpvRayFlagsSkipClosestHitShaderKHRMask))) {
      /* Do not even build the calls: hk_rt_inlining_fits() would count them. */
      return query;
   } else if (commit_mode != HK_NATIVE_COMMIT_LOAD_ALL) {
      load_hit = nir_iand(b, hit,
         nir_inot(b, nir_test_mask(b, flags,
                                   SpvRayFlagsSkipClosestHitShaderKHRMask)));
   }
   nir_push_if(b, load_hit);
   {
      struct hk_rt_committed_hit committed = {
         .q = q, .type = type, .has_isec = has_isec,
      };
      if (commit_mode == HK_NATIVE_COMMIT_ENTER_CHIT) {
         struct hk_sbt_entry chit_entry = hk_rt_native_load_hit_sbt_entry(
            b, compiler, q, true, HK_RT_GROUP_RECURSIVE,
            MESA_SHADER_CLOSEST_HIT, true, false, &committed.sbt_geo,
            &committed.sbt_instance);
         hk_rt_cont_enter(b, compiler, chit_entry, MESA_SHADER_CLOSEST_HIT,
                          &committed);
      } else if (commit_mode == HK_NATIVE_COMMIT_DISPATCH_CHIT) {
         struct hk_sbt_entry chit_entry = hk_rt_native_load_hit_sbt_entry(
            b, compiler, q, true, HK_RT_GROUP_RECURSIVE,
            MESA_SHADER_CLOSEST_HIT, true, true, &committed.sbt_geo,
            &committed.sbt_instance);
         hk_rt_emit_stage_dispatch(
            b, compiler, chit_entry.value, HK_RT_GROUP_RECURSIVE,
            MESA_SHADER_CLOSEST_HIT, hk_rt_emit_native_chit,
            &(const struct hk_rt_native_hit){
               .query = q, .shader_record_ptr = chit_entry.shader_record_ptr,
               .geometry = committed.sbt_geo,
               .instance_addr = committed.sbt_instance,
               .type = type, .has_isec = has_isec,
            });
      } else {
         /* hk_hit_object_trace() loads HK_HOBJ_TRI_POS_* straight from the
          * query inside if (hit && type == 1), so skip populating state->tri_pos
          * here. */
         hk_rt_native_load_hit_state(b, compiler, q, true, !has_isec,
                                     HK_RT_HIT_FIELD_ALL &
                                        ~HK_RT_HIT_FIELD_TRI_POS);
         if (has_isec) {
            nir_push_if(b, nir_ieq_imm(b, type, 2));
            nir_store_var(b, state->hit_kind,
                          nir_load_var(b, compiler->native_hit_kind), 1);
            nir_def *frame = nir_load_var(b, state->stack_ptr);
            for (unsigned i = 0; i < HK_RAY_HIT_ATTRIBS_SIZE / 4; ++i) {
               nir_store_scratch(b,
                  nir_load_deref(b, hk_native_hit_attrib(b, compiler, i)),
                  nir_iadd_imm(b, frame, 4 * i), .align_mul = 4,
                  .write_mask = 0x1);
            }
            nir_pop_if(b, NULL);
         }
      }
   }
   nir_pop_if(b, NULL);
   return query;
}

static void hk_rt_dispatch_hit_or_miss(nir_builder *, struct hk_rt_compiler *,
                                       nir_def *, nir_def *);
static nir_variable *hk_deref_base_var(nir_deref_instr *);

/*
 * Traverse `accel_struct` with the given ray from the current stack pointer,
 * which is the callee frame: hit attributes land at its base.  Leaves the hit
 * in the shader state and traversal.hit.
 */
static void
hk_rt_emit_traversal(nir_builder *b, struct hk_rt_compiler *compiler,
                     nir_def *accel_struct, nir_def *flags, nir_def *cull_mask,
                     nir_def *sbt_offset, nir_def *sbt_stride,
                     nir_def *miss_index, nir_def *origin, nir_def *tmin,
                     nir_def *dir, nir_def *tmax)
{
   struct hk_rt_shader_state *state = &compiler->state;

   hk_ray_traversal_state_init(b->impl, &state->traversal);

   nir_store_var(b, state->bvh_base, accel_struct, 0x1);
   nir_store_var(b, state->flags, flags, 0x1);
   nir_store_var(b, state->cull_mask, cull_mask, 0x1);
   nir_store_var(b, state->sbt_offset, sbt_offset, 0x1);
   nir_store_var(b, state->sbt_stride, sbt_stride, 0x1);
   nir_store_var(b, state->miss_index, miss_index, 0x1);
   nir_store_var(b, state->origin, origin, 0x7);
   nir_store_var(b, state->tmin, tmin, 0x1);
   nir_store_var(b, state->dir, dir, 0x7);
   nir_store_var(b, state->tmax, tmax, 0x1);

   nir_store_var(b, state->traversal.bvh_base, accel_struct, 0x1);
   nir_store_var(b, state->traversal.origin, origin, 0x7);
   nir_store_var(b, state->traversal.dir, dir, 0x7);
   nir_store_var(b, state->traversal.inv_dir, hk_safe_inv_dir(b, dir), 0x7);
   nir_store_var(b, state->traversal.current_node,
                 nir_imm_int(b, HK_BVH_ROOT_NODE), 0x1);
   nir_store_var(b, state->traversal.stack_base, nir_imm_int(b, -1), 0x1);
   nir_store_var(b, state->traversal.stack_ptr, nir_imm_int(b, 0), 0x1);

   nir_store_var(b, state->traversal.hit, nir_imm_false(b), 0x1);

   struct hk_ray_traversal_vars vars = {
      .tmax = nir_build_deref_var(b, state->tmax),
      .origin = nir_build_deref_var(b, state->traversal.origin),
      .dir = nir_build_deref_var(b, state->traversal.dir),
      .inv_dir = nir_build_deref_var(b, state->traversal.inv_dir),
      .bvh_base = nir_build_deref_var(b, state->traversal.bvh_base),
      .current_node = nir_build_deref_var(b, state->traversal.current_node),
      .stack_base = nir_build_deref_var(b, state->traversal.stack_base),
      .stack_ptr = nir_build_deref_var(b, state->traversal.stack_ptr),
      .stack = nir_build_deref_var(b, state->traversal.stack),
      .instance_addr = nir_build_deref_var(b, state->traversal.instance_addr),
      .sbt_offset_and_flags =
         nir_build_deref_var(b, state->traversal.sbt_offset_and_flags),
   };

   struct hk_ray_traversal_args args = {
      .root_bvh_base = accel_struct,
      .flags = flags,
      .cull_mask = nir_ishl_imm(b, cull_mask, 24),
      .origin = origin,
      .tmin = tmin,
      .dir = dir,
      .vars = vars,
      .aabb_cb =
         (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR)
            ? NULL
            : hk_handle_aabb_intersection,
      .triangle_cb =
         (compiler->flags &
          VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR)
            ? NULL
            : hk_handle_triangle_intersection,
      .data = compiler,
   };

   nir_push_if(b, nir_ine_imm(b, accel_struct, 0));
   if (compiler->native_agx)
      hk_trace_ray_native(b, compiler, accel_struct, flags, cull_mask,
                          origin, tmin, dir, tmax,
                          compiler->continuation ? HK_NATIVE_COMMIT_ENTER_CHIT
                                                 : HK_NATIVE_COMMIT_DISPATCH_CHIT);
   else
      hk_build_ray_traversal(b, &args);
   nir_pop_if(b, NULL);
}

static void
hk_trace_ray(nir_builder *b, struct hk_rt_compiler *compiler,
             nir_intrinsic_instr *instr)
{
   struct hk_rt_shader_state *state = &compiler->state;
   struct hk_rt_saved_state saved = hk_rt_save_state(b, state);

   nir_def *accel_struct = instr->src[0].ssa;
   nir_def *flags = instr->src[1].ssa;
   nir_def *cull_mask = instr->src[2].ssa;
   nir_def *sbt_offset = nir_iand_imm(b, instr->src[3].ssa, 0xF);
   nir_def *sbt_stride = nir_iand_imm(b, instr->src[4].ssa, 0xF);
   nir_def *miss_index = nir_iand_imm(b, instr->src[5].ssa, 0xFFFF);
   nir_def *origin = instr->src[6].ssa;
   nir_def *tmin = instr->src[7].ssa;
   nir_def *dir = instr->src[8].ssa;
   nir_def *tmax = instr->src[9].ssa;
   nir_def *payload = instr->src[10].ssa;

   const uint32_t stack_size =
      hk_rt_function_stack_size(compiler, b->impl->function);
   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size),
                 0x1);

   nir_store_var(b, state->shader_call_data_offset,
                 nir_iadd_imm(b, payload, -(int32_t)stack_size), 0x1);
   /* Traversal writes hit attributes at the callee frame base even when no
    * closest-hit shader has scratch of its own. */
   compiler->sizes.closest_hit =
      MAX2(compiler->sizes.closest_hit, HK_RAY_HIT_ATTRIBS_SIZE);

   hk_rt_emit_traversal(b, compiler, accel_struct, flags, cull_mask,
                        sbt_offset, sbt_stride, miss_index, origin, tmin, dir,
                        tmax);

   if (compiler->native_agx) {
      nir_push_if(b, nir_inot(b, nir_load_var(b, state->traversal.hit)));
      hk_rt_dispatch_miss(b, compiler, miss_index);
      nir_pop_if(b, NULL);
   } else {
      hk_rt_dispatch_hit_or_miss(b, compiler, flags, miss_index);
   }

   hk_rt_restore_state(b, &saved);
}

static void
hk_rt_load_wto(nir_builder *b, const struct hk_rt_compiler *compiler,
               nir_def *instance, nir_def *rows[3], bool need_translation)
{
   if (!compiler->native_agx) {
      hk_load_wto_matrix(b, instance, NULL, rows);
      return;
   }
   /* Native instance nodes store four packed vec3 WTO columns at offset 16
    * (16-byte aligned). Load as aligned vec4 chunks instead of four unaligned
    * vec3 loads, and skip the translation words when only the 3x3 rotation is
    * needed (e.g. object-space ray direction). */
   nir_def *w0 = nir_load_global(b, 4, 32, nir_iadd_imm(b, instance, 16),
                                 .align_mul = 16,
                                 .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *w1 = nir_load_global(b, 4, 32, nir_iadd_imm(b, instance, 32),
                                 .align_mul = 16,
                                 .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   if (need_translation) {
      nir_def *w2 = nir_load_global(b, 4, 32, nir_iadd_imm(b, instance, 48),
                                    .align_mul = 16,
                                    .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      rows[0] = nir_vec4(b, nir_channel(b, w0, 0), nir_channel(b, w0, 3),
                         nir_channel(b, w1, 2), nir_channel(b, w2, 1));
      rows[1] = nir_vec4(b, nir_channel(b, w0, 1), nir_channel(b, w1, 0),
                         nir_channel(b, w1, 3), nir_channel(b, w2, 2));
      rows[2] = nir_vec4(b, nir_channel(b, w0, 2), nir_channel(b, w1, 1),
                         nir_channel(b, w2, 0), nir_channel(b, w2, 3));
   } else {
      nir_def *w2_x = nir_load_global(b, 1, 32, nir_iadd_imm(b, instance, 48),
                                      .align_mul = 16,
                                      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *u = nir_undef(b, 1, 32);
      rows[0] = nir_vec4(b, nir_channel(b, w0, 0), nir_channel(b, w0, 3),
                         nir_channel(b, w1, 2), u);
      rows[1] = nir_vec4(b, nir_channel(b, w0, 1), nir_channel(b, w1, 0),
                         nir_channel(b, w1, 3), u);
      rows[2] = nir_vec4(b, nir_channel(b, w0, 2), nir_channel(b, w1, 1),
                         w2_x, u);
   }
}

/* Native instance nodes store four packed vec3 WTO columns at offset 16. Load
 * only the 16-byte-aligned vec4 chunks covering column `c` so CSE merges full
 * matrix reads into three aligned vec4 loads while partial column reads skip
 * untouched chunks. */
static nir_def *
hk_rt_load_wto_column(nir_builder *b, nir_def *instance, unsigned c)
{
   assert(c < 4);
   if (c == 0) {
      nir_def *w0 = nir_load_global(
         b, 4, 32, nir_iadd_imm(b, instance, 16), .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      return nir_trim_vector(b, w0, 3);
   }
   if (c == 1) {
      nir_def *w0 = nir_load_global(
         b, 4, 32, nir_iadd_imm(b, instance, 16), .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w1 = nir_load_global(
         b, 4, 32, nir_iadd_imm(b, instance, 32), .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      return nir_vec3(b, nir_channel(b, w0, 3), nir_channel(b, w1, 0),
                      nir_channel(b, w1, 1));
   }
   if (c == 2) {
      nir_def *w1 = nir_load_global(
         b, 4, 32, nir_iadd_imm(b, instance, 32), .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w2 = nir_load_global(
         b, 4, 32, nir_iadd_imm(b, instance, 48), .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      return nir_vec3(b, nir_channel(b, w1, 2), nir_channel(b, w1, 3),
                      nir_channel(b, w2, 0));
   }
   nir_def *w2 = nir_load_global(
      b, 4, 32, nir_iadd_imm(b, instance, 48), .align_mul = 16,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   return nir_vec3(b, nir_channel(b, w2, 1), nir_channel(b, w2, 2),
                   nir_channel(b, w2, 3));
}

/* Native instance transform metadata sits at a 64-byte-aligned offset from the
 * instance node (`instance + relative`) as four packed vec3 OTW columns. Load
 * only the 16-byte-aligned vec4 chunks covering column `c` so CSE merges a full
 * matrix read into three aligned vec4 loads instead of four unaligned vec3
 * loads while single-column reads touch at most two aligned chunks. */
static nir_def *
hk_rt_load_otw_column(nir_builder *b, nir_def *instance, unsigned c)
{
   assert(c < 4);
   nir_def *relative = nir_load_global(
      b, 1, 64, nir_iadd_imm(b, instance, 104), .align_mul = 8,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *base = nir_iadd(b, instance, relative);

   if (c == 0) {
      nir_def *w0 = nir_load_global(
         b, 4, 32, base, .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      return nir_trim_vector(b, w0, 3);
   }
   if (c == 1) {
      nir_def *w0 = nir_load_global(
         b, 4, 32, base, .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w1 = nir_load_global(
         b, 4, 32, nir_iadd_imm(b, base, 16), .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      return nir_vec3(b, nir_channel(b, w0, 3), nir_channel(b, w1, 0),
                      nir_channel(b, w1, 1));
   }
   if (c == 2) {
      nir_def *w1 = nir_load_global(
         b, 4, 32, nir_iadd_imm(b, base, 16), .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w2 = nir_load_global(
         b, 4, 32, nir_iadd_imm(b, base, 32), .align_mul = 16,
         .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      return nir_vec3(b, nir_channel(b, w1, 2), nir_channel(b, w1, 3),
                      nir_channel(b, w2, 0));
   }
   nir_def *w2 = nir_load_global(
      b, 4, 32, nir_iadd_imm(b, base, 32), .align_mul = 16,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   return nir_vec3(b, nir_channel(b, w2, 1), nir_channel(b, w2, 2),
                   nir_channel(b, w2, 3));
}


static void
hk_rt_dispatch_closest_hit(nir_builder *b, struct hk_rt_compiler *compiler)
{
   if (!compiler->has_chit)
      return;

   struct hk_rt_shader_state *state = &compiler->state;

   struct hk_sbt_entry chit_entry =
      hk_load_hit_sbt_entry(b, compiler, nir_load_var(b, state->sbt_index));
   nir_store_var(b, state->shader_record_ptr,
                 chit_entry.shader_record_ptr, 0x1);

   hk_rt_emit_stage_dispatch(b, compiler, chit_entry.value,
                             HK_RT_GROUP_RECURSIVE, MESA_SHADER_CLOSEST_HIT,
                             hk_rt_emit_call, &(const bool){true});
}

static void
hk_rt_dispatch_miss(nir_builder *b, struct hk_rt_compiler *compiler,
                    nir_def *miss_index)
{
   if (!compiler->has_miss)
      return;

   struct hk_rt_shader_state *state = &compiler->state;

   struct hk_sbt_entry miss_entry =
      hk_load_miss_sbt_entry(b, compiler, miss_index);
   nir_store_var(b, state->shader_record_ptr,
                 miss_entry.shader_record_ptr, 0x1);

   hk_rt_emit_stage_dispatch(b, compiler, miss_entry.value,
                             HK_RT_GROUP_RECURSIVE, MESA_SHADER_MISS,
                             hk_rt_emit_call, &(const bool){true});
}

static void
hk_rt_dispatch_hit_or_miss(nir_builder *b, struct hk_rt_compiler *compiler,
                           nir_def *flags, nir_def *miss_index)
{
   struct hk_rt_shader_state *state = &compiler->state;

   nir_push_if(b, nir_load_var(b, state->traversal.hit));
   {
      nir_def *skip_chit =
         nir_test_mask(b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask);
      nir_push_if(b, nir_inot(b, skip_chit));
      hk_rt_dispatch_closest_hit(b, compiler);
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      hk_rt_dispatch_miss(b, compiler, miss_index);
   }
   nir_pop_if(b, NULL);
}

enum hk_hit_object_field {
   HK_HOBJ_KIND,
   HK_HOBJ_FLAGS,
   HK_HOBJ_CULL_MASK,
   HK_HOBJ_SBT_OFFSET,
   HK_HOBJ_SBT_STRIDE,
   HK_HOBJ_SBT_INDEX,
   HK_HOBJ_ORIGIN,
   HK_HOBJ_TMIN,
   HK_HOBJ_DIR,
   HK_HOBJ_TMAX,
   HK_HOBJ_INSTANCE_ADDR,
   HK_HOBJ_PRIMITIVE_ID,
   HK_HOBJ_GEOMETRY_ID_AND_FLAGS,
   HK_HOBJ_HIT_KIND,
   HK_HOBJ_BVH_BASE,
   HK_HOBJ_PRIMITIVE_ADDR,
   HK_HOBJ_ATTRIBUTES,
   HK_HOBJ_FIELDS,
   HK_HOBJ_TRI_POS_0 = HK_HOBJ_FIELDS,
   HK_HOBJ_TRI_POS_1,
   HK_HOBJ_TRI_POS_2,
   HK_HOBJ_NATIVE_FIELDS,
};

#define HK_HOBJ_EMPTY 0
#define HK_HOBJ_MISS  1
#define HK_HOBJ_HIT   2
#define HK_HOBJ_ATTRIBUTE_WORDS (HK_RAY_HIT_ATTRIBS_SIZE / 4)

static const struct glsl_type *
hk_hit_object_type(bool native_agx)
{
   const struct glsl_struct_field fields[HK_HOBJ_NATIVE_FIELDS] = {
      [HK_HOBJ_KIND] = {.type = glsl_uint_type(), .name = "kind"},
      [HK_HOBJ_FLAGS] = {.type = glsl_uint_type(), .name = "flags"},
      [HK_HOBJ_CULL_MASK] = {.type = glsl_uint_type(), .name = "cull_mask"},
      [HK_HOBJ_SBT_OFFSET] = {.type = glsl_uint_type(), .name = "sbt_offset"},
      [HK_HOBJ_SBT_STRIDE] = {.type = glsl_uint_type(), .name = "sbt_stride"},
      [HK_HOBJ_SBT_INDEX] = {.type = glsl_uint_type(), .name = "sbt_index"},
      [HK_HOBJ_ORIGIN] = {.type = glsl_vec_type(3), .name = "origin"},
      [HK_HOBJ_TMIN] = {.type = glsl_float_type(), .name = "tmin"},
      [HK_HOBJ_DIR] = {.type = glsl_vec_type(3), .name = "dir"},
      [HK_HOBJ_TMAX] = {.type = glsl_float_type(), .name = "tmax"},
      [HK_HOBJ_INSTANCE_ADDR] = {.type = glsl_uint64_t_type(), .name = "instance_addr"},
      [HK_HOBJ_PRIMITIVE_ID] = {.type = glsl_uint_type(), .name = "primitive_id"},
      [HK_HOBJ_GEOMETRY_ID_AND_FLAGS] = {.type = glsl_uint_type(), .name = "geometry_id_and_flags"},
      [HK_HOBJ_HIT_KIND] = {.type = glsl_uint_type(), .name = "hit_kind"},
      [HK_HOBJ_BVH_BASE] = {.type = glsl_uint64_t_type(), .name = "bvh_base"},
      [HK_HOBJ_PRIMITIVE_ADDR] = {.type = glsl_uint64_t_type(), .name = "primitive_addr"},
      [HK_HOBJ_ATTRIBUTES] = {.type = glsl_array_type(glsl_uint_type(), HK_HOBJ_ATTRIBUTE_WORDS, 0),
                              .name = "attributes"},
      [HK_HOBJ_TRI_POS_0] = {.type = glsl_vector_type(GLSL_TYPE_FLOAT, 3), .name = "tri_pos0"},
      [HK_HOBJ_TRI_POS_1] = {.type = glsl_vector_type(GLSL_TYPE_FLOAT, 3), .name = "tri_pos1"},
      [HK_HOBJ_TRI_POS_2] = {.type = glsl_vector_type(GLSL_TYPE_FLOAT, 3), .name = "tri_pos2"},
   };
   return glsl_struct_type(fields,
                           native_agx ? HK_HOBJ_NATIVE_FIELDS : HK_HOBJ_FIELDS,
                           native_agx ? "hk_hit_object_native" : "hk_hit_object",
                           false);
}

static void
hk_retype_hit_objects(nir_shader *nir, bool native_agx)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool any = false;
   const struct glsl_type *hobj_type = hk_hit_object_type(native_agx);
   nir_foreach_variable_in_shader(var, nir) {
      if (var->data.hit_object) {
         var->type = glsl_type_wrap_in_arrays(hobj_type, var->type);
         any = true;
      }
   }
   nir_foreach_function_temp_variable(var, impl) {
      if (var->data.hit_object) {
         var->type = glsl_type_wrap_in_arrays(hobj_type, var->type);
         any = true;
      }
   }
   if (!any)
      return;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         nir_variable *var = hk_deref_base_var(deref);
         if (!var || !var->data.hit_object)
            continue;
         if (deref->deref_type == nir_deref_type_var)
            deref->type = var->type;
         else if (deref->deref_type == nir_deref_type_array)
            deref->type = glsl_get_array_element(nir_deref_instr_parent(deref)->type);
      }
   }
   nir_progress(true, impl, nir_metadata_all);
}

static nir_deref_instr *
hk_hobj_field(nir_builder *b, nir_deref_instr *hobj, enum hk_hit_object_field field)
{
   return nir_build_deref_struct(b, hobj, field);
}

static nir_def *
hk_hobj_load(nir_builder *b, nir_deref_instr *hobj, enum hk_hit_object_field field)
{
   return nir_load_deref(b, hk_hobj_field(b, hobj, field));
}

static void
hk_hobj_store(nir_builder *b, nir_deref_instr *hobj, enum hk_hit_object_field field,
              nir_def *value)
{
   nir_store_deref(b, hk_hobj_field(b, hobj, field), value,
                   BITFIELD_MASK(value->num_components));
}

static nir_deref_instr *
hk_hobj_attribute(nir_builder *b, nir_deref_instr *hobj, unsigned word)
{
   return nir_build_deref_array_imm(b, hk_hobj_field(b, hobj, HK_HOBJ_ATTRIBUTES), word);
}

static void
hk_hobj_clear(nir_builder *b, const struct hk_rt_compiler *compiler,
              nir_deref_instr *hobj, unsigned kind)
{
   hk_hobj_store(b, hobj, HK_HOBJ_KIND, nir_imm_int(b, kind));
   hk_hobj_store(b, hobj, HK_HOBJ_CULL_MASK, nir_imm_int(b, 0xFF));
   hk_hobj_store(b, hobj, HK_HOBJ_SBT_OFFSET, nir_imm_int(b, 0));
   hk_hobj_store(b, hobj, HK_HOBJ_SBT_STRIDE, nir_imm_int(b, 0));
   hk_hobj_store(b, hobj, HK_HOBJ_INSTANCE_ADDR, nir_imm_int64(b, 0));
   hk_hobj_store(b, hobj, HK_HOBJ_PRIMITIVE_ID, nir_imm_int(b, 0));
   hk_hobj_store(b, hobj, HK_HOBJ_GEOMETRY_ID_AND_FLAGS, nir_imm_int(b, 0));
   hk_hobj_store(b, hobj, HK_HOBJ_HIT_KIND, nir_imm_int(b, 0));
   hk_hobj_store(b, hobj, HK_HOBJ_BVH_BASE, nir_imm_int64(b, 0));
   hk_hobj_store(b, hobj, HK_HOBJ_PRIMITIVE_ADDR, nir_imm_int64(b, 0));
   if (compiler->native_agx) {
      for (unsigned col = 0; col < 3; ++col)
         hk_hobj_store(b, hobj, HK_HOBJ_TRI_POS_0 + col, nir_imm_zero(b, 3, 32));
   }
}

static void
hk_hobj_push_frame(nir_builder *b, struct hk_rt_compiler *compiler,
                   nir_def *payload)
{
   struct hk_rt_shader_state *state = &compiler->state;
   const uint32_t stack_size =
      hk_rt_function_stack_size(compiler, b->impl->function);
   nir_def *stack_ptr = nir_load_var(b, state->stack_ptr);
   nir_store_var(b, state->stack_ptr, nir_iadd_imm(b, stack_ptr, stack_size), 0x1);
   nir_store_var(b, state->shader_call_data_offset,
                 nir_iadd_imm(b, payload, -(int32_t)stack_size), 0x1);
   /* hitObjectTraceRayEXT and hitObjectExecuteShaderEXT read/write
    * HK_HOBJ_ATTRIBUTE_WORDS at the pushed callee frame base even when no
    * closest-hit shader runs or has scratch of its own. Reserve that window
    * so nir_lower_vars_to_scratch() places megakernel locals above it. */
   compiler->sizes.closest_hit =
      MAX2(compiler->sizes.closest_hit, HK_HOBJ_ATTRIBUTE_WORDS * 4u);
   compiler->has_hit_object_frame = true;
}

static void
hk_hit_object_trace(nir_builder *b, struct hk_rt_compiler *compiler,
                    nir_intrinsic_instr *intr)
{
   struct hk_rt_shader_state *state = &compiler->state;
   nir_deref_instr *hobj = nir_src_as_deref(intr->src[0]);
   struct hk_rt_saved_state saved = hk_rt_save_state(b, state);

   nir_def *accel_struct = intr->src[1].ssa;
   nir_def *flags = intr->src[2].ssa;
   nir_def *cull_mask = intr->src[3].ssa;
   nir_def *sbt_offset = nir_iand_imm(b, nir_channel(b, intr->src[4].ssa, 0), 0xF);
   nir_def *sbt_stride = nir_iand_imm(b, nir_channel(b, intr->src[4].ssa, 1), 0xF);
   nir_def *miss_index = nir_iand_imm(b, intr->src[5].ssa, 0xFFFF);
   nir_def *origin = intr->src[6].ssa;
   nir_def *tmin = intr->src[7].ssa;
   nir_def *dir = intr->src[8].ssa;
   nir_def *tmax = intr->src[9].ssa;
   nir_def *payload = intr->src[10].ssa;

   hk_hobj_push_frame(b, compiler, payload);
   hk_ray_traversal_state_init(b->impl, &state->traversal);

   nir_store_var(b, state->bvh_base, accel_struct, 0x1);
   nir_store_var(b, state->flags, flags, 0x1);
   nir_store_var(b, state->cull_mask, cull_mask, 0x1);
   nir_store_var(b, state->sbt_offset, sbt_offset, 0x1);
   nir_store_var(b, state->sbt_stride, sbt_stride, 0x1);
   nir_store_var(b, state->miss_index, miss_index, 0x1);
   nir_store_var(b, state->origin, origin, 0x7);
   nir_store_var(b, state->tmin, tmin, 0x1);
   nir_store_var(b, state->dir, dir, 0x7);
   nir_store_var(b, state->tmax, tmax, 0x1);

   nir_store_var(b, state->traversal.bvh_base, accel_struct, 0x1);
   nir_store_var(b, state->traversal.origin, origin, 0x7);
   nir_store_var(b, state->traversal.dir, dir, 0x7);
   nir_store_var(b, state->traversal.inv_dir, hk_safe_inv_dir(b, dir), 0x7);
   nir_store_var(b, state->traversal.current_node,
                 nir_imm_int(b, HK_BVH_ROOT_NODE), 0x1);
   nir_store_var(b, state->traversal.stack_base, nir_imm_int(b, -1), 0x1);
   nir_store_var(b, state->traversal.stack_ptr, nir_imm_int(b, 0), 0x1);
   nir_store_var(b, state->traversal.hit, nir_imm_false(b), 0x1);

   struct hk_ray_traversal_vars vars = {
      .tmax = nir_build_deref_var(b, state->tmax),
      .origin = nir_build_deref_var(b, state->traversal.origin),
      .dir = nir_build_deref_var(b, state->traversal.dir),
      .inv_dir = nir_build_deref_var(b, state->traversal.inv_dir),
      .bvh_base = nir_build_deref_var(b, state->traversal.bvh_base),
      .current_node = nir_build_deref_var(b, state->traversal.current_node),
      .stack_base = nir_build_deref_var(b, state->traversal.stack_base),
      .stack_ptr = nir_build_deref_var(b, state->traversal.stack_ptr),
      .stack = nir_build_deref_var(b, state->traversal.stack),
      .instance_addr = nir_build_deref_var(b, state->traversal.instance_addr),
      .sbt_offset_and_flags =
         nir_build_deref_var(b, state->traversal.sbt_offset_and_flags),
   };
   struct hk_ray_traversal_args args = {
      .root_bvh_base = accel_struct,
      .flags = flags,
      .cull_mask = nir_ishl_imm(b, cull_mask, 24),
      .origin = origin,
      .tmin = tmin,
      .dir = dir,
      .vars = vars,
      .aabb_cb =
         (compiler->flags & VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_AABBS_BIT_KHR)
            ? NULL
            : hk_handle_aabb_intersection,
      .triangle_cb =
         (compiler->flags &
          VK_PIPELINE_CREATE_2_RAY_TRACING_SKIP_TRIANGLES_BIT_KHR)
            ? NULL
            : hk_handle_triangle_intersection,
      .data = compiler,
   };

   nir_variable *native_query = NULL;
   nir_push_if(b, nir_ine_imm(b, accel_struct, 0));
   if (compiler->native_agx)
      native_query = hk_trace_ray_native(
         b, compiler, accel_struct, flags, cull_mask, origin, tmin, dir, tmax,
         HK_NATIVE_COMMIT_LOAD_ALL);
   else
      hk_build_ray_traversal(b, &args);
   nir_pop_if(b, NULL);

   nir_def *hit = nir_load_var(b, state->traversal.hit);
   hk_hobj_store(b, hobj, HK_HOBJ_KIND,
                 nir_bcsel(b, hit, nir_imm_int(b, HK_HOBJ_HIT), nir_imm_int(b, HK_HOBJ_MISS)));
   hk_hobj_store(b, hobj, HK_HOBJ_FLAGS, flags);
   hk_hobj_store(b, hobj, HK_HOBJ_CULL_MASK, cull_mask);
   hk_hobj_store(b, hobj, HK_HOBJ_SBT_OFFSET, sbt_offset);
   hk_hobj_store(b, hobj, HK_HOBJ_SBT_STRIDE, sbt_stride);
   hk_hobj_store(b, hobj, HK_HOBJ_SBT_INDEX,
                 nir_bcsel(b, hit, nir_load_var(b, state->sbt_index), miss_index));
   hk_hobj_store(b, hobj, HK_HOBJ_ORIGIN, origin);
   hk_hobj_store(b, hobj, HK_HOBJ_TMIN, tmin);
   hk_hobj_store(b, hobj, HK_HOBJ_DIR, dir);
   hk_hobj_store(b, hobj, HK_HOBJ_TMAX, nir_load_var(b, state->tmax));
   hk_hobj_store(b, hobj, HK_HOBJ_INSTANCE_ADDR, nir_load_var(b, state->instance_addr));
   hk_hobj_store(b, hobj, HK_HOBJ_PRIMITIVE_ID, nir_load_var(b, state->primitive_id));
   hk_hobj_store(b, hobj, HK_HOBJ_GEOMETRY_ID_AND_FLAGS,
                 nir_load_var(b, state->geometry_id_and_flags));
   hk_hobj_store(b, hobj, HK_HOBJ_HIT_KIND, nir_load_var(b, state->hit_kind));
   hk_hobj_store(b, hobj, HK_HOBJ_BVH_BASE, accel_struct);
   hk_hobj_store(b, hobj, HK_HOBJ_PRIMITIVE_ADDR, state->primitive_addr ?
                 nir_load_var(b, state->primitive_addr) : nir_imm_int64(b, 0));
   nir_def *frame = nir_load_var(b, state->stack_ptr);
   for (unsigned i = 0; i < HK_HOBJ_ATTRIBUTE_WORDS; ++i) {
      nir_def *word = nir_load_scratch(b, 1, 32, nir_iadd_imm(b, frame, 4 * i),
                                       .align_mul = 4);
      nir_store_deref(b, hk_hobj_attribute(b, hobj, i), word, 0x1);
   }
   if (compiler->native_agx) {
      assert(native_query);
      nir_def *q = &nir_build_deref_var(b, native_query)->def;
      nir_def *type = nir_rq_load(b, 1, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_type);
      nir_push_if(b, nir_iand(b, hit, nir_ieq_imm(b, type, 1)));
      nir_def *bary = nir_rq_load(b, 2, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_barycentrics);
      for (unsigned i = 0; i < 2; ++i)
         nir_store_deref(b, hk_hobj_attribute(b, hobj, i),
                         nir_channel(b, bary, i), 0x1);
      if (compiler->uses_tri_pos) {
         for (unsigned col = 0; col < 3; ++col) {
            nir_def *pos = nir_rq_load(b, 3, 32, q, .committed = true,
               .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions,
               .column = col);
            hk_hobj_store(b, hobj, HK_HOBJ_TRI_POS_0 + col, pos);
         }
      }
      nir_pop_if(b, NULL);
   }

   hk_rt_restore_state(b, &saved);
}

static void
hk_hit_object_execute(nir_builder *b, struct hk_rt_compiler *compiler,
                      nir_intrinsic_instr *intr)
{
   struct hk_rt_shader_state *state = &compiler->state;
   nir_deref_instr *hobj = nir_src_as_deref(intr->src[0]);
   nir_def *payload = intr->src[1].ssa;
   struct hk_rt_saved_state saved = hk_rt_save_state(b, state);

   hk_ray_traversal_state_init(b->impl, &state->traversal);
   nir_def *kind = hk_hobj_load(b, hobj, HK_HOBJ_KIND);
   nir_push_if(b, nir_ine_imm(b, kind, HK_HOBJ_EMPTY));
   {
      hk_hobj_push_frame(b, compiler, payload);
      nir_def *flags = hk_hobj_load(b, hobj, HK_HOBJ_FLAGS);
      nir_def *sbt_index = hk_hobj_load(b, hobj, HK_HOBJ_SBT_INDEX);
      nir_store_var(b, state->bvh_base, hk_hobj_load(b, hobj, HK_HOBJ_BVH_BASE), 0x1);
      nir_store_var(b, state->flags, flags, 0x1);
      nir_store_var(b, state->cull_mask, hk_hobj_load(b, hobj, HK_HOBJ_CULL_MASK), 0x1);
      nir_store_var(b, state->sbt_offset, hk_hobj_load(b, hobj, HK_HOBJ_SBT_OFFSET), 0x1);
      nir_store_var(b, state->sbt_stride, hk_hobj_load(b, hobj, HK_HOBJ_SBT_STRIDE), 0x1);
      nir_store_var(b, state->miss_index, sbt_index, 0x1);
      nir_store_var(b, state->origin, hk_hobj_load(b, hobj, HK_HOBJ_ORIGIN), 0x7);
      nir_store_var(b, state->tmin, hk_hobj_load(b, hobj, HK_HOBJ_TMIN), 0x1);
      nir_store_var(b, state->dir, hk_hobj_load(b, hobj, HK_HOBJ_DIR), 0x7);
      nir_store_var(b, state->tmax, hk_hobj_load(b, hobj, HK_HOBJ_TMAX), 0x1);
      nir_def *instance_addr = hk_hobj_load(b, hobj, HK_HOBJ_INSTANCE_ADDR);
      nir_store_var(b, state->instance_addr, instance_addr, 0x1);
      if (state->instance_id) {
         nir_push_if(b, nir_ieq_imm(b, kind, HK_HOBJ_HIT));
         nir_def *ids = nir_load_global(b, 2, 32,
            nir_iadd_imm(b, instance_addr, 96), .align_mul = 4,
            .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
         nir_store_var(b, state->instance_id, nir_channel(b, ids, 1), 0x1);
         nir_store_var(b, state->instance_custom_index,
                       nir_iand_imm(b, nir_channel(b, ids, 0), 0xFFFFFF), 0x1);
         nir_pop_if(b, NULL);
      }
      nir_store_var(b, state->primitive_id,
                    hk_hobj_load(b, hobj, HK_HOBJ_PRIMITIVE_ID), 0x1);
      nir_store_var(b, state->geometry_id_and_flags,
                    hk_hobj_load(b, hobj, HK_HOBJ_GEOMETRY_ID_AND_FLAGS), 0x1);
      nir_store_var(b, state->hit_kind, hk_hobj_load(b, hobj, HK_HOBJ_HIT_KIND), 0x1);
      nir_store_var(b, state->sbt_index, sbt_index, 0x1);
      if (state->primitive_addr)
         nir_store_var(b, state->primitive_addr,
                       hk_hobj_load(b, hobj, HK_HOBJ_PRIMITIVE_ADDR), 0x1);
      if (state->tri_pos[0]) {
         for (unsigned col = 0; col < 3; ++col)
            nir_store_var(b, state->tri_pos[col],
                          hk_hobj_load(b, hobj, HK_HOBJ_TRI_POS_0 + col), 0x7);
      }
      nir_store_var(b, state->traversal.hit, nir_ieq_imm(b, kind, HK_HOBJ_HIT), 0x1);
      nir_def *frame = nir_load_var(b, state->stack_ptr);
      for (unsigned i = 0; i < HK_HOBJ_ATTRIBUTE_WORDS; ++i) {
         nir_store_scratch(b, nir_load_deref(b, hk_hobj_attribute(b, hobj, i)),
                           nir_iadd_imm(b, frame, 4 * i), .align_mul = 4,
                           .write_mask = 0x1);
      }
      hk_rt_dispatch_hit_or_miss(b, compiler, flags, sbt_index);
   }
   nir_pop_if(b, NULL);

   hk_rt_restore_state(b, &saved);
}

static void
hk_hit_object_record_miss(nir_builder *b, const struct hk_rt_compiler *compiler,
                          nir_intrinsic_instr *intr)
{
   nir_deref_instr *hobj = nir_src_as_deref(intr->src[0]);
   hk_hobj_clear(b, compiler, hobj, HK_HOBJ_MISS);
   hk_hobj_store(b, hobj, HK_HOBJ_FLAGS, intr->src[1].ssa);
   hk_hobj_store(b, hobj, HK_HOBJ_SBT_INDEX, nir_iand_imm(b, intr->src[2].ssa, 0xFFFF));
   hk_hobj_store(b, hobj, HK_HOBJ_ORIGIN, intr->src[3].ssa);
   hk_hobj_store(b, hobj, HK_HOBJ_TMIN, intr->src[4].ssa);
   hk_hobj_store(b, hobj, HK_HOBJ_DIR, intr->src[5].ssa);
   hk_hobj_store(b, hobj, HK_HOBJ_TMAX, intr->src[6].ssa);
}

static void
hk_hit_object_record_from_query(nir_builder *b, struct hk_rt_compiler *compiler,
                                nir_intrinsic_instr *intr)
{
   nir_deref_instr *hobj = nir_src_as_deref(intr->src[0]);
   nir_def *q = intr->src[1].ssa;
   nir_def *sbt_index = intr->src[2].ssa;
   nir_def *hit_kind = intr->src[3].ssa;

   nir_def *type = nir_rq_load(b, 1, 32, q, .committed = true,
                               .ray_query_value = nir_ray_query_value_intersection_type);
   nir_push_if(b, nir_ine_imm(b, type, 0));
   {
      hk_hobj_clear(b, compiler, hobj, HK_HOBJ_HIT);
      hk_hobj_store(b, hobj, HK_HOBJ_FLAGS, nir_rq_load(b, 1, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_flags));
      hk_hobj_store(b, hobj, HK_HOBJ_SBT_INDEX, sbt_index);
      hk_hobj_store(b, hobj, HK_HOBJ_ORIGIN, nir_rq_load(b, 3, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_world_ray_origin));
      hk_hobj_store(b, hobj, HK_HOBJ_TMIN, nir_rq_load(b, 1, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_tmin));
      hk_hobj_store(b, hobj, HK_HOBJ_DIR, nir_rq_load(b, 3, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_world_ray_direction));
      hk_hobj_store(b, hobj, HK_HOBJ_TMAX, nir_rq_load(b, 1, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_t));
      nir_def *instance = nir_rq_load(b, 1, 64, q, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_instance_address);
      nir_def *primitive = nir_rq_load(b, 1, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_primitive_index);
      nir_def *geometry = nir_rq_load(b, 1, 32, q, .committed = true,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index);
      hk_hobj_store(b, hobj, HK_HOBJ_INSTANCE_ADDR, instance);
      hk_hobj_store(b, hobj, HK_HOBJ_PRIMITIVE_ID, primitive);
      hk_hobj_store(b, hobj, HK_HOBJ_GEOMETRY_ID_AND_FLAGS, geometry);
      /* The application's hit kind and attributes describe a generated hit.
       * A triangle already has its own. */
      nir_push_if(b, nir_ieq_imm(b, type, 1));
      {
         nir_def *front = nir_rq_load(b, 1, 1, q, .committed = true,
            .ray_query_value = nir_ray_query_value_intersection_front_face);
         hk_hobj_store(b, hobj, HK_HOBJ_HIT_KIND,
            nir_bcsel(b, front, nir_imm_int(b, 0xfe), nir_imm_int(b, 0xff)));
         nir_def *bary = nir_rq_load(b, 2, 32, q, .committed = true,
            .ray_query_value = nir_ray_query_value_intersection_barycentrics);
         for (unsigned i = 0; i < 2; ++i)
            nir_store_deref(b, hk_hobj_attribute(b, hobj, i),
                            nir_channel(b, bary, i), 0x1);
         if (compiler->native_agx && compiler->uses_tri_pos) {
            for (unsigned col = 0; col < 3; ++col) {
               nir_def *pos = nir_rq_load(b, 3, 32, q, .committed = true,
                  .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions,
                  .column = col);
               hk_hobj_store(b, hobj, HK_HOBJ_TRI_POS_0 + col, pos);
            }
         }
      }
      nir_push_else(b, NULL);
      {
         hk_hobj_store(b, hobj, HK_HOBJ_HIT_KIND, hit_kind);
         nir_def *words = intr->src[4].ssa;
         for (unsigned i = 0; i < words->num_components; ++i)
            nir_store_deref(b, hk_hobj_attribute(b, hobj, i),
                            nir_channel(b, words, i), 0x1);
      }
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      hk_hobj_clear(b, compiler, hobj, HK_HOBJ_EMPTY);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
hk_hit_object_record_ptr(nir_builder *b, nir_deref_instr *hobj)
{
   nir_def *kind = hk_hobj_load(b, hobj, HK_HOBJ_KIND);
   nir_def *sbt_index = hk_hobj_load(b, hobj, HK_HOBJ_SBT_INDEX);
   struct hk_sbt_entry hit = hk_load_sbt_entry(b, sbt_index, HK_RT_CMD_HIT_ADDRESS);
   struct hk_sbt_entry miss = hk_load_sbt_entry(b, sbt_index, HK_RT_CMD_MISS_ADDRESS);
   return nir_bcsel(b, nir_ieq_imm(b, kind, HK_HOBJ_HIT),
                    hit.shader_record_ptr, miss.shader_record_ptr);
}

static nir_def *
hk_hit_object_load(nir_builder *b, struct hk_rt_compiler *compiler,
                   nir_intrinsic_instr *intr)
{
   nir_deref_instr *hobj = nir_src_as_deref(intr->src[0]);
   const unsigned column = nir_intrinsic_column(intr);
   switch (nir_intrinsic_hit_object_value(intr)) {
   case nir_hit_object_value_kind:
      return hk_hobj_load(b, hobj, HK_HOBJ_KIND);
   case nir_hit_object_value_ray_flags:
      return hk_hobj_load(b, hobj, HK_HOBJ_FLAGS);
   case nir_hit_object_value_sbt_record_index:
      return hk_hobj_load(b, hobj, HK_HOBJ_SBT_INDEX);
   case nir_hit_object_value_world_ray_origin:
      return hk_hobj_load(b, hobj, HK_HOBJ_ORIGIN);
   case nir_hit_object_value_tmin:
      return hk_hobj_load(b, hobj, HK_HOBJ_TMIN);
   case nir_hit_object_value_world_ray_direction:
      return hk_hobj_load(b, hobj, HK_HOBJ_DIR);
   case nir_hit_object_value_tmax:
      return hk_hobj_load(b, hobj, HK_HOBJ_TMAX);
   case nir_hit_object_value_primitive_index:
      return hk_hobj_load(b, hobj, HK_HOBJ_PRIMITIVE_ID);
   case nir_hit_object_value_geometry_index:
      return nir_iand_imm(b, hk_hobj_load(b, hobj, HK_HOBJ_GEOMETRY_ID_AND_FLAGS),
                          0xFFFFFFF);
   case nir_hit_object_value_instance_id: {
      nir_def *instance = hk_hobj_load(b, hobj, HK_HOBJ_INSTANCE_ADDR);
      return nir_load_global(b, 1, 32, nir_iadd_imm(b, instance,
         compiler->native_agx ? 100 : offsetof(struct hk_bvh_instance_node, instance_id)),
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   }
   case nir_hit_object_value_instance_custom_index: {
      nir_def *instance = hk_hobj_load(b, hobj, HK_HOBJ_INSTANCE_ADDR);
      nir_def *custom = nir_load_global(b, 1, 32, nir_iadd_imm(b, instance,
         compiler->native_agx ? 96 :
            offsetof(struct hk_bvh_instance_node, custom_instance_and_mask)),
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      return nir_iand_imm(b, custom, 0xFFFFFF);
   }
   case nir_hit_object_value_hit_kind:
      return hk_hobj_load(b, hobj, HK_HOBJ_HIT_KIND);
   case nir_hit_object_value_object_ray_origin:
   case nir_hit_object_value_object_ray_direction: {
      const bool is_origin =
         nir_intrinsic_hit_object_value(intr) == nir_hit_object_value_object_ray_origin;
      nir_def *instance = hk_hobj_load(b, hobj, HK_HOBJ_INSTANCE_ADDR);
      nir_def *wto[3];
      hk_rt_load_wto(b, compiler, instance, wto, is_origin);
      return hk_mul_vec3_mat(b, hk_hobj_load(b, hobj, is_origin ? HK_HOBJ_ORIGIN : HK_HOBJ_DIR),
                             wto, is_origin);
   }
   case nir_hit_object_value_world_to_object: {
      nir_def *instance = hk_hobj_load(b, hobj, HK_HOBJ_INSTANCE_ADDR);
      if (compiler->native_agx)
         return hk_rt_load_wto_column(b, instance, column);
      nir_def *wto[3];
      hk_rt_load_wto(b, compiler, instance, wto, true);
      nir_def *vals[3];
      for (unsigned i = 0; i < 3; ++i)
         vals[i] = nir_channel(b, wto[i], column);
      return nir_vec(b, vals, 3);
   }
   case nir_hit_object_value_object_to_world: {
      nir_def *instance = hk_hobj_load(b, hobj, HK_HOBJ_INSTANCE_ADDR);
      if (compiler->native_agx)
         return hk_rt_load_otw_column(b, instance, column);
      nir_def *rows[3];
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = nir_load_global(b, 4, 32,
            nir_iadd_imm(b, instance,
                         offsetof(struct hk_bvh_instance_node, otw_matrix) + r * 16));
      return nir_vec3(b, nir_channel(b, rows[0], column),
                      nir_channel(b, rows[1], column),
                      nir_channel(b, rows[2], column));
   }
   case nir_hit_object_value_shader_record_buffer_handle:
      return nir_unpack_64_2x32(b, hk_hit_object_record_ptr(b, hobj));
   case nir_hit_object_value_triangle_vertex_positions:
      if (compiler->native_agx)
         return hk_hobj_load(b, hobj, HK_HOBJ_TRI_POS_0 + column);
      return hk_load_vertex_position(b, hk_hobj_load(b, hobj, HK_HOBJ_PRIMITIVE_ADDR),
                                     column);
   default:
      UNREACHABLE("invalid hit object value");
   }
}

/* ------------------------------------------------------------------------ */
/* Continuation mode                                                         */
/* ------------------------------------------------------------------------ */

/*
 * The inlined megakernel needs one copy of a stage per trace depth, so a stage
 * with k trace sites costs k^depth copies.  Deeper pipelines split raygen,
 * closest-hit, miss and callable stages at every traceRayEXT and
 * executeCallableEXT with nir_lower_shader_calls and run the parts from one
 * scheduler loop: each part and traversal (with the intersection and any-hit
 * stages inlined into it) is emitted once, the trace depth is a runtime
 * property of the stack, and each call pushes a return record onto the
 * invocation's scratch stack:
 *
 *    [caller frame, 16-aligned][return record][callee frame ...
 *                                              ^ stack_ptr of the callee
 *
 * A part ends in a call (pc = traversal or the callee's entry, called = true)
 * or by returning, in which case the scheduler pops the record and resumes
 * the caller.  Builtins a stage reads are hoisted to its entry so a resumed
 * part takes them from its spills, not from state a callee overwrote, and the
 * record need not hold them.  The instance loads they imply are valid in any
 * closest-hit; on software-BVH targets vertex positions are not (an AABB hit
 * has none), so the record carries their address, whereas on native AGX RT
 * targets (Gen1 and M5) they read the pre-fetched tri_pos locals without
 * dereferencing memory and can be hoisted safely.
 */
#define HK_RT_CONT_PC_DONE       0 /* what hk_rt_entry_pc() returns for no entry */
#define HK_RT_CONT_PC_TRAVERSE   1
#define HK_RT_CONT_PC_FIRST_PART 2
/* Leaves are numbered from here. The traversal state runs them right away, so
 * that rays that hit and rays that miss return to their callers in the same
 * iteration, and what was loaded of the hit does not live around the loop. */
#define HK_RT_CONT_PC_FIRST_LEAF (1u << 30)

/* Keeps the stack and the backend's spills inside the 64 KiB thread-private
 * frame that static TPS offsets can address. */
#define HK_RT_CONT_MAX_STACK_SIZE (48 * 1024)

static bool
hk_rt_cont_hoist_builtin(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool native_agx = *(const bool *)data;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ray_triangle_vertex_positions:
      if (!native_agx)
         return false;
      nir_instr_move(nir_before_impl(b->impl), &intr->instr);
      return true;
   case nir_intrinsic_load_shader_record_ptr:
   case nir_intrinsic_load_shader_call_data_offset_lvp:
   case nir_intrinsic_load_ray_flags:
   case nir_intrinsic_load_cull_mask:
   case nir_intrinsic_load_ray_world_origin:
   case nir_intrinsic_load_ray_world_direction:
   case nir_intrinsic_load_ray_object_origin:
   case nir_intrinsic_load_ray_object_direction:
   case nir_intrinsic_load_ray_t_min:
   case nir_intrinsic_load_ray_t_max:
   case nir_intrinsic_load_ray_hit_kind:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_ray_instance_custom_index:
   case nir_intrinsic_load_ray_geometry_index:
   case nir_intrinsic_load_ray_world_to_object:
   case nir_intrinsic_load_ray_object_to_world:
      nir_instr_move(nir_before_impl(b->impl), &intr->instr);
      return true;
   default:
      return false;
   }
}

static bool
hk_rt_cont_splits(const nir_shader *stage)
{
   return stage->info.stage == MESA_SHADER_RAYGEN ||
          stage->info.stage == MESA_SHADER_CLOSEST_HIT ||
          stage->info.stage == MESA_SHADER_MISS ||
          stage->info.stage == MESA_SHADER_CALLABLE;
}

/* nir_lower_shader_calls leaves scratch_size at the last call's packed
 * frame; an earlier call may spill more. */
static uint32_t
hk_rt_cont_part_frame(nir_shader *part)
{
   uint32_t frame = part->scratch_size;
   nir_foreach_block(block, nir_shader_get_entrypoint(part)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rt_trace_ray ||
             intr->intrinsic == nir_intrinsic_rt_execute_callable)
            frame = MAX2(frame, nir_intrinsic_stack_size(intr));
      }
   }
   return frame;
}

/* Every part gets its own copy of a stage's locals.  A ray query or hit object
 * whose uses span a call would lose its state, so require each to stay inside
 * one part. */
static bool
hk_rt_cont_objects_local(nir_shader *part, unsigned pc, struct hash_table *seen)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(part)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type != nir_deref_type_var ||
             !(deref->var->data.ray_query || deref->var->data.hit_object))
            continue;
         struct hash_entry *entry =
            _mesa_hash_table_search(seen, deref->var->name);
         if (!entry)
            _mesa_hash_table_insert(seen, deref->var->name, (void *)(uintptr_t)pc);
         else if ((uintptr_t)entry->data != pc)
            return false;
      }
   }
   return true;
}

/* Narrow what all trace sites so far agree on to what `intr` passes too, and
 * return what is known of its ray flags. */
static struct hk_m5_rt_flag_bits
hk_rt_merge_trace_site(struct hk_rt_site_args *args,
                       const nir_intrinsic_instr *intr, bool first)
{
   const struct hk_m5_rt_flag_bits bits =
      hk_m5_rt_analyze_flags(nir_get_scalar(intr->src[1].ssa, 0));
   args->flag_ones = first ? bits.ones : args->flag_ones & bits.ones;
   args->flag_zeros = first ? bits.zeros : args->flag_zeros & bits.zeros;

   for (unsigned i = 0; i < HK_RT_TRACE_ARGS; ++i) {
      const nir_def *def = intr->src[i].ssa;
      const bool constant = def->num_components == 1 && def->bit_size == 32 &&
                            nir_src_is_const(intr->src[i]);
      const uint32_t value = constant ? nir_src_as_uint(intr->src[i]) : 0;
      if (first && constant) {
         args->constant |= BITFIELD_BIT(i);
         args->values[i] = value;
      } else if (!constant || args->values[i] != value) {
         args->constant &= ~BITFIELD_BIT(i);
      }
   }
   return bits;
}

/* The ray flags at a site that runs every trace. */
static nir_def *
hk_rt_site_flags(nir_builder *b, const struct hk_rt_site_args *args,
                 nir_def *flags)
{
   if (args->constant & BITFIELD_BIT(1))
      return flags;
   return nir_ior_imm(b, nir_iand_imm(b, flags, ~args->flag_zeros),
                      args->flag_ones);
}

/*
 * Split every raygen, closest-hit, miss and callable stage into parts and size
 * the stack.  Returns false when the pipeline cannot run as continuations; it
 * then keeps the inlined megakernel.
 */
static bool
hk_rt_cont_split(struct hk_rt_compiler *compiler, void *mem_ctx,
                 const struct hk_ray_tracing_group *raygen_group)
{
   struct hk_ray_tracing_pipeline *pipeline = compiler->pipeline;
   const nir_shader *only_raygen =
      raygen_group ? pipeline->stages[raygen_group->recursive_index]->nir
                   : NULL;

   for (unsigned i = 0; i < pipeline->stage_count; ++i) {
      if (only_raygen &&
          pipeline->stages[i]->nir->info.stage == MESA_SHADER_RAYGEN &&
          pipeline->stages[i]->nir != only_raygen)
         continue;
      if (hk_rt_cont_has_intrinsic(pipeline->stages[i]->nir,
                                   nir_intrinsic_hit_object_execute_shader))
         return false;
   }

   struct hk_rt_callable_context *ctx =
      rzalloc(mem_ctx, struct hk_rt_callable_context);
   util_dynarray_init(&ctx->parts, ctx);
   util_dynarray_init(&ctx->leaves, ctx);
   ctx->entries = _mesa_pointer_hash_table_create(ctx);
   struct hash_table *objects =
      _mesa_hash_table_create(ctx, _mesa_hash_string, _mesa_key_string_equal);

   const nir_lower_shader_calls_options options = {
      .address_format = nir_address_format_32bit_offset,
      .stack_alignment = 16,
      .localized_loads = true,
   };
   struct hk_rt_stack_sizes frames = {0};
   uint32_t traversing_frame = 0;
   bool has_callables = false;
   unsigned next_pc = HK_RT_CONT_PC_FIRST_PART, object = 0;
   unsigned next_leaf = HK_RT_CONT_PC_FIRST_LEAF;

   struct hk_rt_payload_use *payloads = rzalloc(ctx, struct hk_rt_payload_use);
   for (unsigned i = 0; i < pipeline->stage_count; ++i) {
      nir_shader *stage = pipeline->stages[i]->nir;
      if (!only_raygen || stage->info.stage != MESA_SHADER_RAYGEN ||
          stage == only_raygen)
         hk_rt_payload_gather(stage, payloads);
   }

   for (unsigned i = 0; i < pipeline->stage_count; ++i) {
      nir_shader *stage = pipeline->stages[i]->nir;
      const uint32_t own = stage->scratch_size;

      if (stage->info.stage == MESA_SHADER_INTERSECTION) {
         frames.intersection = MAX2(frames.intersection, own);
         continue;
      } else if (stage->info.stage == MESA_SHADER_ANY_HIT) {
         frames.any_hit = MAX2(frames.any_hit, own);
         continue;
      } else if ((only_raygen && stage->info.stage == MESA_SHADER_RAYGEN &&
                  stage != only_raygen) ||
                 !hk_rt_cont_splits(stage) || pipeline->stages[i]->noop ||
                 _mesa_hash_table_search(ctx->entries, stage)) {
         continue;
      }

      nir_shader *entry = nir_shader_clone(ctx, stage);
      /* The stack is in memory, where nothing else finds these stores. */
      if (hk_rt_payload_remove_dead_stores(entry, payloads))
         NIR_PASS(_, entry, nir_opt_dce);
      NIR_PASS(_, entry, nir_shader_intrinsics_pass, hk_rt_cont_hoist_builtin,
               nir_metadata_control_flow, &compiler->native_agx);
      nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(entry)) {
         if (var->data.ray_query || var->data.hit_object)
            var->name = ralloc_asprintf(entry, "hk.cont.object%u", object++);
      }

      nir_shader **resumes = NULL;
      uint32_t count = 0;
      nir_lower_shader_calls(entry, &options, &resumes, &count, ctx);

      uint32_t frame = 0;
      bool traverses = false;
      for (unsigned j = 0; j <= count; ++j) {
         nir_shader *nir = j ? resumes[j - 1] : entry;
         frame = MAX2(frame, hk_rt_cont_part_frame(nir));
         traverses |=
            hk_rt_cont_has_intrinsic(nir, nir_intrinsic_hit_object_trace_ray);
         nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(instr)->intrinsic !=
                      nir_intrinsic_rt_trace_ray)
                  continue;
               hk_rt_merge_trace_site(&compiler->site_args,
                                      nir_instr_as_intrinsic(instr),
                                      !compiler->cont_traces);
               compiler->cont_traces = true;
            }
         }
      }

      /* Only traversal leads to a closest-hit or miss shader. */
      const bool leaf = !count && !traverses &&
                        (stage->info.stage == MESA_SHADER_CLOSEST_HIT ||
                         stage->info.stage == MESA_SHADER_MISS);
      const unsigned first = leaf ? next_leaf : next_pc;
      *(leaf ? &next_leaf : &next_pc) += count + 1;
      _mesa_hash_table_insert(ctx->entries, stage, (void *)(uintptr_t)first);
      if (traverses)
         traversing_frame = MAX2(traversing_frame, frame);
      for (unsigned j = 0; j <= count; ++j) {
         struct hk_rt_callable_part *part =
            rzalloc(ctx, struct hk_rt_callable_part);
         *part = (struct hk_rt_callable_part){
            .nir = j ? resumes[j - 1] : entry,
            .context = ctx, .pc = first + j, .resume_base = first + 1,
            .used_hit_fields = hk_rt_stage_hit_fields(pipeline->stages[i]),
         };
         if (!hk_rt_cont_objects_local(part->nir, part->pc, objects))
            return false;
         assert(!j || hk_rt_resumes_from_frame(part->nir));
         /* Every part of a stage shares its frame. */
         part->nir->scratch_size = frame;
         util_dynarray_append(leaf ? &ctx->leaves : &ctx->parts, part);
         _mesa_hash_table_insert(compiler->callable_parts, part->nir, part);
      }

      switch (stage->info.stage) {
      case MESA_SHADER_RAYGEN:
         frames.raygen = MAX2(frames.raygen, frame);
         break;
      case MESA_SHADER_CLOSEST_HIT:
         frames.closest_hit = MAX2(frames.closest_hit, frame);
         break;
      case MESA_SHADER_MISS:
         frames.miss = MAX2(frames.miss, frame);
         break;
      default:
         frames.callable = MAX2(frames.callable, frame);
         has_callables = true;
         break;
      }
   }

   compiler->cont = ctx;
   compiler->sizes = frames;
   compiler->cont_stack_size = hk_rt_continuation_stack_size(
      &frames, compiler->max_depth, has_callables, traversing_frame,
      &compiler->cont_max_frame);
   return true;
}

/* Push a return record above the caller's frame and enter the callee frame. */
static void
hk_rt_cont_push(nir_builder *b, struct hk_rt_compiler *compiler,
                nir_def *sp, nir_def *next_sp, unsigned resume_pc,
                nir_def *payload, unsigned delta)
{
   struct hk_rt_shader_state *state = &compiler->state;
   nir_def *record = nir_iadd_imm(b, next_sp, -HK_RT_RETURN_RECORD_SIZE);

   nir_store_scratch(b, nir_vec2(b, nir_imm_int(b, resume_pc), sp), record,
                     .align_mul = 16, .write_mask = 0x3);
   if (state->primitive_addr)
      nir_store_scratch(b, nir_load_var(b, state->primitive_addr),
                        nir_iadd_imm(b, record, 8), .align_mul = 16,
                        .align_offset = 8, .write_mask = 0x1);
   nir_store_var(b, state->stack_ptr, next_sp, 0x1);
   nir_store_var(b, state->shader_call_data_offset,
                 nir_iadd_imm(b, payload, -(int32_t)delta), 0x1);
}

/* Where the arguments of a trace, up to its payload, are in the shader state. */
#define HK_RT_TRACE_RAY_ARGS (HK_RT_TRACE_ARGS - 1)

static void
hk_rt_trace_arg_vars(const struct hk_rt_shader_state *state,
                     nir_variable *vars[HK_RT_TRACE_RAY_ARGS])
{
   nir_variable *const all[HK_RT_TRACE_RAY_ARGS] = {
      state->bvh_base, state->flags, state->cull_mask, state->sbt_offset,
      state->sbt_stride, state->miss_index, state->origin, state->tmin,
      state->dir, state->tmax,
   };
   memcpy(vars, all, sizeof(all));
}

/* The bits of argument i that count. */
static uint32_t
hk_rt_trace_arg_bits(unsigned i)
{
   return i == 3 || i == 4 ? 0xF : i == 5 ? 0xFFFF : UINT32_MAX;
}

/* rt_trace_ray at the end of a part: hand the ray to the traversal state.  A
 * call that would leave the stack reservation resumes the caller instead. */
static void
hk_rt_cont_trace(nir_builder *b, struct hk_rt_compiler *compiler,
                 nir_intrinsic_instr *intr,
                 const struct hk_rt_callable_part *part)
{
   struct hk_rt_shader_state *state = &compiler->state;
   struct hk_rt_callable_context *ctx = compiler->cont;
   const unsigned resume = part->resume_base + nir_intrinsic_call_idx(intr);
   const unsigned delta = ALIGN_POT(nir_intrinsic_stack_size(intr), 16) +
                          HK_RT_RETURN_RECORD_SIZE;

   nir_def *sp = nir_load_var(b, state->stack_ptr);
   nir_def *next_sp = nir_iadd_imm(b, sp, delta);

   nir_push_if(b, nir_uge(b, nir_load_var(b, compiler->cont_stack_limit), next_sp));
   {
      hk_rt_cont_push(b, compiler, sp, next_sp, resume, intr->src[10].ssa, delta);

      /* The traversal state knows what every trace passes. */
      nir_variable *vars[HK_RT_TRACE_RAY_ARGS];
      hk_rt_trace_arg_vars(state, vars);
      for (unsigned i = 0; i < ARRAY_SIZE(vars); ++i) {
         nir_def *arg = intr->src[i].ssa;
         if (compiler->site_args.constant & BITFIELD_BIT(i))
            continue;
         if (hk_rt_trace_arg_bits(i) != UINT32_MAX)
            arg = nir_iand_imm(b, arg, hk_rt_trace_arg_bits(i));
         nir_store_var(b, vars[i], arg, BITFIELD_MASK(arg->num_components));
      }
      nir_store_var(b, ctx->pc, nir_imm_int(b, HK_RT_CONT_PC_TRAVERSE), 0x1);
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, ctx->pc, nir_imm_int(b, resume), 0x1);
   }
   nir_pop_if(b, NULL);
   nir_store_var(b, ctx->called, nir_imm_true(b), 0x1);
}

/* rt_execute_callable at the end of a part. */
static void
hk_rt_cont_execute_callable(nir_builder *b, struct hk_rt_compiler *compiler,
                            nir_intrinsic_instr *intr,
                            const struct hk_rt_callable_part *part)
{
   struct hk_rt_shader_state *state = &compiler->state;
   struct hk_rt_callable_context *ctx = compiler->cont;
   const unsigned resume = part->resume_base + nir_intrinsic_call_idx(intr);
   const unsigned delta = ALIGN_POT(nir_intrinsic_stack_size(intr), 16) +
                          HK_RT_RETURN_RECORD_SIZE;

   struct hk_sbt_entry entry =
      hk_load_sbt_entry(b, intr->src[0].ssa, HK_RT_CMD_CALLABLE_ADDRESS);
   nir_def *target = hk_rt_entry_pc(b, compiler, compiler->cont, entry.value,
                                    MESA_SHADER_CALLABLE);
   nir_def *sp = nir_load_var(b, state->stack_ptr);
   nir_def *next_sp = nir_iadd_imm(b, sp, delta);

   nir_push_if(b, nir_iand(b, nir_ine_imm(b, target, HK_RT_CONT_PC_DONE),
                           nir_uge(b, nir_load_var(b, compiler->cont_stack_limit),
                                   next_sp)));
   {
      hk_rt_cont_push(b, compiler, sp, next_sp, resume, intr->src[1].ssa, delta);
      nir_store_var(b, state->shader_record_ptr, entry.shader_record_ptr, 0x1);
      nir_store_var(b, ctx->pc, target, 0x1);
   }
   nir_push_else(b, NULL);
   {
      nir_store_var(b, ctx->pc, nir_imm_int(b, resume), 0x1);
   }
   nir_pop_if(b, NULL);
   nir_store_var(b, ctx->called, nir_imm_true(b), 0x1);
}

struct hk_rt_run_leaf {
   struct hk_rt_compiler *compiler;
   struct hk_rt_callable_part *const *parts;
   /* The hit to load what the leaf reads of, if any. */
   const struct hk_rt_committed_hit *hit;
};

static void
hk_rt_emit_leaf(nir_builder *b, uint32_t target, void *data)
{
   const struct hk_rt_run_leaf *run = data;
   const struct hk_rt_callable_part *part = run->parts[target];
   if (run->hit) {
      hk_rt_native_load_committed(
         b, run->compiler, run->hit,
         part->used_hit_fields & ~run->hit->preloaded_fields);
   }
   hk_call_ray_tracing_stage(b, run->compiler, part->nir, false);
}

/*
 * Run the closest-hit or miss shader that `entry` names.  A leaf runs right
 * here; any other shader is the scheduler's next state.  After a leaf, or
 * without a shader, `called` stays false and the scheduler returns to the
 * caller.
 */
static void
hk_rt_cont_enter(nir_builder *b, struct hk_rt_compiler *compiler,
                 struct hk_sbt_entry entry, mesa_shader_stage stage,
                 const struct hk_rt_committed_hit *hit)
{
   struct hk_rt_shader_state *state = &compiler->state;
   struct hk_rt_callable_context *ctx = compiler->cont;

   struct util_dynarray leaves;
   util_dynarray_init(&leaves, NULL);
   util_dynarray_foreach(&ctx->leaves, struct hk_rt_callable_part *, part) {
      if ((*part)->nir->info.stage == stage)
         util_dynarray_append(&leaves, *part);
   }
   const unsigned leaf_count =
      util_dynarray_num_elements(&leaves, struct hk_rt_callable_part *);

   bool others = false;
   uint32_t other_fields = 0;
   util_dynarray_foreach(&ctx->parts, struct hk_rt_callable_part *, part) {
      if ((*part)->nir->info.stage == stage) {
         others = true;
         other_fields |= (*part)->used_hit_fields;
      }
   }

   nir_def *target = hk_rt_entry_pc(b, compiler, ctx, entry.value, stage);
   nir_push_if(b, nir_ine_imm(b, target, HK_RT_CONT_PC_DONE));
   {
      nir_store_var(b, state->shader_record_ptr, entry.shader_record_ptr, 0x1);

      struct hk_rt_committed_hit hoisted_hit;
      const struct hk_rt_committed_hit *active_hit = hit;
      if (hit && (leaf_count + (others ? 1u : 0u)) > 1u) {
         struct hk_rt_callable_part *const *parts = util_dynarray_begin(&leaves);
         uint32_t common_fields =
            others ? other_fields : parts[0]->used_hit_fields;
         for (unsigned i = 0; i < leaf_count; ++i)
            common_fields &= parts[i]->used_hit_fields;
         common_fields &= ~hit->preloaded_fields;
         if (common_fields) {
            hoisted_hit = *hit;
            hk_rt_native_load_committed(b, compiler, &hoisted_hit,
                                        common_fields);
            hoisted_hit.preloaded_fields |= common_fields;
            active_hit = &hoisted_hit;
         }
      }

      /* The target need not be a leaf, and the leaves of a stage need not have
       * consecutive numbers: compare every leaf's. */
      if (leaf_count && others)
         nir_push_if(b, nir_uge_imm(b, target, HK_RT_CONT_PC_FIRST_LEAF));
      if (leaf_count) {
         struct hk_rt_callable_part *const *parts = util_dynarray_begin(&leaves);
         struct hk_rt_handle_range pcs[leaf_count];
         for (unsigned i = 0; i < leaf_count; ++i)
            pcs[i] = (struct hk_rt_handle_range){parts[i]->pc, parts[i]->pc, i};
         hk_rt_emit_switch(b, target, pcs, leaf_count,
                           others ? HK_RT_CONT_PC_FIRST_LEAF
                                  : HK_RT_CONT_PC_DONE + 1,
                           UINT32_MAX, hk_rt_emit_leaf,
                           &(struct hk_rt_run_leaf){compiler, parts, active_hit});
      }
      if (leaf_count && others)
         nir_push_else(b, NULL);
      if (others) {
         if (active_hit) {
            hk_rt_native_load_committed(
               b, compiler, active_hit,
               other_fields & ~active_hit->preloaded_fields);
         }
         nir_store_var(b, ctx->pc, target, 0x1);
         nir_store_var(b, ctx->called, nir_imm_true(b), 0x1);
      }
      if (leaf_count && others)
         nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
   util_dynarray_fini(&leaves);
}

/*
 * The scheduler's traversal state, reached through the trace_ray marker
 * hk_rt_cont_build() leaves in it: traverse the ray the calling part stored,
 * then enter the closest-hit or miss shader the SBT names.
 */
static void
hk_rt_cont_traverse(nir_builder *b, struct hk_rt_compiler *compiler,
                    nir_intrinsic_instr *intr)
{
   struct hk_rt_shader_state *state = &compiler->state;
   nir_def *flags =
      hk_rt_site_flags(b, &compiler->site_args, intr->src[1].ssa);
   nir_def *miss_index = intr->src[5].ssa;

   hk_rt_emit_traversal(b, compiler, intr->src[0].ssa, flags, intr->src[2].ssa,
                        intr->src[3].ssa, intr->src[4].ssa, miss_index,
                        intr->src[6].ssa, intr->src[7].ssa, intr->src[8].ssa,
                        intr->src[9].ssa);

   /* A native trace has entered the closest-hit shader already. */
   nir_push_if(b, nir_load_var(b, state->traversal.hit));
   if (!compiler->native_agx && compiler->has_chit) {
      nir_def *skip_chit =
         nir_test_mask(b, flags, SpvRayFlagsSkipClosestHitShaderKHRMask);
      nir_push_if(b, nir_inot(b, skip_chit));
      hk_rt_cont_enter(b, compiler,
                       hk_load_hit_sbt_entry(b, compiler,
                                             nir_load_var(b, state->sbt_index)),
                       MESA_SHADER_CLOSEST_HIT, NULL);
      nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   if (compiler->has_miss) {
      hk_rt_cont_enter(b, compiler,
                       hk_load_miss_sbt_entry(b, compiler, miss_index),
                       MESA_SHADER_MISS, NULL);
   }
   nir_pop_if(b, NULL);
}

/*
 * Emit the scheduler loop at the megakernel's entry:
 *
 *    loop {
 *       loop { if (!called) pop(); if (pc is no part) break; part[pc](); }
 *       if (pc == done) break;
 *       trace();
 *    }
 *
 * An invocation with a ray to cast waits at the end of the inner loop until
 * every other one in the subgroup has a ray too or is done.  So a subgroup
 * traverses only as often as the invocation that casts the most rays, even if
 * some rays run a hit shader that casts more and others miss.
 *
 * Scratch accesses here are frame-relative: hk_lower_ray_tracing_instr() biases
 * them by the stack pointer like every stage's.
 */
static void
hk_rt_cont_build(nir_builder *b, struct hk_rt_compiler *compiler,
                 const struct hk_ray_tracing_group *raygen_group,
                 struct hk_sbt_entry raygen_entry)
{
   struct hk_rt_shader_state *state = &compiler->state;
   struct hk_rt_callable_context *ctx = compiler->cont;

   ctx->pc = nir_variable_create(b->shader, nir_var_shader_temp,
                                 glsl_uint_type(), "rt.pc");
   ctx->called = nir_variable_create(b->shader, nir_var_shader_temp,
                                     glsl_bool_type(), "rt.called");
   compiler->cont_stack_limit = nir_variable_create(
      b->shader, nir_var_shader_temp, glsl_uint_type(), "rt.stack_limit");

   /* Raygen's return record: popping it ends the invocation. */
   nir_store_scratch(b, nir_imm_zero(b, 4, 32), nir_imm_int(b, 0),
                     .align_mul = 16, .write_mask = 0xf);
   nir_def *base = nir_load_var(b, state->stack_ptr);
   nir_store_var(b, state->stack_ptr,
                 nir_iadd_imm(b, base, HK_RT_RETURN_RECORD_SIZE), 0x1);
   nir_store_var(b, state->shader_call_data_offset, nir_imm_int(b, 0), 0x1);
   nir_store_var(b, compiler->cont_stack_limit,
                 nir_iadd_imm(b, base, compiler->cont_stack_size -
                                          compiler->cont_max_frame), 0x1);

   nir_def *pc;
   if (raygen_group) {
      nir_shader *stage = compiler->pipeline->stages[raygen_group->recursive_index]->nir;
      struct hash_entry *entry = _mesa_hash_table_search(ctx->entries, stage);
      assert(entry);
      pc = nir_bcsel(b, nir_ieq_imm(b, raygen_entry.value,
                                    raygen_group->handle.index),
                     nir_imm_int(b, (uintptr_t)entry->data),
                     nir_imm_int(b, HK_RT_CONT_PC_DONE));
   } else {
      pc = hk_rt_entry_pc(b, compiler, ctx, raygen_entry.value,
                          MESA_SHADER_RAYGEN);
   }
   nir_store_var(b, ctx->pc, pc, 0x1);

   nir_store_var(b, ctx->called, nir_imm_true(b), 0x1);

   /* Without a trace site the ray state is never written: emit no traversal on
    * undefined values. */
   if (compiler->cont_traces)
      nir_push_loop(b);
   nir_push_loop(b);
   {
      /* The part returned, or the trace had no shader to run. */
      nir_push_if(b, nir_inot(b, nir_load_var(b, ctx->called)));
      {
         nir_def *record = nir_load_scratch(
            b, 2, 32, nir_imm_int(b, -HK_RT_RETURN_RECORD_SIZE), .align_mul = 16);
         nir_def *primitive = state->primitive_addr ? nir_load_scratch(
            b, 1, 64, nir_imm_int(b, -HK_RT_RETURN_RECORD_SIZE + 8),
            .align_mul = 16, .align_offset = 8) : NULL;
         nir_store_var(b, ctx->pc, nir_channel(b, record, 0), 0x1);
         nir_store_var(b, state->stack_ptr, nir_channel(b, record, 1), 0x1);
         if (primitive)
            nir_store_var(b, state->primitive_addr, primitive, 0x1);
      }
      nir_pop_if(b, NULL);

      nir_def *cur = nir_load_var(b, ctx->pc);
      nir_break_if(b, nir_ult_imm(b, cur, HK_RT_CONT_PC_FIRST_PART));
      nir_store_var(b, ctx->called, nir_imm_false(b), 0x1);
      hk_rt_run_part(b, compiler, ctx, cur);
   }
   nir_pop_loop(b, NULL);

   if (compiler->cont_traces) {
      nir_break_if(b, nir_ieq_imm(b, nir_load_var(b, ctx->pc),
                                  HK_RT_CONT_PC_DONE));
      nir_store_var(b, ctx->called, nir_imm_false(b), 0x1);
      const struct hk_rt_site_args *args = &compiler->site_args;
      nir_variable *vars[HK_RT_TRACE_RAY_ARGS];
      nir_def *src[HK_RT_TRACE_RAY_ARGS];
      hk_rt_trace_arg_vars(state, vars);
      for (unsigned i = 0; i < ARRAY_SIZE(src); ++i) {
         src[i] = args->constant & BITFIELD_BIT(i)
                     ? nir_imm_int(b, args->values[i] & hk_rt_trace_arg_bits(i))
                     : nir_load_var(b, vars[i]);
      }
      nir_trace_ray(b, src[0], src[1], src[2], src[3], src[4], src[5], src[6],
                    src[7], src[8], src[9], nir_imm_int(b, 0));
      nir_pop_loop(b, NULL);
   }
}

/* ------------------------------------------------------------------------ */
/* One trace site for all of raygen                                          */
/* ------------------------------------------------------------------------ */

/* Inlining copies every hit and miss shader to every trace site.  Share one
 * site if that avoids at least this many NIR instructions, and at least a third
 * of what the sites would hold otherwise. */
#define HK_RT_SHARED_SITE_MIN_SAVING (32 * 1024)

static uint64_t
hk_rt_stage_instrs(const nir_shader *nir)
{
   uint64_t count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl)
         count += exec_list_length(&block->instr_list);
   }
   return count;
}

static bool
hk_rt_shared_site_pays(uint64_t inlined, uint64_t shared)
{
   return inlined >= shared + HK_RT_SHARED_SITE_MIN_SAVING &&
          shared * 3 <= inlined * 2;
}

/* Whether anything but a plain traceRayEXT leaves this stage. */
static bool
hk_rt_stage_calls_out(nir_shader *nir, bool raygen)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_trace_ray:
            if (raygen)
               break;
            return true;
         case nir_intrinsic_rt_trace_ray:
         case nir_intrinsic_execute_callable:
         case nir_intrinsic_rt_execute_callable:
         case nir_intrinsic_hit_object_trace_ray:
         case nir_intrinsic_hit_object_execute_shader:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}

/*
 * How many traces can be active at once, at most the declared maximum.
 * Applications declare what the device supports, or what another pipeline of
 * theirs needs.  But without a trace in a hit or miss shader there is no
 * recursion, and a ray from a closest-hit shader that skips closest-hit shaders
 * can only run a miss shader.  Callable shaders cannot trace.
 */
static uint32_t
hk_rt_reachable_depth(const struct hk_ray_tracing_pipeline *pipeline,
                      uint32_t declared)
{
   uint32_t depth = 1;

   for (uint32_t i = 0; i < pipeline->stage_count; ++i) {
      nir_shader *stage = pipeline->stages[i]->nir;
      const bool miss = stage->info.stage == MESA_SHADER_MISS;
      if (!miss && stage->info.stage != MESA_SHADER_CLOSEST_HIT)
         continue;

      nir_foreach_block(block, nir_shader_get_entrypoint(stage)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_trace_ray: {
               const struct hk_m5_rt_flag_bits bits =
                  hk_m5_rt_analyze_flags(nir_get_scalar(intr->src[1].ssa, 0));
               if (miss || !(bits.ones & SpvRayFlagsSkipClosestHitShaderKHRMask))
                  return declared;
               depth = 2;
               break;
            }
            case nir_intrinsic_hit_object_trace_ray:
               if (miss)
                  return declared;
               depth = 2;
               break;
            case nir_intrinsic_hit_object_execute_shader:
               return declared;
            default:
               break;
            }
         }
      }
   }
   return MIN2(depth, declared);
}

/* Collect what all trace sites agree on, and how many NIR instructions their
 * inlined callees would take.  False if a payload has no fixed place. */
static bool
hk_rt_scan_trace_sites(nir_shader *raygen, uint64_t ahit_instrs,
                       uint64_t recursive_instrs, struct hk_rt_site_args *args,
                       uint32_t *min_payload, uint64_t *inlined)
{
   bool first = true;
   *inlined = 0;
   *min_payload = UINT32_MAX;

   nir_foreach_block(block, nir_shader_get_entrypoint(raygen)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_trace_ray)
            continue;
         if (!nir_src_is_const(intr->src[10]) || nir_src_as_uint(intr->src[10]) & 3)
            return false;
         *min_payload = MIN2(*min_payload, nir_src_as_uint(intr->src[10]));

         const struct hk_m5_rt_flag_bits bits =
            hk_rt_merge_trace_site(args, intr, first);
         first = false;

         const bool no_ahit =
            (bits.zeros & SpvRayFlagsNoOpaqueKHRMask) &&
            (bits.ones & (SpvRayFlagsOpaqueKHRMask |
                          SpvRayFlagsCullNoOpaqueKHRMask));
         *inlined += no_ahit ? 0 : ahit_instrs;
         *inlined += bits.ones & SpvRayFlagsSkipClosestHitShaderKHRMask
                        ? 0 : recursive_instrs;
      }
   }
   return !first;
}

/*
 * A raygen with several trace sites inlines every hit and miss shader at each
 * of them.  If those shaders are most of the kernel, split raygen at its traces
 * instead and run the parts from a loop around a single trace site:
 *
 *    loop { part[pc](); if (!called) break; trace(); }
 *
 * Unlike continuations, which allow any stage to trace, this needs no stack:
 * raygen and its callees keep their frames, so scratch offsets stay constant
 * and the payload and hit attributes still end up in registers.
 */
static bool
hk_rt_share_trace_sites(struct hk_rt_compiler *compiler, void *mem_ctx,
                        const struct hk_ray_tracing_group *raygen_group)
{
   struct hk_ray_tracing_pipeline *pipeline = compiler->pipeline;
   nir_shader *raygen = pipeline->stages[raygen_group->recursive_index]->nir;

   if (!compiler->native_agx || hk_rt_stage_calls_out(raygen, true))
      return false;

   uint64_t instrs[2] = {0};
   struct hk_rt_stack_sizes frames = {.closest_hit = HK_RAY_HIT_ATTRIBS_SIZE};
   struct set *seen = _mesa_pointer_set_create(NULL);
   bool calls_out = false;
   for (uint32_t i = 0; i < pipeline->group_count; ++i) {
      const struct hk_ray_tracing_group *g = &pipeline->groups[i];
      const uint32_t indices[] = {g->recursive_index, g->ahit_index,
                                  g->isec_index};
      for (unsigned j = 0; j < ARRAY_SIZE(indices); ++j) {
         if (indices[j] == VK_SHADER_UNUSED_KHR)
            continue;
         nir_shader *stage = pipeline->stages[indices[j]]->nir;
         uint32_t *frame;
         switch (stage->info.stage) {
         case MESA_SHADER_CLOSEST_HIT:  frame = &frames.closest_hit; break;
         case MESA_SHADER_MISS:         frame = &frames.miss; break;
         case MESA_SHADER_ANY_HIT:      frame = &frames.any_hit; break;
         case MESA_SHADER_INTERSECTION: frame = &frames.intersection; break;
         default: continue;
         }
         if (_mesa_set_search(seen, stage))
            continue;
         _mesa_set_add(seen, stage);
         *frame = MAX2(*frame, stage->scratch_size);
         instrs[j > 0] += hk_rt_stage_instrs(stage);
         calls_out |= hk_rt_stage_calls_out(stage, false);
      }
   }
   _mesa_set_destroy(seen, NULL);
   if (calls_out)
      return false;

   uint32_t min_payload;
   uint64_t inlined;
   struct hk_rt_site_args args = {0};
   if (!hk_rt_scan_trace_sites(raygen, instrs[1], instrs[0], &args,
                               &min_payload, &inlined))
      return false;
   const uint64_t shared = instrs[0] + instrs[1];
   if (!hk_rt_shared_site_pays(inlined, shared))
      return false;

   struct hk_rt_callable_context *ctx =
      rzalloc(mem_ctx, struct hk_rt_callable_context);
   util_dynarray_init(&ctx->parts, ctx);
   struct hash_table *objects =
      _mesa_hash_table_create(ctx, _mesa_hash_string, _mesa_key_string_equal);

   nir_shader *entry = nir_shader_clone(ctx, raygen);
   NIR_PASS(_, entry, nir_shader_intrinsics_pass, hk_rt_cont_hoist_builtin,
            nir_metadata_control_flow, &compiler->native_agx);
   unsigned object = 0;
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(entry)) {
      if (var->data.ray_query || var->data.hit_object)
         var->name = ralloc_asprintf(entry, "hk.site.object%u", object++);
   }

   const nir_lower_shader_calls_options options = {
      .address_format = nir_address_format_32bit_offset,
      .stack_alignment = 16,
      .localized_loads = true,
   };
   nir_shader **resumes = NULL;
   uint32_t count = 0;
   nir_lower_shader_calls(entry, &options, &resumes, &count, ctx);

   /* Each part repeats all of raygen that may run after its trace. With traces
    * in a loop, that can be more code than the callees save. If inlining is
    * too long anyway, the choice is between these parts and continuations,
    * which have the same parts and need a stack in memory. */
   uint64_t parts = hk_rt_stage_instrs(entry);
   for (unsigned j = 0; j < count; ++j)
      parts += hk_rt_stage_instrs(resumes[j]);
   if (!(args.constant & BITFIELD_BIT(10))) {
      /* Around each trace, hk_rt_shared_site_copy_payload() copies the locals
       * from the payload on, one word at a time with four instructions. */
      parts += (uint64_t)count * 2 *
               (raygen->scratch_size - MIN2(min_payload, raygen->scratch_size));
   }
   inlined += hk_rt_stage_instrs(raygen);
   if (inlined <= HK_RT_MAX_INLINED_INSTRS &&
       !hk_rt_shared_site_pays(inlined, parts + shared)) {
      ralloc_free(ctx);
      return false;
   }

   util_dynarray_init(&compiler->site_payloads, ctx);
   if (!util_dynarray_resize_zero(&compiler->site_payloads, uint32_t, count))
      return false;
   for (unsigned j = 0; j <= count; ++j) {
      nir_foreach_block(block, nir_shader_get_entrypoint(j ? resumes[j - 1] : entry)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_rt_trace_ray)
               continue;
            if (!nir_src_is_const(intr->src[10]))
               return false;
            *util_dynarray_element(&compiler->site_payloads, uint32_t,
                                   nir_intrinsic_call_idx(intr)) =
               nir_src_as_uint(intr->src[10]);
         }
      }
   }

   uint32_t frame = 0;
   for (unsigned j = 0; j <= count; ++j)
      frame = MAX2(frame, hk_rt_cont_part_frame(j ? resumes[j - 1] : entry));
   for (unsigned j = 0; j <= count; ++j) {
      struct hk_rt_callable_part *part = rzalloc(ctx, struct hk_rt_callable_part);
      *part = (struct hk_rt_callable_part){
         .nir = j ? resumes[j - 1] : entry,
         .context = ctx, .pc = j, .resume_base = 1,
      };
      if (!hk_rt_cont_objects_local(part->nir, part->pc, objects))
         return false;
      part->nir->scratch_size = frame;
      util_dynarray_append(&ctx->parts, part);
      _mesa_hash_table_insert(compiler->callable_parts, part->nir, part);
   }

   /* An intersection shader and the any-hit shader it calls run together; the
    * committed hit or miss shader takes their place. */
   const uint32_t leaf = ALIGN_POT(
      MAX3(ALIGN_POT(frames.intersection, 16) + frames.any_hit,
           frames.closest_hit, frames.miss), 16);
   compiler->callee_base = ALIGN_POT(frame, 16);
   compiler->raygen_locals = ALIGN_POT(raygen->scratch_size, 4);
   uint32_t window = 0;
   if (args.constant & BITFIELD_BIT(10)) {
      /* All payloads are in one place: use them there. */
      compiler->payload_window = min_payload - compiler->callee_base;
   } else {
      compiler->payload_window = leaf;
      window = ALIGN_POT(compiler->raygen_locals -
                         MIN2(min_payload, compiler->raygen_locals), 16);
   }
   compiler->shared_stack_size = compiler->callee_base + leaf + window;
   compiler->site_args = args;
   compiler->cont = ctx;
   return true;
}

/* Copy the locals from the payload on between raygen's frame and the window
 * that callees see.  What else moves along is unchanged. */
static void
hk_rt_shared_site_copy_payload(nir_builder *b, struct hk_rt_compiler *compiler,
                               uint32_t payload, bool to_window)
{
   if (compiler->site_args.constant & BITFIELD_BIT(10))
      return;

   nir_def *callee = nir_load_var(b, compiler->state.stack_ptr);
   for (uint32_t off = payload; off < compiler->raygen_locals; off += 4) {
      nir_def *own = nir_iadd_imm(b, callee,
                                  (int32_t)(off - compiler->callee_base));
      nir_def *window = nir_iadd_imm(
         b, callee, compiler->payload_window + off - payload);
      nir_store_scratch(
         b, nir_load_scratch(b, 1, 32, to_window ? own : window, .align_mul = 4),
         to_window ? window : own, .align_mul = 4, .write_mask = 0x1);
   }
}

/* rt_trace_ray at the end of a raygen part. */
static void
hk_rt_shared_site_call(nir_builder *b, struct hk_rt_compiler *compiler,
                       nir_intrinsic_instr *intr,
                       const struct hk_rt_callable_part *part)
{
   struct hk_rt_callable_context *ctx = compiler->cont;
   const struct hk_rt_site_args *args = &compiler->site_args;

   hk_rt_shared_site_copy_payload(b, compiler, nir_src_as_uint(intr->src[10]),
                                  true);
   for (unsigned i = 0; i < 10; ++i) {
      if (!(args->constant & BITFIELD_BIT(i)))
         nir_store_var(b, args->vars[i], intr->src[i].ssa,
                       BITFIELD_MASK(intr->src[i].ssa->num_components));
   }
   nir_store_var(b, ctx->pc,
      nir_imm_int(b, part->resume_base + nir_intrinsic_call_idx(intr)), 0x1);
   nir_store_var(b, ctx->called, nir_imm_true(b), 0x1);
}

/* The only trace site, reached through the trace_ray that
 * hk_rt_shared_site_build() leaves in the loop. */
static void
hk_rt_shared_site_trace(nir_builder *b, struct hk_rt_compiler *compiler,
                        nir_intrinsic_instr *intr)
{
   struct hk_rt_shader_state *state = &compiler->state;
   const struct hk_rt_site_args *args = &compiler->site_args;

   nir_def *flags = hk_rt_site_flags(b, args, intr->src[1].ssa);
   nir_def *miss_index = nir_iand_imm(b, intr->src[5].ssa, 0xFFFF);

   nir_store_var(b, state->shader_call_data_offset,
                 nir_imm_int(b, compiler->payload_window), 0x1);
   compiler->sizes.closest_hit =
      MAX2(compiler->sizes.closest_hit, HK_RAY_HIT_ATTRIBS_SIZE);

   hk_rt_emit_traversal(b, compiler, intr->src[0].ssa, flags, intr->src[2].ssa,
                        nir_iand_imm(b, intr->src[3].ssa, 0xF),
                        nir_iand_imm(b, intr->src[4].ssa, 0xF), miss_index,
                        intr->src[6].ssa, intr->src[7].ssa, intr->src[8].ssa,
                        intr->src[9].ssa);
   nir_push_if(b, nir_inot(b, nir_load_var(b, state->traversal.hit)));
   hk_rt_dispatch_miss(b, compiler, miss_index);
   nir_pop_if(b, NULL);
}

/* Raygen continues after its trace `call`. */
static void
hk_rt_shared_site_resume(nir_builder *b, struct hk_rt_compiler *compiler,
                         unsigned call)
{
   assert(call < util_dynarray_num_elements(&compiler->site_payloads, uint32_t));
   hk_rt_shared_site_copy_payload(
      b, compiler,
      *util_dynarray_element(&compiler->site_payloads, uint32_t, call), false);
}

static void
hk_rt_shared_site_build(nir_builder *b, struct hk_rt_compiler *compiler,
                        const struct hk_ray_tracing_group *raygen_group,
                        struct hk_sbt_entry raygen_entry)
{
   static const struct { const char *name; uint8_t components, bits; } arg[] = {
      {"rt.site.as", 1, 64}, {"rt.site.flags", 1, 32}, {"rt.site.mask", 1, 32},
      {"rt.site.sbt_offset", 1, 32}, {"rt.site.sbt_stride", 1, 32},
      {"rt.site.miss", 1, 32}, {"rt.site.origin", 3, 32},
      {"rt.site.tmin", 1, 32}, {"rt.site.dir", 3, 32}, {"rt.site.tmax", 1, 32},
   };
   struct hk_rt_shader_state *state = &compiler->state;
   struct hk_rt_callable_context *ctx = compiler->cont;
   struct hk_rt_site_args *args = &compiler->site_args;

   for (unsigned i = 0; i < ARRAY_SIZE(arg); ++i) {
      args->vars[i] = nir_variable_create(
         b->shader, nir_var_shader_temp,
         glsl_vector_type(arg[i].bits == 64 ? GLSL_TYPE_UINT64 : GLSL_TYPE_UINT,
                          arg[i].components), arg[i].name);
   }
   ctx->pc = nir_variable_create(b->shader, nir_var_shader_temp,
                                 glsl_uint_type(), "rt.pc");
   ctx->called = nir_variable_create(b->shader, nir_var_shader_temp,
                                     glsl_bool_type(), "rt.called");

   nir_store_var(b, state->stack_ptr,
                 nir_iadd_imm(b, nir_load_var(b, state->stack_ptr),
                              compiler->callee_base), 0x1);
   nir_store_var(b, ctx->pc, nir_imm_int(b, 0), 0x1);

   nir_push_if(b, nir_ieq_imm(b, raygen_entry.value,
                              raygen_group->handle.index));
   nir_push_loop(b);
   {
      nir_store_var(b, ctx->called, nir_imm_false(b), 0x1);
      nir_store_var(b, state->shader_record_ptr,
                    raygen_entry.shader_record_ptr, 0x1);
      hk_rt_run_part(b, compiler, ctx, nir_load_var(b, ctx->pc));
      nir_break_if(b, nir_inot(b, nir_load_var(b, ctx->called)));

      nir_def *src[10];
      for (unsigned i = 0; i < ARRAY_SIZE(src); ++i) {
         src[i] = args->constant & BITFIELD_BIT(i)
                     ? nir_imm_int(b, args->values[i])
                     : nir_load_var(b, args->vars[i]);
      }
      nir_trace_ray(b, src[0], src[1], src[2], src[3], src[4], src[5], src[6],
                    src[7], src[8], src[9], nir_imm_int(b, 0));
   }
   nir_pop_loop(b, NULL);
   nir_pop_if(b, NULL);
}

/* The scratch frame of the stage being lowered. */
static nir_def *
hk_rt_frame(nir_builder *b, struct hk_rt_compiler *compiler)
{
   nir_def *frame = nir_load_var(b, compiler->state.stack_ptr);
   if (compiler->shared_site &&
       _mesa_hash_table_search(compiler->callable_functions, b->impl->function))
      frame = nir_iadd_imm(b, frame, -(int32_t)compiler->callee_base);
   return frame;
}

static bool
hk_lower_ray_tracing_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct hk_rt_compiler *compiler = data;
   struct hk_rt_shader_state *state = &compiler->state;

   if (instr->type == nir_instr_type_jump) {
      nir_jump_instr *jump = nir_instr_as_jump(instr);
      if (jump->type == nir_jump_halt) {
         /* An inlined stage's terminateInvocation must end the stage, not the
          * megakernel: the caller still has state to restore. */
         jump->type = nir_jump_return;
         return true;
      }
      return false;
   } else if (instr->type != nir_instr_type_intrinsic) {
      return false;
   }

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   nir_def *def = NULL;

   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   /* Ray tracing instructions */
   case nir_intrinsic_execute_callable:
      assert(!compiler->continuation);
      hk_execute_callable(b, compiler, intr);
      break;
   case nir_intrinsic_rt_execute_callable: {
      struct hash_entry *entry = _mesa_hash_table_search(
         compiler->callable_functions, b->impl->function);
      assert(entry);
      struct hk_rt_callable_part *part = entry->data;
      if (compiler->continuation) {
         hk_rt_cont_execute_callable(b, compiler, intr, part);
         break;
      }
      hk_callable_push(b, compiler, part->context,
         intr->src[0].ssa, intr->src[1].ssa, nir_intrinsic_stack_size(intr),
         part->resume_base + nir_intrinsic_call_idx(intr));
      break;
   }
   case nir_intrinsic_rt_trace_ray: {
      struct hash_entry *entry = _mesa_hash_table_search(
         compiler->callable_functions, b->impl->function);
      assert(entry);
      struct hk_rt_callable_part *part = entry->data;
      if (compiler->continuation) {
         hk_rt_cont_trace(b, compiler, intr, part);
         break;
      } else if (compiler->shared_site) {
         hk_rt_shared_site_call(b, compiler, intr, part);
         break;
      }
      hk_trace_ray(b, compiler, intr);
      nir_store_var(b, part->context->pc,
         nir_imm_int(b, part->resume_base + nir_intrinsic_call_idx(intr)), 1);
      nir_store_var(b, part->context->called, nir_imm_true(b), 1);
      break;
   }
   case nir_intrinsic_rt_resume:
      if (compiler->shared_site)
         hk_rt_shared_site_resume(b, compiler, nir_intrinsic_call_idx(intr));
      break;
   case nir_intrinsic_trace_ray:
      /* In continuation mode, only the scheduler's traversal marker. */
      if (compiler->continuation)
         hk_rt_cont_traverse(b, compiler, intr);
      else if (compiler->shared_site)
         hk_rt_shared_site_trace(b, compiler, intr);
      else
         hk_trace_ray(b, compiler, intr);
      break;
   case nir_intrinsic_hit_object_trace_ray:
      hk_hit_object_trace(b, compiler, intr);
      break;
   case nir_intrinsic_hit_object_execute_shader:
      hk_hit_object_execute(b, compiler, intr);
      break;
   case nir_intrinsic_hit_object_record_miss:
      hk_hit_object_record_miss(b, compiler, intr);
      break;
   case nir_intrinsic_hit_object_record_empty:
      hk_hobj_clear(b, compiler, nir_src_as_deref(intr->src[0]), HK_HOBJ_EMPTY);
      break;
   case nir_intrinsic_hit_object_record_from_query:
      hk_hit_object_record_from_query(b, compiler, intr);
      break;
   case nir_intrinsic_hit_object_set_sbt_record_index:
      hk_hobj_store(b, nir_src_as_deref(intr->src[0]), HK_HOBJ_SBT_INDEX,
                    intr->src[1].ssa);
      break;
   case nir_intrinsic_hit_object_load:
      def = hk_hit_object_load(b, compiler, intr);
      break;
   case nir_intrinsic_hit_object_load_attributes: {
      nir_deref_instr *hobj = nir_src_as_deref(intr->src[0]);
      nir_def *words[HK_HOBJ_ATTRIBUTE_WORDS];
      for (unsigned i = 0; i < intr->def.num_components; ++i)
         words[i] = nir_load_deref(b, hk_hobj_attribute(b, hobj, i));
      def = nir_vec(b, words, intr->def.num_components);
      break;
   }
   case nir_intrinsic_ignore_ray_intersection:
      nir_store_var(b, state->accept, nir_imm_false(b), 0x1);
      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;
   case nir_intrinsic_terminate_ray:
      nir_store_var(b, state->accept, nir_imm_true(b), 0x1);
      nir_store_var(b, state->terminate, nir_imm_true(b), 0x1);
      nir_push_if(b, nir_imm_true(b));
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
      break;

   /* Ray tracing system values */
   case nir_intrinsic_load_ray_launch_id: {
      if (compiler->global_stack) {
         def = nir_load_var(b, state->launch_id_var);
         break;
      }
      nir_def *launch_size_y = nir_channel(
         b, hk_load_trace_ray_command_field(b, HK_RT_CMD_WIDTH, 3, 32), 1);
      nir_def *wg = nir_load_workgroup_id(b);
      nir_def *lid = nir_load_local_invocation_index(b);
      nir_def *tile_2d = nir_ugt_imm(b, launch_size_y, 1);
      nir_def *x_2d = nir_iadd(b, nir_ishl_imm(b, nir_channel(b, wg, 0),
                                               HK_RT_TILE_2D_X_LOG2),
                               nir_iand_imm(b, lid, HK_RT_TILE_2D_X - 1));
      nir_def *y_2d = nir_iadd(b, nir_ishl_imm(b, nir_channel(b, wg, 1),
                                               HK_RT_TILE_2D_Y_LOG2),
                               nir_ushr_imm(b, lid, HK_RT_TILE_2D_X_LOG2));
      nir_def *x_1d = nir_iadd(b, nir_ishl_imm(b, nir_channel(b, wg, 0),
                                               HK_RT_WORKGROUP_SIZE_X_LOG2),
                               lid);
      nir_def *y_1d = nir_channel(b, wg, 1);
      def = nir_vec3(b, nir_bcsel(b, tile_2d, x_2d, x_1d),
                     nir_bcsel(b, tile_2d, y_2d, y_1d),
                     nir_channel(b, wg, 2));
      break;
   }
   case nir_intrinsic_load_ray_launch_size:
      def = hk_load_trace_ray_command_field(b, HK_RT_CMD_WIDTH, 3, 32);
      break;
   case nir_intrinsic_load_shader_record_ptr:
      def = nir_load_var(b, state->shader_record_ptr);
      break;
   case nir_intrinsic_load_ray_t_min:
      def = nir_load_var(b, state->tmin);
      break;
   case nir_intrinsic_load_ray_t_max:
      def = nir_load_var(b, state->tmax);
      break;
   case nir_intrinsic_load_ray_world_origin:
      def = nir_load_var(b, state->origin);
      break;
   case nir_intrinsic_load_ray_world_direction:
      def = nir_load_var(b, state->dir);
      break;
   case nir_intrinsic_load_ray_instance_custom_index: {
      if (state->instance_custom_index) {
         def = nir_load_var(b, state->instance_custom_index);
         break;
      }
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *custom_instance_and_mask = nir_load_global(
         b, 1, 32,
         nir_iadd_imm(b, instance_node_addr,
                      compiler->native_agx ? 96 :
                         offsetof(struct hk_bvh_instance_node,
                                  custom_instance_and_mask)),
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      def = nir_iand_imm(b, custom_instance_and_mask, 0xFFFFFF);
      break;
   }
   case nir_intrinsic_load_primitive_id:
      def = nir_load_var(b, state->primitive_id);
      break;
   case nir_intrinsic_load_ray_geometry_index:
      def = nir_iand_imm(b, nir_load_var(b, state->geometry_id_and_flags),
                         0xFFFFFFF);
      break;
   case nir_intrinsic_load_instance_id: {
      if (state->instance_id) {
         def = nir_load_var(b, state->instance_id);
         break;
      }
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      def = nir_load_global(
         b, 1, 32,
         nir_iadd_imm(b, instance_node_addr,
                      compiler->native_agx ? 100 :
                         offsetof(struct hk_bvh_instance_node, instance_id)),
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      break;
   }
   case nir_intrinsic_load_ray_flags:
      def = nir_load_var(b, state->flags);
      break;
   case nir_intrinsic_load_ray_hit_kind:
      def = nir_load_var(b, state->hit_kind);
      break;
   case nir_intrinsic_load_ray_world_to_object: {
      const unsigned c = nir_intrinsic_column(intr);
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      if (compiler->native_agx) {
         def = hk_rt_load_wto_column(b, instance_node_addr, c);
         break;
      }
      nir_def *wto_matrix[3];
      hk_rt_load_wto(b, compiler, instance_node_addr, wto_matrix, true);

      nir_def *vals[3];
      for (unsigned i = 0; i < 3; ++i)
         vals[i] = nir_channel(b, wto_matrix[i], c);

      def = nir_vec(b, vals, 3);
      break;
   }
   case nir_intrinsic_load_ray_object_to_world: {
      const unsigned c = nir_intrinsic_column(intr);
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      if (compiler->native_agx) {
         def = hk_rt_load_otw_column(b, instance_node_addr, c);
         break;
      }
      nir_def *rows[3];
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = nir_load_global(
            b, 4, 32,
            nir_iadd_imm(b, instance_node_addr,
                         offsetof(struct hk_bvh_instance_node, otw_matrix) +
                            r * 16));
      def = nir_vec3(b, nir_channel(b, rows[0], c), nir_channel(b, rows[1], c),
                     nir_channel(b, rows[2], c));
      break;
   }
   case nir_intrinsic_load_ray_object_origin: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      hk_rt_load_wto(b, compiler, instance_node_addr, wto_matrix, true);
      def = hk_mul_vec3_mat(b, nir_load_var(b, state->origin), wto_matrix,
                            true);
      break;
   }
   case nir_intrinsic_load_ray_object_direction: {
      nir_def *instance_node_addr = nir_load_var(b, state->instance_addr);
      nir_def *wto_matrix[3];
      hk_rt_load_wto(b, compiler, instance_node_addr, wto_matrix, false);
      def = hk_mul_vec3_mat(b, nir_load_var(b, state->dir), wto_matrix, false);
      break;
   }
   case nir_intrinsic_load_cull_mask:
      def = nir_iand_imm(b, nir_load_var(b, state->cull_mask), 0xFF);
      break;

   /* Ray tracing stack lowering: every stage's scratch access is relative to
    * its own frame. */
   case nir_intrinsic_load_scratch:
      nir_src_rewrite(&intr->src[0],
                      nir_iadd(b, hk_rt_frame(b, compiler), intr->src[0].ssa));
      return true;
   case nir_intrinsic_store_scratch:
      nir_src_rewrite(&intr->src[1],
                      nir_iadd(b, hk_rt_frame(b, compiler), intr->src[1].ssa));
      return true;

   case nir_intrinsic_load_ray_triangle_vertex_positions:
      if (state->tri_pos[0])
         def = nir_load_var(b, state->tri_pos[nir_intrinsic_column(intr)]);
      else
         def = hk_load_vertex_position(b, nir_load_var(b, state->primitive_addr),
                                       nir_intrinsic_column(intr));
      break;

   /* Internal system values.  These two intrinsics are shared with lavapipe
    * rather than duplicated: they are driver-internal markers with no encoding
    * of their own, and both are fully consumed here. */
   case nir_intrinsic_load_shader_call_data_offset_lvp:
      def = nir_load_var(b, state->shader_call_data_offset);
      break;

   default:
      return false;
   }

   if (def)
      nir_def_rewrite_uses(&intr->def, def);
   nir_instr_remove(instr);

   return true;
}

static void
hk_rt_optimize_nir(nir_shader *nir)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_undef);
   } while (progress);
}

/*
 * Remove code that a constant condition disables, often a specialization
 * constant.  Calls in such code must not count: they would decide how the
 * pipeline is compiled, and nir_lower_shader_calls() fails if it removes one
 * of the calls that it has counted.
 *
 * The condition can be several steps away from the constant, and each step only
 * folds once the code of the step before is gone.  Arrays are steps too: when
 * the last index into one becomes a constant, its elements become values.
 */
static void
hk_rt_remove_disabled_code(nir_shader *nir)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
   } while (progress);
}

/* ------------------------------------------------------------------------ */
/* Pipeline creation                                                         */
/* ------------------------------------------------------------------------ */

static void
hk_ray_tracing_pipeline_destroy(struct vk_device *vk_dev,
                                struct vk_pipeline *vk_pipeline,
                                const VkAllocationCallbacks *pAllocator)
{
   struct hk_ray_tracing_pipeline *pipeline =
      hk_pipeline_to_ray_tracing(vk_pipeline);

   if (pipeline->cache_object)
      vk_pipeline_cache_object_unref(vk_dev, pipeline->cache_object);

   if (pipeline->shader)
      hk_api_shader_destroy(vk_dev, &pipeline->shader->vk, pAllocator);

   if (pipeline->kernels) {
      for (uint32_t i = 0; i < pipeline->kernel_count; i++) {
         if (pipeline->kernels[i].shader)
            hk_api_shader_destroy(vk_dev, &pipeline->kernels[i].shader->vk,
                                  pAllocator);
      }
      free(pipeline->kernels);
   }

   if (pipeline->stages) {
      for (uint32_t i = 0; i < pipeline->stage_count; i++)
         hk_rt_stage_nir_unref(pipeline->stages[i]);
      free(pipeline->stages);
   }

   free(pipeline->groups);

   if (pipeline->layout)
      vk_pipeline_layout_unref(vk_dev, pipeline->layout);

   vk_pipeline_free(vk_dev, pAllocator, &pipeline->base);
}

static void
hk_ray_tracing_pipeline_cmd_bind(struct vk_command_buffer *vk_cmd,
                                 struct vk_pipeline *vk_pipeline)
{
   struct hk_cmd_buffer *cmd =
      container_of(vk_cmd, struct hk_cmd_buffer, vk);

   cmd->used_rt = true;
   cmd->rt.pipeline =
      vk_pipeline ? hk_pipeline_to_ray_tracing(vk_pipeline) : NULL;
}

static struct vk_shader *
hk_ray_tracing_pipeline_get_shader(struct vk_pipeline *vk_pipeline,
                                   mesa_shader_stage stage)
{
   /* The pipeline is one compute shader; there is no per-stage binary to
    * report.  Saying so is better than handing back the megakernel under a
    * stage name it is not. */
   return NULL;
}

/* All RT stages are inlined into a single compute megakernel, except on G17P
 * and M5, which compile one kernel per ray-generation group. Report each
 * executable with the API stages it implements rather than COMPUTE. A library
 * only retains stage NIR and has no executable to enumerate.
 */
static VkResult
hk_rt_pipeline_get_executable_properties(
   struct vk_device *device, struct vk_pipeline *vk_pipeline,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   struct hk_ray_tracing_pipeline *pipeline =
      hk_pipeline_to_ray_tracing(vk_pipeline);

   if (pipeline->kernel_count) {
      const uint32_t capacity = properties ? *executable_count : 0;
      *executable_count = properties ? MIN2(capacity, pipeline->kernel_count)
                                     : pipeline->kernel_count;
      for (uint32_t i = 0; properties && i < *executable_count; i++) {
         struct vk_shader *shader = &pipeline->kernels[i].shader->vk;
         uint32_t count = 1;
         VkResult result = shader->ops->get_executable_properties(
            device, shader, &count, &properties[i]);
         if (result != VK_SUCCESS)
            return result;
         assert(count == 1);
         properties[i].stages = pipeline->base.stages;
         snprintf(properties[i].name, sizeof(properties[i].name),
                  "Ray generation %u", pipeline->kernels[i].raygen_handle_index);
         snprintf(properties[i].description, sizeof(properties[i].description),
                  "Ray-tracing megakernel for ray-generation group %u",
                  pipeline->kernels[i].raygen_handle_index);
      }
      return properties && capacity < pipeline->kernel_count ? VK_INCOMPLETE
                                                             : VK_SUCCESS;
   }

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                         executable_count);

   if (pipeline->shader) {
      vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props) {
         props->stages = pipeline->base.stages;
         props->subgroupSize = 32;
         VK_COPY_STR(props->name, "Ray tracing megakernel");
         VK_COPY_STR(props->description,
                     "Ray tracing stages inlined into a compute shader");
      }
   }

   return vk_outarray_status(&out);
}

static const struct vk_shader *
hk_rt_pipeline_executable(const struct hk_ray_tracing_pipeline *pipeline,
                          uint32_t executable_index)
{
   if (pipeline->kernel_count) {
      assert(executable_index < pipeline->kernel_count);
      return &pipeline->kernels[executable_index].shader->vk;
   }

   assert(pipeline->shader && executable_index == 0);
   return &pipeline->shader->vk;
}

static VkResult
hk_rt_pipeline_get_executable_statistics(
   struct vk_device *device, struct vk_pipeline *vk_pipeline,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   const struct vk_shader *shader = hk_rt_pipeline_executable(
      hk_pipeline_to_ray_tracing(vk_pipeline), executable_index);

   return shader->ops->get_executable_statistics(
      device, shader, 0, statistic_count, statistics);
}

static VkResult
hk_rt_pipeline_get_internal_representations(
   struct vk_device *device, struct vk_pipeline *vk_pipeline,
   uint32_t executable_index, uint32_t *representation_count,
   VkPipelineExecutableInternalRepresentationKHR *representations)
{
   const struct vk_shader *shader = hk_rt_pipeline_executable(
      hk_pipeline_to_ray_tracing(vk_pipeline), executable_index);

   return shader->ops->get_executable_internal_representations(
      device, shader, 0, representation_count, representations);
}

const struct vk_pipeline_ops hk_ray_tracing_pipeline_ops = {
   .get_executable_properties = hk_rt_pipeline_get_executable_properties,
   .get_executable_statistics = hk_rt_pipeline_get_executable_statistics,
   .get_internal_representations = hk_rt_pipeline_get_internal_representations,
   .destroy = hk_ray_tracing_pipeline_destroy,
   .cmd_bind = hk_ray_tracing_pipeline_cmd_bind,
   .get_shader = hk_ray_tracing_pipeline_get_shader,
};

static VkResult
hk_rt_stage_to_nir(struct hk_device *dev,
                   VkPipelineCreateFlags2KHR pipeline_flags, const void *pNext,
                   const VkPipelineShaderStageCreateInfo *stage_info,
                   nir_shader **nir_out)
{
   if (pipeline_flags &
       VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)
      return VK_PIPELINE_COMPILE_REQUIRED;

   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct vk_pipeline_robustness_state rstate;

   vk_pipeline_robustness_state_fill(&dev->vk.robustness_state, &rstate, pNext,
                                     stage_info->pNext);

   const mesa_shader_stage stage =
      vk_to_mesa_shader_stage(stage_info->stage);
   const struct spirv_to_nir_options spirv_options =
      hk_get_spirv_options(&pdev->vk, stage, &rstate);
   const nir_shader_compiler_options *nir_options =
      hk_get_nir_options(&pdev->vk, stage, &rstate);

   VkResult result =
      vk_pipeline_shader_stage_to_nir(&dev->vk, pipeline_flags, stage_info,
                                      &spirv_options, nir_options, NULL,
                                      nir_out);
   if (result != VK_SUCCESS)
      return result;

   /* spirv_to_nir puts outgoing ray and callable payloads
    * (SpvStorageClassRayPayloadKHR / CallableDataKHR) in
    * nir_var_shader_call_data_out.  The ray-tracing lowering below was written
    * for the older form, where they were nir_var_shader_temp globals that
    * nir_lower_global_vars_to_local demotes to function_temp, so give them
    * that mode back before anything looks at them.
    */
   bool payload_progress = false;
   nir_foreach_variable_with_modes(var, *nir_out,
                                   nir_var_shader_call_data_out) {
      var->data.mode = nir_var_shader_temp;
      payload_progress = true;
   }
   if (payload_progress)
      nir_fixup_deref_modes(*nir_out);

   return VK_SUCCESS;
}


/*
 * A `rayQueryEXT` declared inside a ray-tracing stage is an ordinary
 * function_temp variable, and hk_nir_lower_ray_queries() finds it by
 * `var->data.ray_query` and then requires every rq_* intrinsic's source to
 * still be a DEREF of it (`hk_nir_lower_ray_queries.c:607-617`).  The
 * per-stage nir_lower_explicit_io(nir_var_function_temp) below rewrites that
 * deref into a 32-bit scratch offset, after which the pass aborts on
 * nir_instr_as_deref -- `nir.h:3060: nir_instr_as_deref: Assertion `parent &&
 * parent->type == nir_instr_type_deref' failed`, and a plain SIGSEGV in a
 * release build.  lavapipe has the same shape and the same hazard
 * (`lvp_ray_tracing_pipeline.c:181`).
 *
 * Ray-query lowering cannot simply move earlier: it needs rq_initialize's
 * acceleration structure to already be a resolved 64-bit address, and
 * descriptor lowering happens inside hk_lower_nir(), long after the megakernel
 * is assembled (`hk_shader.c:1764-1783`).  So park the query variables in a
 * mode the stage lowering does not touch and put them back before the stage
 * joins the megakernel.  Nothing between those two points lowers
 * nir_var_shader_temp inside a stage, and nothing after the unpark lowers
 * function_temp until hk_lower_nir() has run the ray-query pass.
 */
static nir_variable *
hk_deref_base_var(nir_deref_instr *deref)
{
   while (deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type == nir_deref_type_cast)
         return NULL;

      deref = nir_deref_instr_parent(deref);
      if (!deref)
         return NULL;
   }

   return deref->var;
}

static void
hk_park_ray_query_vars(nir_shader *nir, bool park)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   const nir_variable_mode to =
      park ? nir_var_shader_temp : nir_var_function_temp;
   struct exec_list *src = park ? &impl->locals : &nir->variables;
   struct exec_list *dst = park ? &nir->variables : &impl->locals;
   bool any = false;

   foreach_list_typed_safe (nir_variable, var, node, src) {
      if (!var->data.ray_query && !var->data.hit_object)
         continue;

      exec_node_remove(&var->node);
      var->data.mode = to;
      exec_list_push_tail(dst, &var->node);
      any = true;
   }

   if (!any)
      return;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;

         nir_deref_instr *deref = nir_instr_as_deref(instr);
         nir_variable *var = hk_deref_base_var(deref);
         if (var && (var->data.ray_query || var->data.hit_object))
            deref->modes = to;
      }
   }

   nir_progress(true, impl, nir_metadata_all);
}

DEBUG_GET_ONCE_BOOL_OPTION(hk_m5_rt_scratch_stats,
                           "HK_M5_RT_SCRATCH_STATS", false)

static void
hk_rt_clamp_temp_array_derefs(nir_shader *nir)
{
   struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);

   nir_foreach_function_impl(impl, nir) {
      bool progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_array)
               continue;
            if (!(deref->modes & (nir_var_function_temp |
                                  nir_var_shader_call_data_in |
                                  nir_var_ray_hit_attrib)))
               continue;
            if (nir_src_is_const(deref->arr.index))
               continue;
            nir_variable *var = hk_deref_base_var(deref);
            if (var && (var->data.ray_query || var->data.hit_object))
               continue;
            nir_deref_instr *parent = nir_deref_instr_parent(deref);
            if (!parent ||
                (!glsl_type_is_array_or_matrix(parent->type) &&
                 !glsl_type_is_vector(parent->type)))
               continue;
            unsigned len = glsl_get_length(parent->type);
            if (len == 0)
               continue;
            nir_def *idx = deref->arr.index.ssa;
            if (idx->bit_size <= 32 &&
                nir_unsigned_upper_bound(nir, range_ht,
                                         nir_get_scalar(idx, 0)) < len)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *clamped =
               nir_umin(&b, idx, nir_imm_intN_t(&b, len - 1, idx->bit_size));
            nir_src_rewrite(&deref->arr.index, clamped);
            progress = true;
         }
      }
      if (progress)
         nir_progress(true, impl, nir_metadata_control_flow);
   }

   _mesa_hash_table_destroy(range_ht, NULL);
}

static VkResult
hk_compile_ray_tracing_stages(
   struct hk_device *dev, struct hk_ray_tracing_pipeline *pipeline,
   const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   const VkPipelineCreateFlags2KHR pipeline_flags =
      vk_rt_pipeline_create_flags(create_info);
   uint32_t i = 0;

   for (; i < create_info->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *stage_info =
         create_info->pStages + i;

      /* VK_EXT_shader_module_identifier: a stage given only by its module
       * identifier can only come from a pipeline cache, and ray-tracing
       * pipelines are never retrieved from one here. The application asked
       * for VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT (it is
       * required with identifiers), so the answer is that the pipeline must
       * be compiled; there is no SPIR-V to compile it from.
       */
      if (stage_info->module == VK_NULL_HANDLE &&
          !vk_find_struct_const(stage_info->pNext,
                                SHADER_MODULE_CREATE_INFO) &&
          vk_pipeline_shader_stage_has_identifier(stage_info))
         return VK_PIPELINE_COMPILE_REQUIRED;

      /* There is no RT stage cache lookup here.  Even when SPIR-V is
       * available, translating and lowering a new stage requires compilation.
       * Imported library stages below already have NIR and can be reused.
       */
      if (pipeline_flags &
          VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)
         return VK_PIPELINE_COMPILE_REQUIRED;

      nir_shader *nir;
      VkResult result = hk_rt_stage_to_nir(dev, pipeline_flags,
                                           create_info->pNext,
                                           create_info->pStages + i, &nir);
      if (result != VK_SUCCESS)
         return result;

      /* Every stage's private storage is its frame of the megakernel's
       * scratch stack, so nothing may already be claiming scratch. */
      /* Turn system-value variables into intrinsics while the stage is still
       * its own shader.  gl_LaunchIDEXT and friends arrive from SPIR-V as
       * `decl_var system` plus a deref; hk_lower_ray_tracing_instr() lowers
       * the INTRINSIC form, and nothing downstream of the megakernel build
       * would reach a surviving deref -- the driver's own
       * nir_lower_system_values runs inside hk_preprocess_nir_internal, which
       * is after the ray-tracing lowering pass has already been and gone.
       *
       * Getting this wrong is invisible until the AGX backend, and the way it
       * announces itself is hostile: agx_emit_intrinsic()'s default prints the
       * name once and then UNREACHABLE()s, which in a release build spun out
       * 184 million lines before the process died.  Redirect to a file and
       * head it; the first line is the whole message. */
      NIR_PASS(_, nir, nir_lower_system_values);

      /* Another part of hk_preprocess_nir_internal() these stages skip. */
      bool clock = false;
      NIR_PASS(clock, nir, hk_nir_lower_shader_clock);
      if (clock) {
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_dce);
      }

      /* An outgoing ray payload (SpvStorageClassRayPayloadKHR) and an outgoing
       * callable payload arrive as nir_var_shader_temp
       * (`vtn_variables.c:1872-1875`), not function_temp, so they are NOT
       * covered by the explicit-type and explicit-io lowering below and their
       * derefs survive into the megakernel.  traceRayEXT's payload source must
       * be a scratch OFFSET by the time hk_trace_ray() reads it, or the
       * megakernel biases the callee's payload window by a pointer.
       *
       * Demote them to function_temp first.  lavapipe gets this for free
       * because its per-stage preprocessing already ran
       * nir_lower_global_vars_to_local; hk's does not, and the symptom is a
       * `deref_var &payload (function_temp uint)` reaching agx_emit_instr()
       * and asserting "should've been lowered" -- in a release build, a
       * segfault with no message. */
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
      /* Drop what specialization constants turn off, also through values
       * derived from them.  A trace that is still there counts as one that
       * runs, and nir_lower_shader_calls() must not lose one after it has
       * counted them. */
      hk_rt_remove_disabled_code(nir);

      /* nir_lower_vars_to_ssa promotes most locals to SSA but leaves their
       * declarations behind, and nir_lower_vars_to_explicit_types below
       * assigns a frame slot to every surviving function_temp declaration,
       * promoted or not.  Every call site of a GLSL function was inlined
       * with its own copy of the callee's locals, so the dead declarations
       * dominate the frame: RTGL1's IndirectInit raygen declared a 28,416-byte
       * frame of which the kernel touched 24 bytes (the payload window), and
       * the per-dispatch stack reservation multiplies that by the recursion
       * depth.  Drop the dead declarations so the frame holds only what is
       * still addressed (payload, hit attributes, dynamically indexed arrays,
       * ray queries). */
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

      assert(!nir->scratch_size);
      if (nir->info.stage == MESA_SHADER_ANY_HIT ||
          nir->info.stage == MESA_SHADER_CLOSEST_HIT ||
          nir->info.stage == MESA_SHADER_INTERSECTION)
         nir->scratch_size = HK_RAY_HIT_ATTRIBS_SIZE;

      hk_park_ray_query_vars(nir, true);

      /* Move read-only constant lookup tables (> 32 B) out of per-thread
       * scratch into nir->constant_data before explicit-type lowering claims
       * them as scratch slots, matching ordinary compute shaders in
       * hk_preprocess_nir_internal().  hk_call_ray_tracing_stage() merges each
       * stage's constant_data into the megakernel and rebases load_constant. */
      bool tables = false;
      NIR_PASS(tables, nir, nir_opt_large_constants,
               glsl_get_natural_size_align_bytes, 32);

      /* Lower small read-only-dynamic runtime temp arrays (<= 4 elements,
       * <= 64 B, 0 dynamic stores) to bcsel ladders before explicit-type
       * lowering claims them as thread-private scratch slots, matching
       * agx_preprocess_nir()'s small-array lowering for compute/graphics. */
      unsigned stage_bcsel_exp = 0;
      tables |= hk_nir_lower_small_readonly_temp_arrays(nir, &stage_bcsel_exp);

      /* What a constant index selects from these tables folds only now, and may
       * turn off more code.  No pass from here to nir_lower_shader_calls()
       * folds a condition any more, only addresses. */
      if (tables) {
         hk_rt_remove_disabled_code(nir);
         NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp,
                  NULL);
      }

      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_function_temp | nir_var_shader_call_data_in |
                  nir_var_ray_hit_attrib,
               glsl_get_natural_size_align_bytes);

      const uint32_t stage_hit_fields = hk_rt_stage_scan_hit_fields(nir, true);

      if (agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3C ||
          agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3D ||
          hk_gen1_rt_chip(&dev->dev)) {
         hk_rt_clamp_temp_array_derefs(nir);
      }

      NIR_PASS(_, nir, hk_lower_ray_tracing_derefs);

      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp,
               nir_address_format_32bit_offset);

      /* Array elements are at `index * stride`.  hk_rt_payload_gather() needs
       * to see which word that is. */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);

      /* A shaderRecordEXT block is not a variable.  vtn builds a deref_cast of
       * nir_load_shader_record_ptr() in nir_var_mem_constant
       * (`vtn_variables.c:448-457` and `:1884-1886`), so there is no
       * nir_variable for nir_lower_vars_to_explicit_types to find and the mode
       * is one hk_lower_nir() never lowers: it lowers nir_var_mem_global,
       * nir_var_mem_ssbo, nir_var_mem_ubo and nir_var_mem_shared and no other
       * (`hk_shader.c:1767-1775`, `:1811-1814`).  Without this the deref
       * survives every pass and reaches the AGX backend, where
       * agx_extract_nir_src() reads a def that was never emitted -- in a
       * release build a SIGSEGV inside agx_emit_alu() with no message, which
       * is nowhere near the deref.  64-bit global is the right format: the
       * record address is an ordinary device address and
       * agx_nir_lower_address() already lowers load_global_constant
       * (`agx_nir_lower_address.c:110-111`, `:240`). */
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_constant,
               nir_address_format_64bit_global);

      hk_park_ray_query_vars(nir, false);
      hk_retype_hit_objects(nir, dev->m5_native_as || dev->gen1_native_rq);

      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               hk_move_ray_tracing_intrinsic, nir_metadata_control_flow, NULL);

      pipeline->stages[i] = hk_rt_stage_nir_create(nir);
      if (!pipeline->stages[i]) {
         ralloc_free(nir);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      pipeline->stages[i]->bcsel_exp = stage_bcsel_exp;
      pipeline->stages[i]->used_hit_fields = stage_hit_fields;
      pipeline->stages[i]->used_hit_fields_valid = true;
   }

   if (!create_info->pLibraryInfo)
      return VK_SUCCESS;

   for (uint32_t library_index = 0;
        library_index < create_info->pLibraryInfo->libraryCount;
        library_index++) {
      VK_FROM_HANDLE(vk_pipeline, vk_library,
                     create_info->pLibraryInfo->pLibraries[library_index]);
      struct hk_ray_tracing_pipeline *library =
         hk_pipeline_to_ray_tracing(vk_library);

      for (uint32_t stage_index = 0; stage_index < library->stage_count;
           stage_index++) {
         hk_rt_stage_nir_ref(pipeline->stages + i,
                             library->stages[stage_index]);
         i++;
      }
   }

   return VK_SUCCESS;
}

/* Lowest address a capture/replay handle pointer may hold: the smallest page
 * size, below which no process memory can be mapped. */
#define HK_RT_MIN_REPLAY_HANDLE_ADDRESS 4096

static bool hk_rt_cache_supported(const struct hk_device *dev);

/* Library handles are compiled into the shaders of every linked executable.
 * A single high-water mark loses usable cached handles as soon as the
 * libraries are loaded in a different order. Keep the unclaimed ranges of
 * nonzero IDs as well. New IDs still start at one and go up.
 *
 * Hold rt_library_handles.lock through allocation and library lookup/record.
 */
static struct util_vma_heap *
hk_rt_handle_heap_locked(struct hk_device *dev)
{
   struct util_vma_heap *heap = &dev->rt_library_handles.available;
   if (!heap->holes.next) {
      util_vma_heap_init(heap, 1, UINT32_MAX);
      heap->alloc_high = false;
   }
   return heap;
}

static uint32_t
hk_rt_new_handle_locked(struct hk_device *dev)
{
   struct util_vma_heap *heap = hk_rt_handle_heap_locked(dev);
   uint32_t *high = &dev->rt_library_handles.high;
   if (*high != UINT32_MAX && util_vma_heap_alloc_addr(heap, *high + 1, 1))
      return ++*high;
   return util_vma_heap_alloc(heap, 1, 1);
}

/* Reserve fixed handles first so a fallback cannot take a later group's
 * handle. Replay handles are explicit and may have been reserved already.
 * A handle from the cache is only a hint. Replace it if it is taken. A
 * library with the capture/replay flag never uses it: only those can be
 * linked with replay handles, which may still name any ID handed out before.
 */
static bool
hk_rt_assign_handles_locked(struct hk_device *dev,
                            struct hk_ray_tracing_group *groups,
                            const VkRayTracingPipelineCreateInfoKHR *info)
{
   struct util_vma_heap *heap = hk_rt_handle_heap_locked(dev);
   uint32_t *high = &dev->rt_library_handles.high;
   const bool replay = vk_rt_pipeline_create_flags(info) &
      VK_PIPELINE_CREATE_2_RAY_TRACING_SHADER_GROUP_HANDLE_CAPTURE_REPLAY_BIT_KHR;
   for (uint32_t i = 0; i < info->groupCount; ++i) {
      uint32_t *id = &groups[i].handle.index;
      if (!*id)
         continue;
      if (replay && info->pGroups[i].pShaderGroupCaptureReplayHandle) {
         util_vma_heap_alloc_addr(heap, *id, 1);
      } else if (replay || !util_vma_heap_alloc_addr(heap, *id, 1)) {
         *id = 0;
      }
      *high = MAX2(*high, *id);
   }
   for (uint32_t i = 0; i < info->groupCount; ++i) {
      if (!groups[i].handle.index) {
         groups[i].handle.index = hk_rt_new_handle_locked(dev);
         if (!groups[i].handle.index)
            return false;
      }
   }
   return true;
}

/* An executable's shader or a supplied pipeline binary already uses these
 * indices. Keep subsequent allocations clear of them.
 */
static void
hk_rt_reserve_fixed_handles(struct hk_device *dev,
                            const struct hk_ray_tracing_group *groups,
                            uint32_t count)
{
   if (!count)
      return;

   simple_mtx_lock(&dev->rt_library_handles.lock);
   struct util_vma_heap *heap = hk_rt_handle_heap_locked(dev);
   for (uint32_t i = 0; i < count; ++i) {
      const uint32_t id = groups[i].handle.index;
      if (id) {
         util_vma_heap_alloc_addr(heap, id, 1);
         dev->rt_library_handles.high = MAX2(dev->rt_library_handles.high, id);
      }
   }
   simple_mtx_unlock(&dev->rt_library_handles.lock);
}

struct hk_rt_library_handles {
   uint8_t key[BLAKE3_OUT_LEN];
   uint32_t count;
   uint32_t index[];
};

static uint32_t
hk_rt_library_key_hash(const void *key)
{
   return _mesa_hash_data(key, BLAKE3_OUT_LEN);
}

static bool
hk_rt_library_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, BLAKE3_OUT_LEN) == 0;
}

/* Remember the own group handles of the latest library with content `key`,
 * which a library loaded from a cache with that content will take. */
static void
hk_rt_library_handles_record_locked(struct hk_device *dev, const uint8_t *key,
                                    const struct hk_ray_tracing_group *groups,
                                    uint32_t count)
{
   if (!dev->rt_library_handles.table) {
      dev->rt_library_handles.table = _mesa_hash_table_create(
         NULL, hk_rt_library_key_hash, hk_rt_library_key_equal);
   }
   struct hash_table *table = dev->rt_library_handles.table;
   struct hash_entry *he = table ? _mesa_hash_table_search(table, key) : NULL;
   struct hk_rt_library_handles *entry = he ? he->data : NULL;
   if (entry && entry->count != count) {
      _mesa_hash_table_remove(table, he);
      free(entry);
      entry = NULL;
   }
   if (!entry && table) {
      entry = malloc(sizeof(*entry) + count * sizeof(entry->index[0]));
      if (entry) {
         memcpy(entry->key, key, sizeof(entry->key));
         entry->count = count;
         if (!_mesa_hash_table_insert(table, entry->key, entry)) {
            free(entry);
            entry = NULL;
         }
      }
   }
   if (entry) {
      for (uint32_t i = 0; i < count; ++i)
         entry->index[i] = groups[i].handle.index;
   }
}

static bool
hk_rt_library_handles_find_locked(struct hk_device *dev, const uint8_t *key,
                                  struct hk_ray_tracing_group *groups,
                                  uint32_t count)
{
   bool found = false;
   struct hash_entry *he = dev->rt_library_handles.table ?
      _mesa_hash_table_search(dev->rt_library_handles.table, key) : NULL;
   if (he) {
      const struct hk_rt_library_handles *entry = he->data;
      if (entry->count == count) {
         for (uint32_t i = 0; i < count; ++i)
            groups[i].handle.index = entry->index[i];
         found = true;
      }
   }
   return found;
}

void
hk_rt_device_finish(struct hk_device *dev)
{
   struct util_vma_heap *heap = &dev->rt_library_handles.available;
   if (heap->holes.next) {
      util_vma_heap_finish(heap);
      *heap = (struct util_vma_heap){0};
      dev->rt_library_handles.high = 0;
   }
   if (!dev->rt_library_handles.table)
      return;
   hash_table_foreach (dev->rt_library_handles.table, he)
      free(he->data);
   _mesa_hash_table_destroy(dev->rt_library_handles.table, NULL);
   dev->rt_library_handles.table = NULL;
}

static VkResult
hk_init_ray_tracing_groups(
   struct hk_device *dev, struct hk_ray_tracing_pipeline *pipeline,
   const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   uint32_t i = 0;

   for (; i < create_info->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *group_info =
         create_info->pGroups + i;

      if (!hk_rt_group_from_create_info(
             pipeline->groups + i, group_info->type,
             group_info->generalShader, group_info->closestHitShader,
             group_info->anyHitShader, group_info->intersectionShader))
         return VK_ERROR_FEATURE_NOT_PRESENT;

      /* Library stages are appended to the local stage array before group
       * initialization. Newly declared groups may reference any stage in
       * that combined array, including a shader-only library's stages. */
      const uint32_t total_stage_count = pipeline->stage_count;
      if (!hk_rt_group_indices_valid(pipeline->groups + i,
                                     total_stage_count)) {
         return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                          "ray tracing group %u names a shader index past "
                          "combined stageCount %u",
                          i, total_stage_count);
      }

      /* Handles are unique per device, not per pipeline, so a handle an
       * application captured from a library keeps identifying the same group
       * after it is imported. */
      if ((vk_rt_pipeline_create_flags(create_info) &
           VK_PIPELINE_CREATE_2_RAY_TRACING_SHADER_GROUP_HANDLE_CAPTURE_REPLAY_BIT_KHR) &&
          group_info->pShaderGroupCaptureReplayHandle) {
         /* A replay handle points at the 4-byte value that
          * vkGetRayTracingCaptureReplayShaderGroupHandlesKHR returned. No
          * application memory lives in the zero page; a pointer there is a
          * tool's offset from a NULL base (gfxreconstruct replays a 0-byte
          * captured handle set as NULL + 4 * group). Report that the handle
          * cannot be reused instead of faulting on it. */
         if ((uintptr_t)group_info->pShaderGroupCaptureReplayHandle <
             HK_RT_MIN_REPLAY_HANDLE_ADDRESS) {
            return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                             "ray tracing group %u: capture/replay handle "
                             "pointer %p is in the zero page",
                             i, group_info->pShaderGroupCaptureReplayHandle);
         }
         uint32_t replay;
         memcpy(&replay, group_info->pShaderGroupCaptureReplayHandle,
                sizeof(replay));
         /* Handles start at 1, so 0 was never
          * returned by vkGetRayTracingCaptureReplayShaderGroupHandlesKHR. */
         if (!replay) {
            return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                             "ray tracing group %u: capture/replay handle 0 "
                             "was never issued", i);
         }
         pipeline->groups[i].handle.index = replay;
      } else {
         pipeline->groups[i].handle.index = 0;
      }
   }

   simple_mtx_lock(&dev->rt_library_handles.lock);
   const bool assigned =
      hk_rt_assign_handles_locked(dev, pipeline->groups, create_info);
   if (assigned && (vk_rt_pipeline_create_flags(create_info) &
                    VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) &&
       hk_rt_cache_supported(dev)) {
      hk_rt_library_handles_record_locked(dev, pipeline->binary_key,
                                          pipeline->groups,
                                          create_info->groupCount);
   }
   simple_mtx_unlock(&dev->rt_library_handles.lock);
   if (!assigned)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   if (!create_info->pLibraryInfo)
      return VK_SUCCESS;

   uint32_t stage_base_index = create_info->stageCount;
   for (uint32_t library_index = 0;
        library_index < create_info->pLibraryInfo->libraryCount;
        library_index++) {
      VK_FROM_HANDLE(vk_pipeline, vk_library,
                     create_info->pLibraryInfo->pLibraries[library_index]);
      struct hk_ray_tracing_pipeline *library =
         hk_pipeline_to_ray_tracing(vk_library);

      for (uint32_t group_index = 0; group_index < library->group_count;
           group_index++) {
         pipeline->groups[i] =
            hk_rt_group_rebase(library->groups[group_index], stage_base_index);
         i++;
      }

      stage_base_index += library->stage_count;
   }

   return VK_SUCCESS;
}

/*
 * Compile the kernel for one ray-generation group: that raygen, plus every
 * stage reachable from it through the shader binding table (hit, miss,
 * intersection, callable), inlined.  Without a group, compile the single
 * megakernel that selects between every raygen group.  The kernel still checks the raygen
 * record's handle against its own group, so a kernel dispatched for another
 * group's record retires without tracing; the GPU-side selection in
 * hk_cmd_trace_rays.c dispatches the others with zero threadgroups.
 */
static uint32_t
hk_rt_estimate_stack_size(const struct hk_rt_compiler *compiler,
                          const struct hk_ray_tracing_pipeline *pipeline,
                          const struct hk_ray_tracing_group *raygen_group,
                          uint32_t recursion_depth)
{
   if (compiler->continuation)
      return compiler->cont_stack_size;
   if (compiler->shared_site)
      return compiler->shared_stack_size;

   struct hk_rt_stack_sizes sizes = {
      .closest_hit = HK_RAY_HIT_ATTRIBS_SIZE,
   };
   if (raygen_group && raygen_group->recursive_index != VK_SHADER_UNUSED_KHR) {
      const nir_shader *rg = pipeline->stages[raygen_group->recursive_index]->nir;
      sizes.raygen = rg->scratch_size;
   }
   for (uint32_t i = 0; i < pipeline->stage_count; ++i) {
      const nir_shader *stage = pipeline->stages[i]->nir;
      switch (stage->info.stage) {
      case MESA_SHADER_RAYGEN:
         if (!raygen_group)
            sizes.raygen = MAX2(sizes.raygen, stage->scratch_size);
         break;
      case MESA_SHADER_ANY_HIT:
         sizes.any_hit = MAX2(sizes.any_hit, stage->scratch_size);
         break;
      case MESA_SHADER_CLOSEST_HIT:
         sizes.closest_hit = MAX2(sizes.closest_hit, stage->scratch_size);
         break;
      case MESA_SHADER_MISS:
         sizes.miss = MAX2(sizes.miss, stage->scratch_size);
         break;
      case MESA_SHADER_INTERSECTION:
         sizes.intersection = MAX2(sizes.intersection, stage->scratch_size);
         break;
      case MESA_SHADER_CALLABLE:
         sizes.callable = MAX2(sizes.callable,
                               stage->scratch_size +
                                  (compiler->callable_dispatch
                                      ? HK_RT_CALLABLE_RETURN_SIZE
                                      : 0));
         break;
      default:
         break;
      }
   }
   return hk_rt_pipeline_stack_size(&sizes, MAX2(recursion_depth, 1u),
                                    compiler->callable_dispatch);
}

static void
hk_rt_lower_scratch_to_global(nir_shader *nir, uint32_t stride)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *root = nir_load_root_agx(&b);
   nir_def *base_addr = nir_load_global_constant(
      &b, 1, 64,
      nir_iadd_imm(&b, root, hk_root_descriptor_offset(cs.rt_stack_addr)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
   nir_def *tid = nir_iadd(
      &b,
      nir_imul_imm(&b, nir_channel(&b, nir_load_workgroup_id(&b), 0),
                   HK_RT_WORKGROUP_SIZE_X),
      nir_load_local_invocation_index(&b));
   nir_def *slot_base = nir_iadd(
      &b, base_addr, nir_imul_imm(&b, nir_u2u64(&b, tid), (uint64_t)stride));

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scratch &&
             intr->intrinsic != nir_intrinsic_store_scratch)
            continue;

         b.cursor = nir_before_instr(instr);
         uint32_t align_mul = MIN2(nir_intrinsic_align_mul(intr), 16u);
         if (!align_mul)
            align_mul = 1u;
         uint32_t align_off = nir_intrinsic_align_offset(intr) % align_mul;

         if (intr->intrinsic == nir_intrinsic_load_scratch) {
            nir_def *addr =
               nir_iadd(&b, slot_base, nir_u2u64(&b, intr->src[0].ssa));
            nir_def *val = nir_load_global(
               &b, intr->def.num_components, intr->def.bit_size, addr,
               .align_mul = align_mul, .align_offset = align_off);
            nir_def_replace(&intr->def, val);
         } else {
            nir_def *addr =
               nir_iadd(&b, slot_base, nir_u2u64(&b, intr->src[1].ssa));
            nir_store_global(
               &b, intr->src[0].ssa, addr,
               .write_mask = nir_intrinsic_write_mask(intr),
               .align_mul = align_mul, .align_offset = align_off);
            nir_instr_remove(instr);
         }
      }
   }

   nir->scratch_size = 0;
   nir_progress(true, impl, nir_metadata_control_flow);
}

/* Stage linking, continuation selection, and stack accounting stay on
 * the caller. After that each backend consumes a private NIR. The layout
 * is retained by the pipeline until all fences have signalled. */
struct hk_rt_compile_job {
   struct util_queue_fence fence;
   struct vk_shader_compile_info info;
   struct vk_pipeline_robustness_state robustness;
   struct hk_rt_kernel *kernel;
   uint32_t max_depth;
   uint32_t stage_bcsel_exp;
   uint32_t keep_start, keep_end;
   bool continuation;
   bool global_stack;
   bool submitted;
   VkResult result;
};

static void
hk_rt_finalize_kernel_nir(struct hk_device *dev, nir_shader *shader,
                          bool continuation, bool global_stack,
                          uint32_t max_depth, uint32_t stage_bcsel_exp,
                          uint32_t keep_start, uint32_t keep_end)
{
   hk_rt_optimize_nir(shader);

   if (agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3C ||
       agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3D ||
       hk_gen1_rt_chip(&dev->dev)) {
      bool indirect = false;
      nir_foreach_function_impl(impl, shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_scratch)
                  indirect |= !nir_src_is_const(intr->src[0]);
               else if (intr->intrinsic == nir_intrinsic_store_scratch)
                  indirect |= !nir_src_is_const(intr->src[1]);
            }
         }
      }
      const bool log_scratch_stats = debug_get_option_hk_m5_rt_scratch_stats();
      const uint32_t pre_scratch = shader->scratch_size;
      if (keep_start < keep_end) {
         /* Promoting raygen's state across a trace too would only make the
          * register allocator spill it again, around every hit shader. */
         if (hk_nir_promote_scratch_except(shader, keep_start, keep_end))
            hk_rt_optimize_nir(shader);
      } else if (!indirect) {
         NIR_PASS(_, shader, nir_lower_scratch_to_var);
         hk_rt_optimize_nir(shader);
         if (log_scratch_stats &&
             (pre_scratch > 0 || shader->constant_data_size > 0 ||
              stage_bcsel_exp > 0)) {
            fprintf(stderr,
                    "[rt-scratch-pipe] %s path=all_const cont=%u global=%u "
                    "depth=%u extent=%u->%u const_B=%u bcsel_exp=%u\n",
                    shader->info.name ? shader->info.name : "rt",
                    continuation, global_stack,
                    max_depth, pre_scratch, shader->scratch_size,
                    shader->constant_data_size, stage_bcsel_exp);
         }
      } else if (!continuation) {
         if (hk_nir_promote_disjoint_scratch(shader))
            hk_rt_optimize_nir(shader);
      } else if (log_scratch_stats) {
         fprintf(stderr,
                 "[rt-scratch-pipe] %s path=skipped cont=%u global=%u "
                 "depth=%u extent=%u const_B=%u bcsel_exp=%u\n",
                 shader->info.name ? shader->info.name : "rt",
                 continuation, global_stack,
                 max_depth, pre_scratch,
                 shader->constant_data_size, stage_bcsel_exp);
      }
   }

   /* hk_lower_nir() gates hk_nir_lower_ray_queries on `info.ray_queries > 0`
    * (`hk_shader.c:1783`), and info.ray_queries is only ever set by
    * nir_shader_gather_info() -- which hk calls in exactly one place,
    * hk_preprocess_nir_internal() (`hk_shader.c:206`), the function this path
    * must NOT run (see below).  The megakernel starts from
    * nir_builder_init_simple_shader(), so its info.ray_queries is 0 no matter
    * what the stages contain, and a rayQueryEXT in any ray-tracing stage then
    * reaches agx_emit_intrinsic() as `rq_initialize`.  That is not a corner:
    * dEQP-VK.ray_query has a variant of nearly every case for each
    * ray-tracing-pipeline stage.
    *
    * Gather here, after inlining, when the stages' ray-query variables are
    * function_temp locals of the entrypoint and nir_shader_gather_info() can
    * see them (`nir_gather_info.c:1168-1182`).  This is also what every
    * ordinary shader gets; the megakernel simply reaches hk_compile_shader()
    * by a different road. */
   nir_shader_gather_info(shader, nir_shader_get_entrypoint(shader));
}

static void
hk_rt_compile_execute(void *data, void *global, int thread_index)
{
   struct hk_rt_compile_job *job = data;
   struct hk_device *dev = global;
   struct hk_api_shader *shader = NULL;

   hk_rt_finalize_kernel_nir(dev, job->info.nir, job->continuation,
                             job->global_stack, job->max_depth,
                             job->stage_bcsel_exp, job->keep_start,
                             job->keep_end);
   job->result = hk_compile_shader(dev, &job->info, NULL,
                                   &dev->vk.enabled_features, NULL, &shader);
   if (job->result == VK_SUCCESS)
      job->kernel->shader = shader;
}

/*
 * With `try_continuations`, try continuations at any depth. Otherwise
 * a shallow kernel whose inlining would duplicate float64 code or exceed
 * the expansion limit may request a single retry before compiling.
 */
static VkResult
hk_compile_rt_kernel_as(
   struct hk_device *dev, struct hk_ray_tracing_pipeline *pipeline,
   const VkRayTracingPipelineCreateInfoKHR *create_info,
   const VkAllocationCallbacks *pAllocator,
   const struct hk_ray_tracing_group *raygen_group,
   struct hk_rt_kernel *kernel, struct hk_rt_compile_job *job,
   bool try_continuations, bool *retry_continuations)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct vk_pipeline_robustness_state rstate;

   /* The megakernel is one shader made of many stages, so there is no
    * per-stage robustness to honour: take the pipeline-level state, which is
    * what VK_EXT_pipeline_robustness defines for a stage that does not
    * override it. */
   vk_pipeline_robustness_state_fill(&dev->vk.robustness_state, &rstate, create_info->pNext,
                                     NULL);

   const nir_shader_compiler_options *nir_options =
      hk_get_nir_options(&pdev->vk, MESA_SHADER_COMPUTE, &rstate);

   nir_builder _b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, nir_options, "ray tracing pipeline");
   nir_builder *b = &_b;

   kernel->raygen_handle_index = raygen_group ? raygen_group->handle.index : 0;

   /* nir_builder_init_simple_shader() marks the shader internal, and
    * hk_compile_nir() turns that into `has_scratch = false`
    * (hk_shader.c:2633), which makes agx_ra() assert "internal shaders are
    * unspillable".  The megakernel's whole stack model IS scratch, so it is
    * not an internal shader in that sense: it is an application shader that
    * the driver happens to assemble.  A release build does not assert; it
    * spills into a scratch allocation that does not exist. */
   b->shader->info.internal = false;

   b->shader->info.workgroup_size[0] = HK_RT_WORKGROUP_SIZE_X;
   b->shader->info.workgroup_size[1] = HK_RT_WORKGROUP_SIZE_Y;
   b->shader->info.workgroup_size[2] = HK_RT_WORKGROUP_SIZE_Z;

   struct hk_rt_compiler compiler = {
      .pipeline = pipeline,
      .flags = vk_rt_pipeline_create_flags(create_info),
      .position_fetch = dev->vk.enabled_features.rayTracingPositionFetch,
      .uses_tri_pos = hk_rt_pipeline_uses_tri_pos(pipeline),
      .native_agx = dev->m5_native_as || dev->gen1_native_rq,
      .callable_dispatch = hk_callable_dispatch_needed(pipeline),
      .has_chit = hk_rt_pipeline_runs(pipeline, HK_RT_GROUP_RECURSIVE,
                                      MESA_SHADER_CLOSEST_HIT),
      .has_miss = hk_rt_pipeline_runs(pipeline, HK_RT_GROUP_RECURSIVE,
                                      MESA_SHADER_MISS),
      .max_depth = hk_rt_reachable_depth(
         pipeline, create_info->maxPipelineRayRecursionDepth),
   };
   hk_ray_tracing_state_init(b->shader, &compiler);
   compiler.functions = rzalloc_array(b->shader, struct hash_table *,
                                      compiler.max_depth + 1);
   if (!compiler.functions) {
      ralloc_free(b->shader);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   for (unsigned depth = 0; depth <= compiler.max_depth; ++depth)
      compiler.functions[depth] = hk_rt_function_key_table_create(b->shader);
   compiler.function_depths = _mesa_pointer_hash_table_create(b->shader);
   compiler.callable_parts = _mesa_pointer_hash_table_create(b->shader);
   compiler.callable_functions = _mesa_pointer_hash_table_create(b->shader);
   compiler.callable_contexts = rzalloc_array(b->shader,
      struct hk_rt_callable_context *, compiler.max_depth + 1);
   compiler.binding_vars = _mesa_pointer_set_create(b->shader);
   compiler.stage_const_offsets = _mesa_pointer_hash_table_create(b->shader);
   util_dynarray_init(&compiler.const_slices, b->shader);

   /* Deeper pipelines, and those whose inlined megakernel would copy 64-bit
    * float code, run as continuations unless a ray query or hit object lives
    * across a call; those keep the inlined megakernel.  So does a shallow
    * pipeline whose continuation stack would not fit.  Software M5 traversal
    * expands every trace site into a full BVH traversal loop, so drop its
    * inline threshold to 1 to avoid exponential code-size blowup on recursive
    * pipelines. */
   const unsigned inline_max_depth =
      (dev->m5_native_as && !dev->m5_rt.enabled)
         ? 1
         : HK_RT_INLINE_MAX_RAY_RECURSION_DEPTH;
   const bool deep = compiler.max_depth > inline_max_depth;
   if ((deep || try_continuations) &&
       hk_rt_cont_split(&compiler, b->shader, raygen_group)) {
      if (compiler.cont_stack_size <= HK_RT_CONT_MAX_STACK_SIZE) {
         compiler.continuation = true;
         compiler.callable_dispatch = false;
      } else if (deep) {
         ralloc_free(b->shader);
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "RT continuation stack of %u bytes exceeds %u",
                          compiler.cont_stack_size, HK_RT_CONT_MAX_STACK_SIZE);
      } else {
         compiler.cont = NULL;
         compiler.sizes = (struct hk_rt_stack_sizes){0};
      }
   }

   if (!deep && !try_continuations && raygen_group) {
      compiler.shared_site =
         hk_rt_share_trace_sites(&compiler, b->shader, raygen_group);
   }

   if (agx_chip_is_agx3d(dev->dev.chip) &&
       hk_rt_estimate_stack_size(&compiler, pipeline, raygen_group,
                                 compiler.max_depth) >
          HK_G18G_RT_TPS_STACK_LIMIT) {
      compiler.global_stack = true;
      compiler.state.launch_id_var = nir_variable_create(
         b->shader, nir_var_shader_temp,
         glsl_vector_type(GLSL_TYPE_UINT, 3), "rt.launch_id");
   }

   /* Load the raygen SBT record in the unconditional uniform entry block
    * before the divergent OOB return (or global-stack loop) so the preamble
    * pass hoists it out of the per-ray body. */
   nir_def *raygen_addr = hk_load_trace_ray_command_field(
      b, HK_RT_CMD_RAYGEN_ADDRESS, 1, 64);
   nir_push_if(b, nir_ine_imm(b, raygen_addr, 0));
   struct hk_sbt_entry raygen_loaded = hk_load_sbt_entry_at_addr(b, raygen_addr);
   nir_push_else(b, NULL);
   nir_def *raygen_zero_val = nir_imm_int(b, 0);
   nir_def *raygen_zero_ptr = nir_imm_int64(b, 0);
   nir_pop_if(b, NULL);
   struct hk_sbt_entry raygen_entry = {
      .value = nir_if_phi(b, raygen_loaded.value, raygen_zero_val),
      .shader_record_ptr =
         nir_if_phi(b, raygen_loaded.shader_record_ptr, raygen_zero_ptr),
   };

   nir_variable *gs_x = NULL, *gs_y = NULL, *gs_z = NULL;
   nir_def *gs_w = NULL, *gs_h = NULL, *gs_stride = NULL;
   if (compiler.global_stack) {
      /* On multi-raygen G18G pipelines, global-stack kernels are direct-
       * dispatched with the bounded grid; retire non-matching raygen kernels
       * immediately before entering the grid-stride loop or touching stack. */
      if (raygen_group) {
         nir_push_if(b, nir_ine_imm(b, raygen_entry.value,
                                    raygen_group->handle.index));
         nir_jump(b, nir_jump_return);
         nir_pop_if(b, NULL);
      }
      nir_def *launch_size = nir_load_ray_launch_size(b);
      gs_w = nir_channel(b, launch_size, 0);
      gs_h = nir_channel(b, launch_size, 1);
      nir_def *gs_d = nir_channel(b, launch_size, 2);
      nir_def *empty = nir_ior(
         b, nir_ieq_imm(b, gs_w, 0),
         nir_ior(b, nir_ieq_imm(b, gs_h, 0), nir_ieq_imm(b, gs_d, 0)));
      nir_push_if(b, empty);
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);

      nir_def *tid = nir_iadd(
         b,
         nir_imul_imm(b, nir_channel(b, nir_load_workgroup_id(b), 0),
                      HK_RT_WORKGROUP_SIZE_X),
         nir_load_local_invocation_index(b));
      gs_stride = nir_imul_imm(
         b, nir_channel(b, nir_load_num_workgroups(b), 0),
         HK_RT_WORKGROUP_SIZE_X);
      nir_def *init_qy = nir_udiv(b, tid, gs_w);
      gs_x = nir_local_variable_create(b->impl, glsl_uint_type(), "rt.gs_x");
      gs_y = nir_local_variable_create(b->impl, glsl_uint_type(), "rt.gs_y");
      gs_z = nir_local_variable_create(b->impl, glsl_uint_type(), "rt.gs_z");
      nir_store_var(b, gs_x, nir_umod(b, tid, gs_w), 0x1);
      nir_store_var(b, gs_y, nir_umod(b, init_qy, gs_h), 0x1);
      nir_store_var(b, gs_z, nir_udiv(b, init_qy, gs_h), 0x1);

      nir_push_loop(b);
      nir_def *cx = nir_load_var(b, gs_x);
      nir_def *cy = nir_load_var(b, gs_y);
      nir_def *cz = nir_load_var(b, gs_z);
      nir_break_if(b, nir_uge(b, cz, gs_d));
      nir_store_var(b, compiler.state.launch_id_var,
                    nir_vec3(b, cx, cy, cz), 0x7);
   } else {
      /* A launch is dispatched in whole workgroups, so the trailing workgroup
       * of a width that is not a multiple of the workgroup size runs
       * invocations the application never asked for.  Retire them before
       * anything else. */
      nir_def *launch_id = nir_load_ray_launch_id(b);
      nir_def *launch_size = nir_load_ray_launch_size(b);
      nir_def *oob = nir_ige(b, nir_channel(b, launch_id, 0),
                             nir_channel(b, launch_size, 0));
      oob = nir_ior(b, oob,
                    nir_ige(b, nir_channel(b, launch_id, 1),
                            nir_channel(b, launch_size, 1)));
      oob = nir_ior(b, oob,
                    nir_ige(b, nir_channel(b, launch_id, 2),
                            nir_channel(b, launch_size, 2)));

      nir_push_if(b, oob);
      nir_jump(b, nir_jump_return);
      nir_pop_if(b, NULL);
   }

   nir_store_var(b, compiler.state.stack_ptr,
                 nir_load_ray_tracing_stack_base_lvp(b), 0x1);

   nir_store_var(b, compiler.state.shader_record_ptr,
                 raygen_entry.shader_record_ptr, 0x1);

   if (compiler.continuation) {
      hk_rt_cont_build(b, &compiler, raygen_group, raygen_entry);
   } else if (compiler.shared_site) {
      hk_rt_shared_site_build(b, &compiler, raygen_group, raygen_entry);
   } else if (raygen_group) {
      nir_shader *stage = pipeline->stages[raygen_group->recursive_index]->nir;
      assert(stage->info.stage == MESA_SHADER_RAYGEN);

      nir_push_if(b, nir_ieq_imm(b, raygen_entry.value,
                                 raygen_group->handle.index));
      hk_call_ray_tracing_stage(b, &compiler, stage, false);
      nir_pop_if(b, NULL);
   } else {
      /* Single megakernel: every raygen group, selected by its handle. */
      for (uint32_t i = 0; i < pipeline->group_count; i++) {
         struct hk_ray_tracing_group *group = pipeline->groups + i;
         if (group->recursive_index == VK_SHADER_UNUSED_KHR)
            continue;

         nir_shader *stage = pipeline->stages[group->recursive_index]->nir;
         if (stage->info.stage != MESA_SHADER_RAYGEN)
            continue;

         nir_push_if(b, nir_ieq_imm(b, raygen_entry.value, group->handle.index));
         hk_call_ray_tracing_stage(b, &compiler, stage, false);
         nir_pop_if(b, NULL);
      }
   }

   if (compiler.global_stack) {
      nir_def *nx = nir_iadd(b, nir_load_var(b, gs_x), gs_stride);
      nir_def *x_carry = nir_udiv(b, nx, gs_w);
      nir_store_var(b, gs_x, nir_umod(b, nx, gs_w), 0x1);
      nir_def *ny = nir_iadd(b, nir_load_var(b, gs_y), x_carry);
      nir_def *y_carry = nir_udiv(b, ny, gs_h);
      nir_store_var(b, gs_y, nir_umod(b, ny, gs_h), 0x1);
      nir_store_var(b, gs_z, nir_iadd(b, nir_load_var(b, gs_z), y_carry), 0x1);
      nir_pop_loop(b, NULL);
   }

   nir_shader_instructions_pass(b->shader, hk_lower_ray_tracing_instr,
                                nir_metadata_none, &compiler);

   if (compiler.used_single_hit || compiler.const_miss_count > 0) {
      b->cursor = nir_before_impl(b->impl);
      if (compiler.used_single_hit) {
         nir_def *hit_addr = hk_load_trace_ray_command_field(
            b, HK_RT_CMD_HIT_ADDRESS, 1, 64);
         nir_def *hit_size = hk_load_trace_ray_command_field(
            b, HK_RT_CMD_HIT_SIZE, 1, 64);
         nir_def *hit_stride = hk_load_trace_ray_command_field(
            b, HK_RT_CMD_HIT_STRIDE, 1, 64);
         nir_def *valid_hit = nir_iand(
            b, nir_ine_imm(b, hit_addr, 0),
            nir_uge(b, hit_size,
                    nir_imm_int64(b, HK_RAY_TRACING_GROUP_HANDLE_SIZE)));
         nir_def *one_entry = nir_ior(
            b, nir_uge(b, hit_stride, hit_size),
            nir_ieq_imm(b, hit_stride, 0));
         nir_def *single = nir_iand(b, valid_hit, one_entry);
         nir_store_var(b, compiler.state.single_hit, single, 1);
         nir_push_if(b, single);
         {
            struct hk_sbt_entry base = hk_load_sbt_entry_at_addr(b, hit_addr);
            nir_store_var(b, compiler.state.hit_base_value, base.value, 1);
            nir_store_var(b, compiler.state.hit_base_record_ptr,
                          base.shader_record_ptr, 1);
         }
         nir_push_else(b, NULL);
         {
            nir_store_var(b, compiler.state.hit_base_value, nir_imm_int(b, 0),
                          1);
            nir_store_var(b, compiler.state.hit_base_record_ptr,
                          nir_imm_int64(b, 0), 1);
         }
         nir_pop_if(b, NULL);
      }
      if (compiler.const_miss_count > 0) {
         nir_def *miss_addr = hk_load_trace_ray_command_field(
            b, HK_RT_CMD_MISS_ADDRESS, 1, 64);
         nir_def *miss_size = hk_load_trace_ray_command_field(
            b, HK_RT_CMD_MISS_SIZE, 1, 64);
         nir_def *miss_stride = hk_load_trace_ray_command_field(
            b, HK_RT_CMD_MISS_STRIDE, 1, 32);
         nir_def *has_miss_sbt = nir_iand(
            b, nir_ine_imm(b, miss_addr, 0),
            nir_uge(b, miss_size,
                    nir_imm_int64(b, HK_RAY_TRACING_GROUP_HANDLE_SIZE)));
         nir_def *max_off = nir_isub(
            b, miss_size, nir_imm_int64(b, HK_RAY_TRACING_GROUP_HANDLE_SIZE));
         for (unsigned i = 0; i < compiler.const_miss_count; ++i) {
            nir_def *off = nir_umul_2x32_64(
               b, miss_stride,
               nir_imm_int(b, compiler.const_miss[i].miss_index));
            nir_def *ok = nir_iand(b, has_miss_sbt, nir_uge(b, max_off, off));
            nir_push_if(b, ok);
            {
               struct hk_sbt_entry e =
                  hk_load_sbt_entry_at_addr(b, nir_iadd(b, miss_addr, off));
               nir_store_var(b, compiler.const_miss[i].value, e.value, 1);
               nir_store_var(b, compiler.const_miss[i].record_ptr,
                             e.shader_record_ptr, 1);
            }
            nir_push_else(b, NULL);
            {
               nir_store_var(b, compiler.const_miss[i].value, nir_imm_int(b, 0),
                             1);
               nir_store_var(b, compiler.const_miss[i].record_ptr,
                             nir_imm_int64(b, 0), 1);
            }
            nir_pop_if(b, NULL);
         }
      }
   }

   if (compiler.const_data_oom) {
      ralloc_free(b->shader);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   NIR_PASS(_, b->shader, nir_lower_continue_constructs);
   NIR_PASS(_, b->shader, nir_lower_variable_initializers,
            nir_var_function_temp);
   NIR_PASS(_, b->shader, nir_lower_returns);

   /* Inlining copies a stage once per call site, e.g. every hit and miss
    * stage per traceRayEXT, and each 64-bit float operation in it is later
    * lowered to a soft-float64 routine of hundreds of instructions.  A
    * subgroup reduction of a dvec4 in each stage then makes a kernel of over
    * 400k instructions that takes gigabytes to compile.  Continuations emit
    * every stage once, so build those instead. */
   if (!try_continuations && !compiler.continuation &&
       hk_rt_inlining_copies_float64(b->shader)) {
      ralloc_free(b->shader);
      *retry_continuations = true;
      return VK_SUCCESS;
   }

   /* The AGX backend has no call instruction: every stage was inlined as a
    * NIR function so it could be emitted once and called from several places,
    * and the calls are flattened here.  lavapipe leaves them standing because
    * its backend executes calls directly; ours cannot, and a call that reaches
    * agx_compile_shader_nir() faults rather than refusing. */
   /* Depth alone does not bound code size: two traces per stage duplicate
    * the complete callee tree at every level, even though the pre-inline DAG
    * is small. Reject that expansion before NIR allocates gigabytes and
    * drives the system into reclaim. This is a compiler resource limit, not
    * a substitute for the advertised depth bound. Legacy generations are
    * unchanged.
    */
   if ((hk_gen1_rt_chip(&dev->dev) ||
        hk_agx3_as_format_for_chip(dev->dev.chip) == HK_AGX3_AS_FORMAT_M5) &&
       !hk_rt_inlining_fits(b->shader, HK_RT_MAX_INLINED_INSTRS)) {
      ralloc_free(b->shader);
      /* A shallow pipeline may have many trace sites. Rebuild it with
       * one copy of each stage, keeping the same expansion and stack
       * limits. Never retry a kernel already built as continuations. */
      if (!try_continuations && !deep && !compiler.continuation) {
         *retry_continuations = true;
         return VK_SUCCESS;
      }

      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "RT inlining exceeds 1048576 instructions");
   }

   NIR_PASS(_, b->shader, nir_inline_functions);
   nir_remove_non_entrypoints(b->shader);
   hk_rt_reconcile_binding_access(b->shader, compiler.binding_vars);

   const struct nir_lower_compute_system_values_options compute_system_values = {
      0
   };
   NIR_PASS(_, b->shader, nir_lower_compute_system_values,
            &compute_system_values);
   NIR_PASS(_, b->shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, b->shader, nir_lower_vars_to_ssa);

   hk_rt_optimize_nir(b->shader);

   NIR_PASS(_, b->shader, nir_lower_vars_to_explicit_types, nir_var_shader_temp,
            glsl_get_natural_size_align_bytes);

   NIR_PASS(_, b->shader, nir_lower_explicit_io, nir_var_shader_temp,
            nir_address_format_32bit_offset);

   /* Everything below the megakernel's own frame is the per-stage stack.
    * Continuation frames move at run time, so keep them 16-byte aligned.
    * Each kernel reserves exactly what its own raygen needs; the pipeline
    * reports the maximum over its kernels. */
   const uint32_t stack_depth = compiler.has_hit_object_frame
      ? MAX2(compiler.max_depth, 1u)
      : compiler.max_depth;
   const uint32_t stack_size =
      compiler.continuation ? compiler.cont_stack_size :
      compiler.shared_site ? compiler.shared_stack_size :
      hk_rt_pipeline_stack_size(
         &compiler.sizes, stack_depth,
         compiler.callable_dispatch);
   uint32_t stack_base = 0, total_scratch = 0;
   if (!hk_rt_total_scratch_size(b->shader->scratch_size, stack_size,
                                 compiler.continuation || compiler.shared_site,
                                 &stack_base,
                                 &total_scratch)) {
      const uint32_t own_scratch = b->shader->scratch_size;
      for (unsigned depth = 0; depth <= compiler.max_depth; ++depth)
         _mesa_hash_table_destroy(compiler.functions[depth], NULL);
      _mesa_hash_table_destroy(compiler.function_depths, NULL);
      _mesa_hash_table_destroy(compiler.callable_parts, NULL);
      _mesa_hash_table_destroy(compiler.callable_functions, NULL);
      _mesa_hash_table_destroy(compiler.stage_const_offsets, NULL);
      util_dynarray_fini(&compiler.const_slices);
      ralloc_free(b->shader);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "RT pipeline scratch (%u) + stack (%u) exceeds 32-bit limit",
                       own_scratch, stack_size);
   }

   /* The state that a shared trace site saves for raygen. */
   const uint32_t keep_start =
      compiler.shared_site ? stack_base + compiler.raygen_locals : 0;
   const uint32_t keep_end =
      compiler.shared_site ? stack_base + compiler.callee_base : 0;

   b->shader->scratch_size = stack_base;
   NIR_PASS(_, b->shader, nir_inline_sysval,
            nir_intrinsic_load_ray_tracing_stack_base_lvp,
            b->shader->scratch_size);
   b->shader->scratch_size = total_scratch;

   if (compiler.global_stack && total_scratch > 0) {
      const uint32_t stride = ALIGN_POT(total_scratch, 16u);
      hk_rt_lower_scratch_to_global(b->shader, stride);
      kernel->global_stack_stride = stride;
      pipeline->global_stack_stride =
         MAX2(pipeline->global_stack_stride, stride);
   }

   pipeline->stack_sizes.raygen =
      MAX2(pipeline->stack_sizes.raygen, compiler.sizes.raygen);
   pipeline->stack_sizes.any_hit =
      MAX2(pipeline->stack_sizes.any_hit, compiler.sizes.any_hit);
   pipeline->stack_sizes.closest_hit =
      MAX2(pipeline->stack_sizes.closest_hit, compiler.sizes.closest_hit);
   pipeline->stack_sizes.miss =
      MAX2(pipeline->stack_sizes.miss, compiler.sizes.miss);
   pipeline->stack_sizes.intersection =
      MAX2(pipeline->stack_sizes.intersection, compiler.sizes.intersection);
   pipeline->stack_sizes.callable =
      MAX2(pipeline->stack_sizes.callable, compiler.sizes.callable);
   pipeline->stack_size = MAX2(pipeline->stack_size, stack_size);

   uint32_t stage_bcsel_exp = 0;
   if (debug_get_option_hk_m5_rt_scratch_stats()) {
      for (uint32_t si = 0; si < pipeline->stage_count; ++si)
         if (pipeline->stages[si])
            stage_bcsel_exp += pipeline->stages[si]->bcsel_exp;
   }

   for (unsigned depth = 0; depth <= compiler.max_depth; ++depth)
      _mesa_hash_table_destroy(compiler.functions[depth], NULL);
   _mesa_hash_table_destroy(compiler.function_depths, NULL);
   _mesa_hash_table_destroy(compiler.callable_parts, NULL);
   _mesa_hash_table_destroy(compiler.callable_functions, NULL);
   _mesa_hash_table_destroy(compiler.stage_const_offsets, NULL);
   util_dynarray_fini(&compiler.const_slices);

   /* Hand the megakernel to the ordinary compute path with `io_lowered` still
    * false, exactly as hk's own internal compute shaders do, so that
    * hk_compile_shader() runs hk_lower_nir() on it: descriptor lowering, push
    * constants and agx_preprocess_nir are all inside that one call, in that
    * order.
    *
    * Do NOT pre-run hk_preprocess_nir_internal() here.  It ends in
    * agx_preprocess_nir(), which sets info.io_lowered, and hk_compile_shader()
    * then SKIPS hk_lower_nir() entirely -- so the megakernel reaches the
    * backend with vulkan_resource_index still in it and faults.  (The plural
    * hk_compile_shaders() calls hk_lower_nir() unconditionally, which is why
    * the pipeline path does not have this hazard.) */
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .flags = 0,
      .rt_flags = compiler.flags & MESA_VK_PIPELINE_RAY_TRACING_FLAGS,
      .next_stage_mask = 0,
      .nir = b->shader,
      .robustness = &rstate,
      .set_layout_count = pipeline->layout ? pipeline->layout->set_count : 0,
      .set_layouts = pipeline->layout ? pipeline->layout->set_layouts : NULL,
      .push_constant_range_count = 0,
      .push_constant_ranges = NULL,
   };

   if (job) {
      job->kernel = kernel;
      job->info = info;
      job->robustness = rstate;
      job->info.robustness = &job->robustness;
      job->max_depth = compiler.max_depth;
      job->stage_bcsel_exp = stage_bcsel_exp;
      job->continuation = compiler.continuation;
      job->global_stack = compiler.global_stack;
      job->keep_start = keep_start;
      job->keep_end = keep_end;
      job->submitted = true;
      util_queue_fence_init(&job->fence);
      util_queue_add_job(&dev->rt_compile_queue, job, &job->fence,
                         hk_rt_compile_execute, NULL, 0);
      return VK_SUCCESS;
   }

   hk_rt_finalize_kernel_nir(dev, b->shader, compiler.continuation,
                             compiler.global_stack, compiler.max_depth,
                             stage_bcsel_exp, keep_start, keep_end);
   return hk_compile_shader(dev, &info, NULL, &dev->vk.enabled_features,
                            pAllocator, &kernel->shader);
}

static VkResult
hk_compile_rt_kernel(
   struct hk_device *dev, struct hk_ray_tracing_pipeline *pipeline,
   const VkRayTracingPipelineCreateInfoKHR *create_info,
   const VkAllocationCallbacks *pAllocator,
   const struct hk_ray_tracing_group *raygen_group,
   struct hk_rt_kernel *kernel, struct hk_rt_compile_job *job)
{
   bool retry_continuations = false;
   VkResult result =
      hk_compile_rt_kernel_as(dev, pipeline, create_info, pAllocator,
                              raygen_group, kernel, job, false, &retry_continuations);
   if (result == VK_SUCCESS && retry_continuations) {
      result = hk_compile_rt_kernel_as(dev, pipeline, create_info, pAllocator,
                                       raygen_group, kernel, job, true, NULL);
   }
   return result;
}

/*
 * On admitted chips (including G15/G16/G17P, M5, and G18G), one kernel per
 * ray-generation group; elsewhere the pipeline is compiled as a single
 * megakernel.
 */
static bool
hk_rt_per_raygen_kernels(const struct hk_device *dev)
{
   return agx_chip_is_admitted(dev->dev.chip);
}

struct hk_rt_raygen_order {
   uint32_t kernel_index;
   const struct hk_ray_tracing_group *group;
   uint64_t score;
};

static uint64_t
hk_rt_raygen_work_score(const nir_shader *nir)
{
   uint32_t traces = 0;
   uint32_t instrs = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            instrs++;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_trace_ray:
            case nir_intrinsic_rt_trace_ray:
            case nir_intrinsic_hit_object_trace_ray:
            case nir_intrinsic_execute_callable:
            case nir_intrinsic_rt_execute_callable:
               traces++;
               break;
            default:
               break;
            }
         }
      }
   }
   return (uint64_t)instrs + (uint64_t)traces * 256u;
}

static void
hk_rt_reopt_pause(struct hk_device *dev)
{
   if (!dev->reopt.initialized)
      return;
   mtx_lock(&dev->reopt.pause_mtx);
   dev->reopt.pause_count++;
   mtx_unlock(&dev->reopt.pause_mtx);
}

static void
hk_rt_reopt_resume(struct hk_device *dev)
{
   if (!dev->reopt.initialized)
      return;
   mtx_lock(&dev->reopt.pause_mtx);
   assert(dev->reopt.pause_count > 0);
   if (--dev->reopt.pause_count == 0)
      cnd_broadcast(&dev->reopt.pause_cnd);
   mtx_unlock(&dev->reopt.pause_mtx);
}

static int
hk_rt_raygen_order_cmp(const void *a_ptr, const void *b_ptr)
{
   const struct hk_rt_raygen_order *a = a_ptr;
   const struct hk_rt_raygen_order *b = b_ptr;
   if (a->score != b->score)
      return a->score > b->score ? -1 : 1;
   return a->kernel_index < b->kernel_index ? -1 : 1;
}

/*
 * Applications give each material its own hit shader even where the shaders
 * differ only in a constant nobody reads.  Let such stages share one NIR
 * shader: the dispatch at every trace site emits one body per distinct NIR
 * shader.  The shader record does not depend on it.  Raygen stages select a
 * kernel, and the function of an intersection stage has the any-hit shader of
 * its group built in, so leave those alone.
 */
static void
hk_rt_share_identical_stages(struct hk_ray_tracing_pipeline *pipeline)
{
   const uint32_t count = pipeline->stage_count;
   nir_shader **nir = calloc(MAX2(count, 1), sizeof(*nir));
   uint32_t *canonical = calloc(MAX2(count, 1), sizeof(*canonical));

   if (nir && canonical) {
      for (uint32_t i = 0; i < count; ++i) {
         nir_shader *stage = pipeline->stages[i]->nir;
         nir[i] = stage->info.stage == MESA_SHADER_RAYGEN ||
                        stage->info.stage == MESA_SHADER_INTERSECTION
                     ? NULL
                     : stage;
      }
      hk_rt_find_identical_stages(nir, count, hk_rt_optimize_nir, canonical);

      for (uint32_t i = 0; i < count; ++i) {
         struct hk_rt_stage_nir *old = pipeline->stages[i];
         struct hk_rt_stage_nir *shared = pipeline->stages[canonical[i]];
         if (old == shared)
            continue;
         hk_rt_stage_nir_ref(&pipeline->stages[i], shared);
         hk_rt_stage_nir_unref(old);
      }
   }
   free(canonical);
   free(nir);
}

/*
 * On G17P and M5, one kernel per ray-generation group.  A pipeline whose groups
 * name no raygen has nothing to compile; hk_cmd_trace_rays.c refuses to trace
 * with it.
 */
static VkResult
hk_compile_ray_tracing_pipeline(
   struct hk_device *dev, struct hk_ray_tracing_pipeline *pipeline,
   const VkRayTracingPipelineCreateInfoKHR *create_info,
   const VkAllocationCallbacks *pAllocator)
{
   hk_rt_share_identical_stages(pipeline);

   if (!hk_rt_per_raygen_kernels(dev)) {
      struct hk_rt_kernel kernel = {0};
      VkResult result = hk_compile_rt_kernel(dev, pipeline, create_info,
                                             pAllocator, NULL, &kernel, NULL);
      pipeline->shader = kernel.shader;
      return result;
   }
   uint32_t raygen_count = 0;
   for (uint32_t i = 0; i < pipeline->group_count; i++) {
      const struct hk_ray_tracing_group *group = pipeline->groups + i;
      if (group->recursive_index != VK_SHADER_UNUSED_KHR &&
          pipeline->stages[group->recursive_index]->nir->info.stage ==
             MESA_SHADER_RAYGEN)
         raygen_count++;
   }

   if (raygen_count == 0)
      return VK_SUCCESS;

   if (vk_rt_pipeline_create_flags(create_info) &
       VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)
      return VK_PIPELINE_COMPILE_REQUIRED;

   pipeline->kernels = calloc(raygen_count, sizeof(*pipeline->kernels));
   if (!pipeline->kernels)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct hk_rt_raygen_order *order = calloc(raygen_count, sizeof(*order));
   if (!order)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct hk_rt_compile_job *jobs = NULL;
   if (raygen_count > 1 && !pAllocator && dev->rt_compile_queue_ok)
      jobs = calloc(raygen_count, sizeof(*jobs));

   uint32_t k = 0;
   for (uint32_t i = 0; i < pipeline->group_count; i++) {
      const struct hk_ray_tracing_group *group = pipeline->groups + i;
      if (group->recursive_index == VK_SHADER_UNUSED_KHR ||
          pipeline->stages[group->recursive_index]->nir->info.stage !=
             MESA_SHADER_RAYGEN)
         continue;

      const uint32_t idx = k++;
      order[idx] = (struct hk_rt_raygen_order){
         .kernel_index = idx,
         .group = group,
         .score = jobs ? hk_rt_raygen_work_score(
                            pipeline->stages[group->recursive_index]->nir)
                       : 0,
      };
   }
   assert(k == raygen_count);

   /* Dispatch the heaviest raygen stages first so a multi-trace straggler
    * starts on a worker immediately rather than trailing the pool. Pause
    * background Tier 1 re-optimization while the foreground RT worker pool
    * is active so reopt workers do not contend for CPU/RAM during blocking
    * pipeline creation. */
   if (jobs) {
      qsort(order, raygen_count, sizeof(*order), hk_rt_raygen_order_cmp);
      hk_rt_reopt_pause(dev);
   }

   pipeline->kernel_count = raygen_count;

   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0; i < raygen_count; i++) {
      const uint32_t index = order[i].kernel_index;
      result = hk_compile_rt_kernel(dev, pipeline, create_info, pAllocator,
                                    order[i].group, &pipeline->kernels[index],
                                    jobs ? &jobs[index] : NULL);
      if (result != VK_SUCCESS)
         break;
   }
   free(order);

   if (jobs) {
      /* Drain even on a preparation or backend error. Preserve group
       * order for errors and let the normal destructor free successful
       * kernels on either side of a failed slot. */
      for (uint32_t i = raygen_count; i > 0; i--) {
         struct hk_rt_compile_job *job = &jobs[i - 1];
         if (!job->submitted)
            continue;
         util_queue_fence_wait(&job->fence);
         util_queue_fence_destroy(&job->fence);
         if (job->result != VK_SUCCESS)
            result = job->result;
      }
      hk_rt_reopt_resume(dev);
      free(jobs);
   }

   return result;
}

/* The common binary entrypoints own vk_rt_pipeline objects.  Borealis's
 * megakernel (or, on G17P and M5, per-raygen kernels) and retained library NIR
 * have a different layout and lifetime. */
#define HK_RT_BINARY_MAGIC   0x42524b48u
#define HK_RT_BINARY_VERSION 2u

/* What an RT binary carries after the stage NIR. */
enum hk_rt_binary_executable {
   HK_RT_BINARY_LIBRARY = 0,
   HK_RT_BINARY_MEGAKERNEL = 1,
   HK_RT_BINARY_RAYGEN_KERNELS = 2, /* G15G, G15S, G16G, G17P, M5, and G18G */
};

static bool
hk_rt_binaries_native(const struct hk_device *dev)
{
   return hk_gen1_rt_chip(&dev->dev) ||
          hk_agx3_as_format_for_chip(dev->dev.chip) == HK_AGX3_AS_FORMAT_M5;
}

static VkResult
hk_rt_validate_create_info(struct hk_device *dev,
                           const VkRayTracingPipelineCreateInfoKHR *info,
                           uint32_t *total_stages_out,
                           uint32_t *total_groups_out)
{
   if (!info)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   if ((info->stageCount && !info->pStages) ||
       (info->groupCount && !info->pGroups))
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   const VkPipelineCreateFlags2KHR flags = vk_rt_pipeline_create_flags(info);
   if (flags &
       VK_PIPELINE_CREATE_2_RAY_TRACING_SHADER_GROUP_HANDLE_CAPTURE_REPLAY_BIT_KHR) {
      for (uint32_t i = 0; i < info->groupCount; ++i) {
         const void *replay_ptr =
            info->pGroups[i].pShaderGroupCaptureReplayHandle;
         if (replay_ptr &&
             (uintptr_t)replay_ptr < HK_RT_MIN_REPLAY_HANDLE_ADDRESS) {
            return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                             "ray tracing group %u: capture/replay handle "
                             "pointer %p is in the zero page",
                             i, replay_ptr);
         }
      }
   }

   uint32_t total_stages = info->stageCount;
   uint32_t total_groups = info->groupCount;
   if (info->pLibraryInfo && info->pLibraryInfo->libraryCount) {
      if (!info->pLibraryInfo->pLibraries)
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      for (uint32_t i = 0; i < info->pLibraryInfo->libraryCount; ++i) {
         VK_FROM_HANDLE(vk_pipeline, vk_library,
                        info->pLibraryInfo->pLibraries[i]);
         if (!vk_library || vk_library->ops != &hk_ray_tracing_pipeline_ops)
            return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
         const struct hk_ray_tracing_pipeline *library =
            hk_pipeline_to_ray_tracing(vk_library);
         if (__builtin_add_overflow(total_stages, library->stage_count,
                                    &total_stages) ||
             __builtin_add_overflow(total_groups, library->group_count,
                                    &total_groups))
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (total_stages_out)
      *total_stages_out = total_stages;
   if (total_groups_out)
      *total_groups_out = total_groups;
   return VK_SUCCESS;
}

static uint32_t
hk_rt_device_feature_bits(const struct hk_device *dev)
{
   const struct vk_features *f = &dev->vk.enabled_features;
   return (f->rayTracingPositionFetch ? BITFIELD_BIT(0) : 0) |
          (f->rayTracingInvocationReorder ? BITFIELD_BIT(1) : 0) |
          (f->sparseResidencyBuffer ? BITFIELD_BIT(2) : 0) |
          (f->customBorderColors ? BITFIELD_BIT(3) : 0) |
          (f->descriptorBindingSampledImageUpdateAfterBind ? BITFIELD_BIT(4) : 0) |
          (f->descriptorBindingStorageImageUpdateAfterBind ? BITFIELD_BIT(5) : 0) |
          (f->robustBufferAccess ? BITFIELD_BIT(6) : 0) |
          (f->robustBufferAccess2 ? BITFIELD_BIT(7) : 0) |
          (f->pipelineRobustness ? BITFIELD_BIT(8) : 0) |
          (hk_rt_features_enabled(f) ? BITFIELD_BIT(9) : 0) |
          (f->nullDescriptor ? BITFIELD_BIT(10) : 0) |
          (f->depthClipControl ? BITFIELD_BIT(11) : 0) |
          (f->minLod ? BITFIELD_BIT(12) : 0) |
          (f->cooperativeMatrixRobustBufferAccess ? BITFIELD_BIT(13) : 0);
}

static void
hk_rt_pipeline_key(struct hk_device *dev,
                   const VkRayTracingPipelineCreateInfoKHR *info,
                   uint8_t key[BLAKE3_OUT_LEN])
{
   struct mesa_blake3 hash;
   _mesa_blake3_init(&hash);
   const VkPipelineCreateFlags2KHR flags = vk_rt_pipeline_create_flags(info);
   const VkPipelineCreateFlags2KHR semantic =
      flags & (MESA_VK_PIPELINE_RAY_TRACING_FLAGS |
               VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR);
   _mesa_blake3_update(&hash, &semantic, sizeof(semantic));
   _mesa_blake3_update(&hash, &info->maxPipelineRayRecursionDepth,
                       sizeof(uint32_t));
   const uint32_t dev_features = hk_rt_device_feature_bits(dev);
   _mesa_blake3_update(&hash, &dev_features, sizeof(dev_features));
   const bool m5_hw_rq = dev->m5_rt.enabled && dev->m5_as_table_va &&
                         dev->m5_rt.as_table_uniform;
   const uint32_t rt_mode =
      (dev->m5_native_as ? BITFIELD_BIT(0) : 0) |
      (dev->m5_rt.enabled ? BITFIELD_BIT(1) : 0) |
      (m5_hw_rq ? BITFIELD_BIT(2) : 0) |
      (dev->gen1_native_rq ? BITFIELD_BIT(3) : 0);
   _mesa_blake3_update(&hash, &rt_mode, sizeof(rt_mode));
   if (dev->m5_rt.enabled) {
      const uint64_t m5_layout[] = {
         dev->m5_rt.scs_layout,
         dev->m5_rt.stacks_end,
         dev->m5_rt.driver_end,
         dev->m5_rt.user_start,
      };
      _mesa_blake3_update(&hash, m5_layout, sizeof(m5_layout));
   }
   struct vk_pipeline_robustness_state pipeline_rs;
   vk_pipeline_robustness_state_fill(&dev->vk.robustness_state, &pipeline_rs,
                                     info->pNext, NULL);
   const uint32_t robustness[] = {
      pipeline_rs.storage_buffers,
      pipeline_rs.uniform_buffers,
      pipeline_rs.vertex_inputs,
      pipeline_rs.images,
      pipeline_rs.null_uniform_buffer_descriptor,
      pipeline_rs.null_storage_buffer_descriptor,
   };
   _mesa_blake3_update(&hash, robustness, sizeof(robustness));
   VK_FROM_HANDLE(vk_pipeline_layout, layout, info->layout);
   if (layout) {
      _mesa_blake3_update(&hash, &layout->set_count, sizeof(layout->set_count));
      for (uint32_t i = 0; i < layout->set_count; ++i) {
         const uint8_t absent[BLAKE3_OUT_LEN] = {0};
         _mesa_blake3_update(
            &hash,
            layout->set_layouts[i] ? layout->set_layouts[i]->blake3 : absent,
            BLAKE3_OUT_LEN);
      }
      _mesa_blake3_update(
         &hash, layout->push_ranges,
         layout->push_range_count * sizeof(layout->push_ranges[0]));
   }
   if (info->pLibraryInterface) {
      _mesa_blake3_update(&hash,
                          &info->pLibraryInterface->maxPipelineRayPayloadSize,
                          sizeof(uint32_t));
      _mesa_blake3_update(
         &hash, &info->pLibraryInterface->maxPipelineRayHitAttributeSize,
         sizeof(uint32_t));
   }
   _mesa_blake3_update(&hash, &info->stageCount, sizeof(uint32_t));
   for (uint32_t i = 0; i < info->stageCount; ++i) {
      struct vk_pipeline_robustness_state rs;
      vk_pipeline_robustness_state_fill(&dev->vk.robustness_state, &rs,
                                        info->pNext, info->pStages[i].pNext);
      uint8_t stage[BLAKE3_OUT_LEN];
      vk_pipeline_hash_shader_stage(flags, &info->pStages[i], &rs, stage);
      _mesa_blake3_update(&hash, stage, sizeof(stage));
   }
   const bool capture_replay =
      (flags &
       VK_PIPELINE_CREATE_2_RAY_TRACING_SHADER_GROUP_HANDLE_CAPTURE_REPLAY_BIT_KHR) !=
      0;
   _mesa_blake3_update(&hash, &info->groupCount, sizeof(uint32_t));
   for (uint32_t i = 0; i < info->groupCount; ++i) {
      const VkRayTracingShaderGroupCreateInfoKHR *g = &info->pGroups[i];
      const uint32_t fields[] = {g->type, g->generalShader, g->closestHitShader,
                                 g->anyHitShader, g->intersectionShader};
      _mesa_blake3_update(&hash, fields, sizeof(fields));
      const bool has_replay =
         capture_replay && g->pShaderGroupCaptureReplayHandle &&
         (uintptr_t)g->pShaderGroupCaptureReplayHandle >=
            HK_RT_MIN_REPLAY_HANDLE_ADDRESS;
      const uint8_t replay_tag = has_replay ? 1 : 0;
      _mesa_blake3_update(&hash, &replay_tag, sizeof(replay_tag));
      if (has_replay) {
         uint32_t replay_handle = 0;
         memcpy(&replay_handle, g->pShaderGroupCaptureReplayHandle,
                sizeof(replay_handle));
         _mesa_blake3_update(&hash, &replay_handle, sizeof(replay_handle));
      }
   }
   uint32_t libraries =
      info->pLibraryInfo ? info->pLibraryInfo->libraryCount : 0;
   _mesa_blake3_update(&hash, &libraries, sizeof(libraries));
   for (uint32_t i = 0; i < libraries; ++i) {
      VK_FROM_HANDLE(hk_ray_tracing_pipeline, lib,
                     info->pLibraryInfo->pLibraries[i]);
      _mesa_blake3_update(&hash, lib->binary_key, sizeof(lib->binary_key));
   }
   _mesa_blake3_final(&hash, key);
}

static bool
hk_rt_binary_serialize(struct hk_device *dev,
                       const struct hk_ray_tracing_pipeline *pipeline,
                       struct blob *blob)
{
   blob_write_uint32(blob, HK_RT_BINARY_MAGIC);
   blob_write_uint32(blob, HK_RT_BINARY_VERSION);
   blob_write_bytes(blob, dev->vk.physical->properties.shaderBinaryUUID,
                    VK_UUID_SIZE);
   blob_write_bytes(blob, pipeline->binary_key, sizeof(pipeline->binary_key));
   blob_write_uint32(blob, pipeline->stage_count);
   blob_write_uint32(blob, pipeline->group_count);
   blob_write_uint32(blob, pipeline->base.stages);
   const bool is_library =
      !!(pipeline->base.flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR);
   const uint32_t kind = is_library ? HK_RT_BINARY_LIBRARY
                       : pipeline->shader ? HK_RT_BINARY_MEGAKERNEL
                                          : HK_RT_BINARY_RAYGEN_KERNELS;
   blob_write_uint32(blob, kind);
   blob_write_bytes(blob, &pipeline->stack_sizes,
                    sizeof(pipeline->stack_sizes));
   blob_write_uint32(blob, pipeline->stack_size);
   blob_write_bytes(blob, pipeline->groups,
                    pipeline->group_count * sizeof(pipeline->groups[0]));
   for (uint32_t i = 0; i < pipeline->stage_count; ++i) {
      if (!pipeline->stages || !pipeline->stages[i])
         return false;
      if (is_library) {
         if (!pipeline->stages[i]->nir)
            return false;
         struct blob nir;
         blob_init(&nir);
         nir_serialize(&nir, pipeline->stages[i]->nir, false);
         blob_write_uint32(blob, nir.size);
         blob_write_bytes(blob, nir.data, nir.size);
         bool ok = !nir.out_of_memory && nir.size <= UINT32_MAX;
         blob_finish(&nir);
         if (!ok)
            return false;
      } else {
         blob_write_uint32(blob, (uint32_t)pipeline->stages[i]->stage);
      }
   }
   if (kind == HK_RT_BINARY_MEGAKERNEL &&
       !pipeline->shader->vk.ops->serialize(&dev->vk, &pipeline->shader->vk,
                                            blob))
      return false;
   if (kind == HK_RT_BINARY_RAYGEN_KERNELS) {
      blob_write_uint32(blob, pipeline->kernel_count);
      for (uint32_t i = 0; i < pipeline->kernel_count; ++i) {
         const struct vk_shader *shader = &pipeline->kernels[i].shader->vk;
         blob_write_uint32(blob, pipeline->kernels[i].raygen_handle_index);
         if (!shader->ops->serialize(&dev->vk, shader, blob))
            return false;
      }
   }
   if (pipeline->global_stack_stride) {
      blob_write_uint32(blob, pipeline->global_stack_stride);
      if (kind == HK_RT_BINARY_RAYGEN_KERNELS) {
         for (uint32_t i = 0; i < pipeline->kernel_count; ++i)
            blob_write_uint32(blob, pipeline->kernels[i].global_stack_stride);
      }
   }
   return !blob->out_of_memory;
}

/* RT pipelines use the pipeline cache on every device with native Borealis RT
 * binary support (GEN1 RT chips and M5-format AS chips). */
static bool
hk_rt_cache_supported(const struct hk_device *dev)
{
   return hk_rt_binaries_native(dev);
}

static struct vk_pipeline_cache *
hk_rt_pipeline_cache(struct hk_device *dev, VkPipelineCache handle,
                     VkPipelineCreateFlags2KHR flags)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, handle);
   /* Cached pipelines carry no internal representations. */
   if (!hk_rt_cache_supported(dev) ||
       (flags & VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR))
      return NULL;
   return cache ? cache : dev->vk.mem_cache;
}

/* A cache entry holds hk_rt_binary_serialize() data under the pipeline key
 * (hk_rt_pipeline_key: every input that changes the code) and the shader
 * binary UUID. An executable pipeline also has the handles of the library
 * groups it links compiled in, so those must match the libraries' handles. */
static void
hk_rt_cache_key(struct hk_device *dev, const uint8_t *binary_key,
                const VkRayTracingPipelineCreateInfoKHR *info,
                uint8_t key[BLAKE3_OUT_LEN])
{
   static const char tag[] = "hk ray tracing pipeline cache 2";
   struct mesa_blake3 hash;
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, tag, sizeof(tag));
   _mesa_blake3_update(&hash, dev->vk.physical->properties.shaderBinaryUUID,
                       VK_UUID_SIZE);
   _mesa_blake3_update(&hash, binary_key, BLAKE3_OUT_LEN);
   const bool is_library =
      (vk_rt_pipeline_create_flags(info) &
       VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;
   if (!is_library && hk_device_lazy_sparse_bda(&dev->dev)) {
      struct hk_physical_device *pdev = hk_device_physical(dev);
      const uint32_t sparse_bda =
         p_atomic_read(&pdev->sparse_bda_residency) != 0;
      _mesa_blake3_update(&hash, &sparse_bda, sizeof(sparse_bda));
   }
   if (!is_library && info->pLibraryInfo) {
      for (uint32_t l = 0; l < info->pLibraryInfo->libraryCount; ++l) {
         VK_FROM_HANDLE(hk_ray_tracing_pipeline, lib,
                        info->pLibraryInfo->pLibraries[l]);
         for (uint32_t g = 0; g < lib->group_count; ++g)
            _mesa_blake3_update(&hash, &lib->groups[g].handle.index,
                                sizeof(lib->groups[g].handle.index));
      }
   }
   _mesa_blake3_final(&hash, key);
}

/* One pipeline binary holding hk_rt_binary_serialize() data. */
static VkResult
hk_rt_create_binary(VkDevice device, const void *data, size_t size,
                    const VkAllocationCallbacks *alloc,
                    VkPipelineBinaryHandlesInfoKHR *out)
{
   VkPipelineBinaryKeyKHR key = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
      .keySize = BLAKE3_OUT_LEN};
   _mesa_blake3_compute(data, size, key.key);
   const VkPipelineBinaryDataKHR binary_data = {.dataSize = size,
                                                .pData = (void *)data};
   const VkPipelineBinaryKeysAndDataKHR keys = {
      .binaryCount = 1,
      .pPipelineBinaryKeys = &key,
      .pPipelineBinaryData = &binary_data};
   const VkPipelineBinaryCreateInfoKHR wrapped = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
      .pKeysAndDataInfo = &keys};
   return vk_common_CreatePipelineBinariesKHR(device, &wrapped, alloc, out);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreatePipelineBinariesKHR(VkDevice device,
                             const VkPipelineBinaryCreateInfoKHR *info,
                             const VkAllocationCallbacks *alloc,
                             VkPipelineBinaryHandlesInfoKHR *out)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!dev || !info || !out)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   if (!hk_rt_binaries_native(dev))
      return vk_common_CreatePipelineBinariesKHR(device, info, alloc, out);

   const VkRayTracingPipelineCreateInfoKHR *rt =
      info->pPipelineCreateInfo
         ? vk_find_struct_const(info->pPipelineCreateInfo->pNext,
                                RAY_TRACING_PIPELINE_CREATE_INFO_KHR)
         : NULL;
   if (rt) {
      VkResult valid = hk_rt_validate_create_info(dev, rt, NULL, NULL);
      if (valid != VK_SUCCESS) {
         out->pipelineBinaryCount = 0;
         return valid;
      }
      /* The internal cache is the device's memory cache, as for the common
       * graphics and compute binaries. */
      struct vk_pipeline_cache_object *object = NULL;
      if (hk_rt_cache_supported(dev) && dev->vk.mem_cache &&
          dev->vk.physical->properties.pipelineBinaryInternalCache) {
         uint8_t binary_key[BLAKE3_OUT_LEN], cache_key[BLAKE3_OUT_LEN];
         hk_rt_pipeline_key(dev, rt, binary_key);
         hk_rt_cache_key(dev, binary_key, rt, cache_key);
         object = vk_pipeline_cache_lookup_object(
            dev->vk.mem_cache, cache_key, sizeof(cache_key),
            &vk_raw_data_cache_object_ops, NULL);
      }
      if (!object) {
         out->pipelineBinaryCount = 0;
         return VK_PIPELINE_BINARY_MISSING_KHR;
      }
      VkResult result;
      if (!out->pPipelineBinaries) {
         out->pipelineBinaryCount = 1;
         result = VK_SUCCESS;
      } else if (out->pipelineBinaryCount == 0) {
         result = VK_INCOMPLETE;
      } else {
         const struct vk_raw_data_cache_object *data =
            container_of(object, struct vk_raw_data_cache_object, base);
         result =
            hk_rt_create_binary(device, data->data, data->data_size, alloc, out);
      }
      vk_pipeline_cache_object_unref(&dev->vk, object);
      return result;
   }
   VK_FROM_HANDLE(vk_pipeline, base, info->pipeline);
   if (!base || base->ops != &hk_ray_tracing_pipeline_ops)
      return vk_common_CreatePipelineBinariesKHR(device, info, alloc, out);
   if (!out->pPipelineBinaries) {
      out->pipelineBinaryCount = 1;
      return VK_SUCCESS;
   }
   if (out->pipelineBinaryCount == 0)
      return VK_INCOMPLETE;
   struct blob blob;
   blob_init(&blob);
   if (!hk_rt_binary_serialize(dev, hk_pipeline_to_ray_tracing(base), &blob)) {
      blob_finish(&blob);
      out->pipelineBinaryCount = 0;
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   VkResult result = hk_rt_create_binary(device, blob.data, blob.size, alloc, out);
   blob_finish(&blob);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetPipelineKeyKHR(VkDevice device, const VkPipelineCreateInfoKHR *info,
                     VkPipelineBinaryKeyKHR *key)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!dev || !key)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   if (!info ||
       !vk_find_struct_const(info->pNext, RAY_TRACING_PIPELINE_CREATE_INFO_KHR))
      return vk_common_GetPipelineKeyKHR(device, info, key);
   if (!hk_rt_binaries_native(dev))
      return vk_common_GetPipelineKeyKHR(device, info, key);

   const VkRayTracingPipelineCreateInfoKHR *rt =
      vk_find_struct_const(info->pNext, RAY_TRACING_PIPELINE_CREATE_INFO_KHR);
   VkResult valid = hk_rt_validate_create_info(dev, rt, NULL, NULL);
   if (valid != VK_SUCCESS)
      return valid;
   hk_rt_pipeline_key(dev, rt, key->key);
   key->keySize = BLAKE3_OUT_LEN;
   return VK_SUCCESS;
}

/* The groups of a loaded pipeline are the stored data's, not groups built
 * from create info: hold them to the index bounds creation applies, and to
 * shaders of the stages their slots take. */
static bool
hk_rt_loaded_groups_valid(const struct hk_ray_tracing_pipeline *pipeline)
{
   VkShaderStageFlagBits *stages =
      malloc(MAX2(pipeline->stage_count, 1) * sizeof(*stages));
   if (!stages)
      return false;
   for (uint32_t i = 0; i < pipeline->stage_count; ++i) {
      /* Only the six ray tracing stages belong in the pipeline, and the
       * conversion needs a valid enum. */
      const mesa_shader_stage stage = pipeline->stages[i]->stage;
      if (!mesa_shader_stage_is_rt(stage)) {
         free(stages);
         return false;
      }
      stages[i] = mesa_to_vk_shader_stage(stage);
   }

   bool valid = true;
   for (uint32_t i = 0; valid && i < pipeline->group_count; ++i)
      valid = hk_rt_group_stages_valid(&pipeline->groups[i],
                                       pipeline->stage_count, stages);
   free(stages);
   return valid;
}

/* Fill a newly allocated pipeline from hk_rt_binary_serialize() data. On
 * failure the pipeline holds partial state and must be destroyed. */
static VkResult
hk_rt_binary_load(struct hk_device *dev, struct hk_ray_tracing_pipeline *pipeline,
                  const void *data, size_t size,
                  const VkAllocationCallbacks *alloc)
{
   VkResult result = VK_ERROR_UNKNOWN;
   struct blob_reader blob;
   blob_reader_init(&blob, data, size);
   if (blob_read_uint32(&blob) != HK_RT_BINARY_MAGIC ||
       blob_read_uint32(&blob) != HK_RT_BINARY_VERSION)
      goto done;
   uint8_t uuid[VK_UUID_SIZE];
   blob_copy_bytes(&blob, uuid, sizeof(uuid));
   if (blob.overrun ||
       memcmp(uuid, dev->vk.physical->properties.shaderBinaryUUID,
              sizeof(uuid)))
      goto done;
   blob_copy_bytes(&blob, pipeline->binary_key, sizeof(pipeline->binary_key));
   uint32_t stages = blob_read_uint32(&blob);
   uint32_t groups = blob_read_uint32(&blob);
   pipeline->base.stages = blob_read_uint32(&blob);
   const uint32_t executable = blob_read_uint32(&blob);
   const uint32_t kernels_kind = hk_rt_per_raygen_kernels(dev)
                                    ? HK_RT_BINARY_RAYGEN_KERNELS
                                    : HK_RT_BINARY_MEGAKERNEL;
   if (blob.overrun ||
       (executable != HK_RT_BINARY_LIBRARY && executable != kernels_kind) ||
       (executable != HK_RT_BINARY_LIBRARY) ==
          !!(pipeline->base.flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) ||
       stages > size / sizeof(uint32_t) ||
       groups > size / sizeof(pipeline->groups[0]))
      goto done;
   blob_copy_bytes(&blob, &pipeline->stack_sizes,
                   sizeof(pipeline->stack_sizes));
   pipeline->stack_size = blob_read_uint32(&blob);
   pipeline->stages = calloc(stages, sizeof(pipeline->stages[0]));
   pipeline->groups = calloc(groups, sizeof(pipeline->groups[0]));
   if ((stages && !pipeline->stages) || (groups && !pipeline->groups)) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto done;
   }
   pipeline->stage_count = stages;
   pipeline->group_count = groups;
   blob_copy_bytes(&blob, pipeline->groups,
                   groups * sizeof(pipeline->groups[0]));
   if (blob.overrun)
      goto done;
   for (uint32_t i = 0; i < stages; ++i) {
      if (executable == HK_RT_BINARY_LIBRARY) {
         uint32_t bytes = blob_read_uint32(&blob);
         const void *nir_data = blob_read_bytes(&blob, bytes);
         if (blob.overrun)
            goto done;
         struct blob_reader nir_blob;
         blob_reader_init(&nir_blob, nir_data, bytes);
         nir_shader *nir = nir_deserialize(NULL, &agx_nir_options, &nir_blob);
         if (!nir || nir_blob.overrun || nir_blob.current != nir_blob.end) {
            ralloc_free(nir);
            goto done;
         }
         pipeline->stages[i] = hk_rt_stage_nir_create(nir);
         if (!pipeline->stages[i]) {
            ralloc_free(nir);
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto done;
         }
      } else {
         const uint32_t stage_val = blob_read_uint32(&blob);
         if (blob.overrun ||
             !mesa_shader_stage_is_rt((mesa_shader_stage)stage_val))
            goto done;
         pipeline->stages[i] =
            hk_rt_stage_nir_create_meta((mesa_shader_stage)stage_val);
         if (!pipeline->stages[i]) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto done;
         }
      }
   }
   if (!hk_rt_loaded_groups_valid(pipeline))
      goto done;
   if (executable == HK_RT_BINARY_MEGAKERNEL) {
      if (!dev->vk.shader_ops || !dev->vk.shader_ops->deserialize)
         goto done;
      struct vk_shader *shader = NULL;
      result = dev->vk.shader_ops->deserialize(
         &dev->vk, &blob, dev->vk.physical->properties.shaderBinaryVersion,
         alloc, &shader);
      if (result != VK_SUCCESS || !shader) {
         if (result == VK_SUCCESS)
            result = VK_ERROR_UNKNOWN;
         goto done;
      }
      pipeline->shader = container_of(shader, struct hk_api_shader, vk);
   } else if (executable == HK_RT_BINARY_RAYGEN_KERNELS) {
      uint32_t expected_raygen = 0;
      for (uint32_t i = 0; i < pipeline->group_count; ++i) {
         const struct hk_ray_tracing_group *g = &pipeline->groups[i];
         if (g->recursive_index != VK_SHADER_UNUSED_KHR &&
             pipeline->stages[g->recursive_index]->stage == MESA_SHADER_RAYGEN)
            expected_raygen++;
      }
      const uint32_t kernel_count = blob_read_uint32(&blob);
      if (blob.overrun || kernel_count != expected_raygen)
         goto done;
      if (kernel_count) {
         if (!dev->vk.shader_ops || !dev->vk.shader_ops->deserialize)
            goto done;
         pipeline->kernels = calloc(kernel_count, sizeof(*pipeline->kernels));
         if (!pipeline->kernels) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto done;
         }
         for (uint32_t i = 0; i < kernel_count; ++i) {
            const uint32_t handle = blob_read_uint32(&blob);
            struct vk_shader *shader = NULL;
            if (blob.overrun || !handle) {
               result = VK_ERROR_UNKNOWN;
               goto done;
            }
            result = dev->vk.shader_ops->deserialize(
               &dev->vk, &blob, dev->vk.physical->properties.shaderBinaryVersion,
               alloc, &shader);
            if (result != VK_SUCCESS || !shader) {
               if (result == VK_SUCCESS)
                  result = VK_ERROR_UNKNOWN;
               goto done;
            }
            pipeline->kernels[i].shader =
               container_of(shader, struct hk_api_shader, vk);
            pipeline->kernels[i].raygen_handle_index = handle;
            pipeline->kernel_count++;
         }
         /* Kernels stored before a biased sampler existed are having their
          * LOD-bias twins built in parallel. That is this pipeline's compile,
          * so help and wait for it, unless the application asked for none. */
         if (!(pipeline->base.flags &
               VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)) {
            for (uint32_t i = 0; i < kernel_count; ++i) {
               if (!hk_build_lod_bias_twin(dev, pipeline->kernels[i].shader)) {
                  result = VK_ERROR_OUT_OF_HOST_MEMORY;
                  goto done;
               }
            }
         }
      }
   }
   if (!blob.overrun && blob.current < blob.end) {
      pipeline->global_stack_stride = blob_read_uint32(&blob);
      if (executable == HK_RT_BINARY_RAYGEN_KERNELS) {
         for (uint32_t i = 0; i < pipeline->kernel_count; ++i) {
            if (!blob.overrun && blob.current < blob.end)
               pipeline->kernels[i].global_stack_stride =
                  blob_read_uint32(&blob);
            else
               pipeline->kernels[i].global_stack_stride =
                  pipeline->global_stack_stride;
         }
      }
   }
   result =
      blob.overrun || blob.current != blob.end ? VK_ERROR_UNKNOWN : VK_SUCCESS;
done:
   return result;
}

static VkResult
hk_rt_binary_deserialize(struct hk_device *dev,
                         struct hk_ray_tracing_pipeline *pipeline,
                         VkPipelineBinaryKHR binary,
                         const VkAllocationCallbacks *alloc)
{
   const VkPipelineBinaryDataInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR,
      .pipelineBinary = binary};
   VkPipelineBinaryKeyKHR key = {.sType =
                                    VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
   size_t size = 0;
   VkResult result = vk_common_GetPipelineBinaryDataKHR(
      hk_device_to_handle(dev), &info, &key, &size, NULL);
   if (result != VK_SUCCESS)
      return result;
   void *data = malloc(size);
   if (!data)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   result = vk_common_GetPipelineBinaryDataKHR(hk_device_to_handle(dev), &info,
                                               &key, &size, data);
   if (result == VK_SUCCESS) {
      uint8_t digest[BLAKE3_OUT_LEN];
      _mesa_blake3_compute(data, size, digest);
      if (key.keySize != sizeof(digest) ||
          memcmp(key.key, digest, sizeof(digest)))
         result = VK_ERROR_UNKNOWN;
      else
         result = hk_rt_binary_load(dev, pipeline, data, size, alloc);
   }
   free(data);
   return result;
}

/* The pipeline keeps a reference to its entry, which is what keeps it in a
 * weak cache such as the device's memory cache. */
static void
hk_rt_cache_insert(struct hk_device *dev, struct vk_pipeline_cache *cache,
                   const uint8_t *key, struct hk_ray_tracing_pipeline *pipeline)
{
   struct blob blob;
   blob_init(&blob);
   if (hk_rt_binary_serialize(dev, pipeline, &blob)) {
      struct vk_raw_data_cache_object *object = vk_raw_data_cache_object_create(
         &dev->vk, key, BLAKE3_OUT_LEN, blob.data, blob.size);
      if (object)
         pipeline->cache_object =
            vk_pipeline_cache_add_object(cache, &object->base);
   }
   blob_finish(&blob);
}

/* Group handles of a pipeline loaded from a cache. An executable keeps the
 * handles compiled into it. A library takes the handles an identical library
 * got on this device. On first use, try the serialized indices and use new
 * ones for conflicts. Imported groups always come from the live libraries. */
static bool
hk_rt_cache_loaded_handles(struct hk_device *dev,
                           struct hk_ray_tracing_pipeline *pipeline,
                           const VkRayTracingPipelineCreateInfoKHR *info)
{
   const VkPipelineCreateFlags2KHR flags = vk_rt_pipeline_create_flags(info);
   const uint32_t libs = info->pLibraryInfo ? info->pLibraryInfo->libraryCount : 0;
   uint32_t group_count = info->groupCount;
   for (uint32_t l = 0; l < libs; ++l) {
      VK_FROM_HANDLE(hk_ray_tracing_pipeline, lib,
                     info->pLibraryInfo->pLibraries[l]);
      if (!lib || __builtin_add_overflow(group_count, lib->group_count,
                                         &group_count))
         return false;
   }
   if (group_count != pipeline->group_count)
      return false;

   if (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) {
      simple_mtx_lock(&dev->rt_library_handles.lock);
      if (!hk_rt_library_handles_find_locked(dev, pipeline->binary_key,
                                             pipeline->groups, info->groupCount)) {
         if (!hk_rt_assign_handles_locked(dev, pipeline->groups, info)) {
            simple_mtx_unlock(&dev->rt_library_handles.lock);
            return false;
         }
         hk_rt_library_handles_record_locked(dev, pipeline->binary_key,
                                             pipeline->groups, info->groupCount);
      }
      simple_mtx_unlock(&dev->rt_library_handles.lock);
      uint32_t i = info->groupCount;
      for (uint32_t l = 0; l < libs; ++l) {
         VK_FROM_HANDLE(hk_ray_tracing_pipeline, lib,
                        info->pLibraryInfo->pLibraries[l]);
         for (uint32_t g = 0; g < lib->group_count; ++g)
            pipeline->groups[i++].handle = lib->groups[g].handle;
      }
   } else {
      hk_rt_reserve_fixed_handles(dev, pipeline->groups, info->groupCount);
   }
   return true;
}

static struct hk_ray_tracing_pipeline *
hk_rt_pipeline_alloc(struct hk_device *dev, VkPipelineCreateFlags2KHR flags,
                     struct vk_pipeline_layout *layout,
                     const VkAllocationCallbacks *pAllocator)
{
   struct hk_ray_tracing_pipeline *pipeline = vk_pipeline_zalloc(
      &dev->vk, &hk_ray_tracing_pipeline_ops,
      VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, flags, pAllocator,
      sizeof(*pipeline));
   if (pipeline && layout) {
      vk_pipeline_layout_ref(layout);
      pipeline->layout = layout;
   }
   return pipeline;
}

static VkResult
hk_create_ray_tracing_pipeline(
   struct hk_device *dev, struct vk_pipeline_cache *cache,
   const VkAllocationCallbacks *pAllocator,
   const VkRayTracingPipelineCreateInfoKHR *create_info,
   VkPipeline *out_pipeline)
{
   VK_FROM_HANDLE(vk_pipeline_layout, layout, create_info->layout);
   VkResult result;

   const VkPipelineCreateFlags2KHR flags =
      vk_rt_pipeline_create_flags(create_info);

   /* Keep the existing defensive ceiling before key construction or NIR
    * cloning. G17P and M5 advertise 31 levels; legacy generations three. */
   const uint32_t max_depth =
      (hk_gen1_rt_chip(&dev->dev) ||
       hk_agx3_as_format_for_chip(dev->dev.chip) == HK_AGX3_AS_FORMAT_M5) ?
         HK_G17P_MAX_REQUESTED_RAY_RECURSION_DEPTH : HK_MAX_RAY_RECURSION_DEPTH;
   if (create_info->maxPipelineRayRecursionDepth > max_depth)
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "maxPipelineRayRecursionDepth %u exceeds %u",
                       create_info->maxPipelineRayRecursionDepth, max_depth);

   struct hk_ray_tracing_pipeline *pipeline =
      hk_rt_pipeline_alloc(dev, flags, layout, pAllocator);
   if (!pipeline)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   const VkPipelineBinaryInfoKHR *binaries =
      vk_find_struct_const(create_info->pNext, PIPELINE_BINARY_INFO_KHR);
   if (hk_rt_binaries_native(dev) && binaries && binaries->binaryCount) {
      if (binaries->binaryCount != 1 || !binaries->pPipelineBinaries ||
          binaries->pPipelineBinaries[0] == VK_NULL_HANDLE) {
         result = VK_ERROR_UNKNOWN;
         goto fail;
      }
      result = hk_rt_binary_deserialize(
         dev, pipeline, binaries->pPipelineBinaries[0], pAllocator);
      if (result != VK_SUCCESS)
         goto fail;
      hk_rt_reserve_fixed_handles(dev, pipeline->groups, pipeline->group_count);
      *out_pipeline = vk_pipeline_to_handle(&pipeline->base);
      return VK_SUCCESS;
   }

   uint32_t total_stages = 0, total_groups = 0;
   result = hk_rt_validate_create_info(dev, create_info, &total_stages,
                                       &total_groups);
   if (result != VK_SUCCESS)
      goto fail;

   if (hk_rt_binaries_native(dev))
      hk_rt_pipeline_key(dev, create_info, pipeline->binary_key);

   uint8_t cache_key[BLAKE3_OUT_LEN];
   if (cache) {
      hk_rt_cache_key(dev, pipeline->binary_key, create_info, cache_key);
      struct vk_pipeline_cache_object *object = vk_pipeline_cache_lookup_object(
         cache, cache_key, sizeof(cache_key), &vk_raw_data_cache_object_ops,
         NULL);
      if (object) {
         const struct vk_raw_data_cache_object *data =
            container_of(object, struct vk_raw_data_cache_object, base);
         uint8_t binary_key[BLAKE3_OUT_LEN];
         memcpy(binary_key, pipeline->binary_key, sizeof(binary_key));
         result = hk_rt_binary_load(dev, pipeline, data->data,
                                    data->data_size, pAllocator);
         pipeline->cache_object = object;
         if (result == VK_SUCCESS &&
             !memcmp(binary_key, pipeline->binary_key, sizeof(binary_key)) &&
             hk_rt_cache_loaded_handles(dev, pipeline, create_info)) {
            *out_pipeline = vk_pipeline_to_handle(&pipeline->base);
            return VK_SUCCESS;
         }
         /* Not a usable entry: build the pipeline instead. */
         hk_ray_tracing_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         pipeline = hk_rt_pipeline_alloc(dev, flags, layout, pAllocator);
         if (!pipeline)
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         memcpy(pipeline->binary_key, binary_key, sizeof(binary_key));
      }
   }

   pipeline->stage_count = total_stages;
   pipeline->group_count = total_groups;

   if (pipeline->stage_count) {
      pipeline->stages =
         calloc(pipeline->stage_count, sizeof(*pipeline->stages));
      if (!pipeline->stages) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }
   }

   if (pipeline->group_count) {
      pipeline->groups =
         calloc(pipeline->group_count, sizeof(*pipeline->groups));
      if (!pipeline->groups) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }
   }

   result = hk_compile_ray_tracing_stages(dev, pipeline, create_info);
   if (result != VK_SUCCESS)
      goto fail;

   /* Libraries retain stage NIR, not a compiled megakernel.  Linking an
    * executable without a cache hit still requires backend compilation, even
    * with no new stages.  Refuse it before it takes any group handles.
    */
   if (!(flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) &&
       (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)) {
      result = VK_PIPELINE_COMPILE_REQUIRED;
      goto fail;
   }

   result = hk_init_ray_tracing_groups(dev, pipeline, create_info);
   if (result != VK_SUCCESS)
      goto fail;

   for (uint32_t i = 0; i < pipeline->stage_count; i++)
      pipeline->base.stages |= mesa_to_vk_shader_stage(
         pipeline->stages[i]->nir->info.stage);

   /* A library is a container of stages and groups; it is never executable and
    * compiling a megakernel for it would be wasted work. */
   if (!(flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR)) {
      result = hk_compile_ray_tracing_pipeline(dev, pipeline, create_info,
                                               pAllocator);
      if (result != VK_SUCCESS)
         goto fail;

      hk_rt_pipeline_release_stage_nir(pipeline);
   }

   if (cache)
      hk_rt_cache_insert(dev, cache, cache_key, pipeline);

   *out_pipeline = vk_pipeline_to_handle(&pipeline->base);
   return VK_SUCCESS;

fail:
   hk_ray_tracing_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateRayTracingPipelinesKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   VkPipelineCache pipelineCache, uint32_t createInfoCount,
   const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
   const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   if (!dev || (createInfoCount && (!pCreateInfos || !pPipelines)))
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   VkResult result = VK_SUCCESS;

   uint32_t i = 0;
   for (; i < createInfoCount; i++) {
      VkResult one = hk_create_ray_tracing_pipeline(
         dev,
         hk_rt_pipeline_cache(dev, pipelineCache,
                              vk_rt_pipeline_create_flags(&pCreateInfos[i])),
         pAllocator, pCreateInfos + i, pPipelines + i);

      if (one != VK_SUCCESS) {
         result = one;
         pPipelines[i] = VK_NULL_HANDLE;

         if (vk_rt_pipeline_create_flags(&pCreateInfos[i]) &
             VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            i++;
            break;
         }
      }
   }

   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   /* No work was deferred. Preserve failures and compile-required
    * results even when the caller supplied a deferred operation. */
   if (result == VK_SUCCESS && deferredOperation != VK_NULL_HANDLE)
      return VK_OPERATION_NOT_DEFERRED_KHR;

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetRayTracingShaderGroupHandlesKHR(VkDevice _device, VkPipeline _pipeline,
                                      uint32_t firstGroup, uint32_t groupCount,
                                      size_t dataSize, void *pData)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(vk_pipeline, vk_pipeline, _pipeline);
   if (!vk_pipeline || vk_pipeline->ops != &hk_ray_tracing_pipeline_ops)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   struct hk_ray_tracing_pipeline *pipeline =
      hk_pipeline_to_ray_tracing(vk_pipeline);

   if (firstGroup > pipeline->group_count ||
       groupCount > pipeline->group_count - firstGroup)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   size_t required_size = 0;
   if (__builtin_mul_overflow((size_t)groupCount,
                              (size_t)HK_RAY_TRACING_GROUP_HANDLE_SIZE,
                              &required_size) ||
       dataSize < required_size)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   if (groupCount && (!pData || !pipeline->groups))
      return vk_error(dev, VK_ERROR_UNKNOWN);

   uint8_t *data = pData;

   for (uint32_t i = 0; i < groupCount; i++) {
      hk_rt_write_group_handle(
         data + (size_t)i * HK_RAY_TRACING_GROUP_HANDLE_SIZE,
         pipeline->groups[firstGroup + i].handle);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
   VkDevice _device, VkPipeline _pipeline, uint32_t firstGroup,
   uint32_t groupCount, size_t dataSize, void *pData)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(vk_pipeline, vk_pipeline, _pipeline);
   if (!vk_pipeline || vk_pipeline->ops != &hk_ray_tracing_pipeline_ops)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   struct hk_ray_tracing_pipeline *pipeline =
      hk_pipeline_to_ray_tracing(vk_pipeline);

   if (firstGroup > pipeline->group_count ||
       groupCount > pipeline->group_count - firstGroup)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   size_t required_size = 0;
   if (__builtin_mul_overflow((size_t)groupCount, sizeof(uint32_t),
                              &required_size) ||
       dataSize < required_size)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   if (groupCount && (!pData || !pipeline->groups))
      return vk_error(dev, VK_ERROR_UNKNOWN);

   uint8_t *data = pData;

   for (uint32_t i = 0; i < groupCount; i++) {
      const uint32_t index = pipeline->groups[firstGroup + i].handle.index;
      memcpy(data + (size_t)i * sizeof(uint32_t), &index, sizeof(index));
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
hk_GetRayTracingShaderGroupStackSizeKHR(VkDevice _device, VkPipeline _pipeline,
                                        uint32_t group,
                                        VkShaderGroupShaderKHR groupShader)
{
   VK_FROM_HANDLE(vk_pipeline, vk_pipeline, _pipeline);
   if (!vk_pipeline || vk_pipeline->ops != &hk_ray_tracing_pipeline_ops)
      return 0;

   struct hk_ray_tracing_pipeline *pipeline =
      hk_pipeline_to_ray_tracing(vk_pipeline);

   if (group >= pipeline->group_count || !pipeline->groups)
      return 0;

   const struct hk_ray_tracing_group *g = pipeline->groups + group;
   uint32_t recursive_size = 0;

   if (g->recursive_index != VK_SHADER_UNUSED_KHR &&
       g->recursive_index < pipeline->stage_count && pipeline->stages &&
       pipeline->stages[g->recursive_index]) {
      switch (pipeline->stages[g->recursive_index]->stage) {
      case MESA_SHADER_RAYGEN:
         recursive_size = pipeline->stack_sizes.raygen;
         break;
      case MESA_SHADER_CLOSEST_HIT:
         recursive_size = pipeline->stack_sizes.closest_hit;
         break;
      case MESA_SHADER_MISS:
         recursive_size = pipeline->stack_sizes.miss;
         break;
      case MESA_SHADER_CALLABLE:
         recursive_size = pipeline->stack_sizes.callable;
         break;
      default:
         recursive_size = 0;
         break;
      }
   }

   return hk_rt_group_stack_size(&pipeline->stack_sizes, g, groupShader,
                                 recursive_size);
}
