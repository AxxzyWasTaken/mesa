/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Transform feedback with conservative overestimate rasterization captures the
 * primitive that the vertex stage writes, not its dilated polygon, and leaves
 * culling by gl_CullDistance to that primitive (issues #3622 and #3658). The
 * stages that do so hand on the patch index of tessellation (issue #3675), and
 * no more words than the hardware interpolates (issues #3763 and #3770). They
 * dilate by the pixels of the viewport that gl_ViewportIndex selects, and cut
 * what is outside of the framebuffer (issue #4143).
 *
 * The driver selects, compiles and launches the geometry stages. This file
 * replaces the GPU below it: each dispatch and the final draw run the NIR of
 * the bound stage on memory whose GPU address is its CPU address.
 */

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gallium/include/pipe/p_defines.h"
#include "poly/geometry.h"
#include "agx_abi.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_nir_lower_gs.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"

static VkResult sim_compile_meta_shader(
   struct hk_device *dev, const struct hk_internal_key *input,
   const struct poly_passthrough_gs_key *gs, struct hk_api_shader **out);
static void sim_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                         struct hk_shader *s, struct agx_grid grid,
                         struct agx_workgroup local_size);
static void sim_dispatch_usc(struct hk_device *dev, struct hk_cs *cs,
                             struct agx_shader_info *info, uint32_t usc,
                             struct agx_grid grid,
                             struct agx_workgroup local_size);
static uint64_t sim_upload_root(struct hk_cmd_buffer *cmd,
                                VkPipelineBindPoint bind_point);
static void sim_prefix_sum(uint64_t geometry_params);
static void sim_unroll_restart(const struct libagx_unroll_restart_args *args,
                               enum mesa_prim prim);
static void
sim_gs_setup_indirect(const struct libagx_gs_setup_indirect_args *args);
static void sim_increment_ia(uint64_t ia_vertices, uint64_t ia_prims,
                             uint64_t vs_invocations, uint64_t c_prims,
                             uint64_t c_inv, uint64_t draw, enum mesa_prim prim,
                             unsigned verts_per_patch);

#undef libagx_prefix_sum_geom
#undef libagx_unroll_restart_struct
#undef libagx_gs_setup_indirect_struct
#undef libagx_increment_ia
#define libagx_prefix_sum_geom(cmd, grid, barrier, p) sim_prefix_sum(p)
#define libagx_unroll_restart_struct(cmd, grid, barrier, args, mode)           \
   sim_unroll_restart(&(args), poly_uncompact_prim(mode))
#define libagx_gs_setup_indirect_struct(cmd, grid, barrier, args)              \
   sim_gs_setup_indirect(&(args))
#define libagx_increment_ia(cmd, grid, barrier, ...)                           \
   sim_increment_ia(__VA_ARGS__)
#define hk_compile_meta_shader              sim_compile_meta_shader
#define hk_dispatch_with_local_size         sim_dispatch
#define hk_dispatch_with_usc                sim_dispatch_usc
#define hk_upload_usc_words(cmd, s, linked) ((void)(s), 0)
#define hk_reserve_scratch(cmd, cs, s)      ((void)(s))
#define hk_cmd_buffer_upload_root           sim_upload_root
#include "../hk_cmd_draw.c"
#undef hk_compile_meta_shader

#include "hk_nir_eval_test.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* Shader code needs a mapping but is not run. */
static struct {
   struct agx_bo bo;
   struct agx_va va;
} code[256];
static unsigned code_count;

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   CHECK(code_count < ARRAY_SIZE(code));
   const size_t size_B = ALIGN_POT(MAX2(size, 1), 4096);
   struct agx_bo *bo = &code[code_count].bo;
   code[code_count].va = (struct agx_va){
      .addr = dev->shader_base + (code_count + 1) * UINT64_C(0x100000),
      .size_B = size_B,
   };
   *bo = (struct agx_bo){
      .dev = dev,
      .va = &code[code_count].va,
      .size = size_B,
      ._map = calloc(1, size_B),
   };
   CHECK(bo->_map);
   p_atomic_set(&bo->refcnt, 2);
   code_count++;
   return bo;
}

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return __wrap_agx_bo_create(&dev->dev, size, 0, 0, NULL);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

/* What the vertex stage writes. */
struct sim_vertex {
   float pos[4];
   float dist[8];
   float var[4];
   float psiz;
   uint32_t prim;     /* VARYING_SLOT_PRIMITIVE_ID */
   uint32_t index[3]; /* POLY_VERTEX_INDEX_SLOT */
   uint32_t layer, viewport;
   float more[31][4]; /* VARYING_SLOT_VAR1 to VARYING_SLOT_VAR31 */
};

/* The interface of the last vertex stage. */
struct sim_stage {
   uint64_t outputs;
   unsigned clips, culls;
   bool xfb;
   uint8_t comps[32]; /* of each user output, 0: a vec4 */
};

static unsigned
sim_slot_comps(const struct sim_stage *stage, unsigned slot)
{
   if (slot >= VARYING_SLOT_VAR0 && slot <= VARYING_SLOT_VAR31)
      return stage->comps[slot - VARYING_SLOT_VAR0] ?: 4;
   return slot == VARYING_SLOT_PSIZ || slot == VARYING_SLOT_PRIMITIVE_ID ||
                slot == VARYING_SLOT_LAYER || slot == VARYING_SLOT_VIEWPORT
             ? 1
             : 4;
}

/* Compiling a stage takes most of the time of this test, so the tests share
 * this interface where they can. A slot holds clip and cull distances. */
static const struct sim_stage captured_stage = {
   .outputs = VARYING_BIT_POS | VARYING_BIT_VAR(0) | VARYING_BIT_CLIP_DIST0 |
              VARYING_BIT_CLIP_DIST1,
   .clips = 3,
   .culls = 3,
   .xfb = true,
};

struct sim_draw {
   enum VkPrimitiveTopology topology;
   const struct sim_vertex *verts;
   unsigned count, instances;
   const uint16_t *indices;
   struct sim_stage vs;
   bool conservative, provoking_last;
   bool capture; /* transform feedback is active */
   unsigned xfb_size;
   uint64_t flat, per_vertex;
   bool primitive_id; /* the fragment shader reads gl_PrimitiveID */
   bool folded_gs;
   unsigned viewport; /* the one of size VIEW. Those before it are tiny. */

   /* A geometry shader of the application. The query of its stream is then the
    * only one. */
   struct hk_api_shader *app_gs;
};

#define VIEW     64
#define XFB_SIZE 8192
#define XFB_FILL 0xa5

struct sim_pixels {
   uint64_t row[VIEW];
};

struct sim_result {
   /* Triangles that the rasterizer gets, before culling. */
   struct sim_vertex tri[1024][3];
   unsigned tris;
   unsigned clips, culls;

   uint8_t xfb[XFB_SIZE];
   uint32_t xfb_offset;
   uint64_t written, needed, generated;
   uint64_t gs_invocations, gs_primitives, clip_invocations, clip_primitives;

   /* The vertices that PerVertexKHR inputs are read from. */
   const uint8_t *vertex_buffer;
   uint64_t vertex_outputs;
   unsigned vertex_stride_B;
};

/* A geometry stage as the driver compiled it, with the NIR of its variants. */
struct sim_gs {
   struct hk_api_shader *obj;
   hk_internal_builder_t builder;
   nir_shader *nir[HK_GS_VARIANTS];
};

#define POOL_SIZE (4u << 20)
#define HEAP_SIZE (1u << 20)

static struct sim {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   struct hk_api_shader *vs, *tes, *app_gs, *mesh, *fs;
   uint8_t *mem;
   struct agx_bo heap;
   struct agx_va heap_va;

   struct sim_gs gs[64];
   unsigned gs_count;

   const struct sim_draw *draw;
   struct sim_vertex *out;
} *sim;

static void
sim_optimize(nir_shader *s)
{
   bool progress;
   NIR_PASS(_, s, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, s, nir_lower_global_vars_to_local);
   NIR_PASS(_, s, nir_split_array_vars, nir_var_function_temp);
   NIR_PASS(_, s, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp, UINT32_MAX);
   NIR_PASS(_, s, nir_lower_alu_to_scalar, NULL, NULL);
   do {
      progress = false;
      NIR_PASS(progress, s, nir_lower_vars_to_ssa);
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_cse);
      NIR_PASS(progress, s, nir_opt_dead_cf);
      NIR_PASS(progress, s, nir_opt_dce);
   } while (progress);
   nir_index_ssa_defs(nir_shader_get_entrypoint(s));
}

/* Compile the stage as the driver does and keep the NIR of its variants. */
static VkResult
sim_compile_meta_shader(struct hk_device *dev,
                        const struct hk_internal_key *input,
                        const struct poly_passthrough_gs_key *key,
                        struct hk_api_shader **out)
{
   VkResult result = hk_compile_meta_shader(dev, input, key, out);
   CHECK(result == VK_SUCCESS);

   CHECK(sim->gs_count < ARRAY_SIZE(sim->gs));
   struct sim_gs *gs = &sim->gs[sim->gs_count++];
   gs->obj = *out;
   gs->builder = input->builder;

   const bool conservative = input->key[0] == HK_META_GS_CONSERVATIVE;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      conservative ? "hk_conservative_defer" : NULL);
   input->builder(&b, key);
   const unsigned gs_vertices_out = b.shader->info.gs.vertices_out;
   sim_optimize(b.shader);

   struct poly_gs_info info;
   nir_shader **nir = gs->nir;
   nir[HK_GS_VARIANT_MAIN] = b.shader;
   CHECK(hk_nir_lower_gs_ex(
      b.shader, &nir[HK_GS_VARIANT_COUNT], &nir[HK_GS_VARIANT_RAST],
      conservative ? NULL : &nir[HK_GS_VARIANT_RAST_SW],
      &nir[HK_GS_VARIANT_PRE], &info, NULL, HK_GS_RAY_QUERY_NONE,
      hk_gs_side_effects_mode(dev->dev.chip), NULL, false));
   if (conservative) {
      hk_nir_conservative_expand_outputs(nir[HK_GS_VARIANT_RAST], key,
                                         gs_vertices_out);
      nir[HK_GS_VARIANT_RAST_SW] =
         nir_shader_clone(NULL, nir[HK_GS_VARIANT_RAST]);
      CHECK(nir[HK_GS_VARIANT_RAST_SW]);
   }
   const struct poly_gs_info *compiled = &hk_count_gs_variant(gs->obj)->info.gs;
   CHECK(info.shape == compiled->shape && info.mode == compiled->mode);
   CHECK(info.max_indices == compiled->max_indices);
   CHECK(info.count_words == compiled->count_words);
   CHECK(info.xfb == compiled->xfb);

   if (hk_rast_sw_gs_variant(gs->obj)->compiled) {
      nir_shader *rast_sw = nir[HK_GS_VARIANT_RAST_SW];
      const struct hk_shader *s = hk_rast_sw_gs_variant(gs->obj);
      CHECK(rast_sw->info.outputs_written == s->b.info.outputs);
      /* The stage after it relies on the sizes of its outputs. */
      u_foreach_bit64(slot, key->outputs) {
         if (slot >= VARYING_SLOT_VAR0) {
            CHECK(s->info.output_components[slot] ==
                  key->output_components[slot]);
         }
      }
      hk_nir_lower_gs_rast_sw(rast_sw,
                              hk_root_descriptor_offset(draw.conservative_vp));
   }

   for (unsigned v = 0; v < HK_GS_VARIANTS; ++v) {
      if (nir[v])
         sim_optimize(nir[v]);
   }
   return VK_SUCCESS;
}

static nir_shader *
sim_nir(const struct hk_shader *s)
{
   for (unsigned i = 0; i < sim->gs_count; ++i) {
      for (unsigned v = 0; v < HK_GS_VARIANTS; ++v) {
         if (s == &sim->gs[i].obj->variants[v]) {
            CHECK(s->compiled);
            return sim->gs[i].nir[v];
         }
      }
   }
   CHECK(!"unknown program");
   return NULL;
}

static bool
is_conservative(const struct hk_api_shader *gs)
{
   for (unsigned i = 0; i < sim->gs_count; ++i) {
      if (gs == sim->gs[i].obj)
         return sim->gs[i].builder == hk_nir_passthrough_gs_conservative;
   }
   return false;
}

static void *
sim_ptr(uint64_t addr, size_t size, bool write)
{
   static uint64_t null[4];
   if (addr >= AGX_ZERO_PAGE_ADDRESS &&
       addr < AGX_SCRATCH_PAGE_ADDRESS + AGX_ZERO_PAGE_SIZE) {
      CHECK(!write || addr >= AGX_SCRATCH_PAGE_ADDRESS);
      memset(null, 0, sizeof(null));
      return null;
   }

   const uint64_t base = (uintptr_t)sim->mem;
   CHECK(addr >= base && size <= POOL_SIZE && addr - base <= POOL_SIZE - size);
   return (void *)(uintptr_t)addr;
}

static float *
sim_slot(struct sim_vertex *v, unsigned slot)
{
   switch (slot) {
   case VARYING_SLOT_POS:
      return v->pos;
   case VARYING_SLOT_CLIP_DIST0:
      return v->dist;
   case VARYING_SLOT_CLIP_DIST1:
      return v->dist + 4;
   case VARYING_SLOT_CULL_DIST0:
      return v->dist + sim->draw->vs.clips;
   case VARYING_SLOT_CULL_DIST1:
      return v->dist + sim->draw->vs.clips + 4;
   case VARYING_SLOT_VAR0:
      return v->var;
   case VARYING_SLOT_PSIZ:
      return &v->psiz;
   case VARYING_SLOT_PRIMITIVE_ID:
      return (float *)&v->prim;
   case POLY_VERTEX_INDEX_SLOT:
      return (float *)v->index;
   case VARYING_SLOT_LAYER:
      return (float *)&v->layer;
   case VARYING_SLOT_VIEWPORT:
      return (float *)&v->viewport;
   default:
      if (slot >= VARYING_SLOT_VAR1 && slot <= VARYING_SLOT_VAR31)
         return v->more[slot - VARYING_SLOT_VAR1];
      return NULL;
   }
}

static bool
sim_intrinsic(struct hk_eval_env *env, nir_intrinsic_instr *intr)
{
   const struct hk_root_descriptor_table *root = env->data;
   uint64_t *def = nir_intrinsic_infos[intr->intrinsic].has_dest
                      ? env->ssa[intr->def.index]
                      : NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_root_agx:
      def[0] = (uintptr_t)root;
      return true;
   case nir_intrinsic_load_vertex_param_buffer_poly:
      def[0] = root->draw.vertex_params;
      return true;
   case nir_intrinsic_load_geometry_param_buffer_poly:
      def[0] = root->draw.geometry_params;
      return true;
   case nir_intrinsic_load_provoking_last:
      def[0] = root->draw.provoking == 2 ? ~0u : 0;
      return true;
   case nir_intrinsic_load_vertex_id:
      def[0] = env->gid[0];
      return true;
   case nir_intrinsic_load_instance_id:
      def[0] = env->gid[1];
      return true;
   case nir_intrinsic_ro_to_rw_poly:
      def[0] = hk_eval_read_ssa(env, intr->src[0].ssa, 0);
      if (def[0] >= AGX_ZERO_PAGE_ADDRESS &&
          def[0] < AGX_ZERO_PAGE_ADDRESS + AGX_ZERO_PAGE_SIZE)
         def[0] += AGX_SCRATCH_PAGE_ADDRESS - AGX_ZERO_PAGE_ADDRESS;
      return true;

   /* As hk_nir_lower_descriptors() lowers it. */
   case nir_intrinsic_load_stat_query_address_poly: {
      const unsigned query = nir_intrinsic_base(intr);
      const uint32_t flags = root->draw.pipeline_stats_flags;
      const uint32_t bit =
         query == PIPE_STAT_QUERY_GS_INVOCATIONS
            ? VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT
         : query == PIPE_STAT_QUERY_GS_PRIMITIVES
            ? VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT
         : query == PIPE_STAT_QUERY_C_INVOCATIONS
            ? VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT
            : VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT;
      const bool gs = query == PIPE_STAT_QUERY_GS_INVOCATIONS ||
                      query == PIPE_STAT_QUERY_GS_PRIMITIVES;
      def[0] =
         (flags & bit) && (!gs || root->draw.api_gs)
            ? root->draw.pipeline_stats + 8 * util_bitcount(flags & (bit - 1))
            : AGX_SCRATCH_PAGE_ADDRESS;
      return true;
   }

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      const unsigned size = intr->def.bit_size / 8;
      const uint8_t *src = sim_ptr(hk_eval_read_ssa(env, intr->src[0].ssa, 0),
                                   size * intr->def.num_components, false);
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         def[c] = 0;
         memcpy(&def[c], src + c * size, size);
      }
      return true;
   }
   case nir_intrinsic_store_global: {
      const nir_def *value = intr->src[0].ssa;
      const unsigned size = value->bit_size / 8;
      uint8_t *dst = sim_ptr(hk_eval_read_ssa(env, intr->src[1].ssa, 0),
                             size * value->num_components, true);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         const uint64_t word = hk_eval_read_ssa(env, intr->src[0].ssa, c);
         memcpy(dst + c * size, &word, size);
      }
      return true;
   }
   case nir_intrinsic_global_atomic: {
      CHECK(nir_intrinsic_atomic_op(intr) == nir_atomic_op_iadd);
      CHECK(intr->def.bit_size == 32);
      uint32_t *dst = sim_ptr(hk_eval_read_ssa(env, intr->src[0].ssa, 0),
                              sizeof(uint32_t), true);
      def[0] = *dst;
      *dst += hk_eval_read_ssa(env, intr->src[1].ssa, 0);
      return true;
   }
   case nir_intrinsic_store_output: {
      CHECK(sim->out);
      float *slot =
         sim_slot(sim->out, nir_intrinsic_io_semantics(intr).location +
                               hk_eval_read_ssa(env, intr->src[1].ssa, 0));
      CHECK(slot);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         slot[nir_intrinsic_component(intr) + c] =
            hk_eval_u2f(hk_eval_read_ssa(env, intr->src[0].ssa, c));
      }
      return true;
   }
   default:
      return false;
   }
}

static void
sim_run(nir_shader *s, uint64_t root, unsigned x, unsigned y)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   struct hk_eval_env env = {
      .ssa = calloc(impl->ssa_alloc + 1, sizeof(uint64_t[4])),
      .num_ssa = impl->ssa_alloc + 1,
      .gid = {x, y, 0},
      .intrinsic = sim_intrinsic,
      .data = (void *)(uintptr_t)root,
   };
   CHECK(env.ssa && root);
   nir_block *prev = NULL;
   hk_eval_cf_list(&env, &impl->body, &prev);
   free(env.ssa);
}

/* What the software vertex stage leaves in the components it does not write. */
#define SIM_UNWRITTEN 0x7fc0deadu

/* The software vertex stage: one invocation per index, with every output in a
 * compacted vec4 slot. */
static void
sim_vertex_stage(const struct hk_root_descriptor_table *root,
                 struct agx_grid grid)
{
   const struct sim_draw *draw = sim->draw;
   const struct poly_vertex_params *vp =
      sim_ptr(root->draw.vertex_params, sizeof(*vp), false);
   CHECK(grid.count[0] == draw->count && grid.count[1] == draw->instances);
   CHECK(vp->outputs == draw->vs.outputs);

   const unsigned slots = util_bitcount64(vp->outputs);
   for (unsigned i = 0; i < draw->count * draw->instances; ++i) {
      const unsigned id = i % draw->count;
      const unsigned vertex = draw->indices ? draw->indices[id] : id;
      struct sim_vertex v = draw->verts[vertex];
      /* Tell the instances apart. */
      v.var[3] += 100.0f * (i / draw->count);
      unsigned el = i * slots;
      u_foreach_bit64(slot, vp->outputs) {
         uint32_t *out = sim_ptr(vp->output_buffer + 16 * el++, 16, true);
         const unsigned comps = sim_slot_comps(&draw->vs, slot);
         memcpy(out, sim_slot(&v, slot), 4 * comps);
         for (unsigned c = comps; c < 4; ++c)
            out[c] = SIM_UNWRITTEN;
      }
   }
}

static void
sim_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs *cs, struct hk_shader *s,
             struct agx_grid grid, struct agx_workgroup local_size)
{
   if (agx_is_indirect(grid)) {
      CHECK(grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL);
      memcpy(grid.count, sim_ptr(grid.ptr, sizeof(grid.count), false),
             sizeof(grid.count));
   }

   const uint64_t root = cmd->state.gfx.root;
   if (s == &sim->vs->variants[HK_VS_VARIANT_SW]) {
      sim_vertex_stage((const void *)(uintptr_t)root, grid);
      return;
   }

   nir_shader *nir = sim_nir(s);
   sim->out = NULL;
   for (unsigned y = 0; y < grid.count[1]; ++y) {
      for (unsigned x = 0; x < grid.count[0]; ++x)
         sim_run(nir, root, x, y);
   }
}

static void
sim_dispatch_usc(struct hk_device *dev, struct hk_cs *cs,
                 struct agx_shader_info *info, uint32_t usc,
                 struct agx_grid grid, struct agx_workgroup local_size)
{
   sim_dispatch(&sim->cmd, cs, container_of(info, struct hk_shader, b.info),
                grid, local_size);
}

static uint64_t
sim_upload_root(struct hk_cmd_buffer *cmd, VkPipelineBindPoint bind_point)
{
   CHECK(bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS);
   return hk_pool_upload(cmd, &cmd->state.gfx.descriptors.root,
                         sizeof(cmd->state.gfx.descriptors.root), 64);
}

static void
sim_prefix_sum(uint64_t geometry_params)
{
   const struct poly_geometry_params *p =
      sim_ptr(geometry_params, sizeof(*p), false);
   CHECK(p->count_buffer_stride == 4);
   uint32_t *count = sim_ptr(p->count_buffer, p->input_primitives * 4, true);
   for (unsigned i = 1; i < p->input_primitives; ++i)
      count[i] += count[i - 1];
}

static uint32_t
sim_heap_alloc(uint64_t addr, uint32_t size_B)
{
   struct poly_heap *heap = sim_ptr(addr, sizeof(*heap), true);
   const uint32_t offset = heap->bottom * POLY_HEAP_UNIT_B;
   CHECK(size_B <= heap->size - offset);
   heap->bottom += DIV_ROUND_UP(size_B, POLY_HEAP_UNIT_B);
   return offset;
}

/* libagx_unroll_restart(), for strips of one triangle as the capture emits. */
static void
sim_unroll_restart(const struct libagx_unroll_restart_args *args,
                   enum mesa_prim prim)
{
   const uint32_t *in = sim_ptr(args->in_draw, 20, false);
   uint32_t *out = sim_ptr(args->out_draw, 20, true);
   CHECK(prim == MESA_PRIM_TRIANGLE_STRIP && args->index_size_log2 == 2);
   CHECK(in[2] + in[0] <= args->index_buffer_size_el);

   const uint32_t *index =
      sim_ptr(args->index_buffer + 4 * in[2], 4 * in[0], false);
   const uint32_t offset = sim_heap_alloc(args->heap, 4 * in[0]);
   uint32_t *list = sim_ptr(hk_heap_base(&sim->cmd) + offset, 4 * in[0], true);
   unsigned count = 0, length = 0;
   for (unsigned i = 0; i < in[0]; ++i) {
      if (index[i] == args->restart_index) {
         CHECK(length == 0 || length == 3);
         length = 0;
         continue;
      }
      list[count++] = index[i];
      length++;
   }
   CHECK(count % 3 == 0);
   memcpy(out, ((uint32_t[]){count, in[1], offset / 4, in[3], in[4]}), 20);
}

/* libagx_gs_setup_indirect() */
static void
sim_gs_setup_indirect(const struct libagx_gs_setup_indirect_args *args)
{
   const uint32_t *draw = sim_ptr(args->draw, 20, false);
   struct poly_vertex_params *vp = sim_ptr(args->vp, sizeof(*vp), true);
   struct poly_geometry_params *p = sim_ptr(args->p, sizeof(*p), true);
   CHECK(!args->is_prefix_summing && args->index_size_B == 4);
   CHECK(args->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED);

   poly_vertex_params_set_draw(vp, draw[0], draw[1]);
   poly_geometry_params_set_draw(p, args->prim, args->shape, args->max_indices,
                                 draw[0], draw[1]);
   vp->index_buffer = args->index_buffer + 4 * draw[2];
   vp->index_buffer_range_el = args->index_buffer_range_el - draw[2];

   const uint64_t base = hk_heap_base(&sim->cmd);
   vp->outputs = args->vs_outputs;
   vp->output_buffer =
      base + sim_heap_alloc(args->heap, draw[0] * draw[1] * 16 *
                                           util_bitcount64(args->vs_outputs));
   const uint32_t index_offset =
      sim_heap_alloc(args->heap, 4 * p->input_primitives * args->max_indices);
   p->draw.first_index = index_offset / 4;
   p->output_index_buffer = base + index_offset;
}

/* libagx_increment_ia(), which counts what a geometry stage reads. */
static void
sim_increment_ia(uint64_t ia_vertices, uint64_t ia_prims,
                 uint64_t vs_invocations, uint64_t c_prims, uint64_t c_inv,
                 uint64_t draw, enum mesa_prim prim, unsigned verts_per_patch)
{
   CHECK(ia_vertices == AGX_SCRATCH_PAGE_ADDRESS);
   CHECK(vs_invocations == AGX_SCRATCH_PAGE_ADDRESS);
   const uint32_t *args = sim_ptr(draw, 8, false);
   const uint32_t prims =
      u_decomposed_prims_for_vertices(prim, args[0]) * args[1];
   const uint64_t counters[] = {ia_prims, c_prims, c_inv};
   for (unsigned i = 0; i < ARRAY_SIZE(counters); ++i)
      *(uint32_t *)sim_ptr(counters[i], sizeof(uint32_t), true) += prims;
}

static struct hk_api_shader *
sim_shader(mesa_shader_stage stage, unsigned variants)
{
   struct hk_api_shader *s = calloc(
      1, sizeof(struct hk_api_shader) + variants * sizeof(struct hk_shader));
   CHECK(s);
   s->vk.stage = stage;
   return s;
}

static void
sim_init(enum agx_chip chip)
{
   sim = calloc(1, sizeof(*sim));
   CHECK(sim);
   sim->mem = calloc(1, POOL_SIZE);
   CHECK(sim->mem);

   struct hk_instance *instance = &sim->instance;
   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   struct hk_physical_device *pdev = &sim->pdev;
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   struct hk_device *dev = &sim->dev;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.geometryShader = true;
   dev->vk.enabled_features.transformFeedback = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);
   CHECK(hk_init_internal_shaders(&dev->kernels) == VK_SUCCESS);
   u_rwlock_init(&dev->shader_binary_cache.lock);

   sim->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   sim->pool.vk.base.device = &dev->vk;
   sim->pool.vk.alloc = *vk_default_allocator();

   sim->vs = sim_shader(MESA_SHADER_VERTEX, HK_VS_VARIANTS);
   sim->tes = sim_shader(MESA_SHADER_TESS_EVAL, HK_VS_VARIANTS);
   sim->app_gs = sim_shader(MESA_SHADER_GEOMETRY, HK_GS_VARIANTS);
   sim->mesh = sim_shader(MESA_SHADER_MESH, HK_MESH_VARIANTS);
   sim->fs = sim_shader(MESA_SHADER_FRAGMENT, 1);
}

static void
sim_fini(void)
{
   for (unsigned i = 0; i < sim->gs_count; ++i) {
      for (unsigned v = 0; v < HK_GS_VARIANTS; ++v)
         ralloc_free(sim->gs[i].nir[v]);
   }
   hk_shader_binary_cache_finish(&sim->dev);
   hk_destroy_internal_shaders(&sim->dev, &sim->dev.kernels, false);
   hk_destroy_internal_shaders(&sim->dev, &sim->dev.prolog_epilog, true);
   for (unsigned i = 0; i < code_count; ++i)
      free(code[i].bo._map);
   code_count = 0;
   free(sim->vs);
   free(sim->tes);
   free(sim->app_gs);
   free(sim->mesh);
   free(sim->fs);
   free(sim->mem);
   free(sim);
   sim = NULL;
}

/* One transform feedback buffer: gl_Position, both distance slots, VAR0. */
static const uint8_t xfb_slots[] = {
   VARYING_SLOT_POS,
   VARYING_SLOT_CLIP_DIST0,
   VARYING_SLOT_CLIP_DIST1,
   VARYING_SLOT_VAR0,
};
#define XFB_STRIDE (16 * ARRAY_SIZE(xfb_slots))

static void
sim_set_stage(struct hk_shader *s, const struct sim_stage *stage)
{
   s->compiled = true;
   s->b.info.outputs = stage->outputs;
   s->info.clip_distance_array_size = stage->clips;
   s->info.cull_distance_array_size = stage->culls;
   memset(s->info.output_components, 0, sizeof(s->info.output_components));
   u_foreach_bit64(slot, stage->outputs)
      s->info.output_components[slot] = sim_slot_comps(stage, slot);

   nir_xfb_info *xfb = &s->info.xfb_info;
   memset(xfb, 0, nir_xfb_info_size(ARRAY_SIZE(xfb_slots)));
   s->info.xfb_stride[0] = 0;
   if (!stage->xfb)
      return;

   s->info.xfb_stride[0] = XFB_STRIDE / 4;
   xfb->buffers_written = 1;
   xfb->streams_written = 1;
   xfb->buffers[0].stride = XFB_STRIDE;
   for (unsigned i = 0; i < ARRAY_SIZE(xfb_slots); ++i) {
      if (!(stage->outputs & BITFIELD64_BIT(xfb_slots[i])))
         continue;
      xfb->outputs[xfb->output_count++] = (nir_xfb_output_info){
         .offset = 16 * i,
         .location = xfb_slots[i],
         .component_mask =
            nir_component_mask(sim_slot_comps(stage, xfb_slots[i])),
      };
      xfb->buffers[0].varying_count++;
   }
}

/* A new command buffer with nothing bound. */
static void
sim_reset(void)
{
   struct hk_cmd_buffer *cmd = &sim->cmd;
   memset(cmd, 0, sizeof(*cmd));
   memset(&sim->cs, 0, sizeof(sim->cs));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &sim->dev.vk;
   cmd->vk.pool = &sim->pool.vk;
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->uploader.main.bos);
   list_inithead(&cmd->uploader.usc.bos);
   list_inithead(&cmd->uploader.root.bos);
   list_inithead(&cmd->control_streams);
   cmd->uploader.main.map = sim->mem;
   cmd->uploader.main.base = (uintptr_t)sim->mem;
   cmd->uploader.main.capacity = POOL_SIZE;

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->vi = &cmd->state.gfx._dynamic_vi;
   dyn->ms.sample_locations = &cmd->state.gfx._dynamic_sl;
   dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){.width = VIEW, .height = VIEW};
   cmd->state.gfx.render.cr.width = VIEW;
   cmd->state.gfx.render.cr.height = VIEW;
   cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = sim->vs;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = sim->fs;

   /* A geometry heap that this command buffer has already emptied. */
   sim->heap_va.addr = hk_pool_alloc(cmd, HEAP_SIZE, 64).gpu;
   sim->heap.va = &sim->heap_va;
   const struct poly_heap heap = {
      .base = sim->heap_va.addr,
      .size = HEAP_SIZE,
   };
   sim->dev.heap_slots[0] = &sim->heap;
   sim->dev.heap_slot_bytes[0] = HEAP_SIZE;
   sim->dev.rodata.heap = hk_pool_upload(cmd, &heap, sizeof(heap), 64);
   cmd->heap_slot_assigned = true;
   cmd->uses_heap = true;
}

static void
sim_set_reads_primitive_id(bool read)
{
   hk_any_variant(sim->fs)->info.fs.reads_primitive_id = read;
}

static void
sim_set_conservative(bool enable)
{
   sim->cmd.vk.dynamic_graphics_state.rs.conservative_mode =
      enable ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
             : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
}

/* Every dynamic state and shader may have changed since the last draw. */
static void
sim_select(void)
{
   struct hk_cmd_buffer *cmd = &sim->cmd;
   memset(cmd->vk.dynamic_graphics_state.dirty, 0xff,
          sizeof(cmd->vk.dynamic_graphics_state.dirty));
   hk_handle_passthrough_gs(cmd, (struct agx_draw){0});
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
}

/* The vertices of the final draw, in strips or lists, as triangles. */
static void
sim_rasterize(struct agx_draw draw, struct sim_result *r)
{
   struct hk_cmd_buffer *cmd = &sim->cmd;
   const struct hk_shader *hw = hk_bound_hw_vs(&cmd->state.gfx);
   const enum mesa_prim prim = hk_rast_prim(cmd);
   if (sim->draw->conservative &&
       (sim->dev.dev.chip == AGX_CHIP_G18G ||
        sim->dev.dev.chip == AGX_CHIP_G17G)) {
      CHECK(hw->b.info.scratch_size == 0);
   }
   nir_shader *nir = sim_nir(hw);
   if (agx_is_indirect(draw.b)) {
      const uint32_t *args = sim_ptr(draw.b.ptr, 20, false);
      CHECK(draw.indexed && args[3] == 0 && args[4] == 0);
      draw.b = agx_3d(args[0], args[1], 1);
      draw.start = args[2];
   }
   CHECK(prim == MESA_PRIM_TRIANGLES || prim == MESA_PRIM_TRIANGLE_STRIP);

   r->clips = hw->info.clip_distance_array_size;
   r->culls = hw->info.cull_distance_array_size;
   if (draw.indexed)
      CHECK(draw.index_size == AGX_INDEX_SIZE_U32);

   for (unsigned instance = 0; instance < draw.b.count[1]; ++instance) {
      struct sim_vertex window[3];
      unsigned length = 0;
      for (unsigned i = 0; i < draw.b.count[0]; ++i) {
         uint32_t id = i;
         if (draw.indexed) {
            memcpy(&id,
                   sim_ptr(draw.index_buffer + 4 * (draw.start + i), 4, false),
                   4);
            if (id == UINT32_MAX) {
               length = 0;
               continue;
            }
         }

         struct sim_vertex v = {0};
         sim->out = &v;
         sim_run(nir, cmd->state.gfx.root, id, instance);
         window[MIN2(length, 2)] = v;
         if (++length < 3)
            continue;

         CHECK(r->tris < ARRAY_SIZE(r->tri));
         memcpy(r->tri[r->tris++], window, sizeof(window));
         if (prim == MESA_PRIM_TRIANGLES)
            length = 0;
         window[0] = window[1];
         window[1] = window[2];
      }
   }
}

#define SIM_STATS                                                              \
   (VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT |              \
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT |               \
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |                     \
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)

static void
sim_run_draw(const struct sim_draw *in, struct sim_result *r)
{
   struct hk_cmd_buffer *cmd = &sim->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   sim_reset();
   sim->draw = in;
   sim_set_stage(&sim->vs->variants[HK_VS_VARIANT_SW], &in->vs);
   hk_any_variant(sim->fs)->info.fs.interp.flat = in->flat;
   hk_any_variant(sim->fs)->info.fs.per_vertex_inputs = in->per_vertex;
   sim_set_reads_primitive_id(in->primitive_id);
   dyn->ia.primitive_topology = in->topology;
   sim_set_conservative(in->conservative);
   gfx->folded_gs = in->folded_gs;
   dyn->vp.viewport_count = in->viewport + 1;
   dyn->vp.viewports[in->viewport] = dyn->vp.viewports[0];
   for (unsigned i = 0; i < in->viewport; ++i)
      dyn->vp.viewports[i] = (VkViewport){.width = 0.001f, .height = 0.001f};

   struct agx_ptr xfb = hk_pool_alloc(cmd, XFB_SIZE, 16);
   memset(xfb.cpu, XFB_FILL, XFB_SIZE);
   uint32_t *offset = hk_pool_alloc(cmd, 16, 16).cpu;
   uint64_t *query = hk_pool_alloc(cmd, 32, 16).cpu;
   uint64_t *stats = hk_pool_alloc(cmd, 32, 16).cpu;
   memset(offset, 0, 16);
   memset(query, 0, 32);
   memset(stats, 0, 32);
   gfx->xfb_enabled = in->capture;
   if (in->capture) {
      gfx->xfb[0].addr = xfb.gpu;
      gfx->xfb[0].range = in->xfb_size ?: XFB_SIZE;
      gfx->xfb_offsets = (uintptr_t)offset;
   }
   gfx->xfb_query[0] = (uintptr_t)query;
   if (!in->app_gs) {
      gfx->prims_generated_query[0] = (uintptr_t)&query[2];
      desc->root.draw.pipeline_stats = (uintptr_t)stats;
      desc->root.draw.pipeline_stats_flags = SIM_STATS;
   }
   desc->root.draw.provoking = in->provoking_last ? 2 : 0;

   struct agx_draw draw = {.b = agx_3d(in->count, in->instances, 1)};
   if (in->indices) {
      const uint32_t size_B = in->count * sizeof(uint16_t);
      draw = agx_draw_indexed(in->count, in->instances, 0, 0, 0,
                              hk_pool_upload(cmd, in->indices, size_B, 4),
                              size_B, AGX_INDEX_SIZE_U16, false);
   }

   if (in->app_gs)
      hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, in->app_gs);
   gfx->shaders_dirty = ~0;
   sim_select();
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
   CHECK(gs && gs->is_passthrough == !in->app_gs);

   /* The parts of hk_flush_shaders() and of the dynamic state flush that a
    * geometry stage without tessellation needs. */
   desc->root.draw.api_gs = !gs->is_passthrough || gfx->folded_gs;
   desc->root.draw.vertex_params = hk_upload_vertex_params(cmd, draw);
   desc->root.draw.geometry_params = hk_upload_geometry_params(cmd, draw);
   if (gfx->conservative_gs) {
      gfx->conservative_stage1_vp = desc->root.draw.vertex_params;
      gfx->conservative_stage1_gp = desc->root.draw.geometry_params;
      gfx->conservative_stage2_vp =
         hk_pool_alloc(cmd, sizeof(struct poly_vertex_params), 8);
      gfx->conservative_stage2_gp =
         hk_pool_alloc(cmd, sizeof(struct poly_geometry_params), 8);
      desc->root.draw.vertex_params = gfx->conservative_stage2_vp.gpu;
      desc->root.draw.geometry_params = gfx->conservative_stage2_gp.gpu;
      desc->root.draw.vertex_outputs =
         hk_rast_sw_gs_variant(gs)->b.info.outputs;
   }
   gfx->root = sim_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

   /* hk_refresh_pre_gfx_cs() gets the stream from here again. */
   cmd->current_cs.pre_gfx = &sim->cs;
   draw = gfx->conservative_gs
             ? hk_launch_gs_conservative(cmd, &sim->cs, draw)
             : hk_launch_gs_prerast(cmd, &sim->cs, draw, false);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));

   memset(r, 0, sizeof(*r));
   sim_rasterize(draw, r);

   memcpy(r->xfb, xfb.cpu, XFB_SIZE);
   r->xfb_offset = *offset;
   r->written = query[0];
   r->needed = query[1];
   r->generated = query[2];
   r->clip_invocations = stats[2];
   r->clip_primitives = stats[3];
   r->gs_invocations = stats[0];
   r->gs_primitives = stats[1];

   const struct hk_root_descriptor_table *root =
      (const void *)(uintptr_t)gfx->root;
   const struct poly_vertex_params *vp =
      sim_ptr(root->draw.vertex_params, sizeof(*vp), false);
   r->vertex_buffer = sim_ptr(vp->output_buffer, 16, false);
   r->vertex_outputs = vp->outputs;
   r->vertex_stride_B = 16 * util_bitcount64(vp->outputs);
}

/* The perspective-correct weights of `v` at the centre of pixel `p`. Returns
 * whether the triangle covers the centre, with its edges. */
static bool
pixel_weights(const struct sim_vertex *v, unsigned p, double weight[3])
{
   const double px = (p % VIEW + 0.5) * 2.0 / VIEW - 1.0;
   const double py = (p / VIEW + 0.5) * 2.0 / VIEW - 1.0;
   double x[3], y[3];
   for (unsigned i = 0; i < 3; ++i) {
      CHECK(v[i].pos[3] > 0.0f);
      x[i] = (double)v[i].pos[0] / v[i].pos[3];
      y[i] = (double)v[i].pos[1] / v[i].pos[3];
   }
   const double area =
      (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
   if (area == 0.0)
      return false;

   bool covered = true;
   double sum = 0.0;
   for (unsigned i = 0; i < 3; ++i) {
      const unsigned j = (i + 1) % 3, k = (i + 2) % 3;
      weight[i] =
         ((x[j] - px) * (y[k] - py) - (x[k] - px) * (y[j] - py)) / area;
      covered &= weight[i] >= -1e-5;
      weight[i] /= v[i].pos[3];
      sum += weight[i];
   }
   for (unsigned i = 0; i < 3; ++i)
      weight[i] /= sum;
   return covered;
}

static double
distance_at(const struct sim_vertex *v, const double weight[3], unsigned c)
{
   return weight[0] * v[0].dist[c] + weight[1] * v[1].dist[c] +
          weight[2] * v[2].dist[c];
}

/* The pixels that clipping and the per-triangle cull test of the bound vertex
 * program leave. That test rejects a triangle whose three corners have no
 * distance >= 0 (agx_nir_lower_cull_distance_vs()). With `read`, the fragment
 * shader must find the distances of that input triangle in each of them, whose
 * reach goes to `range`. */
static struct sim_pixels
sim_shade(const struct sim_result *r, const struct sim_vertex *read,
          unsigned dists, float range[8][2])
{
   struct sim_pixels pixels = {0};
   for (unsigned c = 0; range && c < 8; ++c) {
      range[c][0] = INFINITY;
      range[c][1] = -INFINITY;
   }

   for (unsigned t = 0; t < r->tris; ++t) {
      const struct sim_vertex *v = r->tri[t];
      bool culled = false;
      for (unsigned c = r->clips; c < r->clips + r->culls; ++c) {
         culled |= !(v[0].dist[c] >= 0.0f || v[1].dist[c] >= 0.0f ||
                     v[2].dist[c] >= 0.0f);
      }
      if (culled)
         continue;

      for (unsigned p = 0; p < VIEW * VIEW; ++p) {
         double weight[3], want[3];
         bool drawn = pixel_weights(v, p, weight);
         for (unsigned c = 0; drawn && c < r->clips; ++c)
            drawn = distance_at(v, weight, c) >= 0.0;
         if (!drawn)
            continue;

         pixels.row[p / VIEW] |= BITFIELD64_BIT(p % VIEW);
         if (!read)
            continue;
         pixel_weights(read, p, want);
         for (unsigned c = 0; c < dists; ++c) {
            const float value = distance_at(v, weight, c);
            CHECK(fabs(value - distance_at(read, want, c)) <= 2e-3);
            range[c][0] = MIN2(range[c][0], value);
            range[c][1] = MAX2(range[c][1], value);
         }
      }
   }
   return pixels;
}

static unsigned
pixel_count(const struct sim_pixels *pixels)
{
   unsigned count = 0;
   for (unsigned y = 0; y < VIEW; ++y)
      count += util_bitcount64(pixels->row[y]);
   return count;
}

/* Capture `prims` primitives of `needed`, in the order of `order` (indices of
 * the input vertices), and nothing after them. */
static void
check_capture(const struct sim_result *r, const struct sim_draw *draw,
              const unsigned *order, unsigned prims, unsigned needed)
{
   CHECK(r->needed == needed);
   CHECK(r->written == prims);
   CHECK(r->xfb_offset == prims * 3 * XFB_STRIDE);
   for (unsigned i = 0; i < prims * 3; ++i) {
      struct sim_vertex v = draw->verts[order[i]];
      for (unsigned s = 0; s < ARRAY_SIZE(xfb_slots); ++s) {
         if (draw->vs.outputs & BITFIELD64_BIT(xfb_slots[s])) {
            const uint8_t *captured = r->xfb + i * XFB_STRIDE + 16 * s;
            const unsigned size_B = 4 * sim_slot_comps(&draw->vs, xfb_slots[s]);
            CHECK(!memcmp(captured, sim_slot(&v, xfb_slots[s]), size_B));
            for (unsigned b = size_B; b < 16; ++b)
               CHECK(captured[b] == XFB_FILL);
         }
      }
   }
   for (unsigned i = prims * 3 * XFB_STRIDE; i < XFB_SIZE; ++i)
      CHECK(r->xfb[i] == XFB_FILL);
}

static struct sim_result result[4];

/* The triangles of issue #3658 in each vertex order, whether or not the
 * fragment shader reads gl_CullDistance and transform feedback captures. */
static void
test_cull_distance(void)
{
   /* (10, 10) (20, 10) (10, 20) and (8.3, 8.2) (56.4, 8.2) (8.3, 56.1). */
   static const float small[3][2] = {
      {-0.6875f, -0.6875f},
      {-0.375f, -0.6875f},
      {-0.6875f, -0.375f},
   };
   static const float large[3][2] = {
      {-0.740625f, -0.74375f},
      {0.7625f, -0.74375f},
      {-0.740625f, 0.753125f},
   };
   static const struct {
      const float (*xy)[2];
      unsigned clips, culls;
      unsigned plane; /* the distance below, the others are 1 */
      float dist[3];
      unsigned pixels;
      float range[2];
   } cases[] = {
      {small, 0, 1, 0, {1, -1, -1}, 89},
      {small, 4, 4, 5, {-1, 2, -1}, 89},
      {small, 3, 3, 3, {0, -1, -1}, 89},
      {small, 0, 1, 0, {-1, -1, -1}, 0},
      {small, 4, 4, 7, {-0.01f, -5, -5}, 0},
      {large, 0, 1, 0, {1, 2, 3}, 1225, {1.017f, 3.021f}},
      {large, 0, 1, 0, {1, -1, -1}, 1225, {-1.025f, 0.979f}},
      {large, 0, 1, 0, {-1, 2, -1}, 1225, {-0.988f, 2.006f}},
      {large, 3, 3, 4, {1, -1, -1}, 1225, {-1.025f, 0.979f}},
      {large, 4, 4, 5, {-1, 2, -1}, 1225, {-0.988f, 2.006f}},
      {large, 4, 4, 5, {-1, -2, -3}, 0},
      /* Clip distances, the second of which cuts the triangle. */
      {large, 3, 3, 1, {1, 2, 3}, 1225, {1.017f, 3.021f}},
      {large, 4, 4, 2, {1, -1, -1}, 325, {-0.023f, 0.979f}},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned test = 0; test < 3 * 2 * 3; ++test) {
         const unsigned first = test % 3;
         const bool read = (test / 3) % 2;
         /* No outputs captured; outputs declared; and captured. */
         const unsigned xfb = test / 6;

         struct sim_vertex verts[3] = {0};
         for (unsigned v = 0; v < 3; ++v) {
            const unsigned from = (first + v) % 3;
            verts[v].pos[0] = cases[i].xy[from][0];
            verts[v].pos[1] = cases[i].xy[from][1];
            verts[v].pos[2] = 0.25f;
            verts[v].pos[3] = 1.0f;
            for (unsigned c = 0; c < cases[i].clips + cases[i].culls; ++c)
               verts[v].dist[c] =
                  c == cases[i].plane ? cases[i].dist[from] : 1.0f;
            verts[v].var[0] = v;
         }

         const uint64_t dist_slots =
            VARYING_BIT_CLIP_DIST0 |
            (cases[i].clips + cases[i].culls > 4 ? VARYING_BIT_CLIP_DIST1 : 0);
         const struct sim_draw draw = {
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .verts = verts,
            .count = 3,
            .instances = 1,
            .vs =
               {
                  .outputs = VARYING_BIT_POS | VARYING_BIT_VAR(0) | dist_slots,
                  .clips = cases[i].clips,
                  .culls = cases[i].culls,
                  .xfb = xfb != 0,
               },
            .conservative = true,
            .capture = xfb == 2,
            .flat = read ? ~(dist_slots | VARYING_BIT_CULL_DIST0 |
                             VARYING_BIT_CULL_DIST1)
                         : ~UINT64_C(0),
         };
         struct sim_result *r = &result[0];
         sim_run_draw(&draw, r);

         /* The bound vertex program must not test each emitted triangle, nor
          * clip it (#3623). */
         float range[8][2];
         const struct sim_pixels drawn = sim_shade(
            r, read ? verts : NULL, cases[i].clips + cases[i].culls, range);
         if (pixel_count(&drawn) != cases[i].pixels) {
            fprintf(stderr, "case %u order %u read %u xfb %u: %u pixels\n", i,
                    first, read, xfb, pixel_count(&drawn));
         }
         CHECK(pixel_count(&drawn) == cases[i].pixels);
         CHECK(r->clips == 0 && r->culls == 0);
         if (read && cases[i].range[1] != 0.0f) {
            CHECK(fabsf(range[cases[i].plane][0] - cases[i].range[0]) <= 2e-3f);
            CHECK(fabsf(range[cases[i].plane][1] - cases[i].range[1]) <= 2e-3f);
         }
         /* A flat read gets the first vertex anywhere (issue #3665). */
         for (unsigned v = 0; !read && v < r->tris * 3; ++v) {
            CHECK(!memcmp(r->tri[v / 3][v % 3].dist, verts[0].dist,
                          sizeof(float) * (cases[i].clips + cases[i].culls)));
         }

         static const unsigned order[] = {0, 1, 2};
         if (xfb == 2)
            check_capture(r, &draw, order, 1, 1);
         else if (xfb == 1)
            CHECK(r->written == 0 && r->needed == 0 && r->generated == 1);
      }
   }
}

/* Issue #3622: the capture and its queries are those of the draw without
 * conservative rasterization, and the pixels those of the draw without
 * transform feedback. */
static void
test_capture(void)
{
   static const float xy[][2] = {
      {-0.6875f, -0.6875f}, {-0.375f, -0.6875f}, {-0.6875f, -0.375f},
      {0.10f, -0.52f},      {0.31f, 0.23f},      {0.72f, 0.11f},
      {0.64f, 0.83f},       {-0.41f, 0.36f},     {-0.12f, 0.91f},
   };
   struct sim_vertex verts[ARRAY_SIZE(xy)] = {0};
   for (unsigned v = 0; v < ARRAY_SIZE(xy); ++v) {
      const float w = 1.0f + 0.25f * (v % 3);
      verts[v].pos[0] = xy[v][0] * w;
      verts[v].pos[1] = xy[v][1] * w;
      verts[v].pos[2] = 0.25f * w;
      verts[v].pos[3] = w;
      for (unsigned c = 0; c < 6; ++c)
         verts[v].dist[c] = c == 1 || c == 4 ? xy[v][0] + 0.5f : 1.0f + c + v;
      for (unsigned c = 0; c < 4; ++c)
         verts[v].var[c] = 10.0f * v + c;
      verts[v].psiz = 7.0f;
   }

   static const uint16_t indices[] = {8, 0, 3, 2, 5, 7, 5, 1, 6};
   static const struct {
      VkPrimitiveTopology topology;
      unsigned count, instances;
      bool indexed, provoking_last;
      unsigned xfb_prims; /* the buffer has room for, 0: every one */
      unsigned prims;
      unsigned order[18];
   } cases[] = {
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 3, 1, false, false, 0, 1, {0, 1, 2}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
       9,
       1,
       false,
       false,
       0,
       3,
       {0, 1, 2, 3, 4, 5, 6, 7, 8}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
       9,
       1,
       true,
       false,
       0,
       3,
       {8, 0, 3, 2, 5, 7, 5, 1, 6}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
       9,
       1,
       false,
       false,
       2,
       3,
       {0, 1, 2, 3, 4, 5}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
       6,
       1,
       false,
       false,
       0,
       4,
       {0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
       6,
       1,
       false,
       true,
       0,
       4,
       {0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
       5,
       1,
       false,
       false,
       0,
       3,
       {1, 2, 0, 2, 3, 0, 3, 4, 0}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
       6,
       1,
       false,
       false,
       0,
       1,
       {0, 2, 4}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 6, 2, false, false, 0, 4},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const unsigned prims = cases[i].prims;
      const unsigned written =
         cases[i].xfb_prims ? MIN2(cases[i].xfb_prims, prims) : prims;
      struct sim_draw draw = {
         .topology = cases[i].topology,
         .verts = verts,
         .count = cases[i].count,
         .instances = cases[i].instances,
         .indices = cases[i].indexed ? indices : NULL,
         .vs =
            {
               .outputs = VARYING_BIT_POS | VARYING_BIT_PSIZ |
                          VARYING_BIT_VAR(0) | VARYING_BIT_CLIP_DIST0 |
                          VARYING_BIT_CLIP_DIST1,
               .clips = 3,
               .culls = 3,
               .xfb = true,
            },
         .provoking_last = cases[i].provoking_last,
         .capture = true,
         .xfb_size = cases[i].xfb_prims * 3 * XFB_STRIDE + 40,
         .flat = ~UINT64_C(0),
      };
      if (!cases[i].xfb_prims)
         draw.xfb_size = 0;

      struct sim_result *plain = &result[0], *cons = &result[1];
      struct sim_result *no_xfb = &result[2];
      sim_run_draw(&draw, plain);
      draw.conservative = true;
      sim_run_draw(&draw, cons);
      if (cases[i].instances == 1) {
         check_capture(plain, &draw, cases[i].order, written, prims);
         check_capture(cons, &draw, cases[i].order, written, prims);
      }
      CHECK(cons->written == written && cons->needed == prims);
      CHECK(cons->xfb_offset == plain->xfb_offset);
      CHECK(!memcmp(cons->xfb, plain->xfb, XFB_SIZE));
      CHECK(cons->clip_primitives == plain->clip_primitives);
      CHECK(cons->clip_invocations == plain->clip_invocations);

      draw.vs.xfb = draw.capture = false;
      sim_run_draw(&draw, no_xfb);
      CHECK(cons->tris == no_xfb->tris && cons->tris > plain->tris);
      CHECK(!memcmp(cons->tri, no_xfb->tri, cons->tris * sizeof(cons->tri[0])));
      const struct sim_pixels a = sim_shade(cons, NULL, 0, NULL);
      const struct sim_pixels b = sim_shade(no_xfb, NULL, 0, NULL);
      CHECK(pixel_count(&a) > 0 && !memcmp(&a, &b, sizeof(a)));
   }
}

/* Vertices of which no three are on a line. */
static void
circle_vertices(struct sim_vertex *verts, unsigned count)
{
   memset(verts, 0, count * sizeof(*verts));
   for (unsigned v = 0; v < count; ++v) {
      const float angle = 2.0f * (float)M_PI * v / count;
      verts[v].pos[0] = 0.8f * cosf(angle);
      verts[v].pos[1] = 0.8f * sinf(angle);
      verts[v].pos[3] = 1.0f;
      for (unsigned c = 0; c < 4; ++c)
         verts[v].var[c] = 10.0f * v + c;
   }
}

/* The queries count the triangles of the draw, not those that the driver emits
 * for each (issue #3678). Only a geometry shader of the application counts for
 * its own statistics, also one that was folded into the vertex shader. */
static void
test_statistics(void)
{
   struct sim_vertex verts[18];
   circle_vertices(verts, ARRAY_SIZE(verts));

   static const struct {
      VkPrimitiveTopology topology;
      unsigned count, instances, prims;
   } cases[] = {
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 9, 1, 3},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 8, 3, 6},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, 6, 1, 4},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, 5, 2, 6},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY, 18, 1, 3},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      static const struct {
         bool vs_xfb;
         bool capture;
         bool conservative;
      } modes[] = {
         /* Conservative rasterization without XFB outputs or active XFB. */
         {false, false, true},
         /* Both conservative rasterization and active XFB. */
         {true, true, true},
         /* Active XFB without conservative rasterization. */
         {true, true, false},
         /* Issue #4117: shader has XFB outputs, but transform feedback is not
          * active; VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT must count 0
          * for both primitives written and primitives needed while
          * VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT still counts the draw. */
         {true, false, false},
         {true, false, true},
      };
      for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
         for (unsigned folded = 0; folded < 2; ++folded) {
            const bool capture = modes[m].capture;
            const bool conservative = modes[m].conservative;
            const unsigned prims = cases[i].prims;
            struct sim_draw draw = {
               .topology = cases[i].topology,
               .verts = verts,
               .count = cases[i].count,
               .instances = cases[i].instances,
               .vs = captured_stage,
               .conservative = conservative,
               .capture = capture,
               .flat = ~UINT64_C(0),
               .folded_gs = folded,
            };
            draw.vs.xfb = modes[m].vs_xfb;
            struct sim_result *r = &result[0];
            sim_run_draw(&draw, r);
            CHECK(conservative ? r->tris > prims : r->tris == prims);
            CHECK(r->generated == prims);
            CHECK(r->clip_invocations == prims && r->clip_primitives == prims);
            CHECK(r->gs_invocations == (folded ? prims : 0));
            CHECK(r->gs_primitives == (folded ? prims : 0));
            CHECK(r->written == (capture ? prims : 0));
            CHECK(r->needed == (capture ? prims : 0));
         }
      }
   }
}

/* Issue #3677: every triangle that is emitted for an input triangle has the
 * flat inputs of its provoking vertex. */
static void
test_provoking_vertex(void)
{
   struct sim_vertex verts[18];
   circle_vertices(verts, ARRAY_SIZE(verts));

   /* The provoking vertex of triangle i is step * i + provoking[mode]. */
   static const struct {
      VkPrimitiveTopology topology;
      unsigned count, step, provoking[2];
   } cases[] = {
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 9, 3, {0, 2}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, 5, 1, {0, 2}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, 5, 1, {1, 2}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY, 18, 6, {0, 4}},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY, 10, 2, {0, 4}},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned test = 0; test < 2 * 2; ++test) {
         const bool last = test % 2, xfb = test / 2;
         struct sim_draw draw = {
            .topology = cases[i].topology,
            .verts = verts,
            .count = cases[i].count,
            .instances = 1,
            .vs = captured_stage,
            .conservative = true,
            .provoking_last = last,
            .capture = xfb,
            .flat = ~UINT64_C(0),
         };
         draw.vs.xfb = xfb;
         struct sim_result *r = &result[0];
         sim_run_draw(&draw, r);

         /* Neighbouring triangles have different provoking vertices. */
         unsigned prims = 0;
         for (unsigned t = 0; t < r->tris; ++t) {
            const float *var = r->tri[t][0].var;
            for (unsigned v = 1; v < 3; ++v)
               CHECK(!memcmp(r->tri[t][v].var, var, sizeof(verts[0].var)));
            if (t && !memcmp(r->tri[t - 1][0].var, var, sizeof(verts[0].var)))
               continue;

            const unsigned vertex =
               cases[i].step * prims++ + cases[i].provoking[last];
            CHECK(vertex < cases[i].count);
            CHECK(!memcmp(var, verts[vertex].var, sizeof(verts[0].var)));
         }
         CHECK(prims == 3 && r->tris > prims);
      }
   }
}

/* PerVertexKHR inputs read the vertices of the input triangle, which the
 * capture stage saves, through the indices that the dilated ones carry. */
static void
test_per_vertex(void)
{
   struct sim_vertex verts[6] = {0};
   for (unsigned v = 0; v < 6; ++v) {
      verts[v].pos[0] = -0.7f + 0.2f * v;
      verts[v].pos[1] = v % 3 == 1 ? 0.6f : -0.6f;
      verts[v].pos[3] = 1.0f;
      for (unsigned c = 0; c < 4; ++c)
         verts[v].var[c] = 10.0f * v + c;
   }

   for (unsigned xfb = 0; xfb < 2; ++xfb) {
      struct sim_draw draw = {
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
         .verts = verts,
         .count = 6,
         .instances = 1,
         .vs = captured_stage,
         .conservative = true,
         .capture = xfb,
         .flat = ~UINT64_C(0),
         .per_vertex = VARYING_BIT_VAR(0),
      };
      draw.vs.xfb = xfb;
      struct sim_result *r = &result[0];
      sim_run_draw(&draw, r);
      static const unsigned order[] = {0, 1, 2, 3, 4, 5};
      if (xfb)
         check_capture(r, &draw, order, 2, 2);

      const unsigned slot = util_bitcount64(r->vertex_outputs &
                                            BITFIELD64_MASK(VARYING_SLOT_VAR0));
      CHECK(r->vertex_outputs & VARYING_BIT_VAR(0));
      unsigned seen = 0;
      for (unsigned t = 0; t < r->tris; ++t) {
         const uint32_t *index = r->tri[t][0].index;
         const unsigned prim = index[0] / 3;
         CHECK(prim < 2);
         seen |= BITFIELD_BIT(prim);
         for (unsigned v = 0; v < 3; ++v) {
            CHECK(!memcmp(r->tri[t][v].index, index, sizeof(uint32_t[3])));
            CHECK(!memcmp(
               r->vertex_buffer + index[v] * r->vertex_stride_B + 16 * slot,
               verts[3 * prim + v].var, 16));
         }
      }
      CHECK(seen == 0x3);
   }
}

/* An input that is not PerVertexKHR can share the location of one that is, in
 * other components. Whatever stage the driver adds last has to write that
 * location. It leaves out one that is read per vertex only, unless it is the
 * stage that captures. */
static void
test_shared_location(void)
{
   static const struct {
      bool conservative, xfb, app_gs, mesh;
   } cases[] = {
      {.conservative = false},
      {.conservative = true},
      {.xfb = true},
      {.conservative = true, .xfb = true},
      {.conservative = true, .app_gs = true},
      {.mesh = true},
      {.conservative = true, .mesh = true},
   };
   struct hk_graphics_state *gfx = &sim->cmd.state.gfx;

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      /* Only M5 needs a geometry shader for PerVertexKHR inputs alone. */
      if (cases[i].mesh && !cases[i].conservative &&
          !agx_chip_g17_m5(sim->dev.dev.chip))
         continue;

      const struct sim_stage stage = {
         .outputs = VARYING_BIT_POS | VARYING_BIT_VAR(0) | VARYING_BIT_VAR(1),
         .xfb = cases[i].xfb,
      };
      sim_reset();
      struct hk_shader *fs = hk_any_variant(sim->fs);
      fs->info.fs.per_vertex_inputs = VARYING_BIT_VAR(0) | VARYING_BIT_VAR(1);
      fs->info.fs.per_vertex_shared = VARYING_BIT_VAR(0);
      sim_set_stage(&sim->vs->variants[HK_VS_VARIANT_SW], &stage);
      sim_set_conservative(cases[i].conservative);

      if (cases[i].mesh) {
         struct hk_shader *mesh_sw = hk_sw_mesh_variant(sim->mesh);
         sim_set_stage(mesh_sw, &stage);
         mesh_sw->info.mesh.prim = MESA_PRIM_TRIANGLES;
         gfx->shaders[MESA_SHADER_VERTEX] = NULL;
         gfx->shaders[MESA_SHADER_MESH] = sim->mesh;
         hk_handle_conservative_mesh_gs(&sim->cmd);
         CHECK(!vk_command_buffer_has_error(&sim->cmd.vk));
      } else {
         if (cases[i].app_gs) {
            sim_set_stage(hk_rast_sw_gs_variant(sim->app_gs), &stage);
            sim->app_gs->variants[HK_GS_VARIANT_RAST].info.gs.mode =
               MESA_PRIM_TRIANGLE_STRIP;
            gfx->shaders[MESA_SHADER_GEOMETRY] = sim->app_gs;
         }
         sim_select();
      }

      const struct hk_api_shader *last =
         gfx->conservative_gs ?: gfx->shaders[MESA_SHADER_GEOMETRY];
      CHECK(last && last != sim->app_gs);
      const uint64_t outputs =
         last->variants[HK_GS_VARIANT_RAST].b.info.outputs;
      const bool captures = cases[i].xfb && !cases[i].conservative;
      if (!(outputs & VARYING_BIT_VAR(0)))
         fprintf(stderr, "case %u\n", i);
      CHECK(outputs & VARYING_BIT_VAR(0));
      CHECK(!!(outputs & VARYING_BIT_VAR(1)) == captures);
   }

   /* The stage that dilates behind a capture has to count the words of a shared
    * location. With 30 vec4, a distance and the vertex indices they are 124, so
    * there is none for gl_PrimitiveID. */
   const struct sim_stage full = {
      .outputs = VARYING_BIT_POS | VARYING_BIT_CLIP_DIST0 |
                 BITFIELD64_RANGE(VARYING_SLOT_VAR0, 30),
      .clips = 1,
      .xfb = true,
   };
   sim_reset();
   struct hk_shader *fs = hk_any_variant(sim->fs);
   fs->info.fs.per_vertex_inputs = VARYING_BIT_VAR(0);
   fs->info.fs.per_vertex_shared = VARYING_BIT_VAR(0);
   sim_set_reads_primitive_id(true);
   sim_set_stage(&sim->vs->variants[HK_VS_VARIANT_SW], &full);
   sim_set_conservative(true);
   sim_select();
   CHECK(gfx->conservative_gs);
   const uint64_t outputs =
      gfx->conservative_gs->variants[HK_GS_VARIANT_RAST].b.info.outputs;
   CHECK(outputs & VARYING_BIT_VAR(0));
   CHECK(!(outputs & VARYING_BIT_PRIMITIVE_ID));
}

/* Whether a fragment shader that reads gl_PrimitiveID links to the word that
 * the bound hardware vertex program writes, and the draw is accepted. */
static bool
sim_links_primitive_id(void)
{
   struct hk_cmd_buffer *cmd = &sim->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_shader *vs = hk_bound_hw_vs(gfx);
   static struct hk_linked_shader fs;
   fs.b.cf = (struct agx_varyings_fs){
      .nr_cf = 1,
      .nr_bindings = 1,
      .bindings[0] = {.slot = VARYING_SLOT_PRIMITIVE_ID, .count = 1},
   };

   gfx->topology = translate_hw_primitive_topology(hk_rast_prim(cmd));
   gfx->provoking =
      hk_provoking_selector(&cmd->vk.dynamic_graphics_state, gfx->topology);
   agx_assign_uvs(&gfx->linked_varyings, &vs->info.uvs,
                  VARYING_BIT_PRIMITIVE_ID, 0);

   uint32_t cf[(AGX_CF_BINDING_HEADER_LENGTH + AGX_CF_BINDING_LENGTH) / 4];
   bool generated;
   agx_link_varyings_vs_fs(cf, &gfx->linked_varyings,
                           vs->info.uvs.user_size, &fs.b.cf, gfx->provoking, 0,
                           &generated);
   return !generated && (!agx_chip_native_agx3(sim->dev.dev.chip) ||
                         hk_g17p_smooth_varyings_supported(cmd, &fs));
}

/* The evaluation shader writes its patch index with each vertex for the
 * geometry stages that the driver adds (poly_nir_lower_tes()). To them it is
 * one more output of the last vertex stage. Every triangle must keep it. */
static void
test_primitive_id(void)
{
   /* Three patches of two triangles each. */
   struct sim_vertex verts[18] = {0};
   unsigned order[ARRAY_SIZE(verts)];
   for (unsigned v = 0; v < ARRAY_SIZE(verts); ++v) {
      const unsigned corner = v % 3, patch = v / 6;
      verts[v].pos[0] = -0.8f + 0.25f * (v / 3) + (corner == 1 ? 0.2f : 0.0f);
      verts[v].pos[1] = corner == 2 ? 0.5f : -0.5f;
      verts[v].pos[3] = 1.0f;
      verts[v].var[0] = patch;
      verts[v].prim = patch;
      order[v] = v;
   }

   /* Without either, no stage is added. */
   for (unsigned test = 1; test < 3 * 2; ++test) {
      const bool conservative = test % 2;
      /* No outputs captured; outputs declared; and captured. */
      const unsigned xfb = test / 2;
      const struct sim_draw draw = {
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
         .verts = verts,
         .count = ARRAY_SIZE(verts),
         .instances = 1,
         .vs =
            {
               .outputs = VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_ID |
                          VARYING_BIT_VAR(0),
               .xfb = xfb != 0,
            },
         .conservative = conservative,
         .capture = xfb == 2,
         .flat = ~UINT64_C(0),
         .primitive_id = true,
      };
      struct sim_result *r = &result[0];
      sim_run_draw(&draw, r);
      if (xfb == 2)
         check_capture(r, &draw, order, 6, 6);

      unsigned seen = 0;
      CHECK(conservative ? r->tris > 6 : r->tris == 6);
      for (unsigned t = 0; t < r->tris; ++t) {
         for (unsigned v = 0; v < 3; ++v)
            CHECK(r->tri[t][v].prim == r->tri[t][0].var[0]);
         seen |= BITFIELD_BIT(r->tri[t][0].prim);
      }
      CHECK(seen == 0x7);

      const bool linked = sim_links_primitive_id();
      if (!linked)
         fprintf(stderr, "conservative %u xfb %u\n", conservative, xfb);
      CHECK(linked);
   }
}

/* Issue #3676: without tessellation, every triangle that is emitted for one of
 * the draw has the index of that triangle in its instance. That also holds if
 * the added geometry shader only captures. */
static void
test_primitive_id_of_draw(void)
{
   struct sim_vertex verts[18];
   circle_vertices(verts, ARRAY_SIZE(verts));

   static const struct {
      VkPrimitiveTopology topology;
      unsigned count, instances, prims;
   } cases[] = {
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 9, 1, 3},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 9, 2, 3},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, 6, 2, 4},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, 5, 1, 3},
      {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY, 18, 2, 3},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned test = 0; test < 3 * 2; ++test) {
         const bool xfb = test % 3 != 0, read = test / 3;
         const bool conservative = test % 3 != 2;
         struct sim_draw draw = {
            .topology = cases[i].topology,
            .verts = verts,
            .count = cases[i].count,
            .instances = cases[i].instances,
            .vs = captured_stage,
            .conservative = conservative,
            .capture = xfb,
            .flat = ~UINT64_C(0),
            .primitive_id = read,
         };
         draw.vs.xfb = xfb;
         struct sim_result *r = &result[0];
         sim_run_draw(&draw, r);

         /* It takes a word of every vertex, so write it only if it is read. */
         const struct hk_shader *hw = hk_bound_hw_vs(&sim->cmd.state.gfx);
         CHECK(!!(hw->b.info.outputs & VARYING_BIT_PRIMITIVE_ID) == read);
         CHECK(sim_links_primitive_id() == read);

         /* Neighbouring triangles have different provoking vertices. */
         unsigned prims = 0;
         for (unsigned t = 0; t < r->tris; ++t) {
            const float *var = r->tri[t][0].var;
            if (!t || memcmp(r->tri[t - 1][0].var, var, sizeof(verts[0].var)))
               prims++;
            for (unsigned v = 0; read && v < 3; ++v)
               CHECK(r->tri[t][v].prim == (prims - 1) % cases[i].prims);
         }
         CHECK(prims == cases[i].prims * cases[i].instances);
         CHECK(conservative ? r->tris > prims : r->tris == prims);
      }
   }
}

/* Whether a draw is accepted whose fragment shader reads the flat inputs `read`
 * with the size that `stage` gives them. `generated` tells whether the hardware
 * numbers the triangles for it. */
static bool
sim_links_interface(const struct sim_stage *stage, uint64_t read,
                    bool *generated)
{
   struct hk_cmd_buffer *cmd = &sim->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct agx_unlinked_uvs_layout *uvs = &hk_bound_hw_vs(gfx)->info.uvs;
   static struct hk_linked_shader fs;
   struct agx_varyings_fs *cf = &fs.b.cf;
   memset(cf, 0, sizeof(*cf));
   u_foreach_bit64(slot, read) {
      struct agx_cf_binding *b = &cf->bindings[cf->nr_bindings++];
      b->slot = slot;
      b->count = sim_slot_comps(stage, slot);
      b->cf_base = cf->nr_cf;
      cf->nr_cf += b->count;
   }

   gfx->topology = translate_hw_primitive_topology(hk_rast_prim(cmd));
   gfx->provoking =
      hk_provoking_selector(&cmd->vk.dynamic_graphics_state, gfx->topology);
   agx_assign_uvs(&gfx->linked_varyings, uvs, read, 0);

   uint32_t cf_words[(AGX_CF_BINDING_HEADER_LENGTH +
                      ARRAY_SIZE(cf->bindings) * AGX_CF_BINDING_LENGTH) /
                     4];
   *generated = false;
   if (cf->nr_bindings) {
      agx_link_varyings_vs_fs(cf_words, &gfx->linked_varyings, uvs->user_size,
                              cf, gfx->provoking, 0, generated);
   }
   return hk_g17p_smooth_varyings_supported(cmd, &fs);
}

/* gl_Position and 31 vec4 outputs are the 128 components that the API allows,
 * and 124 words the most that the hardware interpolates: M4 and M5 Pro lose the
 * device with 125 (#1558, #3763). So there is no word for what the driver adds,
 * which is Layer, gl_PrimitiveID and the patch index of tessellation. With 30
 * vec4 outputs there is. */
static void
test_full_interface(void)
{
   /* Dilate the triangles, or capture them, or both. A shader that dilates this
    * many outputs takes long to compile, so this uses only two of them. */
   enum { DILATE = 1, CAPTURE = 2, BOTH = 4, ALL = 7 };
   static const struct {
      unsigned vec4s, tests, words;
      bool read, patch, view;
   } cases[] = {
      {31, ALL, 124},
      {31, ALL, 124, .read = true},
      {31, ALL, 124, .patch = true},
      {31, ALL, 124, .read = true, .patch = true},
      {31, CAPTURE, 124, .read = true, .view = true},
      /* The outputs and Layer, and the ID if it is read. */
      {30, DILATE | CAPTURE, 122, .read = true},
      {30, CAPTURE, 122, .read = true, .patch = true},
      {30, CAPTURE, 121, .patch = true},
   };

   struct sim_vertex verts[6];
   circle_vertices(verts, ARRAY_SIZE(verts));
   for (unsigned v = 0; v < ARRAY_SIZE(verts); ++v) {
      for (unsigned i = 0; i < ARRAY_SIZE(verts[v].more); ++i) {
         for (unsigned c = 0; c < 4; ++c)
            verts[v].more[i][c] = 1000.0f * v + 4.0f * i + c;
      }
      verts[v].prim = 5;
      verts[v].layer = 3;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const unsigned vec4s = cases[i].vec4s;
      const bool read = cases[i].read, view = cases[i].view;
      const bool passed = read && vec4s < 31;
      u_foreach_bit(test, cases[i].tests) {
         const bool xfb = test != 0, conservative = test != 1;
         const struct sim_draw draw = {
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .verts = verts,
            .count = ARRAY_SIZE(verts),
            .instances = 2,
            .vs =
               {
                  .outputs = VARYING_BIT_POS |
                             BITFIELD64_RANGE(VARYING_SLOT_VAR0, vec4s) |
                             (cases[i].patch ? VARYING_BIT_PRIMITIVE_ID : 0) |
                             (view ? VARYING_BIT_LAYER : 0),
                  .xfb = xfb,
               },
            .conservative = conservative,
            .capture = xfb,
            .flat = ~UINT64_C(0),
            .primitive_id = read,
         };
         struct sim_result *r = &result[0];
         sim_run_draw(&draw, r);

         struct hk_shader *hw = hk_bound_hw_vs(&sim->cmd.state.gfx);
         struct agx_unlinked_uvs_layout *uvs = &hw->info.uvs;
         if (uvs->user_size != cases[i].words)
            fprintf(stderr, "case %u test %u: %u\n", i, test, uvs->user_size);
         CHECK(uvs->user_size == cases[i].words);
         CHECK(hw->agx3_vdm_state_update.source_layout ==
               AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT);
         CHECK(!!(uvs->written & VARYING_BIT_LAYER) == (vec4s < 31));
         CHECK(!!(uvs->written & VARYING_BIT_PRIMITIVE_ID) == passed);

         /* The rasterizer has a word of its own for a layer that is written. */
         CHECK(uvs->group_offs[UVS_CLIP_DIST] -
                  uvs->group_offs[UVS_LAYER_VIEWPORT] ==
               (view || vec4s < 31));

         /* A default Layer reads as zero. The view must not be taken for one. */
         const uint64_t inputs = BITFIELD64_RANGE(VARYING_SLOT_VAR0, vec4s) |
                                 (read ? VARYING_BIT_PRIMITIVE_ID : 0);
         bool generated;
         CHECK(sim_links_interface(&draw.vs, inputs, &generated));
         CHECK(generated == (read && !passed));
         CHECK(sim_links_interface(&draw.vs, inputs | VARYING_BIT_LAYER,
                                   &generated) == !view);

         /* One word more is refused, unless nothing is interpolated. */
         if (vec4s == 31) {
            uvs->user_size++;
            CHECK(!sim_links_interface(&draw.vs, inputs, &generated));
            CHECK(sim_links_interface(&draw.vs, 0, &generated));
            uvs->user_size--;
         }

         CHECK(conservative ? r->tris > 4 : r->tris == 4);
         for (unsigned t = 0; t < r->tris; ++t) {
            const unsigned prim = r->tri[t][0].var[0] / 30.0f;
            CHECK(prim < 2);
            for (unsigned v = 0; v < 3; ++v) {
               const struct sim_vertex *out = &r->tri[t][v];
               const struct sim_vertex *in =
                  &verts[3 * prim + (conservative ? 0 : v)];
               CHECK(!memcmp(out->more, in->more,
                             (vec4s - 1) * sizeof(in->more[0])));
               CHECK(!passed ||
                     out->prim == (cases[i].patch ? in->prim : prim));
               CHECK(!view || out->layer == in->layer);
            }
         }
      }
   }
}

/* A vertex or evaluation shader that is compiled without its fragment shader,
 * as in a pipeline library. It writes gl_Position, 30 vec4, and a vector of
 * `more` components and `builtin` if there are any. */
static struct hk_api_shader *
compile_unlinked_stage(mesa_shader_stage stage, unsigned more,
                       gl_varying_slot builtin)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "unlinked stage");
   b.shader->info.internal = false;
   nir_def *id;
   if (stage == MESA_SHADER_TESS_EVAL) {
      b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
      b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
      b.shader->info.tess.tcs_vertices_out = 3;
      id = nir_load_primitive_id(&b);
   } else {
      id = nir_load_vertex_id(&b);
   }

   nir_def *value = nir_replicate(&b, nir_u2f32(&b, id), 4);
   for (unsigned i = 0; i < 32; ++i) {
      const unsigned comps = i < 31 ? 4 : more;
      if (!comps)
         continue;
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_vector_type(GLSL_TYPE_FLOAT, comps),
         NULL);
      var->data.location = i ? VARYING_SLOT_VAR0 + i - 1 : VARYING_SLOT_POS;
      nir_store_var(&b, var, nir_trim_vector(&b, value, comps),
                    nir_component_mask(comps));
   }
   if (builtin) {
      nir_variable *var = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_uint_type(), NULL);
      var->data.location = builtin;
      nir_store_var(&b, var, id, 0x1);
   }
   nir_shader_gather_info(b.shader, b.impl);

   struct hk_device *dev = &sim->dev;
   struct vk_shader_compile_info info = {
      .stage = stage,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   struct vk_shader *shader = NULL;
   CHECK(hk_device_shader_ops.compile(&dev->vk, 1, &info, NULL,
                                      &dev->vk.enabled_features, &dev->vk.alloc,
                                      &shader) == VK_SUCCESS);
   return container_of(shader, struct hk_api_shader, vk);
}

/* Such a shader gets a default Layer, and an evaluation shader the patch index,
 * as the fragment shader may read them. Neither may be the 125th word that the
 * hardware interpolates (#3763). The index comes first. */
static void
test_full_interface_unlinked(void)
{
   static const struct {
      unsigned more, words[2];
      gl_varying_slot builtin;
      bool layer[2], patch;
   } cases[] = {
      {0, {121, 122}, .layer = {true, true}, .patch = true},
      {2, {123, 124}, .layer = {true, true}, .patch = true},
      {3, {124, 124}, .layer = {true, false}, .patch = true},
      {4, {124, 124}},
      /* Those that the application writes are among its 128 components. */
      {3, {124, 124}, .builtin = VARYING_SLOT_LAYER, .layer = {true, true}},
      {3, {124, 124}, .builtin = VARYING_SLOT_VIEWPORT},
   };
   static const mesa_shader_stage stages[] = {MESA_SHADER_VERTEX,
                                              MESA_SHADER_TESS_EVAL};

   for (unsigned i = 0; i < ARRAY_SIZE(cases) * ARRAY_SIZE(stages); ++i) {
      const unsigned c = i / ARRAY_SIZE(stages);
      const unsigned s = i % ARRAY_SIZE(stages);
      const mesa_shader_stage stage = stages[s];
      struct hk_api_shader *shader =
         compile_unlinked_stage(stage, cases[c].more, cases[c].builtin);

      sim_reset();
      struct hk_graphics_state *gfx = &sim->cmd.state.gfx;
      gfx->shaders[stage] = shader;
      if (stage == MESA_SHADER_TESS_EVAL) {
         gfx->tess.prim = MESA_PRIM_TRIANGLES;
         sim->cmd.vk.dynamic_graphics_state.ia.primitive_topology =
            VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
      }

      const struct hk_shader *hw = hk_bound_hw_vs(gfx);
      const struct agx_unlinked_uvs_layout *uvs = &hw->info.uvs;
      CHECK(hw == &shader->variants[HK_VS_VARIANT_HW]);
      if (uvs->user_size != cases[c].words[s])
         fprintf(stderr, "case %u stage %u: %u\n", c, stage, uvs->user_size);
      CHECK(uvs->user_size == cases[c].words[s]);
      CHECK(!!(uvs->written & VARYING_BIT_LAYER) == cases[c].layer[s]);
      CHECK(!!(uvs->written & VARYING_BIT_PRIMITIVE_ID) ==
            (cases[c].patch && stage == MESA_SHADER_TESS_EVAL));

      /* The draw is accepted, also if the fragment shader reads gl_Layer. */
      const struct sim_stage vec4s = {0};
      const uint64_t inputs =
         BITFIELD64_RANGE(VARYING_SLOT_VAR0, cases[c].more == 4 ? 31 : 30);
      bool generated;
      CHECK(sim_links_interface(&vec4s, inputs, &generated));
      CHECK(sim_links_interface(&vec4s, inputs | VARYING_BIT_LAYER,
                                &generated));

      hk_api_shader_destroy(&sim->dev.vk, &shader->vk, &sim->dev.vk.alloc);
   }
}

static void
test_full_interfaces(void)
{
   test_full_interface_unlinked();
   test_full_interface();
}

/* Overestimation grows each triangle by half a pixel on every side. The first
 * component of VAR0 tells the triangles apart. */
static void
check_dilation(const struct sim_result *r, const struct sim_vertex *verts,
               unsigned prims)
{
   const float half = hk_conservative_ndc_half_px(VIEW);
   for (unsigned prim = 0; prim < prims; ++prim) {
      for (unsigned axis = 0; axis < 2; ++axis) {
         float in[2] = {INFINITY, -INFINITY}, out[2] = {INFINITY, -INFINITY};
         for (unsigned v = 0; v < 3; ++v) {
            const float *pos = verts[3 * prim + v].pos;
            in[0] = MIN2(in[0], pos[axis] / pos[3]);
            in[1] = MAX2(in[1], pos[axis] / pos[3]);
         }
         for (unsigned t = 0; t < r->tris; ++t) {
            if ((unsigned)(r->tri[t][0].var[0] / 30.0f) != prim)
               continue;
            for (unsigned v = 0; v < 3; ++v) {
               const float *pos = r->tri[t][v].pos;
               out[0] = MIN2(out[0], pos[axis] / pos[3]);
               out[1] = MAX2(out[1], pos[axis] / pos[3]);
            }
         }
         if (!(fabsf(out[0] - in[0] + half) < 1e-4f &&
               fabsf(out[1] - in[1] - half) < 1e-4f)) {
            fprintf(stderr, "triangle %u axis %u: %g to %g became %g to %g\n",
                    prim, axis, in[0], in[1], out[0], out[1]);
            CHECK(!"dilated by half a pixel");
         }
      }
   }
}

/* The size of a pixel is that of the viewport which the provoking vertex
 * selects, also where the clipping loads the outputs late. */
static void
test_viewport_index(void)
{
   struct sim_vertex verts[6];
   circle_vertices(verts, ARRAY_SIZE(verts));
   for (unsigned v = 0; v < ARRAY_SIZE(verts); ++v)
      verts[v].dist[0] = 1.0f;

   for (unsigned i = 0; i < 16; ++i) {
      const bool xfb = i & 1, last = i & 2, clip = i & 4, one = i & 8;
      /* The other vertices select a tiny viewport. */
      const unsigned viewport = one ? 0 : HK_MAX_VIEWPORTS - 1;
      for (unsigned v = 0; v < ARRAY_SIZE(verts); ++v)
         verts[v].viewport = one || v % 3 == (last ? 2 : 0) ? viewport : 1;

      const struct sim_draw draw = {
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
         .verts = verts,
         .count = ARRAY_SIZE(verts),
         .instances = 1,
         .vs =
            {
               .outputs = VARYING_BIT_POS | VARYING_BIT_VAR(0) |
                          VARYING_BIT_VIEWPORT |
                          (clip ? VARYING_BIT_CLIP_DIST0 : 0),
               .clips = clip,
               .xfb = xfb,
            },
         .conservative = true,
         .provoking_last = last,
         .capture = xfb,
         .flat = ~UINT64_C(0),
         .viewport = viewport,
      };
      struct sim_result *r = &result[0];
      sim_run_draw(&draw, r);
      CHECK(r->tris > 2);
      check_dilation(r, verts, 2);
      for (unsigned t = 0; t < r->tris; ++t) {
         for (unsigned v = 0; v < 3; ++v)
            CHECK(r->tri[t][v].viewport == viewport);
      }
   }
}

/* The emitted triangles end at the framebuffer: long ones are too thin at a cut
 * corner for the hardware to interpolate well. One that is next to the
 * framebuffer leaves none. */
static void
test_framebuffer_bounds(void)
{
   /* An edge goes through row 30, and the triangle is above it. */
   static const float xy[6][2] = {
      {-100, -0.2f}, {100, 0.1f}, {0, 110}, {150, 0}, {250, 10}, {160, 120},
   };
   struct sim_vertex verts[6];
   circle_vertices(verts, ARRAY_SIZE(verts));
   for (unsigned v = 0; v < ARRAY_SIZE(verts); ++v) {
      memcpy(verts[v].pos, xy[v], sizeof(xy[v]));
      for (unsigned c = 0; c < 8; ++c)
         verts[v].dist[c] = 1.0f;
   }

   for (unsigned i = 0; i < 9; ++i) {
      const bool xfb = i & 1, clip = i & 2;
      /* The last one has no gl_ViewportIndex. */
      const unsigned viewport = i < 4 ? HK_MAX_VIEWPORTS - 1 : 0;
      for (unsigned v = 0; v < ARRAY_SIZE(verts); ++v)
         verts[v].viewport = viewport;

      struct sim_draw draw = {
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
         .verts = verts,
         .count = ARRAY_SIZE(verts),
         .instances = 1,
         .vs =
            {
               .outputs = VARYING_BIT_POS | VARYING_BIT_VAR(0) |
                          VARYING_BIT_VIEWPORT |
                          (clip ? VARYING_BIT_CLIP_DIST0 : 0),
               .clips = clip,
               .xfb = xfb,
            },
         .conservative = true,
         .capture = xfb,
         .flat = ~UINT64_C(0),
         .viewport = viewport,
      };
      if (i == 8) {
         draw.vs = captured_stage;
         draw.capture = true;
      }
      struct sim_result *r = &result[0];
      sim_run_draw(&draw, r);

      const float end = 1.0f + 1.5f * 2.0f / VIEW;
      for (unsigned t = 0; t < r->tris; ++t) {
         for (unsigned v = 0; v < 3; ++v) {
            const float *pos = r->tri[t][v].pos;
            const float x = pos[0] / pos[3], y = pos[1] / pos[3];
            if (!(fabsf(x) <= end && fabsf(y) <= end))
               fprintf(stderr, "case %u: a vertex at %g %g\n", i, x, y);
            CHECK(fabsf(x) <= end && fabsf(y) <= end);
         }
         CHECK(r->tri[t][0].var[0] < 30.0f);
      }
      const struct sim_pixels drawn = sim_shade(r, NULL, 0, NULL);
      CHECK(pixel_count(&drawn) == (VIEW - 30) * VIEW);
   }
}

/* An interface of `vec3s` vec3 outputs and `vec4s` vec4 outputs after them. */
static struct sim_stage
narrow_stage(unsigned vec3s, unsigned vec4s, uint64_t others)
{
   struct sim_stage stage = {
      .outputs = VARYING_BIT_POS | others |
                 BITFIELD64_RANGE(VARYING_SLOT_VAR0, vec3s + vec4s),
   };
   memset(stage.comps, 3, vec3s);
   memset(stage.comps + vec3s, 4, vec4s);
   return stage;
}

/* Issue #3770: the stages that the driver adds passed every output on as a
 * vec4, so draws with up to 32 outputs took more words than the hardware
 * interpolates and were refused, although their own outputs fit. */
static void
test_narrow_outputs(void)
{
   /* Dilating this many outputs takes long to compile. */
   enum { DILATE = 1, CAPTURE = 2, BOTH = 4, ALL = 7 };
   static const struct {
      unsigned vec3s, vec4s, tests, words;
      uint64_t others; /* outputs of the vertex stage beside those */
      uint64_t read;   /* inputs of the fragment shader beside those */
      unsigned culls;  /* cull distances, which take another word each */
      bool per_vertex; /* VAR0 is read per vertex */
      bool padded;     /* vec4 outputs fit */
   } cases[] = {
      /* 101 components with gl_Position. The driver adds Layer. */
      {31, 1, ALL, 98},
      /* 128 components with gl_Position, all that the API allows. */
      {1, 30, ALL, 124, VARYING_BIT_VIEWPORT, VARYING_BIT_VIEWPORT},
      {1, 30, DILATE, 124, 0, VARYING_BIT_PRIMITIVE_ID},
      {1, 30, CAPTURE, 124, VARYING_BIT_LAYER, VARYING_BIT_LAYER},
      /* Those leave no word for gl_PrimitiveID. */
      {1, 30, CAPTURE, 124, VARYING_BIT_LAYER, VARYING_BIT_PRIMITIVE_ID},
      /* 31 vec4 outputs would not either, but these do. */
      {30, 1, DILATE | CAPTURE, 96, 0, VARYING_BIT_PRIMITIVE_ID},
      {30, 1, CAPTURE, 96, VARYING_BIT_PRIMITIVE_ID, VARYING_BIT_PRIMITIVE_ID},
      /* The driver adds the three vertex indices. */
      {31, 1, CAPTURE, 101, .per_vertex = true},
      {30, 0, CAPTURE, 97, .culls = 3},
      {0, 30, CAPTURE, 124, .read = VARYING_BIT_PRIMITIVE_ID, .culls = 2},
      /* Without gl_PrimitiveID, 31 vec4 outputs fit. */
      {30, 1, CAPTURE, 124, .padded = true},
      {2, 0, ALL, 9, .padded = true},
   };

   struct hk_graphics_state *gfx = &sim->cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &sim->cmd.vk.dynamic_graphics_state;
   struct sim_vertex verts[6];
   circle_vertices(verts, ARRAY_SIZE(verts));
   for (unsigned v = 0; v < ARRAY_SIZE(verts); ++v) {
      for (unsigned i = 0; i < ARRAY_SIZE(verts[v].more); ++i) {
         for (unsigned c = 0; c < 4; ++c)
            verts[v].more[i][c] = 1000.0f * v + 4.0f * i + c + 1.0f;
      }
      verts[v].prim = 5;
      verts[v].layer = 3;
      verts[v].viewport = v % 3 ? 1 : 2;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const unsigned vars = cases[i].vec3s + cases[i].vec4s;
      const uint64_t others =
         cases[i].others | (cases[i].culls ? VARYING_BIT_CLIP_DIST0 : 0);
      const bool reads_id = cases[i].read & VARYING_BIT_PRIMITIVE_ID;
      const bool passes_id =
         reads_id &&
         (cases[i].words < 124 ||
          (!cases[i].others && !cases[i].culls &&
           3 * cases[i].vec3s + 4 * cases[i].vec4s < 124));
      u_foreach_bit(test, cases[i].tests) {
         const bool xfb = test != 0, conservative = test != 1;
         struct sim_draw draw = {
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            .verts = verts,
            .count = ARRAY_SIZE(verts),
            .instances = 1,
            .vs = narrow_stage(cases[i].vec3s, cases[i].vec4s, others),
            .conservative = conservative,
            .capture = xfb,
            .flat = ~UINT64_C(0),
            .per_vertex = cases[i].per_vertex ? VARYING_BIT_VAR(0) : 0,
            .primitive_id = reads_id,
            .viewport = others & VARYING_BIT_VIEWPORT ? 2 : 0,
         };
         draw.vs.xfb = xfb;
         draw.vs.culls = cases[i].culls;
         struct sim_result *r = &result[0];
         sim_run_draw(&draw, r);

         struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];
         struct hk_api_shader *cons = gfx->conservative_gs;
         CHECK(!!cons == (test == 2));
         const struct hk_shader *hw = hk_bound_hw_vs(gfx);
         const struct agx_unlinked_uvs_layout *uvs = &hw->info.uvs;
         if (uvs->user_size != cases[i].words)
            fprintf(stderr, "case %u test %u: %u\n", i, test, uvs->user_size);
         CHECK(uvs->user_size == cases[i].words);
         for (unsigned var = 0; var < vars; ++var) {
            CHECK(uvs->components[VARYING_SLOT_VAR0 + var] ==
                  (cases[i].padded ? 4 : draw.vs.comps[var]));
         }
         CHECK(!!(uvs->written & VARYING_BIT_PRIMITIVE_ID) == passes_id);

         /* The draw is accepted, also if gl_Layer is read. */
         bool generated;
         const uint64_t inputs =
            BITFIELD64_RANGE(VARYING_SLOT_VAR0, vars) | cases[i].read;
         CHECK(sim_links_interface(&draw.vs, inputs, &generated));
         CHECK(generated == (reads_id && !passes_id));
         CHECK(sim_links_interface(&draw.vs, inputs | VARYING_BIT_LAYER,
                                   &generated));

         static const unsigned order[] = {0, 1, 2, 3, 4, 5};
         if (xfb)
            check_capture(r, &draw, order, 2, 2);

         CHECK(conservative ? r->tris > 2 : r->tris == 2);
         if (conservative)
            check_dilation(r, verts, 2);
         unsigned seen = 0;
         for (unsigned t = 0; t < r->tris; ++t) {
            const unsigned prim = r->tri[t][0].var[0] / 30.0f;
            CHECK(prim < 2);
            seen |= BITFIELD_BIT(prim);
            for (unsigned v = 0; v < 3; ++v) {
               struct sim_vertex *out = &r->tri[t][v];
               struct sim_vertex *in =
                  &verts[3 * prim + (conservative ? 0 : v)];
               for (unsigned var = 0; var < vars; ++var) {
                  const unsigned slot = VARYING_SLOT_VAR0 + var;
                  const unsigned comps = draw.vs.comps[var];
                  const float *value = sim_slot(out, slot);
                  CHECK(!memcmp(value, sim_slot(in, slot), 4 * comps));
                  /* A component that the vertex stage does not write is passed
                   * on only with padding. */
                  if (comps < 4 && !cases[i].padded)
                     CHECK(value[3] == 0.0f);
               }
               if (passes_id) {
                  CHECK(out->prim ==
                        (others & VARYING_BIT_PRIMITIVE_ID ? in->prim : prim));
               }
               CHECK(!(others & VARYING_BIT_LAYER) || out->layer == in->layer);
               CHECK(!(others & VARYING_BIT_VIEWPORT) ||
                     out->viewport == in->viewport);
            }
         }
         CHECK(seen == 0x3);

         /* Draws whose outputs fit as vec4 share the shaders of such outputs,
          * and others must not get them. */
         struct hk_shader *vs = &sim->vs->variants[HK_VS_VARIANT_SW];
         if (4 * vars <= 124 && !conservative && !others) {
            struct sim_stage vec4s = narrow_stage(0, vars, others);
            vec4s.xfb = xfb;
            sim_set_stage(vs, &vec4s);
            /* The buffer gets the components of the captured output, too. */
            nir_xfb_info *info = &vs->info.xfb_info;
            info->outputs[info->output_count - 1].component_mask =
               nir_component_mask(draw.vs.comps[0]);
            sim_select();
            CHECK((gfx->shaders[MESA_SHADER_GEOMETRY] == gs) ==
                  cases[i].padded);
         }

         /* The evaluation shader decides after tessellation. */
         gfx->shaders[MESA_SHADER_TESS_EVAL] = sim->tes;
         gfx->tess.prim = MESA_PRIM_TRIANGLES;
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
         const struct sim_stage position = {.outputs = VARYING_BIT_POS};
         sim_set_stage(vs, &position);
         sim_set_stage(&sim->tes->variants[HK_VS_VARIANT_SW], &draw.vs);
         sim_select();
         CHECK(gfx->shaders[MESA_SHADER_GEOMETRY] == gs);
         CHECK(gfx->conservative_gs == cons);
         gfx->shaders[MESA_SHADER_TESS_EVAL] = NULL;
         dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

         /* So does a geometry shader of the application. */
         if (test == 2) {
            sim_set_stage(hk_rast_sw_gs_variant(sim->app_gs), &draw.vs);
            sim->app_gs->variants[HK_GS_VARIANT_RAST].info.gs.mode =
               MESA_PRIM_TRIANGLE_STRIP;
            hk_cmd_bind_graphics_shader(&sim->cmd, MESA_SHADER_GEOMETRY,
                                        sim->app_gs);
            sim_select();
            CHECK(gfx->shaders[MESA_SHADER_GEOMETRY] == sim->app_gs);
            CHECK(gfx->conservative_gs == cons);
         }
      }
   }

   /* Line stipple takes two words, which 31 vec4 outputs do not leave. */
   sim_reset();
   hk_any_variant(sim->fs)->info.fs.per_vertex_inputs = 0;
   sim_set_reads_primitive_id(false);
   const struct sim_stage stage = narrow_stage(30, 1, 0);
   sim_set_stage(&sim->vs->variants[HK_VS_VARIANT_SW], &stage);
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   dyn->rs.line.mode = VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
   dyn->rs.line.stipple.enable = true;
   sim_select();
   CHECK(gfx->shaders[MESA_SHADER_GEOMETRY]);
   const struct agx_unlinked_uvs_layout *uvs = &hk_bound_hw_vs(gfx)->info.uvs;
   CHECK(uvs->components[AGX_LINE_STIPPLE_SLOT] == 2);
   CHECK(uvs->user_size == 94 + 2 + 1);
}

/* Which geometry stages each state binds, and that a draw which changes
 * neither leaves the geometry stage clean. */
static void
test_selection(void)
{
   struct hk_graphics_state *gfx = &sim->cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &sim->cmd.vk.dynamic_graphics_state;
   const uint32_t gs_dirty = BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   struct sim_stage plain = captured_stage;
   plain.xfb = false;

#define GS gfx->shaders[MESA_SHADER_GEOMETRY]
#define SELECT(...)                                                            \
   do {                                                                        \
      __VA_ARGS__;                                                             \
      gfx->shaders_dirty = 0;                                                  \
      sim_select();                                                            \
   } while (0)

   sim_reset();
   hk_any_variant(sim->fs)->info.fs.per_vertex_inputs = 0;
   sim_set_reads_primitive_id(false);
   struct hk_shader *vs = &sim->vs->variants[HK_VS_VARIANT_SW];
   sim_set_stage(vs, &captured_stage);

   /* The capture of conservative draws is the same program as that of others. */
   SELECT((void)0);
   struct hk_api_shader *capture = GS;
   CHECK(capture && !is_conservative(capture) && !gfx->conservative_gs);
   CHECK(hk_main_gs_variant(capture)->info.gs.xfb);
   SELECT(sim_set_conservative(true));
   struct hk_api_shader *chained = gfx->conservative_gs;
   CHECK(GS == capture && chained && is_conservative(chained));
   CHECK(!hk_main_gs_variant(chained)->info.gs.xfb);
   CHECK(hk_bound_hw_vs(gfx) == &chained->variants[HK_GS_VARIANT_RAST]);
   CHECK(hk_bound_hw_vs(gfx)->info.clip_distance_array_size == 0);
   CHECK(hk_bound_hw_vs(gfx)->info.cull_distance_array_size == 0);
   CHECK(gfx->shaders_dirty & gs_dirty);

   SELECT((void)0);
   CHECK(GS == capture && gfx->conservative_gs == chained);
   CHECK(!(gfx->shaders_dirty & gs_dirty));

   SELECT(sim_set_conservative(false));
   CHECK(GS == capture && !gfx->conservative_gs);
   CHECK(gfx->shaders_dirty & gs_dirty);

   /* Overestimation applies to filled triangles. */
   sim_set_conservative(true);
   SELECT(dyn->rs.polygon_mode = VK_POLYGON_MODE_LINE);
   CHECK(GS == capture && !gfx->conservative_gs);
   SELECT(dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL);
   CHECK(GS == capture && gfx->conservative_gs == chained);
   SELECT(dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
   CHECK(GS && GS != capture && !gfx->conservative_gs);
   SELECT(dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   CHECK(GS == capture && gfx->conservative_gs == chained);

   /* Without transform feedback one stage dilates. */
   SELECT(sim_set_stage(vs, &plain));
   struct hk_api_shader *single = GS;
   CHECK(single && is_conservative(single) && !gfx->conservative_gs);
   CHECK(hk_bound_hw_vs(gfx)->info.cull_distance_array_size == 0);
   SELECT((void)0);
   CHECK(GS == single && !(gfx->shaders_dirty & gs_dirty));
   SELECT(sim_set_conservative(false));
   CHECK(!GS && !gfx->conservative_gs);

   /* From the chain to no geometry stage at all. */
   sim_set_conservative(true);
   SELECT(sim_set_stage(vs, &captured_stage));
   CHECK(GS == capture && gfx->conservative_gs == chained);
   sim_set_conservative(false);
   SELECT(sim_set_stage(vs, &plain));
   CHECK(!GS && !gfx->conservative_gs && (gfx->shaders_dirty & gs_dirty));

   /* The chained stage serves PerVertexKHR inputs. */
   hk_any_variant(sim->fs)->info.fs.per_vertex_inputs = VARYING_BIT_VAR(0);
   sim_set_conservative(true);
   SELECT(sim_set_stage(vs, &captured_stage));
   CHECK(GS == capture && gfx->conservative_gs);
   CHECK(gfx->conservative_gs != chained);
   hk_any_variant(sim->fs)->info.fs.per_vertex_inputs = 0;
   SELECT((void)0);
   CHECK(GS == capture && gfx->conservative_gs == chained);

   /* Tessellation: the evaluation shader is captured. */
   gfx->shaders[MESA_SHADER_TESS_EVAL] = sim->tes;
   gfx->tess.prim = MESA_PRIM_TRIANGLES;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
   sim_set_stage(vs, &plain);
   SELECT(
      sim_set_stage(&sim->tes->variants[HK_VS_VARIANT_SW], &captured_stage));
   CHECK(GS == capture && gfx->conservative_gs == chained);
   SELECT(gfx->tess.prim = MESA_PRIM_LINES);
   CHECK(GS && GS != capture && !gfx->conservative_gs);
   gfx->shaders[MESA_SHADER_TESS_EVAL] = NULL;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

   /* An application geometry shader stays bound before the same stage. */
   struct hk_shader *rast_sw = hk_rast_sw_gs_variant(sim->app_gs);
   sim_set_stage(rast_sw, &captured_stage);
   sim->app_gs->variants[HK_GS_VARIANT_RAST].info.gs.mode =
      MESA_PRIM_TRIANGLE_STRIP;
   SELECT(hk_cmd_bind_graphics_shader(&sim->cmd, MESA_SHADER_GEOMETRY,
                                      sim->app_gs));
   CHECK(GS == sim->app_gs && gfx->conservative_gs == chained);
   SELECT((void)0);
   CHECK(gfx->conservative_gs == chained && !(gfx->shaders_dirty & gs_dirty));
   /* Only that shader can give the fragment shader a gl_PrimitiveID. */
   SELECT(sim_set_reads_primitive_id(true));
   CHECK(GS == sim->app_gs && gfx->conservative_gs == chained);
   sim_set_reads_primitive_id(false);
   SELECT(sim_set_conservative(false));
   CHECK(GS == sim->app_gs && !gfx->conservative_gs);
   CHECK(gfx->shaders_dirty & gs_dirty);
#undef SELECT
#undef GS
}

/* Geometry shaders as of an application: they emit the triangle that they get
 * twice, or once if its index is even. */
static void
app_gs_twice(nir_builder *b, const void *key)
{
   hk_nir_passthrough_gs_native(b, key);
   nir_end_primitive(b, 0);
   hk_nir_passthrough_gs_native(b, key);
   b->shader->info.gs.vertices_out = 6;
}

static void
app_gs_uneven(nir_builder *b, const void *key)
{
   hk_nir_passthrough_gs_native(b, key);
   nir_end_primitive(b, 0);
   nir_def *odd = nir_iand_imm(b, nir_load_primitive_id(b), 1);
   nir_push_if(b, nir_ine_imm(b, odd, 0));
   hk_nir_passthrough_gs_native(b, key);
   nir_end_primitive(b, 0);
   nir_pop_if(b, NULL);
   b->shader->info.gs.vertices_out = 6;
}

static struct hk_api_shader *
sim_compile_app_gs(hk_internal_builder_t builder, const struct sim_stage *vs)
{
   struct hk_shader *last = &sim->vs->variants[HK_VS_VARIANT_SW];
   sim_set_stage(last, vs);
   struct poly_passthrough_gs_key gs = {
      .prim = MESA_PRIM_TRIANGLES,
      .outputs = vs->outputs,
      .clip_distance_array_size = vs->clips,
      .cull_distance_array_size = vs->culls,
   };
   hk_added_gs_set_components(&gs, last, gs.outputs, 0, 0);

   const size_t capacity = 1 + poly_passthrough_gs_key_size(0);
   struct hk_internal_key *key = calloc(1, sizeof(*key) + capacity);
   CHECK(key);
   key->builder = builder;
   key->key_size = hk_meta_gs_pack_key(key->key, HK_META_GS_NATIVE, &gs);
   CHECK(key->key_size <= capacity);

   VkResult result;
   struct hk_api_shader *s =
      hk_build_meta_shader_locked(&sim->dev, key, &gs, &result);
   CHECK(s && result == VK_SUCCESS);
   free(key);
   s->is_passthrough = false;
   return s;
}

/* The query of a transform feedback stream counts the primitives that a
 * geometry shader emits while transform feedback is active. A shader without
 * a captured output has no transform feedback info, and still has to run the
 * programs that count, also if no other query needs them. */
static void
test_stream_query(void)
{
   struct sim_vertex verts[9];
   circle_vertices(verts, ARRAY_SIZE(verts));

   static const struct {
      hk_internal_builder_t builder;
      unsigned words, prims;
   } cases[] = {
      {app_gs_twice, 0, 2 * (2 + 2 + 2)},
      {app_gs_uneven, 1, 2 * (1 + 2 + 1)},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct sim_draw draw = {
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
         .verts = verts,
         .count = ARRAY_SIZE(verts),
         .instances = 2,
         .vs = captured_stage,
      };
      draw.vs.xfb = false;
      draw.app_gs = sim_compile_app_gs(cases[i].builder, &draw.vs);
      const struct poly_gs_info *info =
         &hk_count_gs_variant(draw.app_gs)->info.gs;
      CHECK(!info->xfb && !info->prefix_sum);
      CHECK(info->count_words == cases[i].words);

      for (unsigned capture = 0; capture < 2; ++capture) {
         struct sim_result *r = &result[0];
         draw.capture = capture;
         sim_run_draw(&draw, r);
         CHECK(r->tris == cases[i].prims);
         CHECK(r->needed == (capture ? cases[i].prims : 0));
         CHECK(r->xfb_offset == 0 && r->xfb[0] == XFB_FILL);
      }
   }
}

int
main(int argc, char **argv)
{
   static const struct {
      const char *name;
      enum agx_chip chip;
      void (*test)(void); /* only this one, which takes long */
   } chips[] = {
      {"g13g", AGX_CHIP_G13G},
      {"g16g", AGX_CHIP_G16G},
      {"g17p", AGX_CHIP_G17P},
      {"full_g15g", AGX_CHIP_G15G, test_full_interfaces},
      {"full_g16g", AGX_CHIP_G16G, test_full_interfaces},
      {"full_g17p", AGX_CHIP_G17P, test_full_interfaces},
      {"full_g17g", AGX_CHIP_G17G, test_full_interfaces},
      {"full_g18g", AGX_CHIP_G18G, test_full_interfaces},
      {"narrow_g15g", AGX_CHIP_G15G, test_narrow_outputs},
      {"narrow_g16g", AGX_CHIP_G16G, test_narrow_outputs},
      {"narrow_g17p", AGX_CHIP_G17P, test_narrow_outputs},
      {"narrow_g17g", AGX_CHIP_G17G, test_narrow_outputs},
      {"narrow_g18g", AGX_CHIP_G18G, test_narrow_outputs},
      {"shared_g13g", AGX_CHIP_G13G, test_shared_location},
      {"shared_g17p", AGX_CHIP_G17P, test_shared_location},
      {"shared_g17g", AGX_CHIP_G17G, test_shared_location},
      {"shared_g18g", AGX_CHIP_G18G, test_shared_location},
      {"stream_query_g13g", AGX_CHIP_G13G, test_stream_query},
      {"stream_query_g17p", AGX_CHIP_G17P, test_stream_query},
      {"stream_query_g17g", AGX_CHIP_G17G, test_stream_query},
   };

   glsl_type_singleton_init_or_ref();
   unsigned tested = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (argc > 1 && strcmp(argv[1], chips[i].name))
         continue;

      sim_init(chips[i].chip);
      if (chips[i].test) {
         chips[i].test();
         sim_fini();
         tested++;
         continue;
      }
      test_selection();
      test_capture();
      test_cull_distance();
      test_statistics();
      test_provoking_vertex();
      test_per_vertex();
      test_primitive_id();
      test_primitive_id_of_draw();
      test_viewport_index();
      test_framebuffer_bounds();
      sim_fini();
      tested++;
   }
   glsl_type_singleton_decref();
   CHECK(tested);
   printf("hk_conservative_xfb tests passed.\n");
   return 0;
}
