/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* The queries that count what the vertex stages of a draw do, on M5.
 *
 * With a geometry shader, and with tessellation if the draw module has LLVM,
 * the draw module runs these stages on the CPU. So the results are right under
 * the no-op DRM shim, too. For other draws a kernel counts on the GPU, which
 * does not run here: check that it is launched, and that the draw stays. With
 * rasterizer discard, that kernel is all that is left of the draw.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "poly/tessellator.h"
#include "util/driconf.h"
#include "util/u_dynarray.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* Report every case that fails, not only the first. */
static unsigned failures;

static void
expect(const char *draw, const char *what, uint64_t value, uint64_t expected)
{
   if (value != expected) {
      printf("FAIL: %s: %s is %llu, not %llu\n", draw, what,
             (unsigned long long)value, (unsigned long long)expected);
      failures++;
   }
}

/*
 * Shaders
 */
static const struct pipe_shader_state *
finish(nir_builder *b, struct pipe_shader_state *state)
{
   nir_shader_gather_info(b->shader, b->impl);
   nir_validate_shader(b->shader, "test shader");
   *state = (struct pipe_shader_state){
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b->shader,
   };
   return state;
}

static nir_variable *
output(nir_builder *b, gl_varying_slot slot, const struct glsl_type *type)
{
   return nir_create_variable_with_location(b->shader, nir_var_shader_out, slot,
                                            type);
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *x = nir_fmul_imm(&b, nir_u2f32(&b, nir_load_vertex_id(&b)), 0.01);
   nir_store_var(&b, output(&b, VARYING_SLOT_POS, glsl_vec4_type()),
                 nir_vec4(&b, x, x, nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                 0xf);
   struct pipe_shader_state state;
   return pctx->create_vs_state(pctx, finish(&b, &state));
}

static void *
create_tcs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_CTRL,
                                                  &agx_nir_options, "tcs");
   b.shader->info.tess.tcs_vertices_out = 3;
   nir_variable *inner =
      output(&b, VARYING_SLOT_TESS_LEVEL_INNER, glsl_vec2_type());
   nir_variable *outer =
      output(&b, VARYING_SLOT_TESS_LEVEL_OUTER, glsl_vec4_type());
   inner->data.patch = true;
   outer->data.patch = true;
   nir_store_var(&b, inner, nir_imm_vec2(&b, 1, 1), 0x3);
   nir_store_var(&b, outer, nir_imm_vec4(&b, 1, 1, 1, 1), 0xf);

   /* nir_create_variable_with_location() does not take a sized array. */
   const struct glsl_type *unsized = glsl_array_type(glsl_vec4_type(), 0, 0);
   nir_variable *in = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_POS, unsized);
   nir_variable *out = output(&b, VARYING_SLOT_POS, unsized);
   in->type = glsl_array_type(glsl_vec4_type(), 32, 0);
   out->type = glsl_array_type(glsl_vec4_type(), 3, 0);
   nir_def *id = nir_load_invocation_id(&b);
   nir_store_array_var(&b, out, id, nir_load_array_var(&b, in, id), 0xf);
   struct pipe_shader_state state;
   return pctx->create_tcs_state(pctx, finish(&b, &state));
}

static void *
create_tes(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_store_var(
      &b, output(&b, VARYING_SLOT_POS, glsl_vec4_type()),
      nir_vec4(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
               nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
      0xf);
   struct pipe_shader_state state;
   return pctx->create_tes_state(pctx, finish(&b, &state));
}

static nir_builder
begin_gs(enum mesa_prim prim, unsigned vertices, unsigned stream)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options, "gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = prim;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = vertices;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = BITFIELD_BIT(stream);
   return b;
}

/* Two triangles for each triangle */
static void *
create_gs(struct pipe_context *pctx)
{
   nir_builder b = begin_gs(MESA_PRIM_TRIANGLE_STRIP, 4, 0);
   nir_variable *pos = output(&b, VARYING_SLOT_POS, glsl_vec4_type());
   for (unsigned v = 0; v < 4; ++v) {
      nir_store_var(&b, pos, nir_imm_vec4(&b, v & 1, v >> 1, 0, 1), 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   struct pipe_shader_state state;
   return pctx->create_gs_state(pctx, finish(&b, &state));
}

/* No primitive: it never emits a vertex, so that it has no active stream */
static void *
create_silent_gs(struct pipe_context *pctx)
{
   nir_builder b = begin_gs(MESA_PRIM_TRIANGLE_STRIP, 1, 0);
   b.shader->info.gs.active_stream_mask = 0;
   nir_store_var(&b, output(&b, VARYING_SLOT_POS, glsl_vec4_type()),
                 nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
   struct pipe_shader_state state;
   return pctx->create_gs_state(pctx, finish(&b, &state));
}

/* One point for each triangle, in stream 1 and for transform feedback only */
#define POINT_VALUE 5.0f

static void *
create_stream_gs(struct pipe_context *pctx)
{
   nir_builder b = begin_gs(MESA_PRIM_POINTS, 1, 1);
   nir_store_var(&b, output(&b, VARYING_SLOT_POS, glsl_vec4_type()),
                 nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
   nir_variable *var = output(&b, VARYING_SLOT_VAR0, glsl_vec4_type());
   var->data.stream = 1;
   var->data.explicit_xfb_buffer = 1;
   var->data.xfb.stride = 16;
   var->data.explicit_offset = 1;
   nir_store_var(&b, var, nir_replicate(&b, nir_imm_float(&b, POINT_VALUE), 4),
                 0xf);
   nir_emit_vertex(&b, .stream_id = 1);
   nir_end_primitive(&b, .stream_id = 1);

   struct pipe_shader_state state;
   finish(&b, &state);
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 4;
   state.stream_output = (struct pipe_stream_output_info){
      .num_outputs = 1,
      .stride = {4},
      .output[0] = {.register_index = 1, .num_components = 4, .stream = 1},
   };
   return pctx->create_gs_state(pctx, &state);
}

static void *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   for (unsigned i = 0; i < 2; ++i) {
      nir_variable *out = nir_create_variable_with_location(
         b.shader, nir_var_shader_out, FRAG_RESULT_DATA0 + i, glsl_vec4_type());
      nir_store_var(&b, out, nir_imm_vec4(&b, 0, 1, 0, 1), 0xf);
   }
   struct pipe_shader_state state;
   return pctx->create_fs_state(pctx, finish(&b, &state));
}

/*
 * Watch the draws that reach the hardware, which are the innermost ones: the
 * driver calls draw_vbo again for each part of a draw that it takes apart.
 */
static void (*real_draw_vbo)(struct pipe_context *,
                             const struct pipe_draw_info *, unsigned,
                             const struct pipe_draw_indirect_info *,
                             const struct pipe_draw_start_count_bias *,
                             unsigned);
static bool nested;
static unsigned hw_draws, lost_draws, kernels;

/* The query of query_draw(), the draws that let a kernel write to it, and those
 * where it is a kernel that tessellates */
static struct agx_query *active_query;
static unsigned counted_draws, tess_counted_draws;

/*
 * Whether the kernels that tessellate got the address of the active query. For
 * the evaluation shader it is in their parameters, for the clipper it is an
 * argument that follows the address of these parameters.
 */
static bool
tess_kernels_count(struct agx_batch *batch)
{
   const uint64_t params = batch->uniforms.tess_params;
   const uint64_t query = active_query->ptr.gpu;

   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, it) {
      struct agx_bo *bo = *it;
      const uint8_t *map = agx_bo_map(bo);
      CHECK(map);

      if (params >= bo->va->addr && params < bo->va->addr + bo->size) {
         struct poly_tess_params p;
         memcpy(&p, map + (params - bo->va->addr), sizeof(p));
         if (p.statistic == query)
            return true;
      }

      uint64_t args[3];
      for (size_t i = 0; i + sizeof(args) <= bo->size; i += 4) {
         memcpy(args, map + i, sizeof(args));
         if (args[0] == params && (args[1] == query || args[2] == query))
            return true;
      }
   }
   return false;
}

static void
hook_draw_vbo(struct pipe_context *pctx, const struct pipe_draw_info *info,
              unsigned drawid_offset,
              const struct pipe_draw_indirect_info *indirect,
              const struct pipe_draw_start_count_bias *draws,
              unsigned num_draws)
{
   nested = false;
   real_draw_vbo(pctx, info, drawid_offset, indirect, draws, num_draws);

   if (!nested) {
      const struct agx_context *ctx = agx_context(pctx);
      struct agx_batch *batch = ctx->batch;
      const bool discard = ctx->rast->base.rasterizer_discard;
      hw_draws++;
      /* A draw that only the CPU counts does not need a batch for discard. */
      lost_draws += batch ? (!batch->draws && !discard) ||
                               batch->draws_refused || batch->native_rejected
                          : !discard;
      if (batch) {
         /* The stages of draws that go through them together */
         agx_m5_flush_tess(batch);
         kernels += util_dynarray_num_elements(&batch->cdm_dispatch,
                                               struct agx_cdm_dispatch);
         if (active_query) {
            const unsigned i = agx_batch_idx(batch);
            counted_draws +=
               active_query->writer_generation[i] == ctx->batches.generation[i];
            tess_counted_draws += ctx->in_tess && tess_kernels_count(batch);
         }
      }
   }
   nested = true;
}

/* If set, query_draw() passes the arguments of its draw in this buffer. */
static struct pipe_resource *indirect_args;

static void
set_indirect(struct pipe_context *pctx, bool indirect)
{
   pipe_resource_reference(&indirect_args, NULL);
   if (indirect) {
      indirect_args =
         pipe_buffer_create(pctx->screen, PIPE_BIND_COMMAND_ARGS_BUFFER,
                            PIPE_USAGE_DEFAULT, 5 * sizeof(uint32_t));
      CHECK(indirect_args);
   }
}

/* The result of a query that is active for one draw */
static uint64_t
query_draw(struct pipe_context *pctx, unsigned type, unsigned index,
           const struct pipe_draw_info *info, unsigned count)
{
   const struct pipe_draw_start_count_bias draw = {.count = count};
   const struct pipe_draw_indirect_info indirect = {
      .buffer = indirect_args,
      .draw_count = 1,
   };
   if (indirect_args) {
      const uint32_t args[5] = {count, info->instance_count};
      pipe_buffer_write(pctx, indirect_args, 0, sizeof(args), args);
   }
   struct pipe_query *query = pctx->create_query(pctx, type, index);
   CHECK(query && pctx->begin_query(pctx, query));

   hw_draws = lost_draws = kernels = counted_draws = tess_counted_draws = 0;
   active_query = (struct agx_query *)query;
   if (indirect_args) {
      /* Only the buffer has the counts, as for an API draw. */
      const struct pipe_draw_start_count_bias none = {0};
      struct pipe_draw_info unknown = *info;
      unknown.instance_count = 0;
      unknown.max_index = ~0u;
      pctx->draw_vbo(pctx, &unknown, 0, &indirect, &none, 1);
   } else {
      pctx->draw_vbo(pctx, info, 0, NULL, &draw, 1);
   }
   active_query = NULL;
   CHECK(pctx->end_query(pctx, query));

   union pipe_query_result result = {0};
   CHECK(pctx->get_query_result(pctx, query, true, &result));
   pctx->destroy_query(pctx, query);
   pctx->flush(pctx, NULL, 0);
   return result.u64;
}

/*
 * Draws whose vertex stages run on the CPU
 */
#define NOT_CHECKED UINT64_MAX

static const char *const statistics[] = {
   [PIPE_STAT_QUERY_IA_VERTICES] = "input vertices",
   [PIPE_STAT_QUERY_IA_PRIMITIVES] = "input primitives",
   [PIPE_STAT_QUERY_VS_INVOCATIONS] = "vertex shader invocations",
   [PIPE_STAT_QUERY_GS_INVOCATIONS] = "geometry shader invocations",
   [PIPE_STAT_QUERY_GS_PRIMITIVES] = "geometry shader primitives",
   [PIPE_STAT_QUERY_C_INVOCATIONS] = "clipper input primitives",
   [PIPE_STAT_QUERY_C_PRIMITIVES] = "clipper output primitives",
   [PIPE_STAT_QUERY_HS_INVOCATIONS] = "control shader patches",
   [PIPE_STAT_QUERY_DS_INVOCATIONS] = "evaluation shader invocations",
};

static void
test_cpu_draw(struct pipe_context *pctx, const char *name,
              const struct pipe_draw_info *info, unsigned count,
              const uint64_t *expected)
{
   for (unsigned i = 0; i < ARRAY_SIZE(statistics); ++i) {
      if (!statistics[i])
         continue;

      const uint64_t value = query_draw(
         pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE, i, info, count);
      if (expected[i] != NOT_CHECKED)
         expect(name, statistics[i], value, expected[i]);
      expect(name, "number of draws on the GPU", hw_draws, 1);
      /* Without a primitive there is nothing to draw. */
      expect(name, "number of lost draws", lost_draws,
             !expected[PIPE_STAT_QUERY_C_PRIMITIVES]);
      expect(name, "number of kernels", kernels, 0);
   }

   expect(name, "generated primitives",
          query_draw(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0, info, count),
          expected[PIPE_STAT_QUERY_C_INVOCATIONS]);
}

static void
test_cpu_stages(struct pipe_context *pctx, const char *name,
                const struct pipe_draw_info *info, unsigned count,
                const uint64_t *expected)
{
   test_cpu_draw(pctx, name, info, count, expected);

   /* The same draw with its arguments in a buffer, which the CPU has to read */
   char indirect[64];
   snprintf(indirect, sizeof(indirect), "%s, indirect", name);
   set_indirect(pctx, true);
   test_cpu_draw(pctx, indirect, info, count, expected);
   set_indirect(pctx, false);
}

/* A geometry shader that has no output but transform feedback, in stream 1 */
static void
test_stream(struct pipe_context *pctx, struct pipe_screen *screen)
{
   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 2,
   };
   const unsigned count = 6, points = 4, point_B = 16;
   struct pipe_resource *buf = pipe_buffer_create(
      screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, points * point_B);
   CHECK(buf);

   /* No target, one that is too small by a point, and one for all points */
   for (unsigned room = 0; room <= points; room += room ? 1 : points - 1) {
      char name[64];
      snprintf(name, sizeof(name), "stream 1, a target for %u points", room);

      static const struct {
         const char *name;
         unsigned type;
      } queries[] = {
         {"generated primitives", PIPE_QUERY_PRIMITIVES_GENERATED},
         {"captured primitives", PIPE_QUERY_PRIMITIVES_EMITTED},
         {"overflow", PIPE_QUERY_SO_OVERFLOW_PREDICATE},
         {"overflow of any stream", PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE},
      };
      const bool overflow = room == points - 1;
      const uint64_t expected[] = {points, room, overflow, overflow};

      for (unsigned q = 0; q < ARRAY_SIZE(queries); ++q) {
         const float zeros[4 * 4] = {0};
         pipe_buffer_write(pctx, buf, 0, sizeof(zeros), zeros);

         struct pipe_stream_output_target *target = NULL;
         if (room) {
            const unsigned offset = 0;
            target =
               pctx->create_stream_output_target(pctx, buf, 0, room * point_B);
            CHECK(target);
            pctx->set_stream_output_targets(pctx, 1, &target, &offset,
                                            MESA_PRIM_POINTS);
         }

         const bool any =
            queries[q].type == PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE;
         expect(name, queries[q].name,
                query_draw(pctx, queries[q].type, any ? 0 : 1, &info, count),
                expected[q]);

         pctx->set_stream_output_targets(pctx, 0, NULL, NULL, MESA_PRIM_POINTS);
         pipe_so_target_reference(&target, NULL);

         float out[4 * 4];
         pipe_buffer_read(pctx, buf, 0, sizeof(out), out);
         unsigned captured = 0;
         for (unsigned i = 0; i < ARRAY_SIZE(out); ++i)
            captured += out[i] == POINT_VALUE;
         expect(name, "captured values", captured, room * 4);
      }
   }
   pipe_resource_reference(&buf, NULL);
}

/*
 * Draws whose vertex shader runs on the GPU. The CPU counts the input assembly
 * statistics of all but those with a primitive restart, where a kernel does.
 */
static void
test_gpu_stages(struct pipe_context *pctx, const char *name,
                const struct pipe_draw_info *info, unsigned count,
                unsigned passes, unsigned vertices, unsigned primitives)
{
   static const unsigned counters[] = {
      PIPE_STAT_QUERY_IA_VERTICES,    PIPE_STAT_QUERY_IA_PRIMITIVES,
      PIPE_STAT_QUERY_VS_INVOCATIONS, PIPE_STAT_QUERY_C_INVOCATIONS,
      PIPE_STAT_QUERY_C_PRIMITIVES,
   };
   const bool tess = info->mode == MESA_PRIM_PATCHES;
   const bool kernel = info->primitive_restart;

   /* The CPU counts the patches, so this shows the kernels that tessellate. */
   query_draw(pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE,
              PIPE_STAT_QUERY_HS_INVOCATIONS, info, count);
   const unsigned tess_kernels = kernels;
   expect(name, "whether kernels tessellate", tess_kernels != 0, tess);

   for (unsigned i = 0; i < ARRAY_SIZE(counters); ++i) {
      const uint64_t value =
         query_draw(pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE, counters[i],
                    info, count);
      expect(name, "number of draws on the GPU", hw_draws, passes);
      expect(name, "number of lost draws", lost_draws, 0);

      /* One of the kernels that tessellate counts for the clipper. */
      const bool clipper = counters[i] == PIPE_STAT_QUERY_C_INVOCATIONS ||
                           counters[i] == PIPE_STAT_QUERY_C_PRIMITIVES;
      expect(name, "number of kernels", kernels, tess_kernels + kernel);

      /* Nothing runs the kernels here, so what they count stays 0. */
      const bool vertex = counters[i] == PIPE_STAT_QUERY_IA_VERTICES ||
                          counters[i] == PIPE_STAT_QUERY_VS_INVOCATIONS;
      expect(name, statistics[counters[i]], value,
             kernel || (tess && clipper) ? 0 : vertex ? vertices : primitives);
      expect(name, "number of draws whose tessellation counts",
             tess_counted_draws, tess && clipper);
   }

   if (tess) {
      query_draw(pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE,
                 PIPE_STAT_QUERY_DS_INVOCATIONS, info, count);
      expect(name, "number of draws whose tessellation counts",
             tess_counted_draws, 1);
   }

   /* The kernels that tessellate count these, too. Without them the CPU does. */
   query_draw(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0, info, count);
   expect(name, "number of draws on the GPU", hw_draws, passes);
   expect(name, "number of draws whose kernels count generated primitives",
          counted_draws, tess);
}

/* One query for more draws than the compute stream of a batch has room for: it
 * has 512 KiB, and a kernel takes 48 bytes of it. Without a restart there is no
 * kernel, and the CPU has the sum. */
static void
test_many_draws(struct pipe_context *pctx, const char *name,
                const struct pipe_draw_info *info, unsigned count,
                unsigned passes)
{
   const unsigned num_draws = 12000;
   const struct pipe_draw_start_count_bias draw = {.count = count};
   struct pipe_query *query = pctx->create_query(
      pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE, PIPE_STAT_QUERY_IA_VERTICES);
   CHECK(query && pctx->begin_query(pctx, query));

   hw_draws = lost_draws = 0;
   for (unsigned i = 0; i < num_draws; ++i)
      pctx->draw_vbo(pctx, info, 0, NULL, &draw, 1);
   expect(name, "number of draws on the GPU", hw_draws, num_draws * passes);
   expect(name, "number of lost draws", lost_draws, 0);

   CHECK(pctx->end_query(pctx, query));
   union pipe_query_result result = {0};
   CHECK(pctx->get_query_result(pctx, query, true, &result));
   expect(name, "input vertices", result.u64,
          info->primitive_restart
             ? 0
             : (uint64_t)num_draws * count * info->instance_count);
   pctx->destroy_query(pctx, query);
   pctx->flush(pctx, NULL, 0);
}

/* M5 does not launch the kernels that copy a result to a buffer and that clear a
 * buffer. The CPU has to do both, or the batch and the data are lost. */
static void
test_buffers(struct pipe_context *pctx, struct pipe_screen *screen,
             const struct pipe_draw_info *info, unsigned count,
             uint64_t vertices)
{
   uint32_t data[16];
   memset(data, 0xff, sizeof(data));
   struct pipe_resource *buf = pipe_buffer_create_with_data(
      pctx, PIPE_BIND_QUERY_BUFFER, PIPE_USAGE_DEFAULT, sizeof(data), data);
   CHECK(buf);

   const struct pipe_draw_start_count_bias draw = {.count = count};
   struct pipe_query *query = pctx->create_query(
      pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE, PIPE_STAT_QUERY_IA_VERTICES);
   CHECK(query && pctx->begin_query(pctx, query));
   pctx->draw_vbo(pctx, info, 0, NULL, &draw, 1);
   CHECK(pctx->end_query(pctx, query));
   pctx->get_query_result_resource(pctx, query, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U64, 0, buf, 8);
   pctx->destroy_query(pctx, query);

   uint64_t value;
   pipe_buffer_read(pctx, buf, 8, sizeof(value), &value);
   expect("query buffer", "input vertices", value, vertices);

   /* 16 bytes at a time, then 4 */
   struct agx_context *ctx = agx_context(pctx);
   const uint32_t clear[] = {0x01020304, 0x05060708};
   if (agx_precomp_launchable(ctx, LIBAGX_FILL_UINT4) &&
       agx_precomp_launchable(ctx, LIBAGX_FILL)) {
      pctx->flush(pctx, NULL, 0);
      pctx->clear_buffer(pctx, buf, 0, sizeof(data), &clear[0], 4);
      pctx->clear_buffer(pctx, buf, 4, 8, &clear[1], 4);
      struct agx_batch *b = ctx->batch;
      expect("clear of a buffer", "batch accepted",
             b && agx_batch_is_compute(b) && !b->native_rejected, 1);
      expect("clear of a buffer", "gpu dispatches",
             b ? util_dynarray_num_elements(&b->cdm_dispatch,
                                            struct agx_cdm_dispatch)
               : 0,
             2);
      /* Unaligned clears still fall back cleanly to the CPU path. */
      const uint8_t byte_clear = 0x5a;
      pctx->clear_buffer(pctx, buf, 1, 2, &byte_clear, 1);
      uint8_t bytes[4] = {0};
      pipe_buffer_read(pctx, buf, 0, sizeof(bytes), bytes);
      expect("unaligned clear of a buffer", "byte 1", bytes[1], byte_clear);
      expect("unaligned clear of a buffer", "byte 2", bytes[2], byte_clear);
   } else {
      pctx->clear_buffer(pctx, buf, 0, sizeof(data), &clear[0], 4);
      pctx->clear_buffer(pctx, buf, 4, 8, &clear[1], 4);
      pipe_buffer_read(pctx, buf, 0, sizeof(data), data);
      for (unsigned i = 0; i < ARRAY_SIZE(data); ++i)
         expect("clear of a buffer", "word", data[i], clear[i == 1 || i == 2]);
   }

   pipe_resource_reference(&buf, NULL);
}

static struct pipe_resource *
create_target(struct pipe_screen *screen, unsigned samples)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt);
   return rt;
}

static void
bind_targets(struct pipe_context *pctx, struct pipe_resource **rt,
             unsigned count)
{
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = count,
   };
   for (unsigned i = 0; i < count; ++i)
      fb.cbufs[i] =
         (struct pipe_surface){.texture = rt[i], .format = rt[i]->format};
   pctx->set_framebuffer_state(pctx, &fb);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   const char *chip = getenv("ASAHI_SHIM_CHIP");
   CHECK(chip);
   glsl_type_singleton_init_or_ref();

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen && agx_chip_g17_m5(agx_device(screen)->chip));
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   real_draw_vbo = pctx->draw_vbo;
   pctx->draw_vbo = hook_draw_vbo;

   const struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .multisample = true,
      .point_size = 1,
      .line_width = 1,
   };
   const struct pipe_blend_state blend = {
      .independent_blend_enable = true,
      .max_rt = 1,
      .rt[0].colormask = 0xf,
      .rt[1].colormask = 0xf,
   };
   const struct pipe_depth_stencil_alpha_state depth = {0};
   struct pipe_rasterizer_state discard = rast;
   discard.rasterizer_discard = true;
   void *cso_rast = pctx->create_rasterizer_state(pctx, &rast);
   void *cso_discard = pctx->create_rasterizer_state(pctx, &discard);
   void *cso_blend = pctx->create_blend_state(pctx, &blend);
   void *cso_depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *cso_ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(cso_rast && cso_discard && cso_blend && cso_depth && cso_ve);
   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);

   struct pipe_resource *rt = create_target(screen, 0);
   struct pipe_resource *ms[2] = {create_target(screen, 4),
                                  create_target(screen, 4)};
   const struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5},
      .translate = {32, 32, 0.5},
   };
   bind_targets(pctx, &rt, 1);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_patch_vertices(pctx, 3);
   pctx->set_tess_state(pctx, (float[]){1, 1, 1, 1}, (float[]){1, 1});

   void *vs = create_vs(pctx), *fs = create_fs(pctx);
   void *tcs = create_tcs(pctx), *tes = create_tes(pctx);
   void *gs = create_gs(pctx), *stream_gs = create_stream_gs(pctx);
   void *silent_gs = create_silent_gs(pctx);
   CHECK(vs && fs && tcs && tes && gs && stream_gs && silent_gs);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);

   /* Two triangles that share an edge, and the same with a restart between */
   static const uint16_t indices[] = {0, 1, 2, 2, 1, 3};
   static const uint16_t restart_indices[] = {0, 1, 2, 0xffff, 2, 1, 3};
   struct pipe_resource *ib = pipe_buffer_create_with_data(
      pctx, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(indices),
      indices);
   struct pipe_resource *restart_ib = pipe_buffer_create_with_data(
      pctx, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(restart_indices),
      restart_indices);
   CHECK(ib && restart_ib);

   const struct pipe_draw_info triangles = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 2,
   };
   const struct pipe_draw_info indexed = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 2,
      .index_size = 2,
      .index.resource = ib,
      .max_index = 3,
   };
   const struct pipe_draw_info restart = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 2,
      .index_size = 2,
      .index.resource = restart_ib,
      .max_index = 3,
      .primitive_restart = true,
      .restart_index = 0xffff,
   };
   const struct pipe_draw_info patches = {
      .mode = MESA_PRIM_PATCHES,
      .instance_count = 2,
   };
   const struct pipe_draw_info patches_3x = {
      .mode = MESA_PRIM_PATCHES,
      .instance_count = 3,
   };

   test_gpu_stages(pctx, "vertex shader", &triangles, 6, 1, 12, 4);
   test_gpu_stages(pctx, "vertex shader, indices", &indexed, 6, 1, 12, 4);
   test_gpu_stages(pctx, "vertex shader, restart", &restart, 7, 1, 0, 0);
   test_many_draws(pctx, "many draws", &triangles, 6, 1);
   test_many_draws(pctx, "many draws, restart", &restart, 7, 1);

   /* M5 draws this framebuffer an attachment at a time. */
   bind_targets(pctx, ms, 2);
   test_gpu_stages(pctx, "vertex shader, two attachments", &triangles, 6, 2,
                   12, 4);
   test_many_draws(pctx, "many draws, two attachments", &triangles, 6, 2);
   test_many_draws(pctx, "many draws, two attachments, restart", &restart, 7,
                   2);

   /* Nothing is drawn, so once for both attachments. */
   pctx->bind_rasterizer_state(pctx, cso_discard);
   test_gpu_stages(pctx, "discard, two attachments", &triangles, 6, 1, 12, 4);
   bind_targets(pctx, &rt, 1);
   test_gpu_stages(pctx, "discard", &triangles, 6, 1, 12, 4);
   test_gpu_stages(pctx, "discard, indices", &indexed, 6, 1, 12, 4);
   test_gpu_stages(pctx, "discard, restart", &restart, 7, 1, 0, 0);
   test_many_draws(pctx, "many draws, discard", &triangles, 6, 1);
   test_many_draws(pctx, "many draws, discard, restart", &restart, 7, 1);
   pctx->bind_rasterizer_state(pctx, cso_rast);

   /* The driver adds the control shader. */
   pctx->bind_tes_state(pctx, tes);
   test_gpu_stages(pctx, "tessellation", &patches, 8, 1, 16, 4);
   bind_targets(pctx, ms, 2);
   test_gpu_stages(pctx, "tessellation, two attachments", &patches_3x, 8, 2, 24,
                   6);
   bind_targets(pctx, &rt, 1);
   pctx->bind_tes_state(pctx, NULL);

   uint64_t expected[] = {
      [PIPE_STAT_QUERY_IA_VERTICES] = 12,
      [PIPE_STAT_QUERY_IA_PRIMITIVES] = 4,
      [PIPE_STAT_QUERY_VS_INVOCATIONS] = 12,
      [PIPE_STAT_QUERY_GS_INVOCATIONS] = 4,
      [PIPE_STAT_QUERY_GS_PRIMITIVES] = 8,
      [PIPE_STAT_QUERY_C_INVOCATIONS] = 8,
      [PIPE_STAT_QUERY_C_PRIMITIVES] = 8,
      [PIPE_STAT_QUERY_HS_INVOCATIONS] = 0,
      [PIPE_STAT_QUERY_DS_INVOCATIONS] = 0,
   };
   pctx->bind_gs_state(pctx, gs);
   test_cpu_stages(pctx, "geometry shader", &triangles, 6, expected);

   test_buffers(pctx, screen, &triangles, 6,
                expected[PIPE_STAT_QUERY_IA_VERTICES]);

   /* A vertex that two triangles use can be shaded once or twice. */
   expected[PIPE_STAT_QUERY_VS_INVOCATIONS] = NOT_CHECKED;
   test_cpu_stages(pctx, "geometry shader, indices", &indexed, 6, expected);

   uint64_t expected_silent[ARRAY_SIZE(expected)];
   memcpy(expected_silent, expected, sizeof(expected));
   expected_silent[PIPE_STAT_QUERY_GS_PRIMITIVES] = 0;
   expected_silent[PIPE_STAT_QUERY_C_INVOCATIONS] = 0;
   expected_silent[PIPE_STAT_QUERY_C_PRIMITIVES] = 0;
   pctx->bind_gs_state(pctx, silent_gs);
   test_cpu_stages(pctx, "geometry shader without a vertex", &triangles, 6,
                   expected_silent);

   pctx->bind_gs_state(pctx, stream_gs);
   test_stream(pctx, screen);
   pctx->bind_gs_state(pctx, NULL);

   /* The driver adds a geometry shader for adjacency. It is not counted. */
   const struct pipe_draw_info adjacency = {
      .mode = MESA_PRIM_TRIANGLES_ADJACENCY,
      .instance_count = 2,
   };
   const uint64_t expected_adjacency[ARRAY_SIZE(expected)] = {
      [PIPE_STAT_QUERY_IA_VERTICES] = 24,
      [PIPE_STAT_QUERY_IA_PRIMITIVES] = 4,
      [PIPE_STAT_QUERY_VS_INVOCATIONS] = 24,
      [PIPE_STAT_QUERY_C_INVOCATIONS] = 4,
      [PIPE_STAT_QUERY_C_PRIMITIVES] = 4,
   };
   test_cpu_stages(pctx, "adjacency", &adjacency, 12, expected_adjacency);

   /* And it adds one to count the primitives of an indirect draw. */
   set_indirect(pctx, true);
   expect("vertex shader, indirect", "generated primitives",
          query_draw(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0, &triangles, 6),
          4);
   expect("vertex shader, indirect", "number of lost draws", lost_draws, 0);
   set_indirect(pctx, false);

   /* Tessellation runs on the CPU only ahead of a geometry shader, and the draw
    * module needs LLVM for it. */
   pctx->bind_gs_state(pctx, gs);
   const bool cpu_tess = !agx_m5_gpu_tess(agx_context(pctx));
   if (cpu_tess) {
      /* Each instance has two patches, and two vertices are left over. One
       * triangle comes out of a patch. */
      const uint64_t expected_tess[ARRAY_SIZE(expected)] = {
         [PIPE_STAT_QUERY_IA_VERTICES] = NOT_CHECKED,
         [PIPE_STAT_QUERY_IA_PRIMITIVES] = 4,
         [PIPE_STAT_QUERY_VS_INVOCATIONS] = NOT_CHECKED,
         [PIPE_STAT_QUERY_GS_INVOCATIONS] = 4,
         [PIPE_STAT_QUERY_GS_PRIMITIVES] = 8,
         [PIPE_STAT_QUERY_C_INVOCATIONS] = 8,
         [PIPE_STAT_QUERY_C_PRIMITIVES] = 8,
         [PIPE_STAT_QUERY_HS_INVOCATIONS] = 4,
         [PIPE_STAT_QUERY_DS_INVOCATIONS] = 12,
      };
      pctx->bind_tcs_state(pctx, tcs);
      pctx->bind_tes_state(pctx, tes);
      test_cpu_stages(pctx, "tessellation and geometry shader", &patches, 8,
                      expected_tess);
      pctx->bind_tcs_state(pctx, NULL);
      pctx->bind_tes_state(pctx, NULL);
   }
   pctx->bind_gs_state(pctx, NULL);

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_tcs_state(pctx, tcs);
   pctx->delete_tes_state(pctx, tes);
   pctx->delete_gs_state(pctx, gs);
   pctx->delete_gs_state(pctx, stream_gs);
   pctx->delete_gs_state(pctx, silent_gs);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_rasterizer_state(pctx, cso_discard);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pipe_resource_reference(&ib, NULL);
   pipe_resource_reference(&restart_ib, NULL);
   pctx->destroy(pctx);
   pipe_resource_reference(&rt, NULL);
   pipe_resource_reference(&ms[0], NULL);
   pipe_resource_reference(&ms[1], NULL);
   screen->destroy(screen);
   glsl_type_singleton_decref();

   printf("%s%s: %u failures\n", chip, cpu_tess ? "" : ", without LLVM",
          failures);
   return failures ? 1 : 0;
}
