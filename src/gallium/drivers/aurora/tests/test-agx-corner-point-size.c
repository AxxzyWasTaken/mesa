/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* The corners of triangles (glPolygonMode(GL_POINT)) if the shader sets their
 * size. The hardware has one size for the corners of a draw, so they have to go
 * out as points, which have the size that the shader exports.
 *
 * Check that they do, on every chip, and that the draws stay as they were where
 * the shader doesn't set the size. On M5 the driver runs the vertex stages on
 * the CPU for this. So compare the points there: which corners are left after
 * culling and edge flags, and where they are, how big, and with which varyings.
 * The other chips run the same geometry shader on the GPU (run under the no-op
 * DRM shim, one run per chip). */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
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
static const char *context = "";

static void
expect(const char *what, unsigned value, unsigned expected)
{
   if (value != expected) {
      printf("FAIL: %s: %s: %u, not %u\n", context, what, value, expected);
      failures++;
   }
}

#define SIZE 64

/*
 * The vertices: x and y after the division by w, and w
 */
#define NUM_VERTICES 9
static const float vertices[NUM_VERTICES][3] = {
   /* Counterclockwise */
   {-0.5, -0.5, 1},
   {0.5, -0.5, 1},
   {-0.5, 0.5, 1},
   /* Clockwise. The first one is folded back over the triangle before, if they
    * are a strip. */
   {-0.25, -0.25, 2},
   {-0.25, 0.75, 1},
   {0.75, -0.25, 0.5},
   /* The last one is behind the viewer, and that makes it clockwise. */
   {0, 0, 1},
   {0.5, 0, 1},
   {0.25, 0.5, -1},
};

static float
clip_coord(unsigned vertex, unsigned i)
{
   const float w = vertices[vertex][2];
   return i == 3 ? w : i == 2 ? 0 : vertices[vertex][i] * w;
}

static float
point_size(unsigned vertex)
{
   return 2 + vertex;
}

/* Vertices that glEdgeFlag hides */
#define HIDDEN (BITFIELD_BIT(1) | BITFIELD_BIT(3))

/*
 * Shaders
 */
enum {
   WRITES_SIZE = 1 << 0,
   WRITES_EDGE_FLAG = 1 << 1,
   WRITES_LAYER = 1 << 2,
   READS_FACE = 1 << 3,
   LEGACY_COLOR = 1 << 4,
};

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

struct outputs {
   nir_variable *position, *size, *smooth, *flat;
};

static nir_variable *
output(nir_builder *b, gl_varying_slot slot, const struct glsl_type *type)
{
   return nir_create_variable_with_location(b->shader, nir_var_shader_out, slot,
                                            type);
}

static struct outputs
create_outputs(nir_builder *b, unsigned flags)
{
   const gl_varying_slot smooth =
      flags & LEGACY_COLOR ? VARYING_SLOT_COL0 : VARYING_SLOT_VAR0;
   const gl_varying_slot flat =
      flags & LEGACY_COLOR ? VARYING_SLOT_COL1 : VARYING_SLOT_VAR1;
   struct outputs out = {
      .position = output(b, VARYING_SLOT_POS, glsl_vec4_type()),
      .smooth = output(b, smooth, glsl_vec4_type()),
      .flat = output(b, flat, glsl_vec4_type()),
   };
   out.flat->data.interpolation = INTERP_MODE_FLAT;
   if (flags & WRITES_SIZE)
      out.size = output(b, VARYING_SLOT_PSIZ, glsl_float_type());
   return out;
}

static nir_def *
vertex_position(nir_builder *b, nir_def *id)
{
   nir_def *position = nir_imm_vec4(b, 0, 0, 0, 1);
   for (unsigned v = 0; v < NUM_VERTICES; ++v) {
      position = nir_bcsel(b, nir_ieq_imm(b, id, v),
                           nir_imm_vec4(b, clip_coord(v, 0), clip_coord(v, 1),
                                        clip_coord(v, 2), clip_coord(v, 3)),
                           position);
   }
   return position;
}

/* Both varyings have the number of the vertex in x. */
static void
store_vertex(nir_builder *b, const struct outputs *out, nir_def *id)
{
   nir_store_var(b, out->position, vertex_position(b, id), 0xf);

   nir_def *x = nir_u2f32(b, id);
   nir_def *zero = nir_imm_float(b, 0), *one = nir_imm_float(b, 1);
   nir_store_var(b, out->smooth, nir_vec4(b, x, zero, zero, one), 0xf);
   nir_store_var(b, out->flat, nir_vec4(b, x, one, zero, one), 0xf);
   if (out->size)
      nir_store_var(b, out->size, nir_fadd_imm(b, x, point_size(0)), 0x1);
}

static void *
create_vs(struct pipe_context *pctx, unsigned flags)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *id = nir_load_vertex_id(&b);
   const struct outputs out = create_outputs(&b, flags);
   store_vertex(&b, &out, id);

   if (flags & WRITES_EDGE_FLAG) {
      nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), id);
      nir_def *hidden = nir_ine_imm(&b, nir_iand_imm(&b, bit, HIDDEN), 0);
      nir_def *flag =
         nir_bcsel(&b, hidden, nir_imm_float(&b, 0), nir_imm_float(&b, 1));
      nir_store_var(&b, output(&b, VARYING_SLOT_EDGE, glsl_vec4_type()),
                    nir_replicate(&b, flag, 4), 0xf);
   }
   if (flags & WRITES_LAYER) {
      nir_variable *layer = output(&b, VARYING_SLOT_LAYER, glsl_int_type());
      layer->data.interpolation = INTERP_MODE_FLAT;
      nir_store_var(&b, layer, nir_imm_int(&b, 0), 0x1);
   }

   /* Match st/mesa's location-sorted driver_location order so that
    * VARYING_SLOT_EDGE sits ahead of VARYING_SLOT_VAR0. */
   nir_assign_io_var_locations(b.shader, nir_var_shader_out);

   struct pipe_shader_state state;
   return pctx->create_vs_state(pctx, finish(&b, &state));
}

/* Two strips: vertices 0 to 3, and vertices 3 to 5 */
static void *
create_gs(struct pipe_context *pctx, unsigned flags)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options, "gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 7;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   const struct outputs out = create_outputs(&b, flags);
   for (unsigned i = 0; i < 7; ++i) {
      if (i == 4)
         nir_end_primitive(&b, .stream_id = 0);
      store_vertex(&b, &out, nir_imm_int(&b, i < 4 ? i : i - 1));
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);

   struct pipe_shader_state state;
   return pctx->create_gs_state(pctx, finish(&b, &state));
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

/* One triangle with vertices 0 to 2 */
static void *
create_tes(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   b.shader->info.tess.ccw = true;

   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *half = nir_imm_float(&b, 0.5);
   nir_def *is_1 = nir_flt(&b, half, nir_channel(&b, coord, 1));
   nir_def *is_2 = nir_flt(&b, half, nir_channel(&b, coord, 2));
   nir_def *id = nir_iadd(&b, nir_b2i32(&b, is_1),
                          nir_ishl_imm(&b, nir_b2i32(&b, is_2), 1));
   const struct outputs out = create_outputs(&b, WRITES_SIZE);
   store_vertex(&b, &out, id);

   struct pipe_shader_state state;
   return pctx->create_tes_state(pctx, finish(&b, &state));
}

static void *
create_fs(struct pipe_context *pctx, unsigned flags)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   const gl_varying_slot smooth_slot =
      flags & LEGACY_COLOR ? VARYING_SLOT_COL0 : VARYING_SLOT_VAR0;
   const gl_varying_slot flat_slot =
      flags & LEGACY_COLOR ? VARYING_SLOT_COL1 : VARYING_SLOT_VAR1;
   nir_variable *smooth = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, smooth_slot, glsl_vec4_type());
   nir_variable *flat = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, flat_slot, glsl_vec4_type());
   smooth->data.interpolation = INTERP_MODE_SMOOTH;
   flat->data.interpolation = INTERP_MODE_FLAT;
   nir_def *color =
      nir_fadd(&b, nir_load_var(&b, smooth), nir_load_var(&b, flat));
   if (flags & READS_FACE) {
      color =
         nir_bcsel(&b, nir_load_front_face(&b, 1), color, nir_fneg(&b, color));
   }
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, color, 0xf);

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

static struct {
   unsigned lost;

   /* Draws of points, those where each point has its own size, and draws of
    * triangles */
   unsigned points, sized, triangles;

   /* How often there is a point for a vertex, with the varyings of a provoking
    * vertex. Only from the CPU. */
   unsigned corners[NUM_VERTICES][NUM_VERTICES];
   unsigned wrong;
} seen;

/* What the CPU has made of the draw: a list of points, each with a position,
 * two varyings and a size */
static void
read_points(struct pipe_context *pctx, const struct pipe_draw_info *info,
            const struct pipe_draw_start_count_bias *draw)
{
   const struct agx_context *ctx = agx_context(pctx);
   CHECK(info->index_size == 4 && !info->has_user_indices);
   const unsigned stride = ctx->attributes->pipe[0].src_stride;
   const struct pipe_vertex_buffer *vb = &ctx->vertex_buffers[0];
   if (info->mode != MESA_PRIM_POINTS || stride != 13 * sizeof(float)) {
      seen.wrong++;
      return;
   }

   for (unsigned i = 0; i < draw->count; ++i) {
      uint32_t index;
      float v[13];
      pipe_buffer_read(pctx, info->index.resource,
                       (draw->start + i) * sizeof(index), sizeof(index),
                       &index);
      pipe_buffer_read(pctx, vb->buffer.resource,
                       vb->buffer_offset + index * stride, sizeof(v), v);

      const unsigned vertex = v[4], provoking = v[8];
      CHECK(vertex < NUM_VERTICES && provoking < NUM_VERTICES);
      seen.corners[vertex][provoking]++;

      bool right = v[4] == vertex && v[8] == provoking && v[9] == 1 &&
                   v[12] == point_size(vertex);
      for (unsigned c = 0; c < 4; ++c)
         right &= v[c] == clip_coord(vertex, c);
      if (!right) {
         printf("vertex %u is at %g %g %g %g with size %g\n", vertex, v[0],
                v[1], v[2], v[3], v[12]);
         seen.wrong++;
      }
   }
}

static void (*point_reader)(struct pipe_context *,
                            const struct pipe_draw_info *,
                            const struct pipe_draw_start_count_bias *) =
   read_points;

static void
hook_draw_vbo(struct pipe_context *pctx, const struct pipe_draw_info *info,
              unsigned drawid_offset,
              const struct pipe_draw_indirect_info *indirect,
              const struct pipe_draw_start_count_bias *draws,
              unsigned num_draws)
{
   struct agx_context *ctx = agx_context(pctx);
   if (ctx->swtnl_inner) {
      CHECK(num_draws == 1 && !indirect);
      if (info->mode == MESA_PRIM_POINTS && point_reader)
         point_reader(pctx, info, draws);
   }

   nested = false;
   real_draw_vbo(pctx, info, drawid_offset, indirect, draws, num_draws);

   /* If the CPU runs the vertex stages and nothing is left, there is no draw. */
   if (!nested && !agx_swtnl_applies(ctx)) {
      const struct agx_batch *batch = ctx->batch;
      if (!batch || !batch->draws || batch->draws_refused ||
          batch->native_rejected) {
         seen.lost++;
      } else {
         const struct agx_unlinked_uvs_layout *uvs =
            ctx->gs ? &ctx->gs->gs_copy->uvs : &ctx->vs->uvs;
         const bool points = batch->reduced_prim == MESA_PRIM_POINTS;
         seen.points += points;
         seen.triangles += batch->reduced_prim == MESA_PRIM_TRIANGLES;
         seen.sized += points && !batch->uniforms.fixed_point_size &&
                       uvs->group_offs[UVS_LAYER_VIEWPORT] ==
                          uvs->group_offs[UVS_PSIZ] + 1;
      }
   }
   nested = true;
}

/*
 * The draws
 */
struct triangle {
   uint8_t corners[3];

   /* With the last and the first vertex convention */
   uint8_t provoking[2];

   bool back;
};

static const struct triangle list[] = {
   {{0, 1, 2}, {2, 0}},
   {{3, 4, 5}, {5, 3}, true},
};
static const struct triangle strip[] = {
   {{0, 1, 2}, {2, 0}},
   {{1, 2, 3}, {3, 1}, true},
};
static const struct triangle fan[] = {
   {{0, 1, 2}, {2, 1}},
   {{0, 2, 3}, {3, 2}, true},
};
static const struct triangle behind[] = {
   {{6, 7, 8}, {8, 6}, true},
};
static const struct triangle two_strips[] = {
   {{0, 1, 2}, {2, 0}},
   {{1, 2, 3}, {3, 1}, true},
   {{3, 4, 5}, {5, 3}, true},
};

#define TRIANGLES(t) t, ARRAY_SIZE(t)

enum stages {
   VERTEX,
   GEOMETRY,
   TESSELLATION,
};

struct test {
   const char *name;
   enum mesa_prim prim;
   unsigned start, count;
   const struct triangle *triangles;
   unsigned nr_triangles;
   enum stages stages;
   unsigned flags;
   bool indirect, multi;
};

static const struct test tests[] = {
   {"list", MESA_PRIM_TRIANGLES, 0, 6, TRIANGLES(list)},
   {"strip", MESA_PRIM_TRIANGLE_STRIP, 0, 4, TRIANGLES(strip)},
   {"fan", MESA_PRIM_TRIANGLE_FAN, 0, 4, TRIANGLES(fan)},
   {"behind the viewer", MESA_PRIM_TRIANGLES, 6, 3, TRIANGLES(behind)},
   {"edge flags", MESA_PRIM_TRIANGLES, 0, 6, TRIANGLES(list),
    .flags = WRITES_EDGE_FLAG},
   {"legacy color", MESA_PRIM_TRIANGLES, 0, 6, TRIANGLES(list),
    .flags = LEGACY_COLOR},
   {"legacy color, edge flags", MESA_PRIM_TRIANGLES, 0, 6, TRIANGLES(list),
    .flags = LEGACY_COLOR | WRITES_EDGE_FLAG},
   {"geometry shader", MESA_PRIM_TRIANGLES, 0, 3, TRIANGLES(two_strips),
    GEOMETRY},
   {"indirect", MESA_PRIM_TRIANGLES, 0, 6, TRIANGLES(list), .indirect = true},
   {"two draws", MESA_PRIM_TRIANGLES, 0, 3, TRIANGLES(list), .multi = true},
};

/* Which faces are left out, and all the ways to say which way round is front */
static const struct {
   const char *name;
   unsigned cull;
   bool front_ccw, flip, first;
} states[] = {
   {"last vertex", PIPE_FACE_NONE},
   {"first vertex", PIPE_FACE_NONE, .first = true},
   {"front faces", PIPE_FACE_BACK},
   {"back faces", PIPE_FACE_FRONT},
   {"front faces, other way round", PIPE_FACE_BACK, .front_ccw = true},
   {"front faces, first vertex", PIPE_FACE_BACK, .first = true},
   {"front faces, upside down", PIPE_FACE_BACK, .front_ccw = true,
    .flip = true},
   {"back faces, upside down", PIPE_FACE_FRONT, .front_ccw = true,
    .flip = true},
   {"front faces, upside down, other way round", PIPE_FACE_BACK, .flip = true},
};

static struct pipe_rasterizer_state
rasterizer(void)
{
   return (struct pipe_rasterizer_state){
      .fill_front = PIPE_POLYGON_MODE_POINT,
      .fill_back = PIPE_POLYGON_MODE_POINT,
      .point_size_per_vertex = true,
      .point_size = 5.0f,
      .line_width = 3.0f,
      .half_pixel_center = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
   };
}

static void
draw_once(struct pipe_context *pctx, const struct pipe_rasterizer_state *rast,
          const struct pipe_draw_info *info,
          const struct pipe_draw_indirect_info *indirect,
          const struct pipe_draw_start_count_bias *draws, unsigned num_draws)
{
   void *rs = pctx->create_rasterizer_state(pctx, rast);
   CHECK(rs);
   pctx->bind_rasterizer_state(pctx, rs);
   memset(&seen, 0, sizeof(seen));
   pctx->draw_vbo(pctx, info, 0, indirect, draws, num_draws);
   pctx->flush(pctx, NULL, 0);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->delete_rasterizer_state(pctx, rs);
}

static void
test_points(struct pipe_context *pctx, const struct test *test)
{
   const bool cpu = agx_chip_g17_m5(agx_device(pctx->screen)->chip);
   const uint32_t arguments[] = {test->count, 1, test->start, 0};
   struct pipe_resource *buffer =
      pipe_buffer_create(pctx->screen, PIPE_BIND_COMMAND_ARGS_BUFFER,
                         PIPE_USAGE_DEFAULT, sizeof(arguments));
   CHECK(buffer);
   pipe_buffer_write(pctx, buffer, 0, sizeof(arguments), arguments);
   const struct pipe_draw_indirect_info indirect = {
      .buffer = buffer,
      .draw_count = 1,
      .stride = sizeof(arguments),
   };
   const struct pipe_draw_info info = {
      .mode = test->prim,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draws[] = {
      {.start = test->start, .count = test->indirect ? 0 : test->count},
      {.start = test->start + test->count, .count = test->count},
   };
   const unsigned num_draws = test->multi ? 2 : 1;

   for (unsigned s = 0; s < ARRAY_SIZE(states); ++s) {
      char name[128];
      snprintf(name, sizeof(name), "%s, %s", test->name, states[s].name);
      context = name;

      const struct pipe_viewport_state viewport = {
         .scale = {SIZE / 2, states[s].flip ? -SIZE / 2 : SIZE / 2, 0.5},
         .translate = {SIZE / 2, SIZE / 2, 0.5},
      };
      pctx->set_viewport_states(pctx, 0, 1, &viewport);
      struct pipe_rasterizer_state rast = rasterizer();
      rast.cull_face = states[s].cull;
      rast.front_ccw = states[s].front_ccw;
      rast.flatshade_first = states[s].first;
      draw_once(pctx, &rast, &info, test->indirect ? &indirect : NULL, draws,
                num_draws);

      /* In gallium, y points down unless the viewport is upside down. */
      const bool counterclockwise_front = states[s].front_ccw == states[s].flip;
      unsigned expected[NUM_VERTICES][NUM_VERTICES] = {0}, count = 0;
      for (unsigned t = 0; t < test->nr_triangles; ++t) {
         const struct triangle *triangle = &test->triangles[t];
         const bool front = triangle->back != counterclockwise_front;
         if (states[s].cull == (front ? PIPE_FACE_FRONT : PIPE_FACE_BACK))
            continue;
         for (unsigned c = 0; c < 3; ++c) {
            const unsigned corner = triangle->corners[c];
            if ((test->flags & WRITES_EDGE_FLAG) &&
                (HIDDEN & BITFIELD_BIT(corner)))
               continue;
            expected[corner][triangle->provoking[states[s].first]]++;
            count++;
         }
      }

      expect("draws of triangles", seen.triangles, 0);
      expect("lost draws", seen.lost, 0);
      if (!cpu) {
         expect("draws of points", seen.points, num_draws);
         expect("draws of points with their own sizes", seen.sized, num_draws);
         continue;
      }

      expect("draws of points", seen.points != 0, count != 0);
      expect("draws of points without their own sizes",
             seen.points - seen.sized, 0);
      expect("wrong points", seen.wrong, 0);

      /* It is not defined which vertex the tessellator outputs first. */
      if (test->stages == TESSELLATION) {
         for (unsigned v = 0; v < NUM_VERTICES; ++v) {
            for (unsigned p = 1; p < NUM_VERTICES; ++p) {
               seen.corners[v][0] += seen.corners[v][p];
               expected[v][0] += expected[v][p];
               seen.corners[v][p] = expected[v][p] = 0;
            }
         }
      }
      for (unsigned v = 0; v < NUM_VERTICES; ++v) {
         for (unsigned p = 0; p < NUM_VERTICES; ++p) {
            char what[64];
            snprintf(what, sizeof(what),
                     "points for vertex %u with provoking vertex %u", v, p);
            expect(what, seen.corners[v][p], expected[v][p]);
         }
      }
   }
   pipe_resource_reference(&buffer, NULL);
}

/* What has to stay a draw of triangles */
static void
test_triangles(struct pipe_context *pctx, const char *name,
               const struct pipe_rasterizer_state *rast)
{
   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 6};
   context = name;
   draw_once(pctx, rast, &info, NULL, &draw, 1);
   expect("draws of points", seen.points, 0);
   expect("draws of triangles", seen.triangles, 1);
   expect("lost draws", seen.lost, 0);
}

/* Compatibility-profile shaders read legacy fixed-function varyings such as
 * gl_Color (smooth or flat), gl_FogFragCoord, and gl_TexCoord[0] (either as a
 * vertex varying or replaced by point-sprite coordinates). Check that the CPU
 * path on M5 forwards the needed slots and drops replaced sprite coordinates. */
struct legacy_expect_state {
   unsigned floats;
   bool flat0;
   bool has_second;
   unsigned count;
};

static struct legacy_expect_state legacy_expect;

static void
read_legacy_points(struct pipe_context *pctx, const struct pipe_draw_info *info,
                   const struct pipe_draw_start_count_bias *draw)
{
   const struct agx_context *ctx = agx_context(pctx);
   CHECK(info->index_size == 4 && !info->has_user_indices);
   const unsigned stride = ctx->attributes->pipe[0].src_stride;
   const struct pipe_vertex_buffer *vb = &ctx->vertex_buffers[0];
   if (info->mode != MESA_PRIM_POINTS ||
       stride != legacy_expect.floats * sizeof(float)) {
      seen.wrong++;
      return;
   }

   for (unsigned i = 0; i < draw->count; ++i) {
      uint32_t index;
      float v[13] = {0};
      CHECK(legacy_expect.floats <= ARRAY_SIZE(v));
      pipe_buffer_read(pctx, info->index.resource,
                       (draw->start + i) * sizeof(index), sizeof(index),
                       &index);
      pipe_buffer_read(pctx, vb->buffer.resource,
                       vb->buffer_offset + index * stride, stride, v);

      const unsigned vertex = legacy_expect.count++;
      const unsigned provoking = vertex < 3 ? 2 : 5;
      const unsigned want0 = legacy_expect.flat0 ? provoking : vertex;
      bool right = vertex < 6 && v[4] == want0 &&
                   v[legacy_expect.floats - 1] == point_size(vertex);
      if (legacy_expect.has_second)
         right &= v[8] == vertex && v[9] == 1;
      for (unsigned c = 0; c < 4 && vertex < 6; ++c)
         right &= v[c] == clip_coord(vertex, c);
      if (!right) {
         printf("FAIL: %s: point %u: pos=(%g %g %g %g) v4=%g v8=%g psiz=%g\n",
                context, vertex, v[0], v[1], v[2], v[3], v[4], v[8],
                v[legacy_expect.floats - 1]);
         seen.wrong++;
      }
   }
}

static void *
create_color_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "col_vs");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, id);
   nir_def *zero = nir_imm_float(&b, 0), *one = nir_imm_float(&b, 1);
   nir_store_var(&b, output(&b, VARYING_SLOT_POS, glsl_vec4_type()),
                 vertex_position(&b, id), 0xf);
   nir_store_var(&b, output(&b, VARYING_SLOT_COL0, glsl_vec4_type()),
                 nir_vec4(&b, x, zero, zero, one), 0xf);
   nir_store_var(&b, output(&b, VARYING_SLOT_PSIZ, glsl_float_type()),
                 nir_fadd_imm(&b, x, point_size(0)), 0x1);
   nir_assign_io_var_locations(b.shader, nir_var_shader_out);

   struct pipe_shader_state state;
   return pctx->create_vs_state(pctx, finish(&b, &state));
}

static void *
create_color_fs(struct pipe_context *pctx, enum glsl_interp_mode mode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "col_fs");
   nir_variable *col = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_COL0, glsl_vec4_type());
   col->data.interpolation = mode;
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, nir_load_var(&b, col), 0xf);

   struct pipe_shader_state state;
   return pctx->create_fs_state(pctx, finish(&b, &state));
}

static void *
create_fog_tex_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fog_tex_vs");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, id);
   nir_def *zero = nir_imm_float(&b, 0), *one = nir_imm_float(&b, 1);
   nir_store_var(&b, output(&b, VARYING_SLOT_POS, glsl_vec4_type()),
                 vertex_position(&b, id), 0xf);
   nir_store_var(&b, output(&b, VARYING_SLOT_FOGC, glsl_float_type()), x, 0x1);
   nir_store_var(&b, output(&b, VARYING_SLOT_TEX0, glsl_vec4_type()),
                 nir_vec4(&b, x, one, zero, one), 0xf);
   nir_store_var(&b, output(&b, VARYING_SLOT_PSIZ, glsl_float_type()),
                 nir_fadd_imm(&b, x, point_size(0)), 0x1);
   nir_assign_io_var_locations(b.shader, nir_var_shader_out);

   struct pipe_shader_state state;
   return pctx->create_vs_state(pctx, finish(&b, &state));
}

static void *
create_fog_tex_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fog_tex_fs");
   nir_variable *fog = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_FOGC, glsl_float_type());
   nir_variable *tex = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_TEX0, glsl_vec4_type());
   fog->data.interpolation = INTERP_MODE_SMOOTH;
   tex->data.interpolation = INTERP_MODE_SMOOTH;
   nir_def *color = nir_fadd(&b, nir_replicate(&b, nir_load_var(&b, fog), 4),
                             nir_load_var(&b, tex));
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, color, 0xf);

   struct pipe_shader_state state;
   return pctx->create_fs_state(pctx, finish(&b, &state));
}

static void
test_legacy_varyings(struct pipe_context *pctx)
{
   const bool cpu = agx_chip_g17_m5(agx_device(pctx->screen)->chip);
   void *col_vs = create_color_vs(pctx);
   void *smooth_col_fs = create_color_fs(pctx, INTERP_MODE_SMOOTH);
   void *flat_col_fs = create_color_fs(pctx, INTERP_MODE_FLAT);
   void *fog_tex_vs = create_fog_tex_vs(pctx);
   void *fog_tex_fs = create_fog_tex_fs(pctx);
   CHECK(col_vs && smooth_col_fs && flat_col_fs && fog_tex_vs && fog_tex_fs);

   const struct {
      const char *name;
      void *vs, *fs;
      unsigned floats;
      bool flat0, has_second, sprite;
   } cases[] = {
      {"gl_Color smooth", col_vs, smooth_col_fs, 9},
      {"gl_Color flat", col_vs, flat_col_fs, 9, .flat0 = true},
      {"gl_FogFragCoord and gl_TexCoord[0]", fog_tex_vs, fog_tex_fs, 13,
       .has_second = true},
      {"gl_FogFragCoord and point-sprite gl_TexCoord[0]", fog_tex_vs,
       fog_tex_fs, 9, .sprite = true},
   };

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 6};

   point_reader = read_legacy_points;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      context = cases[i].name;
      pctx->bind_vs_state(pctx, cases[i].vs);
      pctx->bind_fs_state(pctx, cases[i].fs);

      struct pipe_rasterizer_state rast = rasterizer();
      if (cases[i].sprite) {
         rast.point_quad_rasterization = true;
         rast.sprite_coord_enable = 1;
      }

      legacy_expect = (struct legacy_expect_state){
         .floats = cases[i].floats,
         .flat0 = cases[i].flat0,
         .has_second = cases[i].has_second,
      };
      draw_once(pctx, &rast, &info, NULL, &draw, 1);

      expect("draws of triangles", seen.triangles, 0);
      expect("lost draws", seen.lost, 0);
      if (!cpu) {
         expect("draws of points", seen.points, 1);
         expect("draws of points with their own sizes", seen.sized, 1);
      } else {
         expect("draws of points", seen.points != 0, 1);
         expect("draws of points without their own sizes",
                seen.points - seen.sized, 0);
         expect("wrong points", seen.wrong, 0);
         expect("emitted points", legacy_expect.count, 6);
      }
   }

   point_reader = read_points;
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, col_vs);
   pctx->delete_fs_state(pctx, smooth_col_fs);
   pctx->delete_fs_state(pctx, flat_col_fs);
   pctx->delete_vs_state(pctx, fog_tex_vs);
   pctx->delete_fs_state(pctx, fog_tex_fs);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   real_draw_vbo = pctx->draw_vbo;
   pctx->draw_vbo = hook_draw_vbo;

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *image = screen->resource_create(screen, &templ);
   CHECK(image);
   const struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = image, .format = templ.format},
   };
   pctx->set_framebuffer_state(pctx, &fb);

   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   const struct pipe_blend_state blend = {.rt[0].colormask = PIPE_MASK_RGBA};
   void *bs = pctx->create_blend_state(pctx, &blend);
   const struct pipe_depth_stencil_alpha_state zsa = {0};
   void *zs = pctx->create_depth_stencil_alpha_state(pctx, &zsa);
   void *fs = create_fs(pctx, 0);
   void *legacy_fs = create_fs(pctx, LEGACY_COLOR);
   void *face_fs = create_fs(pctx, READS_FACE);
   void *vs = create_vs(pctx, WRITES_SIZE);
   void *plain_vs = create_vs(pctx, 0);
   void *edge_vs = create_vs(pctx, WRITES_SIZE | WRITES_EDGE_FLAG);
   void *legacy_vs = create_vs(pctx, WRITES_SIZE | LEGACY_COLOR);
   void *legacy_edge_vs =
      create_vs(pctx, WRITES_SIZE | WRITES_EDGE_FLAG | LEGACY_COLOR);
   void *layer_vs = create_vs(pctx, WRITES_SIZE | WRITES_LAYER);
   void *gs = create_gs(pctx, WRITES_SIZE);
   void *plain_gs = create_gs(pctx, 0);
   void *tcs = create_tcs(pctx);
   void *tes = create_tes(pctx);
   CHECK(ve && bs && zs && fs && legacy_fs && face_fs && vs && plain_vs &&
         edge_vs && legacy_vs && legacy_edge_vs && layer_vs && gs && plain_gs &&
         tcs && tes);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_blend_state(pctx, bs);
   pctx->bind_depth_stencil_alpha_state(pctx, zs);
   pctx->set_sample_mask(pctx, 0xf);
   pctx->bind_fs_state(pctx, fs);

   /* Twice, as the second time the shaders are there already */
   for (unsigned round = 0; round < 2; ++round) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         const bool legacy = tests[i].flags & LEGACY_COLOR;
         const bool edge = tests[i].flags & WRITES_EDGE_FLAG;
         pctx->bind_vs_state(pctx, legacy ? (edge ? legacy_edge_vs : legacy_vs)
                                          : (edge ? edge_vs : vs));
         pctx->bind_fs_state(pctx, legacy ? legacy_fs : fs);
         pctx->bind_gs_state(pctx, tests[i].stages == GEOMETRY ? gs : NULL);
         test_points(pctx, &tests[i]);
         CHECK(agx_context(pctx)->stage[MESA_SHADER_GEOMETRY].shader ==
               (tests[i].stages == GEOMETRY ? gs : NULL));
      }
   }
   pctx->bind_gs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, fs);

   /* The draw module tessellates only with LLVM, and then M5 can't draw the
    * corners as points. */
   if (!agx_m5_gpu_tess(agx_context(pctx))) {
      static const struct test tessellation = {
         "tessellation", MESA_PRIM_PATCHES, 0, 3, list, 1, TESSELLATION};
      pctx->bind_vs_state(pctx, vs);
      pctx->bind_tcs_state(pctx, tcs);
      pctx->bind_tes_state(pctx, tes);
      pctx->set_patch_vertices(pctx, 3);
      test_points(pctx, &tessellation);
      pctx->bind_tcs_state(pctx, NULL);
      pctx->bind_tes_state(pctx, NULL);
   }

   const struct pipe_viewport_state viewport = {
      .scale = {SIZE / 2, SIZE / 2, 0.5},
      .translate = {SIZE / 2, SIZE / 2, 0.5},
   };
   pctx->set_viewport_states(pctx, 0, 1, &viewport);
   struct pipe_rasterizer_state rast = rasterizer();
   pctx->bind_vs_state(pctx, plain_vs);
   test_triangles(pctx, "no size in the shader", &rast);

   pctx->bind_vs_state(pctx, layer_vs);
   test_triangles(pctx, "layer", &rast);

   pctx->bind_vs_state(pctx, vs);
   rast.point_size_per_vertex = false;
   test_triangles(pctx, "size from the state", &rast);

   rast = rasterizer();
   rast.fill_front = rast.fill_back = PIPE_POLYGON_MODE_FILL;
   test_triangles(pctx, "filled", &rast);

   rast.fill_front = rast.fill_back = PIPE_POLYGON_MODE_LINE;
   test_triangles(pctx, "edges", &rast);

   rast = rasterizer();
   rast.offset_point = true;
   rast.offset_units = 4;
   test_triangles(pctx, "depth offset", &rast);

   rast = rasterizer();
   pctx->bind_fs_state(pctx, face_fs);
   test_triangles(pctx, "gl_FrontFacing", &rast);
   pctx->bind_fs_state(pctx, fs);

   struct pipe_query *query =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(query && pctx->begin_query(pctx, query));
   test_triangles(pctx, "query", &rast);
   CHECK(pctx->end_query(pctx, query));
   pctx->destroy_query(pctx, query);

   /* The geometry shader outputs triangles without a size. */
   pctx->bind_gs_state(pctx, plain_gs);
   test_triangles(pctx, "no size in the geometry shader", &rast);
   pctx->bind_gs_state(pctx, NULL);

   test_legacy_varyings(pctx);

   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&image, NULL);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_vs_state(pctx, plain_vs);
   pctx->delete_vs_state(pctx, edge_vs);
   pctx->delete_vs_state(pctx, legacy_vs);
   pctx->delete_vs_state(pctx, legacy_edge_vs);
   pctx->delete_vs_state(pctx, layer_vs);
   pctx->delete_gs_state(pctx, gs);
   pctx->delete_gs_state(pctx, plain_gs);
   pctx->delete_tcs_state(pctx, tcs);
   pctx->delete_tes_state(pctx, tes);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_fs_state(pctx, legacy_fs);
   pctx->delete_fs_state(pctx, face_fs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_blend_state(pctx, bs);
   pctx->delete_depth_stencil_alpha_state(pctx, zs);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);

   if (failures) {
      printf("FAIL: %u\n", failures);
      return 1;
   }
   puts("PASS");
   return 0;
}
