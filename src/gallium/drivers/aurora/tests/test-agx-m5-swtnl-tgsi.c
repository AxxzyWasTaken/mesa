/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Vertex and geometry shaders that agx_swtnl_draw() runs on the TGSI
 * interpreter (a build without LLVM) on M5, through their transform feedback:
 * gathers whose offset differs per vertex, and geometry shaders that write
 * several vertex streams. Also the M5 lowering of gather offsets for shaders
 * that stay on the GPU. */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "draw/draw_context.h"
#include "draw/draw_private.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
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

static nir_variable *
output(nir_builder *b, unsigned slot, unsigned index)
{
   nir_variable *var = nir_variable_create(b->shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out");
   var->data.location = slot;
   var->data.driver_location = index;
   return var;
}

/* Capture a vec4 output of vertex stream `buffer` in that buffer. */
static void
capture_output(nir_builder *b, nir_variable *var, unsigned buffer)
{
   var->data.stream = buffer;
   var->data.explicit_xfb_buffer = true;
   var->data.explicit_offset = true;
   var->data.xfb.buffer = buffer;
   var->data.xfb.stride = 16;
   b->shader->info.has_transform_feedback_varyings = true;
   b->shader->info.xfb_stride[buffer] = 4;
}

static void *
create_fs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   nir_store_var(&b, output(&b, FRAG_RESULT_DATA0, 0),
                 nir_imm_vec4(&b, 0, 1, 0, 1), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   return fs;
}

/* A gather of texture 0 with an offset */
static nir_def *
gather(nir_builder *b, enum glsl_sampler_dim dim, nir_def *coord,
       nir_def *offset)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, offset ? 2 : 1);
   tex->op = nir_texop_tg4;
   tex->sampler_dim = dim;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (offset)
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_offset, offset);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);

   b->shader->info.num_textures = 1;
   BITSET_SET(b->shader->info.textures_used, 0);
   BITSET_SET(b->shader->info.samplers_used, 0);
   return &tex->def;
}

/* Draw points with the bound vertex and geometry shaders, and read back what
 * they capture in nr_buffers buffers of `count` vec4s each. */
static void
capture(struct pipe_context *pipe, unsigned count, unsigned nr_buffers,
        float *out)
{
   struct agx_context *ctx = agx_context(pipe);
   const unsigned size = count * 4 * sizeof(float);
   void *fs = create_fs(pipe);
   void *velems = pipe->create_vertex_elements_state(pipe, 0, NULL);
   const struct pipe_rasterizer_state rast = {
      .rasterizer_discard = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .clip_halfz = true,
   };
   void *rast_state = pipe->create_rasterizer_state(pipe, &rast);
   CHECK(velems && rast_state);
   pipe->bind_fs_state(pipe, fs);
   pipe->bind_vertex_elements_state(pipe, velems);
   pipe->bind_rasterizer_state(pipe, rast_state);

   struct pipe_resource *buf[PIPE_MAX_SO_BUFFERS];
   struct pipe_stream_output_target *so[PIPE_MAX_SO_BUFFERS];
   const uint32_t offsets[PIPE_MAX_SO_BUFFERS] = {0};
   memset(out, 0, nr_buffers * size);
   for (unsigned i = 0; i < nr_buffers; ++i) {
      buf[i] = pipe_buffer_create(pipe->screen, PIPE_BIND_STREAM_OUTPUT,
                                  PIPE_USAGE_DEFAULT, size);
      CHECK(buf[i]);
      pipe_buffer_write(pipe, buf[i], 0, size, out);
      so[i] = pipe->create_stream_output_target(pipe, buf[i], 0, size);
      CHECK(so[i]);
   }
   pipe->set_stream_output_targets(pipe, nr_buffers, so, offsets,
                                   MESA_PRIM_POINTS);

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_POINTS,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias range = {.count = count};
   agx_swtnl_draw(ctx, &info, &range);
   CHECK(ctx->swtnl_draw && !ctx->swtnl_draw->llvm);
   pipe->flush(pipe, NULL, 0);

   pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_POINTS);
   for (unsigned i = 0; i < nr_buffers; ++i) {
      pipe_buffer_read(pipe, buf[i], 0, size, out + i * count * 4);
      pipe_so_target_reference(&so[i], NULL);
      pipe_resource_reference(&buf[i], NULL);
   }
   pipe->bind_fs_state(pipe, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_fs_state(pipe, fs);
   pipe->delete_vertex_elements_state(pipe, velems);
   pipe->delete_rasterizer_state(pipe, rast_state);
}

/* textureGatherOffset() may take a different offset for each vertex, and the
 * interpreter runs four of them at once. The 16x16 texture counts its texels. */
static void
check_gather_offsets(struct pipe_context *pipe, bool rect)
{
   uint8_t texels[16 * 16];
   for (unsigned i = 0; i < sizeof(texels); ++i)
      texels[i] = i;
   const struct pipe_resource templ = {
      .target = rect ? PIPE_TEXTURE_RECT : PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      /* The shim runs no GPU work to decompress or detile the texture. */
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *tex =
      pipe->screen->resource_create(pipe->screen, &templ);
   CHECK(tex);
   const struct pipe_box box = {.width = 16, .height = 16, .depth = 1};
   pipe->texture_subdata(pipe, tex, 0, PIPE_MAP_WRITE, &box, texels, 16,
                         sizeof(texels));
   struct pipe_sampler_view templ_view;
   u_sampler_view_default_template(&templ_view, tex, tex->format);
   struct pipe_sampler_view *view =
      pipe->create_sampler_view(pipe, tex, &templ_view);
   const struct pipe_sampler_state sampler = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
      .unnormalized_coords = rect,
   };
   void *samp = pipe->create_sampler_state(pipe, &sampler);
   CHECK(view && samp);
   pipe->set_sampler_views(pipe, MESA_SHADER_VERTEX, 0, 1, 0, &view);
   pipe->bind_sampler_states(pipe, MESA_SHADER_VERTEX, 0, 1, &samp);

   /* Vertex v gathers around (8, 8) + (v - 4, 3 - v). */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "gather");
   nir_def *v = nir_load_vertex_id(&b);
   nir_def *offset =
      nir_vec2(&b, nir_iadd_imm(&b, v, -4), nir_isub_imm(&b, 3, v));
   const float center = rect ? 8.0f : 0.5f;
   nir_def *res = gather(&b, rect ? GLSL_SAMPLER_DIM_RECT : GLSL_SAMPLER_DIM_2D,
                         nir_imm_vec2(&b, center, center), offset);
   nir_variable *out_pos = output(&b, VARYING_SLOT_POS, 0);
   capture_output(&b, out_pos, 0);
   nir_store_var(&b, out_pos, res, 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   const struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output =
         {
            .num_outputs = 1,
            .stride = {4},
            .output = {{.num_components = 4}},
         },
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   pipe->bind_vs_state(pipe, vs);

   /* The last quad is not full. */
   float out[7][4];
   capture(pipe, ARRAY_SIZE(out), 1, &out[0][0]);
   for (unsigned i = 0; i < ARRAY_SIZE(out); ++i) {
      const unsigned x = 7 + i - 4, y = 7 + 3 - i;
      const unsigned expect[4] = {(y + 1) * 16 + x, (y + 1) * 16 + x + 1,
                                  y * 16 + x + 1, y * 16 + x};
      for (unsigned c = 0; c < 4; ++c)
         CHECK(fabsf(out[i][c] * 255.0f - expect[c]) < 0.01f);
   }

   pipe->bind_vs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->set_sampler_views(pipe, MESA_SHADER_VERTEX, 0, 0, 1, NULL);
   pipe->bind_sampler_states(pipe, MESA_SHADER_VERTEX, 0, 1, (void *[]){NULL});
   pipe->delete_sampler_state(pipe, samp);
   pipe_sampler_view_reference(&view, NULL);
   pipe_resource_reference(&tex, NULL);
}

/* A geometry shader need not call EndStreamPrimitive(): its end completes the
 * primitives of all streams. Stream s gets s + 1 points per input point, and
 * nothing is left over for the next input point. */
static void
check_streams(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_store_var(&b, output(&b, VARYING_SLOT_POS, 0),
                 nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pipe->create_vs_state(pipe, &state);

   b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, &agx_nir_options,
                                      "gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 10;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 0xf;
   nir_variable *pos = output(&b, VARYING_SLOT_POS, 0);
   nir_variable *vars[4];
   for (unsigned s = 0; s < 4; ++s) {
      vars[s] = output(&b, VARYING_SLOT_VAR0 + s, 1 + s);
      capture_output(&b, vars[s], s);
   }
   nir_def *prim = nir_u2f32(&b, nir_load_primitive_id(&b));
   for (unsigned s = 0; s < 4; ++s) {
      for (unsigned p = 0; p <= s; ++p) {
         nir_store_var(&b, pos, nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
         nir_store_var(&b, vars[s],
                       nir_vec4(&b, prim, nir_imm_float(&b, s),
                                nir_imm_float(&b, p), nir_imm_float(&b, 1)),
                       0xf);
         nir_emit_vertex(&b, .stream_id = s);
      }
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   state = (struct pipe_shader_state){
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {.num_outputs = 4, .stride = {4, 4, 4, 4}},
   };
   for (unsigned s = 0; s < 4; ++s) {
      state.stream_output.output[s] = (struct pipe_stream_output){
         .register_index = 1 + s,
         .num_components = 4,
         .output_buffer = s,
         .stream = s,
      };
   }
   void *gs = pipe->create_gs_state(pipe, &state);
   CHECK(vs && gs);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_gs_state(pipe, gs);

   /* The buffers of streams 1 to 3 fill up before the draw ends. */
   float out[4][12][4];
   capture(pipe, ARRAY_SIZE(out[0]), 4, &out[0][0][0]);
   for (unsigned s = 0; s < 4; ++s) {
      for (unsigned i = 0; i < ARRAY_SIZE(out[0]); ++i) {
         CHECK(out[s][i][0] == i / (s + 1));
         CHECK(out[s][i][1] == s);
         CHECK(out[s][i][2] == i % (s + 1));
         CHECK(out[s][i][3] == 1);
      }
   }

   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_gs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_gs_state(pipe, gs);
}

/* A fragment shader that gathers from a rectangle texture. With `lowered`, it
 * adds the offset to the coordinates, which are in texels, by itself. */
static struct agx_uncompiled_shader *
create_rect_gather_fs(struct pipe_context *pipe, bool lowered)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "rect");
   nir_variable *in =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "in");
   in->data.location = VARYING_SLOT_VAR0;
   nir_def *value = nir_load_var(&b, in);
   nir_def *coord = nir_trim_vector(&b, value, 2);
   nir_def *offset = nir_f2i32(&b, nir_channels(&b, value, 0xc));
   if (lowered) {
      coord = nir_fadd(&b, coord, nir_i2f32(&b, offset));
      offset = NULL;
   }
   nir_store_var(&b, output(&b, FRAG_RESULT_DATA0, 0),
                 gather(&b, GLSL_SAMPLER_DIM_RECT, coord, offset), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   const struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   struct agx_uncompiled_shader *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   agx_shader_wait_ready(fs);
   return fs;
}

static void
check_rect_gather_lowering(struct pipe_context *pipe)
{
   struct agx_uncompiled_shader *fs = create_rect_gather_fs(pipe, false);
   struct agx_uncompiled_shader *ref = create_rect_gather_fs(pipe, true);
   CHECK(fs->serialized_nir.size == ref->serialized_nir.size);
   CHECK(!memcmp(fs->serialized_nir.data, ref->serialized_nir.data,
                 ref->serialized_nir.size));
   pipe->delete_fs_state(pipe, fs);
   pipe->delete_fs_state(pipe, ref);
}

int
main(int argc, char **argv)
{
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
   CHECK(screen);
   CHECK(agx_chip_g17_m5(agx_device(screen)->chip));

   setenv("DRAW_USE_LLVM", "0", 1);
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   const char *only = argc > 1 ? argv[1] : NULL;
   if (!only || !strcmp(only, "gather"))
      check_gather_offsets(pipe, false);
   if (!only || !strcmp(only, "gather-rect"))
      check_gather_offsets(pipe, true);
   if (!only || !strcmp(only, "streams"))
      check_streams(pipe);
   if (!only || !strcmp(only, "rect-lowering"))
      check_rect_gather_lowering(pipe);

   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);
   puts("PASS");
   return 0;
}
