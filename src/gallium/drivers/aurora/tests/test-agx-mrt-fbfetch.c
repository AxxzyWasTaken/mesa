/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify that Gallium fragment shaders reading resident colour attachments via
 * GL_EXT_shader_framebuffer_fetch compile monolithically under the AGX3
 * local-read pixel protocol so every loaded and stored tile partition's pixel
 * classes are ordered and held by the fragment state loader.
 *
 * Without monolithic local-read compilation, a split main shader reads RT1+
 * under class pair 0 without claiming the loaded partition's class pair in
 * g17p_colour_classes, racing earlier writers (RAW) and later writers (WAR).
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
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

static struct pipe_resource *
create_target(struct pipe_screen *screen, enum pipe_format format,
              unsigned samples)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = format,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *rsrc = screen->resource_create(screen, &templ);
   CHECK(rsrc);
   return rsrc;
}

static void *
create_fbfetch_fs(struct pipe_context *pipe, unsigned fetch_rt,
                  unsigned write_rt, bool textured, bool branching)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "MRT fbfetch FS");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *fetched = nir_load_output(
      &b, 4, 32, zero, .dest_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_DATA0 + fetch_rt,
      .io_semantics.fb_fetch_output = 1);

   if (textured) {
      nir_def *coord = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *uv = nir_fmul_imm(&b, coord, 1.0f / 64.0f);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->op = nir_texop_tex;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      /* Frontends set this. Without it the driver binds no texture. */
      BITSET_SET(b.shader->info.textures_used, 0);
      fetched = nir_fadd(&b, fetched, &tex->def);
   }

   if (branching) {
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *cond = nir_flt_imm(&b, x, 32.0f);
      nir_def *alt = nir_fsub(&b, nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f),
                              fetched);
      nir_push_if(&b, cond);
      nir_def *then_val = nir_fmul_imm(&b, fetched, 0.5f);
      nir_push_else(&b, NULL);
      nir_def *else_val = nir_fadd_imm(&b, alt, 0.25f);
      nir_pop_if(&b, NULL);
      fetched = nir_if_phi(&b, then_val, else_val);
   }

   nir_store_output(&b, fetched, zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0 + write_rt);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   CHECK(b.shader->info.fs.uses_fbfetch_output);

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   return fs;
}

static void
draw_one(struct pipe_context *pipe)
{
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
}

static void
check_fbfetch_case(struct pipe_screen *screen, struct pipe_context *pipe,
                   const enum pipe_format *formats, unsigned nr_cbufs,
                   unsigned samples, unsigned fetch_rt, unsigned write_rt,
                   bool textured, bool blended, bool branching,
                   uint8_t expected_classes)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_resource *targets[PIPE_MAX_COLOR_BUFS] = {0};
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .samples = samples,
      .nr_cbufs = nr_cbufs,
   };
   for (unsigned i = 0; i < nr_cbufs; ++i) {
      targets[i] = create_target(screen, formats[i], samples);
      fb.cbufs[i] = (struct pipe_surface){
         .texture = targets[i],
         .format = formats[i],
      };
   }
   pipe->set_framebuffer_state(pipe, &fb);

   struct pipe_resource *tex = NULL;
   struct pipe_sampler_view *view = NULL;
   void *sampler = NULL;
   if (textured) {
      tex = create_target(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 1);
      struct pipe_sampler_view sv_templ = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .target = PIPE_TEXTURE_2D,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
      };
      view = pipe->create_sampler_view(pipe, tex, &sv_templ);
      CHECK(view);
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);

      struct pipe_sampler_state s_templ = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_LINEAR,
         .mag_img_filter = PIPE_TEX_FILTER_LINEAR,
      };
      sampler = pipe->create_sampler_state(pipe, &s_templ);
      CHECK(sampler);
      pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 1, &sampler);
   }

   struct pipe_blend_state blend = {.independent_blend_enable = true};
   blend.rt[write_rt].colormask = PIPE_MASK_RGBA;
   if (blended) {
      blend.rt[write_rt].blend_enable = true;
      blend.rt[write_rt].rgb_func = PIPE_BLEND_ADD;
      blend.rt[write_rt].rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
      blend.rt[write_rt].rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
      blend.rt[write_rt].alpha_func = PIPE_BLEND_ADD;
      blend.rt[write_rt].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
      blend.rt[write_rt].alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   }
   void *blend_state = pipe->create_blend_state(pipe, &blend);
   CHECK(blend_state);
   pipe->bind_blend_state(pipe, blend_state);

   void *fs = create_fbfetch_fs(pipe, fetch_rt, write_rt, textured, branching);
   pipe->bind_fs_state(pipe, fs);

   const unsigned refused = ctx->skipped_no_program;
   draw_one(pipe);

   CHECK(ctx->skipped_no_program == refused);
   CHECK(ctx->batch);
   CHECK(!ctx->batch->draws_refused && !ctx->batch->native_rejected);
   CHECK(ctx->linked.fs);
   CHECK(ctx->linked.fs->inline_blend_fs != NULL);
   CHECK(ctx->linked.fs->inline_blend_fs->b.info.agx3_colour_link.entry_emitted);
   CHECK(ctx->linked.fs->inline_blend_fs->b.info.reads_tib);
   if (ctx->linked.fs->g17p_colour_classes != expected_classes) {
      fprintf(stderr,
              "MRT fbfetch mismatch (samples=%u cbufs=%u fetch=%u write=%u "
              "tex=%u blend=%u cf=%u): got colour_classes=0x%x expected=0x%x\n",
              samples, nr_cbufs, fetch_rt, write_rt, textured, blended,
              branching, ctx->linked.fs->g17p_colour_classes, expected_classes);
      exit(1);
   }

   pipe->flush(pipe, NULL, 0);

   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_state);

   if (textured) {
      pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 1, NULL);
      pipe->delete_sampler_state(pipe, sampler);
      pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
      pipe_sampler_view_reference(&view, NULL);
      pipe_resource_reference(&tex, NULL);
   }

   struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   for (unsigned i = 0; i < nr_cbufs; ++i)
      pipe_resource_reference(&targets[i], NULL);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info = {0}, options = {0};
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   CHECK(agx_chip_local_read_tilebuffer(dev->chip));

   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   const float vertices[3][4] = {
      {-1.0f, -1.0f, 0.0f, 1.0f},
      { 3.0f, -1.0f, 0.0f, 1.0f},
      {-1.0f,  3.0f, 0.0f, 1.0f},
   };
   struct pipe_resource *vbo = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(vertices));
   CHECK(vbo);
   pipe_buffer_write(pipe, vbo, 0, sizeof(vertices), vertices);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
   pipe->set_vertex_buffers(pipe, 1, &vb);
   struct pipe_vertex_element ve = {
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
   };
   void *ve_state = pipe->create_vertex_elements_state(pipe, 1, &ve);
   CHECK(ve_state);
   pipe->bind_vertex_elements_state(pipe, ve_state);

   void *vs = util_make_vertex_passthrough_shader(
      pipe, 1, (enum tgsi_semantic[]){TGSI_SEMANTIC_POSITION},
      (unsigned[]){0}, false);
   CHECK(vs);
   pipe->bind_vs_state(pipe, vs);

   struct pipe_depth_stencil_alpha_state zs = {0};
   void *zs_state = pipe->create_depth_stencil_alpha_state(pipe, &zs);
   CHECK(zs_state);
   pipe->bind_depth_stencil_alpha_state(pipe, zs_state);

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .half_pixel_center = true,
      .bottom_edge_rule = true,
      .multisample = true,
   };
   void *rast_state = pipe->create_rasterizer_state(pipe, &rast);
   CHECK(rast_state);
   pipe->bind_rasterizer_state(pipe, rast_state);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   /* Contrasting 1x single-RT RGBA8 fbfetch: holds pair 0 only. */
   const enum pipe_format one_rgba8[1] = {PIPE_FORMAT_R8G8B8A8_UNORM};
   check_fbfetch_case(screen, pipe, one_rgba8, 1, 1, 0, 0, false, false, false,
                      0x1);

   /* 1x 2-RT RGBA8: fetch RT1 -> write RT0 (RAW+WAR on pair 1, write pair 0). */
   const enum pipe_format two_rgba8[2] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   check_fbfetch_case(screen, pipe, two_rgba8, 2, 1, 1, 0, false, false, false,
                      0x3);
   /* Textured 1x 2-RT: exercises cprog/resource-prefix paths with local-read. */
   check_fbfetch_case(screen, pipe, two_rgba8, 2, 1, 1, 0, true, false, false,
                      0x3);
   /* Blended 1x 2-RT: load-only RT1 + read-modify-write RT0 blend. */
   check_fbfetch_case(screen, pipe, two_rgba8, 2, 1, 1, 0, false, true, false,
                      0x3);
   /* Control flow between RT1 fetch and RT0 store. */
   check_fbfetch_case(screen, pipe, two_rgba8, 2, 1, 1, 0, false, false, true,
                      0x3);
   /* 1x 2-RT: fetch RT0 -> write RT1 (WAR on pair 0, write pair 1). */
   check_fbfetch_case(screen, pipe, two_rgba8, 2, 1, 0, 1, false, false, false,
                      0x3);
   /* 1x 2-RT: read-modify-write RT1 only (must hold pair 1 only). */
   check_fbfetch_case(screen, pipe, two_rgba8, 2, 1, 1, 1, false, false, false,
                      0x2);

   /* 1x 3-RT RGBA8: fetch RT2 -> write RT0 (pairs 0 and 2). */
   const enum pipe_format three_rgba8[3] = {
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   check_fbfetch_case(screen, pipe, three_rgba8, 3, 1, 2, 0, false, false,
                      false, 0x5);

   /* 2x and 4x MSAA MRT on AGX3B (RT0=RGBA32F, RT1=RGBA8; fetch RT1 -> RT0):
    * reproduces mesa#4060's RT1 framebuffer-fetch race under MSAA. */
   if (agx_chip_native_agx3(dev->chip)) {
      const enum pipe_format wide_mrt[2] = {
         PIPE_FORMAT_R32G32B32A32_FLOAT,
         PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      check_fbfetch_case(screen, pipe, wide_mrt, 2, 2, 1, 0, false, false,
                         false, 0x3);
      check_fbfetch_case(screen, pipe, wide_mrt, 2, 4, 1, 0, false, false,
                         false, 0x3);
   }

   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rast_state);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, zs_state);
   pipe->bind_vs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, ve_state);
   pipe->set_vertex_buffers(pipe, 0, NULL);
   pipe_resource_reference(&vbo, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
