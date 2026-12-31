/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify that Gallium Aurora enables native 16-bit (mediump) shader support on
 * G18G (M6) by default, still honors the browser driconf no_fp16 override, and
 * compiles mediump fragment shaders (including formerly refused half
 * immediate/abs/FMA/FSEL/derivative shapes) cleanly under the no-op DRM shim
 * (ASAHI_SHIM_CHIP=g18g). */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_chip.h"
#include "compiler/glsl_types.h"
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

static struct pipe_screen *
create_g18g_screen(const char *exec_name, driOptionCache *info,
                   driOptionCache *options)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   driInjectExecName(exec_name);

   static const driOptionDescription descriptions[] = {
      DRI_CONF_SECTION_DEBUG
         DRI_CONF_FORCE_GL_RENDERER()
      DRI_CONF_SECTION_END
#include "driinfo_asahi.h"
   };
   driParseOptionInfo(info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = options,
      .options_info = info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);
   CHECK(agx_chip_is_agx3d(agx_device(screen)->chip));
   return screen;
}

static void
check_fp16_caps(struct pipe_screen *screen, bool expected)
{
   const struct agx_device *dev = agx_device(screen);
   CHECK(((dev->debug & AGX_DBG_NO16) == 0) == expected);

   for (unsigned i = 0; i <= MESA_SHADER_COMPUTE; ++i) {
      const struct pipe_shader_caps *caps = &screen->shader_caps[i];
      CHECK(caps->fp16 == expected);
      CHECK(caps->glsl_16bit_consts == expected);
      CHECK(caps->fp16_derivatives == expected);
      CHECK(caps->glsl_16bit_load_dst == expected);
   }
}

static nir_shader *
make_mediump_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "g18g_mediump_fs");
   nir_def *bary =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *v = nir_load_interpolated_input(
      &b, 4, 32, bary, nir_imm_int(&b, 0),
      .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_def *x = nir_f2f16(&b, nir_channel(&b, v, 0));
   nir_def *y = nir_f2f16(&b, nir_channel(&b, v, 1));

   /* Alacritty underline/undercurl and mediump lowering shapes:
    * 1.0 - |x|, saturating HFMA with immediate addend, half FCMPSEL, and
    * half-precision screen-space derivatives. */
   nir_def *r = nir_fsat(&b, nir_fsub(&b, nir_imm_float16(&b, 1.0),
                                      nir_fabs(&b, x)));
   nir_def *g = nir_fsat(&b, nir_ffma(&b, nir_fabs(&b, x), nir_fneg(&b, y),
                                      nir_imm_float16(&b, 0.5)));
   nir_def *bl = nir_bcsel(&b, nir_flt(&b, x, nir_imm_float16(&b, 0.5)),
                           nir_imm_float16(&b, 1.0),
                           nir_imm_float16(&b, 0.0));
   nir_def *a = nir_fadd(&b, nir_fabs(&b, nir_ddx(&b, x)),
                         nir_fabs(&b, nir_ddy(&b, y)));

   nir_store_output(&b, nir_f2f32(&b, nir_vec4(&b, r, g, bl, a)),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
make_passthrough_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "g18g_mediump_vs");
   nir_store_output(&b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = VARYING_SLOT_POS,
                       .num_slots = 1,
                    });
   nir_store_output(&b, nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f),
                    nir_imm_int(&b, 0), .base = 1, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = VARYING_SLOT_VAR0,
                       .num_slots = 1,
                    });
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

int
main(void)
{
   /* 1. Default application on G18G gets native 16-bit shader support. */
   driOptionCache info, options;
   struct pipe_screen *screen = create_g18g_screen("glxgears", &info, &options);
   check_fp16_caps(screen, true);

   /* Verify a mediump fragment shader compiles and links into a live G18G
    * binary without falling back or refusing. */
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe != NULL);

   struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt != NULL);

   struct pipe_framebuffer_state fb = {
      .width = 16,
      .height = 16,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   struct pipe_shader_state vs_state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = make_passthrough_vs(),
   };
   void *vs = pipe->create_vs_state(pipe, &vs_state);
   CHECK(vs != NULL);

   struct pipe_shader_state fs_state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = make_mediump_fs(),
   };
   void *fs = pipe->create_fs_state(pipe, &fs_state);
   CHECK(fs != NULL);

   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   void *ve = pipe->create_vertex_elements_state(pipe, 0, NULL);
   CHECK(ve != NULL);
   pipe->bind_vertex_elements_state(pipe, ve);

   struct pipe_rasterizer_state rast_state = {
      .front_ccw = true,
      .cull_face = PIPE_FACE_NONE,
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .depth_clip_near = true,
      .depth_clip_far = true,
   };
   void *rast = pipe->create_rasterizer_state(pipe, &rast_state);
   pipe->bind_rasterizer_state(pipe, rast);

   struct pipe_blend_state blend_state = {
      .rt[0] = {.colormask = 0xf},
   };
   void *blend = pipe->create_blend_state(pipe, &blend_state);
   pipe->bind_blend_state(pipe, blend);

   struct pipe_depth_stencil_alpha_state dsa_state = {0};
   void *dsa = pipe->create_depth_stencil_alpha_state(pipe, &dsa_state);
   pipe->bind_depth_stencil_alpha_state(pipe, dsa);

   struct pipe_viewport_state vp = {
      .scale = {8.0f, 8.0f, 0.5f},
      .translate = {8.0f, 8.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);
   pipe->set_sample_mask(pipe, ~0u);

   struct pipe_draw_info draw = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   pipe->draw_vbo(pipe, &draw, 0, NULL, &range, 1);

   struct agx_context *ctx = agx_context(pipe);
   CHECK(ctx->fs != NULL && ctx->fs->b.info.binary_size > 0);

   struct pipe_fence_handle *fence = NULL;
   pipe->flush(pipe, &fence, 0);
   CHECK(fence != NULL);
   CHECK(screen->fence_finish(screen, pipe, fence, OS_TIMEOUT_INFINITE));
   screen->fence_reference(screen, &fence, NULL);

   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->bind_blend_state(pipe, NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
   pipe->delete_vertex_elements_state(pipe, ve);
   pipe->delete_rasterizer_state(pipe, rast);
   pipe->delete_blend_state(pipe, blend);
   pipe->delete_depth_stencil_alpha_state(pipe, dsa);
   pipe->set_framebuffer_state(pipe, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&rt, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);

   /* 2. Browser driconf override (asahi_no_fp16) still disables 16-bit on G18G. */
   struct pipe_screen *browser_screen =
      create_g18g_screen("firefox", &info, &options);
   check_fp16_caps(browser_screen, false);
   browser_screen->destroy(browser_screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);

   printf("g18g: native fp16/mediump ok\n");
   return 0;
}
