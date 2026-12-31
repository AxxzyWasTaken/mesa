/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim, verify that M5 (G17G/G17S) and G18G admit draws
 * where the fragment shader only reads a single interpolation mode (e.g. flat
 * or noperspective) while the vertex shader also exports unused varying
 * components that agx_assign_uvs() places into another mode (smooth).
 *
 * Covers:
 *  - 10 varying components, 8 flat read + 2 unused (counts_32 = 0x802,
 *    matching Alacritty 0.17's GLSL 3.3 background pass),
 *  - 10 varying components, 4 flat read + 6 unused (counts_32 = 0x406),
 *  - 6 varying components (<= 8), 4 flat read + 2 unused (counts_32 = 0x402),
 *  - 6 varying components (<= 8), 2 linear read + 4 unused (counts_32 = 0x20004).
 *
 * Also draws with a fragment shader that reads only flat inputs into a render
 * without colour (depth and stencil, or no attachment at all), and with three
 * flat inputs beside a colour.
 *
 * Under g17s-kernel with ASAHI_SHIM_M5_EXPECT_VALID=1, every flushed batch
 * also passes the M5 kernel admission checks.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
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

static nir_shader *
build_vs(const char *name, unsigned var0_comps, unsigned var1_comps,
         unsigned var2_comps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "%s", name);

   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_store_output(&b,
                    nir_vec4(&b, vid, vid, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1);

   if (var0_comps) {
      nir_def *comps[4] = {
         nir_imm_float(&b, 0.25f), nir_imm_float(&b, 0.75f),
         nir_imm_float(&b, 0.50f), nir_imm_float(&b, 1.00f),
      };
      nir_store_output(&b, nir_vec(&b, comps, var0_comps), nir_imm_int(&b, 0),
                       .base = 1, .write_mask = BITFIELD_MASK(var0_comps),
                       .io_semantics.location = VARYING_SLOT_VAR0,
                       .io_semantics.num_slots = 1);
   }

   if (var1_comps) {
      nir_def *comps[4] = {
         nir_imm_float(&b, 0.1f), nir_imm_float(&b, 0.2f),
         nir_imm_float(&b, 0.3f), nir_imm_float(&b, 1.0f),
      };
      nir_store_output(&b, nir_vec(&b, comps, var1_comps), nir_imm_int(&b, 0),
                       .base = 2, .write_mask = BITFIELD_MASK(var1_comps),
                       .io_semantics.location = VARYING_SLOT_VAR1,
                       .io_semantics.num_slots = 1);
   }

   if (var2_comps) {
      nir_def *comps[4] = {
         nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
         nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f),
      };
      nir_store_output(&b, nir_vec(&b, comps, var2_comps), nir_imm_int(&b, 0),
                       .base = 3, .write_mask = BITFIELD_MASK(var2_comps),
                       .io_semantics.location = VARYING_SLOT_VAR2,
                       .io_semantics.num_slots = 1);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs_flat_one(const char *name, gl_varying_slot slot)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   nir_def *c = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                               .io_semantics.location = slot,
                               .io_semantics.num_slots = 1);
   nir_store_output(&b, c, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs_flat_two(const char *name, gl_varying_slot slot0,
                  gl_varying_slot slot1)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   nir_def *c0 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                                .io_semantics.location = slot0,
                                .io_semantics.num_slots = 1);
   nir_def *c1 = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 1,
                                .io_semantics.location = slot1,
                                .io_semantics.num_slots = 1);
   nir_def *c = nir_fadd(&b, c0, c1);
   nir_store_output(&b, c, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs_flat_three(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   nir_def *c = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *in = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = i,
                                   .io_semantics.location = VARYING_SLOT_VAR0 + i,
                                   .io_semantics.num_slots = 1);
      c = nir_fadd(&b, c, nir_replicate(&b, in, 4));
   }
   nir_store_output(&b, c, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs_linear_var1(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   nir_def *bary = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
   nir_def *uv = nir_load_interpolated_input(
      &b, 2, 32, bary, nir_imm_int(&b, 0), .base = 0,
      .io_semantics.location = VARYING_SLOT_VAR1, .io_semantics.num_slots = 1);
   nir_def *c = nir_vec4(&b, nir_channel(&b, uv, 0), nir_channel(&b, uv, 1),
                         nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_store_output(&b, c, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
run_case(struct pipe_context *pipe, const char *label, nir_shader *vs_nir,
         nir_shader *fs_nir, uint32_t expected_counts_32)
{
   struct pipe_shader_state vs_state = {.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = vs_nir};
   struct pipe_shader_state fs_state = {.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = fs_nir};
   void *vs = pipe->create_vs_state(pipe, &vs_state);
   void *fs = pipe->create_fs_state(pipe, &fs_state);
   CHECK(vs && fs);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct agx_context *ctx = agx_context(pipe);
   struct agx_batch *batch = agx_get_batch(ctx);
   const unsigned draws_before = batch->draws;
   const unsigned refused_before = batch->draws_refused;

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &draw, 1);

   CHECK(ctx->batch == batch);
   CHECK(batch->draws_refused == refused_before);
   CHECK(batch->draws == draws_before + 1);
   if (batch->linked_varyings.counts_32.opaque[0] != expected_counts_32) {
      fprintf(stderr, "%s: expected counts_32=%#x, got %#x\n", label,
              expected_counts_32, batch->linked_varyings.counts_32.opaque[0]);
      exit(1);
   }
   CHECK(batch->linked_varyings.counts_16.opaque[0] == 0);

   pipe->flush(pipe, NULL, 0);
   printf("%s: PASS (counts_32=%#x)\n", label, expected_counts_32);

   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
}

/* Sixteen smooth vec4s need seventeen bindings including position W. */
static void
run_smooth_case(struct pipe_context *pipe, unsigned count)
{
   nir_shader *vs = build_vs("vs_smooth", 0, 0, 0);
   nir_builder v =
      nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(vs)));
   nir_builder f = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs_smooth");
   nir_def *vid = nir_u2f32(&v, nir_load_vertex_id(&v));
   nir_def *bary =
      nir_load_barycentric_pixel(&f, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *sum = nir_imm_vec4(&f, 0, 0, 0, 0);
   for (unsigned i = 0; i < count; ++i) {
      nir_def *value = nir_replicate(&v, nir_fadd_imm(&v, vid, i), 4);
      nir_store_output(&v, value, nir_imm_int(&v, 0), .base = i + 1,
                       .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_VAR0 + i,
                       .io_semantics.num_slots = 1);
      nir_def *in = nir_load_interpolated_input(
         &f, 4, 32, bary, nir_imm_int(&f, 0), .base = i,
         .io_semantics.location = VARYING_SLOT_VAR0 + i,
         .io_semantics.num_slots = 1);
      sum = nir_fadd(&f, sum, in);
   }
   nir_store_output(&f, sum, nir_imm_int(&f, 0), .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(vs, nir_shader_get_entrypoint(vs));
   nir_shader_gather_info(f.shader, nir_shader_get_entrypoint(f.shader));
   run_case(pipe, "smooth-vec4s", vs, f.shader, count * 4);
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
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] =
         {
            .texture = rt,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .level = 0,
            .first_layer = 0,
            .last_layer = 0,
         },
   };
   pipe->set_framebuffer_state(pipe, &fb);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = 1,
      .depth_clip_far = 1,
      .front_ccw = 1,
   };
   void *rast_so = pipe->create_rasterizer_state(pipe, &rast);
   pipe->bind_rasterizer_state(pipe, rast_so);

   struct pipe_blend_state blend = {
      .rt[0].colormask = PIPE_MASK_RGBA,
   };
   void *blend_so = pipe->create_blend_state(pipe, &blend);
   pipe->bind_blend_state(pipe, blend_so);

   struct pipe_depth_stencil_alpha_state dsa = {0};
   void *dsa_so = pipe->create_depth_stencil_alpha_state(pipe, &dsa);
   pipe->bind_depth_stencil_alpha_state(pipe, dsa_so);

   void *ve = pipe->create_vertex_elements_state(pipe, 0, NULL);
   pipe->bind_vertex_elements_state(pipe, ve);

   /* Case 1: Alacritty pass 0 shape — 10 components (2 unused smooth + 8 flat) */
   run_case(pipe, "alacritty-10comp-flat-only-fs",
            build_vs("vs_10comp_1", 2, 4, 4),
            build_fs_flat_two("fs_flat_var1_var2", VARYING_SLOT_VAR1,
                              VARYING_SLOT_VAR2),
            (8u << 8) | 2u);

   /* Case 2: 10 components with only 1 flat vec4 read (6 unused smooth + 4 flat) */
   run_case(pipe, "10comp-single-flat-fs",
            build_vs("vs_10comp_2", 2, 4, 4),
            build_fs_flat_one("fs_flat_var2", VARYING_SLOT_VAR2),
            (4u << 8) | 6u);

   /* Case 3: <= 8 components — 6 components (2 unused smooth + 4 flat) */
   run_case(pipe, "small-6comp-flat-only-fs",
            build_vs("vs_6comp_flat", 2, 4, 0),
            build_fs_flat_one("fs_flat_var1", VARYING_SLOT_VAR1),
            (4u << 8) | 2u);

   /* Case 4: <= 8 components — 6 components (4 unused smooth + 2 linear) */
   run_case(pipe, "small-6comp-linear-only-fs",
            build_vs("vs_6comp_linear", 4, 2, 0),
            build_fs_linear_var1("fs_linear_var1"),
            (2u << 16) | 4u);

   /* Case 5: three flat inputs of one component each */
   run_case(pipe, "three-flat-inputs-fs",
            build_vs("vs_3comp_flat", 1, 1, 1),
            build_fs_flat_three("fs_flat_three"),
            3u << 8);

   run_smooth_case(pipe, 15);
   run_smooth_case(pipe, 16);

   /* Case 6: a render without colour. Only flat inputs, at most eight
    * components: once with depth and stencil attached, once with nothing. */
   struct pipe_resource zs_templ = templ;
   zs_templ.format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   zs_templ.bind = PIPE_BIND_DEPTH_STENCIL;
   struct pipe_resource *zs = screen->resource_create(screen, &zs_templ);
   CHECK(zs);
   for (unsigned attached = 0; attached < 2; ++attached) {
      struct pipe_framebuffer_state no_colour = {
         .width = 64, .height = 64, .layers = 1, .samples = 1,
      };
      if (attached) {
         no_colour.zsbuf.texture = zs;
         no_colour.zsbuf.format = zs->format;
      }
      pipe->set_framebuffer_state(pipe, &no_colour);
      run_case(pipe, attached ? "no-colour-zs-flat-fs" : "no-attachment-flat-fs",
               build_vs("vs_4comp_flat", 4, 0, 0),
               build_fs_flat_one("fs_flat_var0", VARYING_SLOT_VAR0),
               4u << 8);
   }
   pipe->set_framebuffer_state(pipe, &fb);
   pipe_resource_reference(&zs, NULL);

   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->bind_blend_state(pipe, NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rast_so);
   pipe->delete_blend_state(pipe, blend_so);
   pipe->delete_depth_stencil_alpha_state(pipe, dsa_so);
   pipe->delete_vertex_elements_state(pipe, ve);
   pipe_resource_reference(&rt, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   close(fd);
   return 0;
}
