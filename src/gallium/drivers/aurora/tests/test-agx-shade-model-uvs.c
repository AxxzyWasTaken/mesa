/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim, check that linked shaders writing legacy GL colour
 * outputs (COL0/COL1 smooth/linear, or BFC0/BFC1) do not bake stale link-time
 * UVS indices when the chip does not key the producer on the bound fragment
 * shader's draw-time interpolation qualifiers (g17g_link_uvs / gs.link_uvs).
 *
 * glShadeModel(GL_FLAT) and GL_VERTEX_PROGRAM_TWO_SIDE are lowered in st/mesa
 * on the fragment shader variant at draw time, after nir_opt_varyings has
 * already copied link-time interpolation qualifiers into the producer.
 */
#include <fcntl.h>
#include <stddef.h>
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

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

static bool
pushes_uvs_index(const struct agx_compiled_shader *cs, gl_varying_slot slot)
{
   CHECK(cs);
   const unsigned off = offsetof(struct agx_draw_uniforms, uvs_index[slot]);
   for (unsigned i = 0; i < cs->push_range_count; ++i) {
      const struct agx_push_range *r = &cs->push[i];
      if (r->table == AGX_SYSVAL_TABLE_ROOT && r->offset <= off &&
          off + 2 <= r->offset + r->length * 2)
         return true;
   }
   return false;
}

static nir_shader *
build_vs(const char *name, bool write_col0, bool write_bfc0, bool col0_smooth,
         bool write_var0, bool var0_smooth, bool write_var1_flat)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "%s", name);

   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_store_output(&b, nir_vec4(&b, vid, vid, nir_imm_float(&b, 0.0f),
                                 nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1);

   unsigned base = 1;
   if (write_col0) {
      nir_store_output(&b, nir_vec4(&b, vid, nir_imm_float(&b, 0.25f),
                                    nir_imm_float(&b, 0.5f),
                                    nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0), .base = base++, .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_COL0,
                       .io_semantics.num_slots = 1);
   }
   if (write_bfc0) {
      nir_store_output(&b, nir_vec4(&b, nir_imm_float(&b, 0.25f), vid,
                                    nir_imm_float(&b, 0.75f),
                                    nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0), .base = base++, .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_BFC0,
                       .io_semantics.num_slots = 1);
   }
   if (write_var0) {
      nir_store_output(&b, nir_vec2(&b, nir_imm_float(&b, 0.75f),
                                    nir_imm_float(&b, 0.5f)),
                       nir_imm_int(&b, 0), .base = base++, .write_mask = 0x3,
                       .io_semantics.location = VARYING_SLOT_VAR0,
                       .io_semantics.num_slots = 1);
   }
   if (write_var1_flat) {
      nir_store_output(&b, nir_vec2(&b, nir_imm_float(&b, 0.125f),
                                    nir_imm_float(&b, 0.875f)),
                       nir_imm_int(&b, 0), .base = base++, .write_mask = 0x3,
                       .io_semantics.location = VARYING_SLOT_VAR1,
                       .io_semantics.num_slots = 1);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   /* Simulate nir_opt_varyings at glLinkProgram() time: BFC0 is never read by
    * the link-time FS, so perspective_varyings reflects only COL0/VAR0. */
   b.shader->info.known_interpolation_qualifiers = true;
   b.shader->info.linear_varyings = 0;
   b.shader->info.perspective_varyings =
      (write_col0 && col0_smooth ? VARYING_BIT_COL0 : 0) |
      (write_var0 && var0_smooth ? VARYING_BIT_VAR(0) : 0);
   return b.shader;
}

static nir_shader *
build_fs(const char *name, bool read_col0, bool col0_flat, bool read_bfc0,
         bool bfc0_flat, bool read_var0, bool read_var1_flat)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   nir_def *bary = nir_load_barycentric_pixel(&b, 32,
                                              .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
   unsigned base = 0;

   if (read_col0) {
      nir_def *c =
         col0_flat
            ? nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = base++,
                             .io_semantics.location = VARYING_SLOT_COL0,
                             .io_semantics.num_slots = 1)
            : nir_load_interpolated_input(&b, 4, 32, bary, nir_imm_int(&b, 0),
                                          .base = base++,
                                          .io_semantics.location = VARYING_SLOT_COL0,
                                          .io_semantics.num_slots = 1);
      acc = nir_fadd(&b, acc, c);
   }
   if (read_bfc0) {
      nir_def *c =
         bfc0_flat
            ? nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = base++,
                             .io_semantics.location = VARYING_SLOT_BFC0,
                             .io_semantics.num_slots = 1)
            : nir_load_interpolated_input(&b, 4, 32, bary, nir_imm_int(&b, 0),
                                          .base = base++,
                                          .io_semantics.location = VARYING_SLOT_BFC0,
                                          .io_semantics.num_slots = 1);
      acc = nir_fadd(&b, acc, c);
   }
   if (read_var0) {
      nir_def *uv = nir_load_interpolated_input(
         &b, 2, 32, bary, nir_imm_int(&b, 0), .base = base++,
         .io_semantics.location = VARYING_SLOT_VAR0,
         .io_semantics.num_slots = 1);
      acc = nir_fadd(&b, acc, nir_vec4(&b, nir_channel(&b, uv, 0),
                                       nir_channel(&b, uv, 1),
                                       nir_imm_float(&b, 0.0f),
                                       nir_imm_float(&b, 0.0f)));
   }
   if (read_var1_flat) {
      nir_def *v1 = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0),
                                   .base = base++,
                                   .io_semantics.location = VARYING_SLOT_VAR1,
                                   .io_semantics.num_slots = 1);
      acc = nir_fadd(&b, acc, nir_vec4(&b, nir_channel(&b, v1, 0),
                                       nir_channel(&b, v1, 1),
                                       nir_imm_float(&b, 0.0f),
                                       nir_imm_float(&b, 0.0f)));
   }

   nir_store_output(&b, acc, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_gs_col0_var0(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options,
                                                  "linked_gs_col0_var0");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   for (unsigned v = 0; v < 3; ++v) {
      nir_def *pos = nir_load_per_vertex_input(
         &b, 4, 32, nir_imm_int(&b, v), nir_imm_int(&b, 0), .base = 0,
         .io_semantics.location = VARYING_SLOT_POS,
         .io_semantics.num_slots = 1);
      nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0,
                       .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_POS,
                       .io_semantics.num_slots = 1);
      nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.25f, 0.25f, 1.0f),
                       nir_imm_int(&b, 0), .base = 1, .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_COL0,
                       .io_semantics.num_slots = 1);
      nir_store_output(&b, nir_imm_vec2(&b, 0.75f, 0.5f),
                       nir_imm_int(&b, 0), .base = 2, .write_mask = 0x3,
                       .io_semantics.location = VARYING_SLOT_VAR0,
                       .io_semantics.num_slots = 1);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   b.shader->info.known_interpolation_qualifiers = true;
   b.shader->info.linear_varyings = 0;
   b.shader->info.perspective_varyings = VARYING_BIT_COL0 | VARYING_BIT_VAR(0);
   return b.shader;
}

static void
draw_tri(struct pipe_context *pctx)
{
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {
      .start = 0,
      .count = 3,
   };
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
}

static void *
create_shader(struct pipe_context *pctx, nir_shader *nir)
{
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = nir,
   };
   void *so = NULL;
   if (nir->info.stage == MESA_SHADER_VERTEX)
      so = pctx->create_vs_state(pctx, &state);
   else if (nir->info.stage == MESA_SHADER_FRAGMENT)
      so = pctx->create_fs_state(pctx, &state);
   else if (nir->info.stage == MESA_SHADER_GEOMETRY)
      so = pctx->create_gs_state(pctx, &state);
   CHECK(so);
   return so;
}

int
main(void)
{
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
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   const bool m5_links_vs = agx_chip_g17_m5(dev->chip);
   const bool gs_links_uvs =
      agx_chip_native_agx3(dev->chip) || agx_chip_hal300_path(dev->chip);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   struct pipe_blend_state blend = {.rt[0].colormask = 0xf};
   struct pipe_depth_stencil_alpha_state depth = {0};
   void *cso_rast = pctx->create_rasterizer_state(pctx, &rast);
   void *cso_blend = pctx->create_blend_state(pctx, &blend);
   void *cso_depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *cso_ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve);

   struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt);

   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);

   struct pipe_framebuffer_state fb = {
      .width = 16,
      .height = 16,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   struct pipe_viewport_state vp = {
      .scale = {8, 8, 0.5},
      .translate = {8, 8, 0.5},
   };
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);

   void *fs_col_smooth = create_shader(
      pctx, build_fs("fs_col_smooth", true, false, false, false, true, false));
   void *fs_col_flat = create_shader(
      pctx, build_fs("fs_col_flat", true, true, false, false, true, false));
   void *fs_twoside_smooth = create_shader(
      pctx, build_fs("fs_twoside_smooth", true, true, true, false, true, false));
   void *fs_modern = create_shader(
      pctx, build_fs("fs_modern", false, false, false, false, true, true));

   /* Case 1: linked VS with COL0 (smooth at link time) + VAR0 (smooth).
    * Rebinding to a flat-shaded FS moves COL0 after VAR0 in UVS. */
   void *vs_col_smooth = create_shader(
      pctx, build_vs("vs_col_smooth", true, false, true, true, true, false));
   pctx->bind_vs_state(pctx, vs_col_smooth);
   pctx->bind_fs_state(pctx, fs_col_smooth);
   draw_tri(pctx);
   struct agx_compiled_shader *compiled_smooth = ctx->vs;
   CHECK(compiled_smooth && !compiled_smooth->failed);
   CHECK(ctx->skipped_no_program == 0);
   CHECK(ctx->batch->uniforms.uvs_index[VARYING_SLOT_COL0] == 4);
   CHECK(ctx->batch->uniforms.uvs_index[VARYING_SLOT_VAR0] == 8);

   pctx->bind_fs_state(pctx, fs_col_flat);
   draw_tri(pctx);
   struct agx_compiled_shader *compiled_flat = ctx->vs;
   CHECK(compiled_flat && !compiled_flat->failed);
   CHECK(ctx->skipped_no_program == 0);
   CHECK(ctx->batch->uniforms.uvs_index[VARYING_SLOT_VAR0] == 4);
   CHECK(ctx->batch->uniforms.uvs_index[VARYING_SLOT_COL0] == 6);

   if (m5_links_vs) {
      CHECK(compiled_smooth != compiled_flat);
      CHECK(!pushes_uvs_index(compiled_smooth, VARYING_SLOT_COL0));
      CHECK(!pushes_uvs_index(compiled_flat, VARYING_SLOT_COL0));
   } else {
      CHECK(pushes_uvs_index(compiled_flat, VARYING_SLOT_COL0));
      CHECK(pushes_uvs_index(compiled_flat, VARYING_SLOT_VAR0));
   }

   /* Case 2: linked VS with explicit flat COL0 + BFC0 + smooth VAR0.
    * BFC0 is absent from link-time perspective_varyings, so keeping link-time
    * qualifiers places BFC0 in flat while draw-time agx_assign_uvs places it
    * in smooth whenever not flat-shaded. */
   void *vs_bfc = create_shader(
      pctx, build_vs("vs_bfc", true, true, false, true, true, false));
   pctx->bind_vs_state(pctx, vs_bfc);
   pctx->bind_fs_state(pctx, fs_twoside_smooth);
   draw_tri(pctx);
   CHECK(ctx->vs && !ctx->vs->failed);
   CHECK(ctx->skipped_no_program == 0);
   if (m5_links_vs) {
      CHECK(!pushes_uvs_index(ctx->vs, VARYING_SLOT_BFC0));
   } else {
      CHECK(pushes_uvs_index(ctx->vs, VARYING_SLOT_COL0));
      CHECK(pushes_uvs_index(ctx->vs, VARYING_SLOT_BFC0));
      CHECK(pushes_uvs_index(ctx->vs, VARYING_SLOT_VAR0));
   }

   /* Case 3: linked VS with explicit flat COL0 (no BFC0) + smooth VAR0.
    * glShadeModel cannot turn an explicit flat colour smooth, so inlining stays
    * valid and must not regress to dynamic UVS index loads. */
   void *vs_col_flat = create_shader(
      pctx, build_vs("vs_col_flat", true, false, false, true, true, false));
   pctx->bind_vs_state(pctx, vs_col_flat);
   pctx->bind_fs_state(pctx, fs_col_flat);
   draw_tri(pctx);
   CHECK(ctx->vs && !ctx->vs->failed);
   CHECK(ctx->skipped_no_program == 0);
   CHECK(!pushes_uvs_index(ctx->vs, VARYING_SLOT_COL0));
   CHECK(!pushes_uvs_index(ctx->vs, VARYING_SLOT_VAR0));

   /* Case 4: modern VS with VAR0 smooth + VAR1 flat (no legacy colour slots).
    * Must remain inlined on every chip. */
   void *vs_modern = create_shader(
      pctx, build_vs("vs_modern", false, false, false, true, true, true));
   pctx->bind_vs_state(pctx, vs_modern);
   pctx->bind_fs_state(pctx, fs_modern);
   draw_tri(pctx);
   CHECK(ctx->vs && !ctx->vs->failed);
   CHECK(ctx->skipped_no_program == 0);
   CHECK(!pushes_uvs_index(ctx->vs, VARYING_SLOT_VAR0));
   CHECK(!pushes_uvs_index(ctx->vs, VARYING_SLOT_VAR1));

   /* Case 5: linked GS writing COL0 (smooth at link time) + VAR0 (smooth).
    * M5 runs GS through CPU swtnl (which builds its passthrough VS from
    * draw-time fs->info.inputs_flat_shaded). On AGX2 (gs.link_uvs == false),
    * gs_copy must use dynamic uvs_index loads; on AGX3B/G18G (gs.link_uvs ==
    * true), gs_copy links against the bound FS. */
   void *gs_col = NULL;
   if (!m5_links_vs) {
      gs_col = create_shader(pctx, build_gs_col0_var0());
      pctx->bind_vs_state(pctx, vs_col_smooth);
      pctx->bind_gs_state(pctx, gs_col);
      pctx->bind_fs_state(pctx, fs_col_smooth);
      draw_tri(pctx);
      CHECK(ctx->gs && ctx->gs->gs_copy && !ctx->gs->gs_copy->failed);
      struct agx_compiled_shader *gs_smooth = ctx->gs->gs_copy;

      pctx->bind_fs_state(pctx, fs_col_flat);
      draw_tri(pctx);
      CHECK(ctx->gs && ctx->gs->gs_copy && !ctx->gs->gs_copy->failed);
      struct agx_compiled_shader *gs_flat = ctx->gs->gs_copy;

      if (gs_links_uvs) {
         CHECK(gs_smooth != gs_flat);
         CHECK(!pushes_uvs_index(gs_flat, VARYING_SLOT_COL0));
      } else {
         CHECK(pushes_uvs_index(gs_flat, VARYING_SLOT_COL0));
         CHECK(pushes_uvs_index(gs_flat, VARYING_SLOT_VAR0));
      }
   }

   pctx->bind_gs_state(pctx, NULL);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   if (gs_col)
      pctx->delete_gs_state(pctx, gs_col);
   pctx->delete_vs_state(pctx, vs_col_smooth);
   pctx->delete_vs_state(pctx, vs_bfc);
   pctx->delete_vs_state(pctx, vs_col_flat);
   pctx->delete_vs_state(pctx, vs_modern);
   pctx->delete_fs_state(pctx, fs_col_smooth);
   pctx->delete_fs_state(pctx, fs_col_flat);
   pctx->delete_fs_state(pctx, fs_twoside_smooth);
   pctx->delete_fs_state(pctx, fs_modern);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pctx->destroy(pctx);
   pipe_resource_reference(&rt, NULL);
   screen->destroy(screen);
   glsl_type_singleton_decref();

   printf("%s: shade model uvs ok\n", chip);
   return 0;
}
