/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Draw triangles, lines and points into multisampled targets in several
 * states, and check that the driver sends them all. M6 has a list of what it
 * can draw there, which left out many points and lines. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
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

#define SIZE 64

#define ALPHA_BLEND                                                            \
   .rt[0] = {                                                                  \
      .blend_enable = true,                                                    \
      .rgb_func = PIPE_BLEND_ADD,                                              \
      .rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA,                            \
      .rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,                        \
      .alpha_func = PIPE_BLEND_ADD,                                            \
      .alpha_src_factor = PIPE_BLENDFACTOR_ONE,                                \
      .alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,                      \
      .colormask = PIPE_MASK_RGBA,                                             \
   }
#define OPAQUE .rt[0].colormask = PIPE_MASK_RGBA

enum shader {
   ONE_COLOR,
   /* Leaves out every other sample */
   DISCARD_SAMPLES,
   /* Leaves out odd samples by gl_SampleID alone */
   DISCARD_SAMPLE_ID,
   /* Leaves out a sample inside a kept branch */
   DISCARD_SAMPLE_BRANCH,
   /* Reads each sample of the target, as advanced blending does */
   READ_TARGET,
   NUM_SHADERS,
};

static const struct {
   const char *name;
   enum pipe_format color, depth;
   unsigned sample_mask;
   struct pipe_blend_state blend;
   enum shader shader;
} states[] = {
   {"plain", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, ~0, {OPAQUE}},
   {"depth", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_Z32_FLOAT, ~0, {OPAQUE}},
   {"float", PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_NONE, ~0, {OPAQUE}},
   {"blend", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, ~0, {ALPHA_BLEND}},
   {"blend and depth", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_Z32_FLOAT, ~0,
    {ALPHA_BLEND}},
   {"color mask", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, ~0,
    {.rt[0].colormask = PIPE_MASK_R}},
   {"sample mask", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, 1, {OPAQUE}},
   {"alpha to coverage", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, ~0,
    {.alpha_to_coverage = true, OPAQUE}},
   {"discard per sample", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, ~0,
    {OPAQUE}, DISCARD_SAMPLES},
   {"discard by sample id", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, ~0,
    {OPAQUE}, DISCARD_SAMPLE_ID},
   {"discard sample in branch", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, ~0,
    {OPAQUE}, DISCARD_SAMPLE_BRANCH},
   {"advanced blend", PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, ~0,
    {OPAQUE}, READ_TARGET},
};

static const struct {
   const char *name;
   enum mesa_prim mode;
} primitives[] = {
   {"triangles", MESA_PRIM_TRIANGLES},
   {"lines", MESA_PRIM_LINES},
   {"points", MESA_PRIM_POINTS},
};

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "corners");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *pos = nir_vec4(&b, nir_fmul_imm(&b, x, 0.7),
                           nir_fmul_imm(&b, y, 0.6), nir_imm_float(&b, 0.0),
                           nir_imm_float(&b, 1.0));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

static nir_shader *
build_fs(enum shader shader)
{
   static const char *names[] = {"one-color", "discard-samples",
                                 "discard-sample-id",
                                 "discard-sample-branch", "read-target"};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", names[shader]);
   nir_def *color = nir_imm_vec4(&b, 0.25, 0.5, 0.75, 0.5);
   if (shader == DISCARD_SAMPLES) {
      nir_def *x = nir_f2i32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));
      nir_def *sum = nir_iadd(&b, x, nir_load_sample_id(&b));
      nir_demote_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, sum, 1), 0));
   } else if (shader == DISCARD_SAMPLE_ID) {
      nir_def *sid = nir_load_sample_id(&b);
      nir_demote_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, sid, 1), 0));
   } else if (shader == DISCARD_SAMPLE_BRANCH) {
      nir_def *x = nir_f2i32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));
      nir_def *sid = nir_load_sample_id(&b);
      nir_if *nif = nir_push_if(&b, nir_ilt_imm(&b, x, 32));
      nir_demote_if(&b, nir_ieq_imm(&b, sid, 1));
      nir_pop_if(&b, nif);
   } else if (shader == READ_TARGET) {
      nir_def *target =
         nir_load_output(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                         .dest_type = nir_type_float32,
                         .io_semantics = {
                            .location = FRAG_RESULT_DATA0,
                            .num_slots = 1,
                            .fb_fetch_output = true,
                         });
      color = nir_fmul(&b, color, target);
   }
   nir_store_output(&b, color, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   b.shader->info.fs.uses_sample_shading |= shader != ONE_COLOR;
   return b.shader;
}

static struct pipe_surface
create_target(struct pipe_screen *screen, enum pipe_format format,
              unsigned samples)
{
   if (format == PIPE_FORMAT_NONE)
      return (struct pipe_surface){0};

   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = format,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_SAMPLER_VIEW |
              (util_format_is_depth_or_stencil(format)
                  ? PIPE_BIND_DEPTH_STENCIL
                  : PIPE_BIND_RENDER_TARGET),
   };
   struct pipe_resource *image = screen->resource_create(screen, &templ);
   CHECK(image);
   return (struct pipe_surface){.texture = image, .format = format};
}

/* Whether the draw is in the batch, which is not yet submitted */
static bool
draw(struct pipe_context *pctx, void *const *fs, unsigned state,
     enum mesa_prim mode, unsigned samples)
{
   struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .nr_cbufs = 1,
      .cbufs[0] = create_target(pctx->screen, states[state].color, samples),
      .zsbuf = create_target(pctx->screen, states[state].depth, samples),
   };
   const bool depth = states[state].depth != PIPE_FORMAT_NONE;
   void *blend = pctx->create_blend_state(pctx, &states[state].blend);
   void *zsa = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){
               .depth_enabled = depth,
               .depth_writemask = depth,
               .depth_func = PIPE_FUNC_LEQUAL,
            });
   CHECK(blend && zsa);
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->bind_fs_state(pctx, fs[states[state].shader]);
   pctx->bind_blend_state(pctx, blend);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->set_sample_mask(pctx, states[state].sample_mask);

   const union pipe_color_union color = {.f = {0.1, 0.2, 0.3, 0.4}};
   pctx->clear(pctx, PIPE_CLEAR_COLOR0 | (depth ? PIPE_CLEAR_DEPTH : 0), ~0u,
               0xff, NULL, &color, 1.0, 0);
   const struct pipe_draw_info info = {.mode = mode, .instance_count = 1};
   const struct pipe_draw_start_count_bias range = {.count = 6};
   pctx->draw_vbo(pctx, &info, 0, NULL, &range, 1);

   const struct agx_batch *batch = agx_get_batch(agx_context(pctx));
   CHECK(batch);
   const bool drawn =
      batch->draws && !batch->draws_refused && !batch->native_rejected;

   pctx->flush(pctx, NULL, 0);
   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pipe_resource_reference(&fb.cbufs[0].texture, NULL);
   pipe_resource_reference(&fb.zsbuf.texture, NULL);
   return drawn;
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

   void *vs = pctx->create_vs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_vs()});
   void *fs[NUM_SHADERS];
   for (unsigned i = 0; i < NUM_SHADERS; ++i) {
      fs[i] = pctx->create_fs_state(
         pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                           .ir.nir = build_fs(i)});
      CHECK(fs[i]);
   }
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *rs = pctx->create_rasterizer_state(
      pctx, &(struct pipe_rasterizer_state){
               .fill_front = PIPE_POLYGON_MODE_FILL,
               .fill_back = PIPE_POLYGON_MODE_FILL,
               .cull_face = PIPE_FACE_NONE,
               .multisample = true,
               .half_pixel_center = true,
               .depth_clip_near = true,
               .depth_clip_far = true,
               .point_size = 4,
               .line_width = 1,
            });
   CHECK(vs && ve && rs);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_rasterizer_state(pctx, rs);
   pctx->set_viewport_states(pctx, 0, 1,
                             &(struct pipe_viewport_state){
                                .scale = {SIZE / 2, SIZE / 2, 0.5},
                                .translate = {SIZE / 2, SIZE / 2, 0.5},
                             });

   unsigned lost = 0;
   for (unsigned samples = 1; samples <= 4; samples *= 2) {
      for (unsigned s = 0; s < ARRAY_SIZE(states); ++s) {
         for (unsigned p = 0; p < ARRAY_SIZE(primitives); ++p) {
            if (draw(pctx, fs, s, primitives[p].mode, samples))
               continue;
            printf("lost: %ux, %s, %s\n", samples, primitives[p].name,
                   states[s].name);
            ++lost;
         }
      }
   }
   CHECK(lost == 0);

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   for (unsigned i = 0; i < NUM_SHADERS; ++i)
      pctx->delete_fs_state(pctx, fs[i]);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   return 0;
}
