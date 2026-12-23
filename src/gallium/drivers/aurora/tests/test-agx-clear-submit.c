/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* One clear can take two ways. A buffer that the batch hasn't used yet is
 * cleared at the start of the render. The other ones are cleared by a draw, and
 * that draw can submit the batch. Under the no-op DRM shim, check for each way
 * to submit it that the renders still have the first kind of clear, with its
 * values. */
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
#include "util/u_math.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

static const char *context = "";

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, context,       \
                 #expr);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define WIDTH  128
#define HEIGHT 64

#define C0 PIPE_CLEAR_COLOR0
#define Z  PIPE_CLEAR_DEPTH
#define S  PIPE_CLEAR_STENCIL

#define CLEAR_DEPTH   0.25
#define CLEAR_STENCIL 0x5a

enum submitted_by {
   NOTHING,
   DRAW_LIMIT,
   PRIMITIVE_LIMIT,
   CONDITION,
   MERGE,
};

static const struct {
   const char *name;
   unsigned renders;
} cases[] = {
   [NOTHING] = {"the batch goes on", 1},
   [DRAW_LIMIT] = {"the draw is the last one that the batch takes", 1},
   [PRIMITIVE_LIMIT] = {"the draw doesn't fit in the render", 2},
   [CONDITION] = {"the clear waits for a query of the batch", 2},
   [MERGE] = {"the draw leaves a batch that has a color, too", 2},
};

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);
static struct drm_asahi_cmd_render renders[8];
static unsigned num_renders;

static int
capture_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   const uint8_t *data = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   struct drm_asahi_cmd_header h;
   for (size_t i = 0; i + sizeof(h) <= submit->cmdbuf_size;
        i += sizeof(h) + h.size) {
      memcpy(&h, data + i, sizeof(h));
      if (h.size > submit->cmdbuf_size - i - sizeof(h))
         break;
      if (h.cmd_type != DRM_ASAHI_CMD_RENDER)
         continue;
      CHECK(num_renders < ARRAY_SIZE(renders));
      struct drm_asahi_cmd_render *r = &renders[num_renders++];
      memset(r, 0, sizeof(*r));
      memcpy(r, data + i + sizeof(h), MIN2(h.size, sizeof(*r)));
   }
   return real_submit(dev, submit, virt);
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "small-triangle");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, id, 1), 1));
   nir_def *pos = nir_vec4(&b, nir_fmul_imm(&b, x, 0.25),
                           nir_fmul_imm(&b, y, 0.25), nir_imm_float(&b, 0.0),
                           nir_imm_float(&b, 1.0));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return pctx->create_vs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = b.shader});
}

static void *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "color");
   nir_store_output(&b, nir_imm_vec4(&b, 0.25, 0.5, 0.75, 1.0),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return pctx->create_fs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = b.shader});
}

static struct pipe_surface
create_surface(struct pipe_screen *screen, enum pipe_format format,
               unsigned bind)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = format,
      .width0 = WIDTH,
      .height0 = HEIGHT,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | bind,
   };
   struct pipe_resource *image = screen->resource_create(screen, &templ);
   CHECK(image);
   agx_resource_set_valid(agx_resource(image), 0);
   if (agx_resource(image)->separate_stencil)
      agx_resource_set_valid(agx_resource(image)->separate_stencil, 0);
   return (struct pipe_surface){.texture = image, .format = format};
}

static bool
test(struct pipe_context *pctx, enum submitted_by by, void *write_depth,
     void *no_depth)
{
   context = cases[by].name;
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_framebuffer_state fb = {
      .width = WIDTH,
      .height = HEIGHT,
      .nr_cbufs = 1,
      .cbufs[0] = create_surface(pctx->screen, PIPE_FORMAT_R8G8B8A8_UNORM,
                                 PIPE_BIND_RENDER_TARGET),
      .zsbuf = create_surface(pctx->screen, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT,
                              PIPE_BIND_DEPTH_STENCIL),
   };
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->bind_depth_stencil_alpha_state(pctx,
                                        by == MERGE ? write_depth : no_depth);
   num_renders = 0;

   struct pipe_query *query = NULL;
   if (by == CONDITION) {
      query = pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
      CHECK(query && pctx->begin_query(pctx, query));
   }

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {
      .count = 3 * (by == PRIMITIVE_LIMIT ? AGX_G17G_RENDER_PRIMS_PLAIN : 1),
   };
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   /* The shim counts no samples. */
   if (query) {
      CHECK(pctx->end_query(pctx, query));
      pctx->render_condition(pctx, query, true, PIPE_RENDER_COND_WAIT);
   }

   /* Draws to the depth buffer alone go on in the batch of the framebuffer that
    * has the color, too. That ends if the color is bound as a texture. */
   unsigned buffers = C0 | Z | S;
   struct pipe_sampler_view *view = NULL;
   if (by == MERGE) {
      struct pipe_framebuffer_state only_depth = fb;
      only_depth.nr_cbufs = 0;
      memset(only_depth.cbufs, 0, sizeof(only_depth.cbufs));
      pctx->set_framebuffer_state(pctx, &only_depth);
      CHECK(ctx->zs_merge);

      const struct pipe_sampler_view templ = {
         .format = fb.cbufs[0].format,
         .target = PIPE_TEXTURE_2D,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
      };
      view = pctx->create_sampler_view(pctx, fb.cbufs[0].texture, &templ);
      CHECK(view);
      pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);
      buffers = Z | S;
   }

   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch && batch->draws == 1 && !batch->native_rejected &&
         !batch->draws_refused && !num_renders);
   const uint64_t seq = batch->seq;

   /* As if it had this many */
   if (by == DRAW_LIMIT)
      batch->draws = 100000;

   /* A draw clears what the batch has used, and only that. */
   CHECK(((batch->draw | batch->load) & buffers) == (by == MERGE ? Z : C0));
   const union pipe_color_union color = {.f = {0.1, 0.2, 0.3, 0.4}};
   pctx->clear(pctx, buffers, ~0u, 0xff, NULL, &color, CLEAR_DEPTH,
               CLEAR_STENCIL);

   /* The case does what it says. */
   const bool goes_on = ctx->batch && ctx->batch->seq == seq;
   CHECK(goes_on == (by == NOTHING));

   /* The new batch may clear everything at its start. Some chips do that in
    * compute, without a render, if there is no draw. */
   if (by == CONDITION)
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
   pctx->flush(pctx, NULL, 0);

   unsigned depth = 0, stencil = 0;
   for (unsigned i = 0; i < num_renders; ++i) {
      const struct drm_asahi_cmd_render *r = &renders[i];
      agx_unpack(NULL, &r->zls_ctrl, ZLS_CONTROL, zls);
      depth += r->depth.base && zls.z_store && !zls.z_load &&
               r->isp_bgobjdepth == fui(CLEAR_DEPTH);
      stencil += r->stencil.base && zls.s_store && !zls.s_load &&
                 (r->isp_bgobjvals & 0xff) == CLEAR_STENCIL;
   }
   const bool ok = num_renders == cases[by].renders && stencil == 1 &&
                   depth == (by == MERGE ? 0 : 1);
   printf("%s: %s: %u renders of %u, depth cleared in %u, stencil in %u\n",
          ok ? "ok" : "FAIL", cases[by].name, num_renders, cases[by].renders,
          depth, stencil);

   pctx->render_condition(pctx, NULL, false, PIPE_RENDER_COND_WAIT);
   pctx->destroy_query(pctx, query);
   if (view) {
      pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
      pipe_sampler_view_reference(&view, NULL);
   }
   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&fb.cbufs[0].texture, NULL);
   pipe_resource_reference(&fb.zsbuf.texture, NULL);
   return ok;
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   const struct pipe_screen_config config = {.options = &cache,
                                             .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_device *dev = agx_device(screen);
   real_submit = dev->ops.submit;
   dev->ops.submit = capture_submit;

   void *vs = create_vs(pctx), *fs = create_fs(pctx);
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *rs = pctx->create_rasterizer_state(
      pctx, &(struct pipe_rasterizer_state){
               .fill_front = PIPE_POLYGON_MODE_FILL,
               .fill_back = PIPE_POLYGON_MODE_FILL,
               .cull_face = PIPE_FACE_NONE,
               .depth_clip_near = true,
               .depth_clip_far = true,
            });
   void *blend = pctx->create_blend_state(
      pctx, &(struct pipe_blend_state){.rt[0].colormask = PIPE_MASK_RGBA});
   void *no_depth = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){0});
   void *write_depth = pctx->create_depth_stencil_alpha_state(
      pctx, &(struct pipe_depth_stencil_alpha_state){
               .depth_enabled = true,
               .depth_writemask = true,
               .depth_func = PIPE_FUNC_LEQUAL,
            });
   CHECK(vs && fs && ve && rs && blend && no_depth && write_depth);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, blend);
   pctx->set_viewport_states(
      pctx, 0, 1, &(struct pipe_viewport_state){
                     .scale = {WIDTH / 2, HEIGHT / 2, 0.5},
                     .translate = {WIDTH / 2, HEIGHT / 2, 0.5},
                  });
   pctx->set_sample_mask(pctx, ~0u);

   bool ok = true;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      /* Only M5 has this limit. */
      if (i == PRIMITIVE_LIMIT && !agx_chip_g17_m5(dev->chip))
         continue;
      ok &= test(pctx, i, write_depth, no_depth);
   }
   context = "";

   dev->ops.submit = real_submit;
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->delete_blend_state(pctx, blend);
   pctx->delete_depth_stencil_alpha_state(pctx, no_depth);
   pctx->delete_depth_stencil_alpha_state(pctx, write_depth);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return ok ? 0 : 1;
}
