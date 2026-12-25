/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* If the tiler heap runs out, the hardware renders a pass in parts. The first
 * part can skip tiles without geometry, and then the next one doesn't find a
 * clear in memory. Check for which passes the driver asks the kernel to process
 * these tiles after a split. Each pass is recorded without and with the
 * kernel's feature. */
#include <fcntl.h>
#include <stddef.h>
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
#define C1 PIPE_CLEAR_COLOR1
#define Z  PIPE_CLEAR_DEPTH
#define S  PIPE_CLEAR_STENCIL

#define RGBA8 PIPE_FORMAT_R8G8B8A8_UNORM
#define FULL  PIPE_FORMAT_R32G32B32A32_FLOAT
#define Z32   PIPE_FORMAT_Z32_FLOAT
#define S8    PIPE_FORMAT_S8_UINT
#define Z32S8 PIPE_FORMAT_Z32_FLOAT_S8X24_UINT
#define Z24S8 PIPE_FORMAT_Z24_UNORM_S8_UINT

static const struct pass {
   const char *name;
   enum pipe_format color[2], zs;
   unsigned samples, layers; /* 0 for one */
   unsigned cleared;         /* at its start; the rest is in memory before */
   unsigned tested;          /* depth and stencil */
   unsigned invalidated;     /* after the draw */
   bool read;                /* the draw reads the second color */
   bool resolved;            /* the color, before it is invalidated */
   enum {
      YES,
      NO,
      /* Not if a tile without geometry loses a part of the loaded color. */
      WHOLE_COLOR_ONLY,
   } asks;
} passes[] = {
   {"depth, invalidated", {RGBA8}, Z32, .cleared = Z, .tested = Z,
    .invalidated = Z},
   {"depth, stored", {RGBA8}, Z32, .cleared = Z, .tested = Z},
   {"color and depth, depth invalidated", {RGBA8}, Z32, .cleared = C0 | Z,
    .tested = Z, .invalidated = Z},
   {"stencil, invalidated", {RGBA8}, S8, .cleared = S, .tested = S,
    .invalidated = S},
   {"depth and stencil, invalidated", {RGBA8}, Z32S8, .cleared = Z | S,
    .tested = Z | S, .invalidated = Z | S},
   {"depth cleared, stencil loaded, invalidated", {RGBA8}, Z32S8, .cleared = Z,
    .tested = Z | S, .invalidated = Z | S},
   {"color, invalidated", {RGBA8}, .cleared = C0, .invalidated = C0},
   {"color, stored", {RGBA8}, .cleared = C0},
   {"second color, invalidated", {RGBA8, RGBA8}, .cleared = C1,
    .invalidated = C1},
   {"second color, read and invalidated", {RGBA8, RGBA8}, .cleared = C1,
    .invalidated = C1, .read = true},
   {"4x, depth, invalidated", {RGBA8}, Z32, 4, .cleared = Z, .tested = Z,
    .invalidated = Z},
   {"4x, color, only resolved", {RGBA8}, .samples = 4, .cleared = C0,
    .invalidated = C0, .resolved = true},
   {"layers, depth, invalidated", {RGBA8}, Z32, .layers = 3, .cleared = Z,
    .tested = Z, .invalidated = Z},
   {"layers, depth, stored", {RGBA8}, Z32, .layers = 3, .cleared = Z,
    .tested = Z},

   {"no clear", {RGBA8}, Z32S8, .tested = Z | S, .invalidated = Z | S,
    .asks = NO},
   {"no clear, layers", {RGBA8}, Z32, .layers = 3, .tested = Z, .asks = NO},
   {"color, depth not used", {RGBA8}, Z32, .cleared = C0},
   {"color, stencil not used", {RGBA8}, S8, .cleared = C0},
   {"second color, read and invalidated, depth not used", {RGBA8, RGBA8}, Z32,
    .cleared = C1, .invalidated = C1, .read = true},
   {"depth, stencil not used", {RGBA8}, Z32S8, .cleared = Z, .tested = Z,
    .invalidated = Z | S},
   {"wide color loaded, depth", {FULL}, Z32, .cleared = Z, .tested = Z,
    .invalidated = Z},
   {"2x, wide color loaded, depth", {FULL}, Z32, 2, .cleared = Z, .tested = Z,
    .invalidated = Z, .asks = WHOLE_COLOR_ONLY},
   {"4x, wide color loaded, depth", {FULL}, Z32, 4, .cleared = Z, .tested = Z,
    .invalidated = Z, .asks = WHOLE_COLOR_ONLY},
};

static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);
static struct drm_asahi_cmd_render renders[8];
static unsigned num_renders;

/* The simulated kernels don't have the feature, and that of the M3 Pro refuses
 * the flag. So take it out after looking at it. */
static int
capture_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   uint8_t *data = (uint8_t *)(uintptr_t)submit->cmdbuf;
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
      uint8_t *render = data + i + sizeof(h);
      memset(r, 0, sizeof(*r));
      memcpy(r, render, MIN2(h.size, sizeof(*r)));

      const uint32_t flags = r->flags & ~DRM_ASAHI_RENDER_SPLIT_EMPTY_TILES;
      memcpy(render + offsetof(struct drm_asahi_cmd_render, flags), &flags,
             sizeof(flags));
   }
   return real_submit(dev, submit, virt);
}

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "small-triangle");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_u2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *pos = nir_vec4(&b, nir_fmul_imm(&b, x, 0.25),
                           nir_fmul_imm(&b, y, 0.25), nir_imm_float(&b, 0.0),
                           nir_imm_float(&b, 1.0));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   return b.shader;
}

/* Writes the first color. read: from the second one */
static nir_shader *
build_fs(bool read)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, read ? "read" : "one-color");
   nir_def *color = nir_imm_vec4(&b, 0.25, 0.5, 0.75, 1.0);
   if (read) {
      color = nir_load_output(&b, 4, 32, nir_imm_int(&b, 0),
                              .dest_type = nir_type_float32,
                              .io_semantics = {
                                 .location = FRAG_RESULT_DATA1,
                                 .num_slots = 1,
                                 .fb_fetch_output = true,
                                 .fb_fetch_output_coherent = true,
                              });
   }
   nir_store_output(&b, color, nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics = {
                       .location = FRAG_RESULT_DATA0,
                       .num_slots = 1,
                    });
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct pipe_resource *
create_image(struct pipe_screen *screen, enum pipe_format format,
             unsigned samples, unsigned layers)
{
   const struct pipe_resource templ = {
      .target = layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
      .format = format,
      .width0 = WIDTH,
      .height0 = HEIGHT,
      .depth0 = 1,
      .array_size = layers,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_SAMPLER_VIEW |
              (util_format_is_depth_or_stencil(format)
                  ? PIPE_BIND_DEPTH_STENCIL
                  : PIPE_BIND_RENDER_TARGET),
   };
   struct pipe_resource *image = screen->resource_create(screen, &templ);
   CHECK(image);
   agx_resource_set_valid(agx_resource(image), 0);
   if (agx_resource(image)->separate_stencil)
      agx_resource_set_valid(agx_resource(image)->separate_stencil, 0);
   return image;
}

/* The render of the pass, as it goes to the kernel */
static struct drm_asahi_cmd_render
record(struct pipe_context *pctx, const struct pass *p, void *fs)
{
   struct agx_context *ctx = agx_context(pctx);
   const unsigned samples = MAX2(p->samples, 1), layers = MAX2(p->layers, 1);
   struct pipe_framebuffer_state fb = {.width = WIDTH, .height = HEIGHT};
   for (unsigned i = 0; i < ARRAY_SIZE(p->color) && p->color[i]; ++i) {
      fb.cbufs[fb.nr_cbufs++] = (struct pipe_surface){
         .texture = create_image(pctx->screen, p->color[i], samples, layers),
         .format = p->color[i],
         .last_layer = layers - 1,
      };
   }
   if (p->zs) {
      fb.zsbuf = (struct pipe_surface){
         .texture = create_image(pctx->screen, p->zs, samples, layers),
         .format = p->zs,
         .last_layer = layers - 1,
      };
   }
   pctx->set_framebuffer_state(pctx, &fb);

   struct pipe_depth_stencil_alpha_state zsa = {
      .depth_enabled = !!(p->tested & Z),
      .depth_writemask = !!(p->tested & Z),
      .depth_func = PIPE_FUNC_LEQUAL,
   };
   if (p->tested & S) {
      zsa.stencil[0].enabled = true;
      zsa.stencil[0].func = PIPE_FUNC_EQUAL;
      zsa.stencil[0].valuemask = 0xff;
   }
   void *zsa_cso = pctx->create_depth_stencil_alpha_state(pctx, &zsa);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa_cso);
   pctx->bind_fs_state(pctx, fs);

   const union pipe_color_union color = {.f = {0.1, 0.2, 0.3, 0.4}};
   if (p->cleared)
      pctx->clear(pctx, p->cleared, ~0u, 0xff, NULL, &color, 1.0, 0);

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch && batch->draws && !batch->native_rejected &&
         !batch->draws_refused);
   CHECK(batch->clear == p->cleared);
   /* What the draw needs from before the pass is loaded. */
   CHECK((batch->load & p->tested & ~p->cleared) == (p->tested & ~p->cleared));
   CHECK((p->cleared & C0) || (batch->load & C0));

   num_renders = 0;
   struct pipe_resource *resolved = NULL;
   if (p->resolved) {
      resolved = create_image(pctx->screen, p->color[0], 1, 1);
      const struct pipe_box box = {
         .width = WIDTH, .height = HEIGHT, .depth = 1};
      const struct pipe_blit_info blit = {
         .src = {fb.cbufs[0].texture, 0, box, p->color[0]},
         .dst = {resolved, 0, box, p->color[0]},
         .mask = PIPE_MASK_RGBA,
         .filter = PIPE_TEX_FILTER_NEAREST,
      };
      pctx->blit(pctx, &blit);
   }

   if (p->invalidated & (Z | S))
      pctx->invalidate_resource(pctx, fb.zsbuf.texture);
   for (unsigned i = 0; i < fb.nr_cbufs; ++i) {
      if (p->invalidated & (C0 << i))
         pctx->invalidate_resource(pctx, fb.cbufs[i].texture);
   }
   if (!p->resolved)
      CHECK(!(batch->resolve & p->invalidated));

   pctx->flush(pctx, NULL, 0);
   CHECK(num_renders >= 1 && (p->resolved || num_renders == 1));
   const struct drm_asahi_cmd_render render = renders[0];
   CHECK(render.samples == samples && render.layers == layers);

   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa_cso);
   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   for (unsigned i = 0; i < fb.nr_cbufs; ++i)
      pipe_resource_reference(&fb.cbufs[i].texture, NULL);
   pipe_resource_reference(&fb.zsbuf.texture, NULL);
   pipe_resource_reference(&resolved, NULL);
   return render;
}

static bool
asks(const struct agx_device *dev, const struct pass *p)
{
   switch (p->asks) {
   case YES:
      return true;
   case NO:
      return false;
   case WHOLE_COLOR_ONLY:
      return !agx_chip_uncovered_tile_ms_reload_defect(
         dev->chip, dev->params.chip_id, p->samples);
   }
   UNREACHABLE("invalid");
}

/* A blit over all of depth doesn't load it. If the batch then clears stencil, a
 * tile without geometry would store depth that nothing has defined. */
static void
check_blit(struct pipe_context *pctx)
{
   context = "depth from a blit, stencil cleared";
   struct pipe_resource *src = create_image(pctx->screen, Z24S8, 1, 1);
   struct pipe_resource *dst = create_image(pctx->screen, Z24S8, 1, 1);
   pctx->set_framebuffer_state(
      pctx, &(struct pipe_framebuffer_state){
               .width = WIDTH,
               .height = HEIGHT,
               .zsbuf = {.texture = dst, .format = Z24S8},
            });

   const struct pipe_box box = {.width = WIDTH, .height = HEIGHT, .depth = 1};
   const struct pipe_blit_info blit = {
      .src = {src, 0, box, Z24S8},
      .dst = {dst, 0, box, Z24S8},
      .mask = PIPE_MASK_Z,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   pctx->blit(pctx, &blit);
   const union pipe_color_union color = {0};
   pctx->clear(pctx, S, 0, 0xff, NULL, &color, 0.0, 0);

   CHECK(agx_device(pctx->screen)->params.features &
         DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
   const struct agx_batch *batch = agx_get_batch(agx_context(pctx));
   CHECK(batch && batch->draws == 1 && batch->clear == S);
   CHECK((batch->draw & Z) && !(batch->load & Z));

   num_renders = 0;
   pctx->flush(pctx, NULL, 0);
   CHECK(num_renders == 1);
   CHECK(renders[0].depth.base && renders[0].stencil.base);
   CHECK(!(renders[0].flags & DRM_ASAHI_RENDER_SPLIT_EMPTY_TILES));

   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
}

int
main(void)
{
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

   void *vs = pctx->create_vs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_vs()});
   void *fs[2];
   for (unsigned read = 0; read < 2; ++read) {
      fs[read] = pctx->create_fs_state(
         pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                           .ir.nir = build_fs(read)});
   }
   void *ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *rs = pctx->create_rasterizer_state(
      pctx, &(struct pipe_rasterizer_state){
               .fill_front = PIPE_POLYGON_MODE_FILL,
               .fill_back = PIPE_POLYGON_MODE_FILL,
               .cull_face = PIPE_FACE_NONE,
               .multisample = true,
               .depth_clip_near = true,
               .depth_clip_far = true,
            });
   void *blend = pctx->create_blend_state(
      pctx, &(struct pipe_blend_state){.independent_blend_enable = true,
                                       .rt[0].colormask = PIPE_MASK_RGBA});
   CHECK(vs && fs[0] && fs[1] && ve && rs && blend);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, blend);
   pctx->set_viewport_states(
      pctx, 0, 1, &(struct pipe_viewport_state){
                     .scale = {WIDTH / 2, HEIGHT / 2, 0.5},
                     .translate = {WIDTH / 2, HEIGHT / 2, 0.5},
                  });
   pctx->set_sample_mask(pctx, 0xf);

   const uint64_t features =
      dev->params.features & ~DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES;
   unsigned checked = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(passes); ++i) {
      const struct pass *p = &passes[i];
      context = p->name;
      /* M5 clears and draws a layer at a time. */
      if (agx_chip_g17_m5(dev->chip) && p->layers > 1)
         continue;

      dev->params.features = features;
      const struct drm_asahi_cmd_render old = record(pctx, p, fs[p->read]);
      CHECK(!(old.flags & DRM_ASAHI_RENDER_SPLIT_EMPTY_TILES));

      dev->params.features = features | DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES;
      const struct drm_asahi_cmd_render new = record(pctx, p, fs[p->read]);
      const bool split = new.flags & DRM_ASAHI_RENDER_SPLIT_EMPTY_TILES;
      printf("%s: %s\n", p->name,
             split ? "asks for empty tiles after a split" : "doesn't ask");
      CHECK(split == asks(dev, p));

      /* A layer that is empty until then needs both flags. Nothing else about
       * the render changes. */
      uint32_t want = old.flags;
      if (split) {
         want |= DRM_ASAHI_RENDER_SPLIT_EMPTY_TILES;
         if (p->layers > 1)
            want |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;
      }
      CHECK(new.flags == want);
      CHECK(new.zls_ctrl == old.zls_ctrl);
      CHECK(!new.depth.base == !old.depth.base &&
            !new.stencil.base == !old.stencil.base);
      ++checked;
   }
   check_blit(pctx);
   context = "";
   printf("%u passes\n", checked);

   dev->ops.submit = real_submit;
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs[0]);
   pctx->delete_fs_state(pctx, fs[1]);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->delete_blend_state(pctx, blend);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   return 0;
}
