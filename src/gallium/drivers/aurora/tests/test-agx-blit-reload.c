/* SPDX-License-Identifier: MIT */

/* Exercise the render blitter under drm-shim. Inspect the writer both at
 * draw time and after u_blitter has restored the caller's framebuffer.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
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

static pipe_draw_func draw;
static enum { NORMAL, STENCIL_LOAD, PRIOR_DRAW, PRIOR_CLEAR, ZS_SELF_BLIT } setup;
static unsigned draw_count;
static struct agx_batch *last_draw_batch;
static unsigned last_draw_clear;
static unsigned last_draw_load;
static unsigned last_draw_count_in_batch;

static void
observe_draw(struct pipe_context *pipe, const struct pipe_draw_info *info,
             unsigned drawid, const struct pipe_draw_indirect_info *indirect,
             const struct pipe_draw_start_count_bias *draws, unsigned num_draws)
{
   if (setup == PRIOR_CLEAR)
      pipe->clear(pipe, PIPE_CLEAR_DEPTH, 0, 0, NULL, NULL, 0.5, 0);
   if (setup == PRIOR_DRAW)
      draw(pipe, info, drawid, indirect, draws, num_draws);

   draw(pipe, info, drawid, indirect, draws, num_draws);
   draw_count++;

   struct agx_batch *batch = agx_context(pipe)->batch;
   CHECK(batch && !batch->native_rejected && !batch->draws_refused);
   last_draw_batch = batch;
   last_draw_clear = batch->clear;
   last_draw_load = batch->load;
   last_draw_count_in_batch = batch->draws;
   if (batch->key.zsbuf.texture) {
      if (setup == ZS_SELF_BLIT)
         CHECK(batch->load == PIPE_CLEAR_DEPTH ||
               batch->load == PIPE_CLEAR_DEPTHSTENCIL);
      else
         CHECK(batch->load == PIPE_CLEAR_DEPTH);
   }

   /* Depth-only Z24S8 normally doesn't access the separate S8 plane at all.
    * Also exercise the case where a stencil load is already requested.
    */
   if (setup == STENCIL_LOAD)
      batch->load |= PIPE_CLEAR_STENCIL;
}

static void
check_blit(struct pipe_context *pipe, const struct pipe_blit_info *info,
           unsigned load)
{
   struct agx_resource *dst = agx_resource(info->dst.resource);
   draw_count = 0;
   pipe->blit(pipe, info);
   CHECK(draw_count >= (unsigned)info->dst.box.depth);

   struct agx_batch *batch = agx_writer_get(agx_context(pipe), dst->bo->handle);
   CHECK(batch && agx_batch_is_active(batch));
   if (info->dst.resource->nr_samples <= 1)
      CHECK(batch->draws == (setup == PRIOR_DRAW ? 2 : 1));
   CHECK(batch->load == load);
   CHECK(batch->clear == (setup == PRIOR_CLEAR ? PIPE_CLEAR_DEPTH : 0));
   if (info->mask & PIPE_MASK_Z) {
      CHECK(batch->resolve == PIPE_CLEAR_DEPTH);
      CHECK(batch->key.zsbuf.first_layer ==
            info->dst.box.z + info->dst.box.depth - 1);
      CHECK(batch->key.zsbuf.last_layer == batch->key.zsbuf.first_layer);
   } else {
      CHECK(batch->resolve & PIPE_CLEAR_COLOR0);
   }

   pipe->flush(pipe, NULL, 0);
   setup = NORMAL;
}

static void
check_format(struct pipe_context *pipe, enum pipe_format format, unsigned level,
             unsigned layers, unsigned samples)
{
   const bool depth = util_format_is_depth_or_stencil(format);
   struct pipe_resource templ = {
      .target = layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .format = format,
      .last_level = level,
      .array_size = layers,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_SAMPLER_VIEW |
              (depth ? PIPE_BIND_DEPTH_STENCIL : PIPE_BIND_RENDER_TARGET),
   };
   struct pipe_screen *screen = pipe->screen;
   struct pipe_resource *dst = screen->resource_create(screen, &templ);
   /* AGX2 normally copies Z32 to Z32 in compute. A packed source forces
    * the same depth-only render path without changing the destination.
    */
   if (format == PIPE_FORMAT_Z32_FLOAT && samples == 1 &&
       agx_chip_command_stream_generation(agx_device(screen)->chip) ==
          AGX_CS_GENERATION_AGX2)
      templ.format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   struct pipe_resource *src = screen->resource_create(screen, &templ);
   CHECK(src && dst);
   agx_resource_set_valid(agx_resource(src), level);
   agx_resource_set_valid(agx_resource(dst), level);

   const struct pipe_box box = {
      .width = 128 >> level,
      .height = 64 >> level,
      .depth = 1,
   };
   const struct pipe_blit_info full = {
      .src = {.resource = src,
              .format = src->format,
              .level = level,
              .box = box},
      .dst = {.resource = dst, .format = format, .level = level, .box = box},
      /* RGB covers RGBX but keeps the AGX2 compute blitter out of the test. */
      .mask = depth ? PIPE_MASK_Z : PIPE_MASK_RGB,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   struct pipe_blit_info blit = full;
   check_blit(pipe, &full, samples > 1 ? PIPE_CLEAR_DEPTH : 0);

   if (samples == 1) {
      /* GL enables conditional rendering on blits even without a query. */
      blit.render_condition_enable = true;
      check_blit(pipe, &blit, 0);

      /* Invert an empty query so the conditional draw actually executes. */
      struct pipe_query *query =
         pipe->create_query(pipe, PIPE_QUERY_OCCLUSION_COUNTER, 0);
      CHECK(query && pipe->begin_query(pipe, query) &&
            pipe->end_query(pipe, query));
      pipe->render_condition(pipe, query, true, PIPE_RENDER_COND_WAIT);
      check_blit(pipe, &blit, depth ? PIPE_CLEAR_DEPTH : PIPE_CLEAR_COLOR0);
      pipe->render_condition(pipe, NULL, false, PIPE_RENDER_COND_WAIT);
      pipe->destroy_query(pipe, query);
      blit = full;
   }

   if (!depth) {
      blit.mask = PIPE_MASK_R;
      check_blit(pipe, &blit, PIPE_CLEAR_COLOR0);
      blit = full;
      blit.alpha_blend = true;
      check_blit(pipe, &blit, PIPE_CLEAR_COLOR0);
   } else if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
      CHECK(agx_resource(dst)->separate_stencil);
      setup = STENCIL_LOAD;
      check_blit(pipe, &full, PIPE_CLEAR_STENCIL);
   } else if (layers > 1) {
      blit.dst.box.z = 1;
      check_blit(pipe, &blit, 0);
      blit = full;
      blit.src.box.depth = blit.dst.box.depth = layers;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
   } else if (samples == 1) {
      blit.dst.box.width--;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      blit = full;
      blit.dst.box.y++;
      blit.dst.box.height--;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      blit = full;
      blit.scissor_enable = true;
      blit.scissor = (struct pipe_scissor_state){0, 0, 32, 16};
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      blit = full;
      blit.num_window_rectangles = 1;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      blit = full;
      blit.sample0_only = true;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      /* Gallium permits negative dimensions on the source only. */
      blit = full;
      blit.src.box.x = box.width;
      blit.src.box.width = -box.width;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      blit = full;
      blit.src.box.y = box.height;
      blit.src.box.height = -box.height;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      /* A malformed negative destination extent must never count as full. */
      blit = full;
      blit.dst.box.width = -box.width;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      blit = full;
      blit.dst.box.height = -box.height;
      check_blit(pipe, &blit, PIPE_CLEAR_DEPTH);
      setup = PRIOR_DRAW;
      check_blit(pipe, &full, PIPE_CLEAR_DEPTH);
      setup = PRIOR_CLEAR;
      check_blit(pipe, &full, PIPE_CLEAR_DEPTH);
   }

   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
}

static void
check_disjoint_blit_merge(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_screen *screen = pipe->screen;
   const struct pipe_resource color_templ = {
      .target = PIPE_TEXTURE_2D,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .format = PIPE_FORMAT_R8G8B8X8_UNORM,
      .last_level = 0,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   const struct pipe_resource depth_templ = {
      .target = PIPE_TEXTURE_2D,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .last_level = 0,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL,
   };

   struct pipe_resource *src = screen->resource_create(screen, &color_templ);
   struct pipe_resource *dst = screen->resource_create(screen, &color_templ);
   struct pipe_resource *zs = screen->resource_create(screen, &depth_templ);
   CHECK(src && dst && zs);
   agx_resource_set_valid(agx_resource(src), 0);
   agx_resource_set_valid(agx_resource(dst), 0);

   struct pipe_framebuffer_state fb = {
      .width = 128,
      .height = 64,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .texture = dst,
         .format = dst->format,
         .level = 0,
         .first_layer = 0,
         .last_layer = 0,
      },
   };
   const union pipe_color_union clear_color = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
   const struct pipe_blit_info left_half = {
      .src = {.resource = src,
              .format = src->format,
              .level = 0,
              .box = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1}},
      .dst = {.resource = dst,
              .format = dst->format,
              .level = 0,
              .box = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1}},
      .mask = PIPE_MASK_RGB,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   const struct pipe_blit_info right_half = {
      .src = {.resource = src,
              .format = src->format,
              .level = 0,
              .box = {.x = 64, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1}},
      .dst = {.resource = dst,
              .format = dst->format,
              .level = 0,
              .box = {.x = 64, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1}},
      .mask = PIPE_MASK_RGB,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };

   /* 1. Clear followed by two disjoint partial blits stays in one render pass
    * without flushing the clear or reloading dst from memory.
    */
   pipe->set_framebuffer_state(pipe, &fb);
   pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0, 0, NULL, &clear_color, 0.0, 0);
   struct agx_batch *b0 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(b0 && agx_batch_is_active(b0));
   CHECK(b0->clear == PIPE_CLEAR_COLOR0 && !(b0->load & ~b0->clear) &&
         b0->draws == 0);

   pipe->blit(pipe, &left_half);
   struct agx_batch *b1 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(b1 == b0 && agx_batch_is_active(b1));
   CHECK(b1->clear == PIPE_CLEAR_COLOR0 && !(b1->load & ~b1->clear) &&
         b1->draws == 1);

   pipe->blit(pipe, &right_half);
   struct agx_batch *b2 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(b2 == b0 && agx_batch_is_active(b2));
   CHECK(b2->clear == PIPE_CLEAR_COLOR0 && !(b2->load & ~b2->clear) &&
         b2->draws == 2);
   pipe->flush(pipe, NULL, 0);

   /* 2. Contrasting case: a true self-blit (src == dst) must flush the prior
    * writer so the sampler sees the cleared pixels, AND flush its own batch
    * immediately after so a subsequent draw or disjoint blit cannot join the
    * same TBDR render pass and overwrite source tiles before destination tiles
    * sample them (cross-tile WAR hazard).
    */
   pipe->set_framebuffer_state(pipe, &fb);
   pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0, 0, NULL, &clear_color, 0.0, 0);
   b0 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(b0 && agx_batch_is_active(b0) && b0->clear == PIPE_CLEAR_COLOR0);

   struct pipe_blit_info self_blit = right_half;
   self_blit.src.resource = dst;
   self_blit.src.box = left_half.src.box;
   last_draw_batch = NULL;
   pipe->blit(pipe, &self_blit);
   CHECK(last_draw_batch && last_draw_clear == 0 &&
         last_draw_load == PIPE_CLEAR_COLOR0 && last_draw_count_in_batch == 1);
   b1 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(!b1 || !agx_batch_is_active(b1));

   /* A following disjoint blit overwriting the self-blit source must start a
    * fresh render pass instead of joining the self-blit batch.
    */
   pipe->blit(pipe, &left_half);
   b2 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(b2 && agx_batch_is_active(b2));
   CHECK(b2->clear == 0 && b2->load == PIPE_CLEAR_COLOR0 && b2->draws == 1);
   pipe->flush(pipe, NULL, 0);

   /* Same boundary before a subsequent clear/draw targeting dst. */
   pipe->set_framebuffer_state(pipe, &fb);
   pipe->blit(pipe, &self_blit);
   b1 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(!b1 || !agx_batch_is_active(b1));

   pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0, 0, NULL, &clear_color, 0.0, 0);
   b2 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(b2 && agx_batch_is_active(b2) && b2->clear == PIPE_CLEAR_COLOR0 &&
         b2->draws == 0);
   pipe->flush(pipe, NULL, 0);

   /* Combined depth+stencil self-blit closes both depth and separate stencil
    * writers immediately.
    */
   struct pipe_resource ds_templ = depth_templ;
   ds_templ.format = PIPE_FORMAT_Z24_UNORM_S8_UINT;
   struct pipe_resource *ds = screen->resource_create(screen, &ds_templ);
   CHECK(ds && agx_resource(ds)->separate_stencil);
   agx_resource_set_valid(agx_resource(ds), 0);
   agx_resource_set_valid(agx_resource(ds)->separate_stencil, 0);
   struct pipe_blit_info ds_self = {
      .src = {.resource = ds,
              .format = ds->format,
              .level = 0,
              .box = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1}},
      .dst = {.resource = ds,
              .format = ds->format,
              .level = 0,
              .box = {.x = 64, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1}},
      .mask = PIPE_MASK_ZS,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   setup = ZS_SELF_BLIT;
   pipe->blit(pipe, &ds_self);
   setup = NORMAL;
   struct agx_batch *dw = agx_writer_get(ctx, agx_resource(ds)->bo->handle);
   struct agx_batch *sw =
      agx_writer_get(ctx, agx_resource(ds)->separate_stencil->bo->handle);
   CHECK(!dw || !agx_batch_is_active(dw));
   CHECK(!sw || !agx_batch_is_active(sw));
   pipe_resource_reference(&ds, NULL);

   /* 3. Contrasting case: a writer batch with a different framebuffer key
    * (color + depth) still flushes cleanly before a color-only blit.
    */
   struct pipe_framebuffer_state fb_zs = fb;
   fb_zs.zsbuf.texture = zs;
   fb_zs.zsbuf.format = zs->format;
   pipe->set_framebuffer_state(pipe, &fb_zs);
   pipe->clear(pipe, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0, 0, NULL,
               &clear_color, 1.0, 0);
   b0 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(b0 && agx_batch_is_active(b0) && b0->key.zsbuf.texture == zs);

   pipe->blit(pipe, &left_half);
   b1 = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
   CHECK(b1 && agx_batch_is_active(b1));
   CHECK(b1->key.zsbuf.texture == NULL && b1->clear == 0 &&
         b1->load == PIPE_CLEAR_COLOR0 && b1->draws == 1);
   pipe->flush(pipe, NULL, 0);

   struct pipe_framebuffer_state empty_fb = {0};
   pipe->set_framebuffer_state(pipe, &empty_fb);
   pipe_resource_reference(&zs, NULL);
   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
}

static int (*submit)(struct agx_device *, struct drm_asahi_submit *,
                     struct agx_submit_virt *);
static struct drm_asahi_cmd_render renders[16];
static unsigned render_count;

static int
capture_submit(struct agx_device *dev, struct drm_asahi_submit *args,
               struct agx_submit_virt *virt)
{
   const uint8_t *data = (const uint8_t *)(uintptr_t)args->cmdbuf;
   for (size_t at = 0;
        at + sizeof(struct drm_asahi_cmd_header) <= args->cmdbuf_size;) {
      const struct drm_asahi_cmd_header *h = (const void *)(data + at);
      if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         CHECK(render_count < ARRAY_SIZE(renders));
         memset(&renders[render_count], 0, sizeof(renders[0]));
         memcpy(&renders[render_count++], h + 1,
                MIN2((size_t)h->size, sizeof(renders[0])));
      }
      at += sizeof(*h) + h->size;
   }
   return submit(dev, args, virt);
}

/* Final end-of-tile programs built so far that resolve instead of storing */
static unsigned
resolve_programs(struct agx_context *ctx)
{
   unsigned count = 0;
   hash_table_foreach(ctx->bg_eot.ht, entry) {
      const struct agx_bg_eot_key *key = entry->key;
      count += key->resolve_mask != 0;
   }
   return count;
}

struct resolve_images {
   struct pipe_resource *seed, *ms, *dst;
   struct pipe_blit_info blit;
};

static struct resolve_images
create_resolve_images(struct pipe_screen *screen, enum pipe_format format)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .format = format,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   const struct pipe_box box = {.width = 128, .height = 64, .depth = 1};
   struct resolve_images img = {
      .seed = screen->resource_create(screen, &templ),
      .dst = screen->resource_create(screen, &templ),
   };
   templ.nr_samples = templ.nr_storage_samples = 4;
   img.ms = screen->resource_create(screen, &templ);
   CHECK(img.seed && img.dst && img.ms);
   agx_resource_set_valid(agx_resource(img.seed), 0);

   img.blit = (struct pipe_blit_info){
      .src = {.resource = img.ms, .format = format, .box = box},
      .dst = {.resource = img.dst, .format = format, .box = box},
      .mask = PIPE_MASK_RGBA,
      .filter = PIPE_TEX_FILTER_NEAREST,
      /* As glBlitFramebuffer() does without a condition */
      .render_condition_enable = true,
   };
   return img;
}

static void
release_resolve_images(struct pipe_context *pipe, struct resolve_images *img)
{
   struct pipe_framebuffer_state empty = {0};
   pipe->set_framebuffer_state(pipe, &empty);
   pipe_resource_reference(&img->seed, NULL);
   pipe_resource_reference(&img->ms, NULL);
   pipe_resource_reference(&img->dst, NULL);
}

/* Draw to the whole multisample image, leaving its batch open */
static struct agx_batch *
draw_multisample(struct pipe_context *pipe, const struct resolve_images *img,
                 bool clear)
{
   const struct pipe_framebuffer_state fb = {
      .width = 128,
      .height = 64,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = img->ms, .format = img->ms->format},
   };
   const union pipe_color_union color = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
   pipe->set_framebuffer_state(pipe, &fb);
   if (clear)
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0, 0, NULL, &color, 0.0, 0);

   struct pipe_blit_info blit = img->blit;
   blit.src.resource = img->seed;
   blit.dst.resource = img->ms;
   pipe->blit(pipe, &blit);

   struct agx_batch *batch =
      agx_writer_get(agx_context(pipe), agx_resource(img->ms)->bo->handle);
   CHECK(batch && agx_batch_is_active(batch) && batch->draws);
   CHECK(batch->key.nr_cbufs == 1 && batch->key.cbufs[0].texture == img->ms);
   CHECK(batch->resolve & PIPE_CLEAR_COLOR0);
   return batch;
}

static void
begin_resolve_with(struct pipe_context *pipe, const struct resolve_images *img,
                   bool clear)
{
   pipe->flush(pipe, NULL, 0);
   render_count = 0;
   struct agx_batch *batch = draw_multisample(pipe, img, clear);
   CHECK(render_count == 0);

   pipe->blit(pipe, &img->blit);

   /* Nothing is decided yet */
   CHECK(agx_context(pipe)->late_resolve.src.resource == img->ms);
   CHECK(agx_batch_is_active(batch) && !batch->key.resolve);
   CHECK(render_count == 0);
}

static void
begin_resolve(struct pipe_context *pipe, const struct resolve_images *img)
{
   begin_resolve_with(pipe, img, true);
}

/* The first render drew the samples: did it store them or resolve them? */
static void
check_stored(void)
{
   CHECK(render_count >= 2 && renders[0].samples == 4);
   CHECK(renders[0].eot.usc == renders[0].partial_eot.usc);
   CHECK(renders[1].samples == 1);
}

static void
check_resolved(void)
{
   CHECK(render_count >= 1 && renders[0].samples == 4);
   CHECK(renders[0].eot.usc != renders[0].partial_eot.usc);
   CHECK(renders[0].flags & DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES);
}

static void
check_not_deferred(struct pipe_context *pipe, const struct resolve_images *img,
                   const struct pipe_blit_info *blit)
{
   draw_multisample(pipe, img, true);
   pipe->blit(pipe, blit);
   CHECK(!agx_context(pipe)->late_resolve.src.resource);
   pipe->flush(pipe, NULL, 0);
}

static void
check_late_resolve(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_screen *screen = pipe->screen;
   struct agx_device *dev = agx_device(screen);
   struct agx_batch *batch;

   if (!agx_chip_is_agx2(dev->chip) && !agx_chip_native_agx3(dev->chip))
      return;

   struct resolve_images img =
      create_resolve_images(screen, PIPE_FORMAT_R8G8B8A8_UNORM);

   if (agx_chip_native_agx3(dev->chip)) {
      /* AGX3 still attaches its resolve at the blit and keeps the samples */
      batch = draw_multisample(pipe, &img, true);
      pipe->blit(pipe, &img.blit);
      CHECK(!ctx->late_resolve.src.resource);
      CHECK(agx_batch_is_active(batch) && batch->key.resolve == img.dst);
      CHECK(batch->g17p_resolve_preserve && !batch->agx2_late_resolve);
      pipe->flush(pipe, NULL, 0);
      release_resolve_images(pipe, &img);
      return;
   }

   submit = dev->ops.submit;
   dev->ops.submit = capture_submit;

   /* No invalidate: the samples are stored and the old blit runs */
   begin_resolve(pipe, &img);
   pipe->flush(pipe, NULL, 0);
   CHECK(render_count == 2);
   check_stored();
   CHECK(resolve_programs(ctx) == 0);

   /* Invalidated: one render that resolves and does not store the samples.
    * Invalidating something else first does not matter. */
   begin_resolve(pipe, &img);
   batch = agx_writer_get(ctx, agx_resource(img.ms)->bo->handle);
   pipe->invalidate_resource(pipe, img.seed);
   CHECK(ctx->late_resolve.src.resource == img.ms);
   agx_resource_set_valid(agx_resource(img.seed), 0);
   pipe->invalidate_resource(pipe, img.ms);
   CHECK(!ctx->late_resolve.src.resource && !ctx->late_resolve.dst.resource);
   CHECK(agx_batch_is_active(batch) && batch->agx2_late_resolve);
   CHECK(batch->key.resolve == img.dst && ctx->batch != batch);
   CHECK(!(batch->resolve & PIPE_CLEAR_COLOR0));
   CHECK(agx_writer_get(ctx, agx_resource(img.dst)->bo->handle) == batch);
   pipe->flush(pipe, NULL, 0);
   CHECK(render_count == 1);
   check_resolved();
   CHECK(resolve_programs(ctx) == 1);

   /* The next pass without a clear must not load the discarded samples. What it
    * does not draw is undefined, so its resolve is not deferred. */
   CHECK(!agx_resource_valid(agx_resource(img.ms), 0));
   batch = draw_multisample(pipe, &img, false);
   CHECK(!(batch->load & PIPE_CLEAR_COLOR0));
   pipe->blit(pipe, &img.blit);
   CHECK(!ctx->late_resolve.src.resource);
   pipe->flush(pipe, NULL, 0);
   CHECK(agx_resource_valid(agx_resource(img.ms), 0));

   /* With contents that are still valid, a draw that replaces all of them
    * without a clear resolves late too. */
   begin_resolve_with(pipe, &img, false);
   pipe->invalidate_resource(pipe, img.ms);
   pipe->flush(pipe, NULL, 0);
   CHECK(render_count == 1);
   check_resolved();

   /* Depth that is invalidated too, in either order, is still stored for a
    * partial render, but the next pass does not load it. */
   struct pipe_resource depth_templ = *img.ms;
   depth_templ.format = PIPE_FORMAT_Z32_FLOAT;
   depth_templ.bind = PIPE_BIND_DEPTH_STENCIL;
   for (unsigned depth_first = 0; depth_first < 2; ++depth_first) {
      struct pipe_resource *depth = screen->resource_create(screen, &depth_templ);
      CHECK(depth);
      const struct pipe_framebuffer_state fb = {
         .width = 128,
         .height = 64,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = img.ms, .format = img.ms->format},
         .zsbuf = {.texture = depth, .format = depth->format},
      };
      const union pipe_color_union color = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
      pipe->flush(pipe, NULL, 0);
      pipe->set_framebuffer_state(pipe, &fb);
      pipe->clear(pipe, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0, 0, NULL,
                  &color, 1.0, 0);
      batch = agx_writer_get(ctx, agx_resource(img.ms)->bo->handle);
      CHECK(batch && agx_batch_is_active(batch));
      /* The blit only waits for a batch with draws, so pretend one. */
      batch->draws = MAX2(batch->draws, 1);
      pipe->blit(pipe, &img.blit);
      CHECK(ctx->late_resolve.src.resource == img.ms);
      pipe->invalidate_resource(pipe, depth_first ? depth : img.ms);
      pipe->invalidate_resource(pipe, depth_first ? img.ms : depth);
      CHECK(agx_batch_is_active(batch) && batch->agx2_late_resolve);
      CHECK(batch->resolve & PIPE_CLEAR_DEPTH);
      CHECK(!agx_resource_valid(agx_resource(depth), 0));
      pipe->flush(pipe, NULL, 0);
      pipe->set_framebuffer_state(pipe, &(struct pipe_framebuffer_state){0});
      pipe_resource_reference(&depth, NULL);
   }

   /* Reading the source: a second resolve of it to another image */
   struct resolve_images other =
      create_resolve_images(screen, PIPE_FORMAT_R8G8B8A8_UNORM);
   struct pipe_blit_info again = img.blit;
   again.dst.resource = other.dst;
   begin_resolve(pipe, &img);
   pipe->blit(pipe, &again);
   pipe->invalidate_resource(pipe, img.ms);
   pipe->flush(pipe, NULL, 0);
   CHECK(render_count == 3);
   check_stored();

   /* Reading the destination, before and after the decision */
   for (unsigned invalidate = 0; invalidate < 2; ++invalidate) {
      struct pipe_transfer *transfer = NULL;
      begin_resolve(pipe, &img);
      if (invalidate)
         pipe->invalidate_resource(pipe, img.ms);
      CHECK(pipe->texture_map(pipe, img.dst, 0, PIPE_MAP_READ,
                              &img.blit.dst.box, &transfer));
      if (invalidate)
         check_resolved();
      else
         check_stored();
      pipe->texture_unmap(pipe, transfer);
   }

   /* Drawing to the source again, before and after the decision */
   for (unsigned invalidate = 0; invalidate < 2; ++invalidate) {
      begin_resolve(pipe, &img);
      if (invalidate)
         pipe->invalidate_resource(pipe, img.ms);
      batch = draw_multisample(pipe, &img, true);
      CHECK(!batch->agx2_late_resolve && !batch->key.resolve);
      pipe->flush(pipe, NULL, 0);
      if (invalidate)
         check_resolved();
      else
         check_stored();
   }

   /* Pausing the queries: the recorded blit must not turn them on again */
   struct pipe_framebuffer_state none = {0};
   begin_resolve(pipe, &img);
   pipe->set_active_query_state(pipe, false);
   CHECK(!ctx->late_resolve.src.resource);
   pipe->set_framebuffer_state(pipe, &none);
   CHECK(!ctx->active_queries);
   pipe->set_active_query_state(pipe, true);
   pipe->flush(pipe, NULL, 0);
   check_stored();

   /* Shapes that must not wait */
   struct pipe_blit_info blit = img.blit;
   blit.src.box.width = blit.dst.box.width = 64;
   check_not_deferred(pipe, &img, &blit);
   blit = img.blit;
   blit.scissor_enable = true;
   blit.scissor = (struct pipe_scissor_state){0, 0, 32, 16};
   check_not_deferred(pipe, &img, &blit);

   struct resolve_images bgra =
      create_resolve_images(screen, PIPE_FORMAT_B8G8R8A8_UNORM);
   check_not_deferred(pipe, &bgra, &bgra.blit);

   /* A resolve still waiting when its images are released */
   begin_resolve(pipe, &other);
   release_resolve_images(pipe, &other);
   pipe->flush(pipe, NULL, 0);
   check_stored();

   dev->ops.submit = submit;
   release_resolve_images(pipe, &bgra);
   release_resolve_images(pipe, &img);
}

static struct drm_asahi_cmd_render msaa_render;
static unsigned msaa_renders;

static int
capture_msaa_render(struct agx_device *dev, struct drm_asahi_submit *args,
                    struct agx_submit_virt *virt)
{
   const uint8_t *data = (const uint8_t *)(uintptr_t)args->cmdbuf;
   for (size_t at = 0;
        at + sizeof(struct drm_asahi_cmd_header) <= args->cmdbuf_size;) {
      const struct drm_asahi_cmd_header *h = (const void *)(data + at);
      if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         struct drm_asahi_cmd_render render = {0};
         memcpy(&render, h + 1, MIN2((size_t)h->size, sizeof(render)));
         if (render.samples == 4) {
            msaa_render = render;
            ++msaa_renders;
         }
      }
      at += sizeof(*h) + h->size;
   }
   return submit(dev, args, virt);
}

/* End-of-tile programs built so far that store the samples and resolve them */
static unsigned
store_and_resolve_programs(struct agx_context *ctx)
{
   unsigned count = 0;
   hash_table_foreach(ctx->bg_eot.ht, entry) {
      const struct agx_bg_eot_key *key = entry->key;
      count += key->op[0] == AGX_EOT_STORE && key->tib.nr_samples == 4 &&
               key->multisample_store && key->store_and_resolve;
   }
   return count;
}

/* A 4x image resolved by glBlitFramebuffer() and then invalidated. The final
 * end-of-tile program writes only the resolved image, but a partial render
 * must also store the samples, because the rest of the render reloads them. It
 * must resolve too: tiles without later geometry may not run the final one.
 */
static void
check_partial_store_after_invalidated_resolve(struct pipe_context *pipe)
{
   struct pipe_screen *screen = pipe->screen;
   struct agx_context *ctx = agx_context(pipe);
   struct agx_device *dev = agx_device(screen);
   if (!agx_chip_native_agx3(dev->chip))
      return;

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *seed = screen->resource_create(screen, &templ);
   struct pipe_resource *dst = screen->resource_create(screen, &templ);
   templ.nr_samples = templ.nr_storage_samples = 4;
   struct pipe_resource *ms = screen->resource_create(screen, &templ);
   CHECK(seed && dst && ms);
   agx_resource_set_valid(agx_resource(seed), 0);

   const struct pipe_box box = {.width = 128, .height = 64, .depth = 1};
   const struct pipe_framebuffer_state fb = {
      .width = 128,
      .height = 64,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = ms, .format = templ.format},
   };
   const union pipe_color_union color = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
   struct pipe_blit_info blit = {
      .src = {.resource = seed, .format = templ.format, .box = box},
      .dst = {.resource = ms, .format = templ.format, .box = box},
      .mask = PIPE_MASK_RGBA,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };

   pipe->flush(pipe, NULL, 0);
   submit = dev->ops.submit;
   dev->ops.submit = capture_msaa_render;

   pipe->set_framebuffer_state(pipe, &fb);
   pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0, 0, NULL, &color, 0.0, 0);
   pipe->blit(pipe, &blit);
   struct agx_batch *batch = agx_writer_get(ctx, agx_resource(ms)->bo->handle);
   CHECK(batch && agx_batch_is_active(batch) && batch->draws);

   blit.src.resource = ms;
   blit.dst.resource = dst;
   pipe->blit(pipe, &blit);
   CHECK(agx_batch_is_active(batch) && batch->key.resolve == dst);
   pipe->invalidate_resource(pipe, ms);
   CHECK(!batch->g17p_resolve_preserve);
   const unsigned both = store_and_resolve_programs(ctx);

   pipe->flush(pipe, NULL, 0);
   CHECK(msaa_renders == 1);
   CHECK(msaa_render.partial_eot.usc != msaa_render.eot.usc);
   CHECK(store_and_resolve_programs(ctx) == both + 1);

   dev->ops.submit = submit;
   struct pipe_framebuffer_state empty = {0};
   pipe->set_framebuffer_state(pipe, &empty);
   pipe_resource_reference(&seed, NULL);
   pipe_resource_reference(&ms, NULL);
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
   struct pipe_screen_config config = {.options = &cache,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);
   draw = pipe->draw_vbo;
   pipe->draw_vbo = observe_draw;

   check_format(pipe, PIPE_FORMAT_Z32_FLOAT, 0, 1, 1);
   check_format(pipe, PIPE_FORMAT_Z32_FLOAT, 1, 1, 1);
   check_format(pipe, PIPE_FORMAT_Z32_FLOAT, 0, 2, 1);
   check_format(pipe, PIPE_FORMAT_Z32_FLOAT, 0, 1, 4);
   check_format(pipe, PIPE_FORMAT_Z24_UNORM_S8_UINT, 0, 1, 1);
   check_format(pipe, PIPE_FORMAT_R8G8B8X8_UNORM, 0, 1, 1);
   check_disjoint_blit_merge(pipe);
   check_partial_store_after_invalidated_resolve(pipe);

   pipe->draw_vbo = draw;
   check_late_resolve(pipe);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
