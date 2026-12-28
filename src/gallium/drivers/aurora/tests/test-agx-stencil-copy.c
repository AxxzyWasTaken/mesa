/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* glCopyImageSubData() copies depth and stencil images with a blit that asks
 * for depth and stencil, also if the image only has stencil. Check under the
 * no-op DRM shim that such a copy draws every plane that the image has, that
 * it runs once per sample, and that no render is dropped. This test does not
 * execute GPU work or compare rendered pixels.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "aurora/lib/agx_chip.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/box.h"
#include "util/driconf.h"
#include "util/format/u_format.h"
#include "util/u_framebuffer.h"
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

#define SIZE 64

static pipe_draw_func real_draw;
static struct agx_resource *target, *stencil;
static unsigned depth_draws, stencil_draws, pixel_draws;

static void
observe_draw(struct pipe_context *pipe, const struct pipe_draw_info *info,
             unsigned drawid, const struct pipe_draw_indirect_info *indirect,
             const struct pipe_draw_start_count_bias *draws, unsigned num_draws)
{
   real_draw(pipe, info, drawid, indirect, draws, num_draws);

   struct agx_context *ctx = agx_context(pipe);
   const struct pipe_framebuffer_state *fb = &ctx->framebuffer;
   const struct pipe_depth_stencil_alpha_state *zs = &ctx->zs->base;

   if (fb->zsbuf.texture == &target->base.b) {
      depth_draws += zs->depth_writemask;
      stencil_draws += zs->stencil[0].enabled;
   } else if (fb->nr_cbufs == 1 && fb->cbufs[0].texture == &stencil->base.b) {
      stencil_draws++;
   }

   pixel_draws += util_framebuffer_get_num_samples(fb) > 1 &&
                  !ctx->stage[MESA_SHADER_FRAGMENT]
                      .shader->info.uses_sample_shading;
}

/* Submit everything and tell whether a render was dropped */
static bool
flush_drops(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_screen *screen = pipe->screen;
   struct pipe_fence_handle *fence = NULL;
   bool dropped = false;

   pipe->flush(pipe, &fence, 0);
   CHECK(fence);
   CHECK(screen->fence_finish(screen, pipe, fence, OS_TIMEOUT_INFINITE));
   screen->fence_reference(screen, &fence, NULL);

   /* A batch keeps its flags until its slot is used again */
   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      struct agx_batch *batch = &ctx->batches.slots[i];
      dropped |= batch->native_rejected || batch->draws_refused;
      batch->native_rejected = false;
      batch->draws_refused = 0;
   }
   return dropped;
}

static struct pipe_resource *
create(struct pipe_screen *screen, enum pipe_format format, unsigned samples,
       unsigned layers)
{
   const struct pipe_resource templ = {
      .target = layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
      .format = format,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = layers,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL,
   };
   CHECK(screen->is_format_supported(screen, format, templ.target, samples,
                                     samples, templ.bind));
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res);
   agx_resource_set_valid(agx_resource(res), 0);
   if (agx_resource(res)->separate_stencil)
      agx_resource_set_valid(agx_resource(res)->separate_stencil, 0);
   return res;
}

static void
check_copy(struct pipe_context *pipe, enum pipe_format format,
           unsigned samples, unsigned layers)
{
   const bool m5 = agx_chip_g17_m5(agx_device(pipe->screen)->chip);
   const bool has_depth =
      util_format_has_depth(util_format_description(format));
   struct pipe_resource *src = create(pipe->screen, format, samples, layers);
   struct pipe_resource *dst = create(pipe->screen, format, samples, layers);
   target = agx_resource(dst);
   stencil = target->separate_stencil ? target->separate_stencil : target;

   /* The whole image, then a part of it, one layer at a time as in OpenGL */
   for (unsigned i = 0; i < 2 * layers; ++i) {
      struct pipe_blit_info blit = {
         .src = {.resource = src, .format = format},
         .dst = {.resource = dst, .format = format},
         .mask = PIPE_MASK_ZS,
         .filter = PIPE_TEX_FILTER_NEAREST,
      };
      if (i < layers) {
         u_box_3d(0, 0, i, SIZE, SIZE, 1, &blit.src.box);
         blit.dst.box = blit.src.box;
      } else {
         u_box_3d(3, 5, i - layers, SIZE / 2, SIZE / 4, 1, &blit.src.box);
         u_box_3d(19, 27, i - layers, SIZE / 2, SIZE / 4, 1, &blit.dst.box);
      }

      depth_draws = stencil_draws = pixel_draws = 0;
      pipe->blit(pipe, &blit);
      const bool dropped = flush_drops(pipe);
      CHECK(depth_draws == has_depth);
      CHECK(stencil_draws == 1);
      CHECK(!pixel_draws);

      /* Stencil is drawn as R8_UINT, and M5 cannot store that in a compressed
       * image with several samples. Only the draws are checked for these. An
       * array with several samples is never compressed. */
      if (m5 && samples > 1 && stencil->layout.compressed)
         CHECK(layers == 1);
      else
         CHECK(!dropped);
   }

   /* OpenGL copies an image with one sample like this */
   if (samples == 1) {
      struct pipe_box box;
      u_box_3d(3, 5, layers - 1, SIZE / 2, SIZE / 4, 1, &box);
      pipe->resource_copy_region(pipe, dst, 0, 19, 27, 0, src, 0, &box);
      CHECK(!flush_drops(pipe));
   }

   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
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

   real_draw = pipe->draw_vbo;
   pipe->draw_vbo = observe_draw;

   for (unsigned samples = 1; samples <= 4; samples *= 2) {
      check_copy(pipe, PIPE_FORMAT_S8_UINT, samples, 1);
      check_copy(pipe, PIPE_FORMAT_S8_UINT, samples, 3);
      check_copy(pipe, PIPE_FORMAT_Z24_UNORM_S8_UINT, samples, 1);
      check_copy(pipe, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, samples, 1);
   }

   pipe->destroy(pipe);
   screen->destroy(screen);
   printf("%s: stencil copies are complete\n", getenv("ASAHI_SHIM_CHIP"));
   return 0;
}
