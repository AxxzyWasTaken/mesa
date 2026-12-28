/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* A copy of a multisampled image has to keep every sample. The transfer map
 * of such an image is a resolved one-sample image, so a copy through maps
 * gives all samples of a pixel the same value. Check under the no-op DRM shim
 * that resource_copy_region() and agx_decompress(), which copies with it,
 * never map a multisampled image and render every layer with a fragment shader
 * that runs per sample instead, and that no such render is dropped. This test
 * does not execute GPU work or compare rendered pixels.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static void *(*real_texture_map)(struct pipe_context *, struct pipe_resource *,
                                 unsigned, unsigned, const struct pipe_box *,
                                 struct pipe_transfer **);
static pipe_draw_func real_draw;
static unsigned msaa_maps, msaa_draws, pixel_draws;

static void *
count_map(struct pipe_context *pipe, struct pipe_resource *res, unsigned level,
          unsigned usage, const struct pipe_box *box,
          struct pipe_transfer **transfer)
{
   msaa_maps += res->nr_samples > 1;
   return real_texture_map(pipe, res, level, usage, box, transfer);
}

static void
count_draw(struct pipe_context *pipe, const struct pipe_draw_info *info,
           unsigned drawid, const struct pipe_draw_indirect_info *indirect,
           const struct pipe_draw_start_count_bias *draws, unsigned num_draws)
{
   real_draw(pipe, info, drawid, indirect, draws, num_draws);

   struct agx_context *ctx = agx_context(pipe);
   if (util_framebuffer_get_num_samples(&ctx->framebuffer) > 1) {
      msaa_draws++;
      pixel_draws += !ctx->stage[MESA_SHADER_FRAGMENT]
                         .shader->info.uses_sample_shading;
   }
}

/* Submit everything. A batch keeps its flags until its slot is used again. */
static void
flush_and_check(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_screen *screen = pipe->screen;
   struct pipe_fence_handle *fence = NULL;
   pipe->flush(pipe, &fence, 0);
   CHECK(fence);
   CHECK(screen->fence_finish(screen, pipe, fence, OS_TIMEOUT_INFINITE));
   screen->fence_reference(screen, &fence, NULL);

   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      CHECK(!ctx->batches.slots[i].native_rejected);
      CHECK(!ctx->batches.slots[i].draws_refused);
   }
}

static struct pipe_resource *
create(struct pipe_screen *screen, enum pipe_format format, unsigned samples,
       unsigned layers)
{
   struct pipe_resource templ = {
      .target = layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
      .format = format,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = layers,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_SAMPLER_VIEW |
              (util_format_is_depth_or_stencil(format)
                  ? PIPE_BIND_DEPTH_STENCIL
                  : PIPE_BIND_RENDER_TARGET),
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res);
   return res;
}

static void
set_valid(struct agx_resource *rsrc)
{
   agx_resource_set_valid(rsrc, 0);
   if (rsrc->separate_stencil)
      agx_resource_set_valid(rsrc->separate_stencil, 0);
}

/* M6 only draws to some formats with several samples. Of the depth formats, only
 * Z32F without stencil can be drawn to a layer other than the first one
 * (agx_g18_msaa4_zs_surface). Stencil is drawn as R8_UINT. */
static bool
can_draw(struct pipe_context *pipe, struct pipe_resource *res)
{
   const struct agx_device *dev = agx_device(pipe->screen);
   if (!agx_chip_is_agx3d(dev->chip))
      return true;

   if (res->array_size > 1 && util_format_is_depth_or_stencil(res->format) &&
       res->format != PIPE_FORMAT_Z32_FLOAT &&
       res->format != PIPE_FORMAT_S8_UINT)
      return false;

   return agx_g18_msaa4_storage(dev, agx_resource(res),
                                agx_snorm_copy_format(res->format));
}

static void
check_copy(struct pipe_context *pipe, enum pipe_format format,
           unsigned samples, unsigned layers)
{
   struct pipe_screen *screen = pipe->screen;
   struct pipe_resource *src = create(screen, format, samples, layers);
   struct pipe_resource *dst = create(screen, format, samples, layers);
   if (!can_draw(pipe, dst)) {
      pipe_resource_reference(&src, NULL);
      pipe_resource_reference(&dst, NULL);
      return;
   }
   set_valid(agx_resource(src));
   set_valid(agx_resource(dst));

   /* The whole image, then a part of the last layer. M6 takes one layer per
    * blit. */
   const unsigned depth =
      agx_chip_is_agx3d(agx_device(screen)->chip) ? 1 : layers;
   struct pipe_box box;
   msaa_maps = msaa_draws = pixel_draws = 0;
   for (unsigned z = 0; z < layers; z += depth) {
      u_box_3d(0, 0, z, SIZE, SIZE, depth, &box);
      pipe->resource_copy_region(pipe, dst, 0, 0, 0, z, src, 0, &box);
   }
   flush_and_check(pipe);
   CHECK(!msaa_maps && !pixel_draws && msaa_draws >= layers);

   u_box_3d(3, 5, layers - 1, SIZE / 2, SIZE / 4, 1, &box);
   msaa_draws = 0;
   pipe->resource_copy_region(pipe, dst, 0, 7, 9, layers - 1, src, 0, &box);
   flush_and_check(pipe);
   CHECK(!msaa_maps && !pixel_draws && msaa_draws >= 1);

   if (agx_resource(src)->layout.compressed) {
      msaa_draws = 0;
      agx_decompress(agx_context(pipe), agx_resource(src), "Test");
      flush_and_check(pipe);
      CHECK(!agx_resource(src)->layout.compressed);
      CHECK(!msaa_maps && !pixel_draws && msaa_draws >= layers);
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

   real_texture_map = pipe->texture_map;
   pipe->texture_map = count_map;
   real_draw = pipe->draw_vbo;
   pipe->draw_vbo = count_draw;

   /* SNORM is copied as SINT, and off M1 and M2 stencil is copied as R8_UINT:
    * two views that M5 cannot store in a compressed multisampled image. */
   static const enum pipe_format formats[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R8G8B8A8_UINT,  PIPE_FORMAT_R8_UINT,
      PIPE_FORMAT_R16G16_SINT,    PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_Z16_UNORM,      PIPE_FORMAT_Z32_FLOAT,
      PIPE_FORMAT_A8B8G8R8_SNORM,
      PIPE_FORMAT_R8G8B8A8_SNORM, PIPE_FORMAT_R16G16B16A16_SNORM,
      PIPE_FORMAT_S8_UINT,        PIPE_FORMAT_Z24_UNORM_S8_UINT,
      PIPE_FORMAT_Z32_FLOAT_S8X24_UINT,
   };
   for (unsigned samples = 2; samples <= 4; samples *= 2) {
      for (unsigned i = 0; i < ARRAY_SIZE(formats); ++i) {
         check_copy(pipe, formats[i], samples, 1);
         check_copy(pipe, formats[i], samples, 3);
      }
   }

   pipe->destroy(pipe);
   screen->destroy(screen);
   printf("%s: copies keep every sample\n", getenv("ASAHI_SHIM_CHIP"));
   return 0;
}
