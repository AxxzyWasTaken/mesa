/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Bind textures with contents as render targets through a view of another
 * format, under the no-op DRM shim. A compressed texture that cannot be
 * rendered to through the view has to be decompressed first, and that copy
 * must not start itself again when the blitter restores the framebuffer. No
 * render may be dropped. This test does not execute GPU work or compare
 * rendered pixels.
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

#define SIZE 64

static bool
compressed(struct pipe_resource *res)
{
   return agx_resource(res)->layout.compressed;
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

static void
clear_view(struct pipe_context *pipe, struct pipe_resource *res,
           enum pipe_format view)
{
   const struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
      .samples = res->nr_samples,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = res, .format = view},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   const struct agx_context *ctx = agx_context(pipe);
   CHECK(ctx->framebuffer.cbufs[0].texture == res &&
         ctx->framebuffer.cbufs[0].format == view);

   const union pipe_color_union colour = {.ui = {1, 2, 3, 4}};
   pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &colour, 0, 0);
   flush_and_check(pipe);

   const struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
}

/* Render to the texture in its own format, then through the view. */
static void
check_view(struct pipe_context *pipe, enum pipe_format format,
           enum pipe_format view, unsigned samples, bool decompresses)
{
   struct pipe_screen *screen = pipe->screen;
   const struct agx_device *dev = agx_device(screen);
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = format,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res);

   const bool was_compressed = compressed(res);
   CHECK(was_compressed || !agx_chip_g17_m5(dev->chip) ||
         format == PIPE_FORMAT_A8B8G8R8_SNORM);

   /* M6 only draws to some formats with several samples. */
   if (samples == 1 || !agx_chip_is_agx3d(dev->chip) ||
       (agx_g18_msaa4_storage(dev, agx_resource(res), format) &&
        agx_g18_msaa4_storage(dev, agx_resource(res), view))) {
      clear_view(pipe, res, format);
      CHECK(compressed(res) == was_compressed);
      CHECK(agx_resource_valid(agx_resource(res), 0));

      clear_view(pipe, res, view);
      CHECK(compressed(res) == (was_compressed && !decompresses));
   }

   pipe_resource_reference(&res, NULL);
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

   for (unsigned samples = 1; samples <= 4; samples *= 2) {
      /* Views with other channels never work on a compressed texture. */
      check_view(pipe, PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R32_UINT,
                 samples, true);
      check_view(pipe, PIPE_FORMAT_R32_FLOAT, PIPE_FORMAT_R8G8B8A8_UNORM,
                 samples, true);
      /* Only M1 and M2 compress this one. It has no SINT form to copy it as. */
      check_view(pipe, PIPE_FORMAT_A8B8G8R8_SNORM, PIPE_FORMAT_R32_UINT,
                 samples, true);

      /* Views with the same channels do, except that M5 stores only some of
       * them in a compressed multisampled texture. */
      const bool m5_msaa =
         samples > 1 && agx_chip_g17_m5(agx_device(screen)->chip);
      static const struct {
         enum pipe_format format, view;
         bool stored;
      } views[] = {
         {PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_SRGB, true},
         {PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_FORMAT_B8G8R8A8_UNORM, true},
         {PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_SNORM, true},
         {PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UINT, false},
         {PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_FORMAT_R8G8B8A8_UINT, false},
         {PIPE_FORMAT_R8G8B8A8_SNORM, PIPE_FORMAT_R8G8B8A8_SINT, false},
         {PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_FORMAT_R10G10B10A2_UINT, false},
         {PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R16G16_UNORM, false},
         {PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R16G16_UINT, false},
         {PIPE_FORMAT_R32_FLOAT, PIPE_FORMAT_R32_UINT, true},
         {PIPE_FORMAT_R32_FLOAT, PIPE_FORMAT_R32_SINT, false},
         {PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_UINT, true},
         {PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_SINT, false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(views); ++i) {
         check_view(pipe, views[i].format, views[i].view, samples,
                    m5_msaa && !views[i].stored);
      }
   }

   pipe->destroy(pipe);
   screen->destroy(screen);
   printf("%s: renders through views ok\n", getenv("ASAHI_SHIM_CHIP"));
   return 0;
}
