/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify G18G (M6) single-sample private colour compression policy and renders
 * under the no-op DRM shim (ASAHI_SHIM_CHIP=g18g). */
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
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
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
is_compressed(struct pipe_resource *res)
{
   return agx_resource(res)->layout.compressed;
}

static void
flush_and_wait(struct pipe_screen *screen, struct pipe_context *pipe)
{
   struct pipe_fence_handle *fence = NULL;
   pipe->flush(pipe, &fence, 0);
   CHECK(fence);
   CHECK(screen->fence_finish(screen, pipe, fence, OS_TIMEOUT_INFINITE));
   screen->fence_reference(screen, &fence, NULL);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR);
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
   const struct agx_device *dev = agx_device(screen);
   CHECK(agx_chip_is_agx3d(dev->chip));

   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   /* 1x 2D colour formats that compress on G18G. */
   static const enum pipe_format comp_formats[] = {
      PIPE_FORMAT_R8_UNORM,
      PIPE_FORMAT_R8G8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(comp_formats); ++i) {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D, .format = comp_formats[i],
         .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *res = screen->resource_create(screen, &templ);
      CHECK(res && is_compressed(res));

      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = res, .format = res->format},
      };
      pipe->set_framebuffer_state(pipe, &fb);
      union pipe_color_union col = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &col, 1.0, 0);
      flush_and_wait(screen, pipe);
      pipe->set_framebuffer_state(pipe, &(struct pipe_framebuffer_state){0});
      pipe_resource_reference(&res, NULL);
   }

   /* R11G11B10_FLOAT and 2x/4x MSAA colour stay plain on G18G. */
   struct pipe_resource r11_t = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R11G11B10_FLOAT,
      .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *r11 = screen->resource_create(screen, &r11_t);
   CHECK(r11 && !is_compressed(r11));
   pipe_resource_reference(&r11, NULL);

   static const unsigned msaa[] = {2, 4};
   for (unsigned i = 0; i < ARRAY_SIZE(msaa); ++i) {
      struct pipe_resource ms_t = {
         .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
         .nr_samples = msaa[i], .nr_storage_samples = msaa[i],
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *ms = screen->resource_create(screen, &ms_t);
      CHECK(ms && !is_compressed(ms));
      pipe_resource_reference(&ms, NULL);
   }

   /* Mipmapped 2D, 2D array, cubemap, cube array, and single-level 3D compress
    * and submit layered/per-level clears cleanly. */
   struct pipe_resource mip_t = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 128, .height0 = 128, .depth0 = 1, .array_size = 1,
      .last_level = 4,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *mip = screen->resource_create(screen, &mip_t);
   CHECK(mip && is_compressed(mip));
   struct pipe_framebuffer_state mip_fb = {
      .width = 32, .height = 32, .layers = 1, .nr_cbufs = 1,
      .cbufs[0] = {.texture = mip, .format = mip->format, .level = 2},
   };
   pipe->set_framebuffer_state(pipe, &mip_fb);
   union pipe_color_union c = {.f = {0.2f, 0.4f, 0.6f, 1.0f}};
   pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &c, 1.0, 0);
   flush_and_wait(screen, pipe);
   pipe->set_framebuffer_state(pipe, &(struct pipe_framebuffer_state){0});
   pipe_resource_reference(&mip, NULL);

   struct {
      enum pipe_texture_target target;
      unsigned w, h, d, layers;
   } layered[] = {
      {PIPE_TEXTURE_2D_ARRAY, 64, 64, 1, 4},
      {PIPE_TEXTURE_CUBE, 64, 64, 1, 6},
      {PIPE_TEXTURE_CUBE_ARRAY, 64, 64, 1, 18},
      {PIPE_TEXTURE_3D, 64, 64, 4, 1},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(layered); ++i) {
      struct pipe_resource lt = {
         .target = layered[i].target, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = layered[i].w, .height0 = layered[i].h,
         .depth0 = layered[i].d, .array_size = layered[i].layers,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *lr = screen->resource_create(screen, &lt);
      CHECK(lr && is_compressed(lr));
      unsigned nl = layered[i].target == PIPE_TEXTURE_3D ? layered[i].d
                                                         : layered[i].layers;
      struct pipe_framebuffer_state lfb = {
         .width = layered[i].w, .height = layered[i].h,
         .layers = nl, .nr_cbufs = 1,
         .cbufs[0] = {.texture = lr, .format = lr->format,
                      .first_layer = 0, .last_layer = nl - 1},
      };
      pipe->set_framebuffer_state(pipe, &lfb);
      pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &c, 1.0, 0);
      flush_and_wait(screen, pipe);
      pipe->set_framebuffer_state(pipe, &(struct pipe_framebuffer_state){0});
      pipe_resource_reference(&lr, NULL);
   }

   pipe->destroy(pipe);
   screen->destroy(screen);
   printf("g18g: private 1x colour compression ok\n");
   return 0;
}
