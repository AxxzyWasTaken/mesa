/* SPDX-License-Identifier: MIT */

/* Under the no-op DRM shim, check the sampler table of the background program
 * that reloads several colour attachments. Staged multisample texel fetches
 * select sampler one on native AGX3, so a multisample reload needs the texel
 * fetch sampler in entries zero and one. With entry zero alone, the reload
 * returned zeros. This test does not execute GPU work.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/driconf.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_native_descriptor.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define MAX_TARGETS 4

/* Longest run of adjacent texel-fetch samplers the pool holds from `offset`. */
static unsigned
count_adjacent_samplers(struct agx_device *dev, struct agx_pool *pool,
                        size_t offset)
{
   struct agx_gallium_sampler_descriptor txf;
   CHECK(agx_gallium_pack_g17p_txf_sampler(dev->chip, &txf));

   const uint8_t *map = agx_bo_map(pool->transient_bo);
   unsigned run = 0, longest = 0;
   for (size_t o = align(offset, sizeof(txf));
        o + sizeof(txf) <= pool->transient_offset; o += sizeof(txf)) {
      run = memcmp(map + o, &txf, sizeof(txf)) ? 0 : run + 1;
      longest = MAX2(longest, run);
   }
   return longest;
}

static void
check_reload(struct pipe_context *pipe, const enum pipe_format *formats,
             unsigned count, unsigned samples)
{
   struct agx_context *ctx = agx_context(pipe);
   struct agx_device *dev = agx_device(pipe->screen);
   struct pipe_resource *targets[MAX_TARGETS] = {0};
   struct pipe_framebuffer_state fb = {
      .width = 64, .height = 64, .layers = 1, .nr_cbufs = count,
      .samples = samples,
   };
   for (unsigned i = 0; i < count; ++i) {
      const struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D, .format = formats[i],
         .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
         .nr_samples = samples, .nr_storage_samples = samples,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      targets[i] = pipe->screen->resource_create(pipe->screen, &templ);
      CHECK(targets[i]);
      agx_resource_set_valid(agx_resource(targets[i]), 0);
      fb.cbufs[i] = (struct pipe_surface){
         .texture = targets[i], .format = formats[i],
      };
   }
   pipe->set_framebuffer_state(pipe, &fb);

   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch);
   agx_batch_init_state(batch);
   CHECK(batch->tilebuffer_layout.nr_samples == samples);
   CHECK(!agx_tilebuffer_spills(&batch->tilebuffer_layout));
   for (unsigned i = 0; i < count; ++i)
      batch->load |= PIPE_CLEAR_COLOR0 << i;

   for (unsigned partial = 0; partial < 2; ++partial) {
      /* The pool recycles memory, so clear what it hands out next: samplers
       * of an earlier batch must not stand in for a missing one. */
      agx_pool_alloc_aligned(&batch->pool, 64, 64);
      struct agx_bo *bo = batch->pool.transient_bo;
      const size_t offset = batch->pool.transient_offset;
      memset((uint8_t *)agx_bo_map(bo) + offset, 0, bo->size - offset);

      const struct asahi_bg_eot program =
         agx_build_bg_eot(batch, false, partial);
      CHECK(program.usc && !batch->native_rejected);
      CHECK(batch->pool.transient_bo == bo);

      const unsigned samplers =
         count_adjacent_samplers(dev, &batch->pool, offset);
      printf("%u x %s, %u samples, partial=%u: %u samplers\n", count,
             util_format_short_name(formats[0]), samples, partial, samplers);
      CHECK(samplers == (samples > 1 ? 2 : 1));
   }

   const struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->flush(pipe, NULL, 0);
   for (unsigned i = 0; i < count; ++i)
      pipe_resource_reference(&targets[i], NULL);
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
   struct pipe_screen_config config = {.options = &options, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   CHECK(agx_chip_native_agx3(agx_device(screen)->chip));
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   static const enum pipe_format rgba8[MAX_TARGETS] = {
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   static const enum pipe_format rgba16f[] = {
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   static const enum pipe_format mixed[] = {
      PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
   };
   for (unsigned samples = 1; samples <= 4; samples *= 2) {
      check_reload(pipe, rgba8, 1, samples);
      check_reload(pipe, rgba8, 2, samples);
      check_reload(pipe, rgba8, 4, samples);
      check_reload(pipe, rgba16f, 2, samples);
      check_reload(pipe, mixed, 2, samples);
   }

   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   puts("multisample MRT reload checks passed (no GPU execution)");
   return 0;
}
