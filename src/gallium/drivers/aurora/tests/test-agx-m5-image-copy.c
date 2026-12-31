/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* glCopyImageSubData() between two images with one sample per pixel must be
 * drawn by the GPU. A copy with transfer maps waits until the GPU has finished
 * the source. Check under the no-op DRM shim that such a copy maps nothing,
 * that it draws, and that no render is dropped, for every kind of image, level
 * and layer. Check also that the copies that the GPU cannot do still arrive:
 * those from an image that it cannot sample, those to an image that it cannot
 * store, and those inside one buffer.
 * This test does not execute GPU work or compare rendered pixels.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "aurora/lib/agx_chip.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/dma-buf.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/box.h"
#include "util/driconf.h"
#include "util/format/u_format.h"
#include "util/libsync.h"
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

/* The shim has no dma-bufs. A file stands for one, always idle, with a BO that
 * every import of it gets.
 */
static int import_fd = -1;
static uint32_t import_handle;

int
drmIoctl(int fd, unsigned long request, void *arg)
{
   switch (request) {
   case DMA_BUF_IOCTL_EXPORT_SYNC_FILE:
      ((struct dma_buf_export_sync_file *)arg)->fd =
         open("/dev/null", O_RDWR | O_CLOEXEC);
      return 0;
   case SYNC_IOC_FILE_INFO:
      ((struct sync_file_info *)arg)->status = 1;
      return 0;
   case DMA_BUF_IOCTL_IMPORT_SYNC_FILE:
   case DMA_BUF_IOCTL_SYNC:
      return 0;
   case DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD:
      ((struct drm_syncobj_handle *)arg)->fd =
         open("/dev/null", O_RDWR | O_CLOEXEC);
      return 0;
   default:
      break;
   }

   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret;
}

int
drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle)
{
   (void)fd;
   if (prime_fd < 0 || prime_fd != import_fd) {
      errno = ENOENT;
      return -1;
   }

   *handle = import_handle;
   return 0;
}

static __typeof__(((struct pipe_context *)NULL)->texture_map) real_map;
static pipe_draw_func real_draw;
static unsigned maps, draws;

static void *
count_map(struct pipe_context *pipe, struct pipe_resource *res, unsigned level,
          unsigned usage, const struct pipe_box *box,
          struct pipe_transfer **transfer)
{
   maps++;
   return real_map(pipe, res, level, usage, box, transfer);
}

static void
count_draw(struct pipe_context *pipe, const struct pipe_draw_info *info,
           unsigned drawid, const struct pipe_draw_indirect_info *indirect,
           const struct pipe_draw_start_count_bias *draw, unsigned num_draws)
{
   draws++;
   real_draw(pipe, info, drawid, indirect, draw, num_draws);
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
create(struct pipe_screen *screen, struct pipe_resource templ)
{
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res);
   for (unsigned level = 0; level <= templ.last_level; ++level) {
      agx_resource_set_valid(agx_resource(res), level);
      if (agx_resource(res)->separate_stencil)
         agx_resource_set_valid(agx_resource(res)->separate_stencil, level);
   }
   return res;
}

static void
copy_drawn(struct pipe_context *pipe, struct pipe_resource *dst,
           unsigned dst_level, unsigned x, unsigned y, unsigned z,
           struct pipe_resource *src, unsigned src_level,
           const struct pipe_box *box)
{
   maps = draws = 0;
   pipe->resource_copy_region(pipe, dst, dst_level, x, y, z, src, src_level,
                              box);
   const bool dropped = flush_drops(pipe);

   if (maps || draws < box->depth || dropped) {
      fprintf(stderr,
              "%s target %u bind %x level %u to %u at %u,%u,%u: %u maps, "
              "%u draws, dropped %d\n",
              util_format_short_name(dst->format), dst->target, dst->bind,
              src_level, dst_level, x, y, z, maps, draws, dropped);
   }
   CHECK(maps == 0);
   CHECK(draws >= box->depth);
   CHECK(!dropped);
}

static void
check_drawn(struct pipe_context *pipe, struct pipe_resource templ)
{
   const bool zs = util_format_is_depth_or_stencil(templ.format);
   templ.bind |= PIPE_BIND_SAMPLER_VIEW |
                 (zs ? PIPE_BIND_DEPTH_STENCIL : PIPE_BIND_RENDER_TARGET);
   CHECK(pipe->screen->is_format_supported(pipe->screen, templ.format,
                                           templ.target, 0, 0, templ.bind));
   struct pipe_resource *dst = create(pipe->screen, templ);
   templ.bind &= ~PIPE_BIND_LINEAR;
   struct pipe_resource *src = create(pipe->screen, templ);

   for (unsigned level = 0; level <= templ.last_level; ++level) {
      const unsigned w = u_minify(templ.width0, level);
      const unsigned h = u_minify(templ.height0, level);
      const unsigned layers = util_num_layers(src, level);
      struct pipe_box box;

      /* All layers of the level */
      u_box_3d(0, 0, 0, w, h, layers, &box);
      copy_drawn(pipe, dst, level, 0, 0, 0, src, level, &box);

      /* A part of the last layer to the start of the first, and back */
      u_box_3d(w / 2, h / 2, layers - 1, w - w / 2, h - h / 2, 1, &box);
      copy_drawn(pipe, dst, level, 0, 0, 0, src, level, &box);
      u_box_3d(0, 0, 0, w - w / 2, h - h / 2, 1, &box);
      copy_drawn(pipe, dst, level, w / 2, h / 2, layers - 1, src, level, &box);

      /* The whole next level to the end of this one, and back */
      if (level < templ.last_level) {
         const unsigned w1 = u_minify(w, 1), h1 = u_minify(h, 1);
         const unsigned layers1 = util_num_layers(src, level + 1);

         u_box_3d(0, 0, 0, w1, h1, layers1, &box);
         copy_drawn(pipe, dst, level, w - w1, h - h1, layers - layers1, src,
                    level + 1, &box);
         u_box_3d(w - w1, h - h1, layers - layers1, w1, h1, layers1, &box);
         copy_drawn(pipe, dst, level + 1, 0, 0, 0, src, level, &box);
      }
   }

   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
}

static void
fill(struct pipe_context *pipe, struct pipe_resource *res, uint8_t *data,
     unsigned stride, unsigned rows)
{
   struct pipe_box box;
   u_box_2d(0, 0, res->width0, res->height0, &box);
   for (unsigned i = 0; i < stride * rows; ++i)
      data[i] = i * 7 + 1;
   pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, data, stride, 0);
}

static void
check_bytes(struct pipe_context *pipe, struct pipe_resource *res, unsigned x,
            const uint8_t *data, unsigned size, unsigned stride, unsigned rows)
{
   struct pipe_box box;
   struct pipe_transfer *transfer;
   u_box_2d(x, 0, res->width0 - x, res->height0, &box);
   const uint8_t *map =
      real_map(pipe, res, 0, PIPE_MAP_READ, &box, &transfer);
   CHECK(map);
   for (unsigned y = 0; y < rows; ++y)
      CHECK(!memcmp(map + y * transfer->stride, data + y * stride, size));
   pipe->texture_unmap(pipe, transfer);
}

/* Import the dma-buf as a linear image that starts at @offset */
static struct pipe_resource *
import_linear(struct pipe_screen *screen, struct pipe_resource templ,
              unsigned offset)
{
   struct winsys_handle handle = {
      .type = WINSYS_HANDLE_TYPE_FD,
      .handle = import_fd,
      .stride = templ.width0 * 4,
      .offset = offset,
      .modifier = DRM_FORMAT_MOD_LINEAR,
   };
   struct pipe_resource *res = screen->resource_from_handle(
      screen, &templ, &handle, PIPE_HANDLE_USAGE_FRAMEBUFFER_WRITE);
   CHECK(res);
   return res;
}

/* Copy @w x 8 pixels of @src, which holds @data, to @x in @dst with maps */
static void
copy_mapped(struct pipe_context *pipe, struct pipe_resource *dst, unsigned x,
            struct pipe_resource *src, unsigned w, const uint8_t *data)
{
   struct pipe_box box;
   u_box_2d(0, 0, w, 8, &box);
   maps = draws = 0;
   pipe->resource_copy_region(pipe, dst, 0, x, 0, 0, src, 0, &box);
   CHECK(maps == 2 && draws == 0);
   check_bytes(pipe, dst, x, data, w * 4, 8 * 4, 8);
}

static void
check_mapped(struct pipe_context *pipe)
{
   uint8_t data[8 * 4 * 8];
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_DXT1_RGB,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_box box;

   /* The GPU cannot draw a block compressed image */
   struct pipe_resource *src = create(pipe->screen, templ);
   struct pipe_resource *dst = create(pipe->screen, templ);
   fill(pipe, src, data, 4 * 8, 4);
   maps = draws = 0;
   u_box_2d(0, 0, 16, 16, &box);
   pipe->resource_copy_region(pipe, dst, 0, 0, 0, 0, src, 0, &box);
   CHECK(maps == 2 && draws == 0);
   check_bytes(pipe, dst, 0, data, 4 * 8, 4 * 8, 4);
   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);

   if (agx_chip_g17_m5(agx_device(pipe->screen)->chip)) {
      struct drm_asahi_gem_create gem = {.size = AIL_PAGESIZE};
      FILE *file = tmpfile();
      CHECK(file && !ftruncate(fileno(file), gem.size));
      CHECK(!drmIoctl(agx_device(pipe->screen)->fd, DRM_IOCTL_ASAHI_GEM_CREATE,
                      &gem));
      import_fd = fileno(file);
      import_handle = gem.handle;

      templ.width0 = templ.height0 = 8;
      templ.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET;

      /* agx_blit() copies SNORM as integers with maps on M5 */
      templ.format = PIPE_FORMAT_R8G8B8A8_SNORM;
      src = create(pipe->screen, templ);
      dst = create(pipe->screen, templ);
      fill(pipe, src, data, 8 * 4, 8);
      copy_mapped(pipe, dst, 0, src, 8, data);
      pipe_resource_reference(&src, NULL);
      pipe_resource_reference(&dst, NULL);

      /* The M5 does not read an image in the render that stores it */
      templ.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      src = create(pipe->screen, templ);
      fill(pipe, src, data, 8 * 4, 8);
      copy_mapped(pipe, src, 4, src, 4, data);

      /* The same for two images in one buffer */
      struct pipe_resource *other = import_linear(pipe->screen, templ, 0);
      dst = import_linear(pipe->screen, templ, 0);
      CHECK(other != dst && agx_resource(other)->bo == agx_resource(dst)->bo);
      fill(pipe, other, data, 8 * 4, 8);
      copy_mapped(pipe, dst, 4, other, 4, data);
      check_bytes(pipe, other, 4, data, 4 * 4, 8 * 4, 8);
      pipe_resource_reference(&dst, NULL);

      /* The M5 stores a linear image only at a multiple of 16 bytes. It drops
       * a render to another one.
       */
      dst = import_linear(pipe->screen, templ, 8);
      CHECK(!agx_level_renderable(agx_context(pipe), dst, dst->format, 0, 0));
      fill(pipe, src, data, 8 * 4, 8);
      copy_mapped(pipe, dst, 4, src, 4, data);

      /* It samples a linear image only at a multiple of 16 bytes, too */
      CHECK(!agx_level_sampleable(agx_context(pipe), dst, dst->format, 0));
      fill(pipe, dst, data, 8 * 4, 8);
      copy_mapped(pipe, src, 4, dst, 4, data);
      pipe_resource_reference(&dst, NULL);

      /* A level or a layer that the image does not have is not touched */
      dst = create(pipe->screen, templ);
      maps = draws = 0;
      u_box_3d(0, 0, 0, 4, 8, 1, &box);
      pipe->resource_copy_region(pipe, dst, 1, 0, 0, 0, src, 0, &box);
      pipe->resource_copy_region(pipe, dst, 0, 0, 0, 1, src, 0, &box);
      pipe->resource_copy_region(pipe, dst, 0, 0, 0, 0, src, 1, &box);
      box.z = 1;
      pipe->resource_copy_region(pipe, dst, 0, 0, 0, 0, src, 0, &box);
      CHECK(maps == 0 && draws == 0);
      pipe_resource_reference(&dst, NULL);
      pipe_resource_reference(&other, NULL);
      pipe_resource_reference(&src, NULL);
      import_fd = -1;
      fclose(file);
   }
   CHECK(!flush_drops(pipe));
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info = {0}, options = {0};
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   real_map = pipe->texture_map;
   pipe->texture_map = count_map;
   real_draw = pipe->draw_vbo;
   pipe->draw_vbo = count_draw;

   static const enum pipe_format formats[] = {
      PIPE_FORMAT_R8_UNORM,           PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_B8G8R8A8_UNORM,     PIPE_FORMAT_R8G8B8A8_SRGB,
      PIPE_FORMAT_R8G8B8A8_UINT,      PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R11G11B10_FLOAT,    PIPE_FORMAT_R16G16_UNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R32_UINT,           PIPE_FORMAT_R32G32B32A32_FLOAT,
      PIPE_FORMAT_Z16_UNORM,          PIPE_FORMAT_Z32_FLOAT,
      PIPE_FORMAT_Z24_UNORM_S8_UINT,  PIPE_FORMAT_Z32_FLOAT_S8X24_UINT,
      PIPE_FORMAT_S8_UINT,
   };
   static const struct pipe_resource shapes[] = {
      {.target = PIPE_TEXTURE_2D, .width0 = 200, .height0 = 75, .depth0 = 1,
       .array_size = 1, .last_level = 7},
      {.target = PIPE_TEXTURE_2D, .width0 = 8, .height0 = 8, .depth0 = 1,
       .array_size = 1},
      {.target = PIPE_TEXTURE_2D_ARRAY, .width0 = 64, .height0 = 64,
       .depth0 = 1, .array_size = 3, .last_level = 6},
      {.target = PIPE_TEXTURE_CUBE, .width0 = 64, .height0 = 64, .depth0 = 1,
       .array_size = 6, .last_level = 6},
      {.target = PIPE_TEXTURE_3D, .width0 = 64, .height0 = 64, .depth0 = 4,
       .array_size = 1, .last_level = 6},
      {.target = PIPE_TEXTURE_CUBE_ARRAY, .width0 = 64, .height0 = 64,
       .depth0 = 1, .array_size = 12, .last_level = 6},
      {.target = PIPE_TEXTURE_1D, .width0 = 200, .height0 = 1, .depth0 = 1,
       .array_size = 1, .last_level = 7},
      {.target = PIPE_TEXTURE_1D_ARRAY, .width0 = 200, .height0 = 1,
       .depth0 = 1, .array_size = 3, .last_level = 7},
      {.target = PIPE_TEXTURE_RECT, .width0 = 200, .height0 = 75, .depth0 = 1,
       .array_size = 1},
      {.target = PIPE_TEXTURE_2D, .width0 = 200, .height0 = 75, .depth0 = 1,
       .array_size = 1, .bind = PIPE_BIND_LINEAR},
   };

   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      for (unsigned s = 0; s < ARRAY_SIZE(shapes); ++s) {
         struct pipe_resource templ = shapes[s];
         templ.format = formats[f];
         if ((templ.target == PIPE_TEXTURE_3D ||
              templ.bind & PIPE_BIND_LINEAR) &&
             util_format_is_depth_or_stencil(templ.format))
            continue;
         check_drawn(pipe, templ);
      }
   }
   check_mapped(pipe);

   pipe->destroy(pipe);
   screen->destroy(screen);
   const char *chip = getenv("ASAHI_SHIM_CHIP");
   printf("%s: image copies do not wait for the GPU\n",
          chip ? chip : "default chip");
   return 0;
}
