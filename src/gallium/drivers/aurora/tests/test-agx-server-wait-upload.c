/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Context B reads a resource. Context A waits for B's fence on the GPU
 * (glWaitSync) and then writes the resource. If the CPU does that, it must not
 * touch the BO before the fence signals. It must not wait either if nobody
 * else reads the BO.
 *
 * The no-op DRM shim has no fences. Here, a sync file is the read end of an
 * empty pipe, which signals once the driver blocks on it.
 */
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "aurora/lib/agx_chip.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/box.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_threaded_context.h"
#include "util/xmlconfig.h"
#include "agx_fence.h"
#include "agx_public.h"
#include "agx_state.h"

#define SIZE 64

static const char *current = "setup";

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, current,       \
                 #expr);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static struct {
   int fd[2];
   bool pending;
   unsigned cpu_waits;
   const uint8_t *bo;
   uint8_t *before;
   size_t size;
} fence;

static void
signal_fence(void)
{
   CHECK(write(fence.fd[1], "x", 1) == 1);
   fence.pending = false;
}

int
drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   CHECK(handle);
   *sync_file_fd = fence.pending ? fcntl(fence.fd[0], F_DUPFD_CLOEXEC, 0)
                                 : open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(*sync_file_fd >= 0);
   return 0;
}

int __real_poll(struct pollfd *fds, nfds_t nfds, int timeout);
int __wrap_poll(struct pollfd *fds, nfds_t nfds, int timeout);

int
__wrap_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
   if (timeout < 0 && fence.pending) {
      /* B reads until now */
      CHECK(!memcmp(fence.bo, fence.before, fence.size));
      fence.cpu_waits++;
      signal_fence();
   }
   return __real_poll(fds, nfds, timeout);
}

/* The driver's context, with nothing left in the queue of a threaded one */
static struct agx_context *
driver(struct pipe_context *pipe)
{
   return agx_context(threaded_context_unwrap_sync(pipe));
}

static struct pipe_resource *
create(struct pipe_screen *screen, enum pipe_format format, unsigned bind)
{
   const bool buffer = bind & PIPE_BIND_VERTEX_BUFFER;
   const struct pipe_resource templ = {
      .target = buffer ? PIPE_BUFFER : PIPE_TEXTURE_2D,
      .format = format,
      .width0 = buffer ? SIZE * SIZE : SIZE,
      .height0 = buffer ? 1 : SIZE,
      .depth0 = 1,
      .array_size = 1,
      .bind = bind,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res);
   return res;
}

static void
upload(struct pipe_context *pipe, struct pipe_resource *res, bool map,
       bool partial, uint8_t value)
{
   uint8_t data[SIZE * SIZE * 4];
   memset(data, value, sizeof(data));

   if (res->target == PIPE_BUFFER) {
      pipe->buffer_subdata(pipe, res, PIPE_MAP_WRITE, partial ? 256 : 0,
                           partial ? 64 : res->width0, data);
      return;
   }

   struct pipe_box box;
   if (partial)
      u_box_2d(8, 8, 8, 8, &box);
   else
      u_box_2d(0, 0, SIZE, SIZE, &box);

   if (!map) {
      pipe->texture_subdata(pipe, res, 0, PIPE_MAP_WRITE, &box, data,
                            box.width * 4, 0);
      return;
   }

   struct pipe_transfer *transfer = NULL;
   uint8_t *ptr = pipe->texture_map(
      pipe, res, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &box, &transfer);
   CHECK(ptr && transfer);
   for (int y = 0; y < box.height; ++y)
      memcpy(ptr + y * transfer->stride, data, box.width * 4);
   pipe->texture_unmap(pipe, transfer);
}

/* Draw with a texture. A buffer is added to the draw of another texture. */
static void
draw(struct pipe_context *pipe, struct pipe_resource *res,
     struct pipe_resource *other, struct pipe_resource *target)
{
   struct pipe_resource *src = res->target == PIPE_BUFFER ? other : res;
   struct pipe_blit_info blit = {
      .src = {.resource = src, .format = src->format},
      .dst = {.resource = target, .format = target->format},
      .mask = PIPE_MASK_RGB,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   u_box_2d(0, 0, SIZE, SIZE, &blit.src.box);
   u_box_2d(0, 0, SIZE, SIZE, &blit.dst.box);
   pipe->blit(pipe, &blit);

   struct agx_context *ctx = driver(pipe);
   struct agx_batch *batch =
      agx_writer_get(ctx, agx_resource(target)->bo->handle);
   CHECK(batch && agx_batch_is_active(batch));
   if (src != res)
      agx_batch_reads(batch, agx_resource(res));
   CHECK(agx_any_batch_uses_resource(ctx, agx_resource(res)));
}

static void
finish(struct pipe_context *pipe)
{
   pipe->flush(pipe, NULL, 0);
   agx_sync_all(driver(pipe), "test");
}

enum {
   A_READS = 1 << 0,
   A_STILL_READS = 1 << 1,
   B_READS = 1 << 2,
   /* Another process may read the BO */
   SHARED = 1 << 3,
   /* The BO belonged to a resource that B read */
   REUSED = 1 << 4,
   SIGNALLED = 1 << 5,
};

enum outcome {
   /* The CPU writes the BO without a wait */
   DIRECT,
   /* The CPU waits for the fence, then writes the BO */
   WAITS,
   /* The GPU writes the BO after the fence */
   STAGED,
   /* The CPU writes a new BO, and B keeps the old one */
   SHADOWED,
};

struct test {
   struct pipe_screen *screen;
   struct pipe_context *a, *b;
   struct pipe_resource *other, *target_a, *target_b;
};

static void
check(const struct test *t, const char *name, enum pipe_format format,
      unsigned bind, bool map, unsigned flags, enum outcome expected)
{
   struct agx_device *dev = agx_device(t->screen);
   current = name;

   uint32_t reused = 0;
   if (flags & REUSED) {
      agx_bo_cache_evict_all(dev);
      struct pipe_resource *old = create(t->screen, format, bind);
      upload(t->a, old, false, false, 0x33);
      driver(t->a);
      draw(t->b, old, t->other, t->target_b);
      finish(t->b);
      reused = agx_resource(old)->bo->handle;
      pipe_resource_reference(&old, NULL);
   }

   struct pipe_resource *res = create(t->screen, format, bind);
   struct agx_resource *rsrc = agx_resource(res);
   CHECK(!rsrc->layout.compressed);
   CHECK(!reused || rsrc->bo->handle == reused);

   upload(t->a, res, false, false, 0x11);
   driver(t->a);
   struct agx_bo *bo = rsrc->bo;
   agx_bo_reference(bo);

   if (flags & (A_READS | A_STILL_READS))
      draw(t->a, res, t->other, t->target_a);
   if (flags & A_READS)
      finish(t->a);
   if (flags & SHARED)
      bo->flags |= AGX_BO_SHARED;

   draw(t->b, (flags & B_READS) ? res : t->other, t->other, t->target_b);
   struct pipe_fence_handle *f = NULL;
   t->b->flush(t->b, &f, 0);
   CHECK(f && !f->faulted);

   CHECK(pipe(fence.fd) == 0);
   fence.bo = agx_bo_map(bo);
   fence.size = rsrc->layout.size_B;
   fence.before = malloc(fence.size);
   CHECK(fence.bo && fence.before);
   memcpy(fence.before, fence.bo, fence.size);
   fence.cpu_waits = 0;
   fence.pending = true;

   t->a->fence_server_sync(t->a, f, 0);
   struct agx_context *ctx = driver(t->a);
   CHECK(ctx->in_sync_fd >= 0 && fence.pending);
   if (flags & SIGNALLED)
      signal_fence();

   upload(t->a, res, map, true, 0x22);
   driver(t->a);

   const bool changed = memcmp(fence.bo, fence.before, fence.size) != 0;
   if (changed && fence.pending && expected != DIRECT) {
      fprintf(stderr,
              "%s: the CPU wrote the BO before the fence of "
              "glWaitSync signalled\n",
              current);
      exit(1);
   }

   CHECK(fence.cpu_waits == (expected == WAITS));
   CHECK(changed == (expected == DIRECT || expected == WAITS));
   CHECK((rsrc->bo != bo) == (expected == SHADOWED));
   CHECK((agx_writer_get(ctx, bo->handle) != NULL) == (expected == STAGED));
   if (expected == SHADOWED)
      CHECK(memcmp(agx_bo_map(rsrc->bo), fence.before, fence.size));

   /* Later GPU work still has to wait unless the CPU did. */
   if (fence.pending)
      CHECK(ctx->in_sync_fd >= 0);

   if (fence.pending)
      signal_fence();
   finish(t->a);
   finish(t->b);
   if (ctx->in_sync_fd >= 0) {
      close(ctx->in_sync_fd);
      ctx->in_sync_fd = -1;
   }

   close(fence.fd[0]);
   close(fence.fd[1]);
   free(fence.before);
   t->screen->fence_reference(t->screen, &f, NULL);
   bo->flags &= ~AGX_BO_SHARED;
   agx_bo_unreference(dev, bo);
   pipe_resource_reference(&res, NULL);
}

static void
check_texture(const struct test *t, const char *name, enum pipe_format format,
              unsigned bind, bool map)
{
   check(t, name, format, bind, map, B_READS, WAITS);
   check(t, name, format, bind, map, A_READS | B_READS, WAITS);
   check(t, name, format, bind, map, SHARED, WAITS);

   check(t, name, format, bind, map, 0, DIRECT);
   check(t, name, format, bind, map, A_READS, DIRECT);
   check(t, name, format, bind, map, REUSED, DIRECT);
   check(t, name, format, bind, map, B_READS | SIGNALLED, DIRECT);

   check(t, name, format, bind, map, A_STILL_READS | B_READS, SHADOWED);
}

static void
check_buffer(const struct test *t)
{
   struct agx_context *ctx = driver(t->a);
   const bool cpu_copies =
      !(agx_precomp_launchable(ctx, LIBAGX_COPY_UINT4) &&
        agx_precomp_launchable(ctx, LIBAGX_COPY_UCHAR));
   const enum outcome ordered = cpu_copies ? WAITS : STAGED;
   const enum pipe_format format = PIPE_FORMAT_R8_UNORM;
   const unsigned bind = PIPE_BIND_VERTEX_BUFFER;

   check(t, "buffer", format, bind, false, B_READS, ordered);
   check(t, "buffer", format, bind, false, A_READS | B_READS, ordered);

   check(t, "buffer", format, bind, false, 0, DIRECT);
   check(t, "buffer", format, bind, false, A_READS, DIRECT);
   check(t, "buffer", format, bind, false, REUSED, DIRECT);
   check(t, "buffer", format, bind, false, B_READS | SIGNALLED, DIRECT);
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
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   const unsigned context_flags[] = {0, PIPE_CONTEXT_PREFER_THREADED};
   for (unsigned i = 0; i < ARRAY_SIZE(context_flags); ++i) {
      const unsigned rgba = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET;
      struct test t = {
         .screen = screen,
         .a = screen->context_create(screen, NULL, context_flags[i]),
         .b = screen->context_create(screen, NULL, context_flags[i]),
         .other =
            create(screen, PIPE_FORMAT_R9G9B9E5_FLOAT, PIPE_BIND_SAMPLER_VIEW),
         .target_a = create(screen, PIPE_FORMAT_R8G8B8A8_UNORM, rgba),
         .target_b = create(screen, PIPE_FORMAT_R8G8B8A8_UNORM, rgba),
      };
      CHECK(t.a && t.b);
      upload(t.b, t.other, false, false, 0x44);

      for (unsigned map = 0; map < 2; ++map) {
         check_texture(&t, map ? "tiled texture_map" : "tiled texture_subdata",
                       PIPE_FORMAT_R9G9B9E5_FLOAT, PIPE_BIND_SAMPLER_VIEW, map);
         check_texture(&t,
                       map ? "linear texture_map" : "linear texture_subdata",
                       PIPE_FORMAT_R8G8B8A8_UNORM,
                       PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR, map);
      }
      check_buffer(&t);

      current = "teardown";
      pipe_resource_reference(&t.other, NULL);
      pipe_resource_reference(&t.target_a, NULL);
      pipe_resource_reference(&t.target_b, NULL);
      t.a->destroy(t.a);
      t.b->destroy(t.b);
   }

   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
