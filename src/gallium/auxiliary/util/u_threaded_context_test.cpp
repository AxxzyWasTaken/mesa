/* Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Buffer maps of the threaded context when something in them runs out of
 * memory: the map must fail and leave the context usable.
 */

#include <stdlib.h>
#include <string.h>
#include <gtest/gtest.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/os_misc.h"
#include "util/slab.h"
#include "util/u_inlines.h"
#include "util/u_threaded_context.h"
#include "util/u_upload_mgr.h"

/* The linker sends the allocations of Mesa's code here. */
static thread_local bool fail_malloc, fail_calloc;

extern "C" {
void *__real_malloc(size_t size);
void *__real_calloc(size_t n, size_t size);

void *
__wrap_malloc(size_t size)
{
   return fail_malloc ? NULL : __real_malloc(size);
}

void *
__wrap_calloc(size_t n, size_t size)
{
   return fail_calloc ? NULL : __real_calloc(n, size);
}
}

static constexpr unsigned SIZE = 4096;

struct buffer {
   struct threaded_resource b;
   uint8_t data[1]; /* width0 bytes */
};

static bool fail_driver_map, fail_resource_create;
static int live_buffers, live_transfers;

static struct pipe_resource *
resource_create(struct pipe_screen *screen, const struct pipe_resource *templ)
{
   if (fail_resource_create)
      return NULL;

   struct buffer *buf =
      (struct buffer *)calloc(1, sizeof(*buf) + templ->width0);
   struct pipe_resource *res = &buf->b.b;
   *res = *templ;
   res->screen = screen;
   res->next = NULL;
   pipe_reference_init(&res->reference, 1);
   threaded_resource_init(res, false);
   live_buffers++;
   return res;
}

static void
resource_destroy(struct pipe_screen *screen, struct pipe_resource *res)
{
   threaded_resource_deinit(res);
   live_buffers--;
   free(res);
}

static void *
buffer_map(struct pipe_context *pipe, struct pipe_resource *res, unsigned level,
           unsigned usage, const struct pipe_box *box,
           struct pipe_transfer **transfer)
{
   if (fail_driver_map)
      return NULL;

   struct threaded_transfer *t =
      (struct threaded_transfer *)calloc(1, sizeof(*t));
   pipe_resource_reference(&t->b.resource, res);
   t->b.usage = (enum pipe_map_flags)usage;
   t->b.box = *box;
   *transfer = &t->b;
   live_transfers++;
   return usage & PIPE_MAP_CLIENT_POINTER ? PIPE_TRANSFER_CLIENT_POINTER
                                          : ((struct buffer *)res)->data + box->x;
}

static void
buffer_unmap(struct pipe_context *pipe, struct pipe_transfer *transfer)
{
   pipe_resource_reference(&transfer->resource, NULL);
   live_transfers--;
   free(transfer);
}

/* Nothing here looks at the old buffer after it was replaced. */
static void
replace_storage(struct pipe_context *pipe, struct pipe_resource *dst,
                struct pipe_resource *src, unsigned num_rebinds,
                uint64_t rebind_mask, uint32_t delete_buffer_id)
{
}

class threaded_context_map : public ::testing::Test {
protected:
   void SetUp() override
   {
      os_set_option("GALLIUM_THREAD", "true", true);
      fail_malloc = fail_calloc = fail_driver_map = fail_resource_create = false;
      live_buffers = live_transfers = 0;

      /* pipe_screen has const members, so it has no default constructor. */
      screen = (struct pipe_screen *)calloc(1, sizeof(*screen));
      struct pipe_caps *caps = (struct pipe_caps *)&screen->caps;
      caps->prefer_real_buffer_in_constbuf0 = true;
      caps->min_map_buffer_alignment = 64;
      caps->constant_buffer_offset_alignment = 64;
      screen->resource_create = resource_create;
      screen->resource_destroy = resource_destroy;

      driver = (struct pipe_context *)calloc(1, sizeof(*driver));
      driver->screen = screen;
      driver->destroy = [](struct pipe_context *pipe) {
         u_upload_destroy(pipe->stream_uploader);
         free(pipe);
      };
      driver->buffer_map = buffer_map;
      driver->buffer_unmap = buffer_unmap;
      driver->transfer_flush_region = [](struct pipe_context *,
                                         struct pipe_transfer *,
                                         const struct pipe_box *) {};
      driver->resource_copy_region =
         [](struct pipe_context *, struct pipe_resource *dst, unsigned,
            unsigned x, unsigned, unsigned, struct pipe_resource *src, unsigned,
            const struct pipe_box *box) {
            memcpy(((struct buffer *)dst)->data + x,
                   ((struct buffer *)src)->data + box->x, box->width);
         };
      driver->flush = [](struct pipe_context *, struct pipe_fence_handle **,
                         unsigned) {};
      driver->buffer_subdata = [](struct pipe_context *,
                                  struct pipe_resource *dst, unsigned,
                                  unsigned offset, unsigned size,
                                  const void *data) {
         memcpy(((struct buffer *)dst)->data + offset, data, size);
      };
      driver->resource_release = u_default_resource_release;
      driver->stream_uploader = driver->const_uploader =
         u_upload_create_default(driver);

      slab_create_parent(&pool, sizeof(struct threaded_transfer), 4);
      ctx = threaded_context_create(driver, &pool, replace_storage, NULL, NULL);
      ASSERT_NE(ctx, nullptr);
      ASSERT_NE(ctx, driver);

      struct pipe_resource templ = {};
      templ.target = PIPE_BUFFER;
      templ.format = PIPE_FORMAT_R8_UNORM;
      templ.width0 = SIZE;
      templ.height0 = templ.depth0 = templ.array_size = 1;
      res = resource_create(screen, &templ);
   }

   void TearDown() override
   {
      pipe_resource_reference(&res, NULL);
      ctx->destroy(ctx);
      slab_destroy_parent(&pool);
      EXPECT_EQ(live_buffers, 0);
      EXPECT_EQ(live_transfers, 0);
      free(screen);
   }

   void *map(unsigned usage)
   {
      struct pipe_box box;
      u_box_1d(128, 64, &box);
      transfer = NULL;
      return ctx->buffer_map(ctx, res, 0, usage, &box, &transfer);
   }

   /* The same map works as soon as there is memory again. */
   void works(unsigned usage)
   {
      fail_malloc = fail_calloc = fail_driver_map = fail_resource_create = false;
      void *ptr = map(usage);
      ASSERT_NE(ptr, nullptr);
      ASSERT_NE(transfer, nullptr);
      if (usage & PIPE_MAP_CLIENT_POINTER)
         return; /* unmapped by destroying the context */
      if (usage & PIPE_MAP_WRITE)
         memset(ptr, 0x5a, 64);
      ctx->buffer_unmap(ctx, transfer);
      ctx->flush(ctx, NULL, 0);
      threaded_context_unwrap_sync(ctx);
      if (usage & PIPE_MAP_WRITE)
         EXPECT_EQ(((struct buffer *)res)->data[128 + 63], 0x5a);
   }

   /* Make the buffer look used, so that DISCARD_RANGE takes a staging buffer
    * and isn't turned into an unsynchronized map. */
   void staging_only()
   {
      res->flags |= PIPE_RESOURCE_FLAG_DONT_MAP_DIRECTLY;
   }

   struct pipe_screen *screen;
   struct pipe_context *driver, *ctx;
   struct slab_parent_pool pool;
   struct pipe_resource *res;
   struct pipe_transfer *transfer;
};

TEST_F(threaded_context_map, driver_map_fails)
{
   fail_driver_map = true;
   EXPECT_EQ(map(PIPE_MAP_READ), nullptr);
   EXPECT_EQ(map(PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED), nullptr);
   works(PIPE_MAP_READ);
   works(PIPE_MAP_WRITE);
}

TEST_F(threaded_context_map, staging_transfer_fails)
{
   staging_only();
   fail_malloc = true;
   void *ptr = map(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE);
   fail_malloc = false;
   EXPECT_EQ(ptr, nullptr);
   works(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE);
}

TEST_F(threaded_context_map, staging_buffer_fails)
{
   staging_only();
   fail_resource_create = true;
   EXPECT_EQ(map(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE), nullptr);
   works(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE);
}

TEST_F(threaded_context_map, cpu_storage_copy_fails)
{
   struct threaded_resource *tres = threaded_resource(res);
   memset(((struct buffer *)res)->data, 0x33, SIZE);
   util_range_add(res, &tres->valid_buffer_range, 0, SIZE);
   tres->allow_cpu_storage = true;

   /* Without the copy of the data, the buffer itself must be mapped. */
   fail_driver_map = true;
   EXPECT_EQ(map(PIPE_MAP_READ), nullptr);
   EXPECT_EQ(tres->cpu_storage, nullptr);
   fail_driver_map = false;
   void *ptr = map(PIPE_MAP_READ);
   ASSERT_NE(ptr, nullptr);
   EXPECT_EQ(*(uint8_t *)ptr, 0x33);
   ctx->buffer_unmap(ctx, transfer);
   threaded_context_unwrap_sync(ctx);
}

TEST_F(threaded_context_map, cpu_storage_transfer_fails)
{
   struct threaded_resource *tres = threaded_resource(res);
   tres->allow_cpu_storage = true;
   struct pipe_transfer *first;
   ASSERT_NE(map(PIPE_MAP_WRITE), nullptr); /* allocates the storage */
   first = transfer;

   /* Use up the transfers of the pool's page. */
   struct pipe_transfer *more[3];
   for (unsigned i = 0; i < 3; i++) {
      ASSERT_NE(map(PIPE_MAP_WRITE), nullptr);
      more[i] = transfer;
   }
   fail_malloc = true;
   void *ptr = map(PIPE_MAP_WRITE);
   fail_malloc = false;
   EXPECT_EQ(ptr, nullptr);
   EXPECT_NE(tres->cpu_storage, nullptr);

   ctx->buffer_unmap(ctx, first);
   for (unsigned i = 0; i < 3; i++)
      ctx->buffer_unmap(ctx, more[i]);
   threaded_context_unwrap_sync(ctx);
}

TEST_F(threaded_context_map, client_pointer_uploader_fails)
{
   staging_only();
   const unsigned usage =
      PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE | PIPE_MAP_CLIENT_POINTER;
   fail_calloc = true;
   void *ptr = map(usage);
   fail_calloc = false;
   EXPECT_EQ(ptr, nullptr);
   EXPECT_EQ(ctx->clientptr_uploader, nullptr);

   fail_resource_create = true;
   EXPECT_EQ(map(usage), nullptr);
   EXPECT_NE(ctx->clientptr_uploader, nullptr);
}
