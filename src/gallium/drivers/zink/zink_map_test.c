/* SPDX-License-Identifier: MIT
 *
 * Mapping a resource when there is no memory left for the staging buffer:
 * the map must fail and give back every reference it took.
 */
#include <stdio.h>
#include <stdlib.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/slab.h"
#include "util/u_transfer_helper.h"
#include "util/u_upload_mgr.h"

#include "zink_bo.h"
#include "zink_context.h"
#include "zink_resource.h"
#include "zink_screen.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static unsigned failed_allocs;
static bool ok = true;

static struct pipe_resource *
no_memory(struct pipe_screen *pscreen, const struct pipe_resource *templ)
{
   failed_allocs++;
   return NULL;
}

static VKAPI_ATTR VkResult VKAPI_CALL
create_buffer(VkDevice dev, const VkBufferCreateInfo *info,
              const VkAllocationCallbacks *alloc, VkBuffer *buffer)
{
   failed_allocs++;
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static void
check_failed_map(struct pipe_context *pctx, const char *name,
                 struct zink_resource *res, unsigned usage)
{
   struct pipe_resource *pres = &res->base.b;
   const bool buffer = pres->target == PIPE_BUFFER;
   struct pipe_box box;
   u_box_2d(buffer ? 256 : 0, 0, 64, 1, &box);

   struct pipe_transfer *transfer = NULL;
   failed_allocs = 0;
   void *ptr = buffer ? pctx->buffer_map(pctx, pres, 0, usage, &box, &transfer)
                      : pctx->texture_map(pctx, pres, 0, usage, &box, &transfer);

   printf("%s: %u failed allocations, map %s, %d references\n", name, failed_allocs,
          ptr ? "worked" : "failed",
          p_atomic_read(&pres->reference.count));
   ok &= failed_allocs > 0 && !ptr && !transfer &&
         p_atomic_read(&pres->reference.count) == 1;
   /* The next map starts without leaked references. */
   p_atomic_set(&pres->reference.count, 1);
}

int
main(void)
{
   setbuf(stdout, NULL);
   struct zink_screen *screen = calloc(1, sizeof(*screen));
   struct zink_context *ctx = calloc(1, sizeof(*ctx));
   CHECK(screen && ctx);
   struct pipe_context *pctx = &ctx->base;

   screen->info.props.limits.minMemoryMapAlignment = 64;
   struct zink_instance_info instance_info = {0};
   screen->instance_info = &instance_info;
   screen->vk.CreateBuffer = create_buffer;
   CHECK(zink_screen_resource_init(&screen->base));
   zink_resource_struct_pools_init(screen);
   screen->base.resource_create = no_memory;
   pctx->screen = &screen->base;
   zink_context_resource_init(pctx);
   slab_create_parent(&screen->transfer_pool, sizeof(struct zink_transfer), 16);
   slab_create_child(&ctx->transfer_pool, &screen->transfer_pool);
   slab_create_child(&ctx->transfer_pool_unsync, &screen->transfer_pool);
   pctx->stream_uploader =
      u_upload_create(pctx, 4096, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_STREAM, 0);
   CHECK(pctx->stream_uploader);

   struct zink_bo bo = {0};
   struct zink_resource_object obj = {
      .bo = &bo,
      .modifier = DRM_FORMAT_MOD_INVALID,
   };
   struct zink_resource res = {.obj = &obj};
   res.base.b.screen = &screen->base;
   res.base.b.target = PIPE_BUFFER;
   res.base.b.format = PIPE_FORMAT_R8_UNORM;
   res.base.b.width0 = 4096;
   res.base.b.height0 = res.base.b.depth0 = res.base.b.array_size = 1;
   pipe_reference_init(&res.base.b.reference, 1);
   util_range_init(&res.valid_buffer_range);

   check_failed_map(pctx, "read", &res, PIPE_MAP_READ);
   const unsigned discard = PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE;
   check_failed_map(pctx, "discard, unsynchronized", &res,
                    discard | PIPE_MAP_UNSYNCHRONIZED);
   check_failed_map(pctx, "discard, uploader", &res,
                    discard | TC_TRANSFER_MAP_NO_INFER_UNSYNCHRONIZED);

   res.base.b.target = PIPE_TEXTURE_2D;
   res.base.b.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   res.base.b.width0 = 64;
   check_failed_map(pctx, "image", &res, PIPE_MAP_WRITE);

   util_range_destroy(&res.valid_buffer_range);
   u_upload_destroy(pctx->stream_uploader);
   slab_destroy_child(&ctx->transfer_pool_unsync);
   slab_destroy_child(&ctx->transfer_pool);
   slab_destroy_parent(&screen->transfer_pool);
   zink_resource_struct_pools_deinit(screen);
   u_transfer_helper_destroy(screen->base.transfer_helper);
   free(ctx);
   free(screen);
   return !ok;
}
