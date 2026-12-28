/* SPDX-License-Identifier: MIT
 *
 * With a separate display device, zink scans out of a buffer the display
 * device allocates and exports as a dma-buf. That buffer stays allocated for
 * as long as any fd to it is open, so zink must close every fd it is given.
 *
 * A pipe stands in for the dma-buf: its read end reports a hangup once every
 * fd to the write end is closed.
 */
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "util/ralloc.h"
#include "util/u_transfer_helper.h"

#include "zink_bo.h"
#include "zink_instance.h"
#include "zink_resource.h"
#include "zink_screen.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define WIDTH 256
#define HEIGHT 64
#define STRIDE (WIDTH * 4)
#define TILED_MOD fourcc_mod_code(APPLE, 1)
#define TILED_STRIDE (WIDTH * 4 + 256)
#define TILED_OFFSET 4096

static struct renderonly_scanout scanout;
static int buffer_watch = -1;
static int imported_fd = -1;
static int gpu_alloc_count = 0;
static uint64_t created_modifier = DRM_FORMAT_MOD_LINEAR;
static bool fail_image, fail_memory, fail_bind;

static struct renderonly_scanout *
create_scanout(struct pipe_resource *rsc, struct renderonly *ro,
               struct winsys_handle *out_handle)
{
   int fds[2];
   CHECK(pipe(fds) == 0);
   buffer_watch = fds[0];

   memset(out_handle, 0, sizeof(*out_handle));
   out_handle->type = WINSYS_HANDLE_TYPE_FD;
   out_handle->handle = fds[1];
   out_handle->stride = STRIDE;

   scanout = (struct renderonly_scanout){.handle = 1, .stride = STRIDE, .refcnt = 1};
   return &scanout;
}

static bool
buffer_is_free(void)
{
   struct pollfd p = {.fd = buffer_watch, .events = POLLIN};
   CHECK(poll(&p, 1, 0) >= 0);
   return p.revents & POLLHUP;
}

static VKAPI_ATTR VkResult VKAPI_CALL
image_format_properties(VkPhysicalDevice pdev, const VkPhysicalDeviceImageFormatInfo2 *info,
                        VkImageFormatProperties2 *props)
{
   props->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = {16384, 16384, 1},
      .maxMipLevels = 1,
      .maxArrayLayers = 1,
      .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxResourceSize = UINT32_MAX,
   };
   VkExternalImageFormatProperties *ext =
      vk_find_struct(props->pNext, EXTERNAL_IMAGE_FORMAT_PROPERTIES);
   if (ext) {
      ext->externalMemoryProperties = (VkExternalMemoryProperties){
         .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                                   VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
         .exportFromImportedHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
         .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
create_image(VkDevice dev, const VkImageCreateInfo *info,
             const VkAllocationCallbacks *alloc, VkImage *image)
{
   if (fail_image)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
      vk_find_struct_const(info->pNext, IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_explicit =
      vk_find_struct_const(info->pNext, IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
   if (mod_list && mod_list->drmFormatModifierCount > 0)
      created_modifier = mod_list->pDrmFormatModifiers[0];
   else if (mod_explicit)
      created_modifier = mod_explicit->drmFormatModifier;
   else
      created_modifier = DRM_FORMAT_MOD_LINEAR;

   *image = (VkImage)(uintptr_t)1;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
destroy_image(VkDevice dev, VkImage image, const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR void VKAPI_CALL
destroy_image_view(VkDevice dev, VkImageView view, const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR VkResult VKAPI_CALL
image_modifier(VkDevice dev, VkImage image, VkImageDrmFormatModifierPropertiesEXT *props)
{
   props->drmFormatModifier = created_modifier;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
image_subresource_layout(VkDevice dev, VkImage image,
                         const VkImageSubresource *subresource,
                         VkSubresourceLayout *layout)
{
   memset(layout, 0, sizeof(*layout));
   if (created_modifier == TILED_MOD) {
      layout->offset = TILED_OFFSET;
      layout->rowPitch = TILED_STRIDE;
      layout->size = TILED_STRIDE * HEIGHT;
   } else {
      layout->offset = 0;
      layout->rowPitch = STRIDE;
      layout->size = STRIDE * HEIGHT;
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL
get_memory_fd(VkDevice dev, const VkMemoryGetFdInfoKHR *info, int *pFd)
{
   int fds[2];
   CHECK(info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
   CHECK(pipe(fds) == 0);
   close(fds[0]);
   *pFd = fds[1];
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
image_memory_requirements(VkDevice dev, VkImage image, VkMemoryRequirements *reqs)
{
   *reqs = (VkMemoryRequirements){
      .size = STRIDE * HEIGHT,
      .alignment = 4096,
      .memoryTypeBits = 1,
   };
}

/* A successful import takes the fd over until the memory is freed. */
static VKAPI_ATTR VkResult VKAPI_CALL
allocate_memory(VkDevice dev, const VkMemoryAllocateInfo *info,
                const VkAllocationCallbacks *alloc, VkDeviceMemory *mem)
{
   if (fail_memory)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const VkImportMemoryFdInfoKHR *import =
      vk_find_struct_const(info->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   if (import) {
      CHECK(import->fd >= 0);
      CHECK(imported_fd == -1);
      imported_fd = import->fd;
      *mem = (VkDeviceMemory)(uintptr_t)1;
      return VK_SUCCESS;
   }

   const VkExportMemoryAllocateInfo *export_info =
      vk_find_struct_const(info->pNext, EXPORT_MEMORY_ALLOCATE_INFO);
   CHECK(export_info &&
         (export_info->handleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT));
   gpu_alloc_count++;
   *mem = (VkDeviceMemory)(uintptr_t)2;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
free_memory(VkDevice dev, VkDeviceMemory mem, const VkAllocationCallbacks *alloc)
{
   if (mem == VK_NULL_HANDLE)
      return;
   if (mem == (VkDeviceMemory)(uintptr_t)1) {
      CHECK(imported_fd >= 0);
      close(imported_fd);
      imported_fd = -1;
   } else {
      CHECK(mem == (VkDeviceMemory)(uintptr_t)2);
      CHECK(gpu_alloc_count > 0);
      gpu_alloc_count--;
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL
bind_image_memory(VkDevice dev, VkImage image, VkDeviceMemory mem, VkDeviceSize offset)
{
   return fail_bind ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}

static unsigned
modifier_planes(struct pipe_screen *pscreen, uint64_t modifier, enum pipe_format format)
{
   return 1;
}

static struct pipe_resource *
create_resource(struct pipe_screen *pscreen, bool with_modifiers)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_B8G8R8A8_UNORM,
      .width0 = WIDTH,
      .height0 = HEIGHT,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SCANOUT | PIPE_BIND_SHARED,
   };
   const uint64_t linear = DRM_FORMAT_MOD_LINEAR;

   return with_modifiers ?
      pscreen->resource_create_with_modifiers(pscreen, &templ, &linear, 1) :
      pscreen->resource_create(pscreen, &templ);
}

static void
check_buffer_released(void)
{
   CHECK(imported_fd == -1);
   CHECK(scanout.refcnt == 0);
   CHECK(buffer_is_free());
   close(buffer_watch);
   buffer_watch = -1;
}

static void
test_destroy(struct pipe_screen *pscreen, bool with_modifiers)
{
   struct pipe_resource *pres = create_resource(pscreen, with_modifiers);
   CHECK(pres);
   CHECK(zink_resource(pres)->ro_scanout == &scanout);
   CHECK(zink_resource(pres)->dmabuf);
   CHECK(imported_fd >= 0);
   CHECK(!buffer_is_free());

   pipe_resource_reference(&pres, NULL);
   check_buffer_released();
}

static void
test_failure(struct pipe_screen *pscreen, bool with_modifiers, bool *fail)
{
   *fail = true;
   CHECK(!create_resource(pscreen, with_modifiers));
   *fail = false;
   check_buffer_released();
}

static void
test_gpu_import(struct pipe_screen *pscreen, struct renderonly *ro)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = WIDTH,
      .height0 = HEIGHT,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SCANOUT,
   };
   const uint64_t tiled = TILED_MOD;

   ro->create_for_resource = renderonly_create_gpu_import_for_resource;

   /* Non-linear modifier list without LINEAR must succeed directly on the GPU
    * without touching KMS dumb buffers.
    */
   struct pipe_resource *pres =
      pscreen->resource_create_with_modifiers(pscreen, &templ, &tiled, 1);
   CHECK(pres);
   CHECK(zink_resource(pres)->ro_scanout == NULL);
   CHECK(zink_resource(pres)->obj->modifier == TILED_MOD);
   CHECK(zink_resource(pres)->obj->exportable_dmabuf);
   CHECK(gpu_alloc_count == 1);

   struct winsys_handle whandle = { .type = WINSYS_HANDLE_TYPE_FD };
   CHECK(pscreen->resource_get_handle(pscreen, NULL, pres, &whandle, 0));
   CHECK((int)whandle.handle >= 0);
   CHECK(whandle.modifier == TILED_MOD);
   CHECK(whandle.stride == TILED_STRIDE);
   CHECK(whandle.offset == TILED_OFFSET);
   CHECK(zink_resource(pres)->ro_scanout == NULL);
   close((int)whandle.handle);

   /* With kms_fd == -1, lazy KMS import fails cleanly without leaking or crashing. */
   memset(&whandle, 0, sizeof(whandle));
   whandle.type = WINSYS_HANDLE_TYPE_KMS;
   CHECK(!pscreen->resource_get_handle(pscreen, NULL, pres, &whandle, 0));
   CHECK(zink_resource(pres)->ro_scanout == NULL);

   /* Once imported into KMS, KMS handle queries preserve exact Vulkan layout
    * metadata (modifier, offset, stride) instead of dumb-buffer defaults.
    */
   scanout = (struct renderonly_scanout){.handle = 42, .stride = 999, .refcnt = 1};
   zink_resource(pres)->ro_scanout = &scanout;

   uint64_t val = 0;
   CHECK(pscreen->resource_get_param(pscreen, NULL, pres, 0, 0, 0,
                                     PIPE_RESOURCE_PARAM_STRIDE, 0, &val));
   CHECK(val == TILED_STRIDE);
   CHECK(pscreen->resource_get_param(pscreen, NULL, pres, 0, 0, 0,
                                     PIPE_RESOURCE_PARAM_OFFSET, 0, &val));
   CHECK(val == TILED_OFFSET);

   memset(&whandle, 0, sizeof(whandle));
   whandle.type = WINSYS_HANDLE_TYPE_KMS;
   CHECK(pscreen->resource_get_handle(pscreen, NULL, pres, &whandle, 0));
   CHECK(whandle.handle == 42);
   CHECK(whandle.modifier == TILED_MOD);
   CHECK(whandle.stride == TILED_STRIDE);
   CHECK(whandle.offset == TILED_OFFSET);

   pipe_resource_reference(&pres, NULL);
   CHECK(scanout.refcnt == 0);
   CHECK(gpu_alloc_count == 0);

   /* Modifier-less scanout (e.g. gbm_bo_create(RGBA_8888, SCANOUT|RENDERING))
    * must also allocate an exportable GPU buffer without dumb buffers.
    */
   pres = pscreen->resource_create(pscreen, &templ);
   CHECK(pres);
   CHECK(zink_resource(pres)->ro_scanout == NULL);
   CHECK(zink_resource(pres)->obj->modifier == DRM_FORMAT_MOD_LINEAR);
   CHECK(zink_resource(pres)->obj->exportable_dmabuf);
   CHECK(gpu_alloc_count == 1);

   memset(&whandle, 0, sizeof(whandle));
   whandle.type = WINSYS_HANDLE_TYPE_FD;
   CHECK(pscreen->resource_get_handle(pscreen, NULL, pres, &whandle, 0));
   CHECK((int)whandle.handle >= 0);
   CHECK(whandle.modifier == DRM_FORMAT_MOD_LINEAR);
   CHECK(whandle.stride == STRIDE);
   CHECK(whandle.offset == 0);
   close((int)whandle.handle);

   pipe_resource_reference(&pres, NULL);
   CHECK(gpu_alloc_count == 0);
}

int
main(void)
{
   static const struct zink_instance_info instance_info;
   struct renderonly ro = {
      .create_for_resource = create_scanout,
      .kms_fd = -1,
      .gpu_fd = -1,
   };
   simple_mtx_init(&ro.bo_map_lock, mtx_plain);
   util_sparse_array_init(&ro.bo_map, sizeof(struct renderonly_scanout), 64);

   struct zink_screen *screen = rzalloc(NULL, struct zink_screen);
   struct pipe_screen *pscreen = &screen->base;
   const enum pipe_format formats[] = {
      PIPE_FORMAT_B8G8R8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   VkFormatFeatureFlags mod_feats = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                    VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                    VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
   VkDrmFormatModifierPropertiesEXT mods[2] = {
      {
         .drmFormatModifier = TILED_MOD,
         .drmFormatModifierPlaneCount = 1,
         .drmFormatModifierTilingFeatures = mod_feats,
      },
      {
         .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
         .drmFormatModifierPlaneCount = 1,
         .drmFormatModifierTilingFeatures = mod_feats,
      },
   };

   screen->ro = &ro;
   screen->drm_fd = -1;
   screen->instance_info = &instance_info;
   screen->resizable_bar = true;
   screen->info.have_EXT_image_drm_format_modifier = true;
   screen->info.have_KHR_external_memory_fd = true;
   screen->info.have_EXT_external_memory_dma_buf = true;
   screen->info.mem_props.memoryTypeCount = 1;
   screen->info.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   screen->info.mem_props.memoryHeapCount = 1;
   screen->info.mem_props.memoryHeaps[0].size = UINT32_MAX;
   screen->heap_count[ZINK_HEAP_DEVICE_LOCAL] = 1;
   for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
      screen->format_props_init[formats[i]] = true;
      screen->format_props[formats[i]].linearTilingFeatures = mod_feats;
      screen->format_props[formats[i]].optimalTilingFeatures = mod_feats;
      screen->modifier_props[formats[i]].drmFormatModifierCount = ARRAY_SIZE(mods);
      screen->modifier_props[formats[i]].pDrmFormatModifierProperties = mods;
   }

   screen->vk.GetPhysicalDeviceImageFormatProperties2 = image_format_properties;
   screen->vk.CreateImage = create_image;
   screen->vk.DestroyImage = destroy_image;
   screen->vk.DestroyImageView = destroy_image_view;
   screen->vk.GetImageDrmFormatModifierPropertiesEXT = image_modifier;
   screen->vk.GetImageSubresourceLayout = image_subresource_layout;
   screen->vk.GetMemoryFdKHR = get_memory_fd;
   screen->vk.GetImageMemoryRequirements = image_memory_requirements;
   screen->vk.AllocateMemory = allocate_memory;
   screen->vk.FreeMemory = free_memory;
   screen->vk.BindImageMemory = bind_image_memory;

   zink_resource_struct_pools_init(screen);
   CHECK(zink_bo_init(screen));
   CHECK(zink_screen_resource_init(pscreen));
   pscreen->get_dmabuf_modifier_planes = modifier_planes;

   for (unsigned i = 0; i < 2; i++) {
      test_destroy(pscreen, i);
      test_failure(pscreen, i, &fail_image);
      test_failure(pscreen, i, &fail_memory);
      test_failure(pscreen, i, &fail_bind);
   }

   test_gpu_import(pscreen, &ro);

   u_transfer_helper_destroy(pscreen->transfer_helper);
   zink_bo_deinit(screen);
   zink_resource_struct_pools_deinit(screen);
   util_sparse_array_finish(&ro.bo_map);
   simple_mtx_destroy(&ro.bo_map_lock);
   ralloc_free(screen);
   return 0;
}
