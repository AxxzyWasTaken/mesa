/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The store descriptors of 2D array views of linear images (run under the
 * no-op DRM shim, one run per chip).
 *
 * A VK_IMAGE_TILING_LINEAR image has one layer, but its view may be an array.
 * Shaders store to that as to an array, and so they do to any render target
 * that spills from the tilebuffer. Both need a descriptor of a linear array.
 */
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define SIZE 64

static const char *context = "setup";

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static VkImageView
create_view(VkImage image, VkFormat format, VkImageViewType type)
{
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = type,
      .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(PROC(CreateImageView)(device, &info, NULL, &view) == VK_SUCCESS);
   return view;
}

static void
check(VkFormat format, VkImageTiling tiling)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = tiling,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage image;
   CHECK(PROC(CreateImage)(device, &info, NULL, &image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, image, memory, 0) == VK_SUCCESS);

   VkImageView flat = create_view(image, format, VK_IMAGE_VIEW_TYPE_2D);
   VkImageView array = create_view(image, format, VK_IMAGE_VIEW_TYPE_2D_ARRAY);
   const struct hk_image_view *f = hk_image_view_from_handle(flat);
   const struct hk_image_view *a = hk_image_view_from_handle(array);

   CHECK(f->planes[0].storage_pbe_valid);
   CHECK(a->planes[0].storage_pbe_valid);
   CHECK(f->planes[0].emrt_pbe_valid);
   CHECK(a->planes[0].emrt_pbe_valid);

   const bool m5_no_layer_op =
      agx_chip_g17_m5(dev->dev.chip) &&
      !agx_chip_m5_layer_operand(dev->dev.chip);
   if (tiling == VK_IMAGE_TILING_LINEAR) {
      CHECK(f->planes[0].storage_window[1] == 0);
      CHECK(a->planes[0].storage_window[1] ==
            (m5_no_layer_op ? HK_M5_STORE_2D : 0));
   }

   PROC(DestroyImageView)(device, array, NULL);
   PROC(DestroyImageView)(device, flat, NULL);
   PROC(DestroyImage)(device, image, NULL);
   PROC(FreeMemory)(device, memory, NULL);
}

int
main(void)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(((PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance"))(
            &instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t devices = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &devices, &pdev) >=
            VK_SUCCESS &&
         devices == 1);
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   static const struct {
      const char *name;
      VkFormat format;
   } formats[] = {
      {"R8G8B8A8_UNORM", VK_FORMAT_R8G8B8A8_UNORM},
      {"R16G16B16A16_SFLOAT", VK_FORMAT_R16G16B16A16_SFLOAT},
      {"R32_UINT", VK_FORMAT_R32_UINT},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(formats); ++i) {
      context = formats[i].name;
      check(formats[i].format, VK_IMAGE_TILING_LINEAR);
      check(formats[i].format, VK_IMAGE_TILING_OPTIMAL);
   }

   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return 0;
}
