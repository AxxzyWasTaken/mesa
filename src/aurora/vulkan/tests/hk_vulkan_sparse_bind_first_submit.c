/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A queue's first submission is a vkQueueBindSparse of one tile of a
 * sparse-residency image, with no command buffer, as vkd3d-proton issues for
 * a tiled resource. On G17P the bind also flushes the image's sparse table,
 * which is a one-command GPU submission of its own. It must succeed: the
 * device must not be lost, and the fence must signal. Nothing executes on
 * the GPU, so the test also runs under the no-op DRM shim.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL: %s: %d\n", #call, r_);                         \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static void test_family(VkPhysicalDevice pdev, uint32_t family);
static void test_multi_family(VkPhysicalDevice pdev,
                              const VkQueueFamilyProperties *families,
                              uint32_t family_count);

int
main(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no physical device\n");
      return 2;
   }

   VkPhysicalDeviceFeatures features;
   vkGetPhysicalDeviceFeatures(pdev, &features);
   if (!features.sparseBinding || !features.sparseResidencyImage2D) {
      fprintf(stderr, "sparseBinding or sparseResidencyImage2D missing\n");
      return 1;
   }

   VkQueueFamilyProperties families[8];
   uint32_t family_count = 8;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &family_count, families);
   if (!family_count) {
      fprintf(stderr, "no queue families\n");
      return 1;
   }

   uint32_t gpu_families = 0;
   for (uint32_t i = 0; i < family_count; i++) {
      if (!(families[i].queueFlags &
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
             VK_QUEUE_TRANSFER_BIT)))
         continue;
      if (!(families[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)) {
         fprintf(stderr, "queue family %u lacks sparse binding\n", i);
         return 1;
      }
      test_family(pdev, i);
      gpu_families++;
   }

   if (gpu_families > 1)
      test_multi_family(pdev, families, family_count);

   vkDestroyInstance(instance, NULL);
   return 0;
}

static void
test_family(VkPhysicalDevice pdev, uint32_t family)
{
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceFeatures enabled = {
      .sparseBinding = VK_TRUE,
      .sparseResidencyImage2D = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .pEnabledFeatures = &enabled,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, family, 0, &queue);

   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {512, 512, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &image_info, NULL, &image));

   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(dev, image, &reqs);
   VkSparseImageMemoryRequirements sparse_reqs;
   uint32_t sparse_count = 1;
   vkGetImageSparseMemoryRequirements(dev, image, &sparse_count, &sparse_reqs);
   if (sparse_count == 0) {
      fprintf(stderr, "FAIL: no sparse memory requirements\n");
      exit(1);
   }

   uint32_t type = 0;
   while (type < 32 && !(reqs.memoryTypeBits & (1u << type)))
      type++;
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.alignment,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev, &alloc_info, NULL, &memory));

   /* One tile, the first one of level 0 */
   const VkExtent3D tile = sparse_reqs.formatProperties.imageGranularity;
   const VkSparseImageMemoryBind bind = {
      .subresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0},
      .offset = {0, 0, 0},
      .extent = tile,
      .memory = memory,
      .memoryOffset = 0,
   };
   const VkSparseImageMemoryBindInfo image_bind = {
      .image = image,
      .bindCount = 1,
      .pBinds = &bind,
   };
   const VkBindSparseInfo bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .imageBindCount = 1,
      .pImageBinds = &image_bind,
   };
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence;
   CHECK(vkCreateFence(dev, &fence_info, NULL, &fence));

   CHECK(vkQueueBindSparse(queue, 1, &bind_info, fence));
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));
   CHECK(vkDeviceWaitIdle(dev));

   vkDestroyFence(dev, fence, NULL);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, memory, NULL);
   vkDestroyDevice(dev, NULL);
   printf("sparse bind as the first submission on family %u: ok\n", family);
}

static void
test_multi_family(VkPhysicalDevice pdev,
                  const VkQueueFamilyProperties *families,
                  uint32_t family_count)
{
   const float priorities[4] = {1.0f, 1.0f, 1.0f, 1.0f};
   VkDeviceQueueCreateInfo queue_infos[8];
   uint32_t gpu_family_indices[8];
   uint32_t counts[8];
   uint32_t gpu_family_count = 0;
   if (family_count > 8)
      family_count = 8;

   for (uint32_t f = 0; f < family_count; f++) {
      if (!(families[f].queueFlags &
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
             VK_QUEUE_TRANSFER_BIT)))
         continue;
      gpu_family_indices[gpu_family_count] = f;
      counts[gpu_family_count] =
         families[f].queueCount < 4 ? families[f].queueCount : 4;
      queue_infos[gpu_family_count] = (VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = f,
         .queueCount = counts[gpu_family_count],
         .pQueuePriorities = priorities,
      };
      gpu_family_count++;
   }

   const VkPhysicalDeviceFeatures enabled = {
      .sparseBinding = VK_TRUE,
      .sparseResidencyImage2D = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = gpu_family_count,
      .pQueueCreateInfos = queue_infos,
      .pEnabledFeatures = &enabled,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &device_info, NULL, &dev));

   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {512, 512, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &image_info, NULL, &image));

   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(dev, image, &reqs);
   VkSparseImageMemoryRequirements sparse_reqs;
   uint32_t sparse_count = 1;
   vkGetImageSparseMemoryRequirements(dev, image, &sparse_count, &sparse_reqs);
   if (sparse_count == 0) {
      fprintf(stderr, "FAIL: no sparse memory requirements\n");
      exit(1);
   }

   uint32_t type = 0;
   while (type < 32 && !(reqs.memoryTypeBits & (1u << type)))
      type++;
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.alignment,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev, &alloc_info, NULL, &memory));

   const VkExtent3D tile = sparse_reqs.formatProperties.imageGranularity;
   const VkSparseImageMemoryBind bind = {
      .subresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0},
      .offset = {0, 0, 0},
      .extent = tile,
      .memory = memory,
      .memoryOffset = 0,
   };
   const VkSparseImageMemoryBindInfo image_bind = {
      .image = image,
      .bindCount = 1,
      .pBinds = &bind,
   };
   const VkBindSparseInfo bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .imageBindCount = 1,
      .pImageBinds = &image_bind,
   };
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence;
   CHECK(vkCreateFence(dev, &fence_info, NULL, &fence));

   /* Exercise both independent and shared/emulated queues on every family. */
   for (uint32_t i = 0; i < gpu_family_count; i++) {
      for (uint32_t q = 0; q < counts[i]; q++) {
         VkQueue queue;
         vkGetDeviceQueue(dev, gpu_family_indices[i], q, &queue);
         CHECK(vkResetFences(dev, 1, &fence));
         CHECK(vkQueueBindSparse(queue, 1, &bind_info, fence));
         CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));
      }
   }
   CHECK(vkDeviceWaitIdle(dev));

   vkDestroyFence(dev, fence, NULL);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, memory, NULL);
   vkDestroyDevice(dev, NULL);
   printf("multi-family sparse binds across %u families: ok\n",
          gpu_family_count);
}
