/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * vkCmdWriteMarkerToMemoryAMD (VK_KHR_device_address_commands with
 * VK_AMD_buffer_marker) next to vkCmdWriteBufferMarker2AMD: markers by device
 * address after a fill and a barrier, at every source stage, overwriting one
 * another, inside a render pass that only clears, and via a secondary command
 * buffer. Every marker must land in host memory, the last write to an address
 * winning.
 *
 * usage: aurora-marker-to-memory
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      VkResult r_ = (x);                                                       \
      if (r_) {                                                                \
         fprintf(stderr, "%s:%d: %s = %d\n", __FILE__, __LINE__, #x, r_);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define WORDS 64u

static const VkPipelineStageFlags2 stages[] = {
   VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
   VK_PIPELINE_STAGE_2_TRANSFER_BIT,
   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
};
#define NSTAGES (sizeof(stages) / sizeof(stages[0]))

static uint32_t
find_memory(const VkPhysicalDeviceMemoryProperties *props, uint32_t bits,
            VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < props->memoryTypeCount; ++i) {
      if ((bits & (1u << i)) &&
          (props->memoryTypes[i].propertyFlags & want) == want)
         return i;
   }
   fprintf(stderr, "no memory type\n");
   exit(1);
}

int
main(void)
{
   VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO,
                            .apiVersion = VK_API_VERSION_1_3};
   VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                               .pApplicationInfo = &app};
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t n = 1;
   VkPhysicalDevice pdev;
   vkEnumeratePhysicalDevices(inst, &n, &pdev);
   if (!n) {
      fprintf(stderr, "no device\n");
      return 1;
   }

   VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR dac = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR};
   VkPhysicalDeviceVulkan13Features v13 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &dac};
   VkPhysicalDeviceVulkan12Features v12 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &v13};
   VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                   .pNext = &v12};
   vkGetPhysicalDeviceFeatures2(pdev, &f2);
   if (!dac.deviceAddressCommands || !v12.bufferDeviceAddress ||
       !v13.synchronization2 || !v13.dynamicRendering) {
      fprintf(stderr, "missing features\n");
      return 1;
   }
   VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR dac_on = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR,
      .deviceAddressCommands = VK_TRUE};
   VkPhysicalDeviceVulkan13Features v13_on = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &dac_on,
      .synchronization2 = VK_TRUE, .dynamicRendering = VK_TRUE};
   VkPhysicalDeviceVulkan12Features v12_on = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &v13_on,
      .bufferDeviceAddress = VK_TRUE};

   const char *exts[] = {"VK_AMD_buffer_marker",
                         "VK_KHR_device_address_commands"};
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                  .queueFamilyIndex = 0, .queueCount = 1,
                                  .pQueuePriorities = &prio};
   VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                             .pNext = &v12_on,
                             .queueCreateInfoCount = 1,
                             .pQueueCreateInfos = &qci,
                             .enabledExtensionCount = 2,
                             .ppEnabledExtensionNames = exts};
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   PFN_vkCmdWriteMarkerToMemoryAMD write_marker =
      (PFN_vkCmdWriteMarkerToMemoryAMD)vkGetDeviceProcAddr(
         dev, "vkCmdWriteMarkerToMemoryAMD");
   PFN_vkCmdWriteBufferMarker2AMD write_buffer_marker =
      (PFN_vkCmdWriteBufferMarker2AMD)vkGetDeviceProcAddr(
         dev, "vkCmdWriteBufferMarker2AMD");
   if (!write_marker || !write_buffer_marker) {
      printf("FAIL vkGetDeviceProcAddr: WriteMarkerToMemoryAMD %p, "
             "WriteBufferMarker2AMD %p\n",
             (void *)write_marker, (void *)write_buffer_marker);
      return 1;
   }

   /* The marker buffer: host visible, by device address. */
   VkBufferCreateInfo bci = {
      VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = WORDS * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buf, &req);
   VkPhysicalDeviceMemoryProperties mem_props;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   VkMemoryAllocateFlagsInfo flags = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
   VkMemoryAllocateInfo mai = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex = find_memory(&mem_props, req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &mai, NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buf, mem, 0));
   volatile uint32_t *host;
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&host));
   for (uint32_t i = 0; i < WORDS; ++i)
      host[i] = 0xdeadbeef;
   VkBufferDeviceAddressInfo bdai = {
      VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buf};
   const VkDeviceAddress base = vkGetBufferDeviceAddress(dev, &bdai);

   /* A small color target for the render pass. */
   VkImageCreateInfo imci = {
      VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &imci, NULL, &image));
   vkGetImageMemoryRequirements(dev, image, &req);
   VkMemoryAllocateInfo imai = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
      .memoryTypeIndex = find_memory(&mem_props, req.memoryTypeBits, 0)};
   VkDeviceMemory image_mem;
   CHECK(vkAllocateMemory(dev, &imai, NULL, &image_mem));
   CHECK(vkBindImageMemory(dev, image, image_mem, 0));
   VkImageViewCreateInfo vci = {
      VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = imci.format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &vci, NULL, &view));

   VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
   VkCommandBufferAllocateInfo cbai = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
   VkCommandBufferBeginInfo cbbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   CHECK(vkBeginCommandBuffer(cb, &cbbi));

   uint32_t expect[WORDS];
   for (uint32_t i = 0; i < WORDS; ++i)
      expect[i] = 0x11111111;

   /* Words 0..: a fill, a transfer barrier, then a marker per stage by
    * address. */
   vkCmdFillBuffer(cb, buf, 0, VK_WHOLE_SIZE, 0x11111111);
   VkMemoryBarrier2 mb = {
      VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                           .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
   vkCmdPipelineBarrier2(cb, &dep);

   uint32_t w = 0;
   for (uint32_t s = 0; s < NSTAGES; ++s, ++w) {
      VkMemoryMarkerInfoAMD info = {
         VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
         .stage = stages[s],
         .dstRange = {base + w * 4, 4},
         .marker = expect[w] = 0xa0000000 | w,
      };
      write_marker(cb, &info);
   }

   /* Overwrites: address, buffer, address on one word; the last one wins. */
   for (uint32_t k = 0; k < 3; ++k) {
      const uint32_t marker = expect[w] = 0xb0000000 | (w << 8) | k;
      if (k == 1) {
         write_buffer_marker(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, buf, w * 4,
                             marker);
      } else {
         VkMemoryMarkerInfoAMD info = {
            VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
            .stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            .dstRange = {base + w * 4, 4},
            .dstFlags = VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR,
            .marker = marker,
         };
         write_marker(cb, &info);
      }
   }
   ++w;

   /* Inside a render pass that only clears: by address and by buffer. */
   VkImageMemoryBarrier2 ib = {
      VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkDependencyInfo idep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                            .imageMemoryBarrierCount = 1,
                            .pImageMemoryBarriers = &ib};
   vkCmdPipelineBarrier2(cb, &idep);
   VkRenderingAttachmentInfo color = {
      VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO,
                         .renderArea = {{0, 0}, {64, 64}},
                         .layerCount = 1,
                         .colorAttachmentCount = 1,
                         .pColorAttachments = &color};
   vkCmdBeginRendering(cb, &ri);
   for (uint32_t s = 0; s < NSTAGES; ++s, ++w) {
      const uint32_t marker = expect[w] = 0xc0000000 | w;
      if (s & 1) {
         write_buffer_marker(cb, stages[s], buf, w * 4, marker);
      } else {
         VkMemoryMarkerInfoAMD info = {
            VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
            .stage = stages[s],
            .dstRange = {base + w * 4, 4},
            .marker = marker,
         };
         write_marker(cb, &info);
      }
   }
   vkCmdEndRendering(cb);

   /* After the pass, by address. */
   for (uint32_t s = 0; s < NSTAGES; ++s, ++w) {
      VkMemoryMarkerInfoAMD info = {
         VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
         .stage = stages[s],
         .dstRange = {base + w * 4, 4},
         .marker = expect[w] = 0xd0000000 | w,
      };
      write_marker(cb, &info);
   }

   /* Secondary command buffer: exercises vk_cmd_enqueue_unless_primary replay. */
   VkCommandBufferAllocateInfo scbai = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
   VkCommandBuffer scb;
   CHECK(vkAllocateCommandBuffers(dev, &scbai, &scb));
   VkCommandBufferInheritanceInfo inh = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
   VkCommandBufferBeginInfo scbbi = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .pInheritanceInfo = &inh};
   CHECK(vkBeginCommandBuffer(scb, &scbbi));
   {
      VkMemoryMarkerInfoAMD info = {
         VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
         .stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
         .dstRange = {base + w * 4, 4},
         .marker = expect[w] = 0xe0000000 | w,
      };
      write_marker(scb, &info);
      ++w;
   }
   CHECK(vkEndCommandBuffer(scb));
   vkCmdExecuteCommands(cb, 1, &scb);

   CHECK(vkEndCommandBuffer(cb));
   VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
                      .pCommandBuffers = &cb};
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   unsigned bad = 0;
   for (uint32_t i = 0; i < WORDS; ++i) {
      if (host[i] != expect[i]) {
         printf("FAIL word %u: 0x%08x, want 0x%08x\n", i, host[i], expect[i]);
         ++bad;
      }
   }
   printf("%s: %u of %u words wrong (%u markers)\n", bad ? "FAIL" : "PASS", bad,
          WORDS, w + 2);

   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, image_mem, NULL);
   vkDestroyBuffer(dev, buf, NULL);
   vkFreeMemory(dev, mem, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   return bad ? 1 : 0;
}
