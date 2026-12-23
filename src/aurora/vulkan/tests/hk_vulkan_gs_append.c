/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression test for issue #2567: a geometry shader that appends the indices
 * of the triangles it does not cull must append each of them once, whatever
 * the culling reads. The raster vertex shader runs once per output vertex, so
 * an append there adds every triangle three times.
 *
 * Usage: hk-vulkan-gs-append [--shim] [--any]
 *   --shim  only record, for a device that does not draw
 *   --any   use the first GPU, whoever made it
 * Exit status: 0 = pass, 1 = fail, 77 = no supported GPU.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_gs_append_frag.spv.h"
#include "hk_vulkan_gs_append_geom.spv.h"
#include "hk_vulkan_gs_append_vert.spv.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         printf("FAIL line %d: %s = %d\nFAIL\n", __LINE__, #call, r_);         \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define SIZE          64u
#define PRIMS         931u
#define INSTANCES     2u
#define TRIS          (PRIMS * INSTANCES)
#define PERIOD        3u
/* Room for every triangle four times, so that repeats are seen, not lost */
#define LIST_INDICES (TRIS * 3u * 4u)

/* Offsets in the one buffer */
#define COUNTER_B 0u
#define PERIOD_B  256u
#define DRAW_B    512u
#define LIST_B    1024u
#define PIXELS_B  (LIST_B + 65536u)
#define BUFFER_B  (PIXELS_B + SIZE * SIZE * 8u)

static const char *const sources[] = {
   "constant",       "push constant", "uniform buffer",
   "storage buffer", "texel buffer",  "constant, slot in an output",
};

static VkPhysicalDevice pdev;
static VkDevice dev;

static VkDeviceMemory
allocate(const VkMemoryRequirements *req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req->memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags))
      ++type;
   if (type == mp.memoryTypeCount) {
      printf("FAIL no memory type with flags 0x%x\nFAIL\n", flags);
      exit(1);
   }
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev,
                          &(VkMemoryAllocateInfo){
                             .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .allocationSize = req->size,
                             .memoryTypeIndex = type,
                          },
                          NULL, &mem));
   return mem;
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   VkShaderModule mod;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &mod));
   return mod;
}

static bool
is_visible(uint32_t tri)
{
   return tri % PERIOD != 2;
}

/* Every visible triangle once in the list, its indices in order, and once in
 * the image with (source 5) the slot of the list it took. */
static bool
check(const uint8_t *map, unsigned source, const char *draw)
{
   const uint32_t counter = *(const uint32_t *)(map + COUNTER_B);
   const uint16_t *list = (const uint16_t *)(map + LIST_B);
   const uint32_t *pixels = (const uint32_t *)(map + PIXELS_B);
   uint32_t visible = 0, repeated = 0, missing = 0, broken = 0,
            wrong_pixels = 0;
   static uint32_t seen[TRIS], slot[TRIS];
   memset(seen, 0, sizeof(seen));

   const uint32_t indices = counter < LIST_INDICES ? counter : LIST_INDICES;
   for (uint32_t i = 0; i + 3 <= indices; i += 3) {
      const uint32_t tri = list[i] / 3;
      if (tri >= TRIS || !is_visible(tri) || list[i] != tri * 3 ||
          list[i + 1] != tri * 3 + 1 || list[i + 2] != tri * 3 + 2) {
         ++broken;
         continue;
      }
      ++seen[tri];
      slot[tri] = i;
   }

   for (uint32_t tri = 0; tri < TRIS; ++tri) {
      visible += is_visible(tri);
      missing += is_visible(tri) && !seen[tri];
      repeated += seen[tri] > 1;
   }

   for (uint32_t i = 0; i < SIZE * SIZE; ++i) {
      const bool drawn = i < TRIS && is_visible(i);
      const uint32_t want_slot = drawn && source == 5 ? slot[i] : 0;
      wrong_pixels +=
         pixels[2 * i] != (drawn ? i + 1 : 0) || pixels[2 * i + 1] != want_slot;
   }

   const bool ok = counter == visible * 3 && !repeated && !missing && !broken &&
                   !wrong_pixels;
   printf("%-28s %-8s: %u indices for %u triangles, %u repeated, %u missing, "
          "%u broken, %u wrong pixels -> %s\n",
          sources[source], draw, counter, visible, repeated, missing, broken,
          wrong_pixels, ok ? "ok" : "FAIL");
   return ok;
}

int
main(int argc, char **argv)
{
   bool shim = false, any = false;
   for (int i = 1; i < argc; ++i) {
      shim |= !strcmp(argv[i], "--shim");
      any |= !strcmp(argv[i], "--any");
   }

   VkInstance instance;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_3,
            },
      },
      NULL, &instance));

   uint32_t n = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &n, NULL));
   VkPhysicalDevice *devs = calloc(n, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &n, devs));
   VkPhysicalDeviceSubgroupProperties sg = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &sg,
   };
   for (uint32_t i = 0; i < n && !pdev; ++i) {
      vkGetPhysicalDeviceProperties2(devs[i], &props);
      if (any || props.properties.vendorID == 0x106b)
         pdev = devs[i];
   }
   free(devs);
   if (!pdev) {
      printf("no GPU to test\n");
      return 77;
   }
   printf("GPU: %s\n", props.properties.deviceName);

   VkPhysicalDeviceVulkan11Features v11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
   };
   VkPhysicalDeviceFeatures2 feats = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &v11,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &feats);
   const VkSubgroupFeatureFlags ops =
      VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
   if (!feats.features.geometryShader ||
       !feats.features.vertexPipelineStoresAndAtomics ||
       !v11.storageBuffer16BitAccess ||
       !(sg.supportedStages & VK_SHADER_STAGE_GEOMETRY_BIT) ||
       (sg.supportedOperations & ops) != ops) {
      printf("geometry shader atomics or subgroup operations not supported\n");
      return 77;
   }

   uint32_t qcount = 0, qfam = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, NULL);
   VkQueueFamilyProperties *qprops = calloc(qcount, sizeof(*qprops));
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, qprops);
   while (qfam < qcount && !(qprops[qfam].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      ++qfam;
   free(qprops);
   if (qfam == qcount) {
      printf("no graphics queue\n");
      return 77;
   }

   VkPhysicalDeviceVulkan13Features en_v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features en_v11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &en_v13,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &en_v11,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = qfam,
               .queueCount = 1,
               .pQueuePriorities = &(float){1.0f},
            },
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .geometryShader = VK_TRUE,
               .vertexPipelineStoresAndAtomics = VK_TRUE,
            },
      },
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, qfam, 0, &queue);

   VkBuffer buf;
   CHECK(vkCreateBuffer(dev,
                        &(VkBufferCreateInfo){
                           .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = BUFFER_B,
                           .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                    VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                                    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        },
                        NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buf, &req);
   VkDeviceMemory bmem =
      allocate(&req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, buf, bmem, 0));
   uint8_t *map;
   CHECK(vkMapMemory(dev, bmem, 0, VK_WHOLE_SIZE, 0, (void **)&map));
   VkBufferView texels;
   CHECK(
      vkCreateBufferView(dev,
                         &(VkBufferViewCreateInfo){
                            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
                            .buffer = buf,
                            .format = VK_FORMAT_R32_UINT,
                            .offset = PERIOD_B,
                            .range = 4,
                         },
                         NULL, &texels));

   static const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
   };
   const VkDescriptorBufferInfo ranges[ARRAY_SIZE(types)] = {
      {buf, COUNTER_B, 4},
      {buf, LIST_B, LIST_INDICES * 2},
      {buf, PERIOD_B, 16},
      {buf, PERIOD_B, 4},
   };
   VkDescriptorSetLayoutBinding bindings[ARRAY_SIZE(types)];
   VkWriteDescriptorSet writes[ARRAY_SIZE(types)];
   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
      bindings[i] = (VkDescriptorSetLayoutBinding){
         .binding = i,
         .descriptorType = types[i],
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_GEOMETRY_BIT,
      };
   }
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(bindings),
         .pBindings = bindings,
      },
      NULL, &set_layout));
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 3,
         .pPoolSizes =
            (VkDescriptorPoolSize[]){
               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3},
               {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
               {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1},
            },
      },
      NULL, &dpool));
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout,
      },
      &set));
   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
      writes[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .dstBinding = i,
         .descriptorCount = 1,
         .descriptorType = types[i],
         .pBufferInfo = &ranges[i],
         .pTexelBufferView = &texels,
      };
   }
   vkUpdateDescriptorSets(dev, ARRAY_SIZE(writes), writes, 0, NULL);

   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){VK_SHADER_STAGE_GEOMETRY_BIT, 0, 4},
      },
      NULL, &layout));

   const VkFormat fmt = VK_FORMAT_R32G32_UINT;
   VkImage img;
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = fmt,
                          .extent = {SIZE, SIZE, 1},
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                       },
                       NULL, &img));
   vkGetImageMemoryRequirements(dev, img, &req);
   VkDeviceMemory imem = allocate(&req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   CHECK(vkBindImageMemory(dev, img, imem, 0));
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                          1};
   VkImageView view;
   CHECK(vkCreateImageView(dev,
                           &(VkImageViewCreateInfo){
                              .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                              .image = img,
                              .viewType = VK_IMAGE_VIEW_TYPE_2D,
                              .format = fmt,
                              .subresourceRange = range,
                           },
                           NULL, &view));

   const VkShaderModule modules[3] = {
      create_module(vert_spv, sizeof(vert_spv)),
      create_module(geom_spv, sizeof(geom_spv)),
      create_module(frag_spv, sizeof(frag_spv)),
   };
   VkPipeline pipes[ARRAY_SIZE(sources)];
   for (uint32_t source = 0; source < ARRAY_SIZE(sources); ++source) {
      const VkSpecializationInfo spec = {
         .mapEntryCount = 1,
         .pMapEntries = &(VkSpecializationMapEntry){0, 0, 4},
         .dataSize = 4,
         .pData = &source,
      };
      const VkPipelineShaderStageCreateInfo stages[3] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT,
          .module = modules[0],
          .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_GEOMETRY_BIT,
          .module = modules[1],
          .pName = "main",
          .pSpecializationInfo = &spec},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
          .module = modules[2],
          .pName = "main"},
      };
      CHECK(vkCreateGraphicsPipelines(
         dev, VK_NULL_HANDLE, 1,
         &(VkGraphicsPipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext =
               &(VkPipelineRenderingCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                  .colorAttachmentCount = 1,
                  .pColorAttachmentFormats = &fmt,
               },
            .stageCount = ARRAY_SIZE(stages),
            .pStages = stages,
            .pVertexInputState =
               &(VkPipelineVertexInputStateCreateInfo){
                  .sType =
                     VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
               },
            .pInputAssemblyState =
               &(VkPipelineInputAssemblyStateCreateInfo){
                  .sType =
                     VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                  .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
               },
            .pViewportState =
               &(VkPipelineViewportStateCreateInfo){
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                  .viewportCount = 1,
                  .pViewports = &(VkViewport){0, 0, SIZE, SIZE, 0, 1},
                  .scissorCount = 1,
                  .pScissors = &(VkRect2D){{0, 0}, {SIZE, SIZE}},
               },
            .pRasterizationState =
               &(VkPipelineRasterizationStateCreateInfo){
                  .sType =
                     VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                  .lineWidth = 1.0f,
               },
            .pMultisampleState =
               &(VkPipelineMultisampleStateCreateInfo){
                  .sType =
                     VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                  .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
               },
            .pColorBlendState =
               &(VkPipelineColorBlendStateCreateInfo){
                  .sType =
                     VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                  .attachmentCount = 1,
                  .pAttachments = &(
                     VkPipelineColorBlendAttachmentState){.colorWriteMask = 0xf},
               },
            .layout = layout,
         },
         NULL, &pipes[source]));
   }

   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = qfam,
      },
      NULL, &pool));
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .commandBufferCount = 1,
      },
      &cmd));
   VkFence fence;
   CHECK(vkCreateFence(
      dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
      NULL, &fence));

   bool ok = true;
   for (unsigned i = 0; i < ARRAY_SIZE(sources) * 2; ++i) {
      const unsigned source = i / 2;
      const bool indirect = i & 1;

      memset(map, 0, BUFFER_B);
      *(uint32_t *)(map + PERIOD_B) = PERIOD;
      *(VkDrawIndirectCommand *)(map + DRAW_B) = (VkDrawIndirectCommand){
         .vertexCount = PRIMS * 3,
         .instanceCount = INSTANCES,
      };

      CHECK(vkBeginCommandBuffer(
         cmd, &(VkCommandBufferBeginInfo){
                 .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                 .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
              }));
      vkCmdPipelineBarrier(
         cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1,
         &(VkImageMemoryBarrier){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .image = img,
            .subresourceRange = range,
         });
      vkCmdBeginRendering(
         cmd, &(VkRenderingInfo){
                 .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                 .renderArea = {{0, 0}, {SIZE, SIZE}},
                 .layerCount = 1,
                 .colorAttachmentCount = 1,
                 .pColorAttachments =
                    &(VkRenderingAttachmentInfo){
                       .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                       .imageView = view,
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                       .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    },
              });
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[source]);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                              1, &set, 0, NULL);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_GEOMETRY_BIT, 0, 4,
                         &(uint32_t){PERIOD});
      if (indirect)
         vkCmdDrawIndirect(cmd, buf, DRAW_B, 1, sizeof(VkDrawIndirectCommand));
      else
         vkCmdDraw(cmd, PRIMS * 3, INSTANCES, 0, 0);
      vkCmdEndRendering(cmd);
      vkCmdPipelineBarrier(
         cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
         &(VkMemoryBarrier){
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
         },
         0, NULL, 0, NULL);
      vkCmdCopyImageToBuffer(
         cmd, img, VK_IMAGE_LAYOUT_GENERAL, buf, 1,
         &(VkBufferImageCopy){
            .bufferOffset = PIXELS_B,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {SIZE, SIZE, 1},
         });
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                           &(VkMemoryBarrier){
                              .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                              .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                              .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                           },
                           0, NULL, 0, NULL);
      CHECK(vkEndCommandBuffer(cmd));

      CHECK(vkQueueSubmit(queue, 1,
                          &(VkSubmitInfo){
                             .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                             .commandBufferCount = 1,
                             .pCommandBuffers = &cmd,
                          },
                          fence));
      CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_C(20000000000)));
      CHECK(vkResetFences(dev, 1, &fence));
      if (!shim)
         ok &= check(map, source, indirect ? "indirect" : "direct");
   }

   vkDestroyFence(dev, fence, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(pipes); ++i)
      vkDestroyPipeline(dev, pipes[i], NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(modules); ++i)
      vkDestroyShaderModule(dev, modules[i], NULL);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, imem, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
   vkDestroyBufferView(dev, texels, NULL);
   vkDestroyBuffer(dev, buf, NULL);
   vkFreeMemory(dev, bmem, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);

   printf("%s\n", !ok ? "FAIL" : shim ? "recorded" : "pass");
   return !ok;
}
