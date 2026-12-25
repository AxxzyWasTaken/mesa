/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression test for issue #3868: resubmitting a command buffer containing a
 * dynamic-count geometry shader draw inside a pipeline statistics query must
 * report the same primitive/clipping counts on every submission rather than
 * accumulating N, 2N, 3N across submits.
 *
 * Usage: hk-vulkan-gs-query-resubmit [--shim]
 * Exit status: 0 = pass, 1 = fail, 77 = no supported Apple GPU.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_gs_query_resubmit_vert.spv.h"
#include "hk_vulkan_gs_query_resubmit_geom.spv.h"
#include "hk_vulkan_gs_query_resubmit_frag.spv.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         printf("FAIL line %d: %s = %d\nFAIL\n", __LINE__, #call, r_);         \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define SIZE          32u
#define INPUT_PRIMS   6u
#define EMITTED_PRIMS 3u
#define SUBMITS       3u
#define TIMEOUT_NS    UINT64_C(20000000000)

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

static void
submit(VkQueue queue, VkCommandBuffer cmd)
{
   VkFence fence;
   CHECK(vkCreateFence(dev,
                       &(VkFenceCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                       },
                       NULL, &fence));
   CHECK(vkQueueSubmit(queue, 1,
                       &(VkSubmitInfo){
                          .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                          .commandBufferCount = 1,
                          .pCommandBuffers = &cmd,
                       },
                       fence));
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, TIMEOUT_NS));
   vkDestroyFence(dev, fence, NULL);
}

int
main(int argc, char **argv)
{
   bool shim = false;
   for (int i = 1; i < argc; ++i) {
      if (strcmp(argv[i], "--shim") == 0)
         shim = true;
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

   VkPhysicalDeviceProperties props = {0};
   for (uint32_t i = 0; i < n; ++i) {
      vkGetPhysicalDeviceProperties(devs[i], &props);
      if (props.vendorID == 0x106b) {
         pdev = devs[i];
         break;
      }
   }
   free(devs);
   if (!pdev) {
      printf("no Apple GPU\n");
      return 77;
   }
   printf("GPU: %s\n", props.deviceName);

   VkPhysicalDeviceFeatures feats;
   vkGetPhysicalDeviceFeatures(pdev, &feats);
   if (!feats.geometryShader || !feats.pipelineStatisticsQuery) {
      printf("geometryShader/pipelineStatisticsQuery not supported\n");
      return 77;
   }

   uint32_t qcount = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, NULL);
   VkQueueFamilyProperties *qprops = calloc(qcount, sizeof(*qprops));
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qcount, qprops);
   uint32_t qfam = UINT32_MAX;
   for (uint32_t i = 0; i < qcount; ++i) {
      if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
         qfam = i;
         break;
      }
   }
   free(qprops);
   if (qfam == UINT32_MAX) {
      printf("no graphics queue\n");
      return 77;
   }

   const float prio = 1.0f;
   VkPhysicalDeviceVulkan13Features en_v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDeviceFeatures en_core = {
      .geometryShader = VK_TRUE,
      .pipelineStatisticsQuery = VK_TRUE,
   };
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &en_v13,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = qfam,
               .queueCount = 1,
               .pQueuePriorities = &prio,
            },
         .pEnabledFeatures = &en_core,
      },
      NULL, &dev));

   VkQueue queue;
   vkGetDeviceQueue(dev, qfam, 0, &queue);

   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .queueFamilyIndex = qfam,
      },
      NULL, &pool));
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      },
      &cmd));

   VkQueryPool qpool;
   CHECK(vkCreateQueryPool(
      dev,
      &(VkQueryPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
         .queryCount = 2,
         .pipelineStatistics =
            VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT |
            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
      },
      NULL, &qpool));

   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      },
      NULL, &layout));

   VkShaderModule vs = create_module(vert_spv, sizeof(vert_spv));
   VkShaderModule gs = create_module(geom_spv, sizeof(geom_spv));
   VkShaderModule fs = create_module(frag_spv, sizeof(frag_spv));
   const VkPipelineShaderStageCreateInfo stages[3] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_GEOMETRY_BIT, .module = gs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
   };
   const VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
   const VkViewport vp = {.width = SIZE, .height = SIZE, .maxDepth = 1.0f};
   const VkRect2D sc = {.extent = {SIZE, SIZE}};
   const VkPipelineColorBlendAttachmentState att = {.colorWriteMask = 0xf};

   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkPipelineRenderingCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .colorAttachmentCount = 1,
               .pColorAttachmentFormats = &color_fmt,
            },
         .stageCount = ARRAY_SIZE(stages),
         .pStages = stages,
         .pVertexInputState =
            &(VkPipelineVertexInputStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            },
         .pInputAssemblyState =
            &(VkPipelineInputAssemblyStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            },
         .pViewportState =
            &(VkPipelineViewportStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .pViewports = &vp,
               .scissorCount = 1,
               .pScissors = &sc,
            },
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .polygonMode = VK_POLYGON_MODE_FILL,
               .cullMode = VK_CULL_MODE_NONE,
               .lineWidth = 1.0f,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            },
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = 1,
               .pAttachments = &att,
            },
         .layout = layout,
      },
      NULL, &pipe));

   VkImage img;
   CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = color_fmt,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      },
      NULL, &img));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, img, &req);
   VkDeviceMemory imem = allocate(&req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   CHECK(vkBindImageMemory(dev, img, imem, 0));
   VkImageView view;
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = color_fmt,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      NULL, &view));

   /* Indirect draw buffer */
   VkBuffer ind_buf;
   CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sizeof(VkDrawIndirectCommand),
         .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
      },
      NULL, &ind_buf));
   VkMemoryRequirements breq;
   vkGetBufferMemoryRequirements(dev, ind_buf, &breq);
   VkDeviceMemory bmem = allocate(
      &breq,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, ind_buf, bmem, 0));
   VkDrawIndirectCommand *ind = NULL;
   CHECK(vkMapMemory(dev, bmem, 0, VK_WHOLE_SIZE, 0, (void **)&ind));
   *ind = (VkDrawIndirectCommand){
      .vertexCount = INPUT_PRIMS * 3,
      .instanceCount = 1,
   };
   vkUnmapMemory(dev, bmem);

   /* Record once (without ONE_TIME_SUBMIT) and submit SUBMITS times. */
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
           }));
   vkCmdResetQueryPool(cmd, qpool, 0, 2);

   VkImageMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 1,
                                 .pImageMemoryBarriers = &bar,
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
                    .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 },
           });
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

   vkCmdBeginQuery(cmd, qpool, 0, 0);
   vkCmdDraw(cmd, INPUT_PRIMS * 3, 1, 0, 0);
   vkCmdEndQuery(cmd, qpool, 0);

   vkCmdBeginQuery(cmd, qpool, 1, 0);
   vkCmdDrawIndirect(cmd, ind_buf, 0, 1, sizeof(VkDrawIndirectCommand));
   vkCmdEndQuery(cmd, qpool, 1);

   vkCmdEndRendering(cmd);
   CHECK(vkEndCommandBuffer(cmd));

   unsigned failed = 0;
   if (shim) {
      printf("recorded\n");
   } else {
      for (unsigned s = 0; s < SUBMITS; ++s) {
         submit(queue, cmd);
         uint64_t r[2][4] = {{0}};
         CHECK(vkGetQueryPoolResults(
            dev, qpool, 0, 2, sizeof(r), r, sizeof(r[0]),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
         static const char *const names[2] = {"direct", "indirect"};
         for (unsigned q = 0; q < 2; ++q) {
            const bool ok = r[q][0] == INPUT_PRIMS &&
                            r[q][1] == EMITTED_PRIMS &&
                            r[q][2] == EMITTED_PRIMS &&
                            r[q][3] == EMITTED_PRIMS;
            printf("submit %u %s: gs_inv=%llu gs_prims=%llu clip_inv=%llu clip_prims=%llu -> %s\n",
                   s + 1, names[q],
                   (unsigned long long)r[q][0], (unsigned long long)r[q][1],
                   (unsigned long long)r[q][2], (unsigned long long)r[q][3],
                   ok ? "ok" : "FAIL");
            failed += !ok;
         }
      }
   }

   vkDestroyBuffer(dev, ind_buf, NULL);
   vkFreeMemory(dev, bmem, NULL);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, imem, NULL);
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, gs, NULL);
   vkDestroyShaderModule(dev, fs, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyQueryPool(dev, qpool, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);

   printf("%s\n", failed ? "FAIL" : "pass");
   return failed != 0;
}
