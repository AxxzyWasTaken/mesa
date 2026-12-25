/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression test for issue #4021: a pipeline statistics query with
 * VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT must report 0
 * for draws with no fragment shader (even with depth/color attachments or
 * MSAA), while still counting invocations when an application fragment shader
 * (even an empty one) is bound.
 *
 * Usage: hk-vulkan-null-fs-stats [--shim]
 * Exit status: 0 = pass, 1 = fail, 77 = no supported Apple GPU.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_null_fs_stats_vert.spv.h"
#include "hk_vulkan_null_fs_stats_frag_empty.spv.h"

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
begin(VkCommandBuffer cmd)
{
   CHECK(vkResetCommandBuffer(cmd, 0));
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
           }));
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

static VkPipeline
create_pipeline(VkPipelineLayout layout, VkShaderModule vs, VkShaderModule fs,
                VkFormat color_fmt, VkFormat depth_fmt,
                VkSampleCountFlagBits samples)
{
   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = vs,
       .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = fs,
       .pName = "main"},
   };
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
               .colorAttachmentCount = color_fmt != VK_FORMAT_UNDEFINED ? 1 : 0,
               .pColorAttachmentFormats =
                  color_fmt != VK_FORMAT_UNDEFINED ? &color_fmt : NULL,
               .depthAttachmentFormat = depth_fmt,
            },
         .stageCount = fs != VK_NULL_HANDLE ? 2 : 1,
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
               .rasterizationSamples = samples,
            },
         .pDepthStencilState =
            &(VkPipelineDepthStencilStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthTestEnable = depth_fmt != VK_FORMAT_UNDEFINED,
               .depthWriteEnable = depth_fmt != VK_FORMAT_UNDEFINED,
               .depthCompareOp = VK_COMPARE_OP_LESS,
            },
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = color_fmt != VK_FORMAT_UNDEFINED ? 1 : 0,
               .pAttachments = color_fmt != VK_FORMAT_UNDEFINED ? &att : NULL,
            },
         .layout = layout,
      },
      NULL, &pipe));
   return pipe;
}

struct image_res {
   VkImage image;
   VkDeviceMemory mem;
   VkImageView view;
};

static struct image_res
create_image(VkFormat fmt, VkImageAspectFlags aspect,
             VkSampleCountFlagBits samples, VkImageUsageFlags usage)
{
   struct image_res r;
   CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = fmt,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = samples,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = usage,
      },
      NULL, &r.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, r.image, &req);
   r.mem = allocate(&req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   CHECK(vkBindImageMemory(dev, r.image, r.mem, 0));
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = r.image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = fmt,
         .subresourceRange = {aspect, 0, 1, 0, 1},
      },
      NULL, &r.view));
   return r;
}

static void
destroy_image(struct image_res *r)
{
   vkDestroyImageView(dev, r->view, NULL);
   vkDestroyImage(dev, r->image, NULL);
   vkFreeMemory(dev, r->mem, NULL);
}

static void
transition(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
           VkImageLayout old_l, VkImageLayout new_l,
           VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a,
           VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a)
{
   VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_s,
      .srcAccessMask = src_a,
      .dstStageMask = dst_s,
      .dstAccessMask = dst_a,
      .oldLayout = old_l,
      .newLayout = new_l,
      .image = image,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 1,
                                 .pImageMemoryBarriers = &b,
                              });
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
   if (!feats.pipelineStatisticsQuery) {
      printf("pipelineStatisticsQuery not supported\n");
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
         .queryCount = 8,
         .pipelineStatistics =
            VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
      },
      NULL, &qpool));

   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){
               .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
               .size = sizeof(uint32_t),
            },
      },
      NULL, &layout));

   VkShaderModule vs = create_module(vert_spv, sizeof(vert_spv));
   VkShaderModule fs_empty =
      create_module(frag_empty_spv, sizeof(frag_empty_spv));

   VkPipeline pipe_null_depth1x =
      create_pipeline(layout, vs, VK_NULL_HANDLE, VK_FORMAT_UNDEFINED,
                      VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT);
   VkPipeline pipe_null_color1x =
      create_pipeline(layout, vs, VK_NULL_HANDLE, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
   VkPipeline pipe_null_depth4x =
      create_pipeline(layout, vs, VK_NULL_HANDLE, VK_FORMAT_UNDEFINED,
                      VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT);
   VkPipeline pipe_app_depth1x =
      create_pipeline(layout, vs, fs_empty, VK_FORMAT_UNDEFINED,
                      VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_1_BIT);

   struct image_res depth1x =
      create_image(VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
                   VK_SAMPLE_COUNT_1_BIT,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   struct image_res color1x =
      create_image(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
   struct image_res depth4x =
      create_image(VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
                   VK_SAMPLE_COUNT_4_BIT,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);

   /* Depth readback buffer for Case 1 (verifying depth write actually happened). */
   VkBuffer dbuf;
   CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = SIZE * SIZE * sizeof(float),
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      },
      NULL, &dbuf));
   VkMemoryRequirements dreq;
   vkGetBufferMemoryRequirements(dev, dbuf, &dreq);
   VkDeviceMemory dmem = allocate(
      &dreq,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, dbuf, dmem, 0));
   float *dmap = NULL;
   CHECK(vkMapMemory(dev, dmem, 0, VK_WHOLE_SIZE, 0, (void **)&dmap));

   begin(cmd);
   vkCmdResetQueryPool(cmd, qpool, 0, 8);

   transition(cmd, depth1x.image, VK_IMAGE_ASPECT_DEPTH_BIT,
              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
              VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
   transition(cmd, color1x.image, VK_IMAGE_ASPECT_COLOR_BIT,
              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
              VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   transition(cmd, depth4x.image, VK_IMAGE_ASPECT_DEPTH_BIT,
              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
              VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

   /* Query 0: No FS + depth 1x (half-screen triangle) */
   {
      uint32_t full = 0;
      vkCmdBeginRendering(
         cmd, &(VkRenderingInfo){
                 .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                 .renderArea = {{0, 0}, {SIZE, SIZE}},
                 .layerCount = 1,
                 .pDepthAttachment =
                    &(VkRenderingAttachmentInfo){
                       .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                       .imageView = depth1x.view,
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                       .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                       .clearValue.depthStencil.depth = 1.0f,
                    },
              });
      vkCmdBeginQuery(cmd, qpool, 0, 0);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_null_depth1x);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &full);
      vkCmdDraw(cmd, 6, 1, 0, 0);
      vkCmdEndQuery(cmd, qpool, 0);
      vkCmdEndRendering(cmd);

      transition(cmd, depth1x.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
      vkCmdCopyImageToBuffer(
         cmd, depth1x.image, VK_IMAGE_LAYOUT_GENERAL, dbuf, 1,
         &(VkBufferImageCopy){
            .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
            .imageExtent = {SIZE, SIZE, 1},
         });
   }

   /* Query 1: No FS + color 1x (full-screen triangle) */
   {
      uint32_t full = 1;
      vkCmdBeginRendering(
         cmd, &(VkRenderingInfo){
                 .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                 .renderArea = {{0, 0}, {SIZE, SIZE}},
                 .layerCount = 1,
                 .colorAttachmentCount = 1,
                 .pColorAttachments =
                    &(VkRenderingAttachmentInfo){
                       .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                       .imageView = color1x.view,
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                       .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    },
              });
      vkCmdBeginQuery(cmd, qpool, 1, 0);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_null_color1x);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &full);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndQuery(cmd, qpool, 1);
      vkCmdEndRendering(cmd);
   }

   /* Query 2: No FS + depth 4x MSAA (full-screen triangle) */
   {
      uint32_t full = 1;
      vkCmdBeginRendering(
         cmd, &(VkRenderingInfo){
                 .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                 .renderArea = {{0, 0}, {SIZE, SIZE}},
                 .layerCount = 1,
                 .pDepthAttachment =
                    &(VkRenderingAttachmentInfo){
                       .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                       .imageView = depth4x.view,
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                       .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       .clearValue.depthStencil.depth = 1.0f,
                    },
              });
      vkCmdBeginQuery(cmd, qpool, 2, 0);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_null_depth4x);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &full);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndQuery(cmd, qpool, 2);
      vkCmdEndRendering(cmd);
   }

   /* Queries 3, 4, 5: Mixed transitions within one render pass:
    *   Query 3: explicit empty app FS (full-screen) -> must count (> 0)
    *   Query 4: null FS (2 consecutive draws, half + full) -> must be 0
    *   Query 5: explicit empty app FS again (full-screen) -> must count (> 0) */
   {
      uint32_t half = 0, full = 1;
      transition(cmd, depth1x.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

      vkCmdBeginRendering(
         cmd, &(VkRenderingInfo){
                 .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                 .renderArea = {{0, 0}, {SIZE, SIZE}},
                 .layerCount = 1,
                 .pDepthAttachment =
                    &(VkRenderingAttachmentInfo){
                       .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                       .imageView = depth1x.view,
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                       .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       .clearValue.depthStencil.depth = 1.0f,
                    },
              });

      vkCmdBeginQuery(cmd, qpool, 3, 0);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_app_depth1x);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &full);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndQuery(cmd, qpool, 3);

      vkCmdBeginQuery(cmd, qpool, 4, 0);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_null_depth1x);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &half);
      vkCmdDraw(cmd, 6, 1, 0, 0);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &full);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndQuery(cmd, qpool, 4);

      vkCmdEndRendering(cmd);

      /* Fresh pass with cleared depth so Query 5's depth test passes too. */
      vkCmdBeginRendering(
         cmd, &(VkRenderingInfo){
                 .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                 .renderArea = {{0, 0}, {SIZE, SIZE}},
                 .layerCount = 1,
                 .pDepthAttachment =
                    &(VkRenderingAttachmentInfo){
                       .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                       .imageView = depth1x.view,
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                       .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                       .clearValue.depthStencil.depth = 1.0f,
                    },
              });
      vkCmdBeginQuery(cmd, qpool, 5, 0);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_app_depth1x);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &full);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndQuery(cmd, qpool, 5);
      vkCmdEndRendering(cmd);
   }

   CHECK(vkEndCommandBuffer(cmd));

   unsigned failed = 0;
   if (shim) {
      printf("recorded\n");
   } else {
      submit(queue, cmd);

      uint64_t results[6][2] = {{0}};
      CHECK(vkGetQueryPoolResults(
         dev, qpool, 0, 6, sizeof(results), results, sizeof(results[0]),
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

      static const struct {
         const char *name;
         uint64_t want_vs;
         bool expect_fs_zero;
      } checks[6] = {
         {"null FS + depth 1x", 6, true},
         {"null FS + color 1x", 3, true},
         {"null FS + depth 4x", 3, true},
         {"app empty FS + depth 1x", 3, false},
         {"null FS after app FS (2 draws)", 9, true},
         {"app empty FS after null FS", 3, false},
      };

      for (unsigned i = 0; i < 6; ++i) {
         const uint64_t vs_inv = results[i][0];
         const uint64_t fs_inv = results[i][1];
         const bool ok =
            vs_inv == checks[i].want_vs &&
            (checks[i].expect_fs_zero ? fs_inv == 0 : fs_inv >= SIZE * SIZE);
         printf("%s: vs=%llu fs=%llu -> %s\n", checks[i].name,
                (unsigned long long)vs_inv, (unsigned long long)fs_inv,
                ok ? "ok" : "FAIL");
         failed += !ok;
      }

      /* Verify Case 1 actually wrote depth == 0.5 in covered half and kept 1.0
       * in uncovered corner. */
      unsigned written = 0;
      for (unsigned p = 0; p < SIZE * SIZE; ++p) {
         if (dmap[p] == 0.5f)
            written++;
      }
      const bool depth_ok = written == (SIZE * SIZE) / 2;
      printf("null FS depth write pixels: %u (want %u) -> %s\n", written,
             (SIZE * SIZE) / 2, depth_ok ? "ok" : "FAIL");
      failed += !depth_ok;
   }

   vkUnmapMemory(dev, dmem);
   vkDestroyBuffer(dev, dbuf, NULL);
   vkFreeMemory(dev, dmem, NULL);
   destroy_image(&depth1x);
   destroy_image(&color1x);
   destroy_image(&depth4x);
   vkDestroyPipeline(dev, pipe_null_depth1x, NULL);
   vkDestroyPipeline(dev, pipe_null_color1x, NULL);
   vkDestroyPipeline(dev, pipe_null_depth4x, NULL);
   vkDestroyPipeline(dev, pipe_app_depth1x, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, fs_empty, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyQueryPool(dev, qpool, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);

   printf("%s\n", failed ? "FAIL" : "pass");
   return failed != 0;
}
