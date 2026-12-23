/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A pipeline statistics query around tessellated draws.
 *
 * The driver runs the control shader in a compute kernel and counts the patches
 * itself. For a direct draw the CPU works out their number, and for an indirect
 * draw the kernel that reads the parameters from the buffer. Both must count
 * the patches of all instances, so the cases run with one instance and with
 * three.
 *
 * A patch has level 2 at each edge and inside. The specification makes 7
 * vertices and 6 triangles of it. The counters, and what must hold:
 * - Patches of the control shader: exact. They count "once for each patch for
 *   which a tessellation control shader is invoked", so also a patch that the
 *   tessellator then discards.
 * - Input primitives: exact, the patches again. No patch is incomplete.
 * - Vertex shader invocations: at least one for each vertex and instance. The
 *   driver may or may not reuse the result for an index that comes twice.
 * - Evaluation shader invocations: at least one for each vertex from the
 *   tessellator. A discarded patch has none.
 * - Clipping invocations: at least one for each triangle from the tessellator.
 *   A driver that renders the tiles in several passes may count more.
 * A draw without instances has nothing to count, so all of them are 0.
 *
 * The specification lets rendering in several passes change any counter. The
 * first two are exact because this driver counts them ahead of the render, once
 * per draw.
 *
 * The no-op DRM shim runs nothing, so --shim stops after vkEndCommandBuffer.
 *
 * Usage: hk-vulkan-patch-statistics [--shim]
 * Prints the GPU and the driver build, what the driver supports, a line for
 * each case, then "pass" or "FAIL".
 * Exit status 0 = pass, 1 = fail, wrong arguments or no Vulkan driver at all,
 * 77 = no Apple GPU, or not supported on it (1 with --shim).
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_patch_statistics_vert.spv.h"
#include "hk_vulkan_patch_statistics_tesc.spv.h"
#include "hk_vulkan_patch_statistics_tese.spv.h"
#include "hk_vulkan_patch_statistics_frag.spv.h"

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
#define FORMAT        VK_FORMAT_R8G8B8A8_UNORM
#define TIMEOUT_NS    UINT64_C(20000000000)

/* In the order of the bits, which is the order of the results. */
enum counter {
   INPUT_PRIMITIVES,
   VERTEX_INVOCATIONS,
   CLIPPING_INVOCATIONS,
   PATCHES,
   EVALUATION_INVOCATIONS,
   COUNTERS,
};
#define STATISTICS                                                             \
   (VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |                \
    VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |                \
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |                     \
    VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT |      \
    VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT)

static const struct {
   const char *name;
   bool exact; /* Otherwise the driver may count more. */
} counters[COUNTERS] = {
   [INPUT_PRIMITIVES] = {"input primitives", true},
   [VERTEX_INVOCATIONS] = {"vertex shader invocations"},
   [CLIPPING_INVOCATIONS] = {"clipping invocations"},
   [PATCHES] = {"patches", true},
   [EVALUATION_INVOCATIONS] = {"evaluation shader invocations"},
};

/* Four patches of six vertices. */
static const uint32_t indices[] = {0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5};

/* What the draws read. */
struct data {
   uint32_t indices[ARRAY_SIZE(indices)];
   VkDrawIndirectCommand single, count[3];
   uint32_t draw_count;
};

#define DRAW_DIRECT   (1u << 0)
#define DRAW_INDEXED  (1u << 1)
#define DRAW_INDIRECT (1u << 2)
#define DRAW_COUNT    (1u << 3) /* Three records, but the buffer says 2. */

/* Patches and vertices are those of one instance, and each vertex counts once,
 * however many indices name it. */
static const struct test_case {
   const char *name;
   uint32_t draws, patches, vertices;
   uint32_t discarded; /* Patches with an outer level of 0. */
   bool secondary;     /* Draw in a secondary command buffer. */
   bool empty;         /* Draw without instances too. */
} cases[] = {
   {"direct", DRAW_DIRECT, 5, 15},
   {"direct, 2 of 5 patches discarded", DRAW_DIRECT, 5, 15, .discarded = 2},
   {"direct, secondary command buffer", DRAW_DIRECT, 5, 15, .secondary = true},
   {"indexed", DRAW_INDEXED, 4, 6},
   {"indirect", DRAW_INDIRECT, 5, 15, .empty = true},
   {"indirect with a count buffer", DRAW_COUNT, 5, 15},
   {"direct, then indirect", DRAW_DIRECT | DRAW_INDIRECT, 10, 30},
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
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev,
                          &(VkMemoryAllocateInfo){
                             .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .allocationSize = req->size,
                             .memoryTypeIndex = type,
                          },
                          NULL, &memory));
   return memory;
}

/* The buffer with what the draws read, mapped. */
static VkBuffer
create_data(struct data **map)
{
   VkBuffer buffer;
   CHECK(vkCreateBuffer(dev,
                        &(VkBufferCreateInfo){
                           .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = sizeof(struct data),
                           .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                        },
                        NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   const VkDeviceMemory memory =
      allocate(&req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, buffer, memory, 0));
   void *address;
   CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &address));
   *map = address;
   return buffer;
}

static VkImage
create_target(VkImageView *view)
{
   VkImage image;
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = FORMAT,
                          .extent = {SIZE, SIZE, 1},
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                       },
                       NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   CHECK(vkBindImageMemory(dev, image, allocate(&req, 0), 0));
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = FORMAT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      NULL, view));
   return image;
}

static VkPipeline
create_pipeline(VkPipelineLayout layout)
{
   static const struct {
      VkShaderStageFlagBits stage;
      const uint32_t *code;
      size_t size;
   } shaders[] = {
      {VK_SHADER_STAGE_VERTEX_BIT, vert_spv, sizeof(vert_spv)},
      {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, tesc_spv, sizeof(tesc_spv)},
      {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, tese_spv, sizeof(tese_spv)},
      {VK_SHADER_STAGE_FRAGMENT_BIT, frag_spv, sizeof(frag_spv)},
   };
   VkPipelineShaderStageCreateInfo stages[ARRAY_SIZE(shaders)];
   for (unsigned i = 0; i < ARRAY_SIZE(shaders); ++i) {
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = shaders[i].stage,
         .pName = "main",
      };
      CHECK(vkCreateShaderModule(
         dev,
         &(VkShaderModuleCreateInfo){
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = shaders[i].size,
            .pCode = shaders[i].code,
         },
         NULL, &stages[i].module));
   }

   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
   };
   const VkPipelineTessellationStateCreateInfo tessellation = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
      .patchControlPoints = 3,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo viewports = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo blending = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   VkPipeline pipeline;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &rendering,
         .stageCount = ARRAY_SIZE(stages),
         .pStages = stages,
         .pVertexInputState = &vertex_input,
         .pInputAssemblyState = &input_assembly,
         .pTessellationState = &tessellation,
         .pViewportState = &viewports,
         .pRasterizationState = &rasterization,
         .pMultisampleState = &multisample,
         .pColorBlendState = &blending,
         .layout = layout,
      },
      NULL, &pipeline));
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      vkDestroyShaderModule(dev, stages[i].module, NULL);
   return pipeline;
}

static VkCommandBuffer
create_command_buffer(VkCommandPool pool, VkCommandBufferLevel level)
{
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = level,
         .commandBufferCount = 1,
      },
      &cmd));
   return cmd;
}

static void
begin_secondary(VkCommandBuffer cmd)
{
   const VkFormat format = FORMAT;
   const VkCommandBufferInheritanceRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
              .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
              .pInheritanceInfo =
                 &(VkCommandBufferInheritanceInfo){
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
                    .pNext = &rendering,
                    .pipelineStatistics = STATISTICS,
                 },
           }));
}

static void
record_draws(VkCommandBuffer cmd, const struct test_case *t, uint32_t instances,
             VkPipelineLayout layout, VkPipeline pipeline, VkBuffer buffer)
{
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                      sizeof(t->discarded), &t->discarded);
   if (t->draws & DRAW_DIRECT)
      vkCmdDraw(cmd, 15, instances, 0, 0);
   if (t->draws & DRAW_INDEXED) {
      vkCmdBindIndexBuffer(cmd, buffer, offsetof(struct data, indices),
                           VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, ARRAY_SIZE(indices), instances, 0, 0, 0);
   }
   if (t->draws & DRAW_INDIRECT) {
      vkCmdDrawIndirect(cmd, buffer, offsetof(struct data, single), 1,
                        sizeof(VkDrawIndirectCommand));
   }
   if (t->draws & DRAW_COUNT) {
      vkCmdDrawIndirectCount(cmd, buffer, offsetof(struct data, count), buffer,
                             offsetof(struct data, draw_count), 3,
                             sizeof(VkDrawIndirectCommand));
   }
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

/* Print "ok", or FAIL and each counter that is wrong. */
static bool
check_results(const uint64_t *got, const struct test_case *t,
              uint32_t instances)
{
   const uint64_t patches = (uint64_t)t->patches * instances;
   const uint64_t kept = (uint64_t)(t->patches - t->discarded) * instances;
   const uint64_t want[COUNTERS] = {
      [INPUT_PRIMITIVES] = patches,
      [VERTEX_INVOCATIONS] = (uint64_t)t->vertices * instances,
      [CLIPPING_INVOCATIONS] = 6 * kept,
      [PATCHES] = patches,
      [EVALUATION_INVOCATIONS] = 7 * kept,
   };
   bool ok = true;
   for (unsigned i = 0; i < COUNTERS; ++i) {
      const bool exact = counters[i].exact || !want[i];
      if (exact ? got[i] == want[i] : got[i] >= want[i])
         continue;
      printf("%s, %s %" PRIu64 " instead of %s%" PRIu64, ok ? "FAIL" : "",
             counters[i].name, got[i], exact ? "" : "at least ", want[i]);
      ok = false;
   }
   printf("%s\n", ok ? "ok" : "");
   return ok;
}

static VkPhysicalDevice
find_apple_gpu(VkInstance instance)
{
   VkPhysicalDevice devices[16];
   uint32_t n = ARRAY_SIZE(devices);
   if (vkEnumeratePhysicalDevices(instance, &n, devices) < 0)
      return VK_NULL_HANDLE;
   for (uint32_t i = 0; i < n; ++i) {
      VkPhysicalDeviceProperties props;
      vkGetPhysicalDeviceProperties(devices[i], &props);
      if (props.vendorID == 0x106b)
         return devices[i];
   }
   return VK_NULL_HANDLE;
}

static bool
supported(void)
{
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vk12,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   VkPhysicalDeviceDriverProperties driver = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &driver,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props);
   printf("%s, %s\n", props.properties.deviceName, driver.driverInfo);
   printf("tessellation %u, pipeline statistics %u, inherited queries %u, "
          "indirect count %u\n",
          features.features.tessellationShader,
          features.features.pipelineStatisticsQuery,
          features.features.inheritedQueries, vk12.drawIndirectCount);
   return features.features.tessellationShader &&
          features.features.pipelineStatisticsQuery &&
          features.features.inheritedQueries && vk12.drawIndirectCount;
}

int
main(int argc, char **argv)
{
   const bool shim = argc == 2 && !strcmp(argv[1], "--shim");
   if (argc > 1 && !shim) {
      printf("Usage: hk-vulkan-patch-statistics [--shim]\n");
      return 1;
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
   pdev = find_apple_gpu(instance);
   if (!pdev) {
      printf("no Apple GPU\n");
      return shim ? 1 : 77;
   }
   if (!supported()) {
      printf("not supported\n");
      return shim ? 1 : 77;
   }

   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .drawIndirectCount = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &vk12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &vk13,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 1,
               .pQueuePriorities = &(float){1},
            },
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .tessellationShader = VK_TRUE,
               .pipelineStatisticsQuery = VK_TRUE,
               .inheritedQueries = VK_TRUE,
            },
      },
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      },
      NULL, &pool));
   const VkCommandBuffer cmd =
      create_command_buffer(pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   const VkCommandBuffer secondary =
      create_command_buffer(pool, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
   VkQueryPool query;
   CHECK(vkCreateQueryPool(dev,
                           &(VkQueryPoolCreateInfo){
                              .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                              .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
                              .queryCount = 1,
                              .pipelineStatistics = STATISTICS,
                           },
                           NULL, &query));

   VkImageView view;
   const VkImage image = create_target(&view);
   struct data *map;
   const VkBuffer buffer = create_data(&map);
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(cases[0].discarded)},
      },
      NULL, &layout));
   const VkPipeline pipeline = create_pipeline(layout);

   static const uint32_t instance_counts[] = {1, 3, 0};
   unsigned failed = 0;
   for (unsigned n = 0; n < ARRAY_SIZE(cases) * ARRAY_SIZE(instance_counts);
        ++n) {
      const struct test_case *t = &cases[n / ARRAY_SIZE(instance_counts)];
      const uint32_t instances =
         instance_counts[n % ARRAY_SIZE(instance_counts)];
      if (!instances && !t->empty)
         continue;
      printf("%s, %u instance%s: ", t->name, instances,
             instances == 1 ? "" : "s");
      fflush(stdout);

      *map = (struct data){
         .single = {15, instances, 0, 0},
         .count = {{9, instances, 0, 0}, {6, instances, 9, 0},
                   {21, instances, 15, 0}},
         .draw_count = 2,
      };
      memcpy(map->indices, indices, sizeof(indices));

      if (t->secondary) {
         begin_secondary(secondary);
         record_draws(secondary, t, instances, layout, pipeline, buffer);
         CHECK(vkEndCommandBuffer(secondary));
      }
      CHECK(vkBeginCommandBuffer(
         cmd, &(VkCommandBufferBeginInfo){
                 .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
              }));
      vkCmdPipelineBarrier2(
         cmd,
         &(VkDependencyInfo){
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers =
               &(VkImageMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                  .dstStageMask =
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                  .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                  .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                  .image = image,
                  .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
               },
         });
      vkCmdResetQueryPool(cmd, query, 0, 1);
      /* A pass whose draws are in a secondary command buffer cannot begin a
       * query, so it begins before. A query may also count what clears, loads
       * or stores the target. The pass does none of them. */
      vkCmdBeginQuery(cmd, query, 0, 0);
      vkCmdBeginRendering(
         cmd,
         &(VkRenderingInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = t->secondary
                        ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT
                        : 0,
            .renderArea = {{0, 0}, {SIZE, SIZE}},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments =
               &(VkRenderingAttachmentInfo){
                  .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                  .imageView = view,
                  .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                  .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                  .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
               },
         });
      if (t->secondary)
         vkCmdExecuteCommands(cmd, 1, &secondary);
      else
         record_draws(cmd, t, instances, layout, pipeline, buffer);
      vkCmdEndRendering(cmd);
      vkCmdEndQuery(cmd, query, 0);

      const VkResult result = vkEndCommandBuffer(cmd);
      bool ok = result == VK_SUCCESS;
      if (!ok) {
         printf("FAIL, vkEndCommandBuffer returned %d\n", result);
      } else if (shim) {
         printf("recorded\n");
      } else {
         submit(queue, cmd);
         uint64_t got[COUNTERS];
         CHECK(vkGetQueryPoolResults(dev, query, 0, 1, sizeof(got), got,
                                     sizeof(got), VK_QUERY_RESULT_64_BIT));
         ok = check_results(got, t, instances);
      }
      failed += !ok;
   }

   printf("%s\n", failed ? "FAIL" : "pass");
   return failed != 0;
}
