/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A draw with rasterizer discard runs its vertex shader for what it writes to
 * memory and does nothing else: it writes no colour, depth or stencil, runs no
 * fragment shader, and no sample of it passes an occlusion query. The queries
 * for the stages ahead of the rasterizer count it like any other draw.
 *
 * Each pass has two draws, of which the first, the second or both are
 * discarded, with and without a depth and a stencil test. The vertex shader
 * writes nothing, stores to a buffer or captures transform feedback, or a mesh
 * shader takes its place and stores to a buffer. The fragment shader is
 * absent, writes a colour, or also counts its invocations in a buffer, the
 * last one with and without blending, and with a colour from the primitive's ID
 * or from an output that the mesh shader writes for the primitive. The driver
 * has to enable both next to the discard. The draws either have one half of the
 * target and one query each, or share the whole target and one query, so that
 * nothing but the discard changes between them. Without a mesh shader, each
 * pass also runs with the queries for pipeline statistics, generated
 * primitives and transform feedback.
 *
 * Two more kinds of pass record the draws in another way. In one, each draw is
 * recorded three times, first with nothing changed in between and then with
 * the other front face, which the driver can answer with less than the whole
 * state. In the other, each draw comes from vkCmdDrawIndirectCount with two
 * records, of which the first is empty.
 *
 * The no-op DRM shim draws nothing. With --shim the test only records and
 * submits the passes. Its stream check cannot read two kinds of draw: it does
 * not know the commands of mesh shaders, and the GPU writes the commands of
 * counted draws. --stream leaves both out.
 *
 * Usage: hk-vulkan-discard-side-effects [--shim [--stream]]
 * Exit status 0 = pass, 1 = fail, 77 = not supported on this device.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_discard_side_effects_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL line %d: %s = %d\n", __LINE__, #call, r_);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE         64
#define COLOR_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define ZS_FORMAT    VK_FORMAT_D32_SFLOAT_S8_UINT

enum vertex_writes { PLAIN, STORE, CAPTURE, MESH, NUM_VERTEX_WRITES };
static const char *const vertex_name[] = {
   "nothing", "a buffer", "transform feedback", "a buffer in a mesh shader"};

enum fragment {
   NONE,
   COLOR,
   COUNT,
   COUNT_AND_BLEND,
   COUNT_AND_PRIMITIVE,
   NUM_FRAGMENT
};
static const char *const fragment_name[] = {
   "none", "writes a colour", "writes a colour and a buffer",
   "blends a colour and writes a buffer",
   "writes the primitive's colour and a buffer"};

enum recorded { ONCE, REPEATED, COUNTED, NUM_RECORDED };
static const char *const recorded_name[] = {"once", "three times",
                                            "with an indirect count"};

static const char *const discarded_name[] = {"", "draw 0", "draw 1",
                                             "both draws"};

/* What the queries for the stages ahead of the rasterizer count, and the
 * invocations of the fragment shader. */
enum statistic {
   VERTICES,
   PRIMITIVES,
   VERTEX_SHADERS,
   FRAGMENT_SHADERS,
   GENERATED,
   CAPTURED,
   CAPTURE_NEEDED,
   NUM_STATISTICS
};
static const char *const statistic_name[] = {
   "vertices",  "primitives", "vertex shaders",   "fragment shaders",
   "generated", "captured",   "needed to capture"};

/* What the GPU writes, in one mapped buffer. The two entries at the end are
 * for the two draws. */
struct result {
   uint32_t color[SIZE][SIZE];
   float depth[SIZE][SIZE];
   uint8_t stencil[SIZE][SIZE];
   uint32_t values[2][3];
   uint32_t fragments[2];
   /* Read by the GPU: the records and the count of a counted draw. */
   uint32_t records[2][4];
   uint32_t count;
};

struct push {
   VkDeviceAddress values, fragments;
};

static VkDevice dev;

static VkDeviceMemory
allocate(VkPhysicalDevice pdev, const VkMemoryRequirements *req,
         VkMemoryPropertyFlags flags, VkMemoryAllocateFlags allocate_flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req->memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags))
      ++type;
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext =
            &(VkMemoryAllocateFlagsInfo){
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
               .flags = allocate_flags,
            },
         .allocationSize = req->size,
         .memoryTypeIndex = type,
      },
      NULL, &mem));
   return mem;
}

static VkShaderModule
module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &m));
   return m;
}
#define MODULE(name) module(name, sizeof(name))

static VkPipeline
pipeline(VkPipelineLayout layout, VkShaderModule vert, VkShaderModule frag,
         bool blend, bool mesh)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = mesh ? VK_SHADER_STAGE_MESH_BIT_EXT
                       : VK_SHADER_STAGE_VERTEX_BIT,
         .module = vert,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = frag,
         .pName = "main",
      },
   };
   const VkStencilOpState replace = {
      .failOp = VK_STENCIL_OP_REPLACE,
      .passOp = VK_STENCIL_OP_REPLACE,
      .depthFailOp = VK_STENCIL_OP_REPLACE,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 1,
   };
   const VkDynamicState dynamic[] = {
      VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
      VK_DYNAMIC_STATE_FRONT_FACE,
      VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
      VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
   };
   VkPipeline p;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkPipelineRenderingCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .colorAttachmentCount = 1,
               .pColorAttachmentFormats = &(VkFormat){COLOR_FORMAT},
               .depthAttachmentFormat = ZS_FORMAT,
               .stencilAttachmentFormat = ZS_FORMAT,
            },
         .stageCount = frag ? 2 : 1,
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
            },
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .cullMode = VK_CULL_MODE_NONE,
               .lineWidth = 1,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            },
         .pDepthStencilState =
            &(VkPipelineDepthStencilStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthWriteEnable = true,
               .depthCompareOp = VK_COMPARE_OP_LESS,
               .front = replace,
               .back = replace,
            },
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .attachmentCount = 1,
               .pAttachments =
                  &(VkPipelineColorBlendAttachmentState){
                     .blendEnable = blend,
                     .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
                     .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
                     .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                     .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                     .colorWriteMask = frag ? 0xf : 0,
                  },
            },
         .pDynamicState =
            &(VkPipelineDynamicStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
               .dynamicStateCount = sizeof(dynamic) / sizeof(dynamic[0]),
               .pDynamicStates = dynamic,
            },
         .layout = layout,
      },
      NULL, &p));
   return p;
}

static VkImage
image(VkPhysicalDevice pdev, VkFormat format, VkImageUsageFlags usage,
      VkImageAspectFlags aspects, VkImageView *view)
{
   VkImage img;
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = format,
                          .extent = {SIZE, SIZE, 1},
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                       },
                       NULL, &img));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, img, &req);
   CHECK(vkBindImageMemory(dev, img, allocate(pdev, &req, 0, 0), 0));
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = format,
         .subresourceRange = {aspects, 0, 1, 0, 1},
      },
      NULL, view));
   return img;
}

static VkQueryPool
query_pool(VkQueryType type, VkQueryPipelineStatisticFlags statistics)
{
   VkQueryPool pool;
   CHECK(vkCreateQueryPool(dev,
                           &(VkQueryPoolCreateInfo){
                              .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                              .queryType = type,
                              .queryCount = 2,
                              .pipelineStatistics = statistics,
                           },
                           NULL, &pool));
   return pool;
}

/* The two queries of a pool, or the first one if the draws share it. */
static void
query_results(VkQueryPool pool, bool shared, unsigned count, uint64_t *results,
              size_t stride)
{
   CHECK(vkGetQueryPoolResults(
      dev, pool, 0, shared ? 1 : 2, stride + count * sizeof(uint64_t), results,
      stride, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");
   const bool stream = argc > 2 && !strcmp(argv[2], "--stream");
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
   uint32_t n = 1;
   VkPhysicalDevice pdev;
   if (vkEnumeratePhysicalDevices(instance, &n, &pdev) < 0 || !n)
      return 77;

   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT generated = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = &generated,
   };
   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .pNext = &mesh,
   };
   VkPhysicalDeviceVulkan12Features features12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &xfb,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &features12,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   VkFormatProperties format;
   vkGetPhysicalDeviceFormatProperties(pdev, ZS_FORMAT, &format);
   /* The query counts discarded draws only with the second feature. */
   const bool generates = generated.primitivesGeneratedQuery &&
                          generated.primitivesGeneratedQueryWithRasterizerDiscard;
   const bool counts = features.features.pipelineStatisticsQuery;
   /* A fragment shader can read the primitive's ID only with this feature. */
   const bool primitive_id = features.features.geometryShader;
   if (stream)
      mesh.meshShader = false;
   const bool counted = !stream && features12.drawIndirectCount &&
                        features.features.multiDrawIndirect;
   printf("%s: transform feedback %u, mesh shader %u, pipeline statistics %u, "
          "generated primitives %u, primitive ID %u, counted draws %u\n",
          props.deviceName, xfb.transformFeedback, mesh.meshShader, counts,
          generates, primitive_id, counted);
   if (!features.features.vertexPipelineStoresAndAtomics ||
       !features.features.fragmentStoresAndAtomics ||
       !features.features.occlusionQueryPrecise ||
       !(format.optimalTilingFeatures &
         VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
      return 77;

   const char *extensions[3];
   uint32_t num_extensions = 0;
   void *chain = NULL;
   if (xfb.transformFeedback) {
      xfb.geometryStreams = false;
      xfb.pNext = chain;
      chain = &xfb;
      extensions[num_extensions++] = VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME;
   }
   if (mesh.meshShader) {
      mesh = (VkPhysicalDeviceMeshShaderFeaturesEXT){
         .sType = mesh.sType,
         .pNext = chain,
         .meshShader = true,
      };
      chain = &mesh;
      extensions[num_extensions++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;
   }
   if (generates) {
      generated.primitivesGeneratedQueryWithNonZeroStreams = false;
      generated.pNext = chain;
      chain = &generated;
      extensions[num_extensions++] =
         VK_EXT_PRIMITIVES_GENERATED_QUERY_EXTENSION_NAME;
   }
   const VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = chain,
      .drawIndirectCount = counted,
      .bufferDeviceAddress = true,
   };
   const VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = (void *)&v12,
      .dynamicRendering = true,
      .synchronization2 = true,
      .maintenance4 = true,
   };
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &v13,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 1,
               .pQueuePriorities = &(float){1},
            },
         .enabledExtensionCount = num_extensions,
         .ppEnabledExtensionNames = extensions,
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .geometryShader = primitive_id,
               .multiDrawIndirect = counted,
               .occlusionQueryPrecise = true,
               .pipelineStatisticsQuery = counts,
               .vertexPipelineStoresAndAtomics = true,
               .fragmentStoresAndAtomics = true,
            },
      },
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);
#define PROC(name) PFN_##name name = (PFN_##name)vkGetDeviceProcAddr(dev, #name)
   PROC(vkCmdBindTransformFeedbackBuffersEXT);
   PROC(vkCmdBeginTransformFeedbackEXT);
   PROC(vkCmdEndTransformFeedbackEXT);
   PROC(vkCmdDrawMeshTasksEXT);
   PROC(vkCmdDrawMeshTasksIndirectCountEXT);

   VkImageView color_view, zs_view;
   const VkImageAspectFlags zs_aspects =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   const VkImage color =
      image(pdev, COLOR_FORMAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &color_view);
   const VkImage zs =
      image(pdev, ZS_FORMAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            zs_aspects, &zs_view);

   VkBuffer buffer;
   CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sizeof(struct result),
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                  (xfb.transformFeedback
                      ? VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT
                      : 0),
      },
      NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   VkDeviceMemory mem = allocate(pdev, &req,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT);
   CHECK(vkBindBufferMemory(dev, buffer, mem, 0));
   struct result *result;
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&result));
   const VkDeviceAddress address = vkGetBufferDeviceAddress(
      dev, &(VkBufferDeviceAddressInfo){
              .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
              .buffer = buffer,
           });

   const VkQueryPool queries = query_pool(VK_QUERY_TYPE_OCCLUSION, 0);
   /* In the order of enum statistic. */
   const VkQueryPool statistics_queries =
      counts ? query_pool(
                  VK_QUERY_TYPE_PIPELINE_STATISTICS,
                  VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
                     VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
                     VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
                     VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT)
             : VK_NULL_HANDLE;
   const VkQueryPool generated_queries =
      generates ? query_pool(VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT, 0)
                : VK_NULL_HANDLE;
   const VkQueryPool capture_queries =
      xfb.transformFeedback
         ? query_pool(VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT, 0)
         : VK_NULL_HANDLE;
   const VkShaderStageFlags stages =
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
      (mesh.meshShader ? VK_SHADER_STAGE_MESH_BIT_EXT : 0);
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){stages, 0, sizeof(struct push)},
      },
      NULL, &layout));
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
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

   const VkShaderModule verts[] = {MODULE(discard_vert),
                                   MODULE(discard_vert_store),
                                   MODULE(discard_vert_capture),
                                   mesh.meshShader ? MODULE(discard_mesh)
                                                   : VK_NULL_HANDLE};
   const VkShaderModule count = MODULE(discard_frag_store);
   const VkShaderModule frags[] = {
      VK_NULL_HANDLE, MODULE(discard_frag), count, count,
      primitive_id ? MODULE(discard_frag_primitive_id) : VK_NULL_HANDLE};
   const VkShaderModule mesh_primitive =
      mesh.meshShader ? MODULE(discard_mesh_primitive) : VK_NULL_HANDLE;
   const VkShaderModule frag_primitive =
      mesh.meshShader ? MODULE(discard_frag_primitive_output) : VK_NULL_HANDLE;
   unsigned passes = 0, failures = 0;

   for (unsigned v = 0; v < NUM_VERTEX_WRITES * NUM_FRAGMENT; ++v) {
      const enum vertex_writes writes = v / NUM_FRAGMENT;
      const enum fragment fragment = v % NUM_FRAGMENT;
      if ((writes == CAPTURE && !xfb.transformFeedback) ||
          (writes == MESH && !mesh.meshShader) ||
          (fragment == COUNT_AND_PRIMITIVE && writes != MESH && !primitive_id))
         continue;

      const bool output = fragment == COUNT_AND_PRIMITIVE && writes == MESH;
      const VkPipeline pipe =
         pipeline(layout, output ? mesh_primitive : verts[writes],
                  output ? frag_primitive : frags[fragment],
                  fragment == COUNT_AND_BLEND, writes == MESH);

      /* 24 passes for each way to record the draws, then 24 with the queries
       * for statistics. */
      for (unsigned variant = 0; variant < 24 * (NUM_RECORDED + 1); ++variant) {
         const bool with_statistics = variant >= 24 * NUM_RECORDED;
         const enum recorded recorded = with_statistics ? ONCE : variant / 24;
         const bool depth = variant & 1, stencil = variant & 2;
         /* The draws differ in nothing but the discard. */
         const bool shared = variant & 4;
         /* A bit for each draw. */
         const unsigned discarded = 1 + (variant >> 3) % 3;
         /* What is captured is as large as one draw. */
         if ((with_statistics && (writes == MESH || (!counts && !generates))) ||
             (recorded == REPEATED && writes == CAPTURE) ||
             (recorded == COUNTED && !counted))
            continue;

         const VkQueryPool counters[] = {
            queries,
            with_statistics ? statistics_queries : VK_NULL_HANDLE,
            with_statistics ? generated_queries : VK_NULL_HANDLE,
            with_statistics && writes == CAPTURE ? capture_queries
                                                 : VK_NULL_HANDLE,
         };

         memset(result, 0, sizeof(*result));
         /* The first record draws nothing: no vertices, no mesh workgroups. */
         const uint32_t record[] = {writes == MESH ? 1 : 3, 1, writes == MESH,
                                    0};
         memcpy(result->records[1], record, sizeof(record));
         result->records[0][1] = 1;
         result->records[0][2] = writes == MESH;
         result->count = 2;
         CHECK(vkResetCommandBuffer(cmd, 0));
         CHECK(vkBeginCommandBuffer(
            cmd, &(VkCommandBufferBeginInfo){
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                 }));
         VkImageMemoryBarrier2 barriers[2];
         for (unsigned i = 0; i < 2; ++i) {
            barriers[i] = (VkImageMemoryBarrier2){
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               .dstAccessMask =
                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
               .image = i ? zs : color,
               .subresourceRange = {i ? zs_aspects : VK_IMAGE_ASPECT_COLOR_BIT,
                                    0, 1, 0, 1},
            };
         }
         const VkDependencyInfo dependency = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 2,
            .pImageMemoryBarriers = barriers,
         };
         vkCmdPipelineBarrier2(cmd, &dependency);
         for (unsigned i = 0; i < 4; ++i) {
            if (counters[i])
               vkCmdResetQueryPool(cmd, counters[i], 0, 2);
         }
         const VkRenderingAttachmentInfo color_attachment = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = color_view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         const VkRenderingAttachmentInfo zs_attachment = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = zs_view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.depthStencil = {1, 0},
         };
         vkCmdBeginRendering(cmd,
                             &(VkRenderingInfo){
                                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                                .renderArea = {{0, 0}, {SIZE, SIZE}},
                                .layerCount = 1,
                                .colorAttachmentCount = 1,
                                .pColorAttachments = &color_attachment,
                                .pDepthAttachment = &zs_attachment,
                                .pStencilAttachment = &zs_attachment,
                             });
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
         vkCmdSetDepthTestEnable(cmd, depth);
         vkCmdSetStencilTestEnable(cmd, stencil);
         const VkFrontFace faces[] = {VK_FRONT_FACE_COUNTER_CLOCKWISE,
                                      VK_FRONT_FACE_CLOCKWISE};
         bool clockwise = discarded == 2;
         vkCmdSetFrontFace(cmd, faces[clockwise]);
         for (unsigned draw = 0; draw < 2; ++draw) {
            const bool first = !shared || draw == 0;
            const bool last = !shared || draw == 1;
            if (first) {
               const VkDeviceSize offset =
                  offsetof(struct result, values) + draw * sizeof(uint32_t[3]);
               const VkDeviceSize size =
                  shared ? sizeof(uint32_t[2][3]) : sizeof(uint32_t[3]);
               const struct push push = {
                  .values = address + offset,
                  .fragments = address + offsetof(struct result, fragments) +
                               draw * sizeof(uint32_t),
               };
               const VkRect2D scissor = {
                  {draw * SIZE / 2, 0}, {shared ? SIZE : SIZE / 2, SIZE}};
               vkCmdSetScissor(cmd, 0, 1, &scissor);
               vkCmdPushConstants(cmd, layout, stages, 0, sizeof(push), &push);
               for (unsigned i = 0; i < 4; ++i) {
                  if (counters[i])
                     vkCmdBeginQuery(cmd, counters[i], draw,
                                     i ? 0 : VK_QUERY_CONTROL_PRECISE_BIT);
               }
               if (writes == CAPTURE) {
                  vkCmdBindTransformFeedbackBuffersEXT(cmd, 0, 1, &buffer,
                                                       &offset, &size);
                  vkCmdBeginTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
               }
            }
            vkCmdSetRasterizerDiscardEnable(cmd, (discarded >> draw) & 1);
            const VkDeviceSize records = offsetof(struct result, records);
            const VkDeviceSize count_offset = offsetof(struct result, count);
            const uint32_t stride = sizeof(result->records[0]);
            for (unsigned i = 0; i < (recorded == REPEATED ? 3 : 1); ++i) {
               if (i == 2) {
                  clockwise = !clockwise;
                  vkCmdSetFrontFace(cmd, faces[clockwise]);
               }
               if (recorded == COUNTED && writes == MESH)
                  vkCmdDrawMeshTasksIndirectCountEXT(
                     cmd, buffer, records, buffer, count_offset, 2, stride);
               else if (recorded == COUNTED)
                  vkCmdDrawIndirectCount(cmd, buffer, records, buffer,
                                         count_offset, 2, stride);
               else if (writes == MESH)
                  vkCmdDrawMeshTasksEXT(cmd, 1, 1, 1);
               else
                  vkCmdDraw(cmd, 3, 1, 0, 0);
            }
            if (last) {
               if (writes == CAPTURE)
                  vkCmdEndTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
               for (unsigned i = 0; i < 4; ++i) {
                  if (counters[i])
                     vkCmdEndQuery(cmd, counters[i], shared ? 0 : draw);
               }
            }
         }
         vkCmdEndRendering(cmd);
         barriers[0].oldLayout = barriers[1].oldLayout =
            VK_IMAGE_LAYOUT_GENERAL;
         vkCmdPipelineBarrier2(cmd, &dependency);
         const struct {
            VkImage image;
            VkImageAspectFlags aspect;
            VkDeviceSize offset;
         } copies[] = {
            {color, VK_IMAGE_ASPECT_COLOR_BIT, offsetof(struct result, color)},
            {zs, VK_IMAGE_ASPECT_DEPTH_BIT, offsetof(struct result, depth)},
            {zs, VK_IMAGE_ASPECT_STENCIL_BIT,
             offsetof(struct result, stencil)},
         };
         for (unsigned i = 0; i < 3; ++i) {
            vkCmdCopyImageToBuffer(
               cmd, copies[i].image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1,
               &(VkBufferImageCopy){
                  .bufferOffset = copies[i].offset,
                  .imageSubresource = {copies[i].aspect, 0, 0, 1},
                  .imageExtent = {SIZE, SIZE, 1},
               });
         }
         vkCmdPipelineBarrier2(
            cmd, &(VkDependencyInfo){
                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .memoryBarrierCount = 1,
                    .pMemoryBarriers =
                       &(VkMemoryBarrier2){
                          .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                          .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                          .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                          .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                       },
                 });
         CHECK(vkEndCommandBuffer(cmd));
         CHECK(vkQueueSubmit(queue, 1,
                             &(VkSubmitInfo){
                                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                .commandBufferCount = 1,
                                .pCommandBuffers = &cmd,
                             },
                             VK_NULL_HANDLE));
         CHECK(vkQueueWaitIdle(queue));
         ++passes;
         if (shim)
            continue;

         /* The left and the right half, and what belongs to their draws. */
         uint64_t samples[2] = {0}, statistics[2][NUM_STATISTICS] = {0};
         query_results(queries, shared, 1, samples, sizeof(samples[0]));
         const unsigned at[] = {0, VERTICES, GENERATED, CAPTURED, NUM_STATISTICS};
         for (unsigned i = 1; i < 4; ++i) {
            if (counters[i])
               query_results(counters[i], shared, at[i + 1] - at[i],
                             &statistics[0][at[i]], sizeof(statistics[0]));
         }
         bool failed = false;
         char what[2048];
         int length = 0;
         for (unsigned half = 0; half < 2; ++half) {
            const bool drawn =
               shared ? discarded != 3 : !((discarded >> half) & 1);
            /* The fragment shader runs for each time the draw is recorded. The
             * depth test lets only the first one through. */
            const unsigned times = recorded == REPEATED ? 3 : 1;
            const unsigned passing = depth ? 1 : times;
            /* 0.2 in each channel, which blending adds up. */
            const uint32_t want_color =
               drawn && fragment != NONE
                  ? 0x33333333 * (fragment == COUNT_AND_BLEND ? passing : 1)
                  : 0;
            const float want_depth = drawn && depth ? 0.25f : 1.0f;
            const uint8_t want_stencil = drawn && stencil;
            /* Both draws count in the first entry if they share it. */
            const uint32_t want_area = shared ? (half ? 0 : drawn * SIZE * SIZE)
                                              : drawn * SIZE * SIZE / 2;
            const uint32_t want_samples = want_area * passing;
            const uint32_t want_fragments =
               fragment >= COUNT ? want_area * times : 0;
            const bool wrote =
               writes == CAPTURE || (writes != PLAIN && !(shared && half));
            /* The draws that this entry of the queries counts. */
            const unsigned draws = shared ? (half ? 0 : 2) : 1;
            const uint64_t want_statistics[] = {
               [VERTICES] = 3 * draws,
               [PRIMITIVES] = draws,
               [VERTEX_SHADERS] = 3 * draws,
               [FRAGMENT_SHADERS] = fragment != NONE ? want_area : 0,
               [GENERATED] = draws,
               [CAPTURED] = draws,
               [CAPTURE_NEEDED] = draws,
            };
            unsigned colors = 0, depths = 0, stencils = 0, values = 0;
            for (unsigned y = 0; y < SIZE; ++y) {
               for (unsigned x = half * SIZE / 2; x < (half + 1) * SIZE / 2;
                    ++x) {
                  colors += result->color[y][x] != want_color;
                  depths += result->depth[y][x] != want_depth;
                  stencils += result->stencil[y][x] != want_stencil;
               }
            }
            for (unsigned i = 0; i < 3; ++i)
               values += result->values[half][i] != (wrote ? i + 1 : 0);
            failed |= colors || depths || stencils || values ||
                      samples[half] != want_samples ||
                      result->fragments[half] != want_fragments;
            for (unsigned i = 1; i < 4; ++i) {
               for (unsigned j = at[i]; counters[i] && j < at[i + 1]; ++j) {
                  const uint64_t got = statistics[half][j];
                  if (got == want_statistics[j])
                     continue;
                  failed = true;
                  length += snprintf(
                     what + length, sizeof(what) - length,
                     "   %s: %s: %u, not %u\n", half ? "right" : "left ",
                     statistic_name[j], (unsigned)got,
                     (unsigned)want_statistics[j]);
               }
            }
            length += snprintf(
               what + length, sizeof(what) - length,
               "   %s: wrong are %u colours, %u depths, %u stencils, %u vertex "
               "values; %u samples of %u, %u fragments of %u\n",
               half ? "right" : "left ", colors, depths, stencils, values,
               (unsigned)samples[half], want_samples, result->fragments[half],
               want_fragments);
         }
         if (failed) {
            ++failures;
            printf("FAIL vertex shader writes %s, fragment shader: %s, depth "
                   "test %u, stencil test %u, %s, recorded %s, statistics %u, "
                   "%s discarded\n%s",
                   vertex_name[writes], fragment_name[fragment], depth, stencil,
                   shared ? "same area and query" : "half the target each",
                   recorded_name[recorded], with_statistics,
                   discarded_name[discarded], what);
         }
      }
      vkDestroyPipeline(dev, pipe, NULL);
   }

   printf("%u passes, %u failed\n", passes, failures);
   return failures != 0;
}
