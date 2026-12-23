/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Which draws make their render pass use the geometry heap, by how the command
 * buffer may be submitted (#3820).
 *
 * A direct draw with a geometry shader keeps its vertex outputs, counts and
 * indices in memory allocated when it is recorded. The GPU writes them before
 * the render, which reads them. If the command buffer allows simultaneous use,
 * two submissions of it may overlap, so they have to wait for each other. They
 * do if they use the same geometry heap slot. So every stream of the pass must
 * name one slot. Other recordings must stay off the heap, because it makes
 * unrelated passes wait.
 *
 * One of the draws also checks the statistic of the patches of the tessellation
 * control shader, which the driver knows when it records a direct draw.
 *
 * Records under the no-op DRM shim (run-shim.py) and submits nothing.
 *
 * Exit status 0 = pass.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_cmd_buffer.h"
#include "libagx_shaders.h"

#include "hk_simultaneous_draw_shaders.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

#define SIZE 64

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

#define INSTANCE_FUNCTIONS(X)                                                  \
   X(CreateDevice) X(DestroyInstance) X(EnumerateDeviceExtensionProperties)    \
   X(EnumeratePhysicalDevices) X(GetDeviceProcAddr)                            \
   X(GetPhysicalDeviceMemoryProperties) X(GetPhysicalDeviceProperties)
#define DEVICE_FUNCTIONS(X)                                                    \
   X(AllocateCommandBuffers) X(AllocateMemory) X(BeginCommandBuffer)           \
   X(BindBufferMemory) X(BindImageMemory) X(CmdBeginQuery)                     \
   X(CmdBeginRendering) X(CmdBindIndexBuffer) X(CmdBindPipeline) X(CmdDraw)    \
   X(CmdDrawIndexed) X(CmdDrawIndirect) X(CmdEndQuery) X(CmdEndRendering)      \
   X(CmdExecuteCommands) X(CreateBuffer) X(CreateCommandPool)                  \
   X(CreateGraphicsPipelines) X(CreateImage) X(CreateImageView)                \
   X(CreatePipelineLayout) X(CreateQueryPool) X(CreateShaderModule)            \
   X(DestroyBuffer) X(DestroyCommandPool) X(DestroyDevice) X(DestroyImage)     \
   X(DestroyImageView) X(DestroyPipeline) X(DestroyPipelineLayout)             \
   X(DestroyQueryPool) X(DestroyShaderModule) X(EndCommandBuffer)              \
   X(FreeCommandBuffers) X(FreeMemory) X(GetBufferMemoryRequirements)          \
   X(GetImageMemoryRequirements)
#define XFB_FUNCTIONS(X)                                                       \
   X(CmdBeginTransformFeedbackEXT) X(CmdBindTransformFeedbackBuffersEXT)       \
   X(CmdEndTransformFeedbackEXT)

static struct {
#define X(name) PFN_vk##name name;
   INSTANCE_FUNCTIONS(X)
   DEVICE_FUNCTIONS(X)
   XFB_FUNCTIONS(X)
#undef X
} vk;

/* The patches that kernels add to the statistic. Direct draws with tessellation
 * alone use this kernel. */
static unsigned counted_patches;

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   if (idx == LIBAGX_INCREMENT_STATISTIC)
      counted_patches +=
         ((const struct libagx_increment_statistic_args *)data)->delta;
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mem_props;
static VkPipelineLayout layout;
static VkImageView color_view;
static VkBuffer buffer;
static VkQueryPool queries;

static const VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;

enum draw { DRAW, DRAW_INDEXED, DRAW_INDIRECT };

/* GS_x runs hk_simultaneous_draw.geom with kind = x - 1. */
enum gs { GS_NONE, GS_DYNAMIC, GS_FIXED, GS_PASSTHROUGH };

struct test_case {
   const char *name;
   VkPrimitiveTopology topology;
   enum draw draw;
   enum gs geom;
   bool tess, xfb, restart, conservative, statistics;
   unsigned instances; /* of DRAW, 0 for one */
   /* Whether the pass uses the heap if its command buffer allows simultaneous
    * use, and if it does not. */
   bool heap_simultaneous, heap_otherwise;
};

#define TRIANGLES  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
#define STRIP      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
#define ADJACENCY  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY
#define PATCHES    VK_PRIMITIVE_TOPOLOGY_PATCH_LIST

static const struct test_case cases[] = {
   /* The GPU writes nothing for the render, or copies the application's
    * indices, which only change under a barrier against the draw. */
   {"vertex shader", TRIANGLES},
   {"vertex shader, adjacency", ADJACENCY},
   /* The driver folds this geometry shader into the vertex shader. */
   {"geometry shader, passthrough", TRIANGLES, .geom = GS_PASSTHROUGH},

   /* Buffers allocated at recording. */
   {"geometry shader", TRIANGLES, .geom = GS_DYNAMIC,
    .heap_simultaneous = true},
   {"geometry shader, indexed", TRIANGLES, DRAW_INDEXED, .geom = GS_DYNAMIC,
    .heap_simultaneous = true},
   {"geometry shader, statistics", TRIANGLES, .geom = GS_DYNAMIC,
    .statistics = true, .heap_simultaneous = true},
   {"geometry shader, fixed output", TRIANGLES, .geom = GS_FIXED,
    .heap_simultaneous = true},
   /* The driver adds a geometry shader to these. */
   {"conservative", TRIANGLES, .conservative = true, .heap_simultaneous = true},
   {"transform feedback", TRIANGLES, .xfb = true, .heap_simultaneous = true},

   /* Buffers allocated from the heap by the GPU. */
   {"geometry shader, indirect", TRIANGLES, DRAW_INDIRECT, .geom = GS_DYNAMIC,
    .heap_simultaneous = true, .heap_otherwise = true},
   {"geometry shader, primitive restart", STRIP, DRAW_INDEXED,
    .geom = GS_DYNAMIC, .restart = true, .heap_simultaneous = true,
    .heap_otherwise = true},
   {"geometry shader, conservative", TRIANGLES, .geom = GS_DYNAMIC,
    .conservative = true, .heap_simultaneous = true, .heap_otherwise = true},
   {"tessellation", PATCHES, .tess = true, .heap_simultaneous = true,
    .heap_otherwise = true},
   {"tessellation, geometry shader", PATCHES, .tess = true, .geom = GS_DYNAMIC,
    .heap_simultaneous = true, .heap_otherwise = true},
   {"tessellation, instances, statistics", PATCHES, .tess = true,
    .statistics = true, .instances = 3, .heap_simultaneous = true,
    .heap_otherwise = true},
};

static const struct usage {
   const char *name;
   VkCommandBufferUsageFlags flags;
   bool secondary; /* Draw in a secondary command buffer without the flags. */
} usages[] = {
   {"one-time submit", VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT},
   {"reusable", 0},
   {"simultaneous use", VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT},
   {"simultaneous use, secondary", VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
    true},
};

static VkDeviceMemory
allocate(VkMemoryRequirements reqs)
{
   uint32_t type = 0;
   while (type < mem_props.memoryTypeCount &&
          !(reqs.memoryTypeBits & (1u << type)))
      type++;
   CHECK(type < mem_props.memoryTypeCount);
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   VK(vk.AllocateMemory(dev, &info, NULL, &memory));
   return memory;
}

static VkPipeline
create_pipeline(const struct test_case *t)
{
   const struct {
      VkShaderStageFlagBits stage;
      const uint32_t *code;
      size_t size;
      bool used;
   } code[] = {
      {VK_SHADER_STAGE_VERTEX_BIT, sd_vert, sizeof(sd_vert), !t->xfb},
      {VK_SHADER_STAGE_VERTEX_BIT, sd_xfb_vert, sizeof(sd_xfb_vert), t->xfb},
      {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, sd_tesc, sizeof(sd_tesc),
       t->tess},
      {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, sd_tese, sizeof(sd_tese),
       t->tess},
      {VK_SHADER_STAGE_GEOMETRY_BIT, sd_geom, sizeof(sd_geom), t->geom},
      {VK_SHADER_STAGE_FRAGMENT_BIT, sd_frag, sizeof(sd_frag), true},
   };
   const int32_t kind = t->geom - GS_DYNAMIC;
   const VkSpecializationMapEntry entry = {.size = sizeof(kind)};
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1,
      .pMapEntries = &entry,
      .dataSize = sizeof(kind),
      .pData = &kind,
   };
   VkShaderModule modules[ARRAY_SIZE(code)];
   VkPipelineShaderStageCreateInfo stages[ARRAY_SIZE(code)];
   unsigned stage_count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(code); ++i) {
      if (!code[i].used)
         continue;
      const VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = code[i].size,
         .pCode = code[i].code,
      };
      VK(vk.CreateShaderModule(dev, &info, NULL, &modules[stage_count]));
      stages[stage_count] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = code[i].stage,
         .module = modules[stage_count],
         .pName = "main",
         .pSpecializationInfo =
            code[i].stage == VK_SHADER_STAGE_GEOMETRY_BIT ? &spec : NULL,
      };
      stage_count++;
   }

   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_format,
   };
   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = t->topology,
      .primitiveRestartEnable = t->restart,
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
   const VkPipelineRasterizationConservativeStateCreateInfoEXT conservative = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
      .conservativeRasterizationMode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = t->conservative ? &conservative : NULL,
      .lineWidth = 1.0f,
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
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = stage_count,
      .pStages = stages,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &input_assembly,
      .pTessellationState = t->tess ? &tessellation : NULL,
      .pViewportState = &viewports,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blending,
      .layout = layout,
   };
   VkPipeline pipeline;
   VK(vk.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                 &pipeline));
   for (unsigned i = 0; i < stage_count; ++i)
      vk.DestroyShaderModule(dev, modules[i], NULL);
   return pipeline;
}

static void
record_draw(VkCommandBuffer cmd, const struct test_case *t, VkPipeline pipeline)
{
   const VkDeviceSize zero = 0;

   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   if (t->statistics)
      vk.CmdBeginQuery(cmd, queries, 0, 0);
   if (t->xfb) {
      vk.CmdBindTransformFeedbackBuffersEXT(cmd, 0, 1, &buffer, &zero, NULL);
      vk.CmdBeginTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
   }

   switch (t->draw) {
   case DRAW:
      vk.CmdDraw(cmd, 6, MAX2(t->instances, 1), 0, 0);
      break;
   case DRAW_INDEXED:
      vk.CmdBindIndexBuffer(cmd, buffer, 0, VK_INDEX_TYPE_UINT32);
      vk.CmdDrawIndexed(cmd, 6, 1, 0, 0, 0);
      break;
   case DRAW_INDIRECT:
      vk.CmdDrawIndirect(cmd, buffer, 0, 1, sizeof(VkDrawIndirectCommand));
      break;
   }

   if (t->xfb)
      vk.CmdEndTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
   if (t->statistics)
      vk.CmdEndQuery(cmd, queries, 0);
}

/* Record one render pass with one draw. */
static void
record(VkCommandBuffer cmd, VkCommandBuffer secondary, const struct test_case *t,
       const struct usage *u, VkPipeline pipeline)
{
   if (u->secondary) {
      const VkCommandBufferInheritanceRenderingInfo rendering = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachmentFormats = &color_format,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkCommandBufferInheritanceInfo inheritance = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
         .pNext = &rendering,
      };
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
         .pInheritanceInfo = &inheritance,
      };
      VK(vk.BeginCommandBuffer(secondary, &begin));
      record_draw(secondary, t, pipeline);
      VK(vk.EndCommandBuffer(secondary));
   }

   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = u->flags,
   };
   VK(vk.BeginCommandBuffer(cmd, &begin));
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = u->secondary
                  ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT
                  : 0,
      .renderArea = {.extent = {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   vk.CmdBeginRendering(cmd, &rendering);
   if (u->secondary)
      vk.CmdExecuteCommands(cmd, 1, &secondary);
   else
      record_draw(cmd, t, pipeline);
   vk.CmdEndRendering(cmd);
   VK(vk.EndCommandBuffer(cmd));
}

/* Either no stream uses a heap slot, or all of them use the same one: the
 * kernels before the render, the render, and what follows it. */
static bool
check_streams(VkCommandBuffer handle, bool heap)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, handle);
   uint8_t slots = 0;
   unsigned renders = 0, kernels = 0, without = 0;

   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      const uint8_t cs_slots = hk_sync_heap_slots(&cs->sync);
      slots |= cs_slots;
      without += !cs_slots;
      if (cs->type == HK_CS_VDM)
         renders++;
      else
         kernels++;
   }

   /* The summary is what a submission orders between queues. A pass without
    * the heap may run as compute alone. */
   const bool ok = cmd->submit_summary.heap_slots == slots &&
                   (heap ? renders == 1 && kernels > 0 && !without &&
                              util_bitcount(slots) == 1
                         : renders + kernels > 0 && !slots);
   if (!ok) {
      printf("  want %s; %u renders, %u kernel streams, %u streams without a "
             "slot, slots 0x%x, summary 0x%x\n",
             heap ? "one heap slot" : "no heap slot", renders, kernels, without,
             slots, cmd->submit_summary.heap_slots);
   }
   return ok;
}

/* The control shader runs for each patch of 3 vertices in every instance. */
static bool
check_patches(const struct test_case *t)
{
   const unsigned patches =
      t->tess && t->statistics ? 6 / 3 * MAX2(t->instances, 1) : 0;
   if (counted_patches != patches)
      printf("  want %u patches, counted %u\n", patches, counted_patches);
   return counted_patches == patches;
}

int
main(void)
{
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK(create_instance(&ici, NULL, &instance));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name);    \
   CHECK(vk.name);
   INSTANCE_FUNCTIONS(X)
#undef X
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(vk.EnumeratePhysicalDevices(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);
   VkPhysicalDeviceProperties props;
   vk.GetPhysicalDeviceProperties(pdev, &props);
   vk.GetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   printf("%s\n", props.deviceName);

   static const char *const extensions[] = {
      VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
   };
   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .transformFeedback = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &xfb,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vk13,
      .features = {.geometryShader = VK_TRUE,
                   .tessellationShader = VK_TRUE,
                   .pipelineStatisticsQuery = VK_TRUE,
                   .inheritedQueries = VK_TRUE},
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
   };
   VK(vk.CreateDevice(pdev, &dci, NULL, &dev));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk.GetDeviceProcAddr(dev, "vk" #name);              \
   CHECK(vk.name);
   DEVICE_FUNCTIONS(X)
   XFB_FUNCTIONS(X)
#undef X

   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = color_format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage image;
   VK(vk.CreateImage(dev, &image_info, NULL, &image));
   VkMemoryRequirements reqs;
   vk.GetImageMemoryRequirements(dev, image, &reqs);
   VkDeviceMemory image_memory = allocate(reqs);
   VK(vk.BindImageMemory(dev, image, image_memory, 0));
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = color_format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VK(vk.CreateImageView(dev, &view_info, NULL, &color_view));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096,
      .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT,
   };
   VK(vk.CreateBuffer(dev, &buffer_info, NULL, &buffer));
   vk.GetBufferMemoryRequirements(dev, buffer, &reqs);
   VkDeviceMemory buffer_memory = allocate(reqs);
   VK(vk.BindBufferMemory(dev, buffer, buffer_memory, 0));

   const VkQueryPoolCreateInfo query_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
      .queryCount = 1,
      .pipelineStatistics =
         VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT |
         VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT,
   };
   VK(vk.CreateQueryPool(dev, &query_info, NULL, &queries));
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VK(vk.CreatePipelineLayout(dev, &layout_info, NULL, &layout));
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   VK(vk.CreateCommandPool(dev, &pool_info, NULL, &pool));

   unsigned failed = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const struct test_case *t = &cases[i];
      VkPipeline pipeline = create_pipeline(t);
      for (unsigned j = 0; j < ARRAY_SIZE(usages); ++j) {
         const struct usage *u = &usages[j];
         VkCommandBuffer cmd[2];
         for (unsigned k = 0; k < ARRAY_SIZE(cmd); ++k) {
            const VkCommandBufferAllocateInfo info = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
               .commandPool = pool,
               .level = k ? VK_COMMAND_BUFFER_LEVEL_SECONDARY
                          : VK_COMMAND_BUFFER_LEVEL_PRIMARY,
               .commandBufferCount = 1,
            };
            VK(vk.AllocateCommandBuffers(dev, &info, &cmd[k]));
         }

         counted_patches = 0;
         record(cmd[0], cmd[1], t, u, pipeline);
         const bool simultaneous =
            u->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
         const bool heap =
            simultaneous ? t->heap_simultaneous : t->heap_otherwise;
         const bool streams_ok = check_streams(cmd[0], heap);
         const bool ok = check_patches(t) && streams_ok;
         printf("%s %s, %s\n", ok ? "ok  " : "FAIL", t->name, u->name);
         failed += !ok;
         vk.FreeCommandBuffers(dev, pool, ARRAY_SIZE(cmd), cmd);
      }
      vk.DestroyPipeline(dev, pipeline, NULL);
   }

   vk.DestroyCommandPool(dev, pool, NULL);
   vk.DestroyPipelineLayout(dev, layout, NULL);
   vk.DestroyQueryPool(dev, queries, NULL);
   vk.DestroyBuffer(dev, buffer, NULL);
   vk.FreeMemory(dev, buffer_memory, NULL);
   vk.DestroyImageView(dev, color_view, NULL);
   vk.DestroyImage(dev, image, NULL);
   vk.FreeMemory(dev, image_memory, NULL);
   vk.DestroyDevice(dev, NULL);
   vk.DestroyInstance(instance, NULL);
   printf("%s\n", failed ? "FAIL" : "PASS: test-hk-simultaneous-draw");
   return failed ? 1 : 0;
}
