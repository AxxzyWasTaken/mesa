/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * vkCmdDraw(Indexed)IndirectCount while the driver adds a geometry shader to
 * the draw, for example for conservative rasterization.
 *
 * Such a draw runs its vertex shader as a kernel ahead of the render. Skipping
 * the draws behind the count in the control stream alone leaves their kernels
 * running, so the records behind the count have to be zeroed first. A draw
 * that needs no geometry shader must stay without that extra pass.
 *
 * A small pass also counts its primitives, for the kernel. The shader added for
 * conservative rasterization can emit more of them than the draw has, so the
 * first direct draw that gets it has to count like the next one. The others
 * emit one for each of the draw, and the count has to say so.
 *
 * On a GPU the draws also run. The vertex shader counts its runs per draw:
 * none may be behind the count, and the picture must be that of the same draws
 * without a count buffer. The no-op DRM shim runs nothing, so --shim leaves
 * that out.
 *
 * Usage: hk_count_added_gs_test [--shim]
 * Exit status 0 = pass.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_cmd_buffer.h"
#include "libagx_shaders.h"

#include "hk_count_added_gs_frag.spv.h"
#include "hk_count_added_gs_per_vertex_frag.spv.h"
#include "hk_count_added_gs_vert.spv.h"
#include "hk_count_added_gs_xfb_vert.spv.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

#define INSTANCE_FUNCTIONS(X)                                                  \
   X(CreateDevice) X(DestroyInstance) X(EnumeratePhysicalDevices)              \
   X(GetDeviceProcAddr) X(GetPhysicalDeviceMemoryProperties)                   \
   X(GetPhysicalDeviceProperties)
#define DEVICE_FUNCTIONS(X)                                                    \
   X(AllocateCommandBuffers) X(AllocateMemory) X(BeginCommandBuffer)           \
   X(BindBufferMemory) X(BindImageMemory) X(CmdBeginRendering)                 \
   X(CmdBindIndexBuffer) X(CmdBindPipeline) X(CmdCopyImageToBuffer)            \
   X(CmdDraw) X(CmdDrawIndexed)                                                \
   X(CmdDrawIndexedIndirect) X(CmdDrawIndexedIndirectCount)                    \
   X(CmdDrawIndirect) X(CmdDrawIndirectCount) X(CmdEndRendering)               \
   X(CmdPipelineBarrier) X(CmdPushConstants) X(CreateBuffer)                   \
   X(CreateCommandPool) X(CreateGraphicsPipelines) X(CreateImage)              \
   X(CreateImageView) X(CreatePipelineLayout) X(CreateShaderModule)            \
   X(DestroyBuffer) X(DestroyCommandPool) X(DestroyDevice) X(DestroyImage)     \
   X(DestroyImageView) X(DestroyPipeline) X(DestroyPipelineLayout)             \
   X(DestroyShaderModule) X(EndCommandBuffer) X(FreeCommandBuffers)            \
   X(FreeMemory) X(GetBufferDeviceAddress) X(GetBufferMemoryRequirements)      \
   X(GetDeviceQueue) X(GetImageMemoryRequirements) X(MapMemory)                \
   X(QueueSubmit) X(QueueWaitIdle)

static struct {
#define X(name) PFN_vk##name name;
   INSTANCE_FUNCTIONS(X)
   DEVICE_FUNCTIONS(X)
#undef X
} vk;

/* How the driver recorded the counted draws: with a pass that zeroes the
 * records behind the count, or with a jump over the rest of the draws. */
static unsigned zero_passes, jumps;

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
   zero_passes += idx == LIBAGX_PREDICATE_INDIRECT_0 ||
                  idx == LIBAGX_PREDICATE_INDIRECT_1;
   jumps += idx == LIBAGX_PATCH_VDM_INDIRECT_COUNT;
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

/* What makes the driver add a geometry shader. */
enum added { NOTHING, CONSERVATIVE, PER_VERTEX, STIPPLE, XFB_OUTPUTS };

#define TRIANGLES VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
#define STRIP     VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
#define LINES     VK_PRIMITIVE_TOPOLOGY_LINE_LIST

static const struct test_case {
   const char *name;
   enum added added;
   VkPrimitiveTopology topology;
   bool indexed, restart;
} cases[] = {
   {"nothing added", NOTHING, TRIANGLES},
   {"nothing added, indexed", NOTHING, TRIANGLES, true},
   {"conservative", CONSERVATIVE, TRIANGLES},
   {"conservative, indexed", CONSERVATIVE, TRIANGLES, true},
   {"conservative, primitive restart", CONSERVATIVE, STRIP, true, true},
   {"PerVertexKHR input", PER_VERTEX, TRIANGLES},
   {"PerVertexKHR input, indexed", PER_VERTEX, TRIANGLES, true},
   {"stippled lines", STIPPLE, LINES},
   {"stippled lines, indexed", STIPPLE, LINES, true},
   /* Outputs that nothing captures. */
   {"transform feedback outputs", XFB_OUTPUTS, TRIANGLES},
};

#define SIZE  64
#define DRAWS 4

/* Byte offsets in the one buffer. The second of the runs and pictures are those
 * of the draws without a count buffer. */
#define COUNT_AT      0
#define INDICES_AT    256
#define RECORDS_AT    512
#define RECORD_STRIDE 32
#define RUNS_AT       1024
#define RUNS_B        256
#define PICTURES_AT   4096
#define PICTURE_B     (SIZE * SIZE * 4)
#define BUFFER_B      (PICTURES_AT + 2 * PICTURE_B)

static const uint32_t indices[] = {0, 1, 2, 3, 4, 5, 0, 1, 2, ~0u, 3, 4, 5};
#define RESTART_FIRST 6
#define RESTART_COUNT 7

static const VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mem_props;
static VkPipelineLayout layout;
static VkImage image;
static VkImageView color_view;
static VkBuffer buffer;
static VkDeviceAddress buffer_address;
static uint8_t *map;

static VkDeviceMemory
allocate(VkMemoryRequirements reqs, VkMemoryPropertyFlags flags, bool address)
{
   uint32_t type = 0;
   while (type < mem_props.memoryTypeCount &&
          (!(reqs.memoryTypeBits & (1u << type)) ||
           (mem_props.memoryTypes[type].propertyFlags & flags) != flags))
      type++;
   CHECK(type < mem_props.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = address ? &flags_info : NULL,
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
   const bool xfb = t->added == XFB_OUTPUTS;
   const bool per_vertex = t->added == PER_VERTEX;
   const VkShaderModuleCreateInfo code[] = {
      {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = xfb ? sizeof(xfb_vert_spv) : sizeof(vert_spv),
         .pCode = xfb ? xfb_vert_spv : vert_spv,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize =
            per_vertex ? sizeof(per_vertex_frag_spv) : sizeof(frag_spv),
         .pCode = per_vertex ? per_vertex_frag_spv : frag_spv,
      },
   };
   VkPipelineShaderStageCreateInfo stages[ARRAY_SIZE(code)];
   for (unsigned i = 0; i < ARRAY_SIZE(code); ++i) {
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT,
         .pName = "main",
      };
      VK(vk.CreateShaderModule(dev, &code[i], NULL, &stages[i].module));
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
   const VkPipelineRasterizationLineStateCreateInfoKHR stipple = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR,
      .lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR,
      .stippledLineEnable = VK_TRUE,
      .lineStippleFactor = 1,
      .lineStipplePattern = 0x3333,
   };
   const void *const added[] = {
      [CONSERVATIVE] = &conservative,
      [STIPPLE] = &stipple,
      [XFB_OUTPUTS] = NULL,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = added[t->added],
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
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &input_assembly,
      .pViewportState = &viewports,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blending,
      .layout = layout,
   };
   VkPipeline pipeline;
   VK(vk.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                 &pipeline));
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      vk.DestroyShaderModule(dev, stages[i].module, NULL);
   return pipeline;
}

/* Everything before is done and visible to everything after, the host too. */
static void
barrier(VkCommandBuffer cmd)
{
   const VkMemoryBarrier all = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
                       VK_ACCESS_HOST_READ_BIT,
   };
   vk.CmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
      &all, 0, NULL, 0, NULL);
}

static void
begin_pass(VkCommandBuffer cmd, const struct test_case *t, VkPipeline pipeline,
           VkDeviceAddress runs)
{
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };

   vk.CmdBeginRendering(cmd, &rendering);
   if (pipeline)
      vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vk.CmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(runs),
                       &runs);
   if (t->indexed)
      vk.CmdBindIndexBuffer(cmd, buffer, INDICES_AT, VK_INDEX_TYPE_UINT32);
}

/* One render pass, with a count buffer or, as what to compare it with, with the
 * first `count` draws and no count buffer. */
static void
render(VkCommandBuffer cmd, const struct test_case *t, VkPipeline pipeline,
       bool with_buffer, uint32_t count)
{
   begin_pass(cmd, t, pipeline,
              buffer_address + RUNS_AT + (with_buffer ? 0 : RUNS_B));
   if (with_buffer && t->indexed) {
      vk.CmdDrawIndexedIndirectCount(cmd, buffer, RECORDS_AT, buffer, COUNT_AT,
                                     DRAWS, RECORD_STRIDE);
   } else if (with_buffer) {
      vk.CmdDrawIndirectCount(cmd, buffer, RECORDS_AT, buffer, COUNT_AT, DRAWS,
                              RECORD_STRIDE);
   } else if (count && t->indexed) {
      vk.CmdDrawIndexedIndirect(cmd, buffer, RECORDS_AT, count, RECORD_STRIDE);
   } else if (count) {
      vk.CmdDrawIndirect(cmd, buffer, RECORDS_AT, count, RECORD_STRIDE);
   }
   vk.CmdEndRendering(cmd);
   barrier(cmd);

   const VkBufferImageCopy copy = {
      .bufferOffset = PICTURES_AT + (with_buffer ? 0 : PICTURE_B),
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {SIZE, SIZE, 1},
   };
   vk.CmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1,
                           &copy);
   barrier(cmd);
}

static void
record(VkCommandBuffer cmd, const struct test_case *t, VkPipeline pipeline,
       uint32_t count)
{
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK(vk.BeginCommandBuffer(cmd, &begin));
   const VkImageMemoryBarrier general = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0,
                         NULL, 0, NULL, 1, &general);
   /* The counted draws come first: the driver has not added its geometry shader
    * to any draw of this command buffer yet. */
   render(cmd, t, pipeline, true, count);
   render(cmd, t, pipeline, false, count);
   VK(vk.EndCommandBuffer(cmd));
}

/* All records are valid and visible, those behind the count too. */
static void
fill_buffer(const struct test_case *t, uint32_t count)
{
   memset(map, 0, BUFFER_B);
   memcpy(map + COUNT_AT, &count, sizeof(count));
   memcpy(map + INDICES_AT, indices, sizeof(indices));
   for (unsigned i = 0; i < DRAWS; ++i) {
      const VkDrawIndirectCommand draw = {
         .vertexCount = 6,
         .instanceCount = 1,
      };
      const VkDrawIndexedIndirectCommand indexed = {
         .indexCount = t->restart ? RESTART_COUNT : 6,
         .instanceCount = 1,
         .firstIndex = t->restart ? RESTART_FIRST : 0,
      };
      void *at = map + RECORDS_AT + i * RECORD_STRIDE;
      if (t->indexed)
         memcpy(at, &indexed, sizeof(indexed));
      else
         memcpy(at, &draw, sizeof(draw));
   }
}

/* What the driver recorded. */
static bool
check_recording(const struct test_case *t)
{
   const bool ok = t->added ? zero_passes == 1 && !jumps : !zero_passes;
   if (!ok) {
      printf("  %u passes that zero the records behind the count, %u jumps\n",
             zero_passes, jumps);
   }
   return ok;
}

/* The most primitives that the last recorded render can have. */
static uint64_t
recorded_primitives(VkCommandBuffer handle)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, handle);
   list_for_each_entry_rev(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         return cs->g17p_primitive_bound;
   }
   CHECK(!"no render");
   return 0;
}

/* Two equal passes with one direct draw each, never submitted. The second one
 * binds no pipeline: a bind, even of the same pipeline, would remove the
 * geometry shader that the driver added in the first. With at most four
 * primitives the driver sets DRM_ASAHI_RENDER_FEW_PRIMITIVES. */
static bool
check_primitives(VkCommandBuffer cmd, const struct test_case *t,
                 VkPipeline pipeline)
{
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   uint64_t primitives[2];
   VK(vk.BeginCommandBuffer(cmd, &begin));
   for (unsigned i = 0; i < ARRAY_SIZE(primitives); ++i) {
      begin_pass(cmd, t, i ? VK_NULL_HANDLE : pipeline,
                 buffer_address + RUNS_AT);
      if (t->indexed) {
         vk.CmdDrawIndexed(cmd, t->restart ? RESTART_COUNT : 6, 1,
                           t->restart ? RESTART_FIRST : 0, 0, 0);
      } else {
         vk.CmdDraw(cmd, 6, 1, 0, 0);
      }
      vk.CmdEndRendering(cmd);
      primitives[i] = recorded_primitives(cmd);
      barrier(cmd);
   }
   VK(vk.EndCommandBuffer(cmd));

   const unsigned in_draw = t->topology == LINES ? 3 : 2;
   const bool ok = primitives[0] == primitives[1] &&
                   (t->added == CONSERVATIVE ? primitives[0] > 4
                                             : primitives[0] == in_draw);
   if (!ok) {
      printf("  at most %" PRIu64 " primitives in the first pass, %" PRIu64
             " in the second\n",
             primitives[0], primitives[1]);
   }
   return ok;
}

/* What the GPU did. */
static bool
check_result(uint32_t count)
{
   const uint32_t *runs = (const uint32_t *)(map + RUNS_AT);
   const uint8_t *pictures = map + PICTURES_AT;
   bool ok = true;
   for (unsigned i = 0; i < DRAWS; ++i) {
      if ((runs[i] != 0) != (i < count)) {
         printf("  count %u: the vertex shader of draw %u ran %u times\n",
                count, i, runs[i]);
         ok = false;
      }
   }
   if (memcmp(pictures, pictures + PICTURE_B, PICTURE_B)) {
      printf("  count %u: another picture than without a count buffer\n", count);
      ok = false;
   }
   unsigned drawn = 0;
   for (unsigned i = 0; i < PICTURE_B; ++i)
      drawn += pictures[i] != 0;
   if ((drawn != 0) != (count != 0)) {
      printf("  count %u: %u bytes of the picture are not 0\n", count, drawn);
      ok = false;
   }
   return ok;
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");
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
   uint32_t pdev_count = 1;
   VkPhysicalDevice pdev;
   CHECK(vk.EnumeratePhysicalDevices(instance, &pdev_count, &pdev) >=
            VK_SUCCESS && pdev_count == 1);
   VkPhysicalDeviceProperties props;
   vk.GetPhysicalDeviceProperties(pdev, &props);
   vk.GetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   printf("%s\n", props.deviceName);

   static const char *const extensions[] = {
      VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
      VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
      VK_KHR_LINE_RASTERIZATION_EXTENSION_NAME,
   };
   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .transformFeedback = VK_TRUE,
   };
   VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
      .pNext = &xfb,
      .fragmentShaderBarycentric = VK_TRUE,
   };
   VkPhysicalDeviceLineRasterizationFeaturesKHR line = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR,
      .pNext = &barycentric,
      .bresenhamLines = VK_TRUE,
      .stippledBresenhamLines = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features vk11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &line,
      .shaderDrawParameters = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &vk11,
      .drawIndirectCount = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &vk12,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &vk13,
      .features = {.multiDrawIndirect = VK_TRUE,
                   .vertexPipelineStoresAndAtomics = VK_TRUE},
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
#undef X
   VkQueue queue;
   vk.GetDeviceQueue(dev, 0, 0, &queue);

   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = color_format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VK(vk.CreateImage(dev, &image_info, NULL, &image));
   VkMemoryRequirements reqs;
   vk.GetImageMemoryRequirements(dev, image, &reqs);
   VkDeviceMemory image_memory = allocate(reqs, 0, false);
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
      .size = BUFFER_B,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VK(vk.CreateBuffer(dev, &buffer_info, NULL, &buffer));
   vk.GetBufferMemoryRequirements(dev, buffer, &reqs);
   VkDeviceMemory buffer_memory =
      allocate(reqs,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
               true);
   VK(vk.BindBufferMemory(dev, buffer, buffer_memory, 0));
   void *mapped;
   VK(vk.MapMemory(dev, buffer_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
   map = mapped;
   const VkBufferDeviceAddressInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer,
   };
   buffer_address = vk.GetBufferDeviceAddress(dev, &address_info);

   const VkPushConstantRange push = {VK_SHADER_STAGE_VERTEX_BIT, 0,
                                     sizeof(VkDeviceAddress)};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   VK(vk.CreatePipelineLayout(dev, &layout_info, NULL, &layout));
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   VK(vk.CreateCommandPool(dev, &pool_info, NULL, &pool));

   static const uint32_t counts[] = {2, 0, DRAWS};
   unsigned failed = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const struct test_case *t = &cases[i];
      VkPipeline pipeline = create_pipeline(t);
      const VkCommandBufferAllocateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      VkCommandBuffer cmd;
      VK(vk.AllocateCommandBuffers(dev, &info, &cmd));
      fill_buffer(t, 0);
      bool ok = check_primitives(cmd, t, pipeline);
      vk.FreeCommandBuffers(dev, pool, 1, &cmd);
      for (unsigned j = 0; j < ARRAY_SIZE(counts); ++j) {
         VK(vk.AllocateCommandBuffers(dev, &info, &cmd));
         fill_buffer(t, counts[j]);
         zero_passes = jumps = 0;
         record(cmd, t, pipeline, counts[j]);
         ok &= check_recording(t);
         if (!shim) {
            const VkSubmitInfo submit = {
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
               .commandBufferCount = 1,
               .pCommandBuffers = &cmd,
            };
            VK(vk.QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
            VK(vk.QueueWaitIdle(queue));
            ok &= check_result(counts[j]);
         }
         vk.FreeCommandBuffers(dev, pool, 1, &cmd);
      }
      printf("%s %s\n", ok ? "ok  " : "FAIL", t->name);
      failed += !ok;
      vk.DestroyPipeline(dev, pipeline, NULL);
   }

   vk.DestroyCommandPool(dev, pool, NULL);
   vk.DestroyPipelineLayout(dev, layout, NULL);
   vk.DestroyBuffer(dev, buffer, NULL);
   vk.FreeMemory(dev, buffer_memory, NULL);
   vk.DestroyImageView(dev, color_view, NULL);
   vk.DestroyImage(dev, image, NULL);
   vk.FreeMemory(dev, image_memory, NULL);
   vk.DestroyDevice(dev, NULL);
   vk.DestroyInstance(instance, NULL);
   printf("%s: test-hk-count-added-gs\n", failed ? "FAIL" : "PASS");
   return failed ? 1 : 0;
}
