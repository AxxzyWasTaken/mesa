/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * 16-bit numbers from the vertex or evaluation shader to the fragment shader.
 *
 * A shader object can name a geometry or tessellation stage as a next stage and
 * be drawn without it. The driver adds a geometry shader of its own for
 * transform feedback, conservative overestimation, stippled lines and
 * PerVertexKHR inputs. The fragment shader has to get the number in each of
 * these draws, as it does in a plain one. The last cases are there to see that
 * nothing else broke: pipelines with a geometry shader or tessellation, and
 * integers.
 *
 * Every case draws eight columns, and the pixels of column n have to be n + 1.
 * If the bits of a half are read as a float, they are about 0, or -24 where the
 * numbers of three vertices are combined. What a case covers also shows that
 * the GPU did what it was asked to: overestimated columns are wider, and
 * stippled lines have gaps.
 *
 * With --only=TEXT only the cases run that have TEXT in their name. A lost
 * device ends the program, so the cases behind it need a run of their own. A
 * "FAIL line" without a case in front of it may come from the case above it.
 *
 * The no-op DRM shim runs nothing, so --shim stops after vkEndCommandBuffer.
 *
 * Usage: hk-vulkan-vertex-output16 [--shim] [--only=TEXT]
 * Prints the GPU and the driver build, a line for each case, then "pass" or
 * "FAIL". A case is skipped if the driver lacks a feature that it needs. With
 * --shim that is a failure.
 * Exit status 0 = pass, 1 = fail, wrong arguments, no case ran or no Vulkan
 * driver at all, 77 = no Apple GPU, or no 16-bit inputs and outputs (1 with
 * --shim).
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_vertex_output16_vert.spv.h"
#include "hk_vulkan_vertex_output16_vert_capture.spv.h"
#include "hk_vulkan_vertex_output16_vert_integer.spv.h"
#include "hk_vulkan_vertex_output16_vert_integer_capture.spv.h"
#include "hk_vulkan_vertex_output16_tesc.spv.h"
#include "hk_vulkan_vertex_output16_tese.spv.h"
#include "hk_vulkan_vertex_output16_geom.spv.h"
#include "hk_vulkan_vertex_output16_frag.spv.h"
#include "hk_vulkan_vertex_output16_frag_per_vertex.spv.h"
#include "hk_vulkan_vertex_output16_frag_integer.spv.h"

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
#define COLUMNS       8u
#define VERTICES      (COLUMNS * 6u) /* Of the triangles. The lines follow. */
#define FORMAT        VK_FORMAT_R32_SFLOAT
#define CLEAR         -1.0f
#define STALE         -2.0f /* What the target holds before a draw. */
#define TIMEOUT_NS    UINT64_C(20000000000)

enum stage { VERT, TESC, TESE, GEOM, FRAG, STAGES };
static const VkShaderStageFlagBits stages[STAGES] = {
   VK_SHADER_STAGE_VERTEX_BIT,
   VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
   VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
   VK_SHADER_STAGE_GEOMETRY_BIT,
   VK_SHADER_STAGE_FRAGMENT_BIT,
};

/* The next stages that a shader object names. */
static const VkShaderStageFlags next_stages[STAGES] = {
   [VERT] = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
            VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
   [TESC] = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
   [TESE] = VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
};

/* What a case needs, and how it draws. */
enum need {
   SHADER_OBJECTS = 1 << 0,
   GEOMETRY = 1 << 1,
   TESSELLATION = 1 << 2,
   FEEDBACK = 1 << 3,
   OVERESTIMATE = 1 << 4,
   STIPPLED_LINES = 1 << 5,
   PER_VERTEX = 1 << 6,

   /* Shader objects that name stages which are not drawn. */
   NAMED = SHADER_OBJECTS | GEOMETRY | TESSELLATION,
};
static const struct {
   const char *name;
   const char *extension;
} needs[] = {
   {"shader objects", VK_EXT_SHADER_OBJECT_EXTENSION_NAME},
   {"geometry shaders", NULL},
   {"tessellation", NULL},
   {"transform feedback", VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME},
   {"conservative rasterization",
    VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME},
   {"stippled Bresenham lines", VK_KHR_LINE_RASTERIZATION_EXTENSION_NAME},
   {"PerVertexKHR inputs", VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME},
};

struct shader {
   const uint32_t *code;
   size_t size;
};
#define SHADER(name) {name, sizeof(name)}

/* Shader objects if the case needs them, else a pipeline. */
static const struct {
   const char *name;
   unsigned needs; /* enum need */
   struct shader shaders[STAGES];
} cases[] = {
   {
      .name = "plain",
      .needs = NAMED,
      .shaders = {[VERT] = SHADER(vert_spv), [FRAG] = SHADER(frag_spv)},
   },
   {
      .name = "transform feedback",
      .needs = NAMED | FEEDBACK,
      .shaders = {[VERT] = SHADER(vert_capture_spv), [FRAG] = SHADER(frag_spv)},
   },
   {
      .name = "conservative overestimation",
      .needs = NAMED | OVERESTIMATE,
      .shaders = {[VERT] = SHADER(vert_spv), [FRAG] = SHADER(frag_spv)},
   },
   {
      .name = "stippled lines",
      .needs = NAMED | STIPPLED_LINES,
      .shaders = {[VERT] = SHADER(vert_spv), [FRAG] = SHADER(frag_spv)},
   },
   {
      .name = "PerVertexKHR inputs",
      .needs = NAMED | PER_VERTEX,
      .shaders = {[VERT] = SHADER(vert_spv),
                  [FRAG] = SHADER(frag_per_vertex_spv)},
   },
   {
      .name = "evaluation shader, conservative overestimation",
      .needs = NAMED | OVERESTIMATE,
      .shaders = {[VERT] = SHADER(vert_spv),
                  [TESC] = SHADER(tesc_spv),
                  [TESE] = SHADER(tese_spv),
                  [FRAG] = SHADER(frag_spv)},
   },
   {
      .name = "geometry shader in a pipeline",
      .needs = GEOMETRY,
      .shaders = {[VERT] = SHADER(vert_spv),
                  [GEOM] = SHADER(geom_spv),
                  [FRAG] = SHADER(frag_spv)},
   },
   {
      .name = "tessellation in a pipeline",
      .needs = TESSELLATION,
      .shaders = {[VERT] = SHADER(vert_spv),
                  [TESC] = SHADER(tesc_spv),
                  [TESE] = SHADER(tese_spv),
                  [FRAG] = SHADER(frag_spv)},
   },
   {
      .name = "integer, plain",
      .needs = NAMED,
      .shaders = {[VERT] = SHADER(vert_integer_spv),
                  [FRAG] = SHADER(frag_integer_spv)},
   },
   {
      .name = "integer, transform feedback",
      .needs = NAMED | FEEDBACK,
      .shaders = {[VERT] = SHADER(vert_integer_capture_spv),
                  [FRAG] = SHADER(frag_integer_spv)},
   },
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static unsigned have; /* enum need */

#define GET(name)                                                              \
   PFN_##name name##_ = (PFN_##name)vkGetDeviceProcAddr(dev, #name)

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

/* Returns the mapping of the buffer. */
static void *
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *buffer)
{
   CHECK(vkCreateBuffer(dev,
                        &(VkBufferCreateInfo){
                           .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = size,
                           .usage = usage,
                        },
                        NULL, buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, *buffer, &req);
   const VkDeviceMemory memory =
      allocate(&req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, *buffer, memory, 0));
   void *map;
   CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &map));
   return map;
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
                          .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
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

/* Without a source stage, the image had no layout before. */
static void
image_barrier(VkCommandBuffer cmd, VkImage image,
              VkPipelineStageFlags2 src_stage, VkAccessFlags2 src,
              VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst)
{
   vkCmdPipelineBarrier2(
      cmd,
      &(VkDependencyInfo){
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers =
            &(VkImageMemoryBarrier2){
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = src_stage,
               .srcAccessMask = src,
               .dstStageMask = dst_stage,
               .dstAccessMask = dst,
               .oldLayout = src_stage ? VK_IMAGE_LAYOUT_GENERAL
                                      : VK_IMAGE_LAYOUT_UNDEFINED,
               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
               .image = image,
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            },
      });
}

/* Without this a render that gets lost would leave the picture of the draw
 * before, which can be the same. It has a submission of its own, so that the
 * driver cannot drop it in favor of the clear of the render. */
static void
make_stale(VkQueue queue, VkCommandBuffer cmd, VkImage image)
{
   begin(cmd);
   image_barrier(cmd, image, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
   vkCmdClearColorImage(
      cmd, image, VK_IMAGE_LAYOUT_GENERAL,
      &(VkClearColorValue){.float32 = {STALE}}, 1,
      &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
   CHECK(vkEndCommandBuffer(cmd));
   submit(queue, cmd);
}

static VkPrimitiveTopology
topology(unsigned c)
{
   if (cases[c].shaders[TESC].code)
      return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
   if (cases[c].needs & STIPPLED_LINES)
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

static const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
static const VkRect2D scissor = {{0, 0}, {SIZE, SIZE}};

/* Bind a shader object for each stage, compiled on its own, and set all state
 * that a draw with them needs. */
static void
bind_objects(VkCommandBuffer cmd, unsigned c)
{
   GET(vkCreateShadersEXT);
   GET(vkCmdBindShadersEXT);
   GET(vkCmdSetVertexInputEXT);
   GET(vkCmdSetPatchControlPointsEXT);
   GET(vkCmdSetTessellationDomainOriginEXT);
   GET(vkCmdSetPolygonModeEXT);
   GET(vkCmdSetRasterizationSamplesEXT);
   GET(vkCmdSetSampleMaskEXT);
   GET(vkCmdSetAlphaToCoverageEnableEXT);
   GET(vkCmdSetColorBlendEnableEXT);
   GET(vkCmdSetColorWriteMaskEXT);

   VkShaderEXT objects[STAGES] = {VK_NULL_HANDLE};
   for (unsigned i = 0; i < STAGES; ++i) {
      if (!cases[c].shaders[i].code)
         continue;
      CHECK(vkCreateShadersEXT_(
         dev, 1,
         &(VkShaderCreateInfoEXT){
            .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
            .stage = stages[i],
            .nextStage = next_stages[i],
            .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
            .codeSize = cases[c].shaders[i].size,
            .pCode = cases[c].shaders[i].code,
            .pName = "main",
         },
         NULL, &objects[i]));
   }
   vkCmdBindShadersEXT_(cmd, STAGES, stages, objects);

   vkCmdSetViewportWithCount(cmd, 1, &viewport);
   vkCmdSetScissorWithCount(cmd, 1, &scissor);
   vkCmdSetVertexInputEXT_(cmd, 0, NULL, 0, NULL);
   vkCmdSetPrimitiveTopology(cmd, topology(c));
   vkCmdSetPrimitiveRestartEnable(cmd, VK_FALSE);
   vkCmdSetPatchControlPointsEXT_(cmd, 3);
   vkCmdSetTessellationDomainOriginEXT_(
      cmd, VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT);
   vkCmdSetRasterizerDiscardEnable(cmd, VK_FALSE);
   vkCmdSetPolygonModeEXT_(cmd, VK_POLYGON_MODE_FILL);
   vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
   vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
   vkCmdSetRasterizationSamplesEXT_(cmd, VK_SAMPLE_COUNT_1_BIT);
   vkCmdSetSampleMaskEXT_(cmd, VK_SAMPLE_COUNT_1_BIT, &(VkSampleMask){~0u});
   vkCmdSetAlphaToCoverageEnableEXT_(cmd, VK_FALSE);
   vkCmdSetDepthTestEnable(cmd, VK_FALSE);
   vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
   vkCmdSetDepthBiasEnable(cmd, VK_FALSE);
   vkCmdSetStencilTestEnable(cmd, VK_FALSE);
   vkCmdSetColorBlendEnableEXT_(cmd, 0, 1, &(VkBool32){VK_FALSE});
   vkCmdSetColorWriteMaskEXT_(
      cmd, 0, 1, &(VkColorComponentFlags){VK_COLOR_COMPONENT_R_BIT});

   if (have & OVERESTIMATE) {
      GET(vkCmdSetConservativeRasterizationModeEXT);
      GET(vkCmdSetExtraPrimitiveOverestimationSizeEXT);
      vkCmdSetConservativeRasterizationModeEXT_(
         cmd, (cases[c].needs & OVERESTIMATE)
                 ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
                 : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT);
      vkCmdSetExtraPrimitiveOverestimationSizeEXT_(cmd, 0);
   }
   if (cases[c].needs & STIPPLED_LINES) {
      GET(vkCmdSetLineRasterizationModeEXT);
      GET(vkCmdSetLineStippleEnableEXT);
      GET(vkCmdSetLineStippleKHR);
      vkCmdSetLineWidth(cmd, 1);
      vkCmdSetLineRasterizationModeEXT_(cmd,
                                        VK_LINE_RASTERIZATION_MODE_BRESENHAM);
      vkCmdSetLineStippleEnableEXT_(cmd, VK_TRUE);
      vkCmdSetLineStippleKHR_(cmd, 1, 0x00ff);
   }
}

static void
bind_pipeline(VkCommandBuffer cmd, unsigned c)
{
   VkPipelineShaderStageCreateInfo infos[STAGES];
   uint32_t count = 0;
   for (unsigned i = 0; i < STAGES; ++i) {
      if (!cases[c].shaders[i].code)
         continue;
      infos[count] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = stages[i],
         .pName = "main",
      };
      CHECK(vkCreateShaderModule(
         dev,
         &(VkShaderModuleCreateInfo){
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = cases[c].shaders[i].size,
            .pCode = cases[c].shaders[i].code,
         },
         NULL, &infos[count].module));
      ++count;
   }
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      },
      NULL, &layout));

   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &(VkFormat){FORMAT},
   };
   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = topology(c),
   };
   const VkPipelineTessellationStateCreateInfo tessellation = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
      .patchControlPoints = 3,
   };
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
   const VkPipelineColorBlendStateCreateInfo blend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments =
         &(VkPipelineColorBlendAttachmentState){
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT,
         },
   };
   VkPipeline pipeline;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &rendering,
         .stageCount = count,
         .pStages = infos,
         .pVertexInputState = &vertex_input,
         .pInputAssemblyState = &input_assembly,
         .pTessellationState = &tessellation,
         .pViewportState = &viewports,
         .pRasterizationState = &rasterization,
         .pMultisampleState = &multisample,
         .pColorBlendState = &blend,
         .layout = layout,
      },
      NULL, &pipeline));
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
}

static void
draw(VkCommandBuffer cmd, unsigned c, VkBuffer captured)
{
   if (cases[c].needs & STIPPLED_LINES) {
      vkCmdDraw(cmd, COLUMNS * 2, 1, VERTICES, 0);
      return;
   }
   if (!(cases[c].needs & FEEDBACK)) {
      vkCmdDraw(cmd, VERTICES, 1, 0, 0);
      return;
   }
   GET(vkCmdBindTransformFeedbackBuffersEXT);
   GET(vkCmdBeginTransformFeedbackEXT);
   GET(vkCmdEndTransformFeedbackEXT);
   vkCmdBindTransformFeedbackBuffersEXT_(
      cmd, 0, 1, &captured, &(VkDeviceSize){0}, &(VkDeviceSize){VK_WHOLE_SIZE});
   vkCmdBeginTransformFeedbackEXT_(cmd, 0, 0, NULL, NULL);
   vkCmdDraw(cmd, VERTICES, 1, 0, 0);
   vkCmdEndTransformFeedbackEXT_(cmd, 0, 0, NULL, NULL);
}

/* Record a case, and the copy of its picture for the host. */
static VkResult
record(VkCommandBuffer cmd, unsigned c, VkImage image, VkImageView view,
       VkBuffer pixels, VkBuffer captured)
{
   begin(cmd);
   image_barrier(cmd, image, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
   vkCmdBeginRendering(
      cmd, &(VkRenderingInfo){
              .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
              .renderArea = scissor,
              .layerCount = 1,
              .colorAttachmentCount = 1,
              .pColorAttachments =
                 &(VkRenderingAttachmentInfo){
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView = view,
                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .clearValue.color.float32 = {CLEAR},
                 },
           });
   if (cases[c].needs & SHADER_OBJECTS)
      bind_objects(cmd, c);
   else
      bind_pipeline(cmd, c);
   draw(cmd, c, captured);
   vkCmdEndRendering(cmd);

   image_barrier(cmd, image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
   vkCmdCopyImageToBuffer(
      cmd, image, VK_IMAGE_LAYOUT_GENERAL, pixels, 1,
      &(VkBufferImageCopy){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {SIZE, SIZE, 1},
      });
   VkMemoryBarrier2 to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   if (cases[c].needs & FEEDBACK) {
      to_host.srcStageMask |= VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT;
      to_host.srcAccessMask |= VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
   }
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .memoryBarrierCount = 1,
                                 .pMemoryBarriers = &to_host,
                              });
   return vkEndCommandBuffer(cmd);
}

static float
expected_pixel(unsigned c, uint32_t pixel)
{
   const uint32_t column = pixel % SIZE / COLUMNS;
   const uint32_t x = pixel % SIZE % COLUMNS, y = pixel / SIZE;
   bool drawn;
   if (cases[c].needs & STIPPLED_LINES) {
      /* From row 2 on, eight pixels and eight gaps in turn. The line ends in
       * the diamond of row 61, which is not drawn. */
      drawn = x == 4 && y >= 2 && y <= 60 && !((y - 2) & 8);
   } else if (cases[c].needs & OVERESTIMATE) {
      drawn = x >= 1 && x <= 6; /* All that x = 1.75 to 6.25 touches. */
   } else {
      drawn = x >= 2 && x <= 5;
   }
   return drawn ? (float)(column + 1) : CLEAR;
}

static float
expected_capture(uint32_t vertex)
{
   return vertex / 6 + 1 + 8 * (vertex % 3);
}

/* Print the result of a case. */
static bool
check_results(const float *pixels, const float *captured, unsigned c)
{
   uint32_t stale = 0, coverage = 0, value = 0, first = 0;
   for (uint32_t i = 0; i < SIZE * SIZE; ++i) {
      const float want = expected_pixel(c, i);
      if (pixels[i] == want)
         continue;
      if (!stale && !coverage && !value)
         first = i;
      if (pixels[i] == STALE)
         ++stale;
      else if ((pixels[i] == CLEAR) != (want == CLEAR))
         ++coverage;
      else
         ++value;
   }
   uint32_t vertices = 0, first_vertex = 0;
   if (cases[c].needs & FEEDBACK) {
      for (uint32_t i = 0; i < VERTICES; ++i) {
         if (captured[i] == expected_capture(i))
            continue;
         if (!vertices)
            first_vertex = i;
         ++vertices;
      }
   }
   if (!stale && !coverage && !value && !vertices) {
      printf("ok\n");
      return true;
   }
   printf("FAIL");
   if (stale)
      printf(", %u pixels not even cleared (the render is lost)", stale);
   if (coverage)
      printf(", %u pixels missing or drawn wrongly", coverage);
   if (value)
      printf(", %u with a wrong value", value);
   if (stale || coverage || value)
      printf(", pixel %u,%u is %g and not %g", first % SIZE, first / SIZE,
             pixels[first], expected_pixel(c, first));
   if (vertices)
      printf(", %u wrong vertices captured, vertex %u is %g and not %g",
             vertices, first_vertex, captured[first_vertex],
             expected_capture(first_vertex));
   printf("\n");
   return false;
}

/* Any other GPU, or a software renderer, says nothing about this driver. */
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
has_extension(const char *name)
{
   static VkExtensionProperties extensions[1024];
   static uint32_t n;
   if (!n) {
      n = ARRAY_SIZE(extensions);
      CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &n, extensions));
   }
   for (uint32_t i = 0; i < n; ++i) {
      if (!strcmp(extensions[i].extensionName, name))
         return true;
   }
   return false;
}

/* Create the device with what it has of `needs`, and set `have`. Returns false
 * without 16-bit inputs and outputs. */
static bool
create_device(void)
{
   VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
   };
   VkPhysicalDeviceLineRasterizationFeaturesKHR lines = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR,
      .pNext = &feedback,
   };
   VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
      .pNext = &lines,
   };
   VkPhysicalDeviceShaderObjectFeaturesEXT objects = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .pNext = &barycentric,
   };
   VkPhysicalDevice16BitStorageFeatures storage16 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
      .pNext = &objects,
   };
   VkPhysicalDeviceShaderFloat16Int8Features float16 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
      .pNext = &storage16,
   };
   VkPhysicalDeviceSynchronization2Features sync2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
      .pNext = &float16,
   };
   VkPhysicalDeviceDynamicRenderingFeatures rendering = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
      .pNext = &sync2,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &rendering,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   if (!storage16.storageInputOutput16 || !float16.shaderFloat16 ||
       !features.features.shaderInt16)
      return false;

   /* In the order of `needs`. */
   const bool feature[ARRAY_SIZE(needs)] = {
      objects.shaderObject,
      features.features.geometryShader,
      features.features.tessellationShader,
      feedback.transformFeedback,
      true,
      lines.bresenhamLines && lines.stippledBresenhamLines,
      barycentric.fragmentShaderBarycentric,
   };
   const char *extensions[ARRAY_SIZE(needs)];
   uint32_t count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(needs); ++i) {
      const char *extension = needs[i].extension;
      if (!feature[i] || (extension && !has_extension(extension)))
         continue;
      have |= 1u << i;
      if (extension)
         extensions[count++] = extension;
   }

   /* The other features would ask for more state in each draw. */
   feedback.geometryStreams = VK_FALSE;
   features.features = (VkPhysicalDeviceFeatures){
      .geometryShader = (have & GEOMETRY) ? VK_TRUE : VK_FALSE,
      .tessellationShader = (have & TESSELLATION) ? VK_TRUE : VK_FALSE,
      .shaderInt16 = VK_TRUE,
   };
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &features,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 1,
               .pQueuePriorities = &(float){1},
            },
         .enabledExtensionCount = count,
         .ppEnabledExtensionNames = extensions,
      },
      NULL, &dev));
   return true;
}

int
main(int argc, char **argv)
{
   bool shim = false;
   const char *only = "";
   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--shim")) {
         shim = true;
      } else if (!strncmp(argv[i], "--only=", 7) && argv[i][7]) {
         only = argv[i] + 7;
      } else {
         printf("cannot use \"%s\"\n"
                "Usage: hk-vulkan-vertex-output16 [--shim] [--only=TEXT]\n",
                argv[i]);
         return 1;
      }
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
   VkPhysicalDeviceDriverProperties driver = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &driver,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props);
   printf("%s, %s\n", props.properties.deviceName, driver.driverInfo);
   if (!create_device()) {
      printf("no 16-bit inputs and outputs\n");
      return shim ? 1 : 77;
   }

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
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .commandBufferCount = 1,
      },
      &cmd));
   VkImageView view;
   const VkImage image = create_target(&view);
   VkBuffer pixel_buffer, capture_buffer = VK_NULL_HANDLE;
   float *pixels =
      create_buffer(SIZE * SIZE * sizeof(float),
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, &pixel_buffer);
   float *captured = NULL;
   if (have & FEEDBACK) {
      captured = create_buffer(
         VERTICES * sizeof(float),
         VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT, &capture_buffer);
   }

   unsigned run = 0, skipped = 0, failed = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      if (!strstr(cases[c].name, only))
         continue;
      const unsigned missing = cases[c].needs & ~have;
      if (missing) {
         printf("%s: SKIP", cases[c].name);
         for (unsigned i = 0; i < ARRAY_SIZE(needs); ++i) {
            if (missing & (1u << i))
               printf(", no %s", needs[i].name);
         }
         printf("\n");
         ++skipped;
         continue;
      }
      /* This may be the first to see a fault of the case before, so the name of
       * this case comes after it. */
      if (!shim)
         make_stale(queue, cmd, image);
      printf("%s: ", cases[c].name);
      fflush(stdout);
      ++run;

      const VkResult result =
         record(cmd, c, image, view, pixel_buffer, capture_buffer);
      if (result != VK_SUCCESS) {
         printf("FAIL, vkEndCommandBuffer returned %d\n", result);
         ++failed;
      } else if (shim) {
         printf("recorded\n");
      } else {
         /* No case expects a 0. */
         memset(pixels, 0, SIZE * SIZE * sizeof(float));
         if (captured)
            memset(captured, 0, VERTICES * sizeof(float));
         submit(queue, cmd);
         failed += !check_results(pixels, captured, c);
      }
   }

   if (!run)
      printf("no case ran\n");
   /* The simulated chips have every feature that the cases need. */
   const bool bad = failed || !run || (shim && skipped);
   if (bad)
      printf("FAIL\n");
   else if (skipped)
      printf("pass, %u skipped\n", skipped);
   else
      printf("pass\n");
   return bad;
}
