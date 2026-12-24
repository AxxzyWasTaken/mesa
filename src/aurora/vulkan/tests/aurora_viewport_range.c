/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-viewport-range: draws triangles, lines and points with corners far
 * outside of the framebuffer, in viewports that are larger than it or start far
 * left of or above it. Needs the GPU, run it by hand.
 *
 * Each render has three draws of the same primitive, each in its own third of
 * the target: in an ordinary viewport, in the one to test, and in an ordinary
 * one again. The vertices are placed so that they are at the same pixels each
 * time, so the target has to show one primitive. Every pixel is checked against
 * the primitive: whether it is drawn, and the interpolated position and depth.
 * Some triangles have corners with different w, also behind the viewer.
 *
 * Exit status: 0 pass, 1 fail, 2 error.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "aurora/lib/tests/viewport_range.h"
#include "aurora_viewport_range_shaders.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

#define VK(call)                                                               \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, (int)r_);                          \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define FORMAT VK_FORMAT_R32G32B32A32_SFLOAT

enum stage {
   VERT,
   VERT_INDEX,
   VERT_CLIP,
   VERT_XFB,
   VERT_XFB_EMPTY,
   TESC,
   TESE,
   GEOM,
   GEOM_INDEX,
   MESH,
   MESH_INDEX,
   FRAG,
   STAGES,
};

static const struct {
   VkShaderStageFlagBits stage;
   const uint32_t *code;
   size_t size;
} stages[STAGES] = {
#define S(name, stage, code) [name] = {VK_SHADER_STAGE_##stage, code, sizeof(code)}
   S(VERT, VERTEX_BIT, viewport_range_vert),
   S(VERT_INDEX, VERTEX_BIT, viewport_range_vert_index),
   S(VERT_CLIP, VERTEX_BIT, viewport_range_vert_clip),
   S(VERT_XFB, VERTEX_BIT, viewport_range_vert_xfb),
   S(VERT_XFB_EMPTY, VERTEX_BIT, viewport_range_vert_xfb_empty),
   S(TESC, TESSELLATION_CONTROL_BIT, viewport_range_tesc),
   S(TESE, TESSELLATION_EVALUATION_BIT, viewport_range_tese),
   S(GEOM, GEOMETRY_BIT, viewport_range_geom),
   S(GEOM_INDEX, GEOMETRY_BIT, viewport_range_geom_index),
   S(MESH, MESH_BIT_EXT, viewport_range_mesh),
   S(MESH_INDEX, MESH_BIT_EXT, viewport_range_mesh_index),
   S(FRAG, FRAGMENT_BIT, viewport_range_frag),
#undef S
};

enum need {
   NEED_GEOMETRY = 1 << 0,
   NEED_TESSELLATION = 1 << 1,
   NEED_MESH = 1 << 2,
   NEED_XFB = 1 << 3,
   NEED_VIEWPORTS = 1 << 4,
   NEED_VERTEX_INDEX = 1 << 5,
   NEED_CLIP = 1 << 6,
   NEED_LARGE_POINTS = 1 << 7,
   NEED_CONSERVATIVE = 1 << 8,
};

static const struct mode {
   const char *name;
   unsigned stages, need;
   VkPrimitiveTopology topology;
   bool fixed_viewport, index;
   unsigned samples;
} modes[] = {
#define TRIANGLE_LIST VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
   {"vertex shader", 1 << VERT, 0, TRIANGLE_LIST, false, false, 1},
   {"viewport fixed in the pipeline", 1 << VERT, 0, TRIANGLE_LIST, true, false,
    1},
   {"4 samples", 1 << VERT, 0, TRIANGLE_LIST, false, false, 4},
   {"viewport index", 1 << VERT_INDEX, NEED_VIEWPORTS | NEED_VERTEX_INDEX,
    TRIANGLE_LIST, false, true, 1},
   {"clip distance", 1 << VERT_CLIP, NEED_CLIP, TRIANGLE_LIST, false, false, 1},
   {"transform feedback", 1 << VERT_XFB, NEED_XFB, TRIANGLE_LIST, false, false,
    1},
   {"feedback buffer without an output", 1 << VERT_XFB_EMPTY, NEED_XFB,
    TRIANGLE_LIST, false, false, 1},
   {"conservative rasterization", 1 << VERT, NEED_CONSERVATIVE, TRIANGLE_LIST,
    false, false, 1},
   {"tessellation", 1 << VERT | 1 << TESC | 1 << TESE, NEED_TESSELLATION,
    VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, false, false, 1},
   {"geometry shader", 1 << VERT | 1 << GEOM, NEED_GEOMETRY, TRIANGLE_LIST,
    false, false, 1},
   {"geometry shader, viewport index", 1 << VERT | 1 << GEOM_INDEX,
    NEED_GEOMETRY | NEED_VIEWPORTS, TRIANGLE_LIST, false, true, 1},
   {"mesh shader", 1 << MESH, NEED_MESH, TRIANGLE_LIST, false, false, 1},
   {"mesh shader, viewport index", 1 << MESH_INDEX, NEED_MESH | NEED_VIEWPORTS,
    TRIANGLE_LIST, false, true, 1},
   {"lines", 1 << VERT, 0, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false, false, 1},
   {"points", 1 << VERT, NEED_LARGE_POINTS, VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
    false, false, 1},
};

struct push {
   float corner[3][4];
   float viewport[4];
   float point_size;
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkFence fence;
static VkPipelineLayout layout;
static VkShaderStageFlags push_stages;
static VkShaderModule modules[STAGES];
static VkBuffer readback, captured;
static const float (*pixels)[4];
static float (*positions)[4];
static VkImage image, image_4x;
static VkImageView view, view_4x;
static unsigned have;

static PFN_vkCmdDrawMeshTasksEXT draw_mesh;
static PFN_vkCmdBindTransformFeedbackBuffersEXT bind_xfb;
static PFN_vkCmdBeginTransformFeedbackEXT begin_xfb;
static PFN_vkCmdEndTransformFeedbackEXT end_xfb;

static VkDeviceMemory
allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(pdev, &props);
   for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits & (1u << i)) ||
          (props.memoryTypes[i].propertyFlags & flags) != flags)
         continue;
      const VkMemoryAllocateInfo info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = i,
      };
      VkDeviceMemory memory;
      VK(vkAllocateMemory(dev, &info, NULL, &memory));
      return memory;
   }
   fprintf(stderr, "no memory type\n");
   exit(2);
}

static void
create_target(unsigned samples, VkImage *out, VkImageView *out_view)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               (samples == 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0),
   };
   VK(vkCreateImage(dev, &info, NULL, out));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, *out, &req);
   VK(vkBindImageMemory(dev, *out, allocate(req, 0), 0));
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = *out,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VK(vkCreateImageView(dev, &view_info, NULL, out_view));
}

static VkBuffer
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, void **map)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
   };
   VkBuffer buffer;
   VK(vkCreateBuffer(dev, &info, NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   VkDeviceMemory memory =
      allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK(vkBindBufferMemory(dev, buffer, memory, 0));
   VK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, map));
   return buffer;
}

/* The viewports of a draw. One that writes an index uses the last one. */
static unsigned
set_viewports(const struct mode *mode, VkViewport vp, VkViewport out[3])
{
   if (!mode->index) {
      out[0] = vp;
      return 1;
   }
   out[0] = out[1] = (VkViewport){0, 0, 1, 1, 0, 1};
   out[2] = vp;
   return 3;
}

static VkPipeline
create_pipeline(const struct mode *mode, VkViewport vp)
{
   VkPipelineShaderStageCreateInfo infos[STAGES];
   uint32_t count = 0;
   for (unsigned s = 0; s < STAGES; ++s) {
      if (s == FRAG || (mode->stages & (1 << s)))
         infos[count++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = stages[s].stage,
            .module = modules[s],
            .pName = "main",
         };
   }
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = mode->topology,
   };
   const VkPipelineTessellationStateCreateInfo ts = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
      .patchControlPoints = 3,
   };
   VkViewport viewports[3];
   const unsigned viewport_count = set_viewports(mode, vp, viewports);
   const VkRect2D scissors[3] = {{{0}}};
   const VkPipelineViewportStateCreateInfo vs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = viewport_count,
      .pViewports = viewports,
      .scissorCount = viewport_count,
      .pScissors = scissors,
   };
   const VkPipelineRasterizationConservativeStateCreateInfoEXT conservative = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
      .conservativeRasterizationMode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = mode->need & NEED_CONSERVATIVE ? &conservative : NULL,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = mode->samples,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkDynamicState states[] = {VK_DYNAMIC_STATE_SCISSOR,
                                    VK_DYNAMIC_STATE_VIEWPORT};
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = mode->fixed_viewport ? 1 : 2,
      .pDynamicStates = states,
   };
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const bool mesh = mode->need & NEED_MESH;
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = count,
      .pStages = infos,
      .pVertexInputState = mesh ? NULL : &vi,
      .pInputAssemblyState = mesh ? NULL : &ia,
      .pTessellationState = &ts,
      .pViewportState = &vs,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dynamic,
      .layout = layout,
   };
   VkPipeline pipeline;
   VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                &pipeline));
   return pipeline;
}

static const VkViewport ordinary = {0, 0, SIZE, SIZE, 0, 1};

/* pipelines: for the ordinary viewport and for vp. */
static void
render(const struct mode *mode, const VkPipeline pipelines[2], VkViewport vp,
       const double corner[3][3])
{
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK(vkBeginCommandBuffer(cmd, &begin));

   const VkImageLayout attachment = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   VkImageMemoryBarrier barriers[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         .newLayout = attachment,
         .image = image,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
   };
   barriers[1] = barriers[0];
   barriers[1].image = image_4x;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0,
                        NULL, 0, NULL, 2, barriers);

   VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = attachment,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   if (mode->samples > 1) {
      color.imageView = view_4x;
      color.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      color.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      color.resolveImageView = view;
      color.resolveImageLayout = attachment;
   }
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   vkCmdBeginRendering(cmd, &rendering);

   const bool mesh = mode->need & NEED_MESH;
   const bool xfb = mode->stages & (1 << VERT_XFB);
   for (unsigned band = 0; band < 3; ++band) {
      const VkViewport v = band == 1 ? vp : ordinary;
      VkViewport viewports[3];
      const unsigned count = set_viewports(mode, v, viewports);
      const VkRect2D scissor = {{0, band * BAND}, {SIZE, BAND}};
      const VkRect2D scissors[3] = {scissor, scissor, scissor};

      if (band == 0 || mode->fixed_viewport)
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                           pipelines[band == 1]);
      if (!mode->fixed_viewport)
         vkCmdSetViewport(cmd, 0, count, viewports);
      vkCmdSetScissor(cmd, 0, count, scissors);

      struct push push = {
         .viewport = {v.x, v.y, v.width, v.height},
         .point_size = POINT_SIZE,
      };
      for (unsigned i = 0; i < 3; ++i)
         for (unsigned c = 0; c < 3; ++c)
            push.corner[i][c] = corner[i][c];
      vkCmdPushConstants(cmd, layout, push_stages, 0, sizeof(push), &push);

      const VkDeviceSize offset = band * 9 * 16, size = 9 * 16;
      if (xfb) {
         bind_xfb(cmd, 0, 1, &captured, &offset, &size);
         begin_xfb(cmd, 0, 0, NULL, NULL);
      }
      /* More than two triangles, so that no driver takes a shortcut. */
      if (mesh)
         draw_mesh(cmd, 1, 1, 1);
      else if (mode->topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST)
         for (unsigned i = 0; i < 3; ++i)
            vkCmdDraw(cmd, 2, 1, i, 0);
      else
         vkCmdDraw(cmd, 9, 1, 0, 0);
      if (xfb)
         end_xfb(cmd, 0, 0, NULL, NULL);
   }
   vkCmdEndRendering(cmd);

   barriers[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
   barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
   barriers[0].oldLayout = attachment;
   barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        barriers);
   const VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {SIZE, SIZE, 1},
   };
   vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          readback, 1, &copy);
   const VkMemoryBarrier host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0,
                        NULL);
   VK(vkEndCommandBuffer(cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VK(vkQueueSubmit(queue, 1, &submit, fence));
   VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ull));
   VK(vkResetFences(dev, 1, &fence));
}

/* The positions that all three draws have captured. */
static unsigned
check_bands(VkViewport vp, const double corner[3][3])
{
   unsigned wrong = 0;
   for (unsigned band = 0; band < 3; ++band) {
      const VkViewport v = band == 1 ? vp : ordinary;
      const struct viewport viewport = {v.x, v.y, v.width, v.height};
      wrong += check_captured((const float (*)[4])positions + band * 9, 9,
                              &viewport, corner, 0);
   }
   return wrong;
}

static void
init(void)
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
   VK(vkCreateInstance(&instance_info, NULL, &instance));
   uint32_t count = 1;
   const VkResult res = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if (res < 0 || !count) {
      fprintf(stderr, "no device\n");
      exit(2);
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

   bool has_mesh = false, has_xfb = false, has_conservative = false;
   VK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, NULL));
   VkExtensionProperties *extensions = calloc(count, sizeof(*extensions));
   VK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, extensions));
   for (uint32_t i = 0; i < count; ++i) {
      const char *name = extensions[i].extensionName;
      has_mesh |= !strcmp(name, VK_EXT_MESH_SHADER_EXTENSION_NAME);
      has_xfb |= !strcmp(name, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
      has_conservative |=
         !strcmp(name, VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME);
   }
   free(extensions);

   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = has_xfb ? &xfb : NULL,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = has_mesh ? (void *)&mesh : mesh.pNext,
   };
   VkPhysicalDeviceFeatures2 supported = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &supported);
   const VkPhysicalDeviceFeatures *f = &supported.features;
   have = (f->geometryShader ? NEED_GEOMETRY : 0) |
          (f->tessellationShader ? NEED_TESSELLATION : 0) |
          (mesh.meshShader ? NEED_MESH : 0) |
          (xfb.transformFeedback ? NEED_XFB : 0) |
          (f->multiViewport ? NEED_VIEWPORTS : 0) |
          (f12.shaderOutputViewportIndex ? NEED_VERTEX_INDEX : 0) |
          (f->shaderClipDistance ? NEED_CLIP : 0) |
          (f->largePoints ? NEED_LARGE_POINTS : 0) |
          (has_conservative ? NEED_CONSERVATIVE : 0);

   /* Only what the test uses. */
   const VkPhysicalDeviceFeatures features = {
      .geometryShader = f->geometryShader,
      .tessellationShader = f->tessellationShader,
      .multiViewport = f->multiViewport,
      .shaderClipDistance = f->shaderClipDistance,
      .largePoints = f->largePoints,
   };
   xfb.geometryStreams = VK_FALSE;
   mesh = (VkPhysicalDeviceMeshShaderFeaturesEXT){
      .sType = mesh.sType,
      .pNext = mesh.pNext,
      .meshShader = mesh.meshShader,
   };
   f12 = (VkPhysicalDeviceVulkan12Features){
      .sType = f12.sType,
      .pNext = f12.pNext,
      .shaderOutputViewportIndex = f12.shaderOutputViewportIndex,
      .shaderOutputLayer = f12.shaderOutputLayer,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .dynamicRendering = VK_TRUE,
      .maintenance4 = VK_TRUE,
   };
   const char *names[3];
   uint32_t name_count = 0;
   if (has_mesh)
      names[name_count++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;
   if (has_xfb)
      names[name_count++] = VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME;
   if (has_conservative)
      names[name_count++] = VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME;
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = name_count,
      .ppEnabledExtensionNames = names,
      .pEnabledFeatures = &features,
   };
   VK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);
   if (have & NEED_MESH)
      draw_mesh = (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(
         dev, "vkCmdDrawMeshTasksEXT");
   if (have & NEED_XFB) {
      bind_xfb =
         (PFN_vkCmdBindTransformFeedbackBuffersEXT)vkGetDeviceProcAddr(
            dev, "vkCmdBindTransformFeedbackBuffersEXT");
      begin_xfb = (PFN_vkCmdBeginTransformFeedbackEXT)vkGetDeviceProcAddr(
         dev, "vkCmdBeginTransformFeedbackEXT");
      end_xfb = (PFN_vkCmdEndTransformFeedbackEXT)vkGetDeviceProcAddr(
         dev, "vkCmdEndTransformFeedbackEXT");
   }

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VkCommandPool pool;
   VK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .commandBufferCount = 1,
   };
   VK(vkAllocateCommandBuffers(dev, &cmd_info, &cmd));
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VK(vkCreateFence(dev, &fence_info, NULL, &fence));

   push_stages = VK_SHADER_STAGE_VERTEX_BIT |
                 (have & NEED_MESH ? VK_SHADER_STAGE_MESH_BIT_EXT : 0);
   const VkPushConstantRange push = {push_stages, 0, sizeof(struct push)};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   VK(vkCreatePipelineLayout(dev, &layout_info, NULL, &layout));
   for (unsigned s = 0; s < STAGES; ++s) {
      const VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = stages[s].size,
         .pCode = stages[s].code,
      };
      if (!(have & NEED_MESH) &&
          stages[s].stage == VK_SHADER_STAGE_MESH_BIT_EXT)
         continue;
      if (!(have & NEED_XFB) && (s == VERT_XFB || s == VERT_XFB_EMPTY))
         continue;
      VK(vkCreateShaderModule(dev, &info, NULL, &modules[s]));
   }

   create_target(1, &image, &view);
   create_target(4, &image_4x, &view_4x);
   readback = create_buffer(SIZE * SIZE * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            (void **)&pixels);
   captured = create_buffer(
      27 * 16,
      have & NEED_XFB ? VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT
                      : VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      (void **)&positions);
}

int
main(int argc, char **argv)
{
   static const struct {
      const char *name;
      VkViewport vp;
   } viewports[] = {
      {"all of the largest framebuffer", {0, 0, 16384, 16384, 0, 1}},
      {"8K, 4 times", {0, 0, 30720, 17280, 0, 1}},
      {"4K, 3 times, the middle", {-3840, -2160, 11520, 6480, 0, 1}},
      {"4K, 8.5 times", {-14848, -8352, 32768, 18432, 0, 1}},
      {"upside down", {0, 24576, 24576, -24576, 0, 1}},
      {"wide", {-20000, -20, 24000, 420, 0, 1}},
      {"high", {-20, -20000, 420, 24000, 0, 1}},
      /* Like the ordinary one, so that only x changes between them. */
      {"wide, as high as the framebuffer", {-20000, 0, 24000, SIZE, 0, 1}},
   };
   unsigned wrong = 0, draws = 0;

   setvbuf(stdout, NULL, _IOLBF, 0);
   init();
   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
      const struct mode *mode = &modes[m];
      if (mode->need & ~have) {
         printf("%s: skipped, not supported\n", mode->name);
         continue;
      }

      const struct look look = {
         .primitive =
            mode->topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST  ? POINTS
            : mode->topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ? LINES
                                                                : TRIANGLES,
         .clip = mode->need & NEED_CLIP,
         .conservative = mode->need & NEED_CONSERVATIVE,
         .samples = mode->samples,
         .list = argc > 1 && !strcmp(argv[1], "list"),
      };
      unsigned mode_wrong = 0;
      double worst = 0;
      for (unsigned v = 0; v < ARRAY_SIZE(viewports); ++v) {
         const VkViewport vp = viewports[v].vp;
         const struct viewport tested = {vp.x, vp.y, vp.width, vp.height};
         VkPipeline pipelines[2];
         for (unsigned i = 0; i < 2; ++i)
            pipelines[i] = create_pipeline(mode, i ? vp : ordinary);

         unsigned viewport_wrong = 0;
         struct result sum = {0};
         unsigned sum_captured = 0;
         for (unsigned i = 0; i < SHAPES; ++i) {
            double corner[3][3];
            shape(look.primitive, &tested, i, corner);
            memset(positions, 0, 27 * 16);
            render(mode, pipelines, vp, corner);
            const struct result r = check_pixels(&look, pixels, corner);
            const unsigned captured_wrong =
               mode->stages & (1 << VERT_XFB) ? check_bands(vp, corner) : 0;
            const bool bad =
               r.missing || r.extra || r.moved || r.depth || captured_wrong;
            ++draws;
            viewport_wrong += bad;
            sum.missing += r.missing;
            sum.extra += r.extra;
            sum.moved += r.moved;
            sum.depth += r.depth;
            sum_captured += captured_wrong;
            sum.ordinary += r.ordinary;
            worst = fmax(worst, r.worst);
         }
         if (viewport_wrong)
            printf("%s, %s: %u of %u wrong: %u pixels missing, %u too many, %u "
                   "with a wrong position, %u with a wrong depth (%u of all "
                   "these in the ordinary viewports), %u captured vertices\n",
                   mode->name, viewports[v].name, viewport_wrong, SHAPES,
                   sum.missing, sum.extra, sum.moved, sum.depth, sum.ordinary,
                   sum_captured);
         mode_wrong += viewport_wrong;
         for (unsigned i = 0; i < 2; ++i)
            vkDestroyPipeline(dev, pipelines[i], NULL);
      }
      printf("%s: %u of %u wrong, positions at most %.3f pixels off\n",
             mode->name, mode_wrong,
             (unsigned)(SHAPES * ARRAY_SIZE(viewports)), worst);
      wrong += mode_wrong;
   }

   printf("%s: %u of %u wrong\n", wrong ? "FAIL" : "PASS", wrong, draws);
   return wrong ? 1 : 0;
}
