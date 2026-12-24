/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-viewport-edge: draws in viewports that have an edge between two
 * pixels, checked pixel by pixel. Needs the GPU, run it by hand.
 *
 * A triangle that goes past the viewport on all sides must draw the samples in
 * the viewport, and no others. This is checked for one and for four samples,
 * with one draw per render and with two. With four, an edge can be between the
 * samples of a pixel, and the resolved image tells how many of them the
 * triangle has drawn. To see which ones, it is also drawn with a mask for one
 * sample at a time.
 *
 * Lines and points must still draw the pixels at the edges. The pattern of a
 * stippled line that comes in over an edge must start at its first pixel, with
 * nothing before it.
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

#include "aurora_viewport_edge_shaders.h"

#define VK(call)                                                               \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, (int)r_);                          \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define SIZE        128
#define ALL_SAMPLES UINT32_MAX
#define FORMAT      VK_FORMAT_R8G8B8A8_UNORM

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkPipelineLayout layout;
static VkShaderModule vs, fs;
static VkBuffer readback;
static const uint8_t *pixels;
static bool stipple_supported;
static unsigned failures;

/* The standard sample locations, in 1/16 pixel. */
static const uint8_t samples_1x[][2] = {{8, 8}};
static const uint8_t samples_4x[][2] = {{6, 2}, {14, 6}, {2, 10}, {10, 14}};

struct primitive {
   VkPrimitiveTopology topology;
   bool stipple;
   unsigned vertices;
   /* In pixels. */
   float pos[3][2];
};

#define STIPPLE_PATTERN 0x3b0b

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

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

static struct target
create_target(unsigned samples)
{
   struct target t;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               (samples == 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0),
   };
   VK(vkCreateImage(dev, &info, NULL, &t.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, t.image, &req);
   t.memory = allocate(req, 0);
   VK(vkBindImageMemory(dev, t.image, t.memory, 0));
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VK(vkCreateImageView(dev, &view, NULL, &t.view));
   return t;
}

static void
destroy_target(struct target t)
{
   vkDestroyImageView(dev, t.view, NULL);
   vkDestroyImage(dev, t.image, NULL);
   vkFreeMemory(dev, t.memory, NULL);
}

static VkPipeline
create_pipeline(const struct primitive *prim, const VkViewport *viewport,
                unsigned samples, VkSampleMask mask)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = prim->topology,
   };
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationLineStateCreateInfo line = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO,
      .lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_BRESENHAM,
      .stippledLineEnable = VK_TRUE,
      .lineStippleFactor = 1,
      .lineStipplePattern = STIPPLE_PATTERN,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = prim->stipple ? &line : NULL,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples,
      .pSampleMask = &mask,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline p;
   VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL, &p));
   return p;
}

static void
image_barrier(VkCommandBuffer cb, VkImage image, VkImageLayout old_layout,
              VkImageLayout new_layout)
{
   const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask =
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .image = image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &barrier,
   };
   vkCmdPipelineBarrier2(cb, &dep);
}

/* Draws the samples in the mask of the primitive in white on black, and leaves
 * the (resolved) image in pixels[]. */
static void
render(const struct primitive *prim, VkViewport vp, unsigned samples,
       VkSampleMask mask, unsigned draws)
{
   const struct target single = create_target(1);
   struct target multi = {0};
   if (samples > 1)
      multi = create_target(samples);
   VkPipeline pipeline = create_pipeline(prim, &vp, samples, mask);

   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   VK(vkAllocateCommandBuffers(dev, &cai, &cb));
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   VK(vkBeginCommandBuffer(cb, &bi));
   image_barrier(cb, single.image, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_GENERAL);
   if (samples > 1)
      image_barrier(cb, multi.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL);

   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = samples > 1 ? multi.view : single.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode =
         samples > 1 ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE,
      .resolveImageView = samples > 1 ? single.view : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   vkCmdBeginRendering(cb, &rendering);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   float ndc[3][2];
   for (unsigned i = 0; i < 3; ++i) {
      ndc[i][0] = (prim->pos[i][0] - vp.x) / vp.width * 2 - 1;
      ndc[i][1] = (prim->pos[i][1] - vp.y) / vp.height * 2 - 1;
   }
   vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ndc),
                      ndc);
   for (unsigned i = 0; i < draws; ++i)
      vkCmdDraw(cb, prim->vertices, 1, 0, 0);
   vkCmdEndRendering(cb);

   image_barrier(cb, single.image, VK_IMAGE_LAYOUT_GENERAL,
                 VK_IMAGE_LAYOUT_GENERAL);
   const VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {SIZE, SIZE, 1},
   };
   vkCmdCopyImageToBuffer(cb, single.image, VK_IMAGE_LAYOUT_GENERAL, readback,
                          1, &copy);
   const VkMemoryBarrier2 host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &host,
   };
   vkCmdPipelineBarrier2(cb, &dep);
   VK(vkEndCommandBuffer(cb));

   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   VK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
   VK(vkQueueWaitIdle(queue));

   vkFreeCommandBuffers(dev, pool, 1, &cb);
   vkDestroyPipeline(dev, pipeline, NULL);
   destroy_target(single);
   if (samples > 1)
      destroy_target(multi);
}

static uint8_t
pixel(unsigned x, unsigned y)
{
   return pixels[(y * SIZE + x) * 4];
}

static void
result(const char *what, const VkViewport *vp, unsigned bad, const char *detail)
{
   printf("%s %s, viewport {%g, %g, %g, %g}: %u wrong pixels%s\n",
          bad ? "FAIL" : "ok  ", what, vp->x, vp->y, vp->width, vp->height, bad,
          detail);
   failures += bad > 0;
}

/* Whether a sample is in the viewport in one direction. The hardware rounds to
 * 1/256 pixel. */
static bool
inside(unsigned p, uint8_t sample, float start, float size)
{
   const int a = floorf(start * 256.0f + 0.5f);
   const int b = floorf((start + size) * 256.0f + 0.5f);
   const int at = p * 256 + sample * 16;
   return a < b ? at >= a && at < b : at >= b && at < a;
}

static void
test_triangle(const VkViewport *vp, unsigned samples, VkSampleMask mask,
              unsigned draws)
{
   static const struct primitive triangle = {
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      .vertices = 3,
      .pos = {{-160, -160}, {480, -160}, {-160, 480}},
   };
   const uint8_t (*locations)[2] = samples == 1 ? samples_1x : samples_4x;
   unsigned bad = 0, too_many = 0, first[3] = {0};

   render(&triangle, *vp, samples, mask, draws);
   for (unsigned y = 0; y < SIZE; ++y) {
      for (unsigned x = 0; x < SIZE; ++x) {
         unsigned count = 0;
         for (unsigned s = 0; s < samples; ++s) {
            count += (mask >> s & 1) &&
                     inside(x, locations[s][0], vp->x, vp->width) &&
                     inside(y, locations[s][1], vp->y, vp->height);
         }
         /* The resolve can round the average of some of the samples. */
         const int want = count * 255 / samples, got = pixel(x, y);
         if (abs(got - want) <= (count % samples ? 2 : 0))
            continue;
         too_many += got > want;
         if (!bad++) {
            first[0] = x;
            first[1] = y;
            first[2] = want;
         }
      }
   }

   char what[64], detail[128] = "";
   int length = snprintf(what, sizeof(what), "%ux triangle, %u draw%s", samples,
                         draws, draws > 1 ? "s" : "");
   if (mask != ALL_SAMPLES)
      snprintf(what + length, sizeof(what) - length, ", sample mask %#x", mask);
   if (bad)
      snprintf(detail, sizeof(detail),
               ", %u with too many samples, the first is (%u, %u) = %u, not %u",
               too_many, first[0], first[1], pixel(first[0], first[1]),
               first[2]);
   result(what, vp, bad, detail);
}

/* Lines and points that touch the first pixel of the viewport draw it, and
 * lines go on to the last whole one. */
static void
test_first_pixel(const VkViewport *vp)
{
   const unsigned first = floorf(vp->x), end = floorf(vp->x + vp->width);
   for (unsigned v = 0; v < 2; ++v) {
      const struct primitive line = {
         .topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
         .vertices = 2,
         .pos = {{v ? 50.5f : -20, v ? -20 : 50.5f},
                 {v ? 50.5f : 150, v ? 150 : 50.5f}},
      };
      unsigned bad = 0;
      render(&line, *vp, 1, ALL_SAMPLES, 2);
      for (unsigned i = first; i < end; ++i)
         bad += pixel(v ? 50 : i, v ? i : 50) != 255;
      for (unsigned i = 0; i < first; ++i)
         bad += pixel(v ? 50 : i, v ? i : 50) != 0;
      result(v ? "vertical line" : "horizontal line", vp, bad, "");
   }

   const struct primitive point = {
      .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
      .vertices = 1,
      .pos = {{first + 0.875f, first + 0.875f}},
   };
   render(&point, *vp, 1, ALL_SAMPLES, 2);
   result("point", vp, pixel(first, first) != 255, "");
}

/* Lines that come in over each of the four edges, away from the centers of the
 * pixels in the other direction, so that they start in the first pixel with its
 * center in the viewport. Without the viewport they start a multiple of the
 * pattern before it, as drivers can also count the pixels from there. */
static void
test_stipple(const VkViewport *vp)
{
   for (unsigned i = 0; i < 4; ++i) {
      const bool v = i & 1, backward = i & 2;
      const float start = v ? vp->y : vp->x, size = v ? vp->height : vp->width;
      const int first =
         backward ? ceilf(start + size - 0.5f) - 1 : ceilf(start - 0.5f);
      const float from = backward ? first + 48.9f : first - 31.9f;
      const float to = 55, at = 50.05f;
      const struct primitive line = {
         .topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
         .stipple = true,
         .vertices = 2,
         .pos = {{v ? at : from, v ? from : at}, {v ? at : to, v ? to : at}},
      };

      render(&line, *vp, 1, ALL_SAMPLES, 2);
      unsigned bad = 0;
      char detail[64] = ", pixels ";
      for (int pos = -2; pos < 32; ++pos) {
         const unsigned u = backward ? first - pos : first + pos;
         const bool want = pos >= 0 && (STIPPLE_PATTERN >> (pos & 15) & 1);
         const uint8_t got = pixel(v ? 50 : u, v ? u : 50);
         bad += got != (want ? 255 : 0);
         snprintf(detail + strlen(detail), sizeof(detail) - strlen(detail),
                  "%s%u", pos ? "" : "|", got == 255);
      }
      static const char *names[] = {
         "stippled line from the left",
         "stippled line from the top",
         "stippled line from the right",
         "stippled line from the bottom",
      };
      result(names[i], vp, bad, detail);
   }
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
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("%s\n", props.deviceName);

   bool has_lines = false;
   VK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, NULL));
   VkExtensionProperties *extensions = calloc(count, sizeof(*extensions));
   VK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &count, extensions));
   for (uint32_t i = 0; i < count; ++i)
      has_lines |= !strcmp(extensions[i].extensionName,
                           VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME);
   free(extensions);

   VkPhysicalDeviceLineRasterizationFeatures lines = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES,
   };
   VkPhysicalDeviceFeatures2 supported = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = has_lines ? &lines : NULL,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &supported);
   stipple_supported = lines.bresenhamLines && lines.stippledBresenhamLines;
   lines = (VkPhysicalDeviceLineRasterizationFeatures){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES,
      .bresenhamLines = VK_TRUE,
      .stippledBresenhamLines = VK_TRUE,
   };

   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = stipple_supported ? &lines : NULL,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const char *line_extension = VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = stipple_supported ? 1 : 0,
      .ppEnabledExtensionNames = &line_extension,
   };
   VK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));
   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      .size = 6 * sizeof(float),
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push,
   };
   VK(vkCreatePipelineLayout(dev, &layout_info, NULL, &layout));
   const VkShaderModuleCreateInfo vs_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(viewport_edge_vert),
      .pCode = viewport_edge_vert,
   };
   const VkShaderModuleCreateInfo fs_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(viewport_edge_frag),
      .pCode = viewport_edge_frag,
   };
   VK(vkCreateShaderModule(dev, &vs_info, NULL, &vs));
   VK(vkCreateShaderModule(dev, &fs_info, NULL, &fs));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VK(vkCreateBuffer(dev, &buffer_info, NULL, &readback));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, readback, &req);
   VkDeviceMemory memory =
      allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK(vkBindBufferMemory(dev, readback, memory, 0));
   VK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&pixels));
}

int
main(void)
{
   static const VkViewport viewports[] = {
      /* From the bug report: from 10.7 to 100.2. */
      {10.7f, 10.7f, 89.5f, 89.5f, 0, 1},
      /* To the center of a pixel, and between the edge and the samples. */
      {10.3f, 10.3f, 90.2f, 90.2f, 0, 1},
      {10.9f, 10.9f, 89.2f, 89.2f, 0, 1},
      /* Flipped, past the target, and with whole edges. */
      {10.7f, 100.2f, 89.9f, -89.9f, 0, 1},
      {-20.4f, 20.6f, 200, 90.7f, 0, 1},
      {10, 20, 90, 70, 0, 1},
   };

   init();
   for (unsigned i = 0; i < sizeof(viewports) / sizeof(viewports[0]); ++i) {
      for (unsigned samples = 1; samples <= 4; samples += 3) {
         test_triangle(&viewports[i], samples, ALL_SAMPLES, 1);
         test_triangle(&viewports[i], samples, ALL_SAMPLES, 2);
      }
      for (unsigned s = 0; s < 4; ++s)
         test_triangle(&viewports[i], 4, 1u << s, 1);
   }
   test_first_pixel(&viewports[0]);
   if (stipple_supported)
      test_stipple(&viewports[0]);
   else
      printf("skip stippled lines: not supported\n");

   printf("%s\n", failures ? "FAIL" : "PASS");
   return failures ? 1 : 0;
}
