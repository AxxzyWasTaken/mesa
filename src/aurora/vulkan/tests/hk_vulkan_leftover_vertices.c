/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tessellated draws whose last patch lacks vertices.
 *
 * With 3 vertices per patch and 8 per instance, two vertices of each instance
 * are left over. The specification discards an incomplete patch, and the next
 * instance starts with a new one. The driver runs the vertex shader and the
 * control shader in compute kernels, and the control shader has to skip what is
 * left over from the instances before its own.
 *
 * Each patch is one triangle in a cell of its own: a column for each three
 * vertices, a row for each instance. A pixel is the numbers of the three
 * vertices that the control shader read, so it shows where a wrong patch comes
 * from. All pixels are compared. With transform feedback the same numbers are
 * captured and compared too.
 *
 * Every kind of draw runs with 8 vertices and one instance, three instances,
 * and three instances with a first vertex and instance above 0. Two controls do
 * not depend on the leftover vertices: 6 vertices are two whole patches, and 2
 * are none, so nothing is drawn.
 *
 * The no-op DRM shim runs nothing, so --shim stops after vkEndCommandBuffer.
 *
 * Usage: hk-vulkan-leftover-vertices [--shim]
 * Prints the GPU and the driver build, what the driver supports, a line for
 * each case, then "pass" or "FAIL". A failed case names the instances that lack
 * triangles, then the first wrong pixel: "0:6 0:7 1:0" is a patch of vertices 6
 * and 7 of instance 0 and vertex 0 of instance 1.
 * Exit status 0 = pass, 1 = fail, wrong arguments or no Vulkan driver at all,
 * 77 = no Apple GPU, or not supported on it (1 with --shim).
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_leftover_vertices_vert.spv.h"
#include "hk_vulkan_leftover_vertices_tesc.spv.h"
#include "hk_vulkan_leftover_vertices_tese.spv.h"
#include "hk_vulkan_leftover_vertices_tese_capture.spv.h"
#include "hk_vulkan_leftover_vertices_geom.spv.h"
#include "hk_vulkan_leftover_vertices_frag.spv.h"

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
#define CELL          16u /* Pixels in each direction, as in the shader. */
#define FORMAT        VK_FORMAT_R8G8B8A8_UINT
#define CAPTURED      32u /* Vertices. No draw has more than 18. */
#define RESTART       UINT32_MAX
#define TIMEOUT_NS    UINT64_C(20000000000)

enum draw {
   DRAW_DIRECT,
   DRAW_INDEXED,
   DRAW_INDIRECT,
   DRAW_INDEXED_INDIRECT,
   DRAW_COUNT, /* Three records, but the buffer says 2. */
   DRAW_RESTART,
   DRAW_GEOMETRY,
   DRAW_FEEDBACK,
   DRAWS,
};
static const char *const draw_names[DRAWS] = {
   [DRAW_DIRECT] = "direct",
   [DRAW_INDEXED] = "indexed",
   [DRAW_INDIRECT] = "indirect",
   [DRAW_INDEXED_INDIRECT] = "indexed indirect",
   [DRAW_COUNT] = "indirect with a count buffer",
   [DRAW_RESTART] = "indexed with primitive restart",
   [DRAW_GEOMETRY] = "direct with a geometry shader",
   [DRAW_FEEDBACK] = "direct with transform feedback",
};

/* The order of the vertices in an indexed draw. */
static const uint32_t indices[] = {5, 3, 4, 1, 2, 0, 7, 6};

/* How many vertices an instance has, and other draws of the same patches. */
static const struct vertices {
   uint32_t count;
   uint32_t split[2]; /* In two draws. The second starts at vertex 3. */
   uint32_t restart_count, restart[9]; /* As in indices, but in two runs. */
} leftover = {8, {4, 5}, 9, {5, 3, 4, 7, RESTART, 1, 2, 0, 6}},
  complete = {6, {3, 3}, 7, {5, 3, 4, RESTART, 1, 2, 0}},
  no_patch = {2, {2, 2}, 3, {5, RESTART, 3}};

static const struct test_case {
   const struct vertices *vertices;
   uint32_t instances, first_vertex, first_instance;
} cases[] = {
   {&leftover, 1, 0, 0},
   {&leftover, 3, 0, 0},
   {&leftover, 3, 3, 1},
   {&complete, 3, 0, 0},
   {&no_patch, 3, 0, 0},
};

/* The three vertices of a patch, numbered as in the vertex shader. */
struct patch {
   uint32_t ids[3];
};

/* What the draws read, and the results. */
struct data {
   uint32_t indices[ARRAY_SIZE(indices)], restart[9];
   VkDrawIndirectCommand single, count[3];
   VkDrawIndexedIndirectCommand indexed;
   uint32_t draw_count;
   struct patch captured[CAPTURED];
   uint8_t pixels[SIZE * SIZE][4];
};

static VkPhysicalDevice pdev;
static VkDevice dev;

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

static VkBuffer
create_data(struct data **map)
{
   VkBuffer buffer;
   CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sizeof(struct data),
         .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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

static void
fill_data(struct data *data, const struct test_case *t)
{
   const struct vertices *v = t->vertices;
   const uint32_t instances = t->instances;
   const uint32_t vertex = t->first_vertex, instance = t->first_instance;

   memset(data, 0, sizeof(*data));
   memcpy(data->indices, indices, sizeof(indices));
   memcpy(data->restart, v->restart, sizeof(v->restart));
   data->single =
      (VkDrawIndirectCommand){v->count, instances, vertex, instance};
   data->indexed =
      (VkDrawIndexedIndirectCommand){v->count, instances, 0, vertex, instance};
   data->count[0] =
      (VkDrawIndirectCommand){v->split[0], instances, vertex, instance};
   data->count[1] =
      (VkDrawIndirectCommand){v->split[1], instances, vertex + 3, instance};
   /* Behind the count. It would show in a column that has to be empty. */
   data->count[2] = (VkDrawIndirectCommand){3, instances, vertex + 6, instance};
   data->draw_count = 2;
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
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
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
create_pipeline(VkPipelineLayout layout, bool geometry, bool feedback)
{
   const struct {
      VkShaderStageFlagBits stage;
      const uint32_t *code;
      size_t size;
   } shaders[] = {
      {VK_SHADER_STAGE_VERTEX_BIT, vert_spv, sizeof(vert_spv)},
      {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, tesc_spv, sizeof(tesc_spv)},
      {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
       feedback ? tese_capture_spv : tese_spv,
       feedback ? sizeof(tese_capture_spv) : sizeof(tese_spv)},
      {VK_SHADER_STAGE_FRAGMENT_BIT, frag_spv, sizeof(frag_spv)},
      {VK_SHADER_STAGE_GEOMETRY_BIT, geom_spv, sizeof(geom_spv)},
   };
   const uint32_t stage_count = ARRAY_SIZE(shaders) - (geometry ? 0 : 1);
   VkPipelineShaderStageCreateInfo stages[ARRAY_SIZE(shaders)];
   for (uint32_t i = 0; i < stage_count; ++i) {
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
   const VkDynamicState restart = VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &restart,
   };
   VkPipeline pipeline;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &rendering,
         .stageCount = stage_count,
         .pStages = stages,
         .pVertexInputState = &vertex_input,
         .pInputAssemblyState = &input_assembly,
         .pTessellationState = &tessellation,
         .pViewportState = &viewports,
         .pRasterizationState = &rasterization,
         .pMultisampleState = &multisample,
         .pColorBlendState = &blending,
         .pDynamicState = &dynamic,
         .layout = layout,
      },
      NULL, &pipeline));
   for (uint32_t i = 0; i < stage_count; ++i)
      vkDestroyShaderModule(dev, stages[i].module, NULL);
   return pipeline;
}

static void
record_draw(VkCommandBuffer cmd, enum draw draw, const struct test_case *t,
            VkBuffer buffer)
{
   const struct vertices *v = t->vertices;
   vkCmdSetPrimitiveRestartEnable(cmd, draw == DRAW_RESTART);
   switch (draw) {
   case DRAW_DIRECT:
   case DRAW_GEOMETRY:
   case DRAW_FEEDBACK:
      vkCmdDraw(cmd, v->count, t->instances, t->first_vertex,
                t->first_instance);
      break;
   case DRAW_INDEXED:
      vkCmdBindIndexBuffer(cmd, buffer, offsetof(struct data, indices),
                           VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, v->count, t->instances, 0, t->first_vertex,
                       t->first_instance);
      break;
   case DRAW_INDIRECT:
      vkCmdDrawIndirect(cmd, buffer, offsetof(struct data, single), 1, 0);
      break;
   case DRAW_INDEXED_INDIRECT:
      vkCmdBindIndexBuffer(cmd, buffer, offsetof(struct data, indices),
                           VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexedIndirect(cmd, buffer, offsetof(struct data, indexed), 1,
                               0);
      break;
   case DRAW_COUNT:
      vkCmdDrawIndirectCount(cmd, buffer, offsetof(struct data, count), buffer,
                             offsetof(struct data, draw_count), 3,
                             sizeof(VkDrawIndirectCommand));
      break;
   case DRAW_RESTART:
      vkCmdBindIndexBuffer(cmd, buffer, offsetof(struct data, restart),
                           VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(cmd, v->restart_count, t->instances, 0, t->first_vertex,
                       t->first_instance);
      break;
   case DRAWS:
      break;
   }
}

static void
record_captured_draw(VkCommandBuffer cmd, enum draw draw,
                     const struct test_case *t, VkBuffer buffer)
{
   GET(vkCmdBindTransformFeedbackBuffersEXT);
   GET(vkCmdBeginTransformFeedbackEXT);
   GET(vkCmdEndTransformFeedbackEXT);
   vkCmdBindTransformFeedbackBuffersEXT_(
      cmd, 0, 1, &buffer, &(VkDeviceSize){offsetof(struct data, captured)},
      &(VkDeviceSize){CAPTURED * sizeof(struct patch)});
   vkCmdBeginTransformFeedbackEXT_(cmd, 0, 0, NULL, NULL);
   record_draw(cmd, draw, t, buffer);
   vkCmdEndTransformFeedbackEXT_(cmd, 0, 0, NULL, NULL);
}

static void
memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage,
               VkAccessFlags2 src, VkPipelineStageFlags2 dst_stage,
               VkAccessFlags2 dst)
{
   vkCmdPipelineBarrier2(
      cmd, &(VkDependencyInfo){
              .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
              .memoryBarrierCount = 1,
              .pMemoryBarriers =
                 &(VkMemoryBarrier2){
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = src_stage,
                    .srcAccessMask = src,
                    .dstStageMask = dst_stage,
                    .dstAccessMask = dst,
                 },
           });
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

/* A patch that the draw has to have. */
static struct patch
expected_patch(enum draw draw, const struct test_case *t, uint32_t instance,
               uint32_t patch)
{
   const bool indexed = draw == DRAW_INDEXED || draw == DRAW_INDEXED_INDIRECT ||
                        draw == DRAW_RESTART;
   struct patch p;
   for (uint32_t i = 0; i < 3; ++i) {
      const uint32_t at = patch * 3 + i;
      p.ids[i] = (t->first_instance + instance + 1) * 16 + t->first_vertex +
                 (indexed ? indices[at] : at);
   }
   return p;
}

static void
set_pixel(uint8_t pixel[4], const struct patch *p, uint8_t alpha)
{
   for (unsigned i = 0; i < 3; ++i)
      pixel[i] = p->ids[i];
   pixel[3] = alpha;
}

/* The picture that the draw has to make. */
static void
create_picture(uint8_t (*picture)[4], enum draw draw, const struct test_case *t,
               uint8_t clear)
{
   for (uint32_t i = 0; i < SIZE * SIZE; ++i)
      set_pixel(picture[i], &(struct patch){{0}}, clear);
   const uint32_t patches = t->vertices->count / 3;
   for (uint32_t i = 0; i < t->instances * patches; ++i) {
      const struct patch p = expected_patch(draw, t, i / patches, i % patches);
      const uint32_t left = p.ids[0] % 16 / 3 * CELL;
      const uint32_t top = (p.ids[0] / 16 - 1) * CELL;
      /* The corners are at 1,1 and 14.5,1 and 1,14.5 in the cell. No pixel has
       * its middle on an edge. */
      for (uint32_t y = 1; y < CELL; ++y) {
         for (uint32_t x = 1; x + y < 15; ++x)
            set_pixel(picture[(top + y) * SIZE + left + x], &p, 0);
      }
   }
}

static bool
has_patch(const uint8_t (*pixels)[4], const struct patch *p)
{
   uint8_t wanted[4];
   set_pixel(wanted, p, 0);
   for (uint32_t i = 0; i < SIZE * SIZE; ++i) {
      if (!memcmp(pixels[i], wanted, sizeof(wanted)))
         return true;
   }
   return false;
}

/* Instance and number of each vertex. All zeros mean that none was stored. */
static void
print_patch(const struct patch *p)
{
   if (!p->ids[0] && !p->ids[1] && !p->ids[2]) {
      printf("nothing");
      return;
   }
   for (unsigned i = 0; i < 3; ++i) {
      printf("%s%d:%u", i ? " " : "", (int)(p->ids[i] / 16) - 1,
             p->ids[i] % 16);
   }
}

static void
print_pixel(const uint8_t pixel[4], uint8_t clear)
{
   if (pixel[0] || pixel[1] || pixel[2])
      print_patch(&(struct patch){{pixel[0], pixel[1], pixel[2]}});
   else
      printf("%s", pixel[3] == clear ? "empty" : "not cleared");
}

/* Print "ok", or FAIL and what is wrong. */
static bool
check_results(const struct data *data, enum draw draw,
              const struct test_case *t, uint8_t clear)
{
   static uint8_t picture[SIZE * SIZE][4];
   create_picture(picture, draw, t, clear);
   uint32_t wrong_pixels = 0, pixel = 0;
   for (uint32_t i = 0; i < SIZE * SIZE; ++i) {
      if (memcmp(data->pixels[i], picture[i], sizeof(picture[i])) &&
          !wrong_pixels++)
         pixel = i;
   }

   /* The instances come one after the other. Behind the last vertex the buffer
    * keeps its zeros. */
   const uint32_t patches = t->vertices->count / 3;
   uint32_t wrong_vertices = 0, vertex = 0;
   struct patch wanted = {{0}};
   for (uint32_t i = 0; draw == DRAW_FEEDBACK && i < CAPTURED; ++i) {
      struct patch p = {{0}};
      if (i < t->instances * patches * 3)
         p = expected_patch(draw, t, i / 3 / patches, i / 3 % patches);
      if (memcmp(&data->captured[i], &p, sizeof(p)) && !wrong_vertices++) {
         vertex = i;
         wanted = p;
      }
   }

   if (!wrong_pixels && !wrong_vertices) {
      printf("ok\n");
      return true;
   }
   printf("FAIL");
   /* A wrong patch can cover a part of a right one. */
   for (uint32_t i = 0; i < t->instances; ++i) {
      uint32_t missing = 0;
      for (uint32_t j = 0; j < patches; ++j) {
         const struct patch p = expected_patch(draw, t, i, j);
         missing += !has_patch(data->pixels, &p);
      }
      if (missing) {
         printf(", instance %u lacks %u of %u triangles", t->first_instance + i,
                missing, patches);
      }
   }
   if (wrong_pixels) {
      printf(", %u wrong pixels, %u,%u is ", wrong_pixels, pixel % SIZE,
             pixel / SIZE);
      print_pixel(data->pixels[pixel], clear);
      printf(" instead of ");
      print_pixel(picture[pixel], clear);
   }
   if (wrong_vertices) {
      printf(", %u wrong captured vertices, %u is ", wrong_vertices, vertex);
      print_patch(&data->captured[vertex]);
      printf(" instead of ");
      print_patch(&wanted);
   }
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
supported(void)
{
   VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
   };
   VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT restart = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT,
      .pNext = &feedback,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &restart,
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
   const VkPhysicalDeviceFeatures *core = &features.features;
   printf("%s, %s\n", props.properties.deviceName, driver.driverInfo);
   printf("tessellation %u, geometry %u, first instance in indirect draws %u, "
          "indirect count %u, restart with lists %u, with patches %u, "
          "transform feedback %u\n",
          core->tessellationShader, core->geometryShader,
          core->drawIndirectFirstInstance, vk12.drawIndirectCount,
          restart.primitiveTopologyListRestart,
          restart.primitiveTopologyPatchListRestart,
          feedback.transformFeedback);
   return core->tessellationShader && core->geometryShader &&
          core->drawIndirectFirstInstance && vk12.drawIndirectCount &&
          restart.primitiveTopologyListRestart &&
          restart.primitiveTopologyPatchListRestart &&
          feedback.transformFeedback;
}

int
main(int argc, char **argv)
{
   const bool shim = argc == 2 && !strcmp(argv[1], "--shim");
   if (argc > 1 && !shim) {
      printf("Usage: hk-vulkan-leftover-vertices [--shim]\n");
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

   VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .transformFeedback = VK_TRUE,
   };
   VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT restart = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT,
      .pNext = &feedback,
      .primitiveTopologyListRestart = VK_TRUE,
      .primitiveTopologyPatchListRestart = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &restart,
      .drawIndirectCount = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &vk12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   static const char *const extensions[] = {
      VK_EXT_PRIMITIVE_TOPOLOGY_LIST_RESTART_EXTENSION_NAME,
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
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
         .enabledExtensionCount = ARRAY_SIZE(extensions),
         .ppEnabledExtensionNames = extensions,
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .geometryShader = VK_TRUE,
               .tessellationShader = VK_TRUE,
               .drawIndirectFirstInstance = VK_TRUE,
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

   VkImageView view;
   const VkImage image = create_target(&view);
   struct data *data;
   const VkBuffer buffer = create_data(&data);
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      },
      NULL, &layout));
   const VkPipeline plain = create_pipeline(layout, false, false);
   const VkPipeline geometry = create_pipeline(layout, true, false);
   const VkPipeline captured = create_pipeline(layout, false, true);

   unsigned failed = 0;
   for (unsigned n = 0; n < DRAWS * ARRAY_SIZE(cases); ++n) {
      const enum draw draw = n / ARRAY_SIZE(cases);
      const struct test_case *t = &cases[n % ARRAY_SIZE(cases)];
      printf("%s, %u vertices from %u, %u instance%s from %u: ",
             draw_names[draw], t->vertices->count, t->first_vertex,
             t->instances, t->instances == 1 ? "" : "s", t->first_instance);
      fflush(stdout);
      fill_data(data, t);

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
      /* Each case clears to a color of its own. If a render gets lost, the
       * picture of the case before does not pass for its result. */
      const uint8_t clear = n + 1;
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
                       .clearValue.color.uint32 = {0, 0, 0, clear},
                    },
              });
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                        draw == DRAW_GEOMETRY   ? geometry
                        : draw == DRAW_FEEDBACK ? captured
                                                : plain);
      if (draw == DRAW_FEEDBACK)
         record_captured_draw(cmd, draw, t, buffer);
      else
         record_draw(cmd, draw, t, buffer);
      vkCmdEndRendering(cmd);
      memory_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COPY_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT);
      vkCmdCopyImageToBuffer(
         cmd, image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1,
         &(VkBufferImageCopy){
            .bufferOffset = offsetof(struct data, pixels),
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {SIZE, SIZE, 1},
         });
      memory_barrier(cmd,
                     VK_PIPELINE_STAGE_2_COPY_BIT |
                        VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT |
                        VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT,
                     VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);

      const VkResult result = vkEndCommandBuffer(cmd);
      bool ok = result == VK_SUCCESS;
      if (!ok) {
         printf("FAIL, vkEndCommandBuffer returned %d\n", result);
      } else if (shim) {
         printf("recorded\n");
      } else {
         submit(queue, cmd);
         ok = check_results(data, draw, t, clear);
      }
      failed += !ok;
   }

   printf("%s\n", failed ? "FAIL" : "pass");
   return failed != 0;
}
