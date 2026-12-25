/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Conservative overestimate rasterization draws every pixel that the part of a
 * triangle inside its clip distances touches, and the fragment shader reads the
 * interpolated gl_ClipDistance (issue #3623).
 *
 * Each draw is one triangle, from a vertex or a mesh shader, with one or eight
 * clip distances of which the last can cut. It runs with each vertex first,
 * with equal and different w, and with a fragment shader that reads the
 * distance or does not. The test compares the number of pixels and the
 * distances.
 *
 * The no-op DRM shim draws nothing. With --shim the test only records and
 * submits a draw of each pipeline, and with --record it does not submit it
 * either, which the shim refuses for M6. Without support in the kernel, M5 and
 * M6 refuse to record a geometry shader that needs scratch memory, so eight
 * clip distances have to fit in the registers.
 *
 * Usage: hk-vulkan-conservative-clip [--shim | --record]
 * Exit status 0 = pass, 1 = fail, 77 = not supported on this device.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_conservative_clip_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL line %d: %s = %d\n", __LINE__, #call, r_);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE  64
#define CLEAR -1e9f

struct push {
   float pos[3][4];
   float plane[4];
};

/* Triangles and planes in pixels: a plane keeps a * x + b * y + c >= 0. */
static const struct {
   const char *name;
   float tri[3][2];
   float plane[3];
   unsigned pixels;
} cases[] = {
   {"covers the target, plane at x = 32.7",
    {{0, 0}, {128, 0}, {0, 128}},
    {1, 0, -32.7f},
    2048},
   {"inside, one edge on the plane at x = 32.7",
    {{32.7f, 0}, {160.7f, 0}, {32.7f, 128}},
    {1, 0, -32.7f},
    2048},
   {"inside, smaller than a pixel",
    {{32.7f, 32.2f}, {32.9f, 32.2f}, {32.8f, 32.4f}},
    {1, 0, -32.6f},
    1},
   {"clipped, plane 0.02 pixels past its edge",
    {{6, 32}, {32.3f, 6}, {32.3f, 58}},
    {1, 0, -32.32f},
    0},
   {"covers the target, plane at x = 32.7, other side",
    {{0, 0}, {128, 0}, {0, 128}},
    {-1, 0, 32.7f},
    33 * 64},
   {"covers the target, plane at y = 32.7",
    {{0, 0}, {128, 0}, {0, 128}},
    {0, 1, -32.7f},
    2048},
   /* x + y >= 64.3 for the far corner of pixel (x, y): x + y >= 63. */
   {"covers the target, diagonal plane",
    {{0, 0}, {128, 0}, {0, 128}},
    {1, 1, -64.3f},
    2080},
};

static const float w_values[][3] = {{1, 1, 1}, {1, 2, 0.5f}, {0.25f, 16, 1}};

static VkDevice dev;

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

static VkDeviceMemory
allocate(VkPhysicalDevice pdev, const VkMemoryRequirements *req,
         VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req->memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags))
      ++type;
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

static VkPipeline
pipeline(VkPipelineLayout layout, bool mesh, VkShaderModule first,
         VkShaderModule frag)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage =
            mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT,
         .module = first,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = frag,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo viewport = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &(VkViewport){0, 0, SIZE, SIZE, 0, 1},
      .scissorCount = 1,
      .pScissors = &(VkRect2D){{0, 0}, {SIZE, SIZE}},
   };
   const VkPipelineRasterizationConservativeStateCreateInfoEXT conservative = {
      .sType =
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
      .conservativeRasterizationMode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = &conservative,
      .cullMode = VK_CULL_MODE_NONE,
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
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &(VkFormat){VK_FORMAT_R32_SFLOAT},
   };
   VkPipeline p;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &rendering,
         .stageCount = 2,
         .pStages = stages,
         .pVertexInputState = mesh ? NULL : &vertex_input,
         .pInputAssemblyState = mesh ? NULL : &input_assembly,
         .pViewportState = &viewport,
         .pRasterizationState = &rasterization,
         .pMultisampleState = &multisample,
         .pColorBlendState = &blend,
         .layout = layout,
      },
      NULL, &p));
   return p;
}

int
main(int argc, char **argv)
{
   const bool record = argc > 1 && !strcmp(argv[1], "--record");
   const bool shim = record || (argc > 1 && !strcmp(argv[1], "--shim"));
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

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &mesh_features,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   const bool has_mesh = mesh_features.meshShader;
   uint32_t num_ext = 0;
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &num_ext, NULL));
   VkExtensionProperties *ext = calloc(num_ext + 1, sizeof(*ext));
   CHECK(vkEnumerateDeviceExtensionProperties(pdev, NULL, &num_ext, ext));
   bool has_conservative = false;
   for (uint32_t i = 0; i < num_ext; ++i)
      has_conservative |=
         !strcmp(ext[i].extensionName,
                 VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME);
   free(ext);
   printf("%s: conservative rasterization %u, clip distances %u, mesh %u\n",
          props.deviceName, has_conservative,
          features.features.shaderClipDistance, has_mesh);
   if (!has_conservative || !features.features.shaderClipDistance)
      return 77;

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_enable = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .meshShader = true,
   };
   const VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = has_mesh ? &mesh_enable : NULL,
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
         .enabledExtensionCount = 1 + has_mesh,
         .ppEnabledExtensionNames =
            (const char *[]){VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
                             VK_EXT_MESH_SHADER_EXTENSION_NAME},
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){.shaderClipDistance = true},
      },
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);
   PFN_vkCmdDrawMeshTasksEXT draw_mesh =
      (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(dev,
                                                     "vkCmdDrawMeshTasksEXT");

   VkImage image;
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = VK_FORMAT_R32_SFLOAT,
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
   CHECK(vkBindImageMemory(dev, image, allocate(pdev, &req, 0), 0));
   VkImageView view;
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R32_SFLOAT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      NULL, &view));
   VkBuffer buffer;
   CHECK(vkCreateBuffer(dev,
                        &(VkBufferCreateInfo){
                           .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = SIZE * SIZE * 4,
                           .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        },
                        NULL, &buffer));
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   VkDeviceMemory mem = allocate(pdev, &req,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, buffer, mem, 0));
   float *pixels;
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&pixels));

   const VkShaderStageFlags stages =
      VK_SHADER_STAGE_VERTEX_BIT |
      (has_mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : 0);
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

   const VkShaderModule vert[] = {MODULE(clip_vert1), MODULE(clip_vert8)};
   const VkShaderModule read[] = {MODULE(clip_frag1), MODULE(clip_frag8)};
   const VkShaderModule plain = MODULE(clip_frag);
   unsigned draws = 0, failures = 0;

   for (unsigned mesh = 0; mesh < 1u + has_mesh; ++mesh) {
      for (unsigned variant = 0; variant < 4; ++variant) {
         const unsigned eight = variant & 1, reads = variant >> 1;
         const VkShaderModule first = !mesh   ? vert[eight]
                                      : eight ? MODULE(clip_mesh8)
                                              : MODULE(clip_mesh1);
         const VkPipeline pipe =
            pipeline(layout, mesh, first, reads ? read[eight] : plain);

         const unsigned num_cases = sizeof(cases) / sizeof(cases[0]);
         const unsigned num_w = sizeof(w_values) / sizeof(w_values[0]);
         for (unsigned draw = 0; draw < (shim ? 1 : num_cases * num_w * 3);
              ++draw) {
            const unsigned c = draw / (num_w * 3), wi = draw / 3 % num_w;
            const float *tri[3], *plane = cases[c].plane;
            float w[3];
            struct push push = {
               .plane = {plane[0] * SIZE / 2, plane[1] * SIZE / 2,
                         plane[2] + (plane[0] + plane[1]) * SIZE / 2},
            };
            for (unsigned v = 0; v < 3; ++v) {
               tri[v] = cases[c].tri[(v + draw) % 3];
               w[v] = w_values[wi][(v + draw) % 3];
               push.pos[v][0] = tri[v][0] * 2 / SIZE - 1;
               push.pos[v][1] = tri[v][1] * 2 / SIZE - 1;
               push.pos[v][2] = 0.25f;
               push.pos[v][3] = w[v];
            }

            CHECK(vkResetCommandBuffer(cmd, 0));
            CHECK(vkBeginCommandBuffer(
               cmd, &(VkCommandBufferBeginInfo){
                       .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    }));
            VkImageMemoryBarrier2 barrier = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               .dstAccessMask =
                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
               .image = image,
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            const VkDependencyInfo dependency = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &barrier,
            };
            vkCmdPipelineBarrier2(cmd, &dependency);
            vkCmdBeginRendering(
               cmd,
               &(VkRenderingInfo){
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
                        .clearValue.color.float32 = {CLEAR},
                     },
               });
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdPushConstants(cmd, layout, stages, 0, sizeof(push), &push);
            if (mesh)
               draw_mesh(cmd, 1, 1, 1);
            else
               vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRendering(cmd);
            barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            vkCmdPipelineBarrier2(cmd, &dependency);
            vkCmdCopyImageToBuffer(
               cmd, image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1,
               &(VkBufferImageCopy){
                  .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                  .imageExtent = {SIZE, SIZE, 1},
               });
            vkCmdPipelineBarrier2(
               cmd, &(VkDependencyInfo){
                       .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                       .memoryBarrierCount = 1,
                       .pMemoryBarriers =
                          &(VkMemoryBarrier2){
                             .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                             .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                             .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                             .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                          },
                    });
            CHECK(vkEndCommandBuffer(cmd));
            ++draws;
            if (record)
               continue;
            CHECK(vkQueueSubmit(queue, 1,
                                &(VkSubmitInfo){
                                   .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                   .commandBufferCount = 1,
                                   .pCommandBuffers = &cmd,
                                },
                                VK_NULL_HANDLE));
            CHECK(vkQueueWaitIdle(queue));
            if (shim)
               continue;

            /* 1/w and distance/w are linear in screen space. */
            const double area =
               (double)(tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1]) -
               (double)(tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1]);
            unsigned count = 0, wrong = 0;
            for (unsigned p = 0; p < SIZE * SIZE; ++p) {
               if (pixels[p] == CLEAR)
                  continue;
               ++count;
               const double x = p % SIZE + 0.5, y = p / SIZE + 0.5;
               double rhw = 0, max_w = 0;
               for (unsigned v = 0; v < 3; ++v) {
                  const float *a = tri[(v + 1) % 3], *b = tri[(v + 2) % 3];
                  rhw += ((a[0] - x) * (b[1] - y) - (b[0] - x) * (a[1] - y)) /
                         area / w[v];
                  max_w = fmax(max_w, w[v]);
               }
               const double distance =
                  (plane[0] * x + plane[1] * y + plane[2]) / rhw;
               wrong += reads && !(fabs(pixels[p] - distance) <=
                                   1e-3 * (SIZE * max_w + fabs(distance)));
            }
            if (count != cases[c].pixels || wrong) {
               ++failures;
               printf("FAIL %s, %s shader, %u clip distances, w = %g %g %g, "
                      "vertex %u first, %s: %u pixels, expected %u, "
                      "%u wrong distances\n",
                      cases[c].name, mesh ? "mesh" : "vertex", eight ? 8 : 1,
                      w[0], w[1], w[2], draw % 3, reads ? "read" : "not read",
                      count, cases[c].pixels, wrong);
            }
         }
         vkDestroyPipeline(dev, pipe, NULL);
      }
   }

   printf("%u draws, %u failed\n", draws, failures);
   return failures != 0;
}
