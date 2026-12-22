/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * hk_identity_depth_bounds, as DOOM: The Dark Ages gets it: the depthBounds
 * feature is reported to that application only, a draw with bounds [0, 1]
 * records, and one whose bounds need a test fails its command buffer, however
 * the bounds are set, unless the pass has no depth attachment. Nothing is
 * submitted.
 *
 * Exit status 0 = pass.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

#include "agx3b_vulkan_gpl_fast_link_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s:%d: %s: %d\n", __FILE__, __LINE__, #call, r);     \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define SIZE 64

static VkPhysicalDevice pdev;
static VkDevice dev;

static VkInstance
open_instance(const char *app, VkBool32 *depth_bounds)
{
   VkInstance instance;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo = &(VkApplicationInfo){
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = app,
            .apiVersion = VK_API_VERSION_1_3}},
      NULL, &instance));
   uint32_t n = 1;
   vkEnumeratePhysicalDevices(instance, &n, &pdev);
   if (n == 0) {
      fprintf(stderr, "no Vulkan device\n");
      exit(2);
   }
   VkPhysicalDeviceFeatures features;
   vkGetPhysicalDeviceFeatures(pdev, &features);
   *depth_bounds = features.depthBounds;
   return instance;
}

static VkPipeline
create_pipeline(VkPipelineLayout layout, VkShaderModule vs, VkFormat depth,
                bool dynamic, float min)
{
   const VkDynamicState states[] = {VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
                                    VK_DYNAMIC_STATE_DEPTH_BOUNDS};
   VkPipeline p;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &(VkPipelineRenderingCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .depthAttachmentFormat = depth},
         .stageCount = 1,
         .pStages = &(VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs,
            .pName = "main"},
         .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
         .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
         .pViewportState = &(VkPipelineViewportStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .pViewports = &(VkViewport){0, 0, SIZE, SIZE, 0, 1},
            .scissorCount = 1,
            .pScissors = &(VkRect2D){{0, 0}, {SIZE, SIZE}}},
         .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .lineWidth = 1},
         .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
         .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE,
            .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS,
            .depthBoundsTestEnable = !dynamic,
            .minDepthBounds = min,
            .maxDepthBounds = 1},
         .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = dynamic ? 2 : 0,
            .pDynamicStates = states},
         .layout = layout},
      NULL, &p));
   return p;
}

int
main(void)
{
   VkBool32 depth_bounds;
   VkInstance instance = open_instance("other", &depth_bounds);
   if (depth_bounds) {
      fprintf(stderr, "FAIL: depthBounds reported to any application\n");
      return 1;
   }
   vkDestroyInstance(instance, NULL);
   instance = open_instance("DOOMTheDarkAges", &depth_bounds);
   if (!depth_bounds) {
      fprintf(stderr, "FAIL: depthBounds not reported to the game\n");
      return 1;
   }

   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &(VkPhysicalDeviceVulkan13Features){
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .dynamicRendering = VK_TRUE},
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueCount = 1,
            .pQueuePriorities = (float[]){1}},
         .pEnabledFeatures = &(VkPhysicalDeviceFeatures){.depthBounds = VK_TRUE}},
      NULL, &dev));

   const VkFormat format = VK_FORMAT_D32_SFLOAT;
   VkImage image;
   CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = format,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT},
      NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   uint32_t type = 0;
   while (!(req.memoryTypeBits & (1u << type)))
      type++;
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                              .allocationSize = req.size,
                              .memoryTypeIndex = type},
      NULL, &memory));
   CHECK(vkBindImageMemory(dev, image, memory, 0));
   VkImageView view;
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = format,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}},
      NULL, &view));

   VkShaderModule vs;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(gpl_fast_link_vert),
         .pCode = gpl_fast_link_vert},
      NULL, &vs));
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO},
      NULL, &layout));
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO},
      NULL, &pool));

   /* The bounds' minimum in two draws of one pass. */
   static const float mins[][2] = {{0, 0}, {0.5f, 0.5f}, {0, 0.5f}, {0.5f, 0}};
   unsigned failures = 0;
   for (unsigned dynamic = 0; dynamic < 2; ++dynamic) {
      for (unsigned with_depth = 0; with_depth < 2; ++with_depth) {
         for (unsigned i = 0; i < sizeof(mins) / sizeof(mins[0]); ++i) {
            VkPipeline p[2];
            for (unsigned d = 0; d < 2; ++d)
               p[d] = create_pipeline(
                  layout, vs, with_depth ? format : VK_FORMAT_UNDEFINED,
                  dynamic, mins[i][d]);

            VkCommandBuffer cmd;
            CHECK(vkAllocateCommandBuffers(
               dev,
               &(VkCommandBufferAllocateInfo){
                  .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                  .commandPool = pool,
                  .commandBufferCount = 1},
               &cmd));
            CHECK(vkBeginCommandBuffer(
               cmd, &(VkCommandBufferBeginInfo){
                       .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
            vkCmdBeginRendering(
               cmd,
               &(VkRenderingInfo){
                  .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                  .renderArea = {{0, 0}, {SIZE, SIZE}},
                  .layerCount = 1,
                  .pDepthAttachment = &(VkRenderingAttachmentInfo){
                     .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                     .imageView = with_depth ? view : VK_NULL_HANDLE,
                     .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                     .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                     .storeOp = VK_ATTACHMENT_STORE_OP_STORE}});
            for (unsigned d = 0; d < 2; ++d) {
               /* Dynamic bounds change alone, under one pipeline. */
               if (!dynamic || d == 0)
                  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p[d]);
               if (dynamic) {
                  vkCmdSetDepthBoundsTestEnable(cmd, VK_TRUE);
                  vkCmdSetDepthBounds(cmd, mins[i][d], 1);
               }
               vkCmdDraw(cmd, 3, 1, 0, 0);
            }
            vkCmdEndRendering(cmd);
            const VkResult result = vkEndCommandBuffer(cmd);
            const bool needs_test =
               with_depth && (mins[i][0] > 0 || mins[i][1] > 0);
            if ((result != VK_SUCCESS) != needs_test) {
               fprintf(stderr,
                       "FAIL: dynamic %u, depth %u, minimum %g then %g: %d\n",
                       dynamic, with_depth, mins[i][0], mins[i][1], result);
               failures++;
            }
            vkFreeCommandBuffers(dev, pool, 1, &cmd);
            for (unsigned d = 0; d < 2; ++d)
               vkDestroyPipeline(dev, p[d], NULL);
         }
      }
   }

   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyImageView(dev, view, NULL);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, memory, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   return failures ? 1 : 0;
}
