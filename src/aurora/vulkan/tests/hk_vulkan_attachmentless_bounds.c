/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A pass without attachments at the device's largest framebuffer, as
 * vkd3d-proton records a D3D12 pass without render targets: render area
 * maxFramebufferWidth x maxFramebufferHeight, maxFramebufferLayers layers,
 * draws inside a 64x64 viewport that write no Layer. Borealis sizes such a
 * pass from its draws (hk_attachmentless_vdm_bounds()); a draw that is not
 * counted keeps the whole size, which is more than the kernel's render
 * target limits (G16 refuses the submission with E2BIG, G17P fails the
 * work), and the device is lost.
 *
 * Cases, one pass each: one vertex draw; four identical vertex draws (the
 * repeats take the AGX3 fast direct draw); one mesh draw (when the device
 * has VK_EXT_mesh_shader); one and four 4x multisample vertex draws, as
 * vkd3d-proton records a D3D12 pipeline with SampleDesc.Count 4 and no
 * render targets; a 1x then a 4x draw in one pass (when the device has
 * variableMultisampleRate).
 *
 * Every draw is one triangle that covers the whole viewport. The fragment
 * shader counts its invocations, and per pixel of the viewport how often it
 * ran there, or counts it as outside. A case passes when no fragment fell
 * outside the viewport, every pixel was shaded by every draw, and the
 * invocations match a control: the same draw at the same sample count into
 * a 64x64 colour attachment, through the ordinary render path. A single
 * sample draw must also shade every pixel exactly once. A multisample draw
 * may shade a pixel twice where the triangle is split by clipping and the
 * pixel's samples fall on both sides (Vulkan generates a fragment per pixel
 * per primitive); the control shows how often that happens at 64x64.
 *
 * Exit status 0 pass, 1 fail (wrong count or lost device), 2 setup error.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_attachmentless_bounds_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, r_);                               \
         exit(r_ == VK_ERROR_DEVICE_LOST ? 1 : 2);                             \
      }                                                                        \
   } while (0)

#define SIZE 64
/* invocations, outside, then one counter per pixel of the viewport */
#define COUNTER_WORDS (2 + SIZE * SIZE)

static VkDevice dev;
static VkShaderModule
module(const uint32_t *code, size_t size)
{
   VkShaderModule m;
   CHECK(vkCreateShaderModule(dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size, .pCode = code},
      NULL, &m));
   return m;
}

static uint32_t
memory_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
            VkMemoryPropertyFlags flags)
{
   for (uint32_t type = 0; type < mp->memoryTypeCount; ++type) {
      if ((bits & (1u << type)) &&
          (mp->memoryTypes[type].propertyFlags & flags) == flags)
         return type;
   }
   exit(2);
}

/* No attachment when color is VK_FORMAT_UNDEFINED. */
static VkPipeline
pipeline(VkPipelineLayout layout, VkShaderModule first, bool mesh,
         VkShaderModule frag, VkSampleCountFlagBits samples, VkFormat color)
{
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT,
       .module = first, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main"},
   };
   const VkViewport vp = {0, 0, SIZE, SIZE, 0, 1};
   const VkRect2D sc = {{0, 0}, {SIZE, SIZE}};
   const bool att = color != VK_FORMAT_UNDEFINED;
   VkPipeline p;
   CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &(VkPipelineRenderingCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = att, .pColorAttachmentFormats = &color},
         .stageCount = 2, .pStages = stages,
         .pVertexInputState = mesh ? NULL :
            &(VkPipelineVertexInputStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
         .pInputAssemblyState = mesh ? NULL :
            &(VkPipelineInputAssemblyStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
         .pViewportState = &(VkPipelineViewportStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1, .pViewports = &vp,
            .scissorCount = 1, .pScissors = &sc},
         .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1},
         .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = samples},
         /* The fragment shader writes no colour; the control's attachment
          * only selects the ordinary render path. */
         .pColorBlendState = att ? &(VkPipelineColorBlendStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &(VkPipelineColorBlendAttachmentState){
               .colorWriteMask = 0}} : NULL,
         .layout = layout},
      NULL, &p));
   return p;
}

/* No fragment outside the viewport, every pixel shaded at least `draws`
 * times; *exact: every pixel exactly `draws` times. */
static bool
coverage(const volatile uint32_t *c, unsigned draws, unsigned *extra,
         bool *exact)
{
   bool ok = c[1] == 0;
   *extra = 0;
   *exact = true;
   for (unsigned i = 0; i < SIZE * SIZE; ++i) {
      ok &= c[2 + i] >= draws;
      *exact &= c[2 + i] == draws;
      *extra += c[2 + i] > draws;
   }
   return ok;
}

int
main(void)
{
   VkInstance inst;
   CHECK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3}},
      NULL, &inst));
   uint32_t n = 1;
   VkPhysicalDevice pdev;
   if (vkEnumeratePhysicalDevices(inst, &n, &pdev) < 0 || n == 0)
      return 2;
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   const VkPhysicalDeviceLimits *lim = &props.limits;

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &mesh_features};
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   const bool mesh = mesh_features.meshShader;
   const bool variable_rate = features.features.variableMultisampleRate;
   printf("%s: %ux%ux%u framebuffer, mesh shaders %s\n", props.deviceName,
          lim->maxFramebufferWidth, lim->maxFramebufferHeight,
          lim->maxFramebufferLayers, mesh ? "yes" : "no");

   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_enable = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .meshShader = true};
   VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = mesh ? &mesh_enable : NULL, .dynamicRendering = true,
      .synchronization2 = true};
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &v13, .bufferDeviceAddress = true};
   const char *ext = VK_EXT_MESH_SHADER_EXTENSION_NAME;
   const float prio = 1;
   CHECK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &v12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1, .pQueuePriorities = &prio},
      .enabledExtensionCount = mesh, .ppEnabledExtensionNames = &ext,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
         .fragmentStoresAndAtomics = true,
         .variableMultisampleRate = variable_rate}},
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);

   /* The fragment shader adds to these counters through their address. */
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4 * COUNTER_WORDS,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
      NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buf, &req);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &(VkMemoryAllocateFlagsInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT},
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(&mp, req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)},
      NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buf, mem, 0));
   volatile uint32_t *counter;
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&counter));
   const VkDeviceAddress addr = vkGetBufferDeviceAddress(dev,
      &(VkBufferDeviceAddressInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buf});

   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .size = 8}},
      NULL, &layout));
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &pool));
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1}, &cmd));
   PFN_vkCmdDrawMeshTasksEXT draw_mesh = (PFN_vkCmdDrawMeshTasksEXT)
      vkGetDeviceProcAddr(dev, "vkCmdDrawMeshTasksEXT");

   const VkShaderModule frag = module(alb_frag, sizeof(alb_frag));
   const VkShaderModule vert = module(alb_vert, sizeof(alb_vert));
   int result = 0;

   /* Controls: one draw into a SIZE x SIZE colour attachment, 1x and 4x. */
   const VkFormat color = VK_FORMAT_R8G8B8A8_UNORM;
   const VkSampleCountFlagBits control_samples[2] = {VK_SAMPLE_COUNT_1_BIT,
                                                     VK_SAMPLE_COUNT_4_BIT};
   uint32_t control[2] = {0, 0};
   for (unsigned s = 0; s < 2; ++s) {
      if (!(lim->framebufferColorSampleCounts & control_samples[s])) {
         printf("control %ux skipped\n", (unsigned)control_samples[s]);
         continue;
      }
      VkImage image;
      CHECK(vkCreateImage(dev, &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .format = color,
         .extent = {SIZE, SIZE, 1}, .mipLevels = 1, .arrayLayers = 1,
         .samples = control_samples[s], .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT}, NULL, &image));
      VkMemoryRequirements ireq;
      vkGetImageMemoryRequirements(dev, image, &ireq);
      VkDeviceMemory imem;
      CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = ireq.size,
         .memoryTypeIndex = memory_type(&mp, ireq.memoryTypeBits, 0)},
         NULL, &imem));
      CHECK(vkBindImageMemory(dev, image, imem, 0));
      const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
                                             0, 1};
      VkImageView view;
      CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = color,
         .subresourceRange = range}, NULL, &view));
      const VkPipeline pipe = pipeline(layout, vert, false, frag,
                                       control_samples[s], color);

      memset((void *)counter, 0, 4 * COUNTER_WORDS);
      CHECK(vkResetCommandBuffer(cmd, 0));
      CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &(VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image, .subresourceRange = range}});
      vkCmdBeginRendering(cmd, &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {SIZE, SIZE}}, .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE}});
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8, &addr);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);
      CHECK(vkEndCommandBuffer(cmd));
      CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
         .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));

      unsigned extra;
      bool exact;
      const bool ok = coverage(counter, 1, &extra, &exact) &&
                      (control_samples[s] != VK_SAMPLE_COUNT_1_BIT ||
                       (exact && counter[0] == SIZE * SIZE));
      control[s] = counter[0];
      printf("control %ux  %u fragments, %u outside, %u pixels shaded twice: "
             "%s\n", (unsigned)control_samples[s], counter[0], counter[1],
             extra, ok ? "PASS" : "FAIL");
      result |= !ok;
      vkDestroyPipeline(dev, pipe, NULL);
      vkDestroyImageView(dev, view, NULL);
      vkDestroyImage(dev, image, NULL);
      vkFreeMemory(dev, imem, NULL);
   }

   const struct {
      const char *name;
      bool mesh;
      unsigned draws;
      VkSampleCountFlagBits samples;
      /* Even draws use a 1x pipeline, odd draws the samples pipeline. */
      bool mixed;
   } cases[] = {
      {"vertex", false, 1, VK_SAMPLE_COUNT_1_BIT, false},
      {"vertex x4", false, 4, VK_SAMPLE_COUNT_1_BIT, false},
      {"mesh", true, 1, VK_SAMPLE_COUNT_1_BIT, false},
      {"msaa4", false, 1, VK_SAMPLE_COUNT_4_BIT, false},
      {"msaa4 x4", false, 4, VK_SAMPLE_COUNT_4_BIT, false},
      {"1x+msaa4", false, 2, VK_SAMPLE_COUNT_4_BIT, true},
   };

   for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
      const bool multisample = cases[c].samples != VK_SAMPLE_COUNT_1_BIT;
      if ((cases[c].mesh && !mesh) ||
          !(lim->framebufferNoAttachmentsSampleCounts & cases[c].samples) ||
          (cases[c].mixed && !variable_rate) ||
          (multisample && !control[1])) {
         printf("%-10s skipped\n", cases[c].name);
         continue;
      }

      const VkShaderModule first = cases[c].mesh
                                      ? module(alb_mesh, sizeof(alb_mesh))
                                      : vert;
      VkPipeline pipes[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
      for (unsigned p = 0; p < (cases[c].mixed ? 2 : 1); ++p) {
         pipes[p] = pipeline(layout, first, cases[c].mesh, frag,
                             cases[c].mixed && p == 0 ? VK_SAMPLE_COUNT_1_BIT
                                                      : cases[c].samples,
                             VK_FORMAT_UNDEFINED);
      }

      memset((void *)counter, 0, 4 * COUNTER_WORDS);
      CHECK(vkResetCommandBuffer(cmd, 0));
      CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
      vkCmdBeginRendering(cmd, &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0},
                        {lim->maxFramebufferWidth, lim->maxFramebufferHeight}},
         .layerCount = lim->maxFramebufferLayers});
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8, &addr);
      uint32_t expect = 0;
      for (unsigned i = 0; i < cases[c].draws; ++i) {
         const bool one = !multisample || (cases[c].mixed && i % 2 == 0);
         if (i == 0 || cases[c].mixed)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              pipes[cases[c].mixed ? i % 2 : 0]);
         if (cases[c].mesh)
            draw_mesh(cmd, 1, 1, 1);
         else
            vkCmdDraw(cmd, 3, 1, 0, 0);
         expect += one ? SIZE * SIZE : control[1];
      }
      vkCmdEndRendering(cmd);
      CHECK(vkEndCommandBuffer(cmd));
      CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
         .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));

      unsigned extra;
      bool exact;
      const bool ok = coverage(counter, cases[c].draws, &extra, &exact) &&
                      (multisample || exact) && counter[0] == expect;
      printf("%-10s %u of %u fragments, %u outside, %u pixels shaded more "
             "than once per draw: %s\n", cases[c].name, counter[0], expect,
             counter[1], extra, ok ? "PASS" : "FAIL");
      result |= !ok;
      vkDestroyPipeline(dev, pipes[0], NULL);
      if (pipes[1] != VK_NULL_HANDLE)
         vkDestroyPipeline(dev, pipes[1], NULL);
      if (cases[c].mesh)
         vkDestroyShaderModule(dev, first, NULL);
   }

   printf("%s\n", result ? "FAIL" : "PASS");
   return result;
}
