/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Draw a triangle that crosses the near and the far plane, and check whether
 * lavapipe clips it there.
 *
 * Only VK_EXT_depth_clip_enable lets an app choose that. Otherwise depth is
 * clipped unless it is clamped. Shader objects take both settings from the
 * command buffer, so check them in a new one and after a pipeline. Pipelines
 * can also have static settings.
 *
 * This calls the driver directly, so it needs no Vulkan loader and can't pick
 * up another driver.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan_core.h>
#include <vulkan/vk_icd.h>

#include "util/macros.h"
#include "vk_dispatch_table.h"

#include "lvp_depth_clip_test.vert.spv.h"

/* One pixel in front of the near plane, one between the planes and one behind
 * the far plane. The triangle has these depths there.
 */
enum { FRONT, INSIDE, BEHIND, WIDTH };
static const float triangle_depth[WIDTH] = { -0.5f, 0.5f, 1.5f };

/* No pixel of the triangle has this depth, clamped or not. */
#define CLEAR_DEPTH 0.25f

#define DEPTH_FORMAT VK_FORMAT_D32_SFLOAT

#define CHECK_VK(call) do {                                                   \
   const VkResult result = (call);                                            \
   if (result != VK_SUCCESS) {                                                \
      fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, #call,   \
              result);                                                        \
      exit(1);                                                                \
   }                                                                          \
} while (0)

enum setting { UNSET, OFF, ON };
static const char *const setting_names[] = { "unset", "off", "on" };

enum mode { SHADER_OBJECTS, SHADER_OBJECTS_AFTER_PIPELINE, PIPELINE };
static const char *const mode_names[] = {
   [SHADER_OBJECTS] = "shader objects",
   [SHADER_OBJECTS_AFTER_PIPELINE] = "shader objects after a pipeline",
   [PIPELINE] = "pipeline",
};

struct draw {
   enum mode mode;

   /* In the pipeline. A setting that is also set below is dynamic there, except
    * for a static clamp in a pipeline before shader objects.
    */
   enum setting static_clamp, static_clip;

   /* With vkCmdSetDepthClampEnableEXT() and vkCmdSetDepthClipEnableEXT(). */
   enum setting clamp, clip;

   /* The order of the commands. */
   bool clamp_first, bind_pipeline_last;
};

struct test {
   struct vk_instance_dispatch_table instance;
   struct vk_physical_device_dispatch_table pdev;
   struct vk_device_dispatch_table vk;
   VkInstance instance_handle;
   VkPhysicalDevice pdev_handle;

   /* What the device was created with. */
   bool has_clamp, has_clip;

   VkDevice dev;
   VkQueue queue;
   VkCommandPool pool;
   VkPipelineLayout layout;
   VkShaderModule module;
   VkShaderEXT shader;
   VkImage image;
   VkDeviceMemory image_mem, buffer_mem;
   VkImageView view;
   VkBuffer buffer;
   const float *depth;

   unsigned draws, failures;
};

static void
create_instance(struct test *t)
{
   const PFN_vkCreateInstance create = (PFN_vkCreateInstance)
      vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   const VkInstanceCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo) {
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3,
      },
   };
   CHECK_VK(create(&info, NULL, &t->instance_handle));
   vk_instance_dispatch_table_load(&t->instance, vk_icdGetInstanceProcAddr,
                                   t->instance_handle);
   vk_physical_device_dispatch_table_load(&t->pdev, vk_icdGetInstanceProcAddr,
                                          t->instance_handle);

   uint32_t count = 1;
   CHECK_VK(t->instance.EnumeratePhysicalDevices(t->instance_handle, &count,
                                                 &t->pdev_handle));
}

static VkDeviceMemory
alloc_memory(struct test *t, VkDeviceSize size)
{
   /* The only memory type of lavapipe is device local and host coherent. */
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size,
      .memoryTypeIndex = 0,
   };
   VkDeviceMemory mem;
   CHECK_VK(t->vk.AllocateMemory(t->dev, &info, NULL, &mem));
   return mem;
}

static void
create_device(struct test *t, bool clamp, bool clip)
{
   t->has_clamp = clamp;
   t->has_clip = clip;

   VkPhysicalDeviceDepthClipEnableFeaturesEXT clip_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT,
      .depthClipEnable = true,
   };
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT dynamic_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
      .pNext = clip ? &clip_features : NULL,
      .extendedDynamicState3DepthClampEnable = clamp,
      .extendedDynamicState3DepthClipEnable = clip,
   };
   VkPhysicalDeviceShaderObjectFeaturesEXT shader_object_features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .pNext = &dynamic_features,
      .shaderObject = true,
   };
   const VkPhysicalDeviceVulkan13Features features_13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &shader_object_features,
      .dynamicRendering = true,
   };
   const char *const extensions[] = {
      VK_EXT_SHADER_OBJECT_EXTENSION_NAME,
      VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
      VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features_13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1,
         .pQueuePriorities = &(float) { 1.0f },
      },
      .enabledExtensionCount = clip ? 3 : 2,
      .ppEnabledExtensionNames = extensions,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures) { .depthClamp = clamp },
   };
   CHECK_VK(t->pdev.CreateDevice(t->pdev_handle, &info, NULL, &t->dev));
   const PFN_vkGetDeviceProcAddr get_proc_addr = (PFN_vkGetDeviceProcAddr)
      vk_icdGetInstanceProcAddr(t->instance_handle, "vkGetDeviceProcAddr");
   vk_device_dispatch_table_load(&t->vk, get_proc_addr, t->dev);
   t->vk.GetDeviceQueue(t->dev, 0, 0, &t->queue);

   CHECK_VK(t->vk.CreateCommandPool(t->dev, &(VkCommandPoolCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   }, NULL, &t->pool));

   CHECK_VK(t->vk.CreatePipelineLayout(t->dev, &(VkPipelineLayoutCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &t->layout));

   CHECK_VK(t->vk.CreateShaderModule(t->dev, &(VkShaderModuleCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vertex_spv),
      .pCode = vertex_spv,
   }, NULL, &t->module));

   CHECK_VK(t->vk.CreateShadersEXT(t->dev, 1, &(VkShaderCreateInfoEXT) {
      .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize = sizeof(vertex_spv),
      .pCode = vertex_spv,
      .pName = "main",
   }, NULL, &t->shader));

   VkMemoryRequirements reqs;
   CHECK_VK(t->vk.CreateImage(t->dev, &(VkImageCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = DEPTH_FORMAT,
      .extent = { WIDTH, 1, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   }, NULL, &t->image));
   t->vk.GetImageMemoryRequirements(t->dev, t->image, &reqs);
   t->image_mem = alloc_memory(t, reqs.size);
   CHECK_VK(t->vk.BindImageMemory(t->dev, t->image, t->image_mem, 0));

   CHECK_VK(t->vk.CreateImageView(t->dev, &(VkImageViewCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t->image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = DEPTH_FORMAT,
      .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
   }, NULL, &t->view));

   CHECK_VK(t->vk.CreateBuffer(t->dev, &(VkBufferCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = WIDTH * sizeof(float),
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   }, NULL, &t->buffer));
   t->vk.GetBufferMemoryRequirements(t->dev, t->buffer, &reqs);
   t->buffer_mem = alloc_memory(t, reqs.size);
   CHECK_VK(t->vk.BindBufferMemory(t->dev, t->buffer, t->buffer_mem, 0));
   CHECK_VK(t->vk.MapMemory(t->dev, t->buffer_mem, 0, VK_WHOLE_SIZE, 0,
                            (void **)&t->depth));
}

static void
destroy_device(struct test *t)
{
   t->vk.DestroyBuffer(t->dev, t->buffer, NULL);
   t->vk.DestroyImageView(t->dev, t->view, NULL);
   t->vk.DestroyImage(t->dev, t->image, NULL);
   t->vk.FreeMemory(t->dev, t->buffer_mem, NULL);
   t->vk.FreeMemory(t->dev, t->image_mem, NULL);
   t->vk.DestroyShaderEXT(t->dev, t->shader, NULL);
   t->vk.DestroyShaderModule(t->dev, t->module, NULL);
   t->vk.DestroyPipelineLayout(t->dev, t->layout, NULL);
   t->vk.DestroyCommandPool(t->dev, t->pool, NULL);
   t->vk.DestroyDevice(t->dev, NULL);
}

static VkPipeline
create_pipeline(struct test *t, const struct draw *d)
{
   VkDynamicState dynamic_states[2];
   uint32_t dynamic_count = 0;
   if (d->clamp != UNSET && (d->mode == PIPELINE || d->static_clamp == UNSET))
      dynamic_states[dynamic_count++] = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
   if (d->clip != UNSET && d->mode == PIPELINE)
      dynamic_states[dynamic_count++] = VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT;

   const VkPipelineRasterizationDepthClipStateCreateInfoEXT clip = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
      .depthClipEnable = d->static_clip == ON,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .depthAttachmentFormat = DEPTH_FORMAT,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 1,
      .pStages = &(VkPipelineShaderStageCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = t->module,
         .pName = "main",
      },
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      },
      .pViewportState = &(VkPipelineViewportStateCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1,
         .pViewports = &(VkViewport) { 0, 0, WIDTH, 1, 0, 1 },
         .scissorCount = 1,
         .pScissors = &(VkRect2D) { .extent = { WIDTH, 1 } },
      },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .pNext = d->static_clip != UNSET ? &clip : NULL,
         .depthClampEnable = d->static_clamp == ON,
         .lineWidth = 1.0f,
      },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      },
      .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
         .depthTestEnable = true,
         .depthWriteEnable = true,
         .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      },
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = dynamic_count,
         .pDynamicStates = dynamic_states,
      },
      .layout = t->layout,
   };
   VkPipeline pipeline;
   CHECK_VK(t->vk.CreateGraphicsPipelines(t->dev, VK_NULL_HANDLE, 1, &info,
                                          NULL, &pipeline));
   return pipeline;
}

/* Bind the shader object and set what a pipeline would, except the depth clamp
 * and clip.
 */
static void
bind_shader_objects(struct test *t, VkCommandBuffer cmd)
{
   const VkShaderStageFlagBits stages[] = {
      VK_SHADER_STAGE_VERTEX_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkShaderEXT shaders[] = { t->shader, VK_NULL_HANDLE };

   t->vk.CmdBindShadersEXT(cmd, ARRAY_SIZE(stages), stages, shaders);
   t->vk.CmdSetVertexInputEXT(cmd, 0, NULL, 0, NULL);
   t->vk.CmdSetPrimitiveTopology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   t->vk.CmdSetPrimitiveRestartEnable(cmd, false);
   t->vk.CmdSetViewportWithCount(cmd, 1,
                                 &(VkViewport) { 0, 0, WIDTH, 1, 0, 1 });
   t->vk.CmdSetScissorWithCount(cmd, 1,
                                &(VkRect2D) { .extent = { WIDTH, 1 } });
   t->vk.CmdSetRasterizerDiscardEnable(cmd, false);
   t->vk.CmdSetRasterizationSamplesEXT(cmd, VK_SAMPLE_COUNT_1_BIT);
   t->vk.CmdSetSampleMaskEXT(cmd, VK_SAMPLE_COUNT_1_BIT,
                             &(VkSampleMask) { 1 });
   t->vk.CmdSetAlphaToCoverageEnableEXT(cmd, false);
   t->vk.CmdSetPolygonModeEXT(cmd, VK_POLYGON_MODE_FILL);
   t->vk.CmdSetCullMode(cmd, VK_CULL_MODE_NONE);
   t->vk.CmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
   t->vk.CmdSetDepthTestEnable(cmd, true);
   t->vk.CmdSetDepthWriteEnable(cmd, true);
   t->vk.CmdSetDepthCompareOp(cmd, VK_COMPARE_OP_ALWAYS);
   t->vk.CmdSetDepthBiasEnable(cmd, false);
   t->vk.CmdSetStencilTestEnable(cmd, false);
}

static void
set_clamp_and_clip(struct test *t, VkCommandBuffer cmd, const struct draw *d)
{
   if (d->clamp != UNSET && d->clamp_first)
      t->vk.CmdSetDepthClampEnableEXT(cmd, d->clamp == ON);
   if (d->clip != UNSET)
      t->vk.CmdSetDepthClipEnableEXT(cmd, d->clip == ON);
   if (d->clamp != UNSET && !d->clamp_first)
      t->vk.CmdSetDepthClampEnableEXT(cmd, d->clamp == ON);
}

/* Each draw has its own command buffer. */
static void
draw(struct test *t, const struct draw *d)
{
   VkPipeline pipeline = VK_NULL_HANDLE;
   if (d->mode != SHADER_OBJECTS)
      pipeline = create_pipeline(t, d);

   VkCommandBuffer cmd;
   CHECK_VK(t->vk.AllocateCommandBuffers(t->dev, &(VkCommandBufferAllocateInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = t->pool,
      .commandBufferCount = 1,
   }, &cmd));
   CHECK_VK(t->vk.BeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   }));

   const VkPipelineStageFlags depth_stages =
      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
   t->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            depth_stages, 0, 0, NULL, 0, NULL, 1,
                            &(VkImageMemoryBarrier) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = t->image,
      .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
   });
   t->vk.CmdBeginRendering(cmd, &(VkRenderingInfo) {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = { WIDTH, 1 },
      .layerCount = 1,
      .pDepthAttachment = &(VkRenderingAttachmentInfo) {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = t->view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.depthStencil.depth = CLEAR_DEPTH,
      },
   });

   if (d->mode == PIPELINE && d->bind_pipeline_last)
      set_clamp_and_clip(t, cmd, d);
   if (d->mode != SHADER_OBJECTS)
      t->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   if (d->mode != PIPELINE)
      bind_shader_objects(t, cmd);
   if (d->mode != PIPELINE || !d->bind_pipeline_last)
      set_clamp_and_clip(t, cmd, d);
   t->vk.CmdDraw(cmd, 3, 1, 0, 0);

   t->vk.CmdEndRendering(cmd);
   t->vk.CmdPipelineBarrier(cmd, depth_stages, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &(VkMemoryBarrier) {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
   }, 0, NULL, 0, NULL);
   t->vk.CmdCopyImageToBuffer(cmd, t->image, VK_IMAGE_LAYOUT_GENERAL,
                              t->buffer, 1, &(VkBufferImageCopy) {
      .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
      .imageExtent = { WIDTH, 1, 1 },
   });
   t->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                            &(VkMemoryBarrier) {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   }, 0, NULL, 0, NULL);

   CHECK_VK(t->vk.EndCommandBuffer(cmd));
   CHECK_VK(t->vk.QueueSubmit(t->queue, 1, &(VkSubmitInfo) {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE));
   CHECK_VK(t->vk.QueueWaitIdle(t->queue));

   t->vk.FreeCommandBuffers(t->dev, t->pool, 1, &cmd);
   t->vk.DestroyPipeline(t->dev, pipeline, NULL);
}

static bool
near_to(float a, float b)
{
   return a > b - 0.001f && a < b + 0.001f;
}

static void
check(struct test *t, struct draw d)
{
   const enum setting clamp = d.clamp != UNSET ? d.clamp : d.static_clamp;
   const enum setting clip = d.clip != UNSET ? d.clip : d.static_clip;
   const bool expect_clip = clip != UNSET ? clip == ON : clamp != ON;

   draw(t, &d);
   t->draws++;

   bool ok = near_to(t->depth[INSIDE], triangle_depth[INSIDE]);
   for (unsigned i = FRONT; i <= BEHIND; i += BEHIND - FRONT) {
      if (expect_clip)
         ok &= t->depth[i] == CLEAR_DEPTH;
      else if (clamp == ON)
         ok &= near_to(t->depth[i], CLAMP(triangle_depth[i], 0.0f, 1.0f));
      else
         ok &= t->depth[i] != CLEAR_DEPTH;
   }
   if (ok)
      return;

   t->failures++;
   fprintf(stderr, "%s, depthClamp %s, VK_EXT_depth_clip_enable %s: ",
           mode_names[d.mode], t->has_clamp ? "enabled" : "disabled",
           t->has_clip ? "enabled" : "disabled");
   if (d.mode != SHADER_OBJECTS) {
      fprintf(stderr, "static clamp %s, static clip %s, ",
              setting_names[d.static_clamp], setting_names[d.static_clip]);
   }
   fprintf(stderr, "clamp %s, clip %s%s%s: depth %g %g %g, expected it to be %s\n",
           setting_names[d.clamp], setting_names[d.clip],
           d.clamp_first ? ", clamp first" : "",
           d.bind_pipeline_last ? ", pipeline bound last" : "",
           t->depth[FRONT], t->depth[INSIDE], t->depth[BEHIND],
           expect_clip ? "clipped" : clamp == ON ? "clamped" : "unclipped");
}

static void
check_shader_objects_with_clamp(struct test *t, enum mode mode,
                                enum setting static_clamp, enum setting clamp)
{
   if (!t->has_clip) {
      check(t, (struct draw) {
         .mode = mode, .static_clamp = static_clamp, .clamp = clamp,
      });
      return;
   }

   /* The clip setting wins, whichever comes last. */
   for (enum setting clip = OFF; clip <= ON; clip++) {
      for (unsigned clamp_first = 0; clamp_first < 2; clamp_first++) {
         check(t, (struct draw) {
            .mode = mode, .static_clamp = static_clamp,
            .clamp = clamp, .clip = clip, .clamp_first = clamp_first,
         });
      }
   }
}

static void
check_shader_objects(struct test *t)
{
   /* The app only sets what its features let it set. */
   if (!t->has_clamp) {
      check(t, (struct draw) { .mode = SHADER_OBJECTS });
      check(t, (struct draw) { .mode = SHADER_OBJECTS_AFTER_PIPELINE });
      return;
   }

   for (enum setting clamp = OFF; clamp <= ON; clamp++) {
      check_shader_objects_with_clamp(t, SHADER_OBJECTS, UNSET, clamp);

      /* The clamp of the pipeline is dynamic, off or on. None of them may
       * leave a clip setting behind.
       */
      for (enum setting static_clamp = UNSET; static_clamp <= ON;
           static_clamp++) {
         check_shader_objects_with_clamp(t, SHADER_OBJECTS_AFTER_PIPELINE,
                                         static_clamp, clamp);
      }
   }
}

static void
check_pipelines(struct test *t)
{
   const enum setting last_clamp = t->has_clamp ? ON : OFF;
   const enum setting last_clip = t->has_clip ? ON : UNSET;

   for (enum setting clamp = OFF; clamp <= last_clamp; clamp++) {
      const enum setting other_clamp = clamp == ON ? OFF : ON;

      for (enum setting clip = UNSET; clip <= last_clip; clip++) {
         /* Both static, or no clip setting. */
         check(t, (struct draw) {
            .mode = PIPELINE, .static_clamp = clamp, .static_clip = clip,
         });
         if (!t->has_clamp)
            continue;

         /* Dynamic settings override the opposite static ones. */
         for (unsigned last = 0; last < 2; last++) {
            check(t, (struct draw) {
               .mode = PIPELINE, .bind_pipeline_last = last,
               .static_clamp = other_clamp, .clamp = clamp,
               .static_clip = clip,
            });
            if (clip == UNSET)
               continue;

            const enum setting other_clip = clip == ON ? OFF : ON;
            check(t, (struct draw) {
               .mode = PIPELINE, .bind_pipeline_last = last,
               .static_clamp = clamp,
               .static_clip = other_clip, .clip = clip,
            });
            for (unsigned clamp_first = 0; clamp_first < 2; clamp_first++) {
               check(t, (struct draw) {
                  .mode = PIPELINE, .bind_pipeline_last = last,
                  .clamp_first = clamp_first,
                  .static_clamp = other_clamp, .clamp = clamp,
                  .static_clip = other_clip, .clip = clip,
               });
            }
         }
      }
   }
}

int
main(void)
{
   static const struct {
      bool clamp, clip;
   } devices[] = {
      { false, false },
      { true, false },
      { true, true },
   };
   static struct test t;

   create_instance(&t);
   for (unsigned i = 0; i < ARRAY_SIZE(devices); i++) {
      create_device(&t, devices[i].clamp, devices[i].clip);
      check_shader_objects(&t);
      check_pipelines(&t);
      destroy_device(&t);
   }
   t.instance.DestroyInstance(t.instance_handle, NULL);

   printf("lvp_depth_clip: %u of %u draws failed\n", t.failures, t.draws);
   return t.failures != 0;
}
