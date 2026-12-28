/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * What the driver records for viewports that the hardware cannot take. It then
 * gets another viewport, and the vertex shader moves the positions for it with
 * a table that the root table names (agx_viewport.h). Every draw has to use
 * both of them or none, also where only the viewport or only the shader changes
 * and the driver keeps the rest of its state from the draw before (#4085).
 *
 * Records under the no-op DRM shim (run-shim.py) and submits nothing.
 *
 * Exit status 0 = pass.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx3b_draw_state_upload.h"
#include "agx_viewport.h"
#include "hk_cmd_buffer.h"
#include "hk_shader.h"

#include "aurora_viewport_range_shaders.h"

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
   X(CreateDevice) X(DestroyInstance) X(EnumeratePhysicalDevices)              \
   X(GetDeviceProcAddr) X(GetPhysicalDeviceMemoryProperties)                   \
   X(GetPhysicalDeviceProperties)
#define DEVICE_FUNCTIONS(X)                                                    \
   X(AllocateCommandBuffers) X(AllocateMemory) X(BeginCommandBuffer)           \
   X(BindImageMemory) X(CmdBeginRendering) X(CmdBindPipeline) X(CmdDraw)       \
   X(CmdEndRendering) X(CmdSetViewport) X(CreateCommandPool)                   \
   X(CreateGraphicsPipelines) X(CreateImage) X(CreateImageView)                \
   X(CreatePipelineLayout) X(CreateShaderModule) X(DestroyCommandPool)         \
   X(DestroyDevice) X(DestroyImage) X(DestroyImageView) X(DestroyPipeline)     \
   X(DestroyPipelineLayout) X(DestroyShaderModule) X(EndCommandBuffer)         \
   X(FreeMemory) X(GetImageMemoryRequirements)

static struct {
#define X(name) PFN_vk##name name;
   INSTANCE_FUNCTIONS(X)
   DEVICE_FUNCTIONS(X)
#undef X
} vk;

static VkDevice dev;
static VkPipelineLayout layout;
static VkCommandBuffer cmd;
static unsigned failed, tails;

static const VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM;

/* Only x differs, so that nothing else makes the driver build all its state.
 * They cover half of the target, because it switches the scissor off for one
 * that covers all of it, which is such a change. */
static const VkViewport fits = {0, 0, SIZE, SIZE / 2, 0, 1};
static const VkViewport reaches_out = {-20000, 0, 24000, SIZE / 2, 0, 1};

static VkPipeline
create_pipeline(const uint32_t *vert, size_t vert_size)
{
   const VkShaderModuleCreateInfo module_info[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = vert_size,
         .pCode = vert,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(viewport_range_frag),
         .pCode = viewport_range_frag,
      },
   };
   VkPipelineShaderStageCreateInfo stages[2];
   for (unsigned i = 0; i < 2; ++i) {
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT,
         .pName = "main",
      };
      VK(vk.CreateShaderModule(dev, &module_info[i], NULL, &stages[i].module));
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
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo viewports = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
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
   const VkDynamicState dynamic_viewport = VK_DYNAMIC_STATE_VIEWPORT;
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dynamic_viewport,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &input_assembly,
      .pViewportState = &viewports,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blending,
      .pDynamicState = &dynamic,
      .layout = layout,
   };
   VkPipeline pipeline;
   VK(vk.CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                 &pipeline));
   for (unsigned i = 0; i < 2; ++i)
      vk.DestroyShaderModule(dev, stages[i].module, NULL);
   return pipeline;
}

/* Bind a pipeline and return its vertex shader. */
static struct hk_api_shader *
bind(VkPipeline pipeline)
{
   vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   return hk_cmd_buffer_from_handle(cmd)->state.gfx.shaders[MESA_SHADER_VERTEX];
}

/* Whether the viewport of the last complete state has this scale. In y it is
 * SIZE / 4 for all of them, so another value is the one in x. */
static bool
tail_has_scale(const struct hk_graphics_state *gfx, float scale)
{
   const uint8_t *bytes =
      gfx->g17p_bind_tail_memo.state_cpu + AGX_G17P_BIND_GROUP_BYTES;
   for (unsigned i = 0; i + 4 <= gfx->g17p_bind_tail_memo.viewport_length;
        i += 4) {
      float value;
      memcpy(&value, bytes + i, sizeof(value));
      if (value == scale)
         return true;
   }
   return false;
}

/* Draw, and compare what the hardware and the vertex shader get. */
static void
draw(const char *name, const VkViewport *viewport, bool remap)
{
   const struct hk_graphics_state *gfx =
      &hk_cmd_buffer_from_handle(cmd)->state.gfx;

   vk.CmdDraw(cmd, 27, 1, 0, 0);

   const struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   const bool table = gfx->descriptors.root.draw.viewport_remap != 0;
   const bool tail = gfx->g17p_bind_tail_memo.valid &&
                     gfx->g17p_bind_tail_memo.viewport_valid;
   const bool tail_ok =
      !tail || tail_has_scale(gfx, remap ? AGX_MAX_HW_VIEWPORT / 2
                                         : viewport->width / 2);
   const bool ok = gfx->viewport_remap == remap && table == remap &&
                   (!remap || vs->viewport_remap) && tail_ok;

   printf("%s %s: want %s; %s, %s table, vertex shader %s, hardware state %s\n",
          ok ? "ok  " : "FAIL", name, remap ? "remap" : "no remap",
          gfx->viewport_remap ? "remap" : "no remap", table ? "a" : "no",
          vs->viewport_remap ? "moves" : "does not move",
          !tail ? "not looked at" : tail_ok ? "right" : "wrong");
   failed += !ok;
   tails += tail;
}

static void
check_draws(VkPipeline pipeline, VkPipeline other)
{
   /* Only the viewport changes. The twin stays bound after the first draw that
    * needs it, so the draws after it must not find the table. */
   bind(pipeline);
   vk.CmdSetViewport(cmd, 0, 1, &fits);
   draw("ordinary viewport", &fits, false);
   vk.CmdSetViewport(cmd, 0, 1, &reaches_out);
   draw("far viewport", &reaches_out, true);
   draw("far viewport again", &reaches_out, true);
   vk.CmdSetViewport(cmd, 0, 1, &fits);
   draw("back to the ordinary one", &fits, false);
   draw("ordinary viewport again", &fits, false);
   vk.CmdSetViewport(cmd, 0, 1, &reaches_out);
   draw("back to the far one", &reaches_out, true);
   vk.CmdSetViewport(cmd, 0, 1, &fits);
   bind(pipeline);
   draw("ordinary viewport and shader", &fits, false);

   /* Only the shader changes, between one that cannot move its positions, which
    * draws with the viewport of the application, and one that can. */
   vk.CmdSetViewport(cmd, 0, 1, &reaches_out);
   struct hk_api_shader *fixed = bind(other);
   struct hk_border_source *source = fixed->viewport_source;
   CHECK(source && !fixed->viewport_remap);
   fixed->viewport_source = NULL;
   draw("far viewport, fixed shader", &reaches_out, false);
   bind(pipeline);
   draw("the other shader", &reaches_out, true);
   CHECK(bind(other) == fixed);
   draw("the fixed shader again", &reaches_out, false);
   vk.CmdSetViewport(cmd, 0, 1, &fits);
   draw("ordinary viewport, fixed shader", &fits, false);
   fixed->viewport_source = source;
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
   VkPhysicalDeviceMemoryProperties mem_props;
   vk.GetPhysicalDeviceMemoryProperties(pdev, &mem_props);
   printf("%s\n", props.deviceName);

   /* No mesh shaders: with them, a change of the height of the viewport makes
    * the driver build all of its state again. */
   const VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   VK(vk.CreateDevice(pdev, &dci, NULL, &dev));
#define X(name)                                                                \
   vk.name = (PFN_vk##name)vk.GetDeviceProcAddr(dev, "vk" #name);              \
   CHECK(vk.name);
   DEVICE_FUNCTIONS(X)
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
   uint32_t type = 0;
   while (type < mem_props.memoryTypeCount &&
          !(reqs.memoryTypeBits & (1u << type)))
      type++;
   CHECK(type < mem_props.memoryTypeCount);
   const VkMemoryAllocateInfo memory_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   VK(vk.AllocateMemory(dev, &memory_info, NULL, &memory));
   VK(vk.BindImageMemory(dev, image, memory, 0));
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = color_format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   VK(vk.CreateImageView(dev, &view_info, NULL, &view));

   /* The corners, the viewport and the size of a point. */
   const VkPushConstantRange push = {VK_SHADER_STAGE_VERTEX_BIT, 0, 68};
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
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK(vk.AllocateCommandBuffers(dev, &cmd_info, &cmd));

   /* The second one differs only in the version of the compiler that wrote it.
    * That makes it a new shader for the driver, which draws the same. */
   uint32_t other_vert[ARRAY_SIZE(viewport_range_vert)];
   memcpy(other_vert, viewport_range_vert, sizeof(other_vert));
   other_vert[2]++;
   VkPipeline pipelines[] = {
      create_pipeline(viewport_range_vert, sizeof(viewport_range_vert)),
      create_pipeline(other_vert, sizeof(other_vert)),
   };

   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   VK(vk.BeginCommandBuffer(cmd, &begin));
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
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
   check_draws(pipelines[0], pipelines[1]);
   vk.CmdEndRendering(cmd);
   VK(vk.EndCommandBuffer(cmd));

   /* The chips with this kind of state must have shown it. */
   const struct hk_device *device = hk_device_from_handle(dev);
   if (agx_chip_native_agx3(device->dev.chip) && !tails) {
      printf("FAIL: never saw the state of the hardware\n");
      ++failed;
   }

   vk.DestroyCommandPool(dev, pool, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(pipelines); ++i)
      vk.DestroyPipeline(dev, pipelines[i], NULL);
   vk.DestroyPipelineLayout(dev, layout, NULL);
   vk.DestroyImageView(dev, view, NULL);
   vk.DestroyImage(dev, image, NULL);
   vk.FreeMemory(dev, memory, NULL);
   vk.DestroyDevice(dev, NULL);
   vk.DestroyInstance(instance, NULL);
   printf("%s\n", failed ? "FAIL" : "PASS: test-hk-viewport-remap-draw");
   return failed ? 1 : 0;
}
