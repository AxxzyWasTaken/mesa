/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The line width in the draw's records (run under the no-op DRM shim, one run
 * per chip).
 *
 * VK_POLYGON_MODE_LINE draws the edges of triangles as line segments, and
 * lineWidth is the width of those. So the width has to go out for lines and for
 * such edges, also after a draw that changes only the width or only the mode.
 *
 * The hardware takes the size of the corners in VK_POLYGON_MODE_POINT from the
 * same field. Without polygonModePointSize they are 1 pixel wide.
 */
#include "agx3b_vulkan_gpl_fast_link_shaders.h"
#include "agx_hal200_draw_state.h"
#include "agx_helpers.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_ppp_records_test.h"

#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkInstance instance;
static VkPhysicalDevice pdev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
static bool failed;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))
#define IPROC(name)                                                            \
   ((PFN_vk##name)vk_icdGetInstanceProcAddr(instance, "vk" #name))

#define SIZE   128
#define FORMAT VK_FORMAT_R8G8B8A8_UNORM

#define TRIANGLES VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
#define LINES     VK_PRIMITIVE_TOPOLOGY_LINE_LIST
#define FILL      VK_POLYGON_MODE_FILL
#define EDGES     VK_POLYGON_MODE_LINE
#define CORNERS   VK_POLYGON_MODE_POINT

static const struct draw {
   const char *name;
   VkPrimitiveTopology topology;
   VkPolygonMode mode;
   float width;
} draws[] = {
   /* With triangles first, a compute pass could replace the render. */
   {"lines, 3 wide", LINES, FILL, 3},
   {"filled triangles", TRIANGLES, FILL, 3},
   {"edges, 3 wide", TRIANGLES, EDGES, 3},
   {"edges, 1 wide", TRIANGLES, EDGES, 1},
   {"edges, 16 wide", TRIANGLES, EDGES, 16},
   {"filled triangles after edges", TRIANGLES, FILL, 16},
   {"edges, 16 wide again", TRIANGLES, EDGES, 16},
   {"lines, 16 wide", LINES, FILL, 16},
   {"lines, 5 wide", LINES, FILL, 5},
   {"edges, 5 wide", TRIANGLES, EDGES, 5},
   {"edges, 2.5 wide", TRIANGLES, EDGES, 2.5},
   {"corners, 5 wide", TRIANGLES, CORNERS, 5},
   {"lines after corners, 5 wide", LINES, CORNERS, 5},
   {"corners after lines, 5 wide", TRIANGLES, CORNERS, 5},
   {"corners, 16 wide", TRIANGLES, CORNERS, 16},
};

struct face {
   unsigned width, mode;
};

/* All chips have the line width in bits 8 to 15 and the polygon mode in bits 18
 * and 19. */
static struct face
unpack_face(uint32_t word)
{
   return (struct face){.width = (word >> 8) & 0xff, .mode = (word >> 18) & 3};
}

/* The front and the back for the last draw, whose stream starts at begin. For M3
 * to A18 Pro this is the state that the driver packed last. On M1 and M2, sent
 * keeps what the draws before it have sent. */
static void
read_faces(struct hk_cmd_buffer *cmd, const uint8_t *begin,
           struct ppp_records *sent, struct face faces[2])
{
   const struct hk_cs *cs = cmd->current_cs.gfx;
   const enum agx_chip chip = hk_cmd_buffer_device(cmd)->dev.chip;

   if (agx_chip_is_agx2_isa(chip)) {
      ppp_records_read(cmd, begin, cs->current, sent);
      const struct AGX_FRAGMENT_FACE *both[] = {&sent->front_face,
                                                &sent->back_face};
      for (unsigned i = 0; i < 2; ++i)
         faces[i] = (struct face){both[i]->line_width, both[i]->polygon_mode};
   } else if (agx_chip_native_agx3(chip)) {
      const uint8_t *state = cmd->state.gfx.g17p_bind_tail_memo.state_cpu;
      CHECK(state);
      uint32_t record[AGX_PPP_HAL200_PRIMARY_FACE_LENGTH / 4];
      memcpy(record, state + AGX_HAL200_PRIMARY_FACE_OFFSET, sizeof(record));
      CHECK(record[0] == AGX_PPP_HAL200_PRIMARY_FACE_HEADER);
      faces[0] = unpack_face(record[2]);
      faces[1] = unpack_face(record[4]);
   } else {
      CHECK(cs->m5_ppp_emitted_valid);
      const struct agx_ppp_hal300_graphics_core *core =
         &cs->m5_ppp_emitted_state;
      const unsigned primary_face = 4;
      uint32_t record[4];
      CHECK(core->lengths[primary_face] >= sizeof(record));
      memcpy(record, core->bytes + core->offsets[primary_face],
             sizeof(record));
      faces[0] = unpack_face(record[2]);
      faces[1] = unpack_face(record[3]);
   }
}

static void
check_draw(const struct face faces[2], unsigned samples, bool dynamic,
           const struct draw *d)
{
   const unsigned want_mode =
      d->mode == EDGES ? 1 : (d->mode == CORNERS ? 2 : 0);
   const float expected_w =
      (d->topology == TRIANGLES && d->mode == CORNERS) ? 1.0f : d->width;
   const unsigned want_width = agx_pack_line_width(expected_w);
   for (unsigned back = 0; back < 2; ++back) {
      const unsigned width = faces[back].width;
      const unsigned mode = faces[back].mode;
      /* Nothing reads the width of filled triangles. */
      const bool has_width =
         d->topology == LINES || d->mode == EDGES || d->mode == CORNERS;
      if (mode == want_mode && (!has_width || width == want_width))
         continue;
      printf("FAIL %ux%s, %s, %s: mode %u and width %g, expected %u and %g\n",
             samples, dynamic ? " dynamic" : "", d->name,
             back ? "back" : "front", mode, (width + 1) / 16.0, want_mode,
             expected_w);
      failed = true;
   }
}

/* With all three states of a draw in the pipeline, or all three dynamic */
static VkPipeline
create_pipeline(VkShaderModule vs, VkShaderModule fs, VkPipelineLayout layout,
                unsigned samples, bool is_dynamic, const struct draw *d)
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
      .topology = d->topology,
   };
   const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = d->mode,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = d->width,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   static const VkDynamicState states[] = {
      VK_DYNAMIC_STATE_LINE_WIDTH,
      VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
      VK_DYNAMIC_STATE_POLYGON_MODE_EXT,
   };
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = is_dynamic ? ARRAY_SIZE(states) : 0,
      .pDynamicStates = states,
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
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dynamic,
      .layout = layout,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

/* All draws in one render */
static void
check(VkCommandPool pool, VkShaderModule vs, VkShaderModule fs,
      VkPipelineLayout layout, unsigned samples, bool dynamic)
{
   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage image;
   CHECK(PROC(CreateImage)(device, &image_info, NULL, &image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, image, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, image, memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(PROC(CreateImageView)(device, &view_info, NULL, &view) == VK_SUCCESS);

   VkPipeline pipelines[ARRAY_SIZE(draws)] = {0};
   for (unsigned i = 0; i < (dynamic ? 1 : ARRAY_SIZE(draws)); ++i)
      pipelines[i] =
         create_pipeline(vs, fs, layout, samples, dynamic, &draws[i]);

   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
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
   PROC(CmdBeginRendering)(cb, &rendering);
   struct hk_cs *cs = NULL;
   struct ppp_records sent = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i) {
      const struct draw *d = &draws[i];
      if (!dynamic || !i)
         PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               pipelines[i]);
      if (dynamic) {
         PROC(CmdSetPrimitiveTopology)(cb, d->topology);
         PROC(CmdSetPolygonModeEXT)(cb, d->mode);
         PROC(CmdSetLineWidth)(cb, d->width);
      }
      const uint8_t *begin = cs ? cs->current : NULL;
      PROC(CmdDraw)(cb, 6, 1, 0, 0);
      CHECK(cmd->current_cs.gfx && (!cs || cmd->current_cs.gfx == cs));
      cs = cmd->current_cs.gfx;
      struct face faces[2];
      read_faces(cmd, begin ? begin : cs->start, &sent, faces);
      check_draw(faces, samples, dynamic, d);
   }
   PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   for (unsigned i = 0; i < ARRAY_SIZE(draws); ++i)
      PROC(DestroyPipeline)(device, pipelines[i], NULL);
   PROC(DestroyImageView)(device, view, NULL);
   PROC(DestroyImage)(device, image, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   printf("%ux%s done\n", samples, dynamic ? " dynamic" : "");
}

static VkShaderModule
shader_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return module;
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   CHECK(((PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(
            VK_NULL_HANDLE, "vkCreateInstance"))(&instance_info, NULL,
                                                 &instance) == VK_SUCCESS);
   uint32_t count = 1;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   /* The driver has to offer all of it, or the test asks for too much. */
   VkPhysicalDeviceProperties props;
   IPROC(GetPhysicalDeviceProperties)(pdev, &props);
   CHECK(props.limits.lineWidthRange[1] >= 16);
   VkPhysicalDeviceFeatures supported;
   IPROC(GetPhysicalDeviceFeatures)(pdev, &supported);
   CHECK(supported.wideLines && supported.fillModeNonSolid);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
      .extendedDynamicState3PolygonMode = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &eds3,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
      .features = {.fillModeNonSolid = VK_TRUE, .wideLines = VK_TRUE},
   };
   const char *extensions[] = {VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME};
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);

   VkShaderModule vs =
      shader_module(gpl_fast_link_vert, sizeof(gpl_fast_link_vert));
   VkShaderModule fs =
      shader_module(gpl_fast_link_frag, sizeof(gpl_fast_link_frag));
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VkPipelineLayout layout;
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   printf("%s\n", agx_chip_name(hk_device_from_handle(device)->dev.chip));
   for (unsigned samples = 1; samples <= 4; samples *= 4) {
      check(pool, vs, fs, layout, samples, false);
      check(pool, vs, fs, layout, samples, true);
   }

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
