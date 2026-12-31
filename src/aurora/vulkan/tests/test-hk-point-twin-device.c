/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Which vertices carry a point size (run under the no-op DRM shim, one run per
 * chip).
 *
 * The hardware needs it to draw points, and otherwise it is a word of every
 * vertex for nothing. A shader that writes none, and whose topology is not
 * known when it is compiled, leaves it out. hk_flush_viewport_twin() has to
 * replace that shader for points, whatever changed since the last draw.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_point_twin_shaders.h"
#include "hk_shader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkInstance instance;
static VkPhysicalDevice pdev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
static VkPipelineLayout layout;
static VkCommandBuffer cb;
static VkBuffer indirect;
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

#define SIZE   64
#define FORMAT VK_FORMAT_R8G8B8A8_UNORM

#define TRIANGLES VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
#define LINES     VK_PRIMITIVE_TOPOLOGY_LINE_LIST
#define POINTS    VK_PRIMITIVE_TOPOLOGY_POINT_LIST
#define PATCHES   VK_PRIMITIVE_TOPOLOGY_PATCH_LIST

static const VkViewport fits = {0, 0, SIZE, SIZE, 0, 1};
static const VkViewport reaches_out = {-20000, 0, 24000, SIZE, 0, 1};

static VkPipeline
create_pipeline(bool writes_size, VkPrimitiveTopology topology, bool dynamic)
{
   VkPipelineShaderStageCreateInfo stages[2];
   for (unsigned i = 0; i < 2; ++i) {
      const VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = i             ? sizeof(point_twin_frag)
                     : writes_size ? sizeof(point_twin_size_vert)
                                   : sizeof(point_twin_vert),
         .pCode = i             ? point_twin_frag
                  : writes_size ? point_twin_size_vert
                                : point_twin_vert,
      };
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT,
         .pName = "main",
      };
      VK(PROC(CreateShaderModule)(device, &info, NULL, &stages[i].module));
   }
   const VkFormat format = FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = topology,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo blending = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   static const VkDynamicState states[] = {
      VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
      VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
      VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
   };
   const VkPipelineDynamicStateCreateInfo dynamic_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = dynamic ? 3 : 2,
      .pDynamicStates = states,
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
      .pColorBlendState = &blending,
      .pDynamicState = &dynamic_info,
      .layout = layout,
   };
   VkPipeline pipeline;
   VK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                    &pipeline));
   for (unsigned i = 0; i < 2; ++i)
      PROC(DestroyShaderModule)(device, stages[i].module, NULL);
   return pipeline;
}

static const struct hk_api_shader *
last_stage(void)
{
   const struct hk_graphics_state *gfx =
      &hk_cmd_buffer_from_handle(cb)->state.gfx;
   return gfx->shaders[MESA_SHADER_TESS_EVAL]
             ?: gfx->shaders[MESA_SHADER_VERTEX];
}

static void
expect(const char *name, bool size, bool replaced,
       const struct hk_api_shader *bound, bool remap)
{
   const struct hk_graphics_state *gfx =
      &hk_cmd_buffer_from_handle(cb)->state.gfx;
   const struct agx_unlinked_uvs_layout *uvs =
      &last_stage()->variants[HK_VS_VARIANT_HW].info.uvs;
   agx_unpack(NULL, &uvs->osel, OUTPUT_SELECT, osel);
   const bool table = gfx->descriptors.root.draw.viewport_remap != 0;
   const bool ok = agx_uvs_has_point_size(uvs) == size &&
                   osel.point_size == size &&
                   (last_stage() != bound) == replaced &&
                   gfx->viewport_remap == remap && table == remap;

   printf("%s %s: %u words, %s point size, %s shader, %s\n",
          ok ? "ok  " : "FAIL", name, uvs->size,
          agx_uvs_has_point_size(uvs) ? "a" : "no",
          last_stage() == bound ? "the same" : "another",
          gfx->viewport_remap ? "remap" : "no remap");
   failed |= !ok;
}

static void
draw(void)
{
   PROC(CmdDraw)(cb, 3, 1, 0, 0);
}

static const struct hk_api_shader *
bind(VkPipeline pipeline)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   return last_stage();
}

static void
set_topology(VkPrimitiveTopology topology)
{
   PROC(CmdSetPrimitiveTopology)(cb, topology);
}

static void
set_viewport(const VkViewport *viewport)
{
   PROC(CmdSetViewportWithCount)(cb, 1, viewport);
}

static void
check_pipelines(void)
{
   enum {
      TRIANGLE_CLASS,
      POINT_CLASS,
      WRITES_SIZE,
      STATIC_TRIANGLES,
      STATIC_POINTS,
      COUNT,
   };
   const VkPipeline pipelines[COUNT] = {
      [TRIANGLE_CLASS] = create_pipeline(false, TRIANGLES, true),
      [POINT_CLASS] = create_pipeline(false, POINTS, true),
      [WRITES_SIZE] = create_pipeline(true, TRIANGLES, true),
      [STATIC_TRIANGLES] = create_pipeline(false, TRIANGLES, false),
      [STATIC_POINTS] = create_pipeline(false, POINTS, false),
   };

   set_viewport(&fits);
   const struct hk_api_shader *vs = bind(pipelines[TRIANGLE_CLASS]);
   set_topology(TRIANGLES);
   draw();
   expect("triangles", false, false, vs, false);
   const unsigned words = vs->variants[HK_VS_VARIANT_HW].info.uvs.size;
   set_topology(LINES);
   draw();
   expect("lines", false, false, vs, false);

   /* Only the topology changes. The twin can stay for what follows. */
   set_topology(POINTS);
   draw();
   expect("points", true, true, vs, false);
   const struct hk_api_shader *twin = last_stage();
   CHECK(twin->variants[HK_VS_VARIANT_HW].info.uvs.size == words + 1);
   draw();
   expect("points again", true, true, vs, false);
   set_topology(TRIANGLES);
   draw();
   expect("triangles after points", true, true, vs, false);

   /* Only the shader changes. */
   CHECK(bind(pipelines[TRIANGLE_CLASS]) == vs);
   draw();
   expect("triangles, bound again", false, false, vs, false);
   set_topology(POINTS);
   bind(pipelines[STATIC_TRIANGLES]);
   draw();
   CHECK(bind(pipelines[TRIANGLE_CLASS]) == vs);
   set_topology(POINTS);
   draw();
   expect("points, bound again", true, true, vs, false);
   CHECK(last_stage() == twin);

   /* The same twin is for the viewports that do not fit. */
   set_viewport(&reaches_out);
   draw();
   expect("points, far viewport", true, true, vs, true);
   set_viewport(&fits);
   draw();
   expect("points, ordinary viewport", true, true, vs, false);
   bind(pipelines[TRIANGLE_CLASS]);
   set_topology(TRIANGLES);
   set_viewport(&reaches_out);
   draw();
   expect("triangles, far viewport", true, true, vs, true);
   CHECK(last_stage() == twin);
   set_topology(POINTS);
   draw();
   expect("points, same far viewport", true, true, vs, true);
   set_viewport(&fits);

   /* The records of an indirect draw take the shaders of the first draw. */
   bind(pipelines[TRIANGLE_CLASS]);
   PROC(CmdDrawIndirectCount)(cb, indirect, 16, indirect, 0, 4, 16);
   expect("points, indirect count", true, true, vs, false);
   bind(pipelines[TRIANGLE_CLASS]);
   PROC(CmdDrawIndirect)(cb, indirect, 16, 4, 16);
   expect("points, indirect", true, true, vs, false);

   /* No other shader where the first one has a size. */
   vs = bind(pipelines[POINT_CLASS]);
   draw();
   expect("points, made for points", true, false, vs, false);
   vs = bind(pipelines[WRITES_SIZE]);
   draw();
   expect("points, writes a size", true, false, vs, false);
   vs = bind(pipelines[STATIC_POINTS]);
   draw();
   expect("static points", true, false, vs, false);
   vs = bind(pipelines[STATIC_TRIANGLES]);
   draw();
   expect("static triangles", false, false, vs, false);

   for (unsigned i = 0; i < COUNT; ++i)
      PROC(DestroyPipeline)(device, pipelines[i], NULL);
}

static VkShaderEXT
shader_object(VkShaderStageFlagBits stage, VkShaderStageFlags next,
              const uint32_t *code, size_t size)
{
   const VkShaderCreateInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage = stage,
      .nextStage = next,
      .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize = size,
      .pCode = code,
      .pName = "main",
   };
   VkShaderEXT shader;
   VK(PROC(CreateShadersEXT)(device, 1, &info, NULL, &shader));
   return shader;
}

static const struct hk_api_shader *
bind_objects(VkShaderEXT vs, VkShaderEXT tcs, VkShaderEXT tes, VkShaderEXT fs)
{
   const VkShaderStageFlagBits stages[] = {
      VK_SHADER_STAGE_VERTEX_BIT,
      VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkShaderEXT shaders[] = {vs, tcs, tes, fs};
   PROC(CmdBindShadersEXT)(cb, ARRAY_SIZE(stages), stages, shaders);
   return last_stage();
}

/* Shader objects know no topology, and only one of the two tessellation stages
 * has to say that it is points. */
static void
check_objects(void)
{
   const VkShaderEXT vs = shader_object(
      VK_SHADER_STAGE_VERTEX_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      point_twin_vert, sizeof(point_twin_vert));
   const VkShaderEXT tes = shader_object(
      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
      point_twin_tese, sizeof(point_twin_tese));
   const VkShaderEXT fs = shader_object(VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                        point_twin_frag,
                                        sizeof(point_twin_frag));

   /* Behind the entry point, which is the only one and comes with its
    * interface before all execution modes: OpExecutionMode %main PointMode. */
   const uint32_t *code = point_twin_tesc;
   uint32_t points[ARRAY_SIZE(point_twin_tesc) + 3];
   unsigned at = 5;
   while ((code[at] & 0xffff) != 15 /* OpEntryPoint */) {
      at += code[at] >> 16;
      CHECK(at < ARRAY_SIZE(point_twin_tesc));
   }
   const uint32_t mode[] = {3 << 16 | 16, code[at + 2], 10};
   at += code[at] >> 16;
   memcpy(points, code, at * 4);
   memcpy(points + at, mode, sizeof(mode));
   memcpy(points + at + 3, code + at, sizeof(point_twin_tesc) - at * 4);
   VkShaderEXT tcs[2];
   for (unsigned i = 0; i < 2; ++i) {
      tcs[i] = shader_object(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                             VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                             i ? points : point_twin_tesc,
                             i ? sizeof(points) : sizeof(point_twin_tesc));
   }

   PROC(CmdSetVertexInputEXT)(cb, 0, NULL, 0, NULL);
   PROC(CmdSetRasterizationSamplesEXT)(cb, VK_SAMPLE_COUNT_1_BIT);
   PROC(CmdSetSampleMaskEXT)(cb, VK_SAMPLE_COUNT_1_BIT, &(VkSampleMask){1});
   PROC(CmdSetPolygonModeEXT)(cb, VK_POLYGON_MODE_FILL);
   PROC(CmdSetTessellationDomainOriginEXT)(
      cb, VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT);
   PROC(CmdSetPatchControlPointsEXT)(cb, 3);
   PROC(CmdSetRasterizerDiscardEnable)(cb, VK_FALSE);
   PROC(CmdSetPrimitiveRestartEnable)(cb, VK_FALSE);
   PROC(CmdSetCullMode)(cb, VK_CULL_MODE_NONE);
   PROC(CmdSetFrontFace)(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
   PROC(CmdSetDepthTestEnable)(cb, VK_FALSE);
   PROC(CmdSetDepthWriteEnable)(cb, VK_FALSE);
   PROC(CmdSetDepthBiasEnable)(cb, VK_FALSE);
   PROC(CmdSetStencilTestEnable)(cb, VK_FALSE);
   PROC(CmdSetAlphaToCoverageEnableEXT)(cb, VK_FALSE);
   PROC(CmdSetColorBlendEnableEXT)(cb, 0, 1, &(VkBool32){VK_FALSE});
   PROC(CmdSetColorWriteMaskEXT)(cb, 0, 1, &(VkColorComponentFlags){0xf});
   set_viewport(&fits);

   const struct hk_api_shader *bound = bind_objects(vs, VK_NULL_HANDLE, VK_NULL_HANDLE, fs);
   set_topology(TRIANGLES);
   draw();
   expect("object, triangles", false, false, bound, false);
   set_topology(POINTS);
   draw();
   expect("object, points", true, true, bound, false);

   set_topology(PATCHES);
   bound = bind_objects(vs, tcs[0], tes, fs);
   draw();
   expect("patches", false, false, bound, false);
   CHECK(bind_objects(vs, tcs[1], tes, fs) == bound);
   draw();
   expect("patches, points", true, true, bound, false);
   CHECK(bind_objects(vs, tcs[0], tes, fs) == bound);
   draw();
   expect("patches again", false, false, bound, false);
   bind_objects(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);

   const VkShaderEXT all[] = {vs, tcs[0], tcs[1], tes, fs};
   for (unsigned i = 0; i < ARRAY_SIZE(all); ++i)
      PROC(DestroyShaderEXT)(device, all[i], NULL);
}

static VkDeviceMemory
allocate(const VkMemoryRequirements *reqs)
{
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs->size,
      .memoryTypeIndex = ffs(reqs->memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   VK(PROC(AllocateMemory)(device, &info, NULL, &memory));
   return memory;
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
   VK(((PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(
      VK_NULL_HANDLE, "vkCreateInstance"))(&instance_info, NULL, &instance));
   uint32_t count = 1;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceShaderObjectFeaturesEXT objects = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .shaderObject = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &objects,
      .drawIndirectCount = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
      .features = {.tessellationShader = VK_TRUE, .multiDrawIndirect = VK_TRUE},
   };
   const char *extension = VK_EXT_SHADER_OBJECT_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
   };
   VK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device));
   gdpa = IPROC(GetDeviceProcAddr);
   printf("%s\n", agx_chip_name(hk_device_from_handle(device)->dev.chip));

   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096,
      .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   VK(PROC(CreateBuffer)(device, &buffer_info, NULL, &indirect));
   VkMemoryRequirements reqs;
   PROC(GetBufferMemoryRequirements)(device, indirect, &reqs);
   VkDeviceMemory buffer_memory = allocate(&reqs);
   VK(PROC(BindBufferMemory)(device, indirect, buffer_memory, 0));

   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   VkImage image;
   VK(PROC(CreateImage)(device, &image_info, NULL, &image));
   PROC(GetImageMemoryRequirements)(device, image, &reqs);
   VkDeviceMemory image_memory = allocate(&reqs);
   VK(PROC(BindImageMemory)(device, image, image_memory, 0));
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FORMAT,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   VK(PROC(CreateImageView)(device, &view_info, NULL, &view));

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   VK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool));
   const VkCommandBufferAllocateInfo cb_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK(PROC(AllocateCommandBuffers)(device, &cb_info, &cb));

   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   VK(PROC(BeginCommandBuffer)(cb, &begin));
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
   PROC(CmdBeginRendering)(cb, &rendering);
   PROC(CmdSetScissorWithCount)(cb, 1, &rendering.renderArea);
   check_pipelines();
   check_objects();
   PROC(CmdEndRendering)(cb);
   VK(PROC(EndCommandBuffer)(cb));

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyImageView)(device, view, NULL);
   PROC(DestroyImage)(device, image, NULL);
   PROC(FreeMemory)(device, image_memory, NULL);
   PROC(DestroyBuffer)(device, indirect, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%s\n", failed ? "FAIL" : "PASS: test-hk-point-twin-device");
   return failed;
}
