/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Whether the hardware is told on M1 and M2 that another kind of primitive
 * comes out of the shaders (run under the no-op DRM shim, one run per chip).
 *
 * A draw leaves out the records that stay the same. Three of them depend on
 * whether points, lines or triangles are rasterized: the fragment control, which
 * turns off the merging of triangles and the depth bias for the others, and the
 * type itself for both faces. In VK_POLYGON_MODE_POINT the line width depends on
 * it too: the corners of triangles are 1 pixel wide whatever lineWidth says.
 * Geometry and tessellation shaders can change the kind while the topology stays
 * the same.
 */
#include "agx_helpers.h"
#include "compiler/spirv/spirv.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"

#include "hk_object_type_frag.spv.h"
#include "hk_object_type_isolines_tese.spv.h"
#include "hk_object_type_lines_geom.spv.h"
#include "hk_object_type_points_geom.spv.h"
#include "hk_object_type_points_tese.spv.h"
#include "hk_object_type_tesc.spv.h"
#include "hk_object_type_triangles_tese.spv.h"
#include "hk_object_type_vert.spv.h"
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

#define SIZE       128
#define FORMAT     VK_FORMAT_R8G8B8A8_UNORM
#define LINE_WIDTH 5

#define TRIANGLES AGX_OBJECT_TYPE_TRIANGLE
#define LINES     AGX_OBJECT_TYPE_LINE
#define POINTS    AGX_OBJECT_TYPE_POINT_SPRITE_UV01

enum shader {
   NONE,
   VERT,
   TESC,
   POINTS_TESC,
   TRIANGLES_TESE,
   ISOLINES_TESE,
   POINTS_TESE,
   LINES_GEOM,
   POINTS_GEOM,
   FRAG,
   SHADERS,
};

/* All draws of a list have the same topology. */
struct draw {
   const char *name;
   enum agx_object_type type;
   enum shader tesc, tese, geom;
};

/* With triangles first, a compute pass could replace the render. */
static const struct draw geometry[] = {
   {"lines", LINES, .geom = LINES_GEOM},
   {"triangles after lines", TRIANGLES},
   {"points after triangles", POINTS, .geom = POINTS_GEOM},
   {"lines after points", LINES, .geom = LINES_GEOM},
   {"points after lines", POINTS, .geom = POINTS_GEOM},
   {"triangles after points", TRIANGLES},
   {"lines after triangles", LINES, .geom = LINES_GEOM},
};

static const struct draw tessellation[] = {
   {"points by the control shader", POINTS, POINTS_TESC, TRIANGLES_TESE},
   {"triangles after them", TRIANGLES, TESC, TRIANGLES_TESE},
   {"points by the control shader again", POINTS, POINTS_TESC, TRIANGLES_TESE},
   {"triangles after them again", TRIANGLES, TESC, TRIANGLES_TESE},
   {"isolines", LINES, TESC, ISOLINES_TESE},
   {"triangles after isolines", TRIANGLES, TESC, TRIANGLES_TESE},
   {"points after triangles", POINTS, TESC, POINTS_TESE},
   {"isolines after points", LINES, TESC, ISOLINES_TESE},
   {"points after isolines", POINTS, TESC, POINTS_TESE},
   {"triangles after points", TRIANGLES, TESC, TRIANGLES_TESE},
   {"lines by a geometry shader", LINES, TESC, TRIANGLES_TESE, LINES_GEOM},
   {"triangles after lines", TRIANGLES, TESC, TRIANGLES_TESE},
   {"isolines after triangles", LINES, TESC, ISOLINES_TESE},
};

static void
check_width(const struct AGX_FRAGMENT_FACE *face, const char *side,
            const char *list, VkPolygonMode mode, const struct draw *d)
{
   const bool corners = d->type == TRIANGLES && mode == VK_POLYGON_MODE_POINT;
   const unsigned expected = agx_pack_line_width(corners ? 1 : LINE_WIDTH);

   /* Nothing reads the width of points and filled triangles. */
   if ((!corners && d->type != LINES) || face->line_width == expected)
      return;
   printf("FAIL %s, %s, %s: width %g, expected %g\n", list, d->name, side,
          (face->line_width + 1) / 16.0, (expected + 1) / 16.0);
   failed = true;
}

static void
check_draw(const struct ppp_records *r, const char *list, VkPolygonMode mode,
           const struct draw *d)
{
   check_width(&r->front_face, "front", list, mode, d);
   check_width(&r->back_face, "back", list, mode, d);

   /* The driver turns the depth bias off for what is not a triangle. */
   const bool no_merge = d->type != TRIANGLES;
   const bool bias = d->type == TRIANGLES;

   if (r->front_face_2.object_type == d->type &&
       r->back_face_2.object_type == d->type &&
       r->control.disable_tri_merging == no_merge &&
       r->control.depth_bias_enable == bias)
      return;
   printf("FAIL %s, %s: type %u and %u, no merging %u, depth bias %u, "
          "expected %u and %u, %u, %u\n",
          list, d->name, r->front_face_2.object_type,
          r->back_face_2.object_type, r->control.disable_tri_merging,
          r->control.depth_bias_enable, d->type, d->type, no_merge, bias);
   failed = true;
}

static void
set_state(VkCommandBuffer cb, VkPrimitiveTopology topology, VkPolygonMode mode)
{
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkSampleMask sample_mask = 1;
   const VkBool32 blend = VK_FALSE;
   const VkColorComponentFlags mask = 0xf;
   PROC(CmdSetViewportWithCount)(cb, 1, &viewport);
   PROC(CmdSetScissorWithCount)(cb, 1, &scissor);
   PROC(CmdSetVertexInputEXT)(cb, 0, NULL, 0, NULL);
   PROC(CmdSetPrimitiveTopology)(cb, topology);
   PROC(CmdSetPatchControlPointsEXT)(cb, 3);
   PROC(CmdSetTessellationDomainOriginEXT)(
      cb, VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT);
   PROC(CmdSetPrimitiveRestartEnable)(cb, VK_FALSE);
   PROC(CmdSetRasterizerDiscardEnable)(cb, VK_FALSE);
   PROC(CmdSetPolygonModeEXT)(cb, mode);
   PROC(CmdSetCullMode)(cb, VK_CULL_MODE_NONE);
   PROC(CmdSetFrontFace)(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
   PROC(CmdSetLineWidth)(cb, LINE_WIDTH);
   PROC(CmdSetDepthBiasEnable)(cb, VK_TRUE);
   PROC(CmdSetDepthBias)(cb, 1, 0, 0);
   PROC(CmdSetRasterizationSamplesEXT)(cb, VK_SAMPLE_COUNT_1_BIT);
   PROC(CmdSetSampleMaskEXT)(cb, VK_SAMPLE_COUNT_1_BIT, &sample_mask);
   PROC(CmdSetAlphaToCoverageEnableEXT)(cb, VK_FALSE);
   PROC(CmdSetDepthTestEnable)(cb, VK_FALSE);
   PROC(CmdSetDepthWriteEnable)(cb, VK_FALSE);
   PROC(CmdSetDepthBoundsTestEnable)(cb, VK_FALSE);
   PROC(CmdSetStencilTestEnable)(cb, VK_FALSE);
   PROC(CmdSetColorBlendEnableEXT)(cb, 0, 1, &blend);
   PROC(CmdSetColorWriteMaskEXT)(cb, 0, 1, &mask);
}

/* All draws of a list in one render */
static void
check(VkCommandPool pool, VkImageView view, const VkShaderEXT *shaders,
      const char *list, VkPrimitiveTopology topology, VkPolygonMode mode,
      const struct draw *draws, unsigned count)
{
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
   set_state(cb, topology, mode);

   /* Only the stages in between change. With another fragment shader, most
    * records go out anyway. */
   const VkShaderStageFlagBits ends[] = {VK_SHADER_STAGE_VERTEX_BIT,
                                         VK_SHADER_STAGE_FRAGMENT_BIT};
   const VkShaderEXT end_shaders[] = {shaders[VERT], shaders[FRAG]};
   PROC(CmdBindShadersEXT)(cb, ARRAY_SIZE(ends), ends, end_shaders);

   struct hk_cs *cs = NULL;
   struct ppp_records records = {0};
   for (unsigned i = 0; i < count; ++i) {
      const VkShaderStageFlagBits stages[] = {
         VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
         VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
         VK_SHADER_STAGE_GEOMETRY_BIT,
      };
      const VkShaderEXT between[] = {
         shaders[draws[i].tesc],
         shaders[draws[i].tese],
         shaders[draws[i].geom],
      };
      PROC(CmdBindShadersEXT)(cb, ARRAY_SIZE(stages), stages, between);
      const uint8_t *begin = cs ? cs->current : NULL;
      PROC(CmdDraw)(cb, 6, 1, 0, 0);
      CHECK(cmd->current_cs.gfx && (!cs || cmd->current_cs.gfx == cs));
      cs = cmd->current_cs.gfx;
      ppp_records_read(cmd, begin ? begin : cs->start, cs->current, &records);
      check_draw(&records, list, mode, &draws[i]);
   }
   PROC(CmdEndRendering)(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   printf("%s: %u draws\n", list, count);
}

/* Shader objects that are not linked, so each can change alone */
static VkShaderEXT
create_shader(VkShaderStageFlagBits stage, VkShaderStageFlags next,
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
   CHECK(PROC(CreateShadersEXT)(device, 1, &info, NULL, &shader) == VK_SUCCESS);
   return shader;
}

/* The control shader can ask for points as well, but GLSL has no word for it. */
static VkShaderEXT
create_points_tesc(void)
{
   const unsigned words = ARRAY_SIZE(tesc_spv);
   uint32_t code[ARRAY_SIZE(tesc_spv) + 3];
   unsigned at = 5;
   while (at < words && (tesc_spv[at] & 0xffff) != SpvOpExecutionMode)
      at += tesc_spv[at] >> 16;
   CHECK(at < words);
   memcpy(code, tesc_spv, at * 4);
   code[at] = (3 << 16) | SpvOpExecutionMode;
   code[at + 1] = tesc_spv[at + 1];
   code[at + 2] = SpvExecutionModePointMode;
   memcpy(&code[at + 3], &tesc_spv[at], (words - at) * 4);
   return create_shader(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, code,
                        sizeof(code));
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

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceShaderObjectFeaturesEXT object = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .shaderObject = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &object,
      .dynamicRendering = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
      .features =
         {
            .geometryShader = VK_TRUE,
            .tessellationShader = VK_TRUE,
            .fillModeNonSolid = VK_TRUE,
            .wideLines = VK_TRUE,
            .shaderTessellationAndGeometryPointSize = VK_TRUE,
         },
   };
   const char *extensions[] = {VK_EXT_SHADER_OBJECT_EXTENSION_NAME};
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
   };
   /* Fails if the driver does not offer one of the features. */
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);

   const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = FORMAT,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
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
   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   const VkShaderStageFlags tesc = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
   const VkShaderStageFlags tese = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
   const VkShaderStageFlags geom = VK_SHADER_STAGE_GEOMETRY_BIT;
   const VkShaderStageFlags frag = VK_SHADER_STAGE_FRAGMENT_BIT;
#define SHADER(stage, next, name)                                              \
   create_shader(VK_SHADER_STAGE_##stage##_BIT, next, name##_spv,              \
                 sizeof(name##_spv))
   const VkShaderEXT shaders[SHADERS] = {
      [VERT] = SHADER(VERTEX, tesc | geom | frag, vert),
      [TESC] = SHADER(TESSELLATION_CONTROL, tese, tesc),
      [POINTS_TESC] = create_points_tesc(),
      [TRIANGLES_TESE] =
         SHADER(TESSELLATION_EVALUATION, geom | frag, triangles_tese),
      [ISOLINES_TESE] =
         SHADER(TESSELLATION_EVALUATION, geom | frag, isolines_tese),
      [POINTS_TESE] =
         SHADER(TESSELLATION_EVALUATION, geom | frag, points_tese),
      [LINES_GEOM] = SHADER(GEOMETRY, frag, lines_geom),
      [POINTS_GEOM] = SHADER(GEOMETRY, frag, points_geom),
      [FRAG] = SHADER(FRAGMENT, 0, frag),
   };

   printf("%s\n", agx_chip_name(hk_device_from_handle(device)->dev.chip));
   check(pool, view, shaders, "geometry shader",
         VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_FILL, geometry,
         ARRAY_SIZE(geometry));
   check(pool, view, shaders, "geometry shader, corners",
         VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_POINT, geometry,
         ARRAY_SIZE(geometry));
   check(pool, view, shaders, "tessellation", VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
         VK_POLYGON_MODE_FILL, tessellation, ARRAY_SIZE(tessellation));
   check(pool, view, shaders, "tessellation, corners",
         VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, VK_POLYGON_MODE_POINT, tessellation,
         ARRAY_SIZE(tessellation));

   for (unsigned i = 0; i < SHADERS; ++i)
      PROC(DestroyShaderEXT)(device, shaders[i], NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyImageView)(device, view, NULL);
   PROC(DestroyImage)(device, image, NULL);
   PROC(FreeMemory)(device, memory, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
