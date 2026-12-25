/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Ray queries in vertex shaders, in two of the ways in which M3, M4 and A18 Pro
 * run them: in the vertex program of a render, and in a compute kernel ahead of
 * a tessellation or geometry shader. The driver adds a geometry shader of its
 * own for transform feedback and for conservative rasterization, and folds one
 * that only copies its triangle into the vertex shader. A pass on another Apple
 * GPU says nothing about these three.
 *
 * An indirect draw gives the kernel its size from a buffer. The cases with a
 * kernel run with several of them: "enum draw".
 *
 * One case has a ray query in the geometry shader. It draws two vertices, which
 * make no triangle, and then three.
 *
 * The target has sixteen columns, and most draws cover all of it. The one
 * triangle of the scene is above the left eight. Each vertex traces a ray. In
 * the second round it also samples a texture that has another number for each
 * column. The result is that number, or 1 without a texture, multiplied by 1/32
 * for a miss. Instance N is in row N and adds 32 * N:
 * - The first vertex of each triangle gives the pixels their value.
 * - Another vertex with a wrong result makes its triangle disappear.
 * - Transform feedback captures the results of all vertices.
 *
 * All shaders are shader objects. A vertex shader can then name a geometry
 * shader as a next stage and still be drawn without one.
 *
 * With --only=TEXT only the cases run that have TEXT in their name. A lost
 * device ends the program, so the cases behind it need a run of their own. A
 * "FAIL line" without a case in front of it may come from the case above it.
 *
 * The no-op DRM shim runs nothing, so --shim stops after vkEndCommandBuffer. No
 * ray is traced then, and the shaders get an address with nothing behind it.
 *
 * Usage: hk-vulkan-vertex-ray-query [--shim] [--only=TEXT]
 * Prints the GPU and the driver build, what the driver supports, a line for
 * each case, then "pass" or "FAIL".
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

#include "hk_vulkan_vertex_ray_query_vert.spv.h"
#include "hk_vulkan_vertex_ray_query_vert_query.spv.h"
#include "hk_vulkan_vertex_ray_query_vert_texture.spv.h"
#include "hk_vulkan_vertex_ray_query_vert_capture.spv.h"
#include "hk_vulkan_vertex_ray_query_vert_texture_capture.spv.h"
#include "hk_vulkan_vertex_ray_query_tesc.spv.h"
#include "hk_vulkan_vertex_ray_query_tese.spv.h"
#include "hk_vulkan_vertex_ray_query_geom_folded.spv.h"
#include "hk_vulkan_vertex_ray_query_geom_kept.spv.h"
#include "hk_vulkan_vertex_ray_query_geom_query.spv.h"
#include "hk_vulkan_vertex_ray_query_frag.spv.h"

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
#define COLUMNS       16u
#define VERTICES      (COLUMNS * 6u)
#define CAPTURED      (4u * VERTICES) /* More than any draw has. */
#define INDICES       128u
#define MISS          0.03125f /* As in the shader. */
#define CLEAR         -1.0f
#define STALE         -2.0f /* What the target holds before a draw. */
#define TIMEOUT_NS    UINT64_C(20000000000)

struct shader {
   const uint32_t *code;
   size_t size;
};
#define SHADER(name) {name, sizeof(name)}

/* All but the first are indirect. */
enum draw {
   DRAW_DIRECT,
   DRAW_INDIRECT,
   DRAW_INSTANCES, /* A first vertex and a first instance above 0. */
   DRAW_INDEXED,   /* A first index and a vertex offset above 0. */
   DRAW_RESTART,   /* The same, and each triangle is a strip of its own. */
   DRAW_COUNT,     /* Three records, but the buffer says 2. */
   DRAW_EMPTY,     /* No vertices. */
   DRAW_KINDS,
};
#define BIT(draw)    (1u << (draw))
#define ALL_INDIRECT (BIT(DRAW_KINDS) - 1 - BIT(DRAW_DIRECT))

/* The columns and the rows that a draw covers. The rest stays clear. */
static const struct {
   const char *name; /* Behind the name of the case. */
   uint32_t first_column, columns, first_row, rows;
} draws[DRAW_KINDS] = {
   [DRAW_DIRECT] = {"", 0, COLUMNS, 0, 1},
   [DRAW_INDIRECT] = {", indirect", 0, COLUMNS, 0, 1},
   [DRAW_INSTANCES] = {", indirect with instances", 1, 15, 1, 3},
   [DRAW_INDEXED] = {", indirect with indices", 5, 11, 0, 1},
   [DRAW_RESTART] = {", indirect with primitive restart", 5, 11, 0, 1},
   [DRAW_COUNT] = {", indirect with a count buffer", 0, 14, 0, 1},
   [DRAW_EMPTY] = {", indirect without vertices", 0, 0, 0, 1},
};

/* The buffer for the indirect draws. The kernels have workgroups of 64
 * vertices. Each draw needs more than one and does not fill the last, except
 * for the short records of the count buffer. */
static const struct args {
   VkDrawIndirectCommand all, instances, count[3], empty;
   VkDrawIndexedIndirectCommand indexed, restart;
   uint32_t draw_count;
} args = {
   .all = {VERTICES, 1, 0, 0},
   .instances = {15 * 6, 3, 6, 1},
   .count = {{11 * 6, 1, 0, 0}, {3 * 6, 1, 11 * 6, 0}, {2 * 6, 1, 14 * 6, 0}},
   .empty = {0, 1, 0, 0},
   /* 18 and 12 make the first vertex of column 5. With restart each triangle
    * has four indices, so that the first of index 18 is at 24. */
   .indexed = {11 * 6, 1, 18, 12, 0},
   .restart = {11 * 8, 1, 24, 12, 0},
   .draw_count = 2,
};

/* The cases after which a faulty driver may lose the device come last. */
static const struct {
   const char *name;
   struct shader vert, vert_texture, tesc, tese, geom;
   VkShaderStageFlags next; /* The next stages that the vertex shader names. */
   uint32_t indirect[2];    /* Draws, without and with a texture. */
   bool conservative;       /* Overestimate the triangles. */
   bool capture;            /* Draw with transform feedback. */
   bool empty;              /* Two vertices, then three: one triangle. */
} cases[] = {
   {
      .name = "plain",
      .vert = SHADER(vert_query_spv),
      .vert_texture = SHADER(vert_texture_spv),
      .next = VK_SHADER_STAGE_FRAGMENT_BIT,
   },
   {
      .name = "geometry shader named but not drawn",
      .vert = SHADER(vert_query_spv),
      .vert_texture = SHADER(vert_texture_spv),
      .next = VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
   },
   {
      .name = "geometry shader folded away",
      .vert = SHADER(vert_query_spv),
      .vert_texture = SHADER(vert_texture_spv),
      .geom = SHADER(geom_folded_spv),
      .next = VK_SHADER_STAGE_GEOMETRY_BIT,
   },
   {
      .name = "query in the geometry shader, 2 vertices, then 3",
      .vert = SHADER(vert_spv),
      .geom = SHADER(geom_query_spv),
      .next = VK_SHADER_STAGE_GEOMETRY_BIT,
      .empty = true,
   },
   /* hk-vulkan-geometry-ray-query has indirect draws of the cases from here on
    * without a texture, except for transform feedback. */
   {
      .name = "geometry shader",
      .vert = SHADER(vert_query_spv),
      .vert_texture = SHADER(vert_texture_spv),
      .geom = SHADER(geom_kept_spv),
      .next = VK_SHADER_STAGE_GEOMETRY_BIT,
      .indirect = {0, ALL_INDIRECT},
   },
   {
      .name = "transform feedback",
      .vert = SHADER(vert_capture_spv),
      .vert_texture = SHADER(vert_texture_capture_spv),
      .next = VK_SHADER_STAGE_FRAGMENT_BIT,
      .indirect = {BIT(DRAW_INDIRECT), ALL_INDIRECT},
      .capture = true,
   },
   {
      /* Restart with patches would need a feature of its own. */
      .name = "tessellation",
      .vert_texture = SHADER(vert_texture_spv),
      .tesc = SHADER(tesc_spv),
      .tese = SHADER(tese_spv),
      .next = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      .indirect = {0, ALL_INDIRECT & ~BIT(DRAW_RESTART)},
   },
   {
      .name = "conservative rasterization",
      .vert_texture = SHADER(vert_texture_spv),
      .next = VK_SHADER_STAGE_FRAGMENT_BIT,
      .indirect = {0, ALL_INDIRECT},
      .conservative = true,
   },
};

struct buffer {
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkDeviceAddress address;
   void *map;
};

static VkPhysicalDevice pdev;
static VkDevice dev;

static VkDeviceMemory
allocate(const VkMemoryRequirements *req, VkMemoryPropertyFlags flags,
         bool address)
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
   const VkMemoryAllocateFlagsInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev,
                          &(VkMemoryAllocateInfo){
                             .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .pNext = address ? &flags_info : NULL,
                             .allocationSize = req->size,
                             .memoryTypeIndex = type,
                          },
                          NULL, &memory));
   return memory;
}

/* A mapped, zeroed buffer. */
static struct buffer
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage)
{
   struct buffer b;
   CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = size,
         .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      },
      NULL, &b.buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, b.buffer, &req);
   b.memory = allocate(&req,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       true);
   CHECK(vkBindBufferMemory(dev, b.buffer, b.memory, 0));
   CHECK(vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map));
   memset(b.map, 0, size);
   b.address = vkGetBufferDeviceAddress(
      dev, &(VkBufferDeviceAddressInfo){
              .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
              .buffer = b.buffer,
           });
   return b;
}

static void
begin(VkCommandBuffer cmd)
{
   CHECK(vkResetCommandBuffer(cmd, 0));
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
           }));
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

#define GET(name) PFN_##name name##_ = (PFN_##name)vkGetDeviceProcAddr(dev, #name)

/* Record the build of a structure with one primitive; returns its address. */
static VkDeviceAddress
build_accel(VkCommandBuffer cmd, VkAccelerationStructureTypeKHR type,
            const VkAccelerationStructureGeometryKHR *geometry)
{
   GET(vkGetAccelerationStructureBuildSizesKHR);
   GET(vkCreateAccelerationStructureKHR);
   GET(vkGetAccelerationStructureDeviceAddressKHR);
   GET(vkCmdBuildAccelerationStructuresKHR);

   VkAccelerationStructureBuildGeometryInfoKHR build = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = geometry,
   };
   const uint32_t primitives = 1;
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   vkGetAccelerationStructureBuildSizesKHR_(
      dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &primitives,
      &sizes);
   const struct buffer storage =
      create_buffer(sizes.accelerationStructureSize,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   /* No device may need more than 256 bytes of scratch alignment. */
   const struct buffer scratch = create_buffer(
      sizes.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   CHECK(vkCreateAccelerationStructureKHR_(
      dev,
      &(VkAccelerationStructureCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
         .buffer = storage.buffer,
         .size = sizes.accelerationStructureSize,
         .type = type,
      },
      NULL, &build.dstAccelerationStructure));
   build.scratchData.deviceAddress =
      (scratch.address + 255) & ~(VkDeviceAddress)255;
   const VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = primitives,
   };
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;
   vkCmdBuildAccelerationStructuresKHR_(cmd, 1, &build, &ranges);
   memory_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

   return vkGetAccelerationStructureDeviceAddressKHR_(
      dev,
      &(VkAccelerationStructureDeviceAddressInfoKHR){
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
         .accelerationStructure = build.dstAccelerationStructure,
      });
}

/* One triangle at z = 1, over all of the target with x < 0. */
static VkDeviceAddress
build_scene(VkQueue queue, VkCommandBuffer cmd)
{
   static const float vertices[] = {0, -8, 1, 0, 8, 1, -16, 0, 1};
   const VkBufferUsageFlags input =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
   const struct buffer vertex_buffer = create_buffer(sizeof(vertices), input);
   memcpy(vertex_buffer.map, vertices, sizeof(vertices));
   const struct buffer instance_buffer =
      create_buffer(sizeof(VkAccelerationStructureInstanceKHR), input);

   begin(cmd);
   const VkDeviceAddress blas = build_accel(
      cmd, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      &(VkAccelerationStructureGeometryKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles =
            {
               .sType =
                  VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
               .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
               .vertexData.deviceAddress = vertex_buffer.address,
               .vertexStride = 3 * sizeof(float),
               .maxVertex = 2,
               .indexType = VK_INDEX_TYPE_NONE_KHR,
            },
      });
   const VkAccelerationStructureInstanceKHR instance = {
      .transform.matrix = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}},
      .mask = 0xff,
      .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
      .accelerationStructureReference = blas,
   };
   memcpy(instance_buffer.map, &instance, sizeof(instance));
   const VkDeviceAddress tlas = build_accel(
      cmd, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      &(VkAccelerationStructureGeometryKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
         .geometry.instances =
            {
               .sType =
                  VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
               .data.deviceAddress = instance_buffer.address,
            },
      });
   CHECK(vkEndCommandBuffer(cmd));
   submit(queue, cmd);
   return tlas;
}

static const VkShaderStageFlagBits stages[] = {
   VK_SHADER_STAGE_VERTEX_BIT,
   VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
   VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
   VK_SHADER_STAGE_GEOMETRY_BIT,
   VK_SHADER_STAGE_FRAGMENT_BIT,
};

static void
create_shaders(unsigned c, bool texture, VkDescriptorSetLayout set_layout,
               const VkPushConstantRange *push,
               VkShaderEXT shaders[ARRAY_SIZE(stages)])
{
   GET(vkCreateShadersEXT);
   const struct shader code[ARRAY_SIZE(stages)] = {
      texture ? cases[c].vert_texture : cases[c].vert,
      cases[c].tesc,
      cases[c].tese,
      cases[c].geom,
      SHADER(frag_spv),
   };
   const VkShaderStageFlags next[ARRAY_SIZE(stages)] = {
      cases[c].next,
      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT,
      VK_SHADER_STAGE_FRAGMENT_BIT,
      0,
   };
   VkShaderCreateInfoEXT infos[ARRAY_SIZE(stages)];
   VkShaderEXT created[ARRAY_SIZE(stages)];
   uint32_t count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
      if (!code[i].code)
         continue;
      infos[count++] = (VkShaderCreateInfoEXT){
         .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
         /* The driver folds only a geometry shader linked to the others. */
         .flags = cases[c].geom.code ? VK_SHADER_CREATE_LINK_STAGE_BIT_EXT : 0,
         .stage = stages[i],
         .nextStage = next[i],
         .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
         .codeSize = code[i].size,
         .pCode = code[i].code,
         .pName = "main",
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = push,
      };
   }
   CHECK(vkCreateShadersEXT_(dev, count, infos, NULL, created));
   count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      shaders[i] = code[i].code ? created[count++] : VK_NULL_HANDLE;
}

/* All state that a draw with shader objects needs. */
static void
set_state(VkCommandBuffer cmd, unsigned c, enum draw draw)
{
   GET(vkCmdSetVertexInputEXT);
   GET(vkCmdSetPolygonModeEXT);
   GET(vkCmdSetRasterizationSamplesEXT);
   GET(vkCmdSetSampleMaskEXT);
   GET(vkCmdSetAlphaToCoverageEnableEXT);
   GET(vkCmdSetColorBlendEnableEXT);
   GET(vkCmdSetColorWriteMaskEXT);
   GET(vkCmdSetPatchControlPointsEXT);
   GET(vkCmdSetTessellationDomainOriginEXT);
   GET(vkCmdSetConservativeRasterizationModeEXT);
   GET(vkCmdSetExtraPrimitiveOverestimationSizeEXT);

   vkCmdSetViewportWithCount(cmd, 1, &(VkViewport){0, 0, SIZE, SIZE, 0, 1});
   vkCmdSetScissorWithCount(cmd, 1, &(VkRect2D){{0, 0}, {SIZE, SIZE}});
   vkCmdSetVertexInputEXT_(cmd, 0, NULL, 0, NULL);
   vkCmdSetPrimitiveTopology(
      cmd, cases[c].tesc.code     ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
           : draw == DRAW_RESTART ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                                  : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   vkCmdSetPrimitiveRestartEnable(cmd, draw == DRAW_RESTART);
   vkCmdSetPatchControlPointsEXT_(cmd, 3);
   vkCmdSetTessellationDomainOriginEXT_(
      cmd, VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT);
   vkCmdSetRasterizerDiscardEnable(cmd, VK_FALSE);
   vkCmdSetPolygonModeEXT_(cmd, VK_POLYGON_MODE_FILL);
   vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
   vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
   vkCmdSetConservativeRasterizationModeEXT_(
      cmd, cases[c].conservative
              ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
              : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT);
   vkCmdSetExtraPrimitiveOverestimationSizeEXT_(cmd, 0);
   vkCmdSetRasterizationSamplesEXT_(cmd, VK_SAMPLE_COUNT_1_BIT);
   vkCmdSetSampleMaskEXT_(cmd, VK_SAMPLE_COUNT_1_BIT, &(VkSampleMask){~0u});
   vkCmdSetAlphaToCoverageEnableEXT_(cmd, VK_FALSE);
   vkCmdSetDepthTestEnable(cmd, VK_FALSE);
   vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
   vkCmdSetDepthBiasEnable(cmd, VK_FALSE);
   vkCmdSetStencilTestEnable(cmd, VK_FALSE);
   vkCmdSetColorBlendEnableEXT_(cmd, 0, 1, &(VkBool32){VK_FALSE});
   vkCmdSetColorWriteMaskEXT_(
      cmd, 0, 1, &(VkColorComponentFlags){VK_COLOR_COMPONENT_R_BIT});
}

/* A list, then the same triangles as strips with a restart after each. */
static struct buffer
create_indices(void)
{
   const struct buffer b = create_buffer(2 * INDICES * sizeof(uint32_t),
                                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
   uint32_t *indices = b.map;
   for (uint32_t i = 0; i < INDICES; ++i) {
      indices[i] = i;
      indices[INDICES + i] = i % 4 == 3 ? UINT32_MAX : i / 4 * 3 + i % 4;
   }
   return b;
}

static void
record_draw(VkCommandBuffer cmd, enum draw draw, VkBuffer buffer,
            VkBuffer indices)
{
   switch (draw) {
   case DRAW_DIRECT:
      vkCmdDraw(cmd, VERTICES, 1, 0, 0);
      break;
   case DRAW_INDIRECT:
      vkCmdDrawIndirect(cmd, buffer, offsetof(struct args, all), 1, 0);
      break;
   case DRAW_INSTANCES:
      vkCmdDrawIndirect(cmd, buffer, offsetof(struct args, instances), 1, 0);
      break;
   case DRAW_INDEXED:
      vkCmdBindIndexBuffer(cmd, indices, 0, VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexedIndirect(cmd, buffer, offsetof(struct args, indexed), 1,
                               0);
      break;
   case DRAW_RESTART:
      vkCmdBindIndexBuffer(cmd, indices, INDICES * sizeof(uint32_t),
                           VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexedIndirect(cmd, buffer, offsetof(struct args, restart), 1,
                               0);
      break;
   case DRAW_COUNT:
      vkCmdDrawIndirectCount(cmd, buffer, offsetof(struct args, count), buffer,
                             offsetof(struct args, draw_count),
                             ARRAY_SIZE(args.count), sizeof(args.count[0]));
      break;
   case DRAW_EMPTY:
      vkCmdDrawIndirect(cmd, buffer, offsetof(struct args, empty), 1, 0);
      break;
   case DRAW_KINDS:
      break;
   }
}

static void
record_case(VkCommandBuffer cmd, unsigned c, enum draw draw, VkBuffer buffer,
            VkBuffer indices, VkBuffer captured)
{
   if (cases[c].empty) {
      /* If the first draw drew anything, it would be in the second column. */
      vkCmdDraw(cmd, 2, 1, 6, 0);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      return;
   }
   if (!cases[c].capture) {
      record_draw(cmd, draw, buffer, indices);
      return;
   }
   GET(vkCmdBindTransformFeedbackBuffersEXT);
   GET(vkCmdBeginTransformFeedbackEXT);
   GET(vkCmdEndTransformFeedbackEXT);
   vkCmdBindTransformFeedbackBuffersEXT_(cmd, 0, 1, &captured,
                                         &(VkDeviceSize){0},
                                         &(VkDeviceSize){VK_WHOLE_SIZE});
   vkCmdBeginTransformFeedbackEXT_(cmd, 0, 0, NULL, NULL);
   record_draw(cmd, draw, buffer, indices);
   vkCmdEndTransformFeedbackEXT_(cmd, 0, 0, NULL, NULL);
}

/* An image of one level with memory of its own, and a view of it. */
static VkImage
create_image(uint32_t width, uint32_t height, VkImageUsageFlags usage,
             VkImageView *view)
{
   VkImage image;
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = VK_FORMAT_R32_SFLOAT,
                          .extent = {width, height, 1},
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .usage = usage,
                       },
                       NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   CHECK(vkBindImageMemory(dev, image, allocate(&req, 0, false), 0));
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R32_SFLOAT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      NULL, view));
   return image;
}

/* A texel for each column, with the numbers from 1 on. */
static void
fill_texture(VkQueue queue, VkCommandBuffer cmd, VkImage image)
{
   const struct buffer texels =
      create_buffer(COLUMNS * sizeof(float), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
   for (uint32_t i = 0; i < COLUMNS; ++i)
      ((float *)texels.map)[i] = i + 1;

   begin(cmd);
   vkCmdPipelineBarrier2(
      cmd,
      &(VkDependencyInfo){
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers =
            &(VkImageMemoryBarrier2){
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
               .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
               .image = image,
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            },
      });
   vkCmdCopyBufferToImage(
      cmd, texels.buffer, image, VK_IMAGE_LAYOUT_GENERAL, 1,
      &(VkBufferImageCopy){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {COLUMNS, 1, 1},
      });
   memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
   CHECK(vkEndCommandBuffer(cmd));
   submit(queue, cmd);
}

static VkDescriptorSet
create_descriptor_set(VkDescriptorSetLayout layout, VkImageView view)
{
   VkSampler sampler;
   CHECK(vkCreateSampler(
      dev,
      &(VkSamplerCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = VK_FILTER_NEAREST,
         .minFilter = VK_FILTER_NEAREST,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      },
      NULL, &sampler));
   VkDescriptorPool pool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes =
            &(VkDescriptorPoolSize){
               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
      },
      NULL, &pool));
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &layout,
      },
      &set));
   vkUpdateDescriptorSets(
      dev, 1,
      &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo =
            &(VkDescriptorImageInfo){sampler, view, VK_IMAGE_LAYOUT_GENERAL},
      },
      0, NULL);
   return set;
}

/* Without this a render that gets lost would leave the picture of the draw
 * before, which can be the same. It has a submission of its own, so that the
 * driver cannot drop it in favor of the clear of the render. */
static void
make_stale(VkQueue queue, VkCommandBuffer cmd, VkImage image)
{
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                          1};
   begin(cmd);
   vkCmdPipelineBarrier2(
      cmd, &(VkDependencyInfo){
              .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
              .imageMemoryBarrierCount = 1,
              .pImageMemoryBarriers =
                 &(VkImageMemoryBarrier2){
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
                    .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .image = image,
                    .subresourceRange = range,
                 },
           });
   vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL,
                        &(VkClearColorValue){.float32 = {STALE}}, 1, &range);
   CHECK(vkEndCommandBuffer(cmd));
   submit(queue, cmd);
}

static uint32_t
row_count(enum draw draw)
{
   return draws[draw].first_row + draws[draw].rows;
}

/* The number of the column, plus COLUMNS for each row above. */
static uint32_t
cell(enum draw draw, uint32_t x, uint32_t y)
{
   return y * row_count(draw) / SIZE * COLUMNS + x * COLUMNS / SIZE;
}

/* The result of every vertex in a cell: value in the shader. */
static float
cell_value(bool texture, uint32_t at)
{
   const uint32_t column = at % COLUMNS;
   return (column < COLUMNS / 2 ? 1.0f : MISS) * (texture ? column + 1 : 1) +
          at / COLUMNS * 32;
}

static float
expected(unsigned c, bool texture, enum draw draw, uint32_t x, uint32_t y)
{
   /* The first triangle of the first column is its upper left half. No pixel
    * has its middle on the diagonal. */
   if (cases[c].empty)
      return COLUMNS * (2 * x + 1) + 2 * y + 1 < 2 * SIZE ? 1.0f : CLEAR;
   const uint32_t at = cell(draw, x, y);
   const uint32_t column = at % COLUMNS;
   if (at / COLUMNS < draws[draw].first_row ||
       column < draws[draw].first_column ||
       column >= draws[draw].first_column + draws[draw].columns)
      return CLEAR;
   return cell_value(texture, at);
}

/* An overestimated cell may cover the pixels around it. That shows where
 * nothing else is, or where the cell comes after the one it covers. */
static bool
ambiguous(unsigned c, bool texture, enum draw draw, uint32_t x, uint32_t y)
{
   if (!cases[c].conservative)
      return false;
   const bool clear = expected(c, texture, draw, x, y) == CLEAR;
   for (unsigned i = 0; i < 4; ++i) {
      const uint32_t near_x = i & 1 ? x + 1 : x - 1;
      const uint32_t near_y = i & 2 ? y + 1 : y - 1;
      if (near_x < SIZE && near_y < SIZE &&
          expected(c, texture, draw, near_x, near_y) != CLEAR &&
          (clear || cell(draw, near_x, near_y) > cell(draw, x, y)))
         return true;
   }
   return false;
}

/* The instances are captured one after the other. Behind the last vertex the
 * buffer keeps its zeros. */
static float
expected_vertex(bool texture, enum draw draw, uint32_t vertex)
{
   const uint32_t row_size = draws[draw].columns * 6;
   if (vertex >= draws[draw].rows * row_size)
      return 0;
   const uint32_t row = draws[draw].first_row + vertex / row_size;
   const uint32_t column = draws[draw].first_column + vertex % row_size / 6;
   return cell_value(texture, row * COLUMNS + column);
}

/* Print the result of a case. */
static bool
check_results(const float *pixels, const float *captured, unsigned c,
              bool texture, enum draw draw)
{
   uint32_t stale = 0, coverage = 0, value = 0, first = 0;
   for (uint32_t i = 0; i < SIZE * SIZE; ++i) {
      const uint32_t x = i % SIZE, y = i / SIZE;
      const float want = expected(c, texture, draw, x, y);
      if (pixels[i] == want || ambiguous(c, texture, draw, x, y))
         continue;
      if (!stale && !coverage && !value)
         first = i;
      if (pixels[i] == STALE)
         ++stale;
      else if ((pixels[i] == CLEAR) != (want == CLEAR))
         ++coverage;
      else
         ++value;
   }
   uint32_t vertices = 0, first_vertex = 0;
   for (uint32_t i = 0; cases[c].capture && i < CAPTURED; ++i) {
      if (captured[i] == expected_vertex(texture, draw, i))
         continue;
      if (!vertices)
         first_vertex = i;
      ++vertices;
   }
   if (!stale && !coverage && !value && !vertices) {
      printf("ok\n");
      return true;
   }
   printf("FAIL");
   if (stale)
      printf(", %u pixels not even cleared (the render is lost)", stale);
   if (coverage)
      printf(", %u pixels missing or drawn wrongly", coverage);
   if (value)
      printf(", %u with a wrong value", value);
   if (stale || coverage || value)
      printf(", pixel %u,%u is %g and not %g", first % SIZE, first / SIZE,
             pixels[first],
             expected(c, texture, draw, first % SIZE, first / SIZE));
   if (vertices)
      printf(", %u wrong vertices captured, vertex %u is %g and not %g",
             vertices, first_vertex, captured[first_vertex],
             expected_vertex(texture, draw, first_vertex));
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
   VkPhysicalDeviceShaderObjectFeaturesEXT objects = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .pNext = &feedback,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &objects,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &ray_query,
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
   printf("%s, %s\n", props.properties.deviceName, driver.driverInfo);
   printf("ray query %u, tessellation %u, geometry %u, shader objects %u, "
          "transform feedback %u\n",
          ray_query.rayQuery, features.features.tessellationShader,
          features.features.geometryShader, objects.shaderObject,
          feedback.transformFeedback);
   return ray_query.rayQuery && features.features.tessellationShader &&
          features.features.geometryShader && objects.shaderObject &&
          feedback.transformFeedback;
}

int
main(int argc, char **argv)
{
   bool shim = false;
   const char *only = "";
   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--shim")) {
         shim = true;
      } else if (!strncmp(argv[i], "--only=", 7) && argv[i][7]) {
         only = argv[i] + 7;
      } else {
         printf("cannot use \"%s\"\n"
                "Usage: hk-vulkan-vertex-ray-query [--shim] [--only=TEXT]\n",
                argv[i]);
         return 1;
      }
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
   VkPhysicalDeviceShaderObjectFeaturesEXT objects = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .pNext = &feedback,
      .shaderObject = VK_TRUE,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &objects,
      .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR accel = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &ray_query,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &accel,
      .drawIndirectCount = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan13Features vk13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &vk12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   static const char *const extensions[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_EXT_SHADER_OBJECT_EXTENSION_NAME,
      VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
      VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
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
   GET(vkCmdBindShadersEXT);
   GET(vkDestroyShaderEXT);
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
         .commandBufferCount = 1,
      },
      &cmd));

   VkImageView view, texture_view;
   const VkImage image = create_image(
      SIZE, SIZE,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      &view);
   const VkImage texture_image = create_image(
      COLUMNS, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      &texture_view);
   const struct buffer pixels = create_buffer(
      SIZE * SIZE * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
   const struct buffer captured =
      create_buffer(CAPTURED * sizeof(float),
                    VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT);
   const struct buffer indirect =
      create_buffer(sizeof(args), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
   memcpy(indirect.map, &args, sizeof(args));
   const struct buffer indices = create_indices();
   if (!shim)
      fill_texture(queue, cmd, texture_image);
   const VkDeviceAddress scene =
      shim ? UINT64_C(0x10000000) : build_scene(queue, cmd);

   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings =
            &(VkDescriptorSetLayoutBinding){
               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               .descriptorCount = 1,
               .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
            },
      },
      NULL, &set_layout));
   const VkDescriptorSet set = create_descriptor_set(set_layout, texture_view);
   const VkPushConstantRange push = {VK_SHADER_STAGE_ALL_GRAPHICS, 0,
                                     sizeof(scene) + sizeof(uint32_t)};
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &push,
      },
      NULL, &layout));

   unsigned run = 0, failed = 0;
   for (unsigned n = 0; n < 2 * ARRAY_SIZE(cases) * DRAW_KINDS; ++n) {
      const enum draw draw = n % DRAW_KINDS;
      const unsigned c = n / DRAW_KINDS % ARRAY_SIZE(cases);
      const bool texture = n >= ARRAY_SIZE(cases) * DRAW_KINDS;
      if (!(texture ? cases[c].vert_texture : cases[c].vert).code ||
          (draw != DRAW_DIRECT && !(cases[c].indirect[texture] & BIT(draw))))
         continue;
      char name[96];
      snprintf(name, sizeof(name), "%s, %s texture%s", cases[c].name,
               texture ? "with a" : "no", draws[draw].name);
      if (!strstr(name, only))
         continue;
      /* This may be the first to see a fault of the case before, so the name of
       * this case comes after it. */
      if (!shim)
         make_stale(queue, cmd, image);
      printf("%s: ", name);
      fflush(stdout);
      ++run;

      VkShaderEXT shaders[ARRAY_SIZE(stages)];
      create_shaders(c, texture, set_layout, &push, shaders);
      begin(cmd);
      VkImageMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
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
                       .clearValue.color.float32 = {CLEAR},
                    },
              });
      vkCmdBindShadersEXT_(cmd, ARRAY_SIZE(stages), stages, shaders);
      set_state(cmd, c, draw);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                              1, &set, 0, NULL);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0,
                         sizeof(scene), &scene);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                         sizeof(scene), sizeof(uint32_t),
                         &(uint32_t){row_count(draw)});
      record_case(cmd, c, draw, indirect.buffer, indices.buffer,
                  captured.buffer);
      vkCmdEndRendering(cmd);

      barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
      barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
      barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier2(cmd, &dependency);
      vkCmdCopyImageToBuffer(
         cmd, image, VK_IMAGE_LAYOUT_GENERAL, pixels.buffer, 1,
         &(VkBufferImageCopy){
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
         /* No pixel and no vertex should be 0. */
         memset(pixels.map, 0, SIZE * SIZE * sizeof(float));
         memset(captured.map, 0, CAPTURED * sizeof(float));
         submit(queue, cmd);
         ok = check_results(pixels.map, captured.map, c, texture, draw);
      }
      failed += !ok;
      for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
         vkDestroyShaderEXT_(dev, shaders[i], NULL);
   }

   if (!run)
      printf("no case has \"%s\" in its name\n", only);
   printf("%s\n", failed || !run ? "FAIL" : "pass");
   return failed || !run;
}
