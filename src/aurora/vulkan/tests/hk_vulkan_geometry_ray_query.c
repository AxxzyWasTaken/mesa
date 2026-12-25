/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Ray queries in tessellation and geometry shaders, with direct and indirect
 * draws (issue #3971), and in vertex shaders ahead of them (issue #3992). The
 * driver runs these stages as compute kernels. In an indirect draw, and in
 * every draw of a geometry shader behind tessellation or with primitive
 * restart, the size of such a kernel is known only on the GPU. The CTS has ray
 * queries in these stages with direct draws only.
 *
 * There are 32 columns over the whole target: a vertex kernel for all of them
 * has more than one workgroup of 64 threads. The one triangle of the scene is
 * above the left half. Each stage with a query traces a ray per vertex, patch
 * or triangle. The draw with a count buffer leaves out the last 8 columns: only
 * a record behind the count has them.
 *
 * For conservative rasterization the driver adds a geometry shader of its own,
 * and so runs a vertex shader without any stage behind it as a kernel too.
 *
 * A geometry shader runs twice, and each run traces its own rays:
 * - The geometry kernel writes the index buffer. It alone decides whether a
 *   triangle is drawn, if that depends on a ray: see EMIT in the shader.
 * - The replay is the vertex program of the draw that follows. It alone gives
 *   the pixels their value.
 * So a pixel that is missing or drawn wrongly is the kernel's fault, and one
 * with a wrong value the replay's. The vertex, control and evaluation shaders
 * run once, and the value shows their rays. A miss multiplies it by 1/256 in
 * the vertex shader, by 1/2 in the control shader, by 1/4 in the evaluation
 * shader and by 1/16 in the replay.
 *
 * With --arrays only the cases run that pick a ray query from an array with a
 * variable index (issue #3972). An array of 3 becomes selects, one of 17 goes
 * to scratch. The value is the sum of the results, each weighted by its index.
 * The geometry shader completes its triangle only if the sum is right. These
 * draws are direct ones, so that no other case has to work first.
 *
 * The no-op DRM shim runs nothing, so --shim stops after vkEndCommandBuffer. No
 * ray is traced then, and the shaders get an address with nothing behind it.
 *
 * Usage: hk-vulkan-geometry-ray-query [--shim] [--arrays]
 * Prints the name of the GPU, a line for each case, then "pass" or "FAIL".
 * Exit status 0 = pass, 1 = fail, 77 = no Apple GPU, or not supported on it (1
 * with --shim).
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_geometry_ray_query_vert.spv.h"
#include "hk_vulkan_geometry_ray_query_vert_query.spv.h"
#include "hk_vulkan_geometry_ray_query_tesc.spv.h"
#include "hk_vulkan_geometry_ray_query_tesc_query.spv.h"
#include "hk_vulkan_geometry_ray_query_tese.spv.h"
#include "hk_vulkan_geometry_ray_query_tese_query.spv.h"
#include "hk_vulkan_geometry_ray_query_tese_array3.spv.h"
#include "hk_vulkan_geometry_ray_query_tese_array17.spv.h"
#include "hk_vulkan_geometry_ray_query_geom.spv.h"
#include "hk_vulkan_geometry_ray_query_geom_query.spv.h"
#include "hk_vulkan_geometry_ray_query_geom_array3.spv.h"
#include "hk_vulkan_geometry_ray_query_geom_array17.spv.h"
#include "hk_vulkan_geometry_ray_query_frag.spv.h"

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
#define COLUMNS       32u
#define CLEAR         -1.0f
#define STALE         -2.0f /* What the target holds before a draw. */
#define TIMEOUT_NS    UINT64_C(20000000000)

struct shader {
   const uint32_t *code;
   size_t size;
};
#define SHADER(name) {name, sizeof(name)}

static const struct shader vert = SHADER(vert_spv);
static const struct shader frag = SHADER(frag_spv);

/* When a geometry shader completes its triangle: EMIT in the shader. */
enum emit {
   EMIT_ALWAYS,
   EMIT_ON_HIT, /* With an array: if the sum is right. */
   EMIT_ON_MISS,
};

static const struct {
   const char *name;
   struct shader vert; /* One without a query if not set. */
   struct shader tesc, tese, geom;
   enum emit emit;
   bool restart;        /* Indexed strips, with a restart after each column. */
   bool conservative;   /* Overestimate the triangles. */
   const char *shading; /* What traces the rays that the value shows. */
   float hit, miss;     /* Left and right half of the target. */
   uint32_t queries;    /* Size of the array: array_sum() is the value. */
} cases[] = {
   {
      .name = "tessellation control",
      .tesc = SHADER(tesc_query_spv),
      .tese = SHADER(tese_spv),
      .shading = "control kernel",
      .hit = 1.0f,
      .miss = 1.0f / 2,
   },
   {
      .name = "tessellation evaluation",
      .tesc = SHADER(tesc_spv),
      .tese = SHADER(tese_query_spv),
      .shading = "evaluation kernel",
      .hit = 1.0f,
      .miss = 1.0f / 4,
   },
   {
      .name = "geometry, always emits",
      .geom = SHADER(geom_query_spv),
      .shading = "replay",
      .hit = 1.0f,
      .miss = 1.0f / 16,
   },
   {
      .name = "geometry, emits on a hit",
      .geom = SHADER(geom_query_spv),
      .emit = EMIT_ON_HIT,
      .shading = "replay",
      .hit = 1.0f,
      .miss = CLEAR,
   },
   {
      .name = "geometry, emits on a miss",
      .geom = SHADER(geom_query_spv),
      .emit = EMIT_ON_MISS,
      .shading = "replay",
      .hit = CLEAR,
      .miss = 1.0f / 16,
   },
   {
      .name = "geometry with restart, emits on a hit",
      .geom = SHADER(geom_query_spv),
      .emit = EMIT_ON_HIT,
      .restart = true,
      .shading = "replay",
      .hit = 1.0f,
      .miss = CLEAR,
   },
   {
      .name = "geometry behind tessellation, always emits",
      .tesc = SHADER(tesc_spv),
      .tese = SHADER(tese_spv),
      .geom = SHADER(geom_query_spv),
      .shading = "replay",
      .hit = 1.0f,
      .miss = 1.0f / 16,
   },
   {
      .name = "geometry behind tessellation, emits on a hit",
      .tesc = SHADER(tesc_spv),
      .tese = SHADER(tese_spv),
      .geom = SHADER(geom_query_spv),
      .emit = EMIT_ON_HIT,
      .shading = "replay",
      .hit = 1.0f,
      .miss = CLEAR,
   },
   {
      .name = "geometry behind tessellation, emits on a miss",
      .tesc = SHADER(tesc_spv),
      .tese = SHADER(tese_spv),
      .geom = SHADER(geom_query_spv),
      .emit = EMIT_ON_MISS,
      .shading = "replay",
      .hit = CLEAR,
      .miss = 1.0f / 16,
   },
   {
      .name = "all three stages, always emits",
      .tesc = SHADER(tesc_query_spv),
      .tese = SHADER(tese_query_spv),
      .geom = SHADER(geom_query_spv),
      .shading = "control kernel, evaluation kernel or replay",
      .hit = 1.0f,
      .miss = 1.0f / 128,
   },
   {
      .name = "vertex ahead of tessellation",
      .vert = SHADER(vert_query_spv),
      .tesc = SHADER(tesc_spv),
      .tese = SHADER(tese_spv),
      .shading = "vertex kernel",
      .hit = 1.0f,
      .miss = 1.0f / 256,
   },
   {
      .name = "vertex ahead of geometry",
      .vert = SHADER(vert_query_spv),
      .geom = SHADER(geom_spv),
      .shading = "vertex kernel",
      .hit = 1.0f,
      .miss = 1.0f / 256,
   },
   {
      .name = "vertex ahead of geometry with restart",
      .vert = SHADER(vert_query_spv),
      .geom = SHADER(geom_spv),
      .restart = true,
      .shading = "vertex kernel",
      .hit = 1.0f,
      .miss = 1.0f / 256,
   },
   {
      .name = "vertex with conservative rasterization",
      .vert = SHADER(vert_query_spv),
      .conservative = true,
      .shading = "vertex kernel",
      .hit = 1.0f,
      .miss = 1.0f / 256,
   },
   {
      .name = "all four stages, always emits",
      .vert = SHADER(vert_query_spv),
      .tesc = SHADER(tesc_query_spv),
      .tese = SHADER(tese_query_spv),
      .geom = SHADER(geom_query_spv),
      .shading = "vertex, control or evaluation kernel, or replay",
      .hit = 1.0f,
      .miss = 1.0f / 32768,
   },
   {
      .name = "tessellation evaluation, array of 3 queries",
      .tesc = SHADER(tesc_spv),
      .tese = SHADER(tese_array3_spv),
      .shading = "evaluation kernel",
      .queries = 3,
   },
   {
      .name = "tessellation evaluation, array of 17 queries",
      .tesc = SHADER(tesc_spv),
      .tese = SHADER(tese_array17_spv),
      .shading = "evaluation kernel",
      .queries = 17,
   },
   {
      .name = "geometry, array of 3 queries",
      .geom = SHADER(geom_array3_spv),
      .emit = EMIT_ON_HIT,
      .shading = "replay",
      .queries = 3,
   },
   {
      .name = "geometry, array of 17 queries",
      .geom = SHADER(geom_array17_spv),
      .emit = EMIT_ON_HIT,
      .shading = "replay",
      .queries = 17,
   },
};

enum draw {
   DRAW_DIRECT,
   DRAW_INDIRECT,
   DRAW_COUNT, /* RECORD_LEFT and RECORD_RIGHT, their number in a buffer. */
   DRAW_EMPTY, /* An indirect draw without vertices. */
   DRAW_KINDS,
};

static const char *const draw_names[DRAW_KINDS] = {
   [DRAW_DIRECT] = "direct draw",
   [DRAW_INDIRECT] = "indirect draw",
   [DRAW_COUNT] = "indirect draws with a count buffer",
   [DRAW_EMPTY] = "empty indirect draw",
};

struct push {
   uint64_t scene;
   uint32_t corners;
};

/* The indirect draws in the buffer. The draw with a count may take all from
 * RECORD_LEFT on, but the count is 2. */
enum record {
   RECORD_ALL,
   RECORD_EMPTY,
   RECORD_LEFT,
   RECORD_RIGHT, /* The right half without its last 8 columns. */
   RECORD_REST,  /* Those columns: the count leaves this record out. */
   RECORDS,
};

struct draws {
   VkDrawIndirectCommand plain[RECORDS];
   VkDrawIndexedIndirectCommand indexed[RECORDS];
   uint32_t count;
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

static void
add_stage(VkPipelineShaderStageCreateInfo *stages, uint32_t *count,
          VkShaderStageFlagBits stage, struct shader shader,
          const VkSpecializationInfo *constants)
{
   if (!shader.code)
      return;
   VkShaderModule module;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = shader.size,
         .pCode = shader.code,
      },
      NULL, &module));
   stages[(*count)++] = (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = stage,
      .module = module,
      .pName = "main",
      .pSpecializationInfo = constants,
   };
}

/* Prints the error if there is one, so that the other cases still run. */
static VkPipeline
create_pipeline(VkPipelineLayout layout, unsigned c)
{
   const bool tess = cases[c].tesc.code != NULL;
   VkPipelineShaderStageCreateInfo stages[5];
   uint32_t stage_count = 0;
   const uint32_t emit = cases[c].emit;
   const VkSpecializationInfo geom_constants = {
      .mapEntryCount = 1,
      .pMapEntries = &(VkSpecializationMapEntry){0, 0, sizeof(emit)},
      .dataSize = sizeof(emit),
      .pData = &emit,
   };
   add_stage(stages, &stage_count, VK_SHADER_STAGE_VERTEX_BIT,
             cases[c].vert.code ? cases[c].vert : vert, NULL);
   add_stage(stages, &stage_count, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
             cases[c].tesc, NULL);
   add_stage(stages, &stage_count, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
             cases[c].tese, NULL);
   add_stage(stages, &stage_count, VK_SHADER_STAGE_GEOMETRY_BIT, cases[c].geom,
             &geom_constants);
   add_stage(stages, &stage_count, VK_SHADER_STAGE_FRAGMENT_BIT, frag, NULL);

   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &(VkFormat){VK_FORMAT_R32_SFLOAT},
   };
   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = tess               ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
                  : cases[c].restart ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                                     : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      .primitiveRestartEnable = cases[c].restart,
   };
   const VkPipelineTessellationStateCreateInfo tessellation = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
      .patchControlPoints = 4,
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
      .pNext = cases[c].conservative ? &conservative : NULL,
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
   VkPipeline pipeline;
   const VkResult result = vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &rendering,
         .stageCount = stage_count,
         .pStages = stages,
         .pVertexInputState = &vertex_input,
         .pInputAssemblyState = &input_assembly,
         .pTessellationState = tess ? &tessellation : NULL,
         .pViewportState = &viewport,
         .pRasterizationState = &rasterization,
         .pMultisampleState = &multisample,
         .pColorBlendState = &blend,
         .layout = layout,
      },
      NULL, &pipeline);
   for (uint32_t i = 0; i < stage_count; ++i)
      vkDestroyShaderModule(dev, stages[i].module, NULL);
   if (result != VK_SUCCESS) {
      printf("%s: FAIL, vkCreateGraphicsPipelines returned %d\n", cases[c].name,
             result);
      fflush(stdout);
      return VK_NULL_HANDLE;
   }
   return pipeline;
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

static void
record_draw(VkCommandBuffer cmd, VkBuffer args, const struct draws *draws,
            bool indexed, enum draw draw)
{
   const uint32_t stride =
      indexed ? sizeof(draws->indexed[0]) : sizeof(draws->plain[0]);
   const VkDeviceSize records =
      indexed ? offsetof(struct draws, indexed) : offsetof(struct draws, plain);
   const enum record first = draw == DRAW_COUNT   ? RECORD_LEFT
                             : draw == DRAW_EMPTY ? RECORD_EMPTY
                                                  : RECORD_ALL;
   const VkDeviceSize offset = records + first * stride;

   if (draw == DRAW_DIRECT && indexed)
      vkCmdDrawIndexed(cmd, draws->indexed[first].indexCount, 1, 0, 0, 0);
   else if (draw == DRAW_DIRECT)
      vkCmdDraw(cmd, draws->plain[first].vertexCount, 1, 0, 0);
   else if (draw == DRAW_COUNT && indexed)
      vkCmdDrawIndexedIndirectCount(cmd, args, offset, args,
                                    offsetof(struct draws, count),
                                    RECORDS - first, stride);
   else if (draw == DRAW_COUNT)
      vkCmdDrawIndirectCount(cmd, args, offset, args,
                             offsetof(struct draws, count), RECORDS - first,
                             stride);
   else if (indexed)
      vkCmdDrawIndexedIndirect(cmd, args, offset, 1, stride);
   else
      vkCmdDrawIndirect(cmd, args, offset, 1, stride);
}

/* wanted() in the shader. */
static float
array_sum(uint32_t queries, uint32_t column)
{
   uint32_t sum = 0;
   for (uint32_t i = 0; i < queries; ++i)
      sum += (((i + 1) >> (column % 5)) & 1) << i;
   return sum;
}

static float
expected(unsigned c, enum draw draw, uint32_t pixel)
{
   const uint32_t x = pixel % SIZE;
   if (draw == DRAW_EMPTY || (draw == DRAW_COUNT && x >= SIZE / 4 * 3))
      return CLEAR;
   if (cases[c].queries)
      return array_sum(cases[c].queries, x * COLUMNS / SIZE);
   return x < SIZE / 2 ? cases[c].hit : cases[c].miss;
}

/* An overestimated column may cover a pixel of the one beside it. Columns are
 * drawn from left to right. So that shows on the last pixel ahead of another
 * value, and on the first one behind the last column. */
static bool
ambiguous(unsigned c, enum draw draw, uint32_t pixel)
{
   const uint32_t x = pixel % SIZE;
   const float here = expected(c, draw, pixel);
   if (!cases[c].conservative)
      return false;
   if (here == CLEAR)
      return x > 0 && expected(c, draw, pixel - 1) != CLEAR;
   return x < SIZE - 1 && expected(c, draw, pixel + 1) != here &&
          expected(c, draw, pixel + 1) != CLEAR;
}

/* Print the result of a case and which program is at fault. */
static bool
check_pixels(const float *pixels, unsigned c, enum draw draw)
{
   uint32_t stale = 0, coverage = 0, value = 0, first = 0;
   for (uint32_t i = 0; i < SIZE * SIZE; ++i) {
      if (pixels[i] == expected(c, draw, i) || ambiguous(c, draw, i))
         continue;
      if (!stale && !coverage && !value)
         first = i;
      if (pixels[i] == STALE)
         ++stale;
      else if ((pixels[i] == CLEAR) != (expected(c, draw, i) == CLEAR))
         ++coverage;
      else
         ++value;
   }
   if (!stale && !coverage && !value) {
      printf("ok\n");
      return true;
   }
   printf("FAIL");
   if (stale)
      printf(", %u pixels not even cleared (the render is lost)", stale);
   if (coverage)
      printf(", %u pixels missing or drawn wrongly (%s)", coverage,
             cases[c].emit ? "geometry kernel" : "the draw itself");
   if (value)
      printf(", %u with a wrong value (%s)", value, cases[c].shading);
   printf(", pixel %u,%u is %g and not %g\n", first % SIZE, first / SIZE,
          pixels[first], expected(c, draw, first));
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
   VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &ray_query,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("%s: ray query %u, tessellation %u, geometry %u\n", props.deviceName,
          ray_query.rayQuery, features.features.tessellationShader,
          features.features.geometryShader);
   return ray_query.rayQuery && features.features.tessellationShader &&
          features.features.geometryShader;
}

int
main(int argc, char **argv)
{
   bool shim = false, arrays = false;
   for (int i = 1; i < argc; ++i) {
      shim |= !strcmp(argv[i], "--shim");
      arrays |= !strcmp(argv[i], "--arrays");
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

   VkPhysicalDeviceRayQueryFeaturesKHR ray_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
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
         .commandBufferCount = 1,
      },
      &cmd));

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
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       },
                       NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   CHECK(vkBindImageMemory(dev, image, allocate(&req, 0, false), 0));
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

   const struct buffer pixels =
      create_buffer(SIZE * SIZE * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
   const struct buffer args =
      create_buffer(sizeof(struct draws), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
   uint32_t strips[COLUMNS * 5];
   for (uint32_t i = 0; i < ARRAY_SIZE(strips); ++i)
      strips[i] = i % 5 == 4 ? UINT32_MAX : i / 5 * 4 + i % 5;
   const struct buffer indices =
      create_buffer(sizeof(strips), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
   memcpy(indices.map, strips, sizeof(strips));
   struct push push = {
      .scene = shim ? UINT64_C(0x10000000) : build_scene(queue, cmd),
   };

   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){VK_SHADER_STAGE_ALL_GRAPHICS, 0,
                                   sizeof(push)},
      },
      NULL, &layout));

   unsigned failed = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      if (arrays != (cases[c].queries != 0))
         continue;
      const VkPipeline pipeline = create_pipeline(layout, c);
      if (!pipeline) {
         ++failed;
         continue;
      }
      const bool indexed = cases[c].restart;
      push.corners = cases[c].tesc.code || indexed ? 4 : 6;
      const uint32_t vertices = COLUMNS * push.corners;
      const uint32_t index_count = ARRAY_SIZE(strips);
      const struct draws draws = {
         .plain =
            {
               [RECORD_ALL] = {vertices, 1, 0, 0},
               [RECORD_EMPTY] = {0, 1, 0, 0},
               [RECORD_LEFT] = {vertices / 2, 1, 0, 0},
               [RECORD_RIGHT] = {vertices / 4, 1, vertices / 2, 0},
               [RECORD_REST] = {vertices / 4, 1, vertices / 4 * 3, 0},
            },
         .indexed =
            {
               [RECORD_ALL] = {index_count, 1, 0, 0, 0},
               [RECORD_EMPTY] = {0, 1, 0, 0, 0},
               [RECORD_LEFT] = {index_count / 2, 1, 0, 0, 0},
               [RECORD_RIGHT] = {index_count / 4, 1, index_count / 2, 0, 0},
               [RECORD_REST] = {index_count / 4, 1, index_count / 4 * 3, 0, 0},
            },
         .count = 2,
      };
      memcpy(args.map, &draws, sizeof(draws));

      for (enum draw draw = 0; draw < (arrays ? 1 : DRAW_KINDS); ++draw) {
         printf("%s, %s: ", cases[c].name, draw_names[draw]);
         fflush(stdout);
         if (!shim)
            make_stale(queue, cmd, image);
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
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
         vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL_GRAPHICS, 0,
                            sizeof(push), &push);
         vkCmdBindIndexBuffer(cmd, indices.buffer, 0, VK_INDEX_TYPE_UINT32);
         record_draw(cmd, args.buffer, &draws, indexed, draw);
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
         memory_barrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_HOST_BIT,
                        VK_ACCESS_2_HOST_READ_BIT);

         const VkResult result = vkEndCommandBuffer(cmd);
         bool ok = result == VK_SUCCESS;
         if (!ok) {
            printf("FAIL, vkEndCommandBuffer returned %d\n", result);
         } else if (shim) {
            printf("recorded\n");
         } else {
            memset(pixels.map, 0, SIZE * SIZE * 4);
            submit(queue, cmd);
            ok = check_pixels(pixels.map, c, draw);
         }
         failed += !ok;
      }
      vkDestroyPipeline(dev, pipeline, NULL);
   }

   printf("%s\n", failed ? "FAIL" : "pass");
   return failed != 0;
}
