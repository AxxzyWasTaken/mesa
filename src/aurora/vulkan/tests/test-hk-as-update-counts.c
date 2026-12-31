/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Only the real primitive counts of an acceleration structure update have to
 * be those of the build. The maximum counts, which an indirect build or update
 * is recorded with, can differ, and its scratch memory and a destination other
 * than the source have room for its own maximum only.
 *
 * Build and update small structures of three geometries with the production
 * shaders on a Vulkan CPU device (Lavapipe), as the driver records them for
 * each of the formats: software, GEN1 and M5. Cover direct and indirect builds
 * and updates with all kinds of maximum counts, in place and into another
 * structure, and a second update with yet other maximum counts. Whatever the
 * counts, every update must leave the structure that a direct build from the
 * new vertices gives, and write nothing past its size.
 *
 * An argument, one of format_names, limits the test to that format.
 */

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_layout.h"
#include "libagx/agx3c_as_metadata.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t leaf_spv[] = {
#include "vulkan/runtime/bvh/leaf.spv.h"
};
static const uint32_t soft_encode_spv[] = {
#include "bvh/hk_encode.spv.h"
};
static const uint32_t soft_copy_spv[] = {
#include "bvh/hk_bvh_soft_copy.spv.h"
};
static const uint32_t soft_refit_tri_spv[] = {
#include "bvh/hk_bvh_soft_refit_tri.spv.h"
};
static const uint32_t soft_refit_tri_f32_spv[] = {
#include "bvh/hk_bvh_soft_refit_tri_f32.spv.h"
};
static const uint32_t soft_refit_ir_spv[] = {
#include "bvh/hk_bvh_soft_refit_ir.spv.h"
};
static const uint32_t soft_refit_propagate_spv[] = {
#include "bvh/hk_bvh_soft_refit_propagate.spv.h"
};
static const uint32_t soft_refit_propagate_atomic_spv[] = {
#include "bvh/hk_bvh_soft_refit_propagate_atomic.spv.h"
};
static const uint32_t gen1_leaves_spv[] = {
#include "bvh/hk_agx3_gen1_batch_build_leaf.spv.h"
};
static const uint32_t gen1_plan_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused_area.spv.h"
};
static const uint32_t gen1_node_spv[] = {
#include "bvh/hk_agx3_gen1_leaf.spv.h"
};
static const uint32_t gen1_envelope_spv[] = {
#include "bvh/hk_agx3_gen1_envelope.spv.h"
};
static const uint32_t gen1_refit_spv[] = {
#include "bvh/hk_agx3_refit.spv.h"
};
static const uint32_t gen1_place_spv[] = {
#include "bvh/hk_agx3_refit_leaf.spv.h"
};
static const uint32_t gen1_refit_boxes_spv[] = {
#include "bvh/hk_agx3_refit_encode.spv.h"
};
static const uint32_t gen1_refit_triangles_spv[] = {
#include "bvh/hk_agx3_refit_encode_triangles.spv.h"
};
static const uint32_t gen1_refit_direct_grid_spv[] = {
#include "bvh/hk_agx3_refit_direct_grid.spv.h"
};
static const uint32_t gen1_refit_direct_spv[] = {
#include "bvh/hk_agx3_direct_refit.spv.h"
};
static const uint32_t gen1_refit_top_spv[] = {
#include "bvh/hk_agx3_refit_top.spv.h"
};
static const uint32_t m5_leaves_spv[] = {
#include "bvh/hk_agx3_batch_build_leaf.spv.h"
};
static const uint32_t m5_plan_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_fused.spv.h"
};
static const uint32_t m5_node_spv[] = {
#include "bvh/hk_agx3c_legacy_leaf.spv.h"
};
static const uint32_t m5_envelope_spv[] = {
#include "bvh/hk_agx3c_legacy_envelope.spv.h"
};
static const uint32_t m5_refit_spv[] = {
#include "bvh/hk_agx3c_legacy_refit.spv.h"
};
static const uint32_t m5_grid_spv[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_grid.spv.h"
};
static const uint32_t m5_direct_spv[] = {
#include "bvh/hk_agx3c_legacy_direct_refit.spv.h"
};

enum pipe {
   LEAF, LEAF_REST, SOFT_ENCODE, SOFT_COPY, SOFT_REFIT_TRI, SOFT_REFIT_TRI_F32,
   SOFT_REFIT_IR, SOFT_REFIT_PROPAGATE, SOFT_REFIT_PROPAGATE_ATOMIC,
   /* These encode a node in eight lanes. */
   GEN1_LEAVES, GEN1_PLAN, GEN1_NODE, GEN1_ENVELOPE, GEN1_REFIT, GEN1_PLACE,
   GEN1_REFIT_BOXES, GEN1_REFIT_TRIANGLES, GEN1_REFIT_DIRECT_GRID,
   GEN1_REFIT_DIRECT, GEN1_REFIT_TOP,
   M5_LEAVES, M5_PLAN, M5_NODE, M5_ENVELOPE, M5_REFIT, M5_GRID, M5_DIRECT,
   PIPE_COUNT,
   NATIVE = GEN1_LEAVES,
};

#define SPV(name) {name##_spv, sizeof(name##_spv)}
static const struct {
   const uint32_t *code;
   size_t size;
} shaders[PIPE_COUNT] = {
   [LEAF] = SPV(leaf), [LEAF_REST] = SPV(leaf),
   [SOFT_ENCODE] = SPV(soft_encode), [SOFT_COPY] = SPV(soft_copy),
   [SOFT_REFIT_TRI] = SPV(soft_refit_tri),
   [SOFT_REFIT_TRI_F32] = SPV(soft_refit_tri_f32),
   [SOFT_REFIT_IR] = SPV(soft_refit_ir),
   [SOFT_REFIT_PROPAGATE] = SPV(soft_refit_propagate),
   [SOFT_REFIT_PROPAGATE_ATOMIC] = SPV(soft_refit_propagate_atomic),
   [GEN1_LEAVES] = SPV(gen1_leaves), [GEN1_PLAN] = SPV(gen1_plan),
   [GEN1_NODE] = SPV(gen1_node), [GEN1_ENVELOPE] = SPV(gen1_envelope),
   [GEN1_REFIT] = SPV(gen1_refit), [GEN1_PLACE] = SPV(gen1_place),
   [GEN1_REFIT_BOXES] = SPV(gen1_refit_boxes),
   [GEN1_REFIT_TRIANGLES] = SPV(gen1_refit_triangles),
   [GEN1_REFIT_DIRECT_GRID] = SPV(gen1_refit_direct_grid),
   [GEN1_REFIT_DIRECT] = SPV(gen1_refit_direct),
   [GEN1_REFIT_TOP] = SPV(gen1_refit_top),
   [M5_LEAVES] = SPV(m5_leaves), [M5_PLAN] = SPV(m5_plan), [M5_NODE] = SPV(m5_node),
   [M5_ENVELOPE] = SPV(m5_envelope), [M5_REFIT] = SPV(m5_refit),
   [M5_GRID] = SPV(m5_grid), [M5_DIRECT] = SPV(m5_direct),
};

enum {
   GEOMETRIES = 3,
   MAX_PRIMITIVES = 128, /* of all geometries, spare ones included */
   GUARD_BYTES = 256,
   PUSH_BYTES = 256,
   RESOURCE_ID = 7,
   ARENA_BYTES = 8 * 1024 * 1024,
   POISON = 0xa5,
   BUILD_FLAGS = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
};

struct context {
   VkInstance instance;
   VkPhysicalDevice physical;
   VkDevice device;
   VkQueue queue;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkPipelineLayout layout;
   VkPipeline pipes[PIPE_COUNT];
   uint32_t lanes;
   bool native, recording;
   uint8_t *map;
   uint64_t address;
   size_t used;
   bool refused; /* a native update was not encoded */
};

static bool
select_device(struct context *ctx, uint32_t *family)
{
   VkPhysicalDevice devices[16];
   uint32_t count = ARRAY_SIZE(devices);
   if (vkEnumeratePhysicalDevices(ctx->instance, &count, devices) < 0)
      return false;

   const VkSubgroupFeatureFlags basic =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_BALLOT_BIT;
   const VkSubgroupFeatureFlags native =
      VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT | VK_SUBGROUP_FEATURE_CLUSTERED_BIT;
   for (uint32_t i = 0; i < count; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      };
      VkPhysicalDeviceVulkan11Features f11 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 features = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          props.properties.limits.maxPushConstantsSize < PUSH_BYTES ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & basic) != basic)
         continue;
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if (!features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderInt8 || !f12.bufferDeviceAddress || !f12.scalarBlockLayout)
         continue;

      VkQueueFamilyProperties queues[16];
      uint32_t queue_count = ARRAY_SIZE(queues);
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, queues);
      for (uint32_t q = 0; q < queue_count; ++q) {
         if (!(queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT))
            continue;
         *family = q;
         ctx->physical = devices[i];
         ctx->lanes = subgroup.subgroupSize;
         ctx->native = ctx->lanes >= 8 && ctx->lanes <= 32 &&
                       (subgroup.supportedOperations & native) == native &&
                       f12.shaderFloat16 && f12.vulkanMemoryModel &&
                       f12.vulkanMemoryModelDeviceScope;
         printf("Executing on %s, %u lanes%s\n", props.properties.deviceName,
                ctx->lanes, ctx->native ? "" : ": the software format only");
         return true;
      }
   }
   return false;
}

static bool
init(struct context *ctx)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&instance_info, NULL, &ctx->instance) != VK_SUCCESS)
      return false;
   uint32_t family = 0;
   if (!select_device(ctx, &family)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE, .shaderInt8 = VK_TRUE,
      .shaderFloat16 = ctx->native, .vulkanMemoryModel = ctx->native,
      .vulkanMemoryModelDeviceScope = ctx->native,
      .bufferDeviceAddress = VK_TRUE, .scalarBlockLayout = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = (void *)&f12, .storageBuffer16BitAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE, .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &device_info, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pool_info, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &cmd_info, &ctx->cmd));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &buffer_info, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties mem;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mem);
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < mem.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (mem.memoryTypes[type].propertyFlags & want) != want))
      ++type;
   assert(type < mem.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo memory_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags,
      .allocationSize = req.size, .memoryTypeIndex = type,
   };
   VK_OK(vkAllocateMemory(ctx->device, &memory_info, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, VK_WHOLE_SIZE, 0, (void **)&ctx->map));
   memset(ctx->map, POISON, ARENA_BYTES);
   const VkBufferDeviceAddressInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &address_info);

   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = PUSH_BYTES,
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &push,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &layout_info, NULL, &ctx->layout));

   for (unsigned p = 0; p < (ctx->native ? PIPE_COUNT : NATIVE); ++p) {
      const VkShaderModuleCreateInfo module_info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = shaders[p].size, .pCode = shaders[p].code,
      };
      VkShaderModule module;
      VK_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module));
      /* An unaligned dispatch has whole workgroups and then a smaller one:
       * here, workgroups of a single thread. */
      const uint32_t constants[] = {p == LEAF_REST ? 1 : ctx->lanes,
                                    VK_BUILD_FLAG_ALWAYS_ACTIVE};
      const VkSpecializationMapEntry entries[] = {
         {SUBGROUP_SIZE_ID, 0, 4}, {BUILD_FLAGS_ID, 4, 4},
      };
      const VkSpecializationInfo special = {
         .mapEntryCount = 2, .pMapEntries = entries,
         .dataSize = sizeof(constants), .pData = constants,
      };
      const bool leaves =
         p == LEAF || p == LEAF_REST || p == GEN1_LEAVES || p == M5_LEAVES;
      const VkComputePipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .flags = VK_PIPELINE_CREATE_DISPATCH_BASE,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
            .pSpecializationInfo = leaves ? &special : NULL,
         },
         .layout = ctx->layout,
      };
      VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                     &ctx->pipes[p]));
      vkDestroyShaderModule(ctx->device, module, NULL);
   }
   return true;
}

static void
fini(struct context *ctx)
{
   for (unsigned p = 0; p < PIPE_COUNT; ++p)
      vkDestroyPipeline(ctx->device, ctx->pipes[p], NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

/* Memory holds POISON, see reset(). */
static void *
reserve(struct context *ctx, size_t bytes, size_t align)
{
   ctx->used = ALIGN_POT(ctx->used, align);
   assert(ctx->used + bytes <= ARENA_BYTES);
   void *ptr = ctx->map + ctx->used;
   ctx->used += bytes;
   return ptr;
}

static void
reset(struct context *ctx)
{
   assert(!ctx->recording);
   memset(ctx->map, POISON, ctx->used);
   ctx->used = 0;
   ctx->refused = false;
}

static uint64_t
va(const struct context *ctx, const void *ptr)
{
   return ctx->address + ((const uint8_t *)ptr - ctx->map);
}

static void
record(struct context *ctx, enum pipe pipe, const void *push, size_t size)
{
   assert(size <= PUSH_BYTES && ctx->pipes[pipe]);
   if (!ctx->recording) {
      const VkCommandBufferBeginInfo begin = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      VK_OK(vkBeginCommandBuffer(ctx->cmd, &begin));
      ctx->recording = true;
   }
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
   };
   vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                        0, 1, &barrier, 0, NULL, 0, NULL);
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipes[pipe]);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, push);
}

/* Every dispatch waits for those before. */
static void
dispatch(struct context *ctx, enum pipe pipe, const void *push, size_t size,
         uint32_t groups)
{
   record(ctx, pipe, push, size);
   vkCmdDispatch(ctx->cmd, groups, 1, 1);
}

static void
submit(struct context *ctx)
{
   if (!ctx->recording)
      return;
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &info, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
   ctx->recording = false;
}

enum format { SOFT, GEN1, M5, FORMATS };
static const char *const format_names[] = {"software", "GEN1", "M5"};

/* The primitive counts of a build or update. A direct one has as many
 * primitives as it is recorded with. */
struct counts {
   uint32_t real[GEOMETRIES], max[GEOMETRIES];
   bool indirect;
};

static uint32_t
sum(const uint32_t values[GEOMETRIES])
{
   uint32_t total = 0;
   for (unsigned g = 0; g < GEOMETRIES; ++g)
      total += values[g];
   return total;
}

/* What one build or update reads. */
struct input {
   VkGeometryTypeKHR type;
   const struct counts *counts;
   struct vk_bvh_geometry_data geometries[GEOMETRIES];
   uint32_t leaves; /* the most there can be */
   uint64_t indirect;
};

enum { RANGE_STRIDE = 32 };

/* The second vertex of a triangle, or the maximum of a box, is `size` away. */
static void
primitive_box(unsigned g, uint32_t p, float shift, float lo[3], float hi[3])
{
   const uint32_t seed = (g * 101 + p + 1) * 2654435761u;
   for (unsigned a = 0; a < 3; ++a) {
      lo[a] = (float)(seed >> (8 * a + 4) & 63) + shift * (a + 1);
      hi[a] = lo[a] + 1 + (seed >> (a + 2) & 3);
   }
}

static void
primitive_triangle(unsigned g, uint32_t p, float shift, float v[3][3])
{
   float lo[3], hi[3];
   primitive_box(g, p, shift, lo, hi);
   memcpy(v[0], lo, sizeof(lo));
   memcpy(v[1], hi, sizeof(hi));
   v[2][0] = lo[0];
   v[2][1] = hi[1];
   v[2][2] = lo[2];
}

static struct input
make_input(struct context *ctx, VkGeometryTypeKHR type, const struct counts *counts,
           float shift)
{
   struct input in = {.type = type, .counts = counts};
   uint8_t *ranges = reserve(ctx, GEOMETRIES * RANGE_STRIDE, 8);
   /* Lavapipe loads the transform of a geometry without one as well. */
   static const float identity[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
   float *transform = reserve(ctx, sizeof(identity), 8);
   memcpy(transform, identity, sizeof(identity));
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      const uint32_t count = counts->real[g];
      assert(count <= counts->max[g] && (counts->indirect || count == counts->max[g]));
      const bool triangles = type == VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      const uint32_t stride = triangles ? 12 : sizeof(VkAabbPositionsKHR);
      float *data = reserve(ctx, MAX2(count, 1) * (triangles ? 36 : stride), 8);
      for (uint32_t p = 0; p < count; ++p) {
         if (triangles)
            primitive_triangle(g, p, shift, (float (*)[3])(data + p * 9));
         else
            primitive_box(g, p, shift, data + p * 6, data + p * 6 + 3);
      }
      in.geometries[g] = (struct vk_bvh_geometry_data){
         .data = va(ctx, data), .geometry_type = type, .first_id = in.leaves,
         .transform = triangles ? va(ctx, transform) : 0,
         .geometry_id = g | (g == 1 ? VK_GEOMETRY_OPAQUE : 0), .stride = stride,
         .vertex_format = VK_FORMAT_R32G32B32_SFLOAT,
         .index_format = VK_INDEX_TYPE_NONE_KHR,
      };
      *(struct vk_build_range_info *)(ranges + g * RANGE_STRIDE) =
         (struct vk_build_range_info){.primitive_count = count};
      in.leaves += counts->max[g];
   }
   in.indirect = counts->indirect ? va(ctx, ranges) : 0;
   return in;
}

static uint32_t
ir_leaf_bytes(VkGeometryTypeKHR type)
{
   return type == VK_GEOMETRY_TYPE_TRIANGLES_KHR ? sizeof(struct vk_ir_triangle_node)
                                                 : sizeof(struct vk_ir_aabb_node);
}

/* The scratch memory of a build or update. */
struct scratch {
   struct vk_ir_header *header;
   uint8_t *ir, *encode;
   uint32_t *ids, *arrivals;
   uint32_t root_offset, internal_bound;
};

static struct scratch
make_scratch(struct context *ctx, const struct input *in, uint32_t encode_bytes)
{
   const uint32_t leaf_bytes = ir_leaf_bytes(in->type);
   struct scratch s = {
      .root_offset = in->leaves * leaf_bytes,
      .internal_bound = MAX2(in->leaves, 2) - 1,
   };
   s.header = reserve(ctx, sizeof(*s.header), 8);
   s.encode = reserve(ctx, encode_bytes, 8);
   s.ids = reserve(ctx, in->leaves * sizeof(*s.ids), 8);
   s.arrivals = reserve(ctx, s.internal_bound * sizeof(*s.arrivals), 8);
   s.ir = reserve(ctx, s.root_offset + s.internal_bound * sizeof(struct vk_ir_box_node), 64);
   *s.header = (struct vk_ir_header){
      .min_bounds = {0x7fffffff, 0x7fffffff, 0x7fffffff},
      .max_bounds = {(int32_t)0x80000000, (int32_t)0x80000000, (int32_t)0x80000000},
   };
   return s;
}

/* The IR leaves, as build_leaves() and hk_build_leaves_batched() have them. */
static void
build_leaves(struct context *ctx, enum format format, const struct input *in,
             const struct scratch *s)
{
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      const uint32_t max = in->counts->max[g];
      if (!max)
         continue;
      const struct leaf_args leaf = {
         .bvh = va(ctx, s->ir), .header = va(ctx, s->header), .ids = va(ctx, s->ids),
         .geom_data = in->geometries[g],
         .indirect = in->indirect ? in->indirect + g * RANGE_STRIDE : 0,
         .leaf_count = in->indirect ? in->leaves : 0,
         .indirect_stride = RANGE_STRIDE,
      };
      if (format == SOFT) {
         const uint32_t whole = max / ctx->lanes;
         if (whole)
            dispatch(ctx, LEAF, &leaf, sizeof(leaf), whole);
         if (max % ctx->lanes) {
            record(ctx, LEAF_REST, &leaf, sizeof(leaf));
            vkCmdDispatchBase(ctx->cmd, whole * ctx->lanes, 0, 0, max % ctx->lanes, 1, 1);
         }
         continue;
      }

      struct leaf_task { /* hk_leaf_task */
         struct leaf_args leaf;
         uint32_t first, count;
      };
      const uint32_t groups = DIV_ROUND_UP(max, ctx->lanes);
      struct leaf_task *tasks = reserve(ctx, groups * sizeof(*tasks), 8);
      for (uint32_t t = 0; t < groups; ++t) {
         const uint32_t first = t * ctx->lanes;
         tasks[t] = (struct leaf_task){leaf, first, MIN2(max - first, ctx->lanes)};
      }
      const uint64_t push[2] = {va(ctx, tasks), 0};
      dispatch(ctx, format == GEN1 ? GEN1_LEAVES : M5_LEAVES, push,
               format == GEN1 ? 16 : 8, groups);
   }
}

/* Internal nodes over the active leaves, children first and the root last, as
 * every builder leaves them. The tree depends on the order of the leaves but
 * not on their places, so all builds of the same primitives get the same. */
static void
build_tree(const struct input *in, const struct scratch *s)
{
   const uint32_t stride = ir_leaf_bytes(in->type);
   const uint32_t type = in->type == VK_GEOMETRY_TYPE_TRIANGLES_KHR
                            ? vk_ir_node_triangle : vk_ir_node_aabb;
   struct vk_ir_box_node *boxes = (void *)(s->ir + s->root_offset);
   uint32_t open[MAX_PRIMITIVES], count = 0, nodes = 0, seed = 1;
   assert(in->leaves <= MAX_PRIMITIVES);
   for (uint32_t place = 0; place < in->leaves; ++place) {
      if (s->ids[place] == VK_BVH_INVALID_NODE)
         continue;
      assert(s->ids[place] == (place * stride | type));
      open[count++] = s->ids[place];
   }
   assert(count == sum(in->counts->real) && count == s->header->active_leaf_count);
   do {
      struct vk_ir_box_node box = {
         .base.aabb = {{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}},
         .children = {VK_BVH_INVALID_NODE, VK_BVH_INVALID_NODE},
         .bvh_offset = VK_UNKNOWN_BVH_OFFSET,
      };
      for (unsigned c = 0; c < 2 && count; ++c) {
         seed = seed * 1664525u + 1013904223u;
         const uint32_t pick = (seed >> 16) % count;
         box.children[c] = open[pick];
         open[pick] = open[--count];
         const struct vk_aabb *child = (void *)(s->ir + (box.children[c] & ~3u));
         box.base.aabb.min.x = fminf(box.base.aabb.min.x, child->min.x);
         box.base.aabb.min.y = fminf(box.base.aabb.min.y, child->min.y);
         box.base.aabb.min.z = fminf(box.base.aabb.min.z, child->min.z);
         box.base.aabb.max.x = fmaxf(box.base.aabb.max.x, child->max.x);
         box.base.aabb.max.y = fmaxf(box.base.aabb.max.y, child->max.y);
         box.base.aabb.max.z = fmaxf(box.base.aabb.max.z, child->max.z);
      }
      boxes[nodes] = box;
      open[count++] = (s->root_offset + nodes++ * sizeof(box)) | vk_ir_node_internal;
   } while (count > 1);
   s->header->ir_internal_node_count = nodes;
}

/* A structure and what the application must reserve for it. */
struct as {
   uint8_t *base;  /* the Vulkan address */
   uint8_t *image; /* where its native image starts */
   size_t size;
   uint32_t retained_offset;
   struct libagx_gen1_as_metadata *metadata; /* GEN1 */
};

static uint32_t
soft_size(VkGeometryTypeKHR type, uint32_t leaves, uint32_t *parent_table_offset)
{
   const uint32_t internal = MAX2(leaves, 2) - 1;
   const uint32_t leaf_bytes = type == VK_GEOMETRY_TYPE_TRIANGLES_KHR
      ? sizeof(struct hk_bvh_triangle_node) : sizeof(struct hk_bvh_aabb_node);
   *parent_table_offset =
      sizeof(struct hk_bvh_header) +
      ALIGN_POT(internal * sizeof(struct hk_bvh_box_node) + leaves * leaf_bytes,
                HK_BVH_NODE_PREFETCH_SIZE);
   return *parent_table_offset + (internal + leaves) * sizeof(uint32_t);
}

static uint32_t
m5_plan_offset(uint32_t retained_offset, uint32_t leaves)
{
   return ALIGN_POT(retained_offset + sizeof(struct vk_ir_header) +
                       (MAX2(leaves, 2) - 1) * sizeof(struct vk_ir_box_node), 8);
}

static struct as
make_as(struct context *ctx, enum format format, VkGeometryTypeKHR type, uint32_t leaves)
{
   struct as as = {0};
   struct hk_agx3_as_layout layout;
   uint32_t offset = 0;
   if (format == SOFT) {
      as.size = soft_size(type, leaves, &offset);
      offset = 0;
   } else if (format == GEN1) {
      assert(hk_gen1_as_layout_init(leaves, &layout));
      as.retained_offset = ALIGN_POT(layout.as_bytes, 8);
      as.size = as.retained_offset + HK_AGX3_RETAINED_BYTES(layout.node_bound, leaves);
      as.metadata = reserve(ctx, sizeof(*as.metadata), 8);
   } else {
      assert(hk_agx3_as_layout_init(leaves, &layout));
      as.retained_offset = ALIGN_POT(layout.as_bytes, 8);
      as.size = m5_plan_offset(as.retained_offset, leaves) +
                HK_M5_PLAN_BYTES(layout.node_bound, leaves);
      /* A Vulkan address can be off the image alignment. */
      offset = 256;
   }
   as.base = (uint8_t *)reserve(ctx, offset + as.size + GUARD_BYTES,
                                LIBAGX_M5_AS_IMAGE_ALIGN) + offset;
   as.image = as.base + (offset ? LIBAGX_M5_AS_IMAGE_ALIGN - offset : 0);
   return as;
}

static void
soft_build(struct context *ctx, const struct input *in, const struct scratch *s,
           const struct as *as)
{
   struct hk_encode_args args = {
      .intermediate_bvh = va(ctx, s->ir), .output_bvh = va(ctx, as->base),
      .header = va(ctx, s->header), .root_offset = s->root_offset,
      .internal_node_bound = s->internal_bound, .leaf_node_bound = in->leaves,
      .geometry_type = in->type,
   };
   args.as_size = soft_size(in->type, in->leaves, &args.parent_table_offset);
   dispatch(ctx, SOFT_ENCODE, &args, sizeof(args),
            DIV_ROUND_UP(s->internal_bound + in->leaves, 64));
}

/* hk_cmd_refit_soft() */
static void
soft_update(struct context *ctx, const struct input *in, const struct as *src,
            const struct as *dst)
{
   if (src->base != dst->base) {
      const struct hk_soft_copy_args copy = {
         .src = va(ctx, src->base), .dst = va(ctx, dst->base),
         .mode = HK_SOFT_COPY_CLONE,
      };
      dispatch(ctx, SOFT_COPY, &copy, sizeof(copy), DIV_ROUND_UP(dst->size, 16 * 64));
   }
   const struct scratch s = make_scratch(ctx, in, 0);
   memset(s.arrivals, 0, s.internal_bound * sizeof(*s.arrivals));
   if (in->type == VK_GEOMETRY_TYPE_TRIANGLES_KHR && !in->indirect) {
      for (unsigned g = 0; g < GEOMETRIES; ++g) {
         const struct hk_soft_refit_tri_args args = {
            .output_bvh = va(ctx, dst->base),
            .geometry = in->geometries[g], .primitive_count = in->counts->real[g],
         };
         const enum pipe p =
            args.geometry.transform == 0 &&
            (args.geometry.vertex_format == VK_FORMAT_R32G32B32_SFLOAT ||
             args.geometry.vertex_format == VK_FORMAT_R32G32B32A32_SFLOAT)
               ? SOFT_REFIT_TRI_F32
               : SOFT_REFIT_TRI;
         if (args.primitive_count)
            dispatch(ctx, p, &args, sizeof(args),
                     DIV_ROUND_UP(args.primitive_count, 128));
      }
      if (in->leaves) {
         static unsigned prop_calls = 0;
         const enum pipe prop_pipe = (++prop_calls & 1u)
                                        ? SOFT_REFIT_PROPAGATE
                                        : SOFT_REFIT_PROPAGATE_ATOMIC;
         const struct hk_soft_refit_propagate_args prop = {
            .output_bvh = va(ctx, dst->base), .counters = va(ctx, s.arrivals),
         };
         dispatch(ctx, prop_pipe, &prop, sizeof(prop),
                  DIV_ROUND_UP(s.internal_bound, 128));
      }
   } else if (in->leaves) {
      build_leaves(ctx, SOFT, in, &s);
      const struct hk_soft_refit_ir_args args = {
         .intermediate_bvh = va(ctx, s.ir), .output_bvh = va(ctx, dst->base),
         .ids = va(ctx, s.ids),
         .geometry_type = in->type, .leaf_node_bound = in->leaves,
      };
      dispatch(ctx, SOFT_REFIT_IR, &args, sizeof(args), DIV_ROUND_UP(in->leaves, 128));
      static unsigned prop_ir_calls = 0;
      const enum pipe prop_pipe = (++prop_ir_calls & 1u)
                                     ? SOFT_REFIT_PROPAGATE
                                     : SOFT_REFIT_PROPAGATE_ATOMIC;
      const struct hk_soft_refit_propagate_args prop = {
         .output_bvh = va(ctx, dst->base), .counters = va(ctx, s.arrivals),
      };
      dispatch(ctx, prop_pipe, &prop, sizeof(prop),
               DIV_ROUND_UP(s.internal_bound, 128));
   }
   submit(ctx);
}

/* libagx_gen1_as_empty(), which builds and updates every structure without
 * room for a primitive. */
static void
gen1_empty(struct context *ctx, const struct input *in, const struct as *as)
{
   submit(ctx);
   uint32_t image[48] = {0};
   for (unsigned i = 20; i < 26; ++i)
      image[i] = 0x7fc00000u;
   const uint64_t base = va(ctx, as->image);
   memcpy(&image[36], &base, sizeof(base));
   image[44] = RESOURCE_ID;
   memcpy(as->image, image, sizeof(image));
   *as->metadata = (struct libagx_gen1_as_metadata){
      .native_base = base, .image_bytes = sizeof(image), .storage_bytes = sizeof(image),
      .build_flags = BUILD_FLAGS, .geometry_type = in->type,
      .resource_id = RESOURCE_ID, .version = LIBAGX_GEN1_AS_METADATA_VERSION,
   };
}

/* hk_cmd_build_agx3_batch_from_ir() and hk_agx3_refit_save_batch() */
static void
gen1_build(struct context *ctx, const struct input *in, const struct scratch *s,
           const struct as *as, const struct hk_agx3_as_layout *layout)
{
   if (!in->leaves) {
      gen1_empty(ctx, in, as);
      return;
   }
   const uint64_t encode = va(ctx, s->encode);
   const struct hk_agx3_plan_args plan = {
      .intermediate_bvh = va(ctx, s->ir), .header = va(ctx, s->header),
      .nodes = encode + layout->nodes, .jobs = encode + layout->jobs,
      .envelope = encode + layout->envelope, .state = encode + layout->state,
      .output_bvh = va(ctx, as->image), .root_offset = s->root_offset,
      .leaf_bound = in->leaves, .node_bound = layout->node_bound,
      .slot_bound = layout->slot_bound, .resource_id = RESOURCE_ID,
      .geometry_type = in->type, .metadata = va(ctx, as->metadata),
      .retained_offset = as->retained_offset, .build_flags = BUILD_FLAGS,
   };
   assert(plan.node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES);
   dispatch(ctx, GEN1_PLAN, &plan, sizeof(plan), 1);
   const struct hk_agx3_leaf_args nodes = {
      .jobs = plan.jobs, .status = encode + layout->node_status,
      .job_count = plan.node_bound, .counts = plan.state, .leaf_bound = in->leaves,
   };
   dispatch(ctx, GEN1_NODE, &nodes, sizeof(nodes),
            DIV_ROUND_UP(plan.node_bound, HK_AGX3_NODE_JOBS_PER_GROUP));
   const struct hk_agx3_envelope_args envelope = {
      .jobs = plan.envelope, .status = encode + layout->envelope_status,
      .job_count = 1, .reserved = 2, .metadata = plan.metadata,
      .ir_header = plan.header, .retained_offset = as->retained_offset,
      .build_flags = BUILD_FLAGS, .node_bound = plan.node_bound,
   };
   dispatch(ctx, GEN1_ENVELOPE, &envelope, sizeof(envelope), 1);

   static const uint32_t phases[] = {
      HK_AGX3_REFIT_SAVE, HK_AGX3_REFIT_NUMBER, HK_AGX3_REFIT_COUNT_LEVELS,
      HK_AGX3_REFIT_LIST_LEVELS,
   };
   for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
      const struct hk_agx3_refit_args save = {
         .retained = va(ctx, as->image) + as->retained_offset,
         .intermediate_bvh = plan.intermediate_bvh, .header = plan.header,
         .plan_nodes = plan.nodes, .plan_jobs = plan.jobs, .plan_state = plan.state,
         .refit = plan.state, .bounds = plan.jobs, .output_bvh = plan.output_bvh,
         .root_offset = plan.root_offset, .leaf_bound = in->leaves,
         .node_bound = plan.node_bound, .phase = phases[p],
         .geometry_type = in->type, .status = nodes.status,
      };
      dispatch(ctx, GEN1_REFIT, &save, sizeof(save),
               DIV_ROUND_UP(MAX2(plan.node_bound, 1), HK_AGX3_REFIT_GROUP_SIZE));
   }
}

/* hk_cmd_refit_agx3(), for structures small enough to encode all inner levels
 * in one workgroup. */
static void
gen1_update(struct context *ctx, const struct input *in, const struct as *src,
            const struct as *dst)
{
   if (!in->leaves) {
      gen1_empty(ctx, in, dst);
      return;
   }
   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(in->leaves, &layout));
   const struct scratch s = make_scratch(ctx, in, layout.encode_bytes);
   const uint64_t encode = va(ctx, s.encode);
   const bool in_place = src->base == dst->base;
   const bool triangles = in->type == VK_GEOMETRY_TYPE_TRIANGLES_KHR;
   const bool skips_leaves = triangles && !in->indirect;
   const bool direct = skips_leaves && in_place;
   const uint32_t groups =
      hk_agx3_refit_direct_leaf_invocations(in->leaves) / HK_AGX3_GEN1_NODE_GROUP_LANES;

   const struct hk_agx3_refit_args prepare = {
      .retained = va(ctx, dst->image) + dst->retained_offset,
      .metadata = va(ctx, src->metadata), .intermediate_bvh = va(ctx, s.ir),
      .header = va(ctx, s.header), .refit = encode + layout.state,
      .bounds = encode + layout.jobs, .output_bvh = va(ctx, dst->image),
      .root_offset = s.root_offset, .leaf_bound = in->leaves,
      .node_bound = layout.node_bound, .phase = HK_AGX3_REFIT_PREPARE,
      .resource_id = RESOURCE_ID, .geometry_type = in->type, .copy = !in_place,
      .status = encode + layout.node_status, .level = HK_AGX3_REFIT_LEVELS,
      .no_leaves = skips_leaves,
   };
   const uint32_t threads = hk_agx3_refit_prepare_threads(
      in->leaves, layout.node_bound,
      HK_AGX3_RETAINED_BYTES(layout.node_bound, in->leaves), !in_place, false);

   if (direct) {
      struct vk_bvh_geometry_data *geometries =
         reserve(ctx, GEOMETRIES * sizeof(*geometries), 8);
      struct hk_agx3_refit_direct_task *task = reserve(ctx, sizeof(*task), 8);
      uint32_t *group_end = reserve(ctx, sizeof(*group_end), 8);
      uint32_t *grid = reserve(ctx, HK_AGX3_REFIT_GRID_BYTES, 16);
      uint32_t count = 0;
      for (unsigned g = 0; g < GEOMETRIES; ++g) {
         if (in->counts->real[g])
            geometries[count++] = in->geometries[g];
      }
      *task = (struct hk_agx3_refit_direct_task){
         .metadata = va(ctx, dst->metadata),
         .bounds = encode + layout.jobs,
         .output_bvh = va(ctx, dst->image),
         .status = encode + layout.node_status,
         .envelope_status = encode + layout.envelope_status,
         .geometries = va(ctx, geometries),
         .geometry_count = count,
         .leaf_bound = in->leaves,
         .node_bound = layout.node_bound,
         .resource_id = RESOURCE_ID,
         .build_flags = BUILD_FLAGS,
      };
      const struct hk_agx3_refit_direct_grid_args grid_args = {
         .tasks = va(ctx, task),
         .group_ends = va(ctx, group_end),
         .grid = va(ctx, grid),
         .count = 1,
         .max_groups = groups,
         .grid_count = 1,
      };
      dispatch(ctx, GEN1_REFIT_DIRECT_GRID, &grid_args, sizeof(grid_args), 1);
      submit(ctx);
      assert(grid[0] % HK_AGX3_REFIT_ENCODE_GROUP_SIZE == 0 &&
             grid[1] == 1 && grid[2] == 1 &&
             grid[3] == HK_AGX3_REFIT_ENCODE_GROUP_SIZE &&
             grid[4] == 1 && grid[5] == 1);
      const uint32_t exact_groups = grid[0] / HK_AGX3_REFIT_ENCODE_GROUP_SIZE;
      assert(exact_groups >= 1 && exact_groups <= groups);
      assert(*group_end == exact_groups);
      const struct hk_agx3_refit_direct_batch_args args = {
         .tasks = va(ctx, task), .group_ends = va(ctx, group_end), .count = 1,
      };
      dispatch(ctx, GEN1_REFIT_DIRECT, &args, sizeof(args), exact_groups);
      submit(ctx);
      ctx->refused |= *(uint32_t *)(s.encode + layout.envelope_status) != HK_AGX3_LEAF_SUCCESS;
      return;
   } else {
      for (unsigned g = 0; skips_leaves && g < GEOMETRIES; ++g) {
         const struct hk_agx3_refit_leaf_args place = {
            .metadata = va(ctx, src->metadata), .triangles = va(ctx, s.ir),
            .geometry = in->geometries[g], .primitive_count = in->counts->real[g],
         };
         if (place.primitive_count)
            dispatch(ctx, GEN1_PLACE, &place, sizeof(place),
                     DIV_ROUND_UP(place.primitive_count, 64));
      }
      if (!skips_leaves)
         build_leaves(ctx, GEN1, in, &s);
      dispatch(ctx, GEN1_REFIT, &prepare, sizeof(prepare),
               threads / HK_AGX3_REFIT_GROUP_SIZE);
      const struct hk_agx3_refit_encode_args leaves = {
         .refit = prepare.refit, .bounds = prepare.bounds,
         .intermediate_bvh = prepare.intermediate_bvh,
         .output_bvh = prepare.output_bvh, .status = prepare.status,
         .triangles = skips_leaves ? va(ctx, s.ir) : 0,
      };
      dispatch(ctx, triangles ? GEN1_REFIT_TRIANGLES : GEN1_REFIT_BOXES, &leaves,
               sizeof(leaves), groups);
   }

   const struct hk_agx3_refit_top_args top = {
      .refit = encode + layout.state, .counters = encode + layout.nodes,
      .bounds = encode + layout.jobs, .output_bvh = va(ctx, dst->image),
      .status = encode + layout.node_status,
      .envelope_status = encode + layout.envelope_status,
      .metadata = va(ctx, dst->metadata), .header = va(ctx, s.header),
      .retained_offset = dst->retained_offset, .leaf_bound = in->leaves,
      .node_bound = layout.node_bound, .resource_id = RESOURCE_ID,
      .geometry_type = in->type, .build_flags = BUILD_FLAGS,
      .top_levels = hk_agx3_refit_top_levels(in->leaves),
      .flags = (in_place ? HK_AGX3_REFIT_TOP_KEEP_RETAINED : 0) |
               (skips_leaves ? HK_AGX3_REFIT_TOP_NO_LEAVES : 0),
   };
   dispatch(ctx, GEN1_REFIT_TOP, &top, sizeof(top), 1);
   submit(ctx);
   ctx->refused |= *(uint32_t *)(s.encode + layout.envelope_status) != HK_AGX3_LEAF_SUCCESS;
}

/* hk_m5_refit_args_init() */
static void
m5_refit(struct context *ctx, const struct input *in, const struct scratch *s,
         const struct hk_agx3_as_layout *layout, const struct as *src,
         const struct as *dst, uint32_t phase, struct hk_m5_refit_args *out)
{
   const uint64_t encode = va(ctx, s->encode);
   const uint32_t header_words = sizeof(struct vk_ir_header) / 4;
   const uint32_t internal = layout->node_bound - in->leaves;
   *out = (struct hk_m5_refit_args){
      .retained = va(ctx, dst->base) + dst->retained_offset,
      .retained_offset = dst->retained_offset, .intermediate_bvh = va(ctx, s->ir),
      .header = va(ctx, s->header), .parents = va(ctx, s->arrivals),
      .root_offset = s->root_offset, .leaf_bound = in->leaves,
      .node_bound = layout->node_bound, .phase = phase,
      .plan_nodes = encode + layout->nodes, .plan_jobs = encode + layout->jobs,
      .plan_state = encode + layout->state, .plan_envelope = encode + layout->envelope,
      .plan = va(ctx, dst->base) + m5_plan_offset(dst->retained_offset, in->leaves),
      .source = src ? va(ctx, src->base) : 0, .output_bvh = va(ctx, dst->image),
      .resource_id = phase == HK_M5_REFIT_REFIT ? RESOURCE_ID : 0,
      .plan_flags = src ? 0 : HK_M5_REFIT_INIT_PLAN |
                                 (in->type == VK_GEOMETRY_TYPE_TRIANGLES_KHR
                                     ? HK_M5_REFIT_INDEX_LEAVES : 0),
   };
   const uint32_t threads =
      phase == HK_M5_REFIT_PREPARE ? MAX2(internal, header_words)
      : phase == HK_M5_REFIT_SAVE_IR
         ? MAX2(layout->node_bound,
                header_words + internal * (uint32_t)sizeof(struct vk_ir_box_node) / 4)
         : layout->node_bound;
   dispatch(ctx, M5_REFIT, out, sizeof(*out), DIV_ROUND_UP(threads, 64));
}

/* The M5 hk_cmd_build_agx3_batch_from_ir() */
static void
m5_build(struct context *ctx, const struct input *in, const struct scratch *s,
         const struct as *as, const struct hk_agx3_as_layout *layout)
{
   if (!in->leaves) {
      uint32_t header[HK_M5_AS_EMPTY_HEADER_WORDS];
      hk_agx3_as_empty_header(header);
      memcpy(as->image + HK_AGX3_AS_SLOT_B, header, sizeof(header));
      return;
   }
   const uint64_t encode = va(ctx, s->encode);
   const struct hk_agx3_plan_args plan = {
      .intermediate_bvh = va(ctx, s->ir), .header = va(ctx, s->header),
      .nodes = encode + layout->nodes, .jobs = encode + layout->jobs,
      .envelope = encode + layout->envelope, .state = encode + layout->state,
      .output_bvh = va(ctx, as->image), .root_offset = s->root_offset,
      .leaf_bound = in->leaves, .node_bound = layout->node_bound,
      .slot_bound = layout->slot_bound, .resource_id = RESOURCE_ID,
      .geometry_type = in->type, .build_flags = BUILD_FLAGS,
   };
   assert(plan.node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES);
   struct hk_m5_refit_args save;
   dispatch(ctx, M5_PLAN, &plan, sizeof(plan), 1);
   m5_refit(ctx, in, s, layout, NULL, as, HK_M5_REFIT_SAVE_IR, &save);
   const struct hk_agx3_leaf_args nodes = {
      .jobs = plan.jobs, .status = encode + layout->node_status,
      .job_count = plan.node_bound, .counts = plan.state, .leaf_bound = in->leaves,
   };
   dispatch(ctx, M5_NODE, &nodes, sizeof(nodes),
            DIV_ROUND_UP(plan.node_bound, HK_AGX3_NODE_JOBS_PER_GROUP));
   m5_refit(ctx, in, s, layout, NULL, as, HK_M5_REFIT_SAVE_PLAN, &save);
   const struct hk_m5_envelope_args envelope = {
      .jobs = plan.envelope, .status = encode + layout->envelope_status,
      .job_count = 1, .retained_offset = as->retained_offset,
      .retained_bytes = as->size - as->retained_offset,
   };
   dispatch(ctx, M5_ENVELOPE, &envelope, sizeof(envelope), 1);
}

/* hk_m5_prepare_direct_triangles() */
static void
m5_update_direct(struct context *ctx, const struct input *in, const struct as *as)
{
   struct hk_agx3_as_layout layout;
   assert(hk_agx3_as_layout_init(in->leaves, &layout));
   const struct scratch s = make_scratch(ctx, in, layout.encode_bytes);
   const uint64_t encode = va(ctx, s.encode);
   struct vk_bvh_geometry_data *geometries =
      reserve(ctx, GEOMETRIES * sizeof(*geometries), 8);
   struct hk_m5_direct_refit_task *task = reserve(ctx, sizeof(*task), 8);
   struct hk_m5_direct_refit_range *ranges = reserve(ctx, 2 * sizeof(*ranges), 8);
   uint32_t *grid = reserve(ctx, HK_M5_DIRECT_REFIT_GRID_STRIDE * sizeof(*grid), 16);
   uint32_t count = 0;
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      if (in->counts->real[g])
         geometries[count++] = in->geometries[g];
   }
   *task = (struct hk_m5_direct_refit_task){
      .structure = va(ctx, as->base), .intermediate_bvh = va(ctx, s.ir),
      .output_bvh = va(ctx, as->image), .node_status = encode + layout.node_status,
      .envelope_status = encode + layout.envelope_status,
      .geometries = va(ctx, geometries), .root_offset = s.root_offset,
      .resource_id = RESOURCE_ID, .geometry_count = count,
      .max_groups = DIV_ROUND_UP(in->leaves, 4 * HK_AGX3_NODE_JOBS_PER_GROUP),
   };
   const struct hk_m5_direct_refit_grid_args size = {
      .tasks = va(ctx, task), .ranges = va(ctx, ranges), .grids = va(ctx, grid),
      .count = 1, .max_groups = task->max_groups, .grid_count = 1,
   };
   dispatch(ctx, M5_GRID, &size, sizeof(size), 1);
   const struct hk_m5_direct_refit_args refit = {
      .tasks = size.tasks, .ranges = size.ranges, .count = 1,
   };
   record(ctx, M5_DIRECT, &refit, sizeof(refit));
   vkCmdDispatchIndirect(ctx->cmd, ctx->buffer, (uint8_t *)grid - ctx->map);
   submit(ctx);
   ctx->refused |= *(uint32_t *)(s.encode + layout.envelope_status) != HK_AGX3_LEAF_SUCCESS;
}

/* hk_update_batched() */
static void
m5_update(struct context *ctx, const struct input *in, const struct as *src,
          const struct as *dst)
{
   if (src->base == dst->base && !in->indirect && in->leaves &&
       in->type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
      m5_update_direct(ctx, in, dst);
      return;
   }
   struct hk_agx3_as_layout layout;
   assert(hk_agx3_as_layout_init(in->leaves, &layout));
   const struct scratch s = make_scratch(ctx, in, layout.encode_bytes);
   if (!in->leaves) {
      m5_build(ctx, in, &s, dst, &layout);
      return;
   }
   const uint64_t encode = va(ctx, s.encode);
   struct hk_m5_refit_args phase, *refit = reserve(ctx, sizeof(*refit), 8);
   m5_refit(ctx, in, &s, &layout, src, dst, HK_M5_REFIT_PREPARE, &phase);
   build_leaves(ctx, M5, in, &s);
   m5_refit(ctx, in, &s, &layout, src, dst, HK_M5_REFIT_REFIT, refit);
   const struct hk_m5_envelope_args envelope = {
      .jobs = refit->plan_envelope, .status = encode + layout.envelope_status,
      .job_count = 1, .refits = va(ctx, refit),
   };
   dispatch(ctx, M5_ENVELOPE, &envelope, sizeof(envelope), 1);
   const struct hk_agx3_leaf_args nodes = {
      .jobs = refit->plan_jobs, .status = encode + layout.node_status,
      .job_count = layout.node_bound, .counts = refit->plan_state,
   };
   dispatch(ctx, M5_NODE, &nodes, sizeof(nodes),
            DIV_ROUND_UP(layout.node_bound, HK_AGX3_NODE_JOBS_PER_GROUP));
   if (src->base != dst->base)
      m5_refit(ctx, in, &s, &layout, src, dst, HK_M5_REFIT_COPY, &phase);
   submit(ctx);
   ctx->refused |= *(uint32_t *)(s.encode + layout.envelope_status) != HK_AGX3_LEAF_SUCCESS;
}

static struct as
build(struct context *ctx, enum format format, VkGeometryTypeKHR type,
      const struct counts *counts, float shift)
{
   const struct input in = make_input(ctx, type, counts, shift);
   const struct as as = make_as(ctx, format, type, in.leaves);
   struct hk_agx3_as_layout layout = {0};
   if (format != SOFT)
      assert(format == GEN1 ? hk_gen1_as_layout_init(in.leaves, &layout)
                            : hk_agx3_as_layout_init(in.leaves, &layout));
   const struct scratch s = make_scratch(ctx, &in, layout.encode_bytes);
   build_leaves(ctx, format, &in, &s);
   submit(ctx);
   build_tree(&in, &s);
   if (format == SOFT)
      soft_build(ctx, &in, &s, &as);
   else if (format == GEN1)
      gen1_build(ctx, &in, &s, &as, &layout);
   else
      m5_build(ctx, &in, &s, &as, &layout);
   submit(ctx);
   return as;
}

/* Update `src`, in place or into a structure with the size that the counts of
 * the update ask for. */
static struct as
update(struct context *ctx, enum format format, VkGeometryTypeKHR type,
       const struct counts *counts, float shift, const struct as *src, bool in_place)
{
   const struct input in = make_input(ctx, type, counts, shift);
   const struct as dst = in_place ? *src : make_as(ctx, format, type, in.leaves);
   if (format == SOFT)
      soft_update(ctx, &in, src, &dst);
   else if (format == GEN1)
      gen1_update(ctx, &in, src, &dst);
   else
      m5_update(ctx, &in, src, &dst);
   return dst;
}

static bool
box_is(const struct vk_aabb *box, const float lo[3], const float hi[3])
{
   const float *b = (const float *)box;
   for (unsigned a = 0; a < 3; ++a) {
      /* Boxes can only be larger, by a rounding step. */
      if (!(b[a] <= lo[a] && b[a] > lo[a] - 0.01f && b[a + 3] >= hi[a] &&
            b[a + 3] < hi[a] + 0.01f))
         return false;
   }
   return true;
}

/* Everything a ray can reach from a node of a software structure: each
 * primitive once, where it should be, in boxes that fit. */
static bool
check_soft_node(const struct as *as, VkGeometryTypeKHR type, const struct counts *counts,
                float shift, uint32_t reference, unsigned depth,
                bool seen[GEOMETRIES][MAX_PRIMITIVES], float lo[3], float hi[3])
{
   const uint32_t offset = reference & ~3u, kind = reference & 3u;
   if (offset < sizeof(struct hk_bvh_header) || offset + 64 > as->size + GUARD_BYTES ||
       depth > MAX_PRIMITIVES)
      return false;
   if (kind != hk_bvh_node_internal) {
      const bool triangles = type == VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      const struct hk_bvh_triangle_node *tri = (void *)(as->base + offset);
      const struct hk_bvh_aabb_node *aabb = (void *)(as->base + offset);
      const uint32_t p = triangles ? tri->primitive_id : aabb->primitive_id;
      const uint32_t id = triangles ? tri->geometry_id_and_flags
                                    : aabb->geometry_id_and_flags;
      const uint32_t g = id & ~VK_GEOMETRY_OPAQUE;
      if (kind != (triangles ? hk_bvh_node_triangle : hk_bvh_node_aabb) ||
          g >= GEOMETRIES || p >= counts->real[g] || seen[g][p] ||
          id != (g | (g == 1 ? VK_GEOMETRY_OPAQUE : 0)))
         return false;
      seen[g][p] = true;
      primitive_box(g, p, shift, lo, hi);
      float want[3][3];
      primitive_triangle(g, p, shift, want);
      return triangles ? !memcmp(tri->coords, want, sizeof(want))
                       : box_is(&aabb->bounds, lo, hi);
   }
   const struct hk_bvh_box_node *node = (void *)(as->base + offset);
   for (unsigned a = 0; a < 3; ++a) {
      lo[a] = INFINITY;
      hi[a] = -INFINITY;
   }
   for (unsigned c = 0; c < 2; ++c) {
      float child_lo[3], child_hi[3];
      if (node->children[c] == HK_BVH_INVALID_NODE)
         continue;
      if (!check_soft_node(as, type, counts, shift, node->children[c], depth + 1, seen,
                           child_lo, child_hi) ||
          !box_is(&node->bounds[c], child_lo, child_hi))
         return false;
      for (unsigned a = 0; a < 3; ++a) {
         lo[a] = fminf(lo[a], child_lo[a]);
         hi[a] = fmaxf(hi[a], child_hi[a]);
      }
   }
   return true;
}

static bool
check_soft(const struct as *as, VkGeometryTypeKHR type, const struct counts *counts,
           float shift)
{
   const struct hk_bvh_header *header = (void *)as->base;
   bool seen[GEOMETRIES][MAX_PRIMITIVES] = {0};
   float lo[3], hi[3];
   if (header->compacted_size > as->size ||
       !check_soft_node(as, type, counts, shift, HK_BVH_ROOT_NODE, 0, seen, lo, hi))
      return false;
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      for (uint32_t p = 0; p < counts->real[g]; ++p) {
         if (!seen[g][p])
            return false;
      }
   }
   return !sum(counts->real) || box_is(&header->bounds, lo, hi);
}

static uint64_t
native_image_bytes(enum format format, const struct as *as)
{
   uint64_t bytes = format == GEN1 ? as->metadata->image_bytes
                                   : ((uint64_t *)as->image)[9];
   return bytes ? bytes : LIBAGX_M5_AS_EMPTY_IMAGE_BYTES;
}

/* The native image, but for its own address in word 18. */
static bool
same_image(enum format format, const struct as *as, const uint64_t *want,
           uint64_t want_bytes)
{
   const uint64_t *image = (uint64_t *)as->image;
   return native_image_bytes(format, as) == want_bytes &&
          !memcmp(image, want, 18 * 8) &&
          (image[18] == 0 || want[18] != 0) &&
          !memcmp(image + 19, want + 19, want_bytes - 19 * 8);
}

static bool
guard_kept(const struct as *as)
{
   for (unsigned i = 0; i < GUARD_BYTES; ++i) {
      if (as->base[as->size + i] != POISON)
         return false;
   }
   return true;
}

enum { DIRECT, KINDS = 4 };

/* A direct build, an indirect one without spare primitives, and two with some
 * in different geometries. */
static struct counts
make_counts(const uint32_t real[GEOMETRIES], unsigned kind)
{
   static const uint32_t spare[KINDS][GEOMETRIES] = {
      {0, 0, 0}, {0, 0, 0}, {7, 1, 0}, {0, 20, 3},
   };
   struct counts counts = {.indirect = kind != DIRECT};
   for (unsigned g = 0; g < GEOMETRIES; ++g) {
      counts.real[g] = real[g];
      counts.max[g] = real[g] + spare[kind][g];
   }
   return counts;
}

static const char *
describe(const struct counts *counts, char text[64])
{
   if (counts->indirect)
      snprintf(text, 64, "indirect {%u, %u, %u}", counts->max[0], counts->max[1],
               counts->max[2]);
   else
      snprintf(text, 64, "direct");
   return text;
}

int
main(int argc, char **argv)
{
   struct context ctx = {0};
   setvbuf(stdout, NULL, _IOLBF, BUFSIZ);
   if (!init(&ctx)) {
      puts("Skipping: no Vulkan CPU device with the required features");
      return 77;
   }

   static const uint32_t reals[][GEOMETRIES] = {
      {5, 0, 9}, {1, 2, 0}, {0, 30, 47}, {17, 8, 1}, {0, 0, 1}, {0, 0, 0},
   };
   static const VkGeometryTypeKHR types[] = {
      VK_GEOMETRY_TYPE_TRIANGLES_KHR, VK_GEOMETRY_TYPE_AABBS_KHR,
   };
   enum { STEPS = 3 }; /* the build and two updates */
   static const float shifts[STEPS] = {0, 8, 24};
   unsigned total = 0, failed = 0;

   for (unsigned format = SOFT; format < (ctx.native ? FORMATS : GEN1); ++format) {
      if (argc > 1 && strcmp(argv[1], format_names[format]))
         continue;
      unsigned format_total = 0, format_failed = 0;
      for (unsigned c = 0; c < ARRAY_SIZE(reals) * ARRAY_SIZE(types); ++c) {
         const uint32_t *real = reals[c / 2];
         const VkGeometryTypeKHR type = types[c % 2];

         /* Direct builds from the vertices of every step. */
         uint64_t *want[STEPS] = {0}, want_bytes[STEPS] = {0};
         for (unsigned step = 0; format != SOFT && step < STEPS; ++step) {
            const struct counts counts = make_counts(real, DIRECT);
            reset(&ctx);
            const struct as as = build(&ctx, format, type, &counts, shifts[step]);
            want_bytes[step] = native_image_bytes(format, &as);
            assert(want_bytes[step] <= as.size);
            want[step] = malloc(want_bytes[step]);
            assert(want[step]);
            memcpy(want[step], as.image, want_bytes[step]);
         }

         for (unsigned k = 0; k < KINDS * KINDS * 2; ++k) {
            const unsigned kinds[STEPS] = {k / 2 % KINDS, k / 2 / KINDS, k % KINDS};
            const bool in_place = k & 1;
            struct counts counts[STEPS];
            for (unsigned step = 0; step < STEPS; ++step)
               counts[step] = make_counts(real, kinds[step]);
            struct as as = {0}, source;
            const char *problem = NULL;
            unsigned step = 0;
            reset(&ctx);
            for (; step < STEPS; ++step) {
               source = as;
               as = step ? update(&ctx, format, type, &counts[step], shifts[step],
                                  &source, step == 2 || in_place)
                         : build(&ctx, format, type, &counts[step], shifts[step]);
               const bool right =
                  format == SOFT ? check_soft(&as, type, &counts[step], shifts[step])
                                 : same_image(format, &as, want[step], want_bytes[step]);
               problem = ctx.refused ? "is refused"
                         : !right    ? "is wrong"
                         : !guard_kept(&as) ? "writes past the structure" : NULL;
               if (problem)
                  break;
            }

            static const char *const steps[STEPS] = {"build", "update", "second update"};
            ++format_total;
            if (!problem)
               continue;
            char text[STEPS][64];
            ++format_failed;
            printf("FAIL %s, %s, primitives {%u, %u, %u}: %s build, %s update %s, then %s "
                   "update: the %s %s\n", format_names[format],
                   type == VK_GEOMETRY_TYPE_AABBS_KHR ? "boxes" : "triangles",
                   real[0], real[1], real[2], describe(&counts[0], text[0]),
                   describe(&counts[1], text[1]),
                   in_place ? "in place" : "into another structure",
                   describe(&counts[2], text[2]), steps[step], problem);
         }
         for (unsigned step = 0; step < STEPS; ++step)
            free(want[step]);
      }
      printf("%s: %u of %u sequences of a build and two updates failed\n",
             format_names[format], format_failed, format_total);
      total += format_total;
      failed += format_failed;
   }
   fini(&ctx);
   if (!total) {
      puts("Skipping: these shaders need eight lanes");
      return 77;
   }
   return failed != 0;
}
