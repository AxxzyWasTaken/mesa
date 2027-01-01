/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run every shader that turns the bounds of a bottom level into those of its
 * instances, and those that sort leaves by the centers of their bounds, on a
 * Vulkan CPU device. Finite bounds must survive wherever they are: neither the
 * sum of two of them nor their difference has to fit float32. An instance that
 * does not fit stays with infinite bounds, on the side that does not fit only,
 * unless the encoder cannot take those: then only that instance may be lost.
 *
 * Every row is checked before the test fails, so its output lists all of the
 * rows that a change breaks.
 */

#undef NDEBUG
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libagx/agx3c_as_metadata.h"
#include "util/macros.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"
#include <vulkan/vulkan.h>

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
static const uint32_t leaf_morton_spv[] = {
#include "vulkan/runtime/bvh/leaf_morton_32.spv.h"
};
static const uint32_t gen1_leaf_morton_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_morton.spv.h"
};
static const uint32_t m5_leaf_morton_spv[] = {
#include "bvh/hk_agx3c_leaf_morton.spv.h"
};
static const uint32_t gen1_leaf_spv[] = {
#include "bvh/hk_agx3_gen1_batch_build_leaf.spv.h"
};
static const uint32_t m5_leaf_spv[] = {
#include "bvh/hk_agx3_batch_build_leaf.spv.h"
};
static const uint32_t gen1_range_leaf_spv[] = {
#include "bvh/hk_agx3_gen1_range_batch_build_leaf.spv.h"
};
static const uint32_t m5_range_leaf_spv[] = {
#include "bvh/hk_agx3_range_batch_build_leaf.spv.h"
};
static const uint32_t soft_range_leaf_spv[] = {
#include "bvh/hk_soft_range_batch_build_leaf.spv.h"
};
static const uint32_t sort_32_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_32.spv.h"
};
static const uint32_t sort_64_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_64.spv.h"
};
static const uint32_t sort_packed64_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_packed64.spv.h"
};

enum pipe {
   LEAF, LEAF_MORTON, GEN1_LEAF_MORTON, M5_LEAF_MORTON,
   GEN1_LEAF, M5_LEAF, GEN1_RANGE_LEAF, M5_RANGE_LEAF, SOFT_RANGE_LEAF,
   SORT_32, SORT_64, SORT_PACKED64,
   PIPE_COUNT,
};
#define LEAF_PIPE_COUNT (SOFT_RANGE_LEAF + 1)

/* Whether a shader generates leaves and sorts them in one workgroup. */
static bool
is_fused(enum pipe pipe)
{
   return pipe == LEAF_MORTON || pipe == GEN1_LEAF_MORTON ||
          pipe == M5_LEAF_MORTON;
}

static bool
is_range_batch(enum pipe pipe)
{
   return pipe == GEN1_RANGE_LEAF || pipe == M5_RANGE_LEAF ||
          pipe == SOFT_RANGE_LEAF;
}

static const struct {
   const char *name;
   const uint32_t *code;
   size_t size;
} shaders[PIPE_COUNT] = {
   [LEAF] = {"leaf", leaf_spv, sizeof(leaf_spv)},
   [LEAF_MORTON] = {"fused leaf and sort", leaf_morton_spv, sizeof(leaf_morton_spv)},
   [GEN1_LEAF_MORTON] = {"Gen1 fused leaf and sort", gen1_leaf_morton_spv,
                         sizeof(gen1_leaf_morton_spv)},
   [M5_LEAF_MORTON] = {"M5 fused leaf and sort", m5_leaf_morton_spv,
                       sizeof(m5_leaf_morton_spv)},
   [GEN1_LEAF] = {"Gen1 batched leaf", gen1_leaf_spv, sizeof(gen1_leaf_spv)},
   [M5_LEAF] = {"M5 batched leaf", m5_leaf_spv, sizeof(m5_leaf_spv)},
   [GEN1_RANGE_LEAF] = {"Gen1 range batched leaf", gen1_range_leaf_spv,
                        sizeof(gen1_range_leaf_spv)},
   [M5_RANGE_LEAF] = {"M5 range batched leaf", m5_range_leaf_spv,
                      sizeof(m5_range_leaf_spv)},
   [SOFT_RANGE_LEAF] = {"software range batched leaf", soft_range_leaf_spv,
                        sizeof(soft_range_leaf_spv)},
   [SORT_32] = {"32-bit sort", sort_32_spv, sizeof(sort_32_spv)},
   [SORT_64] = {"64-bit sort", sort_64_spv, sizeof(sort_64_spv)},
   [SORT_PACKED64] = {"packed sort", sort_packed64_spv, sizeof(sort_packed64_spv)},
};

enum {
   LEAVES = 64, /* a multiple of every subgroup size */
   BLAS_BYTES = LIBAGX_M5_AS_IMAGE_ALIGN,
   BLAS_BOUNDS = 0x50,
   ARENA_BYTES = 1024 * 1024,
};

struct leaf_task { /* hk_leaf_task */
   struct leaf_args leaf;
   uint32_t first, count;
};
static_assert(sizeof(struct leaf_task) == 96, "leaf task ABI");

struct leaf_geom_task { /* hk_leaf_geom_task */
   struct leaf_args leaf;
   uint32_t count, pad;
};
static_assert(sizeof(struct leaf_geom_task) == 96, "leaf geom task ABI");

struct leaf_range_batch_consts {
   uint64_t tasks, group_ends;
   uint32_t task_count, base_group;
};
static_assert(sizeof(struct leaf_range_batch_consts) == 24, "leaf range batch ABI");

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
   VkPipeline pipeline;
   enum pipe pipeline_pipe;
   uint32_t pipeline_flags;
   uint32_t lanes;
   uint8_t *map;
   uint64_t address;
   size_t used;
};

static unsigned failures;

static void PRINTFLIKE(2, 3)
check(bool ok, const char *format, ...)
{
   if (ok)
      return;
   ++failures;
   va_list args;
   va_start(args, format);
   fputs("FAIL ", stderr);
   vfprintf(stderr, format, args);
   fputc('\n', stderr);
   va_end(args);
}

static bool
select_device(struct context *ctx, uint32_t *family)
{
   VkPhysicalDevice devices[16];
   uint32_t count = ARRAY_SIZE(devices);
   if (vkEnumeratePhysicalDevices(ctx->instance, &count, devices) < 0)
      return false;

   const VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
   for (uint32_t i = 0; i < count; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          subgroup.subgroupSize > LEAVES)
         continue;

      VkQueueFamilyProperties queues[8];
      uint32_t queue_count = ARRAY_SIZE(queues);
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, queues);
      for (uint32_t q = 0; q < queue_count; ++q) {
         if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = q;
            ctx->physical = devices[i];
            ctx->lanes = subgroup.subgroupSize;
            printf("Executing on %s, %u lanes\n", props.properties.deviceName, ctx->lanes);
            return true;
         }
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
   const VkInstanceCreateInfo instance = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&instance, NULL, &ctx->instance) != VK_SUCCESS)
      return false;

   /* Enable what the device has, after checking what the shaders need. */
   VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR shared = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &shared,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11,
   };
   uint32_t family = 0;
   bool found = select_device(ctx, &family);
   if (found) {
      vkGetPhysicalDeviceFeatures2(ctx->physical, &features);
      found = features.features.shaderInt16 && features.features.shaderInt64 &&
              f11.storageBuffer16BitAccess && f12.storageBuffer8BitAccess &&
              f12.shaderFloat16 && f12.shaderInt8 && f12.bufferDeviceAddress &&
              f12.scalarBlockLayout && f12.vulkanMemoryModel &&
              f12.vulkanMemoryModelDeviceScope && shared.workgroupMemoryExplicitLayout;
   }
   if (!found) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
   };
   const char *const extension = VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME;
   const VkDeviceCreateInfo device = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
      .enabledExtensionCount = 1, .ppEnabledExtensionNames = &extension,
   };
   VK_OK(vkCreateDevice(ctx->physical, &device, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pool = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pool, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo cmd = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &cmd, &ctx->cmd));

   const VkBufferCreateInfo buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &buffer, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties memory;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &memory);
   const VkMemoryPropertyFlags coherent =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < memory.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (memory.memoryTypes[type].propertyFlags & coherent) != coherent))
      ++type;
   assert(type < memory.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags,
      .allocationSize = req.size, .memoryTypeIndex = type,
   };
   VK_OK(vkAllocateMemory(ctx->device, &alloc, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   void *map;
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, VK_WHOLE_SIZE, 0, &map));
   ctx->map = map;
   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &address);
   assert(ctx->address);

   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 128,
   };
   const VkPipelineLayoutCreateInfo layout = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &push,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &layout, NULL, &ctx->layout));
   return true;
}

static void
fini(struct context *ctx)
{
   vkDestroyPipeline(ctx->device, ctx->pipeline, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

/* Zeroed memory of the arena, aligned by GPU address. */
static void *
alloc_arena(struct context *ctx, size_t bytes, size_t align, uint64_t *gpu)
{
   *gpu = ALIGN_POT(ctx->address + ctx->used, align);
   const size_t offset = *gpu - ctx->address;
   assert(offset + bytes <= ARENA_BYTES);
   ctx->used = offset + bytes;
   return memset(ctx->map + offset, 0, bytes);
}

/* Keep the last specialization for the many independent bounds cases.
 * The context's device, layout and subgroup size are fixed. run() waits for
 * each dispatch, so replacing the pipeline cannot race submitted work. */
static VkPipeline
get_pipeline(struct context *ctx, enum pipe pipe, uint32_t build_flags)
{
   if (ctx->pipeline && ctx->pipeline_pipe == pipe &&
       ctx->pipeline_flags == build_flags)
      return ctx->pipeline;

   vkDestroyPipeline(ctx->device, ctx->pipeline, NULL);
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = shaders[pipe].size, .pCode = shaders[pipe].code,
   };
   VkShaderModule module;
   VK_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module));
   const uint32_t values[] = {ctx->lanes, BLAS_BOUNDS, build_flags, 0, LEAVES, 1};
   const VkSpecializationMapEntry entries[] = {
      {SUBGROUP_SIZE_ID, 0, 4}, {BVH_BOUNDS_OFFSET_ID, 4, 4},
      {BUILD_FLAGS_ID, 8, 4}, {ROOT_FLAGS_OFFSET_ID, 12, 4},
      {MORTON_SORT_WORKGROUP_SIZE_ID, 16, 4}, {MORTON_SORT_KVS_PER_THREAD_ID, 20, 4},
   };
   const VkSpecializationInfo special = {
      ARRAY_SIZE(entries), entries, sizeof(values), values,
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
         .pSpecializationInfo = &special,
      },
      .layout = ctx->layout,
   };
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                  &ctx->pipeline));
   vkDestroyShaderModule(ctx->device, module, NULL);
   ctx->pipeline_pipe = pipe;
   ctx->pipeline_flags = build_flags;
   return ctx->pipeline;
}

/* One dispatch of a shader, specialized as vk_get_bvh_build_pipeline_spv(). */
static void
run(struct context *ctx, enum pipe pipe, uint32_t build_flags, const void *push,
    size_t push_size, uint32_t groups)
{
   VkPipeline pipeline = get_pipeline(ctx, pipe, build_flags);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &begin));
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
   vkCmdDispatch(ctx->cmd, groups, 1, 1);
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

/* Generate the leaves of one geometry. */
static void
build_leaves(struct context *ctx, enum pipe pipe, uint32_t build_flags,
             const struct vk_bvh_geometry_data *geom, uint64_t ir, uint64_t header,
             uint64_t ids)
{
   const uint32_t groups = LEAVES / ctx->lanes;
   const struct leaf_args leaf = {
      .bvh = ir, .header = header, .ids = ids, .geom_data = *geom,
   };
   if (pipe == LEAF) {
      run(ctx, pipe, build_flags, &leaf, sizeof(leaf), groups);
   } else if (is_fused(pipe)) {
      const struct leaf_morton_args args = {
         .bvh = ir, .header = header, .ids_dst = ids, .geom_data = *geom,
         .leaf_count = LEAVES,
      };
      run(ctx, pipe, build_flags, &args, sizeof(args), 1);
   } else if (is_range_batch(pipe)) {
      const uint32_t half_groups = groups / 2;
      const uint32_t task_count = half_groups > 0 ? 2 : 1;
      uint64_t tasks_gpu, ends_gpu = 0;
      struct leaf_geom_task *tasks =
         alloc_arena(ctx, task_count * sizeof(*tasks), 8, &tasks_gpu);
      if (task_count == 1) {
         tasks[0] = (struct leaf_geom_task){leaf, LEAVES, 0};
      } else {
         const uint32_t first_count = half_groups * ctx->lanes;
         struct leaf_args leaf2 = leaf;
         leaf2.geom_data.first_id += first_count;
         leaf2.geom_data.data += (uint64_t)first_count * leaf.geom_data.stride;
         tasks[0] = (struct leaf_geom_task){leaf, first_count, 0};
         tasks[1] = (struct leaf_geom_task){leaf2, LEAVES - first_count, 0};
         uint32_t *ends = alloc_arena(ctx, 2 * sizeof(*ends), 4, &ends_gpu);
         ends[0] = half_groups;
         ends[1] = groups;
      }
      const struct leaf_range_batch_consts push = {
         .tasks = tasks_gpu, .group_ends = ends_gpu,
         .task_count = task_count, .base_group = 0,
      };
      run(ctx, pipe, build_flags, &push, sizeof(push), groups);
   } else {
      uint64_t tasks_gpu;
      struct leaf_task *tasks = alloc_arena(ctx, groups * sizeof(*tasks), 8, &tasks_gpu);
      for (uint32_t t = 0; t < groups; ++t)
         tasks[t] = (struct leaf_task){leaf, t * ctx->lanes, ctx->lanes};
      /* The Gen1 shader also takes whether there is a single geometry. */
      const uint64_t push[2] = {tasks_gpu, 0};
      run(ctx, pipe, build_flags, push, pipe == M5_LEAF ? 8 : 16, groups);
   }
}

#define FAR   0x1p127f
#define FAR_1 0x1.000004p127f /* FAR + 0x1p105 */
#define TINY  0x1p-126f       /* FLT_MIN */

#define IDENTITY   {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}
#define MOVE(x)    {{1, 0, 0, x}, {0, 1, 0, 0}, {0, 0, 1, 0}}
#define SCALE(s)   {{s, 0, 0, 0}, {0, s, 0, 0}, {0, 0, s, 0}}
#define TURN(c, s) {{c, -(s), 0, 0}, {s, c, 0, 0}, {0, 0, 1, 0}}
#define STRETCH(s, x) {{s, 0, 0, x}, {0, 1, 0, 0}, {0, 0, 1, 0}}

static const struct row {
   const char *name;
   float lo[3], hi[3];
   VkTransformMatrixKHR transform;
   bool nan;      /* a bound of the instance is NaN */
   bool infinite; /* a bound or the origin of the instance is not finite */
   bool null, masked;
} rows[] = {
   {"ordinary box", {-1, 2, 3}, {1, 4, 5}, {IDENTITY}},
   {"moved box", {-1, 2, 3}, {1, 4, 5}, {MOVE(100)}},
   {"near box, 2^105 wide", {0, 0, 0}, {0x1p105f, 1, 1}, {IDENTITY}},
   {"far along x", {FAR, 0, 0}, {FAR_1, 1, 1}, {IDENTITY}},
   {"far along y", {0, FAR, 0}, {1, FAR_1, 1}, {IDENTITY}},
   {"far along z", {0, 0, FAR}, {1, 1, FAR_1}, {IDENTITY}},
   {"far along -x", {-FAR_1, 0, 0}, {-FAR, 1, 1}, {IDENTITY}},
   {"far along every axis", {FAR, -FAR_1, FAR}, {FAR_1, -FAR, FAR_1}, {IDENTITY}},
   {"far plane", {FAR, 0, 0}, {FAR, 1, 1}, {IDENTITY}},
   {"far point", {FAR, FAR, -FAR}, {FAR, FAR, -FAR}, {IDENTITY}},
   {"up to FLT_MAX", {FAR, 0, 0}, {FLT_MAX, 1, 1}, {IDENTITY}},
   {"down to -FLT_MAX", {-FLT_MAX, 0, 0}, {-FAR, 1, 1}, {IDENTITY}},
   {"plane at FLT_MAX", {FLT_MAX, 0, 0}, {FLT_MAX, 1, 1}, {IDENTITY}},
   {"across the origin", {-FAR / 2, 0, 0}, {FAR / 2, 1, 1}, {IDENTITY}},
   {"wider than FLT_MAX", {-FAR, 0, 0}, {FAR, 1, 1}, {IDENTITY}},
   {"every finite x", {-FLT_MAX, 0, 0}, {FLT_MAX, 1, 1}, {IDENTITY}},
   {"far, moved back", {FAR, 0, 0}, {FAR_1, 1, 1}, {MOVE(-FAR)}},
   {"far, shrunk", {FAR, 0, 0}, {FAR_1, 1, 1}, {SCALE(0x1p-100f)}},
   {"far, a quarter turn", {FAR, 0, 0}, {FAR_1, 1, 1}, {TURN(0, 1)}},
   {"smallest normal box", {TINY, TINY, TINY}, {3 * TINY, 3 * TINY, 3 * TINY}, {IDENTITY}},
   {"smallest normal point", {TINY, TINY, TINY}, {TINY, TINY, TINY}, {IDENTITY}},
   {"empty bottom level", {NAN, NAN, NAN}, {NAN, NAN, NAN}, {MOVE(7)}, .nan = true},
   {"inside out bottom level", {INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY},
    {{{1, 1, 1, 7}, {-1, 1, 1, 0}, {-1, -1, 1, 0}}}, .nan = true},
   {"infinite box", {FAR, 0, 0}, {INFINITY, 1, 1}, {MOVE(7)}, .nan = true, .infinite = true},
   /* No ray reaches these, whose near face is out of range as well. */
   {"scaled past FLT_MAX", {FAR / 2, 0, 0}, {0.75f * FAR, 1, 1}, {STRETCH(4, 3e38f)},
    .infinite = true},
   {"far, scaled past FLT_MAX", {FAR, 0, 0}, {FAR_1, 1, 1}, {STRETCH(2, 0)}, .infinite = true},
   {"far, scaled past -FLT_MAX", {FAR, 0, 0}, {FAR_1, 1, 1}, {STRETCH(-2, -3e38f)},
    .infinite = true},
   {"infinitely far", {0, 0, 0}, {1, 1, 1}, {MOVE(INFINITY)}, .infinite = true},
   /* Rays do hit these, wherever they start. */
   {"scaled past both ends", {-FAR / 2, 0, 0}, {FAR / 2, 1, 1}, {STRETCH(8, 0)}, .infinite = true},
   {"turned past both ends", {-3e38f, -3e38f, -3e38f}, {3e38f, 3e38f, 3e38f},
    {TURN(0.70710678f, 0.70710678f)}, .infinite = true},
   /* Rays hit these from their side that is in range on. The center and the size
    * both overflow in some, and only the center in others. */
   {"scaled past one end", {0, 0, 0}, {FAR / 2, 1, 1}, {STRETCH(8, 0)}, .infinite = true},
   {"mirrored past one end", {0, 0, 0}, {FAR / 2, 1, 1}, {STRETCH(-8, 0)}, .infinite = true},
   {"scaled past one end, moved", {0, 0, 0}, {FAR / 2, 1, 1}, {STRETCH(8, -5)}, .infinite = true},
   {"turned past one end", {0, 0, 0}, {FAR, FAR, 1}, {TURN(2, 2)}, .infinite = true},
   {"far, scaled past one end", {FAR / 2, 0, 0}, {FLT_MAX, 1, 1}, {STRETCH(2, 0)},
    .infinite = true},
   {"far, mirrored past one end", {FAR / 2, 0, 0}, {FLT_MAX, 1, 1}, {STRETCH(-2, 0)},
    .infinite = true},
   {"far, scaled past one end, moved back", {FAR, 0, 0}, {FLT_MAX, 1, 1}, {STRETCH(2, -FAR)},
    .infinite = true},
   /* This is in range on every axis. Only the terms of its x are not. */
   {"far, turned back", {FAR, FAR, 0}, {FAR_1, FAR_1, 1},
    {{{2, -2, 0, 0}, {0, 0, 1, 0}, {0x1p-100f, 0, 0, 0}}}},
   /* These transforms are invalid, but must not cost the other instances. */
   {"infinitely large", {0, 0, 0}, {1, 1, 1}, {SCALE(INFINITY)}, .nan = true, .infinite = true},
   {"nowhere", {0, 0, 0}, {1, 1, 1}, {MOVE(NAN)}, .nan = true, .infinite = true},
   {"masked far box", {FAR, 0, 0}, {FAR_1, 1, 1}, {IDENTITY}, .masked = true},
   {"null reference", {0, 0, 0}, {1, 1, 1}, {IDENTITY}, .null = true},
};
static_assert(ARRAY_SIZE(rows) <= LEAVES, "a leaf per row");

/* What does not fit float32 is infinite. */
static double
to_float32_range(double x)
{
   return fabs(x) <= FLT_MAX ? x : copysign(INFINITY, x);
}

/* The bounds must hold the transformed box, and be as tight as rounding of the
 * center and the size allows. An instance that stays although it has no bounds is
 * a point: at zero if it is out of range, and at its origin otherwise. */
static void
check_bounds(const char *shader, const struct row *row, bool out_of_range, const float got[6])
{
   for (unsigned a = 0; a < 3; ++a) {
      const float *m = row->transform.matrix[a];
      double lo = out_of_range ? 0 : m[3], hi = lo;
      for (unsigned k = 0; k < 3 && !row->nan && !out_of_range; ++k) {
         const double p = (double)m[k] * row->lo[k], q = (double)m[k] * row->hi[k];
         lo += fmin(p, q);
         hi += fmax(p, q);
      }
      const double size = fmax(fabs(lo), fabs(hi)), error = isfinite(size) ? 0x1p-23 * size : 0;
      lo = to_float32_range(lo);
      hi = to_float32_range(hi);
      /* None of these hold for NaN. */
      const bool ok = got[a] <= lo && got[a + 3] >= hi && got[a] >= lo - error &&
                      got[a + 3] <= hi + error;
      check(ok, "%s: %s: axis %u is %a..%a, not %a..%a", shader, row->name, a, got[a],
            got[a + 3], lo, hi);
      if (!ok)
         break;
   }
}

static void
init_scene_bounds(struct vk_ir_header *header)
{
   for (unsigned a = 0; a < 3; ++a) {
      header->min_bounds[a] = INT32_MAX;
      header->max_bounds[a] = INT32_MIN;
   }
}

static void
check_scene_bounds(const char *shader, const char *scene, const struct vk_ir_header *header,
                   const float want[6])
{
   for (unsigned a = 0; a < 6; ++a) {
      /* As from_emulated_float(). */
      const int32_t emulated = a < 3 ? header->min_bounds[a] : header->max_bounds[a - 3];
      const uint32_t bits = emulated < 0 ? 0x80000000u - (uint32_t)emulated : (uint32_t)emulated;
      float got;
      memcpy(&got, &bits, sizeof(got));
      check(got == want[a], "%s: %s: the scene's %s bound on axis %u is %a, not %a", shader,
            scene, a < 3 ? "lower" : "upper", a % 3, got, want[a]);
   }
}

static void
name_build(char *name, size_t size, enum pipe pipe, uint32_t build_flags)
{
   snprintf(name, size, "%s%s%s", shaders[pipe].name,
            build_flags & VK_BUILD_FLAG_ALWAYS_ACTIVE ? ", updatable" : "",
            build_flags & VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS ? ", finite" : "");
}

static void
test_instances(struct context *ctx, enum pipe pipe, uint32_t build_flags)
{
   const bool always_active = build_flags & VK_BUILD_FLAG_ALWAYS_ACTIVE;
   const bool finite = build_flags & VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS;
   char name[64];
   name_build(name, sizeof(name), pipe, build_flags);
   ctx->used = 0;
   uint64_t blas_gpu, instances_gpu, ir_gpu, header_gpu, ids_gpu;
   uint8_t *blas = alloc_arena(ctx, LEAVES * BLAS_BYTES, BLAS_BYTES, &blas_gpu);
   VkAccelerationStructureInstanceKHR *instances =
      alloc_arena(ctx, LEAVES * sizeof(*instances), 16, &instances_gpu);
   struct vk_ir_instance_node *ir = alloc_arena(ctx, LEAVES * sizeof(*ir), 8, &ir_gpu);
   struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 8, &header_gpu);
   struct key32_id_pair *ids = alloc_arena(ctx, LEAVES * sizeof(*ids), 8, &ids_gpu);

   for (uint32_t i = 0; i < ARRAY_SIZE(rows); ++i) {
      memcpy(blas + i * BLAS_BYTES + BLAS_BOUNDS, rows[i].lo, 12);
      memcpy(blas + i * BLAS_BYTES + BLAS_BOUNDS + 12, rows[i].hi, 12);
      instances[i] = (VkAccelerationStructureInstanceKHR){
         .transform = rows[i].transform, .mask = rows[i].masked ? 0 : 0xff,
         .accelerationStructureReference = rows[i].null ? 0 : blas_gpu + i * BLAS_BYTES,
      };
   }
   init_scene_bounds(header);

   const struct vk_bvh_geometry_data geom = {
      .data = instances_gpu, .geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .stride = sizeof(*instances),
   };
   build_leaves(ctx, pipe, build_flags, &geom, ir_gpu, header_gpu, ids_gpu);

   bool found[LEAVES] = {false};
   for (uint32_t i = 0; i < LEAVES; ++i) {
      const uint32_t id = is_fused(pipe) ? ids[i].id : ((uint32_t *)ids)[i];
      if (id == VK_BVH_INVALID_NODE)
         continue;
      const uint32_t leaf = (id & ~3u) / sizeof(*ir);
      assert((id & 3u) == vk_ir_node_instance && leaf < LEAVES && !found[leaf]);
      found[leaf] = true;
   }

   uint32_t active = 0;
   float scene[6] = {INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
   for (uint32_t i = 0; i < LEAVES; ++i) {
      const struct row *row = i < ARRAY_SIZE(rows) ? &rows[i] : NULL;
      const bool out_of_range = row && finite && row->infinite;
      const bool want = row && !row->null &&
                        (always_active || !(row->nan || row->masked || out_of_range));
      active += want;
      check(found[i] == want, "%s: %s is %sactive", name, row ? row->name : "padding",
            want ? "not " : "");
      if (!found[i] || !want)
         continue;
      /* A point at the origin of an invalid transform is not finite. */
      const float *m = row->transform.matrix[0], *bounds = (const float *)&ir[i].base.aabb;
      if (out_of_range || (isfinite(m[0]) && !isnan(m[3])))
         check_bounds(name, row, out_of_range, bounds);
      const uint32_t mask = ir[i].custom_instance_and_mask >> 24;
      const uint32_t want_mask = out_of_range || row->masked ? 0 : 0xff;
      check(mask == want_mask, "%s: %s has mask %#x, not %#x", name, row->name, mask, want_mask);
      for (unsigned a = 0; a < 3; ++a) {
         scene[a] = fminf(scene[a], bounds[a]);
         scene[a + 3] = fmaxf(scene[a + 3], bounds[a + 3]);
      }
   }
   check(header->active_leaf_count == active, "%s: %u leaves are active, not %u", name,
         header->active_leaf_count, active);
   if (finite) {
      for (unsigned a = 0; a < 6; ++a)
         check(isfinite(scene[a]), "%s: the leaves reach to %a", name, scene[a]);
      check_scene_bounds(name, "every row", header, scene);
   }
}

/* An ordinary box beside one that is scaled past FLT_MAX. If the bounds have to
 * be finite, a build that cannot be updated drops the scaled box, and only that.
 * An update can move a box out of range, but must keep its leaf. */
static void
test_scaled_neighbor(struct context *ctx, enum pipe pipe, uint32_t build_flags,
                     const char *scene, float lo, float hi, float scale)
{
   const bool updatable = build_flags & VK_BUILD_FLAG_ALWAYS_ACTIVE;
   const bool finite = build_flags & VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS;
   char name[64];
   name_build(name, sizeof(name), pipe, build_flags);
   ctx->used = 0;
   uint64_t blas_gpu, instances_gpu;
   uint8_t *blas = alloc_arena(ctx, 2 * BLAS_BYTES, BLAS_BYTES, &blas_gpu);
   VkAccelerationStructureInstanceKHR *instances =
      alloc_arena(ctx, LEAVES * sizeof(*instances), 16, &instances_gpu);
   const float boxes[2][6] = {{0, 0, 0, 1, 1, 1}, {lo, 0, 0, hi, 1, 1}};
   for (uint32_t i = 0; i < 2; ++i)
      memcpy(blas + i * BLAS_BYTES + BLAS_BOUNDS, boxes[i], sizeof(boxes[i]));
   const VkTransformMatrixKHR move = {MOVE(3)}, stretch = {STRETCH(scale, 0)};
   const struct vk_bvh_geometry_data geom = {
      .data = instances_gpu, .geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .stride = sizeof(*instances),
   };

   /* Build an updatable structure of two ordinary boxes before the update. */
   for (uint32_t pass = updatable ? 0 : 1; pass < 2; ++pass) {
      const bool scaled = pass == 1;
      instances[0] = (VkAccelerationStructureInstanceKHR){
         .transform = move, .mask = 0xff, .accelerationStructureReference = blas_gpu,
      };
      instances[1] = instances[0];
      if (scaled) {
         instances[1].transform = stretch;
         instances[1].accelerationStructureReference = blas_gpu + BLAS_BYTES;
      }

      uint64_t ir_gpu, header_gpu, ids_gpu;
      alloc_arena(ctx, LEAVES * sizeof(struct vk_ir_instance_node), 8, &ir_gpu);
      struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 8, &header_gpu);
      alloc_arena(ctx, LEAVES * sizeof(struct key32_id_pair), 8, &ids_gpu);
      init_scene_bounds(header);
      build_leaves(ctx, pipe, build_flags, &geom, ir_gpu, header_gpu, ids_gpu);

      const uint32_t active = scaled && finite && !updatable ? 1 : 2;
      check(header->active_leaf_count == active, "%s: %s: %u leaves are active, not %u", name,
            scene, header->active_leaf_count, active);
      float want[6] = {3, 0, 0, 4, 1, 1};
      if (scaled && !finite) {
         want[0] = fminf(want[0], to_float32_range((double)lo * scale));
         want[3] = fmaxf(want[3], to_float32_range((double)hi * scale));
      } else if (scaled && updatable) {
         want[0] = 0; /* where the leaf of the scaled box waits */
      }
      check_scene_bounds(name, scene, header, want);
   }
}

/* The Gen1 and M5 leaves bound a turned instance by the children of the root
 * node, whose boxes end at grid lines. The line above FLT_MAX is infinite. If the
 * instance is scaled up too, its upper sides in x and y are out of range, but its
 * lower ones are not. */
static void
test_turned_children(struct context *ctx, enum pipe pipe, float scale)
{
   char name[64];
   snprintf(name, sizeof(name), "%s, scaled by %g", shaders[pipe].name, scale);
   ctx->used = 0;
   uint64_t blas_gpu, instances_gpu, ir_gpu, header_gpu, ids_gpu;
   uint8_t *blas = alloc_arena(ctx, BLAS_BYTES, BLAS_BYTES, &blas_gpu);
   VkAccelerationStructureInstanceKHR *instances =
      alloc_arena(ctx, LEAVES * sizeof(*instances), 16, &instances_gpu);
   struct vk_ir_instance_node *ir = alloc_arena(ctx, LEAVES * sizeof(*ir), 8, &ir_gpu);
   struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 8, &header_gpu);
   /* A fused shader writes the key of a leaf after its ID. */
   uint32_t *ids = alloc_arena(ctx, LEAVES * sizeof(struct key32_id_pair), 8, &ids_gpu);

   /* Steps of 2^121 from 2^127 along x, and of 2^-10 from 0 along y and z. */
   uint32_t(*word)[2] = (void *)blas;
   word[0][0] = 248 << 8;
   word[1][0] = 0x7f00;
   word[4][0] = 117 << 8 | 117;
   word[7][0] = 2 << 3;
   static const uint32_t children[2][6] = {{0, 0, 0, 1, 1, 1}, {62, 0, 5, 64, 1, 6}};
   for (uint32_t c = 0; c < 2; ++c) {
      const uint32_t *q = children[c];
      word[c][1] = q[0] << 25 | q[1] << 18 | q[2] << 11 | q[3] << 4 | q[4] >> 3;
      word[c][0] |= (q[4] & 7) << 29 | q[5] << 22;
   }
   const float bounds[6] = {FAR, 0, 0, FLT_MAX, 0x1p-10f, 6 * 0x1p-10f};
   memcpy(blas + BLAS_BOUNDS, bounds, sizeof(bounds));

   const float turn = 0.70710678f * scale;
   instances[0] = (VkAccelerationStructureInstanceKHR){
      .transform = {TURN(turn, turn)}, .mask = 0xff,
      .accelerationStructureReference = blas_gpu,
   };
   const struct vk_bvh_geometry_data geom = {
      .data = instances_gpu, .geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .stride = sizeof(*instances),
   };
   build_leaves(ctx, pipe, 0, &geom, ir_gpu, header_gpu, ids_gpu);

   check(ids[0] == vk_ir_node_instance && header->active_leaf_count == 1,
         "%s: turned children: the instance is not active", name);
   const float *got = (const float *)&ir[0].base.aabb;
   for (unsigned a = 0; a < 3; ++a) {
      const double lo = a == 2 ? 0 : 0.7071 * scale * FAR;
      const double hi = to_float32_range(a == 2 ? bounds[5] : 0.7071 * scale * FLT_MAX);
      check(isfinite(got[a]) && isfinite(got[a + 3]) == isfinite(hi) && got[a] <= lo * 1.001 &&
            got[a + 3] >= hi, "%s: turned children: axis %u is %a..%a, not %a..%a", name, a,
            got[a], got[a + 3], lo, hi);
   }
}

/* Boxes in a row far from the origin, listed from the farthest to the nearest,
 * must be sorted from the nearest to the farthest. */
static void
test_sort(struct context *ctx, enum pipe pipe, const char *name, float first, float step)
{
   ctx->used = 0;
   uint64_t boxes_gpu, ir_gpu, header_gpu, ids_gpu, sorted_gpu, counts_gpu;
   VkAabbPositionsKHR *boxes = alloc_arena(ctx, LEAVES * sizeof(*boxes), 8, &boxes_gpu);
   struct vk_ir_aabb_node *ir = alloc_arena(ctx, LEAVES * sizeof(*ir), 8, &ir_gpu);
   struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 8, &header_gpu);
   uint32_t *ids = alloc_arena(ctx, LEAVES * sizeof(*ids), 8, &ids_gpu);
   uint32_t *sorted = alloc_arena(ctx, LEAVES * 12, 8, &sorted_gpu);
   alloc_arena(ctx, 32 * sizeof(struct morton_ready_count), 8, &counts_gpu);

   for (uint32_t i = 0; i < LEAVES; ++i) {
      const float x = first + (LEAVES - 1 - i) * step;
      boxes[i] = (VkAabbPositionsKHR){x, 0, 0, x + step / 2, 1, 1};
      memcpy(&ir[i].base.aabb, &boxes[i], sizeof(boxes[i]));
      ids[i] = i * sizeof(*ir) | vk_ir_node_aabb;
   }
   /* Positive floats are their own emulated floats. */
   memcpy(&header->min_bounds, &boxes[LEAVES - 1].minX, 12);
   memcpy(&header->max_bounds, &boxes[0].maxX, 12);

   if (is_fused(pipe)) {
      const struct vk_bvh_geometry_data geom = {
         .data = boxes_gpu, .geometry_type = VK_GEOMETRY_TYPE_AABBS_KHR,
         .stride = sizeof(*boxes),
      };
      build_leaves(ctx, pipe, 0, &geom, ir_gpu, header_gpu, sorted_gpu);
   } else {
      uint64_t ranges_gpu;
      uint32_t *ranges = alloc_arena(ctx, LEAVES * sizeof(*ranges), 4, &ranges_gpu);
      for (uint32_t i = 0; i < LEAVES; ++i)
         ranges[i] = 0x12345678u;
      const struct morton_sort_args args = {
         .bvh = ir_gpu, .header = header_gpu, .ids_even = ids_gpu, .ids_odd = sorted_gpu,
         .counts = counts_gpu, .hploc_ranges = ranges_gpu, .leaf_count = LEAVES,
      };
      run(ctx, pipe, pipe == SORT_64 ? VK_BUILD_FLAG_64BIT_KEYS : 0, &args, sizeof(args), 1);
      for (uint32_t i = 0; i < LEAVES - 1; ++i) {
         check(ranges[i] == 0xffffffffu, "%s: %s hploc_ranges[%u] is %#x, not 0xffffffff",
               shaders[pipe].name, name, i, ranges[i]);
         if (ranges[i] != 0xffffffffu)
            break;
      }
      check(ranges[LEAVES - 1] == 0x12345678u,
            "%s: %s hploc_ranges sentinel overwritten (%#x)",
            shaders[pipe].name, name, ranges[LEAVES - 1]);
   }

   const uint32_t words = pipe == SORT_64 ? 3 : 2;
   for (uint32_t i = 0; i < LEAVES; ++i) {
      const uint32_t id = sorted[i * words];
      const uint32_t leaf = pipe == SORT_PACKED64 ? id & 0xffff : id / sizeof(*ir);
      check(leaf == LEAVES - 1 - i, "%s: %s leaf %u is number %u, not %u", shaders[pipe].name,
            name, leaf, i, LEAVES - 1 - leaf);
      if (leaf != LEAVES - 1 - i)
         break;
   }
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      printf("Skipping: no Vulkan CPU device with the required features\n");
      return 77;
   }

   for (enum pipe pipe = 0; pipe < PIPE_COUNT; ++pipe) {
      /* It keeps a slot for each of up to 32 subgroups in a group of 256. */
      if (is_fused(pipe) && ctx.lanes < 8) {
         printf("Skipping %s: not eight lanes\n", shaders[pipe].name);
         continue;
      }
      if (pipe < LEAF_PIPE_COUNT) {
         static const uint32_t flags[] = {
            0, VK_BUILD_FLAG_ALWAYS_ACTIVE, VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS,
            VK_BUILD_FLAG_ALWAYS_ACTIVE | VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS,
         };
         for (unsigned f = 0; f < ARRAY_SIZE(flags); ++f) {
            test_instances(&ctx, pipe, flags[f]);
            test_scaled_neighbor(&ctx, pipe, flags[f], "beside a box scaled past FLT_MAX",
                                 FAR / 2, 0.75f * FAR, 4);
            test_scaled_neighbor(&ctx, pipe, flags[f], "beside a far box scaled past FLT_MAX",
                                 FAR, FAR_1, 2);
            test_scaled_neighbor(&ctx, pipe, flags[f], "beside a box scaled past both ends",
                                 -FAR / 2, FAR / 2, 8);
            test_scaled_neighbor(&ctx, pipe, flags[f], "beside a box scaled past one end",
                                 0, FAR / 2, 8);
         }
      }
      if (pipe == GEN1_LEAF_MORTON || pipe == M5_LEAF_MORTON ||
          pipe == GEN1_LEAF || pipe == M5_LEAF ||
          pipe == GEN1_RANGE_LEAF || pipe == M5_RANGE_LEAF) {
         test_turned_children(&ctx, pipe, 1);
         test_turned_children(&ctx, pipe, 2);
      }
      if (is_fused(pipe) || pipe >= LEAF_PIPE_COUNT) {
         test_sort(&ctx, pipe, "near", 0, 1);
         test_sort(&ctx, pipe, "far", FAR, 0x1p120f);
      }
   }

   fini(&ctx);
   if (failures)
      fprintf(stderr, "%u checks failed\n", failures);
   else
      printf("hk_instance_bounds: every instance has its bounds\n");
   return failures ? 1 : 0;
}
