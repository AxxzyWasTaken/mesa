/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the production AGX3C build SPIR-V on a Vulkan CPU device. Every plan is
 * checked against a host model of the two collapses, from the common binary
 * BVH alone, so the planners are not only compared with each other.
 */

#undef NDEBUG
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_layout.h"
#include "libagx/agx3_as_margin.h"
#include "libagx/agx3c_as_metadata.h"
#include "libagx/gen1_as.h"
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

static const uint32_t plan_spv[] = {
#include "bvh/hk_agx3c_legacy_plan.spv.h"
};
static const uint32_t plan_batched_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_batched.spv.h"
};
static const uint32_t plan_pairs_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_pairs.spv.h"
};
static const uint32_t plan_pairs_batched_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_pairs_batched.spv.h"
};
static const uint32_t plan_collapse_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_collapse.spv.h"
};
static const uint32_t plan_collapse_batched_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_collapse_batched.spv.h"
};
static const uint32_t plan_fused_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_fused.spv.h"
};
static const uint32_t plan_fused_area_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_fused_area.spv.h"
};
static const uint32_t plan_fused_pairs_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_fused_pairs.spv.h"
};
static const uint32_t node_spv[] = {
#include "bvh/hk_agx3c_legacy_leaf.spv.h"
};
static const uint32_t node_pairs_spv[] = {
#include "bvh/hk_agx3c_legacy_leaf_pairs.spv.h"
};
static const uint32_t batch_leaf_spv[] = {
#include "bvh/hk_agx3_batch_build_leaf.spv.h"
};
static const uint32_t gen1_node_spv[] = {
#include "bvh/hk_agx3_gen1_leaf.spv.h"
};
static const uint32_t gen1_node_instances_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_instances.spv.h"
};
static const uint32_t gen1_batch_leaf_spv[] = {
#include "bvh/hk_agx3_gen1_batch_build_leaf.spv.h"
};
static const uint32_t gen1_leaf_morton_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_morton.spv.h"
};
static const uint32_t morton_sort_32_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_32.spv.h"
};
static const uint32_t morton_sort_64_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_64.spv.h"
};
static const uint32_t morton_sort_packed64_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_packed64.spv.h"
};
static const uint32_t leaf_morton_spv[] = {
#include "vulkan/runtime/bvh/leaf_morton_32.spv.h"
};
static const uint32_t envelope_spv[] = {
#include "bvh/hk_agx3c_legacy_envelope.spv.h"
};
static const uint32_t morton_sort_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_32.spv.h"
};
static const uint32_t hploc_spv[] = {
#include "vulkan/runtime/bvh/hploc_internal.spv.h"
};
static const uint32_t hploc_shuffle_spv[] = {
#include "vulkan/runtime/bvh/hploc_internal_shuffle.spv.h"
};
static const uint32_t hploc_short_spv[] = {
#include "vulkan/runtime/bvh/hploc_internal_short.spv.h"
};
static const uint32_t presplit_analyze_spv[] = {
#include "vulkan/runtime/bvh/presplit_analyze.spv.h"
};
static const uint32_t presplit_triangles_spv[] = {
#include "vulkan/runtime/bvh/presplit_triangles.spv.h"
};

enum { ARENA_BYTES = 64 * 1024 * 1024, LEAF_GROUP = 32 };
/* Morton sort workgroups on M5. */
enum { SORT_GROUP = 512, SORT_KEYS = 4 };
enum planner {
   PLAN,
   PLAN_PAIRS,
   PLAN_COLLAPSE,
   PLAN_BATCHED,
   PLAN_PAIRS_BATCHED,
   PLAN_COLLAPSE_BATCHED,
   PLAN_FUSED, /* binary collapse, whatever the build's flags */
   PLAN_FUSED_AREA,
   PLAN_FUSED_PAIRS,
   PLAN_COUNT,
};

/* The passes that compute the bounds of instances. */
enum leaf_pass {
   M5_BATCH,
   GEN1_BATCH,
   GEN1_SINGLE_GEOMETRY,
   GEN1_FUSED, /* the fused leaf and Morton pass */
   LEAF_PASS_COUNT,
};

/* What the transform of an instance does besides moving and rotating it. */
enum transform {
   SIMILAR, /* one scale for every axis */
   REFLECTED,
   STRETCHED, /* another scale for each axis */
   SHEARED,
   COLLAPSED, /* a scale of zero for one, two or all axes */
   TRANSFORM_COUNT,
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
   VkPipeline plan[PLAN_COUNT], node, node_pairs, envelope, gen1_node,
      gen1_node_instances;
   VkPipeline leaves[LEAF_PASS_COUNT];
   uint8_t *map;
   uint64_t address;
   size_t used;
   uint32_t lanes;
   bool can_encode, can_sort, can_build;
   bool morton_only;
};

static uint64_t
align_up(uint64_t v, uint64_t a)
{
   return (v + a - 1) & ~(a - 1);
}

static void *
alloc_arena(struct context *ctx, size_t bytes, size_t align, uint64_t *gpu)
{
   size_t off = (size_t)align_up(ctx->used, align);
   assert(off + bytes <= ARENA_BYTES);
   ctx->used = off + bytes;
   if (gpu)
      *gpu = ctx->address + off;
   return ctx->map + off;
}

static VkPipeline
make_special_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes,
                      const VkSpecializationInfo *special)
{
   const VkShaderModuleCreateInfo mod_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes,
      .pCode = spv,
   };
   VkShaderModule mod;
   VK_OK(vkCreateShaderModule(ctx->device, &mod_info, NULL, &mod));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = mod,
         .pName = "main",
         .pSpecializationInfo = special,
      },
      .layout = ctx->layout,
   };
   VkPipeline pipe;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                  &pipe));
   vkDestroyShaderModule(ctx->device, mod, NULL);
   return pipe;
}

static VkPipeline
make_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
{
   return make_special_pipeline(ctx, spv, bytes, NULL);
}

static bool
select_device(struct context *ctx, uint32_t *family)
{
   uint32_t count = 0;
   VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, NULL));
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   assert(devices || !count);
   if (count)
      VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, devices));

   const VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_BALLOT_BIT;

   for (uint32_t i = 0; i < count && !ctx->physical; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &subgroup,
      };
      VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR shared = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
         .pNext = &shared,
      };
      VkPhysicalDeviceVulkan11Features f11 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
         .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 features = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = &f11,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if ((!ctx->morton_only && props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          !features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderInt8 || !f12.bufferDeviceAddress || !f12.scalarBlockLayout)
         continue;

      uint32_t qcount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, NULL);
      VkQueueFamilyProperties *queues = calloc(qcount, sizeof(*queues));
      assert(queues || !qcount);
      if (qcount)
         vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, queues);
      for (uint32_t q = 0; q < qcount; ++q) {
         if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = q;
            ctx->physical = devices[i];
            /* Encoding reduces over the eight lanes of a node. */
            const VkSubgroupFeatureFlags encode =
               VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
            ctx->can_encode = subgroup.subgroupSize >= 8 &&
                              (subgroup.supportedOperations & encode) == encode;
            /* Sorting takes workgroups of 512 threads that alias blocks of
             * 24 KiB in shared memory. */
            const VkPhysicalDeviceLimits *limits = &props.properties.limits;
            ctx->can_sort = ctx->can_encode &&
                            shared.workgroupMemoryExplicitLayout &&
                            shared.workgroupMemoryExplicitLayoutScalarBlockLayout &&
                            f12.vulkanMemoryModel && f12.vulkanMemoryModelDeviceScope &&
                            limits->maxComputeWorkGroupSize[0] >= 512 &&
                            limits->maxComputeWorkGroupInvocations >= 512 &&
                            limits->maxComputeSharedMemorySize >= 24 * 1024;
            /* The common builder's sort and H-PLOC. */
            const VkSubgroupFeatureFlags build =
               VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
               VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
            ctx->lanes = subgroup.subgroupSize;
            ctx->can_build = subgroup.subgroupSize >= 8 &&
                             (subgroup.supportedOperations & build) == build;
            printf("Executing AGX3C build SPIR-V on %s (subgroupSize=%u)\n",
                   props.properties.deviceName, subgroup.subgroupSize);
            break;
         }
      }
      free(queues);
   }

   free(devices);
   return ctx->physical != VK_NULL_HANDLE;
}

static bool
init(struct context *ctx)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&inst, NULL, &ctx->instance) != VK_SUCCESS)
      return false;

   uint32_t family = 0;
   if (!select_device(ctx, &family)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR shared = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
      .workgroupMemoryExplicitLayout = VK_TRUE,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = VK_TRUE,
   };
   const char *const shared_extension =
      VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME;
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = ctx->can_sort ? (void *)&shared : NULL,
      .vulkanMemoryModel = ctx->can_sort,
      .vulkanMemoryModelDeviceScope = ctx->can_sort,
      .storageBuffer8BitAccess = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = (void *)&f12,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE,
      .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo dinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qinfo,
      .enabledExtensionCount = ctx->can_sort,
      .ppEnabledExtensionNames = &shared_extension,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &dinfo, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pinfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pinfo, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo ainfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &ainfo, &ctx->cmd));

   const VkBufferCreateInfo binfo = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &binfo, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties mem;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mem);
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t mtype = 0;
   while (mtype < mem.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << mtype)) ||
           (mem.memoryTypes[mtype].propertyFlags & want) != want))
      ++mtype;
   assert(mtype < mem.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo mflags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo minfo = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &mflags,
      .allocationSize = req.size,
      .memoryTypeIndex = mtype,
   };
   VK_OK(vkAllocateMemory(ctx->device, &minfo, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, ARENA_BYTES, 0,
                     (void **)&ctx->map));
   const VkBufferDeviceAddressInfo addr_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &addr_info);
   assert(ctx->address != 0);

   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct hk_agx3_plan_args),
   };
   const VkPipelineLayoutCreateInfo linfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pc,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &linfo, NULL, &ctx->layout));
   if (ctx->morton_only)
      return true;

   ctx->plan[PLAN] = make_pipeline(ctx, plan_spv, sizeof(plan_spv));
   ctx->plan[PLAN_BATCHED] =
      make_pipeline(ctx, plan_batched_spv, sizeof(plan_batched_spv));
   ctx->plan[PLAN_PAIRS] =
      make_pipeline(ctx, plan_pairs_spv, sizeof(plan_pairs_spv));
   ctx->plan[PLAN_PAIRS_BATCHED] =
      make_pipeline(ctx, plan_pairs_batched_spv, sizeof(plan_pairs_batched_spv));
   ctx->plan[PLAN_COLLAPSE] =
      make_pipeline(ctx, plan_collapse_spv, sizeof(plan_collapse_spv));
   ctx->plan[PLAN_COLLAPSE_BATCHED] =
      make_pipeline(ctx, plan_collapse_batched_spv,
                    sizeof(plan_collapse_batched_spv));
   ctx->plan[PLAN_FUSED] =
      make_pipeline(ctx, plan_fused_spv, sizeof(plan_fused_spv));
   ctx->plan[PLAN_FUSED_AREA] =
      make_pipeline(ctx, plan_fused_area_spv, sizeof(plan_fused_area_spv));
   ctx->plan[PLAN_FUSED_PAIRS] =
      make_pipeline(ctx, plan_fused_pairs_spv, sizeof(plan_fused_pairs_spv));
   ctx->envelope = make_pipeline(ctx, envelope_spv, sizeof(envelope_spv));
   /* As hk_build_leaves_batched() specializes it, with groups of LEAF_GROUP. */
   const uint32_t values[] = {LEAF_GROUP, 0x50, 0, 0};
   const VkSpecializationMapEntry entries[] = {
      {SUBGROUP_SIZE_ID, 0, 4}, {BVH_BOUNDS_OFFSET_ID, 4, 4},
      {BUILD_FLAGS_ID, 8, 4}, {ROOT_FLAGS_OFFSET_ID, 12, 4},
   };
   const VkSpecializationInfo special = {4, entries, sizeof(values), values};
   ctx->leaves[M5_BATCH] = make_special_pipeline(
      ctx, batch_leaf_spv, sizeof(batch_leaf_spv), &special);
   if (ctx->can_encode) {
      ctx->leaves[GEN1_BATCH] = make_special_pipeline(
         ctx, gen1_batch_leaf_spv, sizeof(gen1_batch_leaf_spv), &special);
      ctx->leaves[GEN1_SINGLE_GEOMETRY] = make_special_pipeline(
         ctx, gen1_batch_leaf_spv, sizeof(gen1_batch_leaf_spv), &special);
      ctx->leaves[GEN1_FUSED] = make_special_pipeline(
         ctx, gen1_leaf_morton_spv, sizeof(gen1_leaf_morton_spv), &special);
      ctx->gen1_node = make_pipeline(ctx, gen1_node_spv, sizeof(gen1_node_spv));
      ctx->gen1_node_instances = make_pipeline(ctx, gen1_node_instances_spv,
                                               sizeof(gen1_node_instances_spv));
      ctx->node = make_pipeline(ctx, node_spv, sizeof(node_spv));
      ctx->node_pairs =
         make_pipeline(ctx, node_pairs_spv, sizeof(node_pairs_spv));
   }
   return true;
}

static void
fini(struct context *ctx)
{
   for (unsigned i = 0; i < PLAN_COUNT; ++i)
      vkDestroyPipeline(ctx->device, ctx->plan[i], NULL);
   vkDestroyPipeline(ctx->device, ctx->envelope, NULL);
   for (unsigned i = 0; i < LEAF_PASS_COUNT; ++i)
      vkDestroyPipeline(ctx->device, ctx->leaves[i], NULL);
   vkDestroyPipeline(ctx->device, ctx->gen1_node, NULL);
   vkDestroyPipeline(ctx->device, ctx->gen1_node_instances, NULL);
   vkDestroyPipeline(ctx->device, ctx->node, NULL);
   vkDestroyPipeline(ctx->device, ctx->node_pairs, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

#define NONE       UINT32_MAX
#define UPDATE     VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR
#define FAST_BUILD VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
#define TRIANGLES  VK_GEOMETRY_TYPE_TRIANGLES_KHR
#define AABBS      VK_GEOMETRY_TYPE_AABBS_KHR
#define INSTANCES  VK_GEOMETRY_TYPE_INSTANCES_KHR

/* The planner only stores the image address. */
#define IMAGE_ADDRESS UINT64_C(0x1234567400)

enum shape { BALANCED, RANDOM, SKEWED };
enum bounds_mode { BOUNDS_NORMAL, BOUNDS_POINT, BOUNDS_UNDEFINED };
enum opacity {
   OPAQUE,      /* every geometry is opaque, and the build says so */
   UNHINTED,    /* as OPAQUE, but the build does not say so */
   MIXED,       /* runs of opaque and non-opaque triangles */
   HINT_WINS,   /* as MIXED, but the build claims one opacity */
};

struct node {
   uint32_t child[2];
   float lo[3], hi[3];
   uint32_t records; /* leaves or pairs below, without saturation */
   uint8_t opacities; /* bit 0: some opaque, bit 1: some not */
   bool opaque, pair;
};

/* A common binary BVH: nodes [0, leaves) are leaves, then internal ones. */
struct tree {
   VkGeometryTypeKHR type;
   enum shape shape;
   enum bounds_mode bounds;
   enum opacity opacity;
   uint32_t leaves, active, internals, node_bound, slot_bound;
   uint32_t *numbers; /* internal nodes in shuffled order, the root last */
   struct node *nodes;
   uint64_t ir, header, dummy_blas;
   struct vk_ir_header *header_map;
   uint8_t *ir_map;
};

static uint32_t
hash(uint32_t x)
{
   x = (x ^ (x >> 16)) * 0x45d9f3bu;
   x = (x ^ (x >> 16)) * 0x45d9f3bu;
   return x ^ (x >> 16);
}

static uint32_t
leaf_stride(VkGeometryTypeKHR type)
{
   return type == INSTANCES ? sizeof(struct vk_ir_instance_node)
          : type == AABBS   ? sizeof(struct vk_ir_aabb_node)
                            : sizeof(struct vk_ir_triangle_node);
}

static uint32_t
node_offset(const struct tree *t, uint32_t id)
{
   const uint32_t root_offset = t->leaves * leaf_stride(t->type);
   return id < t->leaves
             ? id * leaf_stride(t->type)
             : root_offset + (id - t->leaves) * sizeof(struct vk_ir_box_node);
}

static uint32_t
ir_id(const struct tree *t, uint32_t id)
{
   if (id == NONE)
      return VK_BVH_INVALID_NODE;
   const uint32_t type = id >= t->leaves      ? vk_ir_node_internal
                         : t->type == INSTANCES ? vk_ir_node_instance
                         : t->type == AABBS     ? vk_ir_node_aabb
                                                : vk_ir_node_triangle;
   return node_offset(t, id) | type;
}

static uint32_t
root_id(const struct tree *t)
{
   return t->leaves + t->internals - 1;
}

/* Small coordinates with varied box extents so SAH collapse differs from
 * fixed 3-level binary collapse and exercises cluster splitting on TLAS. */
static void
make_leaf(struct tree *t, uint32_t id)
{
   struct node *n = &t->nodes[id];
   *n = (struct node){.child = {NONE, NONE}, .records = 1};
   const bool mixed = t->opacity == MIXED || t->opacity == HINT_WINS;
   n->opaque = !mixed || (hash(id / 5) & 1);
   n->opacities = t->opacity == HINT_WINS || n->opaque ? 1 : 2;

   if (t->type == TRIANGLES) {
      /* Triangles 2q and 2q + 1 are the halves of a quad, and share its
       * diagonal; no two quads touch. */
      const uint32_t q = id / 2;
      const float x = 3 * (q % 32), y = 3 * (q / 32 % 32);
      const float z = 64 * (q / 1024) + hash(q) % 64;
      const float v[4][3] = {{x, y, z}, {x + 1, y, z}, {x, y + 1, z}, {x + 1, y + 1, z}};
      const unsigned corners[2][3] = {{0, 1, 2}, {3, 2, 1}};
      struct vk_ir_triangle_node *ir =
         (struct vk_ir_triangle_node *)(t->ir_map + node_offset(t, id));
      for (unsigned i = 0; i < 3; ++i)
         memcpy(ir->coords[i], v[corners[id & 1][i]], sizeof(ir->coords[i]));
      ir->triangle_id = id;
      ir->geometry_id_and_flags = n->opaque ? VK_GEOMETRY_OPAQUE : 0;
      const float lo[3] = {x, y, z}, hi[3] = {x + 1, y + 1, z};
      memcpy(n->lo, lo, sizeof(lo));
      memcpy(n->hi, hi, sizeof(hi));
   } else {
      const float scale = (id % 11 == 5) ? 40.0f : 4.0f;
      for (unsigned a = 0; a < 3; ++a) {
         n->lo[a] = (float)(hash(id * 6 + a) % 256);
         n->hi[a] = n->lo[a] + (float)(1 + hash(id * 6 + 3 + a) % (uint32_t)scale);
      }
      if (t->type == AABBS) {
         struct vk_ir_aabb_node *ir =
            (struct vk_ir_aabb_node *)(t->ir_map + node_offset(t, id));
         ir->primitive_id = id;
         ir->geometry_id_and_flags = n->opaque ? VK_GEOMETRY_OPAQUE : 0;
      } else {
         struct vk_ir_instance_node *ir =
            (struct vk_ir_instance_node *)(t->ir_map + node_offset(t, id));
         ir->otw_matrix.values[0][0] = 1.0f;
         ir->otw_matrix.values[1][1] = 1.0f;
         ir->otw_matrix.values[2][2] = 1.0f;
         ir->base_ptr = t->dummy_blas;
         ir->custom_instance_and_mask = (id & 0xffffffu) | (0xffu << 24);
         ir->sbt_offset_and_flags = 0;
         ir->instance_id = id;
      }
   }

   if (t->bounds == BOUNDS_POINT) {
      /* Collapse every leaf to the origin so every node box has area zero
       * and every plan has identical zero cost. */
      for (unsigned a = 0; a < 3; ++a)
         n->lo[a] = n->hi[a] = 0.0f;
   } else if (t->bounds == BOUNDS_UNDEFINED && id % 37 == 11) {
      n->hi[id % 3] = (id & 1) ? INFINITY : NAN;
   }

   struct vk_ir_node *base =
      (struct vk_ir_node *)(t->ir_map + node_offset(t, id));
   memcpy(&base->aabb.min, n->lo, sizeof(n->lo));
   memcpy(&base->aabb.max, n->hi, sizeof(n->hi));
}

static uint32_t
make_subtree(struct tree *t, enum shape shape, uint32_t first, uint32_t count)
{
   if (count == 1)
      return first;
   const uint32_t left = shape == BALANCED ? count / 2
                         : shape == SKEWED ? 1
                                           : 1 + hash(first * 31 + count) % (count - 1);
   const uint32_t a = make_subtree(t, shape, first, left);
   const uint32_t b = make_subtree(t, shape, first + left, count - left);
   const uint32_t id = t->leaves + t->numbers[t->internals++];
   struct node *n = &t->nodes[id];
   const struct node *l = &t->nodes[a], *r = &t->nodes[b];
   *n = (struct node){
      .child = {a, b},
      .records = l->records + r->records,
      .opacities = l->opacities | r->opacities,
   };
   for (unsigned i = 0; i < 3; ++i) {
      n->lo[i] = (isnan(l->lo[i]) || isnan(r->lo[i])) ? NAN
                 : l->lo[i] < r->lo[i] ? l->lo[i] : r->lo[i];
      n->hi[i] = (isnan(l->hi[i]) || isnan(r->hi[i])) ? NAN
                 : l->hi[i] > r->hi[i] ? l->hi[i] : r->hi[i];
   }
   return id;
}

static void
write_box(struct tree *t, uint32_t id)
{
   const struct node *n = &t->nodes[id];
   struct vk_ir_box_node *box =
      (struct vk_ir_box_node *)(t->ir_map + node_offset(t, id));
   memcpy(&box->base.aabb.min, n->lo, sizeof(n->lo));
   memcpy(&box->base.aabb.max, n->hi, sizeof(n->hi));
   for (unsigned c = 0; c < 2; ++c)
      box->children[c] = ir_id(t, n->child[c]);
}

static void
make_tree_in_arena(struct context *ctx, struct tree *t, VkGeometryTypeKHR type,
                   enum shape shape, enum bounds_mode bounds,
                   enum opacity opacity, uint32_t leaves, uint32_t active)
{
   struct hk_agx3_as_layout layout;
   assert(active && active <= leaves && hk_agx3_as_layout_init(leaves, &layout));
   *t = (struct tree){
      .type = type, .shape = shape, .bounds = bounds, .opacity = opacity,
      .leaves = leaves, .active = active,
      .node_bound = layout.node_bound, .slot_bound = layout.slot_bound,
   };
   t->nodes = calloc(layout.node_bound, sizeof(*t->nodes));
   t->numbers = calloc(leaves, sizeof(*t->numbers));
   assert(t->nodes && t->numbers);
   const size_t bytes = node_offset(t, layout.node_bound);
   t->ir_map = alloc_arena(ctx, bytes, 64, &t->ir);
   t->header_map = alloc_arena(ctx, sizeof(*t->header_map), 64, &t->header);
   memset(t->ir_map, 0, bytes);
   memset(t->header_map, 0, sizeof(*t->header_map));
   if (type == INSTANCES) {
      /* Dummy valid BLAS image header for native instance encoding. */
      uint32_t *blas = alloc_arena(ctx, 1024, 1024, &t->dummy_blas);
      memset(blas, 0, 1024);
      blas[160 / 4] = 1u; /* ready word */
      blas[176 / 4] = 1u; /* resource id */
   }

   const uint32_t internals = active > 1 ? active - 1 : 1;
   for (uint32_t i = 0; i < internals; ++i)
      t->numbers[i] = i;
   for (uint32_t i = internals - 1; i > 1; --i) {
      const uint32_t j = hash(i) % i, swap = t->numbers[i - 1];
      t->numbers[i - 1] = t->numbers[j];
      t->numbers[j] = swap;
   }
   /* The last leaves are inactive: no internal node refers to them. */
   for (uint32_t i = 0; i < leaves; ++i)
      make_leaf(t, i);
   if (active == 1) {
      t->nodes[leaves] = t->nodes[0];
      t->nodes[leaves].child[0] = 0;
      t->internals = 1;
   } else {
      make_subtree(t, shape, 0, active);
   }
   assert(t->internals == internals);
   for (uint32_t i = 0; i < internals; ++i)
      write_box(t, leaves + i);
   t->header_map->active_leaf_count = active;
   t->header_map->ir_internal_node_count = internals;
}

static void
make_tree_ex(struct context *ctx, struct tree *t, VkGeometryTypeKHR type,
             enum shape shape, enum bounds_mode bounds, enum opacity opacity,
             uint32_t leaves, uint32_t active)
{
   ctx->used = 0;
   make_tree_in_arena(ctx, t, type, shape, bounds, opacity, leaves, active);
}

static void
make_tree(struct context *ctx, struct tree *t, VkGeometryTypeKHR type,
          enum shape shape, enum opacity opacity, uint32_t leaves, uint32_t active)
{
   make_tree_ex(ctx, t, type, shape, BOUNDS_NORMAL, opacity, leaves, active);
}

static void
free_tree(struct tree *t)
{
   free(t->nodes);
   free(t->numbers);
}

/* Count every pair of siblings that share an edge as one record. */
static uint32_t
pair_records(struct tree *t, uint32_t id)
{
   struct node *n = &t->nodes[id];
   if (id < t->leaves)
      return 1;
   const uint32_t a = n->child[0], b = n->child[1];
   n->pair = b != NONE && a < t->leaves && b < t->leaves && a / 2 == b / 2 &&
             t->nodes[a].opaque == t->nodes[b].opaque;
   n->records = pair_records(t, a) + (b == NONE ? 0 : pair_records(t, b));
   if (n->pair)
      n->records = 1;
   return n->records;
}

/* Whether the subtree fits one native leaf, which holds eight records of one
 * opacity. */
static bool
is_cluster(const struct tree *t, uint32_t id)
{
   const struct node *n = &t->nodes[id];
   return n->records <= 8 && (t->type != TRIANGLES || n->opacities != 3);
}

static uint32_t
model_records(const struct tree *t, uint32_t id, uint32_t *out, uint32_t count)
{
   if (id == NONE)
      return count;
   if (id < t->leaves || t->nodes[id].pair) {
      assert(count < 8);
      out[count++] = id;
      return count;
   }
   count = model_records(t, t->nodes[id].child[0], out, count);
   return model_records(t, t->nodes[id].child[1], out, count);
}

static uint32_t
model_binary(const struct tree *t, uint32_t id, unsigned level, uint32_t *out,
             uint32_t count)
{
   if (level && (level == 3 || is_cluster(t, id))) {
      assert(count < 8);
      out[count++] = id;
      return count;
   }
   count = model_binary(t, t->nodes[id].child[0], level + 1, out, count);
   return model_binary(t, t->nodes[id].child[1], level + 1, out, count);
}

static double
reference_area(const struct tree *t, uint32_t id)
{
   const struct node *n = &t->nodes[id];
   const double dx = fmax((double)n->hi[0] - (double)n->lo[0], 0.0);
   const double dy = fmax((double)n->hi[1] - (double)n->lo[1], 0.0);
   const double dz = fmax((double)n->hi[2] - (double)n->lo[2], 0.0);
   return dx * (dy + dz) + dy * dz;
}

static void
reference_cost_rec(const struct tree *t, uint32_t id, double (*cost)[9],
                   bool *computed)
{
   if (computed[id])
      return;
   computed[id] = true;
   const bool split = t->type == INSTANCES;
   const bool cluster = is_cluster(t, id);
   const double area = reference_area(t, id);
   if (id < t->leaves || t->nodes[id].child[1] == NONE || (cluster && !split)) {
      for (unsigned i = 1; i <= 8; ++i)
         cost[id][i] = area;
      return;
   }
   const uint32_t c0 = t->nodes[id].child[0], c1 = t->nodes[id].child[1];
   reference_cost_rec(t, c0, cost, computed);
   reference_cost_rec(t, c1, cost, computed);
   const double *a = cost[c0], *b = cost[c1];
   double best[9];
   for (unsigned i = 2; i <= 8; ++i) {
      best[i] = INFINITY;
      for (unsigned j = 1; j < i; ++j)
         best[i] = MIN2(best[i], a[j] + b[i - j]);
   }
   cost[id][1] = cluster ? area : area + best[8];
   for (unsigned i = 2; i <= 8; ++i)
      cost[id][i] = MIN2(cost[id][i - 1], best[i]);
}

/* The least summed half-area of the native nodes of any valid BVH8 collapse.
 * Only instance clusters may be split. */
static double
reference_cost(const struct tree *t)
{
   double (*cost)[9] = calloc(t->node_bound, sizeof(*cost));
   bool *computed = calloc(t->node_bound, sizeof(*computed));
   assert(cost && computed);
   const uint32_t root = root_id(t);
   reference_cost_rec(t, root, cost, computed);
   const double result = cost[root][1];
   free(cost);
   free(computed);
   return result;
}

/* Take the children of an inner node over `id` from its job: whatever nodes
 * they are, they must cover every leaf once and in the builder's order,
 * without splitting non-instance leaf clusters. */
static void
planned_children(const struct tree *t, const struct hk_agx3_leaf_job *job,
                 uint32_t id, bool top, uint32_t *out, uint32_t *count)
{
   assert(*count < job->child_count);
   if (!top && job->triangle_offsets[*count] == node_offset(t, id)) {
      out[(*count)++] = id;
      return;
   }
   assert(id >= t->leaves);
   assert(t->type == INSTANCES || !is_cluster(t, id));
   for (unsigned c = 0; c < 2; ++c) {
      assert(t->nodes[id].child[c] != NONE);
      planned_children(t, job, t->nodes[id].child[c], false, out, count);
   }
}

struct plan {
   enum planner planner;
   uint32_t flags;
   struct hk_agx3_plan_args args;
   struct hk_agx3_plan_state *state;
   struct hk_agx3_envelope_job *envelope;
   struct hk_agx3_plan_node *nodes;
   struct hk_agx3_leaf_job *jobs;
   uint32_t *slot_job; /* the job encoded at each root slot */
   bool *slot_used;
   uint32_t visited, slots;
   double cost;
};

static bool
plan_by_area(enum planner planner, uint32_t flags)
{
   return planner != PLAN_FUSED && HK_AGX3_PLAN_BY_AREA(flags);
}

static bool
has_pairs(enum planner planner)
{
   return planner == PLAN_PAIRS || planner == PLAN_PAIRS_BATCHED ||
          planner == PLAN_FUSED_PAIRS;
}

/* The planner of a small build without pairs. */
static enum planner
fused_planner(uint32_t flags)
{
   return plan_by_area(PLAN_FUSED_AREA, flags) ? PLAN_FUSED_AREA : PLAN_FUSED;
}

static void
begin(struct context *ctx, VkPipeline pipeline)
{
   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &info));
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
}

static void
submit(struct context *ctx)
{
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &info, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

static void
run(struct context *ctx, struct plan *p)
{
   const bool by_area = plan_by_area(p->planner, p->flags);

   if (p->planner >= PLAN_FUSED) {
      begin(ctx, ctx->plan[p->planner]);
      struct hk_agx3_plan_args push = p->args;
      push.phase = 0;
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
      const VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      };
      vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, NULL,
                           0, NULL);
      submit(ctx);
      return;
   }

   /* Fixed direct phases as hk_m5_schedule_plan(): 5 for binary collapse,
    * 6 (with HK_AGX3_PLAN_COLLAPSE between LINK and CLASSIFY) for SAH DP. */
   uint32_t phase[6], phases = 0;
   phase[phases++] = 0; /* INIT */
   phase[phases++] = 1; /* LINK */
   if (by_area)
      phase[phases++] = HK_AGX3_PLAN_COLLAPSE;
   phase[phases++] = 2; /* CLASSIFY */
   phase[phases++] = 3; /* EMIT */
   phase[phases++] = 4; /* FINISH */

   begin(ctx, ctx->plan[p->planner]);
   for (uint32_t i = 0; i < phases; ++i) {
      VkPipeline pipe = phase[i] == HK_AGX3_PLAN_COLLAPSE
                           ? ctx->plan[PLAN_COLLAPSE]
                           : ctx->plan[p->planner];
      vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      struct hk_agx3_plan_args push = p->args;
      push.phase = phase[i];
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
      const uint32_t internal_threads =
         push.node_bound > push.leaf_bound
            ? push.node_bound - push.leaf_bound : 1;
      const uint32_t threads =
         phase[i] == 4 ? 1
         : (phase[i] == 1 || phase[i] == 2 || phase[i] == HK_AGX3_PLAN_COLLAPSE)
            ? internal_threads
            : push.node_bound;
      vkCmdDispatch(ctx->cmd, (threads + 63) / 64, 1, 1);
      const VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_HOST_READ_BIT,
      };
      vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                              VK_PIPELINE_STAGE_HOST_BIT,
                           0, 1, &barrier, 0, NULL, 0, NULL);
   }
   submit(ctx);
}

/* Allocate scratch full of garbage for planning `t`, as a build's is. */
static struct plan
prepare_plan(struct context *ctx, const struct tree *t, enum planner planner,
             uint32_t flags)
{
   struct plan p = {
      .planner = planner,
      .flags = flags,
      .args = {
         .intermediate_bvh = t->ir,
         .header = t->header,
         .output_bvh = IMAGE_ADDRESS,
         .root_offset = node_offset(t, t->leaves),
         .leaf_bound = t->leaves,
         .node_bound = t->node_bound,
         .slot_bound = t->slot_bound,
         .resource_id = 7,
         .geometry_type = t->type,
         .build_flags = flags,
         .homogeneous_opacity = t->opacity == OPAQUE || t->opacity == HINT_WINS,
      },
   };
   const size_t nodes = t->node_bound * sizeof(*p.nodes);
   const size_t jobs = t->node_bound * sizeof(*p.jobs);
   p.nodes = alloc_arena(ctx, nodes, 64, &p.args.nodes);
   p.jobs = alloc_arena(ctx, jobs, 64, &p.args.jobs);
   p.envelope = alloc_arena(ctx, sizeof(*p.envelope), 64, &p.args.envelope);
   p.state = alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &p.args.state);
   memset(p.nodes, 0xcc, nodes);
   memset(p.jobs, 0xdd, jobs);
   memset(p.envelope, 0xbb, sizeof(*p.envelope));
   memset(p.state, 0xaa, HK_AGX3_M5_PLAN_TAIL_B);
   return p;
}

static struct plan
plan_tree(struct context *ctx, const struct tree *t, enum planner planner,
          uint32_t flags)
{
   struct plan p = prepare_plan(ctx, t, planner, flags);
   run(ctx, &p);
   return p;
}

/* Check the job for binary node `id` and everything below it. Returns the
 * native levels it spans. */
static uint32_t
check_job(const struct tree *t, struct plan *p, uint32_t id, uint32_t j)
{
   assert(j < p->state->job_count);
   const struct hk_agx3_leaf_job *job = &p->jobs[j];
   assert(job->child_count >= 1 && job->child_count <= 8);
   const bool leaf = is_cluster(t, id);
   const bool by_area = plan_by_area(p->planner, p->flags);
   uint32_t child[8], count = 0;
   if (leaf) {
      count = model_records(t, id, child, 0);
   } else if (by_area) {
      planned_children(t, job, id, true, child, &count);
   } else {
      count = model_binary(t, id, 0, child, 0);
   }
   ++p->visited;
   p->cost += reference_area(t, id);
   assert(job->intermediate_bvh == t->ir && job->output_bvh == IMAGE_ADDRESS);
   assert(job->child_count == count);
   assert(job->node_kind == (!leaf                  ? HK_AGX3_NODE_INNER
                             : t->type == INSTANCES ? HK_AGX3_NODE_INSTANCES
                             : t->type == AABBS     ? HK_AGX3_NODE_AABBS
                                                    : HK_AGX3_NODE_LEAF));
   for (uint32_t c = 0; c < 8; ++c) {
      const uint32_t pair =
         c < count && leaf && child[c] >= t->leaves ? HK_AGX3_LEAF_PAIR_OFFSET : 0;
      assert(job->triangle_offsets[c] ==
             (c < count ? node_offset(t, child[c]) | pair : 0));
   }

   const uint32_t slots = !leaf                  ? count
                          : t->type == INSTANCES ? 2 * count
                          : t->type == AABBS     ? (48 * count + 63) / 64
                                                 : count + (count + 3) / 4;
   assert(job->child_slot >= 3 && job->child_slot + slots <= t->slot_bound);
   for (uint32_t s = 0; s < slots; ++s) {
      assert(!p->slot_used[job->child_slot + s]);
      p->slot_used[job->child_slot + s] = true;
   }
   p->slots += slots;

   /* What a refit saves: each node's job, and the way up from it. */
   if (p->flags & UPDATE)
      assert(p->nodes[id].job == j);
   uint32_t depth = 0;
   for (uint32_t c = 0; !leaf && c < count; ++c) {
      const uint32_t below =
         check_job(t, p, child[c], p->slot_job[job->child_slot + c]);
      depth = depth > below ? depth : below;
   }
   return depth + 1;
}

static void
verify_plan(const struct tree *t, struct plan *p)
{
   const uint32_t jobs = p->state->job_count;
   assert(p->state->error == 0);
   assert(jobs && jobs <= t->node_bound);
   p->slot_used = calloc(t->slot_bound, sizeof(*p->slot_used));
   p->slot_job = malloc(t->slot_bound * sizeof(*p->slot_job));
   assert(p->slot_used && p->slot_job);
   memset(p->slot_job, 0xff, t->slot_bound * sizeof(*p->slot_job));
   for (uint32_t j = 0; j < jobs; ++j) {
      assert(p->jobs[j].root_slot < t->slot_bound);
      assert(p->slot_job[p->jobs[j].root_slot] == NONE);
      p->slot_job[p->jobs[j].root_slot] = j;
   }

   const uint32_t root = root_id(t);
   const uint32_t depth = check_job(t, p, root, p->slot_job[0]);
   assert(p->visited == jobs);
   assert(p->state->next_slot == 3 + p->slots);
   assert(p->state->depth == depth);
   assert(p->state->groups_y == 1 && p->state->groups_z == 1);
   assert(p->state->saved_offsets == 0 && p->state->saved_positions == 0);
   const uint32_t *dispatch =
      (const uint32_t *)((const uint8_t *)p->state + HK_AGX3_PLAN_ENCODE_DISPATCH);
   assert(dispatch[0] ==
          (jobs + HK_AGX3_NODE_JOBS_PER_GROUP - 1) / HK_AGX3_NODE_JOBS_PER_GROUP);
   assert(dispatch[1] == 1 && dispatch[2] == 1);

   const struct hk_agx3_envelope_job *e = p->envelope;
   assert(e->bounds == t->ir + node_offset(t, root));
   assert(e->output_bvh == IMAGE_ADDRESS && e->end_slot == p->state->next_slot);
   assert(e->primitive_count == t->active && e->node_count == jobs);
   assert(e->depth == depth && e->opaque_build_word == 0);
   assert(e->resource_id == 7 && e->geometry_type == t->type);
   assert(e->leaf_bound == t->leaves);

   if (plan_by_area(p->planner, p->flags) && t->bounds != BOUNDS_UNDEFINED) {
      const double best = reference_cost(t);
      assert(fabs(p->cost - best) <= best * 1e-5 + 1e-6);
      if (t->bounds == BOUNDS_POINT) {
         assert(best == 0.0 && p->cost == 0.0);
         if (t->shape == BALANCED)
            assert(depth <= util_logbase2_ceil(t->active) / 2 + 1);
      }
   }

   if (p->flags & UPDATE) {
      uint32_t *parent = malloc(t->node_bound * sizeof(*parent)), planned = 0;
      assert(parent);
      memset(parent, 0xff, t->node_bound * sizeof(*parent));
      for (uint32_t i = 0; i < t->internals; ++i)
         for (unsigned c = 0; c < 2; ++c)
            if (t->nodes[t->leaves + i].child[c] != NONE)
               parent[t->nodes[t->leaves + i].child[c]] = t->leaves + i;
      for (uint32_t i = 0; i < t->node_bound; ++i) {
         assert(p->nodes[i].parent == parent[i]);
         planned += p->nodes[i].job != NONE;
      }
      assert(planned == jobs);
      free(parent);
   }
   free(p->slot_used);
   free(p->slot_job);
}

static void
check_plan(struct context *ctx, const struct tree *t, enum planner planner,
           uint32_t flags)
{
   const size_t mark = ctx->used;
   struct plan p = plan_tree(ctx, t, planner, flags);
   verify_plan(t, &p);
   ctx->used = mark;
}

static uint32_t
m5_plan_phase_threads(const struct hk_agx3_plan_args *args, uint32_t phase)
{
   if (phase == 4)
      return 1;
   if (phase == HK_AGX3_PLAN_COLLAPSE) {
      if (!HK_AGX3_PLAN_BY_AREA(args->build_flags))
         return 0;
      return args->node_bound > args->leaf_bound
                ? args->node_bound - args->leaf_bound
                : 1;
   }
   if (phase == 1 || phase == 2)
      return args->node_bound > args->leaf_bound
                ? args->node_bound - args->leaf_bound
                : 1;
   return args->node_bound;
}

static void
run_batched_plans(struct context *ctx, enum planner planner,
                  const struct tree *trees, struct plan *plans, uint32_t count)
{
   static const uint32_t phases[] = {0, 1, HK_AGX3_PLAN_COLLAPSE, 2, 3, 4};
   struct hk_agx3_plan_batch_args push = {.count = count};
   struct hk_agx3_plan_args *tasks =
      alloc_arena(ctx, count * sizeof(*tasks), 8, &push.tasks);
   for (uint32_t i = 0; i < count; ++i)
      tasks[i] = plans[i].args;

   uint64_t ends_gpu[ARRAY_SIZE(phases)] = {0};
   uint32_t groups[ARRAY_SIZE(phases)] = {0};
   for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
      uint32_t *ends = alloc_arena(ctx, count * sizeof(*ends), 4, &ends_gpu[p]);
      for (uint32_t i = 0; i < count; ++i) {
         const uint32_t th = m5_plan_phase_threads(&plans[i].args, phases[p]);
         groups[p] += th ? (th + 63u) / 64u : 0u;
         ends[i] = groups[p];
      }
   }

   begin(ctx, ctx->plan[planner]);
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_HOST_READ_BIT,
   };
   for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
      if (!groups[p])
         continue;
      VkPipeline pipe = phases[p] == HK_AGX3_PLAN_COLLAPSE
                           ? ctx->plan[PLAN_COLLAPSE_BATCHED]
                           : ctx->plan[planner];
      vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      push.phase = phases[p];
      push.group_ends = ends_gpu[p];
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
      vkCmdDispatch(ctx->cmd, groups[p], 1, 1);
      vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                              VK_PIPELINE_STAGE_HOST_BIT,
                           0, 1, &barrier, 0, NULL, 0, NULL);
   }
   submit(ctx);

   for (uint32_t i = 0; i < count; ++i)
      verify_plan(&trees[i], &plans[i]);
}

/* Verify batched multi-phase M5 planning (PLAN_BATCHED, PLAN_PAIRS_BATCHED,
 * and PLAN_COLLAPSE_BATCHED), including mixed SAH-by-area and FAST_BUILD
 * tasks in the same batch where COLLAPSE assigns zero workgroups to the
 * non-area tasks. */
static void
check_batched_plans(struct context *ctx)
{
   /* 1. Heterogeneous unpaired batch: mixed geometry types, flags, and sizes,
    * mixing SAH-by-area and FAST_BUILD (0-group tasks in COLLAPSE). */
   {
      static const struct {
         VkGeometryTypeKHR type;
         enum shape shape;
         enum opacity opacity;
         uint32_t leaves, active, flags;
      } specs[] = {
         {TRIANGLES, RANDOM, OPAQUE, 512, 512, 0},
         {TRIANGLES, BALANCED, MIXED, 400, 350, FAST_BUILD},
         {TRIANGLES, SKEWED, OPAQUE, 385, 385, UPDATE},
         {AABBS, RANDOM, OPAQUE, 450, 400, UPDATE | FAST_BUILD},
         {INSTANCES, RANDOM, OPAQUE, 700, 650, 0},
         {INSTANCES, BALANCED, OPAQUE, 400, 400, FAST_BUILD},
      };
      const uint32_t n = ARRAY_SIZE(specs);
      struct tree trees[ARRAY_SIZE(specs)];
      struct plan plans[ARRAY_SIZE(specs)];
      ctx->used = 0;
      for (uint32_t i = 0; i < n; ++i) {
         make_tree_in_arena(ctx, &trees[i], specs[i].type, specs[i].shape,
                            BOUNDS_NORMAL, specs[i].opacity, specs[i].leaves,
                            specs[i].active);
         plans[i] = prepare_plan(ctx, &trees[i], PLAN_BATCHED, specs[i].flags);
      }
      run_batched_plans(ctx, PLAN_BATCHED, trees, plans, n);
      for (uint32_t i = 0; i < n; ++i)
         free_tree(&trees[i]);
   }

   /* 2. Pure FAST_BUILD batch: skips COLLAPSE completely (5 dispatches). */
   {
      const uint32_t n = 3;
      struct tree trees[3];
      struct plan plans[3];
      ctx->used = 0;
      make_tree_in_arena(ctx, &trees[0], TRIANGLES, RANDOM, BOUNDS_NORMAL,
                         OPAQUE, 420, 420);
      make_tree_in_arena(ctx, &trees[1], INSTANCES, BALANCED, BOUNDS_NORMAL,
                         OPAQUE, 500, 480);
      make_tree_in_arena(ctx, &trees[2], AABBS, SKEWED, BOUNDS_NORMAL,
                         OPAQUE, 390, 390);
      for (uint32_t i = 0; i < n; ++i)
         plans[i] = prepare_plan(ctx, &trees[i], PLAN_BATCHED,
                                 FAST_BUILD | (i == 1 ? UPDATE : 0));
      run_batched_plans(ctx, PLAN_BATCHED, trees, plans, n);
      for (uint32_t i = 0; i < n; ++i)
         free_tree(&trees[i]);
   }

   /* 3. Paired triangle batch (PLAN_PAIRS_BATCHED + PLAN_COLLAPSE_BATCHED). */
   {
      static const struct {
         enum shape shape;
         enum opacity opacity;
         uint32_t leaves, active;
      } specs[] = {
         {BALANCED, OPAQUE, 400, 400},
         {RANDOM, MIXED, 512, 460},
         {SKEWED, UNHINTED, 385, 385},
         {RANDOM, OPAQUE, 700, 700},
      };
      const uint32_t n = ARRAY_SIZE(specs);
      struct tree trees[ARRAY_SIZE(specs)];
      struct plan plans[ARRAY_SIZE(specs)];
      ctx->used = 0;
      for (uint32_t i = 0; i < n; ++i) {
         make_tree_in_arena(ctx, &trees[i], TRIANGLES, specs[i].shape,
                            BOUNDS_NORMAL, specs[i].opacity, specs[i].leaves,
                            specs[i].active);
         pair_records(&trees[i], root_id(&trees[i]));
         plans[i] = prepare_plan(ctx, &trees[i], PLAN_PAIRS_BATCHED, 0);
      }
      run_batched_plans(ctx, PLAN_PAIRS_BATCHED, trees, plans, n);
      for (uint32_t i = 0; i < n; ++i)
         free_tree(&trees[i]);
   }
}

static void
check_tree_ex(struct context *ctx, VkGeometryTypeKHR type, enum shape shape,
              enum bounds_mode bounds, enum opacity opacity, uint32_t leaves,
              uint32_t active)
{
   struct tree t;
   make_tree_ex(ctx, &t, type, shape, bounds, opacity, leaves, active);
   const bool small = t.node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES;
   const uint32_t flags[] = {0, UPDATE, FAST_BUILD, UPDATE | FAST_BUILD};
   for (unsigned f = 0; f < 4; ++f) {
      check_plan(ctx, &t, PLAN, flags[f]);
      if (small)
         check_plan(ctx, &t, fused_planner(flags[f]), flags[f]);
   }
   /* Pairs compare the triangles' own flags. */
   if (type == TRIANGLES && opacity != HINT_WINS) {
      pair_records(&t, root_id(&t));
      check_plan(ctx, &t, PLAN_PAIRS, 0);
      if (small)
         check_plan(ctx, &t, PLAN_FUSED_PAIRS, 0);
   }
   free_tree(&t);
}

static void
check_tree(struct context *ctx, VkGeometryTypeKHR type, enum shape shape,
           enum opacity opacity, uint32_t leaves, uint32_t active)
{
   check_tree_ex(ctx, type, shape, BOUNDS_NORMAL, opacity, leaves, active);
}

/* A plan that fails encodes nothing, whatever it had queued. */
static void
check_failure(struct context *ctx, const struct tree *t, enum planner planner,
              uint32_t flags, uint32_t error)
{
   const size_t mark = ctx->used;
   struct plan p = plan_tree(ctx, t, planner, flags);
   const uint32_t *dispatch =
      (const uint32_t *)((const uint8_t *)p.state + HK_AGX3_PLAN_ENCODE_DISPATCH);
   assert(p.state->error & error);
   assert(p.state->job_count == 0 && dispatch[0] == 0);
   assert(p.envelope->primitive_count == 0);
   assert(p.envelope->opaque_build_word ==
          (error == HK_AGX3_PLAN_EMPTY ? HK_AGX3_PLAN_EMPTY : 0));
   if (error == HK_AGX3_PLAN_EMPTY && (flags & UPDATE)) {
      for (uint32_t id = 0; id < t->node_bound; ++id) {
         assert(p.nodes[id].parent == NONE);
         assert(p.nodes[id].job == NONE);
      }
   }
   ctx->used = mark;
}

static void
check_failures(struct context *ctx, VkGeometryTypeKHR type,
               enum planner planner, uint32_t flags)
{
   struct tree t;
   make_tree(ctx, &t, type, RANDOM, OPAQUE, 100, 100);
   const uint32_t root = root_id(&t);

   /* No active leaf. */
   t.header_map->active_leaf_count = 0;
   t.header_map->ir_internal_node_count = 0;
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_EMPTY);
   t.header_map->active_leaf_count = t.active;
   t.header_map->ir_internal_node_count = t.internals;

   /* Too few slots for the nodes. */
   const uint32_t slot_bound = t.slot_bound;
   t.slot_bound = 40;
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_ALLOCATION);
   t.slot_bound = slot_bound;

   /* A child that is not at a node's offset. */
   struct vk_ir_box_node *box =
      (struct vk_ir_box_node *)(t.ir_map + node_offset(&t, root));
   box->children[1] += 4;
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_INDEX);
   write_box(&t, root);

   /* The root drops the larger of its subtrees, leaving a single internal
    * child and unreachable nodes. Caught by both binary and SAH planners. */
   {
      const uint32_t *child = t.nodes[root].child;
      const unsigned larger =
         t.nodes[child[0]].records > t.nodes[child[1]].records ? 0 : 1;
      box->children[larger] = VK_BVH_INVALID_NODE;
      check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_INDEX);
      write_box(&t, root);
   }

   /* Every node has the next one as both of its children (DAG / duplicate
    * parent). Caught by every planner. */
   for (uint32_t i = 0; i < t.internals; ++i) {
      struct node *n = &t.nodes[t.leaves + i];
      n->child[0] = n->child[1] = i ? t.leaves + i - 1 : 0;
      write_box(&t, t.leaves + i);
   }
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_SHAPE);
   free_tree(&t);

   /* Beside the tree, two internal nodes that each point to the other AND an
    * inactive leaf (so both pass the 2-child check and form a real cycle).
    * The root stays the last node. */
   make_tree(ctx, &t, type, RANDOM, OPAQUE, 100, 50);
   const uint32_t a = root_id(&t), b = a + 1;
   t.nodes[a + 2] = t.nodes[a];
   t.nodes[a].child[0] = b;
   t.nodes[a].child[1] = 50;
   t.nodes[b].child[0] = a;
   t.nodes[b].child[1] = 51;
   for (uint32_t i = a; i <= a + 2; ++i)
      write_box(&t, i);
   t.internals += 2;
   t.header_map->ir_internal_node_count = t.internals;
   check_failure(ctx, &t, planner, flags, HK_AGX3_PLAN_CYCLE);
   free_tree(&t);
}

/* The words of a nonempty image outside its nodes. `inverse` holds the bits of
 * one over the area sum of its bounds, or 0 for bounds the build refuses: those
 * leave a header that is never hit and the metadata, but no descriptor. */
static void
check_envelope(struct context *ctx, VkGeometryTypeKHR type, uint32_t resource_id,
               struct vk_aabb box, uint32_t inverse)
{
   enum { END_SLOT = 9, LEAVES = 5, PRIMITIVES = 4, NODES = 3, DEPTH = 2 };
   const bool instances = type == INSTANCES;
   const uint32_t tail = END_SLOT * 64, pointers = tail + LEAVES * 64;
   const uint32_t descriptor = instances ? pointers + LEAVES * 16 : tail;
   const uint32_t size = descriptor + 184;
   const uint32_t bytes = size + LIBAGX_M5_AS_METADATA_BYTES + 64;

   ctx->used = 0;
   uint64_t image_gpu, job_gpu, bounds_gpu, status_gpu;
   uint32_t *image = alloc_arena(ctx, bytes, 1024, &image_gpu);
   struct hk_agx3_envelope_job *job = alloc_arena(ctx, sizeof(*job), 64, &job_gpu);
   struct vk_ir_node *bounds = alloc_arena(ctx, sizeof(*bounds), 64, &bounds_gpu);
   uint32_t *status = alloc_arena(ctx, 64, 64, &status_gpu);
   uint32_t want[512];
   assert(bytes <= sizeof(want));
   memset(image, 0xee, bytes);
   memset(want, 0xee, sizeof(want));
   *status = NONE;
   bounds->aabb = box;
   const uint32_t opaque_build_word = 0x12345678;
   *job = (struct hk_agx3_envelope_job){
      .bounds = bounds_gpu, .output_bvh = image_gpu, .end_slot = END_SLOT,
      .primitive_count = PRIMITIVES, .node_count = NODES, .depth = DEPTH,
      .opaque_build_word = opaque_build_word, .resource_id = resource_id,
      .geometry_type = type, .leaf_bound = LEAVES,
   };

   uint32_t *h = &want[64 / 4], *d = &want[descriptor / 4];
   const uint32_t image_lo = image_gpu, image_hi = image_gpu >> 32;
   const uint32_t pointer_table = instances ? pointers : tail;
   uint32_t header[32] = {
      instances ? 0x8300f032 : 0x2300f032, 0x08000000, size, 0,
      fui(box.min.x), fui(box.min.y), fui(box.min.z),
      fui(box.max.x), fui(box.max.y), fui(box.max.z),
      tail, 0, descriptor, 0, descriptor, 0, pointer_table, 0, tail, 0,
      image_lo, image_hi, tail, 0, 1, 0, 0, 0,
      resource_id ? resource_id : 1, 0,
      instances ? 0x41d00000 : opaque_build_word, 0x01000000,
   };
   if (!inverse) {
      for (uint32_t i = 4; i < 10; ++i)
         header[i] = 0x7fc00000; /* NaN bounds */
      header[24] = 0; /* not ready */
      header[28] = 0; /* no ID */
   }
   const uint32_t leaf_type = type == AABBS ? 4 : 2;
   const uint32_t blas[46] = {
      PRIMITIVES, PRIMITIVES, 0, 0, NODES, DEPTH, 1, 0, 1, 0, 0, 0, 0, 0x3f800000,
      0, 0, leaf_type, 1, 0, 0, leaf_type, 10, 0, 0, 0, 0, 0, inverse, 0x01000000,
      0x01000000, 0x101, 0x10000, 0x10000, 0x00ff0001, 0x02000000, 0x01000005,
      0x03000000, 1, 0, 0x3f800000, 0, 0, 0, 0, 0, 0,
   };
   const uint32_t tlas[46] = {
      PRIMITIVES, 0, 0, PRIMITIVES, NODES, DEPTH, 0, PRIMITIVES, 1, 0, 0, 0, 0,
      0x3f800000, 0, 0, 8, 0, 0, 0, 8, 18, 0, 6, 1, 1, 1, inverse, 0x01000000, 0,
      0x100, 0x10000, 0x10000, 0x00ff0001, 0x02000000, 5, 0x03000002, 1, 0,
      0x3f800000, 0, 0, 0, 0, 0, 0,
   };
   const struct libagx_m5_as_metadata metadata = {4096, 512};
   memcpy(h, header, sizeof(header));
   if (inverse)
      memcpy(d, instances ? tlas : blas, sizeof(blas));
   memcpy(&want[size / 4], &metadata, sizeof(metadata));

   const struct hk_m5_envelope_args push = {
      .jobs = job_gpu, .status = status_gpu, .job_count = 1,
      .retained_offset = metadata.retained_offset,
      .retained_bytes = metadata.retained_bytes,
   };
   begin(ctx, ctx->envelope);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(push), &push);
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   submit(ctx);
   const uint32_t want_status = inverse ? HK_AGX3_LEAF_SUCCESS : HK_AGX3_LEAF_RANGE;
   if (*status != want_status)
      fprintf(stderr, "envelope of (%g %g %g)-(%g %g %g): status %u, not %u\n",
              box.min.x, box.min.y, box.min.z, box.max.x, box.max.y, box.max.z,
              *status, want_status);
   assert(*status == want_status);
   for (uint32_t i = 0; i < bytes / 4; ++i) {
      if (image[i] != want[i])
         fprintf(stderr, "envelope word %u: %08x, not %08x\n", i, image[i], want[i]);
      assert(image[i] == want[i]);
   }
}

static struct vk_aabb
cube(float half)
{
   return (struct vk_aabb){{-half, -half, -half}, {half, half, half}};
}

/* Bounds that fit the nodes build, also where their area sum leaves the range
 * of float32: the sum is clamped to the closest normal value. */
static void
check_envelope_range(struct context *ctx, VkGeometryTypeKHR type)
{
   const uint32_t largest = 0x00200000; /* 1 / FLT_MAX */
   const uint32_t smallest = 0x7e800000; /* 1 / FLT_MIN */
   const struct vk_aabb flat = {{0, -1e20f, -1e20f}, {0, 1e20f, 1e20f}};

   check_envelope(ctx, type, 9, cube(1e18f), 0x01e2dadd);
   check_envelope(ctx, type, 9, cube(5e18f), 0x00244bfa);
   check_envelope(ctx, type, 9, cube(1e19f), largest);
   check_envelope(ctx, type, 9, cube(1e20f), largest);
   check_envelope(ctx, type, 9, cube(1e38f), largest);
   check_envelope(ctx, type, 9, flat, largest);
   check_envelope(ctx, type, 9, cube(1e-20f), smallest);
   check_envelope(ctx, type, 9, cube(1e-30f), smallest);
   check_envelope(ctx, type, 9, cube(FLT_MAX / 2), 0); /* from its rounded origin */
   check_envelope(ctx, type, 9, cube(FLT_MAX), 0);
}

static float
random_float(uint32_t seed, int scale)
{
   return ldexpf((float)(int32_t)hash(seed) / 0x1p31f, scale);
}

/* Inner nodes over boxes of every size a root exponent can express. Child
 * bounds are the division by the root's step, rounded outwards. */
static void
check_root_bounds(struct context *ctx)
{
   enum { JOBS = 4096 };
   ctx->used = 0;
   uint64_t boxes_gpu, jobs_gpu, nodes_gpu, status_gpu, state_gpu;
   struct vk_ir_node *boxes = alloc_arena(ctx, JOBS * 8 * sizeof(*boxes), 64, &boxes_gpu);
   struct hk_agx3_leaf_job *jobs = alloc_arena(ctx, JOBS * sizeof(*jobs), 64, &jobs_gpu);
   uint64_t *nodes = alloc_arena(ctx, JOBS * 64, 64, &nodes_gpu);
   uint32_t *status = alloc_arena(ctx, JOBS * 4, 64, &status_gpu);
   struct hk_agx3_plan_state *state =
      alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &state_gpu);
   memset(nodes, 0xee, JOBS * 64);
   memset(status, 0xff, JOBS * 4);
   /* A build bounds the encoding by its plan's job count. */
   *state = (struct hk_agx3_plan_state){.job_count = JOBS};
   for (uint32_t j = 0; j < JOBS; ++j) {
      const int scale = (int)(j % 200) - 80;
      jobs[j] = (struct hk_agx3_leaf_job){
         .intermediate_bvh = boxes_gpu, .output_bvh = nodes_gpu, .root_slot = j,
         .child_slot = 0x23456 + j, .child_count = 1 + hash(j) % 8,
         .node_kind = HK_AGX3_NODE_INNER,
      };
      for (uint32_t c = 0; c < 8; ++c) {
         struct vk_aabb *box = &boxes[j * 8 + c].aabb;
         float lo[3], hi[3];
         for (unsigned a = 0; a < 3; ++a) {
            const uint32_t seed = (j * 8 + c) * 6 + a;
            lo[a] = random_float(seed, scale);
            hi[a] = lo[a] + fabsf(random_float(seed + 3, scale - (int)(j % 9)));
         }
         if (j % 4 == 0) {
            /* End one axis just above the top grid line of its smallest step.
             * The extent rounds down to 127 steps there, so only the next
             * step reaches the maximum. Keep the maximum a normal number
             * where the grid ends at zero: shaders may flush denormals. */
            const float s = ldexpf(1.0f, (int)(j / 4 % 97) - 48);
            const float base = s * ((int)(hash(j) % 127) - 190);
            const float top = base + 127 * s;
            const unsigned a = j / 4 % 3;
            lo[a] = base + c * s;
            hi[a] = c + 1 < jobs[j].child_count
                       ? lo[a] + s
                       : fmaxf(nextafterf(top, INFINITY), top + s * 0x1p-20f);
         }
         memcpy(&box->min, lo, sizeof(lo));
         memcpy(&box->max, hi, sizeof(hi));
         jobs[j].triangle_offsets[c] = (j * 8 + c) * sizeof(*boxes);
      }
   }

   const struct hk_agx3_leaf_args push = {
      .jobs = jobs_gpu, .status = status_gpu, .job_count = JOBS,
      .counts = state_gpu,
   };
   begin(ctx, ctx->node);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(push), &push);
   vkCmdDispatch(ctx->cmd, JOBS / HK_AGX3_NODE_JOBS_PER_GROUP, 1, 1);
   submit(ctx);

   for (uint32_t j = 0; j < JOBS; ++j) {
      const uint64_t *root = &nodes[j * 8];
      const uint32_t count = jobs[j].child_count, slot = jobs[j].child_slot;
      assert(status[j] == HK_AGX3_LEAF_SUCCESS);
      const uint32_t exponent[3] = {
         (root[0] >> 8) & 255, (root[4] >> 8) & 255, root[4] & 255,
      };
      float base[3], step[3];
      for (unsigned a = 0; a < 3; ++a) {
         const uint32_t bits = (uint32_t)(root[a + 1] & 0xffff) << 16;
         memcpy(&base[a], &bits, sizeof(bits));
         assert(exponent[a] >= 1 && exponent[a] <= 249);
         step[a] = ldexpf(1.0f, (int)exponent[a] - 127);
      }
      for (uint32_t t = 0; t < 8; ++t) {
         uint32_t word = t == 0   ? 0xa0 | exponent[0] << 8
                         : t <= 3 ? root[t] & 0xffff
                         : t == 4 ? exponent[1] << 8 | exponent[2]
                         : t == 5 ? slot >> 16
                         : t == 6 ? slot & 0xffff
                                  : 0x1f00 | (count == 8 ? 0 : count);
         uint32_t high = 0;
         if (t < count) {
            const struct vk_aabb *box = &boxes[j * 8 + t].aabb;
            const float lo[3] = {box->min.x, box->min.y, box->min.z};
            const float hi[3] = {box->max.x, box->max.y, box->max.z};
            uint32_t qlo[3], qhi[3];
            for (unsigned a = 0; a < 3; ++a) {
               qlo[a] = floorf((lo[a] - base[a]) / step[a]);
               qhi[a] = ceilf((hi[a] - base[a]) / step[a]);
               while (qlo[a] && base[a] + qlo[a] * step[a] > lo[a])
                  --qlo[a];
               while (qhi[a] < 127 && base[a] + qhi[a] * step[a] < hi[a])
                  ++qhi[a];
               assert(qlo[a] <= qhi[a] && qhi[a] <= 127);
               assert(base[a] + qlo[a] * step[a] <= lo[a]);
               assert(base[a] + qhi[a] * step[a] >= hi[a]);
            }
            word |= HK_AGX3_M5_ROOT_BOUNDS_LO(qhi);
            high = HK_AGX3_M5_ROOT_BOUNDS_HI(qlo, qhi);
         }
         assert(root[t] == (word | (uint64_t)high << 32));
      }
   }
}

struct spatial_item {
   uint32_t id;
   float c[3];
};

static uint32_t g_sort_axis;

static int
cmp_spatial_item(const void *pa, const void *pb)
{
   const struct spatial_item *a = pa, *b = pb;
   if (a->c[g_sort_axis] < b->c[g_sort_axis])
      return -1;
   if (a->c[g_sort_axis] > b->c[g_sort_axis])
      return 1;
   return a->id < b->id ? -1 : a->id > b->id ? 1 : 0;
}

static uint32_t
make_spatial_subtree(struct tree *t, struct spatial_item *items, uint32_t count)
{
   if (count == 1)
      return items[0].id;
   float lo[3] = {INFINITY, INFINITY, INFINITY};
   float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
   for (uint32_t i = 0; i < count; ++i) {
      for (unsigned a = 0; a < 3; ++a) {
         if (items[i].c[a] < lo[a]) lo[a] = items[i].c[a];
         if (items[i].c[a] > hi[a]) hi[a] = items[i].c[a];
      }
   }
   uint32_t axis = 0;
   if (hi[1] - lo[1] > hi[axis] - lo[axis]) axis = 1;
   if (hi[2] - lo[2] > hi[axis] - lo[axis]) axis = 2;
   g_sort_axis = axis;
   qsort(items, count, sizeof(*items), cmp_spatial_item);

   /* Mildly asymmetric spatial split mirrors H-PLOC / LBVH trees so SAH DP
    * finds strictly better 8-way collapses than fixed 3-level binary collapse. */
   const uint32_t split = count <= 3 ? count / 2
                          : (count * (1u + (hash(count ^ items[0].id) % 3u))) / 4u;
   const uint32_t left = CLAMP(split, 1u, count - 1u);
   const uint32_t a = make_spatial_subtree(t, items, left);
   const uint32_t b = make_spatial_subtree(t, items + left, count - left);
   const uint32_t id = t->leaves + t->numbers[t->internals++];
   struct node *n = &t->nodes[id];
   const struct node *l = &t->nodes[a], *r = &t->nodes[b];
   *n = (struct node){
      .child = {a, b},
      .records = l->records + r->records,
      .opacities = l->opacities | r->opacities,
   };
   for (unsigned k = 0; k < 3; ++k) {
      n->lo[k] = fminf(l->lo[k], r->lo[k]);
      n->hi[k] = fmaxf(l->hi[k], r->hi[k]);
   }
   return id;
}

static void
make_spatial_tree(struct context *ctx, struct tree *t, VkGeometryTypeKHR type,
                  uint32_t count)
{
   struct hk_agx3_as_layout layout;
   assert(count >= 16 && hk_agx3_as_layout_init(count, &layout));
   *t = (struct tree){
      .type = type, .shape = RANDOM, .bounds = BOUNDS_NORMAL, .opacity = OPAQUE,
      .leaves = count, .active = count,
      .node_bound = layout.node_bound, .slot_bound = layout.slot_bound,
   };
   ctx->used = 0;
   t->nodes = calloc(layout.node_bound, sizeof(*t->nodes));
   t->numbers = calloc(count, sizeof(*t->numbers));
   assert(t->nodes && t->numbers);
   const size_t bytes = node_offset(t, layout.node_bound);
   t->ir_map = alloc_arena(ctx, bytes, 64, &t->ir);
   t->header_map = alloc_arena(ctx, sizeof(*t->header_map), 64, &t->header);
   memset(t->ir_map, 0, bytes);
   memset(t->header_map, 0, sizeof(*t->header_map));
   if (type == INSTANCES) {
      uint32_t *blas = alloc_arena(ctx, 1024, 1024, &t->dummy_blas);
      memset(blas, 0, 1024);
      blas[160 / 4] = 1u;
      blas[176 / 4] = 1u;
   }

   const uint32_t internals = count - 1;
   for (uint32_t i = 0; i < internals; ++i)
      t->numbers[i] = i;

   for (uint32_t i = 0; i < count; ++i) {
      struct node *n = &t->nodes[i];
      *n = (struct node){.child = {NONE, NONE}, .records = 1, .opaque = true, .opacities = 1};
      if (type == TRIANGLES) {
         const uint32_t q = i / 2;
         const uint32_t cluster = q % 16;
         const float cx = 40.0f * (cluster % 4) + (float)(hash(q * 3 + 0) % 24);
         const float cy = 40.0f * (cluster / 4) + (float)(hash(q * 3 + 1) % 24);
         const float cz = (float)(hash(q * 3 + 2) % 32);
         const float sz = (q % 13 == 0) ? 8.0f : 1.5f;
         const float v[4][3] = {
            {cx, cy, cz},
            {cx + sz, cy, cz + 0.5f},
            {cx, cy + sz, cz - 0.5f},
            {cx + sz, cy + sz, cz},
         };
         const unsigned corners[2][3] = {{0, 1, 2}, {3, 2, 1}};
         struct vk_ir_triangle_node *ir =
            (struct vk_ir_triangle_node *)(t->ir_map + node_offset(t, i));
         for (unsigned k = 0; k < 3; ++k)
            memcpy(ir->coords[k], v[corners[i & 1][k]], sizeof(ir->coords[k]));
         ir->triangle_id = i;
         ir->geometry_id_and_flags = VK_GEOMETRY_OPAQUE;
         for (unsigned a = 0; a < 3; ++a) {
            n->lo[a] = fminf(v[corners[i & 1][0]][a],
                             fminf(v[corners[i & 1][1]][a], v[corners[i & 1][2]][a]));
            n->hi[a] = fmaxf(v[corners[i & 1][0]][a],
                             fmaxf(v[corners[i & 1][1]][a], v[corners[i & 1][2]][a]));
         }
      } else {
         /* Clustered city-block boxes with mixed landmark and prop sizes. */
         const uint32_t blk = i % 16;
         const float bx = 60.0f * (blk % 4), by = 60.0f * (blk / 4);
         const float ext = (i % 19 == 0) ? 28.0f : (i % 7 == 0) ? 8.0f : 2.0f;
         n->lo[0] = bx + (float)(hash(i * 6 + 0) % 40);
         n->lo[1] = by + (float)(hash(i * 6 + 1) % 40);
         n->lo[2] = (float)(hash(i * 6 + 2) % 40);
         n->hi[0] = n->lo[0] + ext * (0.5f + (float)(hash(i * 6 + 3) % 16) / 16.0f);
         n->hi[1] = n->lo[1] + ext * (0.5f + (float)(hash(i * 6 + 4) % 16) / 16.0f);
         n->hi[2] = n->lo[2] + ext * (0.5f + (float)(hash(i * 6 + 5) % 16) / 16.0f);
         if (type == AABBS) {
            struct vk_ir_aabb_node *ir =
               (struct vk_ir_aabb_node *)(t->ir_map + node_offset(t, i));
            ir->primitive_id = i;
            ir->geometry_id_and_flags = VK_GEOMETRY_OPAQUE;
         } else {
            struct vk_ir_instance_node *ir =
               (struct vk_ir_instance_node *)(t->ir_map + node_offset(t, i));
            ir->otw_matrix.values[0][0] = 1.0f;
            ir->otw_matrix.values[1][1] = 1.0f;
            ir->otw_matrix.values[2][2] = 1.0f;
            ir->base_ptr = t->dummy_blas;
            ir->custom_instance_and_mask = (i & 0xffffffu) | (0xffu << 24);
            ir->instance_id = i;
         }
      }
      struct vk_ir_node *base =
         (struct vk_ir_node *)(t->ir_map + node_offset(t, i));
      memcpy(&base->aabb.min, n->lo, sizeof(n->lo));
      memcpy(&base->aabb.max, n->hi, sizeof(n->hi));
   }

   /* For triangles, group each quad (2q, 2q+1) as a leaf pair first so
    * PLAN_PAIRS pairs every quad cleanly. */
   const uint32_t item_count = type == TRIANGLES ? count / 2 : count;
   struct spatial_item *items = calloc(item_count, sizeof(*items));
   assert(items);
   for (uint32_t i = 0; i < item_count; ++i) {
      if (type == TRIANGLES) {
         const uint32_t a = i * 2, b = i * 2 + 1;
         const uint32_t pid = t->leaves + t->numbers[t->internals++];
         struct node *pn = &t->nodes[pid];
         *pn = (struct node){
            .child = {a, b}, .records = 2, .opacities = 1,
         };
         for (unsigned k = 0; k < 3; ++k) {
            pn->lo[k] = fminf(t->nodes[a].lo[k], t->nodes[b].lo[k]);
            pn->hi[k] = fmaxf(t->nodes[a].hi[k], t->nodes[b].hi[k]);
         }
         items[i].id = pid;
         for (unsigned k = 0; k < 3; ++k)
            items[i].c[k] = 0.5f * (pn->lo[k] + pn->hi[k]);
      } else {
         items[i].id = i;
         for (unsigned k = 0; k < 3; ++k)
            items[i].c[k] = 0.5f * (t->nodes[i].lo[k] + t->nodes[i].hi[k]);
      }
   }
   make_spatial_subtree(t, items, item_count);
   free(items);
   assert(t->internals == internals);
   for (uint32_t i = 0; i < internals; ++i)
      write_box(t, count + i);
   t->header_map->active_leaf_count = count;
   t->header_map->ir_internal_node_count = internals;
}

static bool
ray_aabb_hit(const float o[3], const float inv_d[3], float tmin, float tmax,
             const float lo[3], const float hi[3], float *t_near_out)
{
   float t0 = tmin, t1 = tmax;
   for (unsigned a = 0; a < 3; ++a) {
      float a0 = (lo[a] - o[a]) * inv_d[a];
      float a1 = (hi[a] - o[a]) * inv_d[a];
      if (a0 > a1) { float tmp = a0; a0 = a1; a1 = tmp; }
      if (a0 > t0) t0 = a0;
      if (a1 < t1) t1 = a1;
      if (t0 > t1) return false;
   }
   *t_near_out = t0;
   return true;
}

static bool
ray_tri_hit(const float o[3], const float d[3], float tmin, float tmax,
            const float p0[3], const float p1[3], const float p2[3],
            float *t_out)
{
   const float e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
   const float e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
   const float h[3] = {
      d[1] * e2[2] - d[2] * e2[1],
      d[2] * e2[0] - d[0] * e2[2],
      d[0] * e2[1] - d[1] * e2[0],
   };
   const float det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
   if (fabsf(det) < 1e-12f)
      return false;
   const float inv = 1.0f / det;
   const float s[3] = {o[0] - p0[0], o[1] - p0[1], o[2] - p0[2]};
   const float u = inv * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
   if (u < 0.0f || u > 1.0f)
      return false;
   const float q[3] = {
      s[1] * e1[2] - s[2] * e1[1],
      s[2] * e1[0] - s[0] * e1[2],
      s[0] * e1[1] - s[1] * e1[0],
   };
   const float v = inv * (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]);
   if (v < 0.0f || u + v > 1.0f)
      return false;
   const float t = inv * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
   if (t < tmin || t > tmax)
      return false;
   *t_out = t;
   return true;
}

static void
decode_node_header(const uint64_t *node, uint32_t *kind_out, uint32_t *count_out,
                   uint32_t *child_slot_out, float base[3], float step[3])
{
   const uint32_t w7 = (uint32_t)(node[7] & 0xffffu);
   if ((w7 & 0xff00u) == 0x1f00u) {
      *kind_out = HK_AGX3_NODE_INNER;
      *count_out = (w7 & 0xffu) ? (w7 & 0xffu) : 8u;
   } else if ((w7 & 0xff00u) == 0x1a00u) {
      *kind_out = HK_AGX3_NODE_INSTANCES;
      *count_out = (w7 & 0x3fu) == 0x3fu ? 8u : ((w7 & 0x3fu) >> 3);
   } else if ((w7 & 0xffc0u) == 0x18c0u) {
      *kind_out = HK_AGX3_NODE_AABBS;
      *count_out = (w7 & 0x3fu) == 0x3fu ? 8u : ((w7 & 0x3fu) >> 3);
   } else if ((w7 & 0x40c0u) == 0x40c0u) {
      *kind_out = HK_AGX3_NODE_LEAF;
      *count_out = (w7 & 0x3fu) == 0x3fu ? 8u : ((w7 & 0x3fu) >> 3);
   } else {
      fprintf(stderr, "Unexpected native node word7: 0x%04x\n", w7);
      abort();
   }
   assert(*count_out >= 1u && *count_out <= 8u);
   *child_slot_out =
      (((uint32_t)(node[5] & 0xffffu)) << 16) | (uint32_t)(node[6] & 0xffffu);
   const uint32_t exp[3] = {
      (uint32_t)((node[0] >> 8) & 0xffu),
      (uint32_t)((node[4] >> 8) & 0xffu),
      (uint32_t)(node[4] & 0xffu),
   };
   for (unsigned a = 0; a < 3; ++a) {
      const uint32_t bits = (uint32_t)(node[a + 1] & 0xffffu) << 16;
      memcpy(&base[a], &bits, sizeof(bits));
      assert(exp[a] >= 1u && exp[a] <= 249u);
      step[a] = ldexpf(1.0f, (int)exp[a] - 127);
   }
}

static void
decode_child_bounds(uint64_t w, const float base[3], const float step[3],
                    float lo[3], float hi[3])
{
   const uint32_t qlo[3] = {
      (uint32_t)((w >> 57) & 0x7fu),
      (uint32_t)((w >> 50) & 0x7fu),
      (uint32_t)((w >> 43) & 0x7fu),
   };
   const uint32_t qhi[3] = {
      (uint32_t)((w >> 36) & 0x7fu),
      (uint32_t)((w >> 29) & 0x7fu),
      (uint32_t)((w >> 22) & 0x7fu),
   };
   for (unsigned a = 0; a < 3; ++a) {
      assert(qlo[a] <= qhi[a] && qhi[a] <= 127u);
      lo[a] = base[a] + (float)qlo[a] * step[a];
      hi[a] = base[a] + (float)qhi[a] * step[a];
   }
}

static void
validate_native_subtree(const struct tree *t, const uint8_t *image,
                        uint32_t end_slot, uint32_t slot, bool *seen,
                        float sub_lo[3], float sub_hi[3])
{
   assert(slot < end_slot);
   const uint64_t *node = (const uint64_t *)(image + (size_t)slot * 64u);
   uint32_t kind, count, child_slot;
   float base[3], step[3];
   decode_node_header(node, &kind, &count, &child_slot, base, step);
   for (unsigned a = 0; a < 3; ++a) {
      sub_lo[a] = INFINITY;
      sub_hi[a] = -INFINITY;
   }

   for (uint32_t c = 0; c < count; ++c) {
      float clo[3], chi[3];
      decode_child_bounds(node[c], base, step, clo, chi);
      if (kind == HK_AGX3_NODE_INNER) {
         float glo[3], ghi[3];
         validate_native_subtree(t, image, end_slot, child_slot + c, seen,
                                 glo, ghi);
         for (unsigned a = 0; a < 3; ++a) {
            assert(clo[a] <= glo[a] && chi[a] >= ghi[a]);
            if (glo[a] < sub_lo[a]) sub_lo[a] = glo[a];
            if (ghi[a] > sub_hi[a]) sub_hi[a] = ghi[a];
         }
      } else if (kind == HK_AGX3_NODE_INSTANCES) {
         assert(t->type == INSTANCES);
         assert(child_slot + 2u * c + 2u <= end_slot);
         const uint32_t *rec =
            (const uint32_t *)(image + (size_t)(child_slot + 2u * c) * 64u);
         assert(rec[0] == 26u && rec[1] == 1u && rec[3] == 0xffu);
         const uint32_t id = rec[25];
         assert(id < t->active && !seen[id]);
         seen[id] = true;
         for (unsigned a = 0; a < 3; ++a) {
            assert(clo[a] <= t->nodes[id].lo[a] && chi[a] >= t->nodes[id].hi[a]);
            if (t->nodes[id].lo[a] < sub_lo[a]) sub_lo[a] = t->nodes[id].lo[a];
            if (t->nodes[id].hi[a] > sub_hi[a]) sub_hi[a] = t->nodes[id].hi[a];
         }
      } else if (kind == HK_AGX3_NODE_AABBS) {
         assert(t->type == AABBS);
         const uint32_t *rec =
            (const uint32_t *)(image + (size_t)child_slot * 64u +
                               (size_t)c * HK_AGX3_M5_AABB_RECORD_B);
         assert(rec[0] == 0x18u);
         float rlo[3], rhi[3];
         memcpy(rlo, &rec[1], sizeof(rlo));
         memcpy(rhi, &rec[4], sizeof(rhi));
         const uint32_t id = rec[8];
         assert(id < t->active && !seen[id]);
         seen[id] = true;
         for (unsigned a = 0; a < 3; ++a) {
            assert(rlo[a] == t->nodes[id].lo[a] && rhi[a] == t->nodes[id].hi[a]);
            assert(clo[a] <= rlo[a] && chi[a] >= rhi[a]);
            if (rlo[a] < sub_lo[a]) sub_lo[a] = rlo[a];
            if (rhi[a] > sub_hi[a]) sub_hi[a] = rhi[a];
         }
      } else {
         assert(kind == HK_AGX3_NODE_LEAF && t->type == TRIANGLES);
         const uint32_t blocks = HK_AGX3_M5_QTB_BLOCK_COUNT(count);
         assert(child_slot + blocks + c < end_slot);
         const uint32_t *rec =
            (const uint32_t *)(image + (size_t)(child_slot + blocks + c) * 64u);
         assert((rec[0] & 0x40u) != 0u);
         const uint32_t prim0 = rec[14] & 0x3fffffffu;
         const uint32_t prim1 = rec[15] & 0x3fffffffu;
         assert(prim0 < t->active && !seen[prim0]);
         seen[prim0] = true;
         for (unsigned a = 0; a < 3; ++a) {
            assert(clo[a] <= t->nodes[prim0].lo[a] &&
                   chi[a] >= t->nodes[prim0].hi[a]);
            if (t->nodes[prim0].lo[a] < sub_lo[a]) sub_lo[a] = t->nodes[prim0].lo[a];
            if (t->nodes[prim0].hi[a] > sub_hi[a]) sub_hi[a] = t->nodes[prim0].hi[a];
         }
         if (prim1 != prim0) {
            assert(prim1 < t->active && !seen[prim1]);
            seen[prim1] = true;
            for (unsigned a = 0; a < 3; ++a) {
               assert(clo[a] <= t->nodes[prim1].lo[a] &&
                      chi[a] >= t->nodes[prim1].hi[a]);
               if (t->nodes[prim1].lo[a] < sub_lo[a]) sub_lo[a] = t->nodes[prim1].lo[a];
               if (t->nodes[prim1].hi[a] > sub_hi[a]) sub_hi[a] = t->nodes[prim1].hi[a];
            }
         }
      }
   }
}

struct ray_hit {
   uint32_t prim;
   float t;
   uint64_t visits;
};

static struct ray_hit
trace_native_bvh(const struct tree *t, const uint8_t *image,
                 const float o[3], const float d[3], float tmax)
{
   const float inv_d[3] = {1.0f / d[0], 1.0f / d[1], 1.0f / d[2]};
   struct ray_hit hit = {.prim = NONE, .t = tmax, .visits = 0};
   uint32_t stack_slot[128];
   float stack_t[128];
   uint32_t sp = 1;
   stack_slot[0] = 0;
   stack_t[0] = 0.0f;

   while (sp > 0) {
      --sp;
      if (stack_t[sp] > hit.t)
         continue;
      ++hit.visits;
      const uint64_t *node =
         (const uint64_t *)(image + (size_t)stack_slot[sp] * 64u);
      uint32_t kind, count, child_slot;
      float base[3], step[3];
      decode_node_header(node, &kind, &count, &child_slot, base, step);

      if (kind == HK_AGX3_NODE_INNER) {
         uint32_t h_slots[8];
         float h_ts[8];
         uint32_t nh = 0;
         for (uint32_t c = 0; c < count; ++c) {
            float clo[3], chi[3], tn;
            decode_child_bounds(node[c], base, step, clo, chi);
            if (ray_aabb_hit(o, inv_d, 0.0f, hit.t, clo, chi, &tn)) {
               h_slots[nh] = child_slot + c;
               h_ts[nh] = tn;
               ++nh;
            }
         }
         /* Push farthest first so nearest is popped first. */
         for (uint32_t i = 0; i < nh; ++i)
            for (uint32_t j = i + 1; j < nh; ++j)
               if (h_ts[j] > h_ts[i]) {
                  float ft = h_ts[i]; h_ts[i] = h_ts[j]; h_ts[j] = ft;
                  uint32_t fs = h_slots[i]; h_slots[i] = h_slots[j]; h_slots[j] = fs;
               }
         for (uint32_t i = 0; i < nh; ++i) {
            assert(sp < ARRAY_SIZE(stack_slot));
            stack_slot[sp] = h_slots[i];
            stack_t[sp] = h_ts[i];
            ++sp;
         }
      } else {
         for (uint32_t c = 0; c < count; ++c) {
            float clo[3], chi[3], tn;
            decode_child_bounds(node[c], base, step, clo, chi);
            if (!ray_aabb_hit(o, inv_d, 0.0f, hit.t, clo, chi, &tn))
               continue;
            if (kind == HK_AGX3_NODE_INSTANCES) {
               const uint32_t *rec =
                  (const uint32_t *)(image + (size_t)(child_slot + 2u * c) * 64u);
               const uint32_t id = rec[25];
               float th;
               if (ray_aabb_hit(o, inv_d, 0.0f, hit.t, t->nodes[id].lo,
                                t->nodes[id].hi, &th) &&
                   (th < hit.t || (th == hit.t && id < hit.prim))) {
                  hit.t = th;
                  hit.prim = id;
               }
            } else if (kind == HK_AGX3_NODE_AABBS) {
               const uint32_t *rec =
                  (const uint32_t *)(image + (size_t)child_slot * 64u +
                                     (size_t)c * HK_AGX3_M5_AABB_RECORD_B);
               float rlo[3], rhi[3], th;
               memcpy(rlo, &rec[1], sizeof(rlo));
               memcpy(rhi, &rec[4], sizeof(rhi));
               const uint32_t id = rec[8];
               if (ray_aabb_hit(o, inv_d, 0.0f, hit.t, rlo, rhi, &th) &&
                   (th < hit.t || (th == hit.t && id < hit.prim))) {
                  hit.t = th;
                  hit.prim = id;
               }
            } else {
               const uint32_t blocks = HK_AGX3_M5_QTB_BLOCK_COUNT(count);
               const uint32_t *rec =
                  (const uint32_t *)(image + (size_t)(child_slot + blocks + c) * 64u);
               float x[4], y[4], z[4];
               memcpy(x, &rec[1], sizeof(x));
               memcpy(y, &rec[5], sizeof(y));
               memcpy(z, &rec[9], sizeof(z));
               const float p0[3] = {x[0], y[0], z[0]};
               const float p1[3] = {x[1], y[1], z[1]};
               const float p2[3] = {x[2], y[2], z[2]};
               const float p3[3] = {x[3], y[3], z[3]};
               const uint32_t prim0 = rec[14] & 0x3fffffffu;
               const uint32_t prim1 = rec[15] & 0x3fffffffu;
               float th;
               if (ray_tri_hit(o, d, 0.0f, hit.t, p0, p1, p2, &th) &&
                   (th < hit.t || (th == hit.t && prim0 < hit.prim))) {
                  hit.t = th;
                  hit.prim = prim0;
               }
               if (prim1 != prim0 &&
                   ray_tri_hit(o, d, 0.0f, hit.t, p2, p1, p3, &th) &&
                   (th < hit.t || (th == hit.t && prim1 < hit.prim))) {
                  hit.t = th;
                  hit.prim = prim1;
               }
            }
         }
      }
   }
   return hit;
}

static struct ray_hit
trace_bruteforce(const struct tree *t, const float o[3], const float d[3],
                 float tmax)
{
   const float inv_d[3] = {1.0f / d[0], 1.0f / d[1], 1.0f / d[2]};
   struct ray_hit hit = {.prim = NONE, .t = tmax, .visits = 0};
   for (uint32_t i = 0; i < t->active; ++i) {
      float th;
      if (t->type == TRIANGLES) {
         const struct vk_ir_triangle_node *ir =
            (const struct vk_ir_triangle_node *)(t->ir_map + node_offset(t, i));
         if (ray_tri_hit(o, d, 0.0f, hit.t, ir->coords[0], ir->coords[1],
                         ir->coords[2], &th) &&
             (th < hit.t || (th == hit.t && i < hit.prim))) {
            hit.t = th;
            hit.prim = i;
         }
      } else {
         if (ray_aabb_hit(o, inv_d, 0.0f, hit.t, t->nodes[i].lo,
                          t->nodes[i].hi, &th) &&
             (th < hit.t || (th == hit.t && i < hit.prim))) {
            hit.t = th;
            hit.prim = i;
         }
      }
   }
   return hit;
}

static uint8_t *
encode_native_image(struct context *ctx, const struct tree *t,
                    enum planner planner, uint32_t flags, bool top_level,
                    uint32_t *jobs_out, uint32_t *end_slot_out)
{
   struct hk_agx3_as_layout layout;
   assert(hk_agx3_as_layout_init(t->leaves, &layout));
   const size_t img_bytes =
      layout.as_bytes + (t->type == INSTANCES ? (size_t)t->leaves * 80u : 0u) +
      LIBAGX_M5_AS_METADATA_BYTES;
   uint64_t img_gpu = 0;
   uint8_t *img = alloc_arena(ctx, img_bytes, 1024, &img_gpu);
   memset(img, 0xee, img_bytes);

   struct plan p = {
      .planner = planner,
      .flags = flags,
      .args = {
         .intermediate_bvh = t->ir,
         .header = t->header,
         .output_bvh = img_gpu,
         .root_offset = node_offset(t, t->leaves),
         .leaf_bound = t->leaves,
         .node_bound = t->node_bound,
         .slot_bound = t->slot_bound,
         .resource_id = 7,
         .geometry_type = t->type,
         .build_flags = flags,
         .homogeneous_opacity = 1u,
      },
   };
   const size_t nodes_bytes = t->node_bound * sizeof(*p.nodes);
   const size_t jobs_bytes = t->node_bound * sizeof(*p.jobs);
   p.nodes = alloc_arena(ctx, nodes_bytes, 64, &p.args.nodes);
   p.jobs = alloc_arena(ctx, jobs_bytes, 64, &p.args.jobs);
   p.envelope = alloc_arena(ctx, sizeof(*p.envelope), 64, &p.args.envelope);
   p.state = alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &p.args.state);
   memset(p.nodes, 0xcc, nodes_bytes);
   memset(p.jobs, 0xdd, jobs_bytes);
   memset(p.envelope, 0xbb, sizeof(*p.envelope));
   memset(p.state, 0xaa, HK_AGX3_M5_PLAN_TAIL_B);
   run(ctx, &p);

   assert(p.state->error == 0u && p.state->job_count > 0u);
   const uint32_t jobs = p.state->job_count;
   uint64_t status_gpu = 0, env_status_gpu = 0;
   uint32_t *status = alloc_arena(ctx, jobs * sizeof(uint32_t), 64, &status_gpu);
   uint32_t *env_status = alloc_arena(ctx, 64, 64, &env_status_gpu);
   memset(status, 0xff, jobs * sizeof(uint32_t));
   *env_status = NONE;

   const struct hk_agx3_leaf_args leaf_push = {
      .jobs = p.args.jobs,
      .status = status_gpu,
      .job_count = jobs,
      .counts = p.args.state,
      .leaf_bound = t->leaves,
      .flags = top_level ? HK_M5_LEAF_FLAG_TOP_LEVEL : 0,
   };
   begin(ctx, has_pairs(planner) ? ctx->node_pairs : ctx->node);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(leaf_push), &leaf_push);
   vkCmdDispatch(ctx->cmd,
                 (jobs + HK_AGX3_NODE_JOBS_PER_GROUP - 1u) /
                    HK_AGX3_NODE_JOBS_PER_GROUP,
                 1, 1);
   const VkMemoryBarrier bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_HOST_BIT,
                        0, 1, &bar, 0, NULL, 0, NULL);

   const struct hk_m5_envelope_args env_push = {
      .jobs = p.args.envelope,
      .status = env_status_gpu,
      .job_count = 1,
   };
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->envelope);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(env_push), &env_push);
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   submit(ctx);

   assert(*env_status == 0u);
   for (uint32_t j = 0; j < jobs; ++j)
      assert(status[j] == HK_AGX3_LEAF_SUCCESS);
   *jobs_out = jobs;
   *end_slot_out = p.state->next_slot;
   return img;
}

/* Compare the image of a build, planned by area, with that of a plan which rays
 * must take more nodes to traverse. */
static void
check_end_to_end_native(struct context *ctx, const char *label,
                        VkGeometryTypeKHR type, enum planner planner,
                        uint32_t flags, enum planner base_planner,
                        uint32_t base_flags, uint32_t count)
{
   struct tree t;
   make_spatial_tree(ctx, &t, type, count);
   assert(plan_by_area(planner, flags));

   const size_t mark = ctx->used;
   uint32_t sah_jobs = 0, sah_end = 0, bin_jobs = 0, bin_end = 0;
   uint8_t *sah_img =
      encode_native_image(ctx, &t, planner, flags, type == INSTANCES, &sah_jobs,
                          &sah_end);
   uint8_t *bin_img = encode_native_image(ctx, &t, base_planner, base_flags,
                                          type == INSTANCES, &bin_jobs, &bin_end);

   /* Decode both native GPU BVH8 images, verify 7-bit quantized child bounds
    * tightly enclose every leaf and every primitive is reached exactly once. */
   for (unsigned k = 0; k < 2; ++k) {
      bool *seen = calloc(t.active, sizeof(bool));
      assert(seen);
      float slo[3], shi[3];
      validate_native_subtree(&t, k == 0 ? sah_img : bin_img,
                              k == 0 ? sah_end : bin_end, 0, seen, slo, shi);
      for (uint32_t i = 0; i < t.active; ++i)
         assert(seen[i]);
      free(seen);
   }

   /* Trace 2000 rays through both encoded native GPU images and brute force,
    * verifying 100% hit equivalence and node-visit reduction. */
   const uint32_t root = root_id(&t);
   const float *rlo = t.nodes[root].lo, *rhi = t.nodes[root].hi;
   uint64_t sah_visits = 0, bin_visits = 0, hits = 0;
   enum { RAYS = 2000 };
   for (uint32_t r = 0; r < RAYS; ++r) {
      float o[3], dst[3], d[3];
      const uint32_t target = hash(r * 17 + 3) % t.active;
      const struct vk_ir_triangle_node *triangle =
         (const struct vk_ir_triangle_node *)(t.ir_map + node_offset(&t, target));
      float u1[3];
      for (unsigned a = 0; a < 3; ++a)
         u1[a] = (float)(hash(r * 11 + 3 + a) & 0xffffu) / 65535.0f;
      for (unsigned a = 0; a < 3; ++a) {
         const float u0 = (float)(hash(r * 11 + a) & 0xffffu) / 65535.0f;
         o[a] = rlo[a] + (rhi[a] - rlo[a]) * (u0 * 1.4f - 0.2f);
         if (type == TRIANGLES) {
            /* A point between a corner and one of the opposite edge. */
            const float (*v)[3] = triangle->coords;
            const float edge = v[1][a] + (v[2][a] - v[1][a]) * u1[0];
            dst[a] = v[0][a] + (edge - v[0][a]) * u1[1];
         } else {
            dst[a] = t.nodes[target].lo[a] +
                     (t.nodes[target].hi[a] - t.nodes[target].lo[a]) * u1[a];
         }
         d[a] = dst[a] - o[a];
         if (fabsf(d[a]) < 1e-4f)
            d[a] = d[a] < 0.0f ? -1e-4f : 1e-4f;
      }
      const float len = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      d[0] /= len; d[1] /= len; d[2] /= len;

      const struct ray_hit bf = trace_bruteforce(&t, o, d, 1e9f);
      const struct ray_hit sah = trace_native_bvh(&t, sah_img, o, d, 1e9f);
      const struct ray_hit bin = trace_native_bvh(&t, bin_img, o, d, 1e9f);
      assert((sah.prim == NONE) == (bf.prim == NONE));
      assert((bin.prim == NONE) == (bf.prim == NONE));
      if (bf.prim != NONE) {
         assert(sah.prim == bf.prim || fabsf(sah.t - bf.t) <= 1e-4f);
         assert(bin.prim == bf.prim || fabsf(bin.t - bf.t) <= 1e-4f);
         ++hits;
      }
      sah_visits += sah.visits;
      bin_visits += bin.visits;
   }
   assert(hits > RAYS / 2);
   const double pct = 100.0 * ((double)sah_visits - (double)bin_visits) /
                      (double)bin_visits;
   printf("  native GPU BVH8 %-24s: base_jobs=%4u jobs=%4u "
          "base_visits=%.2f visits=%.2f (%+.2f%%) hits=%lu/%u\n",
          label, bin_jobs, sah_jobs, (double)bin_visits / RAYS,
          (double)sah_visits / RAYS, pct, (unsigned long)hits, RAYS);
   assert(sah_visits < bin_visits);

   ctx->used = mark;
   free_tree(&t);
}

/* Copies a GEN1 image to a structure whose traversal base is `delta` slots
 * further from it, as libagx_gen1_as_copy() and libagx_gen1_as_rebase() do. */
static void
copy_gen1_image(uint64_t *dst, const uint64_t *src, uint32_t bytes,
                uint64_t address, uint32_t delta)
{
   for (uint32_t w = 0; w < bytes / 8; ++w)
      dst[w] = libagx_gen1_as_relocate_word(src[w], w, bytes, address, 0x5a5a);
   uint32_t *root = (uint32_t *)dst;
   assert(libagx_gen1_as_is_node(root[0]));
   const uint32_t child = libagx_gen1_as_child_slot(root[10], root[12]) + delta;
   root[10] = (root[10] & 0xffff0000u) | child >> 16;
   root[12] = (root[12] & 0xffff0000u) | (child & 0xffffu);
}

/* Bounds of instances of bottom levels with every kind and size of root node.
 * They must hold what the root's children hold, and only shrink the box around
 * the transformed bounds of the structure. */
static void
check_instance_bounds(struct context *ctx, enum leaf_pass pass)
{
   enum { COUNT = 4096, SLOT = 2048, IMAGE = SLOT - 3 * 256, EMPTY = 7,
          FUSED = LEAF_MORTON_WORKGROUP_SIZE };
   static const char *const names[] = {
      "M5 batch", "GEN1 batch", "GEN1 single geometry", "GEN1 fused",
   };
   static const char *const transforms[] = {
      "similar", "reflected", "stretched", "sheared", "collapsed",
   };
   static_assert(ARRAY_SIZE(transforms) == TRANSFORM_COUNT, "transform names");
   static_assert(SLOT % LIBAGX_M5_AS_IMAGE_ALIGN == 0, "M5 image alignment");
   struct task { /* hk_leaf_task */
      struct leaf_args leaf;
      uint32_t first, count;
   };
   static_assert(sizeof(struct task) == 96, "leaf task ABI");
   const bool gen1 = pass != M5_BATCH, fused = pass == GEN1_FUSED;
   ctx->used = 0;
   uint64_t children_gpu, jobs_gpu, encoded_gpu, images_gpu, status_gpu,
      state_gpu, ir_gpu, headers_gpu, ids_gpu, sorted_gpu, tasks_gpu, instances_gpu;
   struct vk_ir_triangle_node *children =
      alloc_arena(ctx, COUNT * 8 * sizeof(*children), 64, &children_gpu);
   struct hk_agx3_leaf_job *jobs = alloc_arena(ctx, COUNT * sizeof(*jobs), 64, &jobs_gpu);
   uint8_t *encoded = alloc_arena(ctx, COUNT * SLOT, SLOT, &encoded_gpu);
   uint8_t *images = alloc_arena(ctx, COUNT * SLOT, SLOT, &images_gpu);
   uint32_t *status = alloc_arena(ctx, COUNT * 4, 64, &status_gpu);
   struct hk_agx3_plan_state *state =
      alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &state_gpu);
   struct vk_ir_instance_node *ir = alloc_arena(ctx, COUNT * sizeof(*ir), 64, &ir_gpu);
   struct vk_ir_header *headers =
      alloc_arena(ctx, COUNT / FUSED * sizeof(*headers), 64, &headers_gpu);
   uint32_t *ids = alloc_arena(ctx, COUNT * 4, 64, &ids_gpu);
   struct key32_id_pair *sorted = alloc_arena(ctx, COUNT * sizeof(*sorted), 64, &sorted_gpu);
   struct task *tasks = alloc_arena(ctx, COUNT / LEAF_GROUP * sizeof(*tasks), 64, &tasks_gpu);
   VkAccelerationStructureInstanceKHR *instances =
      alloc_arena(ctx, COUNT * sizeof(*instances), 64, &instances_gpu);
   memset(children, 0, COUNT * 8 * sizeof(*children));
   memset(encoded, 0xee, COUNT * SLOT);
   memset(images, 0xee, COUNT * SLOT);
   memset(status, 0xff, COUNT * 4);
   memset(headers, 0, COUNT / FUSED * sizeof(*headers));
   *state = (struct hk_agx3_plan_state){.job_count = COUNT};

   for (uint32_t j = 0; j < COUNT; ++j) {
      static const uint32_t kinds[] = {
         HK_AGX3_NODE_INNER, HK_AGX3_NODE_LEAF, HK_AGX3_NODE_AABBS,
      };
      jobs[j] = (struct hk_agx3_leaf_job){
         .intermediate_bvh = children_gpu, .output_bvh = encoded_gpu + j * SLOT,
         .child_slot = 3, .child_count = 1 + hash(j) % 8,
         .node_kind = gen1 ? kinds[j % 3] : HK_AGX3_NODE_INNER,
      };
      for (uint32_t c = 0; c < 8; ++c) {
         struct vk_ir_triangle_node *child = &children[j * 8 + c];
         float lo[3], hi[3];
         for (unsigned a = 0; a < 3; ++a) {
            const uint32_t seed = (j * 8 + c) * 6 + a;
            lo[a] = random_float(seed, 6);
            /* Some structures are flat. */
            hi[a] = lo[a] + (a == j % 7 ? 0 : fabsf(random_float(seed + 3, 4)));
         }
         memcpy(&child->base.aabb.min, lo, sizeof(lo));
         memcpy(&child->base.aabb.max, hi, sizeof(hi));
         if (jobs[j].node_kind == HK_AGX3_NODE_LEAF) {
            /* A triangle with those bounds. */
            for (unsigned a = 0; a < 3; ++a) {
               child->coords[0][a] = lo[a];
               child->coords[1][a] = hi[a];
               child->coords[2][a] = a == 1 ? hi[a] : lo[a];
            }
            child->geometry_id_and_flags = j % 2 ? VK_GEOMETRY_OPAQUE : 0;
         }
         jobs[j].triangle_offsets[c] = (j * 8 + c) * sizeof(*children);
      }
   }
   const struct hk_agx3_leaf_args push = {
      .jobs = jobs_gpu, .status = status_gpu, .job_count = COUNT, .counts = state_gpu,
   };
   begin(ctx, gen1 ? ctx->gen1_node : ctx->node);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(push), &push);
   vkCmdDispatch(ctx->cmd, COUNT / HK_AGX3_NODE_JOBS_PER_GROUP, 1, 1);
   submit(ctx);

   /* Bounds of the instanced structures. */
   float (*objects)[6] = calloc(COUNT, sizeof(*objects));
   assert(objects);
   for (uint32_t j = 0; j < COUNT; ++j) {
      assert(status[j] == HK_AGX3_LEAF_SUCCESS);
      const uint32_t count = jobs[j].child_count;
      uint64_t *source = (uint64_t *)(encoded + j * SLOT);
      float *lo = objects[j], *hi = objects[j] + 3;
      for (unsigned a = 0; a < 3; ++a) {
         lo[a] = INFINITY;
         hi[a] = -INFINITY;
         for (uint32_t c = 0; c < count; ++c) {
            const float *box = (const float *)&children[j * 8 + c].base.aabb;
            lo[a] = fminf(lo[a], box[a]);
            hi[a] = fmaxf(hi[a], box[a + 3]);
         }
      }
      memcpy((uint8_t *)source + 0x50, objects[j], sizeof(objects[j]));

      /* A GEN1 reference is the address of the image. An M5 reference is only
       * 256-byte aligned, and the image starts at the next multiple of 1024. */
      const uint32_t offset = gen1 ? j % 4 * 256 : 0;
      const uint64_t image = images_gpu + j * SLOT + offset;
      uint64_t *root = (uint64_t *)(images + j * SLOT + offset);
      if (gen1 && hash(j) & 8)
         copy_gen1_image(root, source, IMAGE, image, 0x12345);
      else
         memcpy(root, source, IMAGE);
      if (!gen1 && j % 3) {
         /* A root that is a leaf differs in the low half of its words only. */
         const uint32_t leaf_count = count == 8 ? 0x3f : count << 3;
         root[7] = (root[7] & ~UINT64_C(0xffff)) |
                   (j % 3 == 1 ? 0x40c0 | (j % 2) << 8 : 0x18c0) | leaf_count;
      }
      /* Roots without a valid child count. */
      if (j % 64 == 5)
         root[7] = (root[7] & ~UINT64_C(0xffff)) | 0x18c0;
      if (j % 64 == 9)
         root[7] = (root[7] & ~UINT64_C(0xffff)) | 0x1f09;
      if (j == EMPTY) {
         memset(root, 0, 192);
         for (unsigned i = 0; i < 6; ++i)
            ((uint32_t *)root)[20 + i] = 0x7fc00000;
      }

      /* Every fourth instance is only moved, the others also rotate. */
      const float x = j % 4 ? random_float(j * 9 + 1, 2) : 0;
      const float y = j % 4 ? random_float(j * 9 + 2, 2) : 0;
      const float scale = 0.5f + fabsf(random_float(j * 9 + 3, 1));
      const float cx = cosf(x), sx = sinf(x), cy = cosf(y), sy = sinf(y);
      float m[3][3] = {
         {scale * cy, scale * sy * sx, scale * sy * cx},
         {0, scale * cx, scale * -sx},
         {scale * -sy, scale * cy * sx, scale * cy * cx},
      };
      const enum transform kind = j / 64 % TRANSFORM_COUNT;
      const unsigned axis = j / 4 % 3, next = (axis + 1) % 3;
      for (unsigned a = 0; a < 3; ++a) {
         if (kind == REFLECTED) {
            m[a][axis] = -m[a][axis];
         } else if (kind == STRETCHED) {
            m[a][axis] *= 0.25f;
            m[a][next] *= 0.0625f;
         } else if (kind == SHEARED) {
            m[a][axis] += 0.5f * m[a][next];
         } else if (kind == COLLAPSED) {
            for (unsigned c = 0; c <= axis; ++c)
               m[a][c] = 0;
         }
      }
      instances[j] = (VkAccelerationStructureInstanceKHR){
         .transform = {{
            {m[0][0], m[0][1], m[0][2], random_float(j * 9 + 4, 13)},
            {m[1][0], m[1][1], m[1][2], random_float(j * 9 + 5, 13)},
            {m[2][0], m[2][1], m[2][2], random_float(j * 9 + 6, 8)},
         }},
         .instanceCustomIndex = j, .mask = 0xff,
         .accelerationStructureReference = gen1 ? image : image - (j % 4) * 256,
      };
   }

   struct vk_ir_header *const header = &headers[0];
   for (uint32_t i = 0; i < 3 && !fused; ++i) {
      header->min_bounds[i] = INT32_MAX;
      header->max_bounds[i] = INT32_MIN;
   }
   for (uint32_t t = 0; t < COUNT / LEAF_GROUP; ++t)
      tasks[t] = (struct task){
         .leaf = {
            .bvh = ir_gpu, .header = headers_gpu, .ids = ids_gpu,
            .geom_data = {.data = instances_gpu, .geometry_type = INSTANCES,
                          .stride = sizeof(*instances)},
         },
         .first = t * LEAF_GROUP,
         .count = pass == GEN1_SINGLE_GEOMETRY ? COUNT : LEAF_GROUP,
      };
   begin(ctx, ctx->leaves[pass]);
   if (fused) {
      for (uint32_t t = 0; t < COUNT / FUSED; ++t) {
         const struct leaf_morton_args args = {
            .bvh = ir_gpu + t * FUSED * sizeof(*ir),
            .header = headers_gpu + t * sizeof(*headers),
            .ids_dst = sorted_gpu + t * FUSED * sizeof(*sorted),
            .geom_data = {.data = instances_gpu + t * FUSED * sizeof(*instances),
                          .geometry_type = INSTANCES, .stride = sizeof(*instances)},
            .leaf_count = FUSED,
         };
         vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, sizeof(args), &args);
         vkCmdDispatch(ctx->cmd, 1, 1, 1);
      }
   } else {
      /* hk_gen1_leaf_batch_consts; M5 reads the address only. */
      const struct {
         uint64_t tasks;
         uint32_t single_geom, pad;
      } args = {.tasks = tasks_gpu, .single_geom = pass == GEN1_SINGLE_GEOMETRY};
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(args), &args);
      vkCmdDispatch(ctx->cmd, COUNT / LEAF_GROUP, 1, 1);
   }
   submit(ctx);

   if (fused) {
      /* Gather the IDs from their sorted order. */
      memset(ids, 0xff, COUNT * 4);
      for (uint32_t i = 0; i < COUNT; ++i) {
         const uint32_t first = i - i % FUSED;
         assert(i == first || sorted[i - 1].key <= sorted[i].key);
         if (sorted[i].id == VK_BVH_INVALID_NODE) {
            assert(i == first + FUSED - 1 && first == EMPTY - EMPTY % FUSED);
            continue;
         }
         const uint32_t leaf = first + (sorted[i].id & ~3u) / sizeof(*ir);
         assert(leaf < first + FUSED && ids[leaf] == UINT32_MAX);
         ids[leaf] = sorted[i].id + first * sizeof(*ir);
      }
      for (uint32_t t = 0; t < COUNT / FUSED; ++t)
         assert(headers[t].active_leaf_count == FUSED - (t == EMPTY / FUSED));
   } else {
      assert(header->active_leaf_count == COUNT - 1);
   }

   double fine_area[TRANSFORM_COUNT] = {0}, coarse_area[TRANSFORM_COUNT] = {0};
   for (uint32_t j = 0; j < COUNT; ++j) {
      if (j == EMPTY) {
         assert(ids[j] == VK_BVH_INVALID_NODE);
         continue;
      }
      const float *got = (const float *)&ir[j].base.aabb;
      const float *object = objects[j];
      const enum transform kind = j / 64 % TRANSFORM_COUNT;
      /* Boxes stay boxes, so that the coarse bounds are exact. */
      const bool aligned = j % 4 == 0 && kind != SHEARED;
      const bool readable = j % 64 != 5 && j % 64 != 9;
      double fine[2], coarse[2], size[3], coarse_size[3];
      assert(ids[j] == (j * sizeof(*ir) | vk_ir_node_instance));
      assert(ir[j].base_ptr == instances[j].accelerationStructureReference);
      for (unsigned a = 0; a < 3; ++a) {
         const float *m = instances[j].transform.matrix[a];
         fine[0] = coarse[0] = INFINITY;
         fine[1] = coarse[1] = -INFINITY;
         for (uint32_t c = 0; c <= jobs[j].child_count; ++c) {
            const bool whole = c == jobs[j].child_count;
            const float *box =
               whole ? object : (const float *)&children[j * 8 + c].base.aabb;
            for (unsigned corner = 0; corner < 8; ++corner) {
               double v = m[3];
               for (unsigned k = 0; k < 3; ++k)
                  v += (double)m[k] * box[k + 3 * (corner >> k & 1)];
               double *out = whole ? coarse : fine;
               out[0] = fmin(out[0], v);
               out[1] = fmax(out[1], v);
            }
         }
         /* The rounding of the coarse box, which also clips the fine one. */
         const double error = 0x1p-22 * (fabs(coarse[0]) + fabs(coarse[1]) + 256);
         assert(got[a] <= got[a + 3]);
         assert(got[a] <= fine[0] + error && got[a + 3] >= fine[1] - error);
         assert(got[a] >= coarse[0] - error && got[a + 3] <= coarse[1] + error);
         if (aligned || !readable)
            assert(got[a] <= coarse[0] + error && got[a + 3] >= coarse[1] - error);
         size[a] = got[a + 3] - got[a];
         coarse_size[a] = coarse[1] - coarse[0];
      }
      if (!aligned && readable) {
         fine_area[kind] += size[0] * (size[1] + size[2]) + size[1] * size[2];
         coarse_area[kind] += coarse_size[0] * (coarse_size[1] + coarse_size[2]) +
                              coarse_size[1] * coarse_size[2];
      }
   }
   for (unsigned k = 0; k < TRANSFORM_COUNT; ++k) {
      printf("instance bounds, %s, %s: %.1f%% of the area around the transformed bounds\n",
             names[pass], transforms[k], 100 * fine_area[k] / coarse_area[k]);
      assert(fine_area[k] < 0.9 * coarse_area[k]);
   }
   free(objects);
}

/* 8 bits per axis, interleaved from the top down: x first, then y and z. */
static uint32_t
morton_key(uint32_t x, uint32_t y, uint32_t z)
{
   uint32_t key = 0;
   for (int bit = 7; bit >= 0; --bit)
      key = key << 3 | (x >> bit & 1) << 2 | (y >> bit & 1) << 1 | (z >> bit & 1);
   return key << 8;
}

/* The fused leaf and Morton pass on a slab of 255 x 255 x 15 unit boxes, with
 * and without uniform Morton cells. Every box is centred in a cell of either
 * kind, so its key does not depend on rounding. */
static void
check_fused_morton(struct context *ctx, const uint32_t *spv, size_t spv_bytes)
{
   enum { MAX = LEAF_MORTON_WORKGROUP_SIZE, WIDTH = 255, HEIGHT = 15 };
   const uint32_t sizes[] = {2, 5, 64, 255, MAX};
   const uint32_t flags[] = {
      0, VK_BUILD_FLAG_UNIFORM_MORTON,
      VK_BUILD_FLAG_UNIFORM_MORTON | VK_BUILD_FLAG_ALWAYS_ACTIVE,
   };
   static_assert(sizeof(struct leaf_morton_args) <=
                    sizeof(struct hk_agx3_plan_args), "push constant range");
   for (unsigned f = 0; f < ARRAY_SIZE(flags); ++f) {
      const bool uniform = flags[f] & VK_BUILD_FLAG_UNIFORM_MORTON;
      /* As vk_get_bvh_build_pipeline_spv() specializes it. */
      const uint32_t values[] = {8, 0x50, flags[f], 0};
      const VkSpecializationMapEntry entries[] = {
         {SUBGROUP_SIZE_ID, 0, 4}, {BVH_BOUNDS_OFFSET_ID, 4, 4},
         {BUILD_FLAGS_ID, 8, 4}, {ROOT_FLAGS_OFFSET_ID, 12, 4},
      };
      VkPipeline pipeline = make_special_pipeline(
         ctx, spv, spv_bytes,
         &(VkSpecializationInfo){4, entries, sizeof(values), values});
      for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
         const uint32_t count = sizes[s];
         uint64_t aabbs_gpu, ir_gpu, header_gpu, ids_gpu, ranges_gpu;
         ctx->used = 0;
         VkAabbPositionsKHR *aabbs = alloc_arena(ctx, MAX * sizeof(*aabbs), 64, &aabbs_gpu);
         struct vk_ir_aabb_node *ir = alloc_arena(ctx, MAX * sizeof(*ir), 64, &ir_gpu);
         struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 64, &header_gpu);
         struct key32_id_pair *sorted =
            alloc_arena(ctx, (MAX + 1) * sizeof(*sorted), 64, &ids_gpu);
         uint32_t *ranges = alloc_arena(ctx, MAX * 4, 64, &ranges_gpu);
         uint32_t cells[MAX][3];
         memset(sorted, 0xab, (MAX + 1) * sizeof(*sorted));
         memset(ranges, 0, MAX * 4);
         for (uint32_t i = 0; i < count; ++i) {
            /* The first and the last box span the whole slab. */
            const bool last = i == count - 1;
            cells[i][0] = last ? WIDTH - 1 : i ? hash(i * 3) % WIDTH : 0;
            cells[i][1] = last ? WIDTH - 1 : i ? hash(i * 3 + 1) % WIDTH : 0;
            cells[i][2] = last ? HEIGHT - 1 : i ? hash(i * 3 + 2) % HEIGHT : 0;
            aabbs[i] = (VkAabbPositionsKHR){
               cells[i][0], cells[i][1], cells[i][2],
               cells[i][0] + 1, cells[i][1] + 1, cells[i][2] + 1,
            };
         }
         const struct leaf_morton_args push = {
            .bvh = ir_gpu, .header = header_gpu, .ids_dst = ids_gpu,
            .hploc_ranges = ranges_gpu,
            .geom_data = {.data = aabbs_gpu, .geometry_type = AABBS,
                          .stride = sizeof(*aabbs)},
            .leaf_count = count,
         };
         begin(ctx, pipeline);
         vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, sizeof(push), &push);
         vkCmdDispatch(ctx->cmd, 1, 1, 1);
         submit(ctx);

         assert(header->active_leaf_count == count);
         bool seen[MAX] = {false};
         for (uint32_t i = 0; i < count; ++i) {
            const uint32_t leaf = (sorted[i].id & ~3u) / sizeof(*ir);
            assert(leaf < count && !seen[leaf]);
            seen[leaf] = true;
            assert(sorted[i].id == (leaf * sizeof(*ir) | vk_ir_node_aabb));
            assert(!memcmp(&ir[leaf].base.aabb, &aabbs[leaf], sizeof(aabbs[leaf])));
            /* A squashed cell is a 17th of a box tall, a uniform one a box. */
            const uint32_t z = cells[leaf][2];
            assert(sorted[i].key == morton_key(cells[leaf][0], cells[leaf][1],
                                               uniform ? z : z * 17 + 8));
            assert(!i || sorted[i - 1].key <= sorted[i].key);
            assert(ranges[i] == (i + 1 < count ? UINT32_MAX : 0));
         }
         assert(sorted[count].id == 0xabababab);
      }
      vkDestroyPipeline(ctx->device, pipeline, NULL);
   }
}

static const struct sort_format {
   const char *name;
   const uint32_t *spv;
   size_t spv_bytes;
   uint32_t flags, key_bytes, max_leaves;
} formats[] = {
   {"32-bit", morton_sort_32_spv, sizeof(morton_sort_32_spv), 0,
    sizeof(struct key32_id_pair), UINT32_MAX},
   {"64-bit", morton_sort_64_spv, sizeof(morton_sort_64_spv),
    VK_BUILD_FLAG_64BIT_KEYS, sizeof(struct key64_id_pair), UINT32_MAX},
   {"packed", morton_sort_packed64_spv, sizeof(morton_sort_packed64_spv),
    VK_BUILD_FLAG_PACKED_64BIT_KEYS, sizeof(struct key_packed64_pair),
    VK_PACKED64_MAX_LEAVES},
   {"packed, 17 bits per axis", morton_sort_packed64_spv,
    sizeof(morton_sort_packed64_spv), VK_PACKED_64BIT_BUILD_FLAGS,
    sizeof(struct key_packed64_pair), VK_PACKED64_MORTON17_MAX_LEAVES},
};

enum { SORT_WORKGROUP = 512 };

static VkPipeline
make_sort_pipeline(struct context *ctx, const struct sort_format *format,
                   uint32_t flags, uint32_t keys_per_thread)
{
   const uint32_t values[] = {
      32, 0x50, format->flags | flags, 0, SORT_WORKGROUP, keys_per_thread, VK_TRUE,
   };
   VkSpecializationMapEntry entries[ARRAY_SIZE(values)];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      entries[i] = (VkSpecializationMapEntry){i, i * 4, 4};
   static_assert(SUBGROUP_SIZE_ID == 0 && BVH_BOUNDS_OFFSET_ID == 1 &&
                 BUILD_FLAGS_ID == 2 && ROOT_FLAGS_OFFSET_ID == 3 &&
                 MORTON_SORT_WORKGROUP_SIZE_ID == 4 &&
                 MORTON_SORT_KVS_PER_THREAD_ID == 5 &&
                 MORTON_PHASE_DISPATCH_ID == 6, "constant IDs");
   return make_special_pipeline(
      ctx, format->spv, format->spv_bytes,
      &(VkSpecializationInfo){ARRAY_SIZE(values), entries, sizeof(values), values});
}

/* Sort the IDs in the first buffer. Returns which buffer has the sorted keys. */
static unsigned
run_morton_sort(struct context *ctx, VkPipeline pipeline, uint32_t keys_per_thread,
                uint64_t ir, uint64_t header, const uint64_t buffers[2], uint32_t count)
{
   /* As vk_acceleration_structure_build_state_init() counts them. */
   const uint32_t groups = DIV_ROUND_UP(count, SORT_WORKGROUP * keys_per_thread);
   const uint32_t passes = util_logbase2_ceil(groups) + 1;
   begin(ctx, pipeline);
   for (uint32_t pass = 0; pass < passes; ++pass) {
      const struct morton_sort_args push = {
         .bvh = ir, .header = header, .ids_even = buffers[0], .ids_odd = buffers[1],
         .leaf_count = count, .pass = pass,
      };
      const bool last = pass + 1 == passes;
      const VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = last ? VK_ACCESS_HOST_READ_BIT
                               : VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      };
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                         0, sizeof(push), &push);
      vkCmdDispatch(ctx->cmd, groups, 1, 1);
      vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           last ? VK_PIPELINE_STAGE_HOST_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                           1, &barrier, 0, NULL, 0, NULL);
   }
   submit(ctx);
   return passes & 1;
}

/* Run just the last merge of a 19-workgroup packed sort. Compare
 * against a scalar merge, including equal invalid keys on both sides
 * of an output boundary and a 13-key final workgroup. */
static void
check_packed_merge(struct context *ctx)
{
   enum { GROUP = SORT_WORKGROUP * 4, LEFT = 16 * GROUP, COUNT = 18 * GROUP + 13 };
   const struct sort_format *packed = NULL;
   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      if (formats[f].flags == VK_BUILD_FLAG_PACKED_64BIT_KEYS)
         packed = &formats[f];
   }
   assert(packed);
   VkPipeline pipeline = make_sort_pipeline(ctx, packed, VK_BUILD_FLAG_UNIFORM_MORTON, 4);
   ctx->used = 0;
   struct morton_sort_args push = {.leaf_count = COUNT, .pass = 5};
   /* As in the runtime, pass a valid header even for a merge. Older
    * Lavapipe can load the pass-zero bounds with no active lanes. */
   struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 64, &push.header);
   memset(header, 0, sizeof(*header));
   uint64_t *src = alloc_arena(ctx, COUNT * sizeof(*src), 64, &push.ids_odd);
   uint64_t *dst = alloc_arena(ctx, (COUNT + 1) * sizeof(*dst), 64, &push.ids_even);

   for (unsigned mode = 0; mode < 4; ++mode) {
      for (unsigned i = 0; i < COUNT; ++i) {
         const bool right = i >= LEFT;
         const unsigned j = right ? i - LEFT : i;
         /* A first, B first, interleaved, and two inactive suffixes. */
         const uint64_t cell = mode == 0 ? i
                               : mode == 1 ? (right ? j : COUNT + i)
                                           : 2 * j + right;
         src[i] = mode == 3 && j >= (right ? GROUP : LEFT - GROUP)
                     ? UINT64_MAX : (cell << 32) | i;
      }
      memset(dst, 0xab, (COUNT + 1) * sizeof(*dst));
      begin(ctx, pipeline);
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                         0, sizeof(push), &push);
      vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(COUNT, GROUP), 1, 1);
      const VkMemoryBarrier barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      };
      vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier,
                           0, NULL, 0, NULL);
      submit(ctx);

      unsigned a = 0, b = LEFT;
      for (unsigned i = 0; i < COUNT; ++i) {
         const bool take_a = b == COUNT || (a < LEFT && src[a] < src[b]);
         const uint64_t expected = take_a ? src[a++] : src[b++];
         assert(dst[i] == expected);
      }
      assert(dst[COUNT] == UINT64_C(0xabababababababab));
   }
   vkDestroyPipeline(ctx->device, pipeline, NULL);
   printf("Packed Morton merge: 19 workgroups match scalar merge\n");
}

/* The Morton sort of every key format, with two and with four keys per thread.
 * Both must sort the same keys, however many workgroups and passes that takes,
 * and leave unused leaves and nothing else at the end. */
static void
check_morton_sort(struct context *ctx)
{
   /* Around the ends of a thread's, a subgroup's and a workgroup's keys, and
    * an odd and an even number of passes for each. */
   static const uint32_t sizes[] = {
      1, 3, 4, 5, 31, 33, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4096, 4097,
      6001, 8192, 16385, 36877, VK_PACKED64_MAX_LEAVES, 70000,
   };
   enum { MAX = 70000 };
   /* Threadgroup memory of an Apple GPU. */
   static_assert(SORT_WORKGROUP * 4 * sizeof(struct key64_id_pair) <= 32 * 1024,
                 "four of the largest keys per thread");

   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      const uint32_t key_words = formats[f].key_bytes / 4;
      VkPipeline pipelines[2];
      for (unsigned p = 0; p < 2; ++p)
         pipelines[p] = make_sort_pipeline(ctx, &formats[f],
                                           VK_BUILD_FLAG_UNIFORM_MORTON, p ? 4 : 2);

      for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
         const uint32_t count = sizes[s];
         if (count > formats[f].max_leaves)
            continue;
         ctx->used = 0;
         uint64_t ir_gpu, header_gpu, buffers_gpu[2][2];
         struct vk_ir_aabb_node *ir = alloc_arena(ctx, MAX * sizeof(*ir), 64, &ir_gpu);
         struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 64, &header_gpu);
         uint32_t *buffers[2][2];
         for (unsigned p = 0; p < 2; ++p)
            for (unsigned b = 0; b < 2; ++b)
               buffers[p][b] = alloc_arena(ctx, (count + 1) * 4 * key_words, 64,
                                           &buffers_gpu[p][b]);
         memset(header, 0, sizeof(*header));
         const float side = 1024;
         for (unsigned a = 0; a < 3; ++a)
            memcpy(&header->max_bounds[a], &side, 4);
         uint32_t active = 0;
         for (uint32_t i = 0; i < count; ++i) {
            /* Many leaves share a place, and some are inactive. */
            const uint32_t place = hash(i) % 5 ? i : i % 16;
            float *box = (float *)&ir[i].base.aabb;
            for (unsigned a = 0; a < 3; ++a)
               box[a] = box[a + 3] = (float)(hash(place * 3 + a) % 1024);
            const bool inactive = hash(i + 7) % 9 == 0;
            active += !inactive;
            for (unsigned p = 0; p < 2; ++p)
               buffers[p][0][i] =
                  inactive ? VK_BVH_INVALID_NODE : i * sizeof(*ir) | vk_ir_node_aabb;
         }

         const uint32_t *sorted[2];
         for (unsigned p = 0; p < 2; ++p) {
            for (unsigned b = 0; b < 2; ++b)
               memset(buffers[p][b] + count * key_words, 0xab, 4 * key_words);
            sorted[p] = buffers[p][run_morton_sort(ctx, pipelines[p], p ? 4 : 2, ir_gpu,
                                                   header_gpu, buffers_gpu[p], count)];
            for (unsigned b = 0; b < 2; ++b)
               for (uint32_t w = 0; w < key_words; ++w)
                  assert(buffers[p][b][count * key_words + w] == 0xabababab);
         }

         /* The key of each leaf, from the sort with two keys per thread. */
         const bool packed = formats[f].flags & VK_BUILD_FLAG_PACKED_64BIT_KEYS;
         const uint32_t leaf_mask = formats[f].flags & VK_BUILD_FLAG_PACKED_64BIT_MORTON17
                                       ? VK_PACKED64_MORTON17_LEAF_MASK
                                       : VK_PACKED64_INVALID_LEAF;
         uint64_t *keys = calloc(count, sizeof(*keys));
         uint8_t *seen = calloc(count, 1);
         assert(keys && seen);
         for (unsigned p = 0; p < 2; ++p) {
            uint64_t last = 0;
            for (uint32_t i = 0; i < count; ++i) {
               const uint32_t *kv = sorted[p] + i * key_words;
               /* {id, key}, {id, low, high} or {low, high} */
               const uint64_t key = key_words == 3 ? kv[1] | (uint64_t)kv[2] << 32
                                    : packed ? kv[0] | (uint64_t)kv[1] << 32 : kv[1];
               assert(key >= last);
               last = key;
               if (i >= active) {
                  assert(packed ? key == UINT64_MAX : kv[0] == VK_BVH_INVALID_NODE);
                  continue;
               }
               const uint32_t leaf = packed ? kv[0] & leaf_mask : (kv[0] & ~3u) / sizeof(*ir);
               assert(leaf < count && hash(leaf + 7) % 9 && seen[leaf] == p);
               assert(packed || kv[0] == (leaf * sizeof(*ir) | vk_ir_node_aabb));
               ++seen[leaf];
               if (!p)
                  keys[leaf] = key;
               assert(keys[leaf] == key);
            }
         }
         free(keys);
         free(seen);
      }
      for (unsigned p = 0; p < 2; ++p)
         vkDestroyPipeline(ctx->device, pipelines[p], NULL);
      printf("Morton sort, %s keys: two and four keys per thread agree\n", formats[f].name);
   }
}

struct sorted_leaf {
   uint64_t code; /* without the leaf index of a packed key */
   struct vk_aabb box;
   bool is_long;
};

/* Split a range of sorted leaves at the highest bit in which their codes differ,
 * as every builder does, and add up the areas of the nodes below. Nodes that a
 * long leaf stretches cost the same whatever the keys are: leave them out. */
static struct sorted_leaf
add_node_areas(const struct sorted_leaf *leaves, uint32_t first, uint32_t last,
               double *area)
{
   if (first == last)
      return leaves[first];
   const uint64_t difference = leaves[first].code ^ leaves[last].code;
   uint32_t split = first, end = last;
   if (difference) {
      const uint64_t bit = UINT64_C(1) << (util_last_bit64(difference) - 1);
      while (split + 1 < end) {
         const uint32_t middle = split + (end - split) / 2;
         if (leaves[middle].code & bit)
            end = middle;
         else
            split = middle;
      }
   } else {
      const unsigned bit = util_last_bit(first ^ last) - 1;
      split = (last >> bit << bit) - 1;
   }
   const struct sorted_leaf a = add_node_areas(leaves, first, split, area);
   const struct sorted_leaf b = add_node_areas(leaves, split + 1, last, area);
   const struct sorted_leaf node = {
      .box = {
         {MIN2(a.box.min.x, b.box.min.x), MIN2(a.box.min.y, b.box.min.y),
          MIN2(a.box.min.z, b.box.min.z)},
         {MAX2(a.box.max.x, b.box.max.x), MAX2(a.box.max.y, b.box.max.y),
          MAX2(a.box.max.z, b.box.max.z)},
      },
      .is_long = a.is_long || b.is_long,
   };
   const double x = node.box.max.x - node.box.min.x;
   const double y = node.box.max.y - node.box.min.y;
   const double z = node.box.max.z - node.box.min.z;
   if (!node.is_long)
      *area += x * y + y * z + z * x;
   return node;
}

/* Uniform Morton cells make better trees than squashed ones in a flat scene.
 * They must not cost the other leaves their place in the order once a few are
 * much longer than the rest of the scene. */
static void
check_long_leaves(struct context *ctx)
{
   static const struct {
      const char *name;
      float size[3];
      float half[2][3]; /* half the size of up to two long leaves */
      uint32_t min_cells;
      double max_area; /* of the nodes, against squashed cells */
   } scenes[] = {
      {"cube", {1000, 1000, 1000}, {{0}}, 7900, 1.05},
      {"cube, x 1e6", {1000, 1000, 1000}, {{1e6, 2, 2}}, 7900, 1.05},
      {"cube, x 1e7", {1000, 1000, 1000}, {{1e7, 2, 2}}, 7000, 1.05},
      {"cube, y 1e7", {1000, 1000, 1000}, {{2, 1e7, 2}}, 7000, 1.05},
      {"cube, x 1e8", {1000, 1000, 1000}, {{1e8, 2, 2}}, 7000, 1.05},
      {"cube, x and z 1e7", {1000, 1000, 1000}, {{1e7, 2, 1e7}}, 250, 1.05},
      {"cube, x 1e7, y 1e5", {1000, 1000, 1000}, {{1e7, 2, 2}, {2, 1e5, 2}}, 250, 1.05},
      {"field", {1000, 20, 1000}, {{0}}, 7900, 0.45},
      {"field, x 1e5", {1000, 20, 1000}, {{1e5, 2, 2}}, 7900, 0.25},
      {"field, x 1e6", {1000, 20, 1000}, {{1e6, 2, 2}}, 1000, 0.35},
      {"field, z 1e6", {1000, 20, 1000}, {{2, 2, 1e6}}, 1000, 0.35},
      {"field, x 1e7", {1000, 20, 1000}, {{1e7, 2, 2}}, 5000, 0.6},
      {"field, y 1e7", {1000, 20, 1000}, {{2, 1e7, 2}}, 7000, 1.05},
      {"field, x 1e8", {1000, 20, 1000}, {{1e8, 2, 2}}, 2000, 0.75},
      {"field, x and z 1e6", {1000, 20, 1000}, {{1e6, 1, 1e6}}, 1000, 0.1},
      {"street", {100000, 20, 20}, {{0}}, 7900, 0.25},
      /* Axes without a size. */
      {"plane", {1000, 0, 1000}, {{0}}, 7900, 1.05},
      {"plane, x 1e7", {1000, 0, 1000}, {{1e7, 0, 2}}, 500, 1.05},
      {"line", {0, 1000, 0}, {{0}}, 7000, 1.05},
   };
   enum { MAX = 20000 };
   unsigned failures = 0;

   for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
      /* No build gives 8 bits per axis one cell size. */
      if (!formats[f].flags)
         continue;
      const uint32_t count = MIN2(formats[f].max_leaves, MAX);
      const uint32_t key_words = formats[f].key_bytes / 4;
      const bool packed = formats[f].flags & VK_BUILD_FLAG_PACKED_64BIT_KEYS;
      const unsigned index_bits =
         formats[f].flags & VK_BUILD_FLAG_PACKED_64BIT_MORTON17 ? 13 : 16;
      VkPipeline pipelines[2];
      for (unsigned uniform = 0; uniform < 2; ++uniform)
         pipelines[uniform] = make_sort_pipeline(
            ctx, &formats[f], uniform ? VK_BUILD_FLAG_UNIFORM_MORTON : 0, 4);
      struct sorted_leaf *leaves = calloc(count, sizeof(*leaves));
      assert(leaves);

      for (unsigned s = 0; s < ARRAY_SIZE(scenes); ++s) {
         uint64_t ir_gpu, header_gpu, buffers_gpu[2];
         uint32_t *buffers[2];
         ctx->used = 0;
         struct vk_ir_aabb_node *ir = alloc_arena(ctx, count * sizeof(*ir), 64, &ir_gpu);
         struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 64, &header_gpu);
         for (unsigned b = 0; b < 2; ++b)
            buffers[b] = alloc_arena(ctx, count * 4 * key_words, 64, &buffers_gpu[b]);
         memset(header, 0, sizeof(*header));
         float lo[3] = {INFINITY, INFINITY, INFINITY};
         float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
         const uint32_t long_count = !!scenes[s].half[0][0] + !!scenes[s].half[1][0];
         for (uint32_t i = 0; i < count; ++i) {
            float *box = (float *)&ir[i].base.aabb;
            for (unsigned a = 0; a < 3; ++a) {
               const float place = hash(i * 6 + a) * 0x1p-32f - 0.5f;
               const float small =
                  scenes[s].size[a] ? 0.5f + hash(i * 6 + 3 + a) * 0x1p-31f : 0;
               const float half = i < long_count ? scenes[s].half[i][a] : small;
               const float centre = i < long_count ? 0 : place * scenes[s].size[a];
               box[a] = centre - half;
               box[a + 3] = centre + half;
               lo[a] = MIN2(lo[a], box[a]);
               hi[a] = MAX2(hi[a], box[a + 3]);
            }
         }
         for (unsigned a = 0; a < 3; ++a) {
            /* As to_emulated_float() stores them. */
            const int32_t min_bits = fui(lo[a]), max_bits = fui(hi[a]);
            header->min_bounds[a] = min_bits < 0 ? -(min_bits & INT32_MAX) : min_bits;
            header->max_bounds[a] = max_bits < 0 ? -(max_bits & INT32_MAX) : max_bits;
         }

         double area[2] = {0};
         uint32_t cells = 0;
         for (unsigned uniform = 0; uniform < 2; ++uniform) {
            for (uint32_t i = 0; i < count; ++i)
               buffers[0][i] = i * sizeof(*ir) | vk_ir_node_aabb;
            const uint32_t *sorted = buffers[run_morton_sort(
               ctx, pipelines[uniform], 4, ir_gpu, header_gpu, buffers_gpu, count)];
            cells = 0;
            for (uint32_t i = 0; i < count; ++i) {
               /* {low, high} or {id, low, high} */
               const uint32_t *kv = sorted + i * key_words;
               const uint64_t key = packed ? kv[0] | (uint64_t)kv[1] << 32
                                           : kv[1] | (uint64_t)kv[2] << 32;
               const uint32_t leaf = packed ? key & BITFIELD_MASK(index_bits)
                                            : (kv[0] & ~3u) / sizeof(*ir);
               assert(leaf < count);
               leaves[i] = (struct sorted_leaf){
                  .code = packed ? key >> index_bits : key,
                  .box = ir[leaf].base.aabb,
                  .is_long = leaf < long_count,
               };
               assert(!i || leaves[i].code >= leaves[i - 1].code);
               cells += !i || leaves[i].code != leaves[i - 1].code;
            }
            add_node_areas(leaves, 0, count - 1, &area[uniform]);
         }

         const bool ok = cells >= scenes[s].min_cells &&
                         area[1] <= scenes[s].max_area * area[0];
         printf("long leaves, %s keys, %s: %u leaves in %u cells (at least %u), "
                "%.2f times the area (at most %.2f)%s\n",
                formats[f].name, scenes[s].name, count, cells, scenes[s].min_cells,
                area[0] ? area[1] / area[0] : 1, scenes[s].max_area,
                ok ? "" : ": FAILED");
         failures += !ok;
      }
      free(leaves);
      for (unsigned uniform = 0; uniform < 2; ++uniform)
         vkDestroyPipeline(ctx->device, pipelines[uniform], NULL);
   }
   fflush(stdout);
   assert(!failures);
}

/* A program of the common builder, specialized as the runtime does. */
static VkPipeline
make_runtime_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes,
                      uint32_t build_flags)
{
   enum { CONSTANTS = 7 };
   const uint32_t values[CONSTANTS] = {ctx->lanes, 0x50, build_flags, 0,
                                       SORT_GROUP, SORT_KEYS, 1};
   const uint32_t ids[CONSTANTS] = {
      SUBGROUP_SIZE_ID, BVH_BOUNDS_OFFSET_ID, BUILD_FLAGS_ID, ROOT_FLAGS_OFFSET_ID,
      MORTON_SORT_WORKGROUP_SIZE_ID, MORTON_SORT_KVS_PER_THREAD_ID,
      MORTON_PHASE_DISPATCH_ID,
   };
   VkSpecializationMapEntry entries[CONSTANTS];
   for (unsigned i = 0; i < CONSTANTS; ++i)
      entries[i] = (VkSpecializationMapEntry){ids[i], i * 4, 4};
   return make_special_pipeline(
      ctx, spv, bytes,
      &(VkSpecializationInfo){CONSTANTS, entries, sizeof(values), values});
}

static void
dispatch(struct context *ctx, VkPipeline pipeline, const void *args,
         size_t bytes, uint32_t groups)
{
   begin(ctx, pipeline);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      bytes, args);
   vkCmdDispatch(ctx->cmd, groups, 1, 1);
   submit(ctx);
}

static int32_t
emulated_float(float f)
{
   int32_t bits;
   memcpy(&bits, &f, sizeof(bits));
   return bits < 0 ? (int32_t)(0x80000000u - (uint32_t)bits) : bits;
}

/* Lay the quads of a make_spatial_tree() out along a street: two rows of
 * facades much longer than high, with small props between them. */
static void
make_street_leaves(struct tree *t, uint32_t seed)
{
   assert(t->type == TRIANGLES);
   for (uint32_t i = 0; i < t->leaves; ++i) {
      const uint32_t q = i / 2, h0 = seed * t->leaves * 5 + q * 5;
      const bool facade = q % 8 == 0;
      const float x = 1200.0f * (float)(hash(h0) & 0xffff) / 65536.0f;
      const float y = facade ? 0.0f : (float)(hash(h0 + 1) % 64) * 0.125f;
      const float z = facade ? (q & 8 ? 20.0f : -20.0f)
                             : (float)(hash(h0 + 2) % 256) * 0.125f - 16.0f;
      const float w = facade ? 24.0f : 0.25f + (float)(hash(h0 + 3) % 8) * 0.125f;
      const float h = facade ? 30.0f : w, d = facade ? 0.0f : w * 0.5f;
      const float v[4][3] = {{x, y, z}, {x + w, y, z + d}, {x, y + h, z}, {x + w, y + h, z + d}};
      const unsigned corners[2][3] = {{0, 1, 2}, {3, 2, 1}};
      struct vk_ir_triangle_node *ir =
         (struct vk_ir_triangle_node *)(t->ir_map + node_offset(t, i));
      struct node *n = &t->nodes[i];
      for (unsigned a = 0; a < 3; ++a) {
         n->lo[a] = INFINITY;
         n->hi[a] = -INFINITY;
         for (unsigned k = 0; k < 3; ++k) {
            const float c = v[corners[i & 1][k]][a];
            ir->coords[k][a] = c;
            n->lo[a] = fminf(n->lo[a], c);
            n->hi[a] = fmaxf(n->hi[a], c);
         }
      }
      memcpy(&ir->base.aabb.min, n->lo, sizeof(n->lo));
      memcpy(&ir->base.aabb.max, n->hi, sizeof(n->hi));
   }
}

/* Sort the leaves with the runtime's dispatches. The other buffer is free for
 * H-PLOC. */
static void
sort_leaves(struct context *ctx, const struct tree *t, VkPipeline pipeline,
            uint64_t *sorted, uint64_t *other)
{
   uint64_t gpu[2];
   struct key32_id_pair *map[2];
   for (unsigned i = 0; i < 2; ++i) {
      map[i] = alloc_arena(ctx, t->leaves * sizeof(*map[i]), 64, &gpu[i]);
      memset(map[i], 0xcc, t->leaves * sizeof(*map[i]));
   }
   float lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
   for (uint32_t i = 0; i < t->leaves; ++i) {
      ((uint32_t *)map[0])[i] = i < t->active ? ir_id(t, i) : VK_BVH_INVALID_NODE;
      for (unsigned a = 0; a < 3 && i < t->active; ++a) {
         lo[a] = fminf(lo[a], t->nodes[i].lo[a]);
         hi[a] = fmaxf(hi[a], t->nodes[i].hi[a]);
      }
   }
   for (unsigned a = 0; a < 3; ++a) {
      t->header_map->min_bounds[a] = emulated_float(lo[a]);
      t->header_map->max_bounds[a] = emulated_float(hi[a]);
   }
   const uint32_t groups = DIV_ROUND_UP(t->leaves, SORT_GROUP * SORT_KEYS);
   const uint32_t passes = util_logbase2_ceil(groups) + 1;
   for (uint32_t pass = 0; pass < passes; ++pass) {
      const struct morton_sort_args args = {
         .bvh = t->ir, .header = t->header, .ids_even = gpu[0], .ids_odd = gpu[1],
         .leaf_count = t->leaves, .pass = pass,
      };
      dispatch(ctx, pipeline, &args, sizeof(args), groups);
   }
   *sorted = gpu[passes & 1];
   *other = gpu[~passes & 1];
}

/* Replace the internal nodes of `t` by what H-PLOC builds. The leaves of a
 * tree of undefined bounds are checked, but not its boxes. */
static void
build_hploc(struct context *ctx, struct tree *t, VkPipeline sort, VkPipeline hploc)
{
   uint64_t sorted, other, ranges_gpu;
   sort_leaves(ctx, t, sort, &sorted, &other);
   uint32_t *ranges = alloc_arena(ctx, t->leaves * 4, 64, &ranges_gpu);
   memset(ranges, 0xff, t->leaves * 4);
   t->header_map->active_leaf_count = t->active;
   t->header_map->ir_internal_node_count = 0;
   const struct hploc_args args = {
      .header = t->header, .bvh = t->ir, .ids = sorted, .ranges = ranges_gpu,
      .cluster_ids = other, .internal_node_base = node_offset(t, t->leaves),
      .ir_leaf_stride = leaf_stride(t->type), .ir_leaf_type = ir_id(t, 0) & 3u,
   };
   dispatch(ctx, hploc, &args, sizeof(args), DIV_ROUND_UP(t->leaves, ctx->lanes));

   t->internals = t->header_map->ir_internal_node_count;
   assert(t->internals == t->active - 1);
   bool *seen = calloc(t->leaves + t->internals, sizeof(*seen));
   assert(seen);
   for (uint32_t i = t->leaves; i < t->leaves + t->internals; ++i) {
      const struct vk_ir_box_node *box =
         (const struct vk_ir_box_node *)(t->ir_map + node_offset(t, i));
      struct node *n = &t->nodes[i];
      *n = (struct node){.opacities = 1};
      for (unsigned c = 0; c < 2; ++c) {
         const uint32_t offset = box->children[c] & ~3u;
         const uint32_t root_offset = node_offset(t, t->leaves);
         const uint32_t child =
            offset < root_offset ? offset / leaf_stride(t->type)
                                 : t->leaves + (offset - root_offset) / sizeof(*box);
         /* Every node has one parent, after itself; the root comes last. */
         assert(child < i && ir_id(t, child) == box->children[c] && !seen[child]);
         assert(child >= t->leaves || child < t->active);
         seen[child] = true;
         n->child[c] = child;
         n->records += t->nodes[child].records;
      }
      memcpy(n->lo, &box->base.aabb.min, sizeof(n->lo));
      memcpy(n->hi, &box->base.aabb.max, sizeof(n->hi));
      const struct node *l = &t->nodes[n->child[0]], *r = &t->nodes[n->child[1]];
      for (unsigned a = 0; a < 3 && t->bounds != BOUNDS_UNDEFINED; ++a)
         assert(n->lo[a] == fminf(l->lo[a], r->lo[a]) &&
                n->hi[a] == fmaxf(l->hi[a], r->hi[a]));
   }
   for (uint32_t i = 0; i < t->active; ++i)
      assert(seen[i]);
   free(seen);
   assert(t->nodes[root_id(t)].records == t->active);
}

/* The summed surface area of the internal nodes over that of the root. */
static double
relative_area(const struct tree *t)
{
   double sum = 0.0;
   for (uint32_t i = 0; i < t->internals; ++i)
      sum += reference_area(t, t->leaves + i);
   return sum / reference_area(t, root_id(t));
}

/* The builder's own programs, from leaves to native nodes: the merge credit must
 * give valid trees of less area, and boxes of zero, infinite or undefined area
 * must not stop H-PLOC. Less area only promises less work for rays of random
 * directions, so also trace rays that run down the street. Eight lanes keep
 * four clusters of a range where the hardware keeps 16, so its trees differ. */
static void
check_build_quality(struct context *ctx)
{
   static const struct {
      const uint32_t *spv;
      size_t bytes;
   } searches[] = {
      {hploc_spv, sizeof(hploc_spv)},
      {hploc_shuffle_spv, sizeof(hploc_shuffle_spv)},
      {hploc_short_spv, sizeof(hploc_short_spv)},
   };
   const VkPipeline sort =
      make_runtime_pipeline(ctx, morton_sort_spv, sizeof(morton_sort_spv), 0);
   VkPipeline hploc[2][ARRAY_SIZE(searches)];
   for (unsigned n = 0; n < 2; ++n)
      for (unsigned s = 0; s < ARRAY_SIZE(searches); ++s)
         hploc[n][s] = make_runtime_pipeline(ctx, searches[s].spv, searches[s].bytes,
                                             n ? VK_BUILD_FLAG_HPLOC_MERGE_CREDIT : 0);

   for (unsigned s = 0; s < ARRAY_SIZE(searches); ++s)
      for (enum bounds_mode bounds = BOUNDS_NORMAL; bounds <= BOUNDS_UNDEFINED; ++bounds)
         for (unsigned g = 0; g < 2; ++g) {
            struct tree t;
            make_tree_ex(ctx, &t, g ? INSTANCES : TRIANGLES, BALANCED, bounds, OPAQUE, 700, 650);
            build_hploc(ctx, &t, sort, hploc[1][s]);
            free_tree(&t);
         }

   /* One tree more or less says little, so compare the sums over some streets. */
   enum { COUNT = 3000, STREETS = 6, RAYS = 500 };
   double area[2] = {0.0, 0.0};
   uint64_t visits[2][2] = {{0, 0}, {0, 0}};
   uint32_t hits[2] = {0, 0};
   for (uint32_t street = 0; street < STREETS; ++street) {
      struct tree t;
      make_spatial_tree(ctx, &t, TRIANGLES, COUNT);
      make_street_leaves(&t, street);
      uint8_t *image[2];
      double a[2];
      uint64_t v[2][2] = {{0, 0}, {0, 0}};
      for (unsigned n = 0; n < 2; ++n) {
         /* Both searches of all neighbours find the same tree. */
         build_hploc(ctx, &t, sort, hploc[n][0]);
         a[n] = relative_area(&t);
         area[n] += a[n];
         build_hploc(ctx, &t, sort, hploc[n][1]);
         assert(fabs(relative_area(&t) - a[n]) <= 1e-6 * a[n]);
         if (!ctx->can_encode)
            continue;
         uint32_t jobs, end;
         image[n] = encode_native_image(ctx, &t, PLAN_PAIRS, 0, false, &jobs, &end);
         bool *seen = calloc(COUNT, sizeof(*seen));
         assert(seen);
         float lo[3], hi[3];
         validate_native_subtree(&t, image[n], end, 0, seen, lo, hi);
         for (uint32_t i = 0; i < COUNT; ++i)
            assert(seen[i]);
         free(seen);
      }
      /* Rays from random points in random directions, then to random leaves,
       * which mostly runs along the street. */
      for (uint32_t r = 0; r < 2 * RAYS && ctx->can_encode; ++r) {
         const bool along = r & 1;
         const uint32_t h = (street * 2 * RAYS + r) * 17;
         const struct node *target = &t.nodes[hash(h) % COUNT];
         const struct node *root = &t.nodes[root_id(&t)];
         float o[3], d[3], length = 0.0f;
         for (unsigned x = 0; x < 3; ++x) {
            const float p = (float)(hash(h + 1 + x) & 0xffffu) / 65535.0f;
            /* Not at the center of a leaf: that is on the edge that two
             * triangles share, where each of them may round to a miss. */
            const float q = (float)(hash(h + 4 + x) & 0xffffu) / 65535.0f;
            o[x] = root->lo[x] + (root->hi[x] - root->lo[x]) * p;
            d[x] = along ? target->lo[x] + (target->hi[x] - target->lo[x]) * q - o[x]
                         : 2.0f * q - 1.0f;
            if (fabsf(d[x]) < 1e-3f)
               d[x] = 1e-3f;
            length += d[x] * d[x];
         }
         for (unsigned x = 0; x < 3; ++x)
            d[x] /= sqrtf(length);
         const struct ray_hit reference = trace_bruteforce(&t, o, d, 1e9f);
         hits[along] += reference.prim != NONE;
         for (unsigned n = 0; n < 2; ++n) {
            const struct ray_hit hit = trace_native_bvh(&t, image[n], o, d, 1e9f);
            assert(hit.prim == reference.prim || fabsf(hit.t - reference.t) <= 1e-3f);
            v[along][n] += hit.visits;
         }
      }
      printf("  common builder, street %u of %u triangles: area %.2f to %.2f",
             street, COUNT, a[0], a[1]);
      for (unsigned k = 0; k < 2 && ctx->can_encode; ++k) {
         printf(", visits of %s rays %.2f to %.2f", k ? "long" : "random",
                (double)v[k][0] / RAYS, (double)v[k][1] / RAYS);
         for (unsigned n = 0; n < 2; ++n)
            visits[k][n] += v[k][n];
      }
      printf("\n");
      free_tree(&t);
   }
   printf("  merge credit: area %+.1f%%", 100 * (area[1] / area[0] - 1));
   for (unsigned k = 0; k < 2 && ctx->can_encode; ++k)
      printf(", visits of %s rays %+.1f%% (%u hits)", k ? "long" : "random",
             100 * ((double)visits[k][1] / visits[k][0] - 1), hits[k]);
   printf("\n");
   fflush(stdout);
   assert(area[1] < area[0]);
   for (unsigned k = 0; k < 2 && ctx->can_encode; ++k)
      assert(hits[k] > 0 && visits[k][1] <= visits[k][0] + visits[k][0] / 20);

   vkDestroyPipeline(ctx->device, sort, NULL);
   for (unsigned n = 0; n < 2; ++n)
      for (unsigned s = 0; s < ARRAY_SIZE(searches); ++s)
         vkDestroyPipeline(ctx->device, hploc[n][s], NULL);
}

struct presplit_tri {
   float v[3][3];
   uint32_t geom_flags;
   bool active;
};

/* Decode a QTB block and assert every quantized triangle vertex in the leaf
 * node matches its full float32 record vertex within 1.5 QTB quantization
 * steps (proving QTB bounds use full record vertices even when root_word
 * bounds are clipped). */
static void
validate_presplit_image(const uint8_t *image, uint32_t end_slot, uint32_t slot,
                        uint32_t orig_count, const struct presplit_tri *tris,
                        uint32_t *tighter_leaves, bool *seen_orig)
{
   assert(slot < end_slot);
   const uint64_t *node = (const uint64_t *)(image + (size_t)slot * 64u);
   uint32_t kind, count, child_slot;
   float base[3], step[3];
   decode_node_header(node, &kind, &count, &child_slot, base, step);

   for (uint32_t c = 0; c < count; ++c) {
      float clo[3], chi[3];
      decode_child_bounds(node[c], base, step, clo, chi);
      if (kind == HK_AGX3_NODE_INNER) {
         validate_presplit_image(image, end_slot, child_slot + c, orig_count,
                                 tris, tighter_leaves, seen_orig);
         continue;
      }
      assert(kind == HK_AGX3_NODE_LEAF);
      const uint32_t blocks = HK_AGX3_M5_QTB_BLOCK_COUNT(count);
      assert(child_slot + blocks + c < end_slot);
      const uint32_t *rec =
         (const uint32_t *)(image + (size_t)(child_slot + blocks + c) * 64u);
      assert((rec[0] & 0x40u) != 0u);
      const uint32_t prim0 = rec[14] & 0x3fffffffu;
      const uint32_t prim1 = rec[15] & 0x3fffffffu;
      assert(prim0 < orig_count && tris[prim0].active);
      seen_orig[prim0] = true;
      if (prim1 != prim0) {
         assert(prim1 < orig_count && tris[prim1].active);
         seen_orig[prim1] = true;
      }

      float x[4], y[4], z[4];
      memcpy(x, &rec[1], sizeof(x));
      memcpy(y, &rec[5], sizeof(y));
      memcpy(z, &rec[9], sizeof(z));
      const float p[4][3] = {
         {x[0], y[0], z[0]}, {x[1], y[1], z[1]},
         {x[2], y[2], z[2]}, {x[3], y[3], z[3]},
      };
      if (prim1 == prim0) {
         /* Unpaired record repeats vertex 2 into vertex 3. */
         for (unsigned a = 0; a < 3; ++a)
            assert(p[3][a] == p[2][a]);
      }

      /* Verify QTB decoded vertices are never clamped by clipped leaf boxes. */
      const uint32_t block = HK_AGX3_M5_QTB_BLOCK(c);
      const uint32_t lane = HK_AGX3_M5_QTB_LANE(c);
      const uint32_t *qtb =
         (const uint32_t *)(image + (size_t)(child_slot + block) * 64u);
      assert((qtb[0] & 0xffu) == 6u);
      uint32_t qb_bits[3] = {
         qtb[0] & 0xffff0000u,
         qtb[1] << 16,
         qtb[1] & 0xffff0000u,
      };
      float qbase[3], qstep[3];
      const uint32_t qexp[3] = {
         qtb[2] & 0xffu, (qtb[2] >> 8) & 0xffu, (qtb[0] >> 8) & 0xffu,
      };
      for (unsigned a = 0; a < 3; ++a) {
         memcpy(&qbase[a], &qb_bits[a], sizeof(float));
         assert(qexp[a] >= 1u && qexp[a] <= 247u);
         qstep[a] = ldexpf(1.0f, (int)qexp[a] - 127);
      }
      const uint32_t w0 = qtb[4 + lane * 3 + 0];
      const uint32_t w1 = qtb[4 + lane * 3 + 1];
      const uint32_t w2 = qtb[4 + lane * 3 + 2];
      const uint32_t qv[4][3] = {
         {(w2 >> 24) & 0xffu, (w2 >> 16) & 0xffu, (w2 >> 8) & 0xffu},
         {w2 & 0xffu, (w1 >> 24) & 0xffu, (w1 >> 16) & 0xffu},
         {(w1 >> 8) & 0xffu, w1 & 0xffu, (w0 >> 24) & 0xffu},
         {(w0 >> 16) & 0xffu, (w0 >> 8) & 0xffu, w0 & 0xffu},
      };
      for (unsigned v = 0; v < 4; ++v) {
         for (unsigned a = 0; a < 3; ++a) {
            const float dec = qbase[a] + (float)qv[v][a] * qstep[a];
            const float tol = 1.5f * qstep[a] + 1e-5f * (1.0f + fabsf(p[v][a]));
            assert(fabsf(dec - p[v][a]) <= tol);
         }
      }

      /* Check if clipped root_word bounds are strictly smaller than the full
       * triangle vertex box (for unpaired leaves). */
      if (prim1 == prim0 && tighter_leaves) {
         float vlo[3] = {INFINITY, INFINITY, INFINITY};
         float vhi[3] = {-INFINITY, -INFINITY, -INFINITY};
         for (unsigned v = 0; v < 3; ++v)
            for (unsigned a = 0; a < 3; ++a) {
               vlo[a] = fminf(vlo[a], p[v][a]);
               vhi[a] = fmaxf(vhi[a], p[v][a]);
            }
         const float full_d[3] = {vhi[0] - vlo[0], vhi[1] - vlo[1], vhi[2] - vlo[2]};
         const float clip_d[3] = {chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]};
         const float full_a = full_d[0] * full_d[1] + full_d[1] * full_d[2] + full_d[0] * full_d[2];
         const float clip_a = clip_d[0] * clip_d[1] + clip_d[1] * clip_d[2] + clip_d[0] * clip_d[2];
         if (full_a > 0.0f && clip_a < 0.85f * full_a)
            (*tighter_leaves)++;
      }
   }
}

struct presplit_run_result {
   uint32_t orig_active;
   uint32_t final_active;
   uint32_t tighter_leaves;
   uint32_t hits;
   uint64_t visits;
   double rel_area;
};

static struct presplit_run_result
run_presplit_scene(struct context *ctx, VkPipeline analyze, VkPipeline split,
                   VkPipeline sort, VkPipeline hploc, enum planner planner,
                   const struct presplit_tri *tris, uint32_t orig_count,
                   uint32_t extra_budget, bool do_presplit, uint32_t rays,
                   uint32_t ray_seed, bool check_gen1_leaf)
{
   const uint32_t total_leaves = do_presplit ? orig_count + extra_budget : orig_count;
   struct hk_agx3_as_layout layout;
   assert(hk_agx3_as_layout_init(total_leaves, &layout));

   struct tree t = {
      .type = TRIANGLES, .shape = BALANCED, .bounds = BOUNDS_NORMAL,
      .opacity = OPAQUE, .leaves = total_leaves,
      .node_bound = layout.node_bound, .slot_bound = layout.slot_bound,
   };
   ctx->used = 0;
   t.nodes = calloc(layout.node_bound, sizeof(*t.nodes));
   assert(t.nodes);
   const size_t ir_bytes = node_offset(&t, layout.node_bound);
   t.ir_map = alloc_arena(ctx, ir_bytes, 64, &t.ir);
   t.header_map = alloc_arena(ctx, sizeof(*t.header_map), 64, &t.header);
   memset(t.ir_map, 0, ir_bytes);
   memset(t.header_map, 0, sizeof(*t.header_map));

   uint64_t ids_gpu[2];
   struct key32_id_pair *ids_map[2];
   for (unsigned i = 0; i < 2; ++i) {
      ids_map[i] = alloc_arena(ctx, total_leaves * sizeof(*ids_map[i]), 64, &ids_gpu[i]);
      memset(ids_map[i], 0xcc, total_leaves * sizeof(*ids_map[i]));
   }

   float scene_lo[3] = {INFINITY, INFINITY, INFINITY};
   float scene_hi[3] = {-INFINITY, -INFINITY, -INFINITY};
   uint32_t orig_active = 0;
   for (uint32_t i = 0; i < orig_count; ++i) {
      if (!tris[i].active) {
         ((uint32_t *)ids_map[0])[i] = VK_BVH_INVALID_NODE;
         continue;
      }
      struct vk_ir_triangle_node *ir =
         (struct vk_ir_triangle_node *)(t.ir_map + node_offset(&t, i));
      float lo[3] = {INFINITY, INFINITY, INFINITY};
      float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
      for (unsigned v = 0; v < 3; ++v) {
         for (unsigned a = 0; a < 3; ++a) {
            ir->coords[v][a] = tris[i].v[v][a];
            lo[a] = fminf(lo[a], tris[i].v[v][a]);
            hi[a] = fmaxf(hi[a], tris[i].v[v][a]);
         }
      }
      memcpy(&ir->base.aabb.min, lo, sizeof(lo));
      memcpy(&ir->base.aabb.max, hi, sizeof(hi));
      ir->triangle_id = i;
      ir->geometry_id_and_flags = tris[i].geom_flags;
      memcpy(t.nodes[i].lo, lo, sizeof(lo));
      memcpy(t.nodes[i].hi, hi, sizeof(hi));
      t.nodes[i].records = 1;
      t.nodes[i].opacities = 1;
      for (unsigned a = 0; a < 3; ++a) {
         scene_lo[a] = fminf(scene_lo[a], lo[a]);
         scene_hi[a] = fmaxf(scene_hi[a], hi[a]);
      }
      ((uint32_t *)ids_map[0])[i] = ir_id(&t, i);
      orig_active++;
   }
   assert(orig_active > 0);
   t.header_map->active_leaf_count = orig_active;
   for (unsigned a = 0; a < 3; ++a) {
      t.header_map->min_bounds[a] = emulated_float(scene_lo[a]);
      t.header_map->max_bounds[a] = emulated_float(scene_hi[a]);
   }

   if (do_presplit) {
      /* Zero vk_presplit_state at sort_buffer_offset[1], matching runtime. */
      memset(ids_map[1], 0, sizeof(struct vk_presplit_state));
      const struct presplit_args ps_args = {
         .bvh = t.ir,
         .header = t.header,
         .ids = ids_gpu[0],
         .state = ids_gpu[1],
         .orig_leaf_count = orig_count,
         .leaf_count = total_leaves,
      };
      dispatch(ctx, analyze, &ps_args, sizeof(ps_args),
               DIV_ROUND_UP(total_leaves, ctx->lanes));
      dispatch(ctx, split, &ps_args, sizeof(ps_args),
               DIV_ROUND_UP(orig_count, ctx->lanes));

      /* Validate post-presplit invariants: active count, valid IDs,
       * non-opaque triangles untouched, clipped bounds finite and contained. */
      const uint32_t final_active = t.header_map->active_leaf_count;
      assert(final_active >= orig_active && final_active <= total_leaves);
      uint32_t counted_active = 0;
      uint32_t *ref_counts = calloc(orig_count, sizeof(*ref_counts));
      assert(ref_counts);
      for (uint32_t i = 0; i < total_leaves; ++i) {
         const uint32_t id = ((uint32_t *)ids_map[0])[i];
         if (id == VK_BVH_INVALID_NODE)
            continue;
         counted_active++;
         assert((id & 3u) == vk_ir_node_triangle);
         const uint32_t slot = (id & ~3u) / sizeof(struct vk_ir_triangle_node);
         assert(slot == i && slot < total_leaves);
         const struct vk_ir_triangle_node *ir =
            (const struct vk_ir_triangle_node *)(t.ir_map + node_offset(&t, i));
         assert(ir->triangle_id < orig_count && tris[ir->triangle_id].active);
         assert(ir->geometry_id_and_flags == tris[ir->triangle_id].geom_flags);
         ref_counts[ir->triangle_id]++;
         float vlo[3] = {INFINITY, INFINITY, INFINITY};
         float vhi[3] = {-INFINITY, -INFINITY, -INFINITY};
         for (unsigned v = 0; v < 3; ++v)
            for (unsigned a = 0; a < 3; ++a) {
               assert(ir->coords[v][a] == tris[ir->triangle_id].v[v][a]);
               vlo[a] = fminf(vlo[a], ir->coords[v][a]);
               vhi[a] = fmaxf(vhi[a], ir->coords[v][a]);
            }
         float blo[3], bhi[3];
         memcpy(blo, &ir->base.aabb.min, sizeof(blo));
         memcpy(bhi, &ir->base.aabb.max, sizeof(bhi));
         for (unsigned a = 0; a < 3; ++a) {
            assert(isfinite(blo[a]) && isfinite(bhi[a]) && blo[a] <= bhi[a]);
            assert(blo[a] >= vlo[a] && bhi[a] <= vhi[a]);
         }
         memcpy(t.nodes[i].lo, blo, sizeof(blo));
         memcpy(t.nodes[i].hi, bhi, sizeof(bhi));
         t.nodes[i].records = 1;
         t.nodes[i].opacities = 1;
      }
      assert(counted_active == final_active);
      for (uint32_t i = 0; i < orig_count; ++i) {
         if (!tris[i].active)
            assert(ref_counts[i] == 0);
         else if ((tris[i].geom_flags & VK_GEOMETRY_OPAQUE) == 0u)
            assert(ref_counts[i] == 1);
         else
            assert(ref_counts[i] >= 1 && ref_counts[i] <= 8);
      }
      free(ref_counts);
   }

   t.active = t.header_map->active_leaf_count;
   /* Morton sort directly on the post-presplit ids_map[0] buffer. */
   const uint32_t groups = DIV_ROUND_UP(t.leaves, SORT_GROUP * SORT_KEYS);
   const uint32_t passes = util_logbase2_ceil(groups) + 1;
   for (uint32_t pass = 0; pass < passes; ++pass) {
      const struct morton_sort_args sargs = {
         .bvh = t.ir, .header = t.header,
         .ids_even = ids_gpu[0], .ids_odd = ids_gpu[1],
         .leaf_count = t.leaves, .pass = pass,
      };
      dispatch(ctx, sort, &sargs, sizeof(sargs), groups);
   }
   const uint64_t sorted = ids_gpu[passes & 1];
   const uint64_t other = ids_gpu[~passes & 1];

   uint64_t ranges_gpu;
   uint32_t *ranges = alloc_arena(ctx, t.leaves * 4, 64, &ranges_gpu);
   memset(ranges, 0xff, t.leaves * 4);
   t.header_map->ir_internal_node_count = 0;
   const struct hploc_args hargs = {
      .header = t.header, .bvh = t.ir, .ids = sorted, .ranges = ranges_gpu,
      .cluster_ids = other, .internal_node_base = node_offset(&t, t.leaves),
      .ir_leaf_stride = sizeof(struct vk_ir_triangle_node),
      .ir_leaf_type = vk_ir_node_triangle,
   };
   dispatch(ctx, hploc, &hargs, sizeof(hargs), DIV_ROUND_UP(t.leaves, ctx->lanes));

   t.internals = t.header_map->ir_internal_node_count;
   assert(t.internals == t.active - 1);
   for (uint32_t i = t.leaves; i < t.leaves + t.internals; ++i) {
      const struct vk_ir_box_node *box =
         (const struct vk_ir_box_node *)(t.ir_map + node_offset(&t, i));
      struct node *n = &t.nodes[i];
      *n = (struct node){.opacities = 1};
      for (unsigned c = 0; c < 2; ++c) {
         const uint32_t offset = box->children[c] & ~3u;
         const uint32_t root_offset = node_offset(&t, t.leaves);
         const uint32_t child =
            offset < root_offset ? offset / sizeof(struct vk_ir_triangle_node)
                                 : t.leaves + (offset - root_offset) / sizeof(*box);
         assert(child < i && ir_id(&t, child) == box->children[c]);
         n->child[c] = child;
         n->records += t.nodes[child].records;
      }
      memcpy(n->lo, &box->base.aabb.min, sizeof(n->lo));
      memcpy(n->hi, &box->base.aabb.max, sizeof(n->hi));
   }
   assert(t.nodes[root_id(&t)].records == t.active);

   struct presplit_run_result res = {
      .orig_active = orig_active,
      .final_active = t.active,
      .rel_area = relative_area(&t),
   };

   if (ctx->can_encode) {
      uint32_t jobs = 0, end_slot = 0;
      uint8_t *image = encode_native_image(ctx, &t, planner, 0, false, &jobs, &end_slot);
      bool *seen_orig = calloc(orig_count, sizeof(*seen_orig));
      assert(seen_orig);
      validate_presplit_image(image, end_slot, 0, orig_count, tris,
                              &res.tighter_leaves, seen_orig);
      for (uint32_t i = 0; i < orig_count; ++i)
         assert(seen_orig[i] == tris[i].active);
      free(seen_orig);

      /* Also verify Gen1 leaf encoder writes clipped root_word bounds while
       * preserving full QTB vertex quantization when requested. */
      if (check_gen1_leaf && do_presplit && res.final_active > orig_active) {
         uint64_t gjobs_gpu, gimg_gpu, gstat_gpu, gstate_gpu;
         struct hk_agx3_leaf_job *gjob =
            alloc_arena(ctx, sizeof(*gjob), 64, &gjobs_gpu);
         uint8_t *gimg = alloc_arena(ctx, 16 * 64, 64, &gimg_gpu);
         uint32_t *gstat = alloc_arena(ctx, 64, 64, &gstat_gpu);
         struct hk_agx3_plan_state *gstate =
            alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &gstate_gpu);
         memset(gimg, 0xee, 16 * 64);
         *gstat = NONE;
         *gstate = (struct hk_agx3_plan_state){.job_count = 1};
         /* Pick the first split triangle slot written into IR at orig_count. */
         const uint32_t split_slot = orig_count;
         *gjob = (struct hk_agx3_leaf_job){
            .intermediate_bvh = t.ir,
            .output_bvh = gimg_gpu,
            .root_slot = 0,
            .child_slot = 1,
            .child_count = 1,
            .node_kind = HK_AGX3_NODE_LEAF,
            .triangle_offsets = { node_offset(&t, split_slot) },
         };
         const struct hk_agx3_leaf_args gpush = {
            .jobs = gjobs_gpu, .status = gstat_gpu, .job_count = 1,
            .counts = gstate_gpu, .leaf_bound = total_leaves,
         };
         dispatch(ctx, ctx->gen1_node, &gpush, sizeof(gpush), 1);
         assert(*gstat == HK_AGX3_LEAF_SUCCESS);
         uint32_t gen1_tighter = 0;
         bool *gseen = calloc(orig_count, sizeof(*gseen));
         assert(gseen);
         validate_presplit_image(gimg, 16, 0, orig_count, tris, &gen1_tighter, gseen);
         assert(gen1_tighter == 1u);
         free(gseen);
      }

      /* Trace rays against brute force over the original unsplit triangles. */
      const struct node *root = &t.nodes[root_id(&t)];
      for (uint32_t r = 0; r < rays; ++r) {
         const uint32_t h = (ray_seed * 4099u + r) * 29u;
         float o[3], d[3], len = 0.0f;
         for (unsigned a = 0; a < 3; ++a) {
            const float p = (float)(hash(h + 1 + a) & 0xffffu) / 65535.0f;
            const float q = (float)(hash(h + 4 + a) & 0xffffu) / 65535.0f;
            o[a] = root->lo[a] + (root->hi[a] - root->lo[a]) * p;
            d[a] = 2.0f * q - 1.0f;
            if (fabsf(d[a]) < 1e-3f)
               d[a] = 1e-3f;
            len += d[a] * d[a];
         }
         for (unsigned a = 0; a < 3; ++a)
            d[a] /= sqrtf(len);

         struct ray_hit ref = {.prim = NONE, .t = 1e9f, .visits = 0};
         for (uint32_t i = 0; i < orig_count; ++i) {
            if (!tris[i].active)
               continue;
            float th;
            if (ray_tri_hit(o, d, 0.0f, ref.t, tris[i].v[0], tris[i].v[1],
                            tris[i].v[2], &th) &&
                (th < ref.t || (th == ref.t && i < ref.prim))) {
               ref.t = th;
               ref.prim = i;
            }
         }
         const struct ray_hit hit = trace_native_bvh(&t, image, o, d, 1e9f);
         assert(hit.prim == ref.prim || fabsf(hit.t - ref.t) <= 1e-3f);
         res.hits += ref.prim != NONE;
         res.visits += hit.visits;
      }
   }

   free_tree(&t);
   return res;
}

static void
check_triangle_presplit_bvh(struct context *ctx)
{
   const VkPipeline analyze =
      make_runtime_pipeline(ctx, presplit_analyze_spv, sizeof(presplit_analyze_spv), 0);
   const VkPipeline split =
      make_runtime_pipeline(ctx, presplit_triangles_spv, sizeof(presplit_triangles_spv), 0);
   const VkPipeline sort =
      make_runtime_pipeline(ctx, morton_sort_spv, sizeof(morton_sort_spv), 0);
   const VkPipeline hploc =
      make_runtime_pipeline(ctx, hploc_spv, sizeof(hploc_spv),
                            VK_BUILD_FLAG_HPLOC_MERGE_CREDIT);

   /* 1. SkewedLong: 512 small detail triangles + 32 long diagonal planks. */
   {
      enum { SMALL = 512, LONG = 32, TOTAL = SMALL + LONG, RAYS = 600 };
      struct presplit_tri *tris = calloc(TOTAL, sizeof(*tris));
      assert(tris);
      for (uint32_t i = 0; i < SMALL; ++i) {
         const uint32_t h = i * 7u + 13u;
         const float x = 100.0f * (float)(hash(h) & 0xffffu) / 65535.0f;
         const float y = 100.0f * (float)(hash(h + 1) & 0xffffu) / 65535.0f;
         const float z = 100.0f * (float)(hash(h + 2) & 0xffffu) / 65535.0f;
         tris[i] = (struct presplit_tri){
            .v = {{x, y, z}, {x + 1.0f, y + 0.1f, z}, {x, y + 1.0f, z + 0.2f}},
            .geom_flags = VK_GEOMETRY_OPAQUE,
            .active = true,
         };
      }
      for (uint32_t i = 0; i < LONG; ++i) {
         const float off = (float)i * 2.5f;
         tris[SMALL + i] = (struct presplit_tri){
            .v = {{off, 0.0f, off * 0.25f},
                  {off + 80.0f, 80.0f, off * 0.25f + 75.0f},
                  {off + 82.0f, 80.0f, off * 0.25f + 74.0f}},
            .geom_flags = VK_GEOMETRY_OPAQUE,
            .active = true,
         };
      }
      const uint32_t extra = TOTAL / 4u;
      const struct presplit_run_result base =
         run_presplit_scene(ctx, analyze, split, sort, hploc, PLAN_PAIRS,
                            tris, TOTAL, extra, false, RAYS, 1, false);
      const struct presplit_run_result opt_pairs =
         run_presplit_scene(ctx, analyze, split, sort, hploc, PLAN_PAIRS,
                            tris, TOTAL, extra, true, RAYS, 1, true);
      const struct presplit_run_result opt_unpaired =
         run_presplit_scene(ctx, analyze, split, sort, hploc, PLAN,
                            tris, TOTAL, extra, true, RAYS, 1, false);

      printf("  presplit SkewedLong: active %u -> %u, area %.2f -> %.2f",
             base.final_active, opt_pairs.final_active, base.rel_area, opt_pairs.rel_area);
      if (ctx->can_encode) {
         printf(", visits %.2f -> %.2f (%+.1f%%), tighter_leaves=%u (%u hits)",
                (double)base.visits / RAYS, (double)opt_pairs.visits / RAYS,
                100.0 * ((double)opt_pairs.visits / base.visits - 1.0),
                opt_pairs.tighter_leaves, opt_pairs.hits);
      }
      printf("\n");
      assert(opt_pairs.final_active > base.final_active);
      assert(opt_pairs.rel_area < 0.85 * base.rel_area);
      if (ctx->can_encode) {
         assert(opt_pairs.tighter_leaves > 0 && opt_unpaired.tighter_leaves > 0);
         assert(opt_pairs.visits < base.visits * 85 / 100);
         assert(opt_unpaired.visits < base.visits * 85 / 100);
      }

      /* Tight budget exhaustion (only 4 extra leaf slots): must cap cleanly. */
      const struct presplit_run_result tight =
         run_presplit_scene(ctx, analyze, split, sort, hploc, PLAN_PAIRS,
                            tris, TOTAL, 4, true, 200, 2, false);
      assert(tight.final_active <= TOTAL + 4);
      assert(tight.final_active > TOTAL);

      /* Mixed opaque + non-opaque: non-opaque planks must never split. */
      for (uint32_t i = 0; i < LONG; i += 2)
         tris[SMALL + i].geom_flags = 0u;
      const struct presplit_run_result mixed =
         run_presplit_scene(ctx, analyze, split, sort, hploc, PLAN_PAIRS,
                            tris, TOTAL, extra, true, 200, 3, false);
      assert(mixed.final_active > TOTAL);
      assert(mixed.final_active < opt_pairs.final_active);
      free(tris);
   }

   /* 2. UniformGrid (axis-aligned uniform quads): must emit ZERO extra leaves. */
   {
      enum { GRID = 16, TOTAL = GRID * GRID * 2 };
      struct presplit_tri *tris = calloc(TOTAL, sizeof(*tris));
      assert(tris);
      uint32_t idx = 0;
      for (uint32_t y = 0; y < GRID; ++y) {
         for (uint32_t x = 0; x < GRID; ++x) {
            const float fx = (float)x, fy = (float)y;
            tris[idx++] = (struct presplit_tri){
               .v = {{fx, fy, 0.0f}, {fx + 1.0f, fy, 0.0f}, {fx, fy + 1.0f, 0.0f}},
               .geom_flags = VK_GEOMETRY_OPAQUE,
               .active = true,
            };
            tris[idx++] = (struct presplit_tri){
               .v = {{fx + 1.0f, fy + 1.0f, 0.0f}, {fx, fy + 1.0f, 0.0f}, {fx + 1.0f, fy, 0.0f}},
               .geom_flags = VK_GEOMETRY_OPAQUE,
               .active = true,
            };
         }
      }
      const struct presplit_run_result res =
         run_presplit_scene(ctx, analyze, split, sort, hploc, PLAN_PAIRS,
                            tris, TOTAL, TOTAL / 4u, true, 200, 4, false);
      assert(res.final_active == TOTAL);
      free(tris);
   }

   /* 3. Edge cases: inactive leaves, degenerate zero-area tris, extreme scale,
    * and orig_active < 64 bypass. */
   {
      enum { TOTAL = 128 };
      struct presplit_tri *tris = calloc(TOTAL, sizeof(*tris));
      assert(tris);
      for (uint32_t i = 0; i < TOTAL; ++i) {
         const float s = 1e6f;
         const float x = (float)(i % 16) * s;
         const float y = (float)(i / 16) * s;
         tris[i] = (struct presplit_tri){
            .v = {{x, y, 0.0f}, {x + s, y, 0.0f}, {x, y + s, 0.0f}},
            .geom_flags = VK_GEOMETRY_OPAQUE,
            .active = (i % 3) != 0, /* 85 active, 43 inactive */
         };
      }
      /* Zero-area degenerate triangle + huge diagonal triangle. */
      tris[1] = (struct presplit_tri){
         .v = {{1e6f, 1e6f, 0.0f}, {1e6f, 1e6f, 0.0f}, {1e6f, 1e6f, 0.0f}},
         .geom_flags = VK_GEOMETRY_OPAQUE,
         .active = true,
      };
      tris[2] = (struct presplit_tri){
         .v = {{0.0f, 0.0f, 0.0f}, {16e6f, 16e6f, 16e6f}, {16.1e6f, 16e6f, 16e6f}},
         .geom_flags = VK_GEOMETRY_OPAQUE,
         .active = true,
      };
      const struct presplit_run_result edge =
         run_presplit_scene(ctx, analyze, split, sort, hploc, PLAN_PAIRS,
                            tris, TOTAL, TOTAL / 4u, true, 200, 5, false);
      assert(edge.final_active > edge.orig_active);

      /* Active count < 64 bypasses splitting even when orig_count >= 64. */
      for (uint32_t i = 40; i < TOTAL; ++i)
         tris[i].active = false;
      const struct presplit_run_result small_active =
         run_presplit_scene(ctx, analyze, split, sort, hploc, PLAN_PAIRS,
                            tris, TOTAL, TOTAL / 4u, true, 100, 6, false);
      assert(small_active.final_active == small_active.orig_active);
      free(tris);
   }

   vkDestroyPipeline(ctx->device, analyze, NULL);
   vkDestroyPipeline(ctx->device, split, NULL);
   vkDestroyPipeline(ctx->device, sort, NULL);
   vkDestroyPipeline(ctx->device, hploc, NULL);
}

/* The margin that a ray brings for the boxes of a structure, as
 * agx_nir_gen1_ray_core_words() and hk_m5_rt_setup() compute it but for the
 * last ulp. They count bounds up to `near` from the world's origin; with an
 * infinite `near`, up to the farthest bound. */
static float
ray_margin(bool m5, const float o[3], unsigned major, const float lo[3],
           const float hi[3], float near)
{
   float far[3], origin = 0, farthest = 0;
   for (unsigned a = 0; a < 3; ++a) {
      far[a] = fmaxf(fabsf(o[a] - lo[a]), fabsf(o[a] - hi[a]));
      farthest = fmaxf(farthest, far[a]);
      origin = fmaxf(origin, fabsf(o[a]));
      far[a] = fminf(far[a], fabsf(o[a]) + near);
   }
   if (m5)
      return fminf(farthest, origin + near) * 0x1p-20f;
   return (far[major] + fmaxf(far[(major + 1) % 3], far[(major + 2) % 3])) * 0x1.4p-22f;
}

/* A box test that rounds as hardware may: planes are steps from the node's
 * base, which is relative to the ray, and only the two minor axes of the
 * direction get the ray's margin. */
static bool
ray_grid_hit(const float o[3], const float inv_d[3], unsigned major,
             float margin, const float base[3], const float step[3],
             uint64_t word, float tmax, float *t)
{
   float tn = 0, tf = tmax;
   for (unsigned a = 0; a < 3; ++a) {
      const float qlo = (word >> (57 - 7 * a)) & 127, qhi = (word >> (36 - 7 * a)) & 127;
      const float widen = a == major ? 0 : margin, from = base[a] - o[a];
      const float t0 = (from + qlo * step[a] - widen) * inv_d[a];
      const float t1 = (from + qhi * step[a] + widen) * inv_d[a];
      tn = fmaxf(tn, fminf(t0, t1));
      tf = fminf(tf, fmaxf(t0, t1));
   }
   *t = tn;
   return tn <= tf;
}

/* The first face of a hollow box, which rays can start in. */
static bool
ray_shell_hit(const float o[3], const float inv_d[3], const float box[6], float *t)
{
   float tn = -INFINITY, tf = INFINITY;
   for (unsigned a = 0; a < 3; ++a) {
      const float t0 = (box[a] - o[a]) * inv_d[a], t1 = (box[a + 3] - o[a]) * inv_d[a];
      tn = fmaxf(tn, fminf(t0, t1));
      tf = fminf(tf, fmaxf(t0, t1));
   }
   *t = tn >= 0 ? tn : tf;
   return tn <= tf && tf >= 0;
}

/* Trace a structure of hollow boxes. Counts the instances that the ray enters. */
static struct ray_hit
trace_instances(const uint8_t *image, float (*boxes)[6], const float o[3],
                const float d[3], unsigned major, float margin, uint64_t *entered)
{
   const float inv_d[3] = {1.0f / d[0], 1.0f / d[1], 1.0f / d[2]};
   struct ray_hit hit = {.prim = NONE, .t = INFINITY};
   struct {
      uint32_t slot;
      float t;
   } stack[256] = {{0}};
   for (uint32_t sp = 1; sp > 0;) {
      const uint32_t slot = stack[--sp].slot;
      if (stack[sp].t > hit.t)
         continue;
      ++hit.visits;
      const uint64_t *node = (const uint64_t *)(image + (size_t)slot * 64u);
      uint32_t kind, count, child_slot;
      float base[3], step[3];
      decode_node_header(node, &kind, &count, &child_slot, base, step);
      assert(kind == HK_AGX3_NODE_INNER || kind == HK_AGX3_NODE_INSTANCES);
      const uint32_t first = sp;
      for (uint32_t c = 0; c < count; ++c) {
         float t;
         if (!ray_grid_hit(o, inv_d, major, margin, base, step, node[c], hit.t, &t))
            continue;
         if (kind == HK_AGX3_NODE_INSTANCES) {
            const uint32_t id =
               ((const uint32_t *)(image + (size_t)(child_slot + 2 * c) * 64u))[25];
            ++*entered;
            if (ray_shell_hit(o, inv_d, boxes[id], &t) &&
                (t < hit.t || (t == hit.t && id < hit.prim))) {
               hit.t = t;
               hit.prim = id;
            }
            continue;
         }
         /* The nearest child comes off the stack first. */
         uint32_t i = sp++;
         assert(sp <= ARRAY_SIZE(stack));
         for (; i > first && stack[i - 1].t < t; --i)
            stack[i] = stack[i - 1];
         stack[i].slot = child_slot + c;
         stack[i].t = t;
      }
   }
   return hit;
}

/* What the encoder adds to each side of a top-level box (agx3_as_margin.h). */
static float
box_slack(const float box[6])
{
   float beyond[3];
   for (unsigned a = 0; a < 3; ++a) {
      const float reach = fmaxf(fabsf(box[a]), fabsf(box[a + 3]));
      beyond[a] = fmaxf(fminf(reach, AGX3_AS_BOX_FAR) - AGX3_AS_BOX_NEAR, 0);
   }
   return AGX3_AS_BOX_SLACK * fmaxf(beyond[0] + beyond[1],
                                    beyond[2] + fmaxf(beyond[0], beyond[1]));
}

/* Whether the nodes at two slots have the same boxes and the same instances below
 * them. The plan hands out slots in no fixed order, so those can differ. */
static bool
same_boxes(const uint8_t *const image[2], uint32_t slot0, uint32_t slot1)
{
   const uint32_t slot[2] = {slot0, slot1};
   const uint64_t *node[2];
   uint32_t kind[2], count[2], child_slot[2];
   float base[2][3], step[2][3];
   for (unsigned i = 0; i < 2; ++i) {
      node[i] = (const uint64_t *)(image[i] + (size_t)slot[i] * 64u);
      decode_node_header(node[i], &kind[i], &count[i], &child_slot[i], base[i], step[i]);
   }
   if (kind[0] != kind[1] || count[0] != count[1] ||
       memcmp(base[0], base[1], sizeof(base[0])) || memcmp(step[0], step[1], sizeof(step[0])))
      return false;
   for (uint32_t c = 0; c < count[0]; ++c) {
      /* The bounds are the upper 42 bits. */
      if (node[0][c] >> 22 != node[1][c] >> 22)
         return false;
      if (kind[0] == HK_AGX3_NODE_INNER) {
         if (!same_boxes(image, child_slot[0] + c, child_slot[1] + c))
            return false;
      } else {
         uint32_t id[2];
         for (unsigned i = 0; i < 2; ++i)
            id[i] = ((const uint32_t *)(image[i] + (size_t)(child_slot[i] + 2 * c) * 64u))[25];
         if (id[0] != id[1])
            return false;
      }
   }
   return true;
}

/* One instance that reaches far out must not make rays enter the others, and no
 * ray may lose a hit: neither near the world's origin, nor far out on the long
 * instance. Compared with boxes without slack and rays whose margin covers the
 * farthest bound, which is what the paper does, and what the driver did. */
static void
check_long_instances(struct context *ctx)
{
   enum { COUNT = 4096, RAYS = 2000 };
   static const struct {
      const char *name;
      float long_half[3];  /* half the size of the first instance */
      float offset;        /* of all the others, along each axis */
      float max_entered;   /* against the old margins */
   } scenes[] = {
      {"cube", {4, 4, 4}, 0, 1},
      {"cube at 3e4", {4, 4, 4}, 3e4, 1},
      {"cube at 1e6", {4, 4, 4}, 1e6, 1.5},
      {"x 1e6", {1e6, 4, 4}, 0, 1},
      {"x 1e7", {1e7, 4, 4}, 0, 1},
      {"x 1e8", {1e8, 4, 4}, 0, 0.2},
      {"y 1e8", {4, 1e8, 4}, 0, 0.2},
      {"x and z 1e8", {1e8, 4, 1e8}, 0, 0.2},
      {"all 1e8", {1e8, 1e8, 1e8}, 0, 0.2},
      {"x 1e38", {1e38, 4, 4}, 0, 0.2},
   };
   const VkPipeline sort =
      make_runtime_pipeline(ctx, morton_sort_spv, sizeof(morton_sort_spv), 0);
   const VkPipeline hploc = make_runtime_pipeline(ctx, hploc_spv, sizeof(hploc_spv),
                                                  VK_BUILD_FLAG_HPLOC_MERGE_CREDIT);
   float (*boxes)[6] = calloc(COUNT, sizeof(*boxes));
   assert(boxes);
   unsigned failures = 0;

   for (unsigned s = 0; s < ARRAY_SIZE(scenes); ++s) {
      ctx->used = 0;
      struct tree t;
      make_spatial_tree(ctx, &t, INSTANCES, COUNT);
      float reach = 0;
      for (uint32_t i = 0; i < COUNT; ++i) {
         for (unsigned a = 0; a < 3; ++a) {
            float centre = scenes[s].offset + 1000 * (hash(i * 6 + a) * 0x1p-32f);
            float half = 1 + 5 * (hash(i * 6 + 3 + a) * 0x1p-32f);
            if (i == 0) {
               half = scenes[s].long_half[a];
               if (half > 1000)
                  centre = 0;
            }
            boxes[i][a] = centre - half;
            boxes[i][a + 3] = centre + half;
            reach = fmaxf(reach, fmaxf(fabsf(boxes[i][a]), fabsf(boxes[i][a + 3])));
         }
         struct vk_ir_node *ir = (struct vk_ir_node *)(t.ir_map + node_offset(&t, i));
         memcpy(&ir->aabb, boxes[i], sizeof(boxes[i]));
         memcpy(t.nodes[i].lo, boxes[i], sizeof(t.nodes[i].lo));
         memcpy(t.nodes[i].hi, boxes[i] + 3, sizeof(t.nodes[i].hi));
      }
      build_hploc(ctx, &t, sort, hploc);
      float root[6];
      memcpy(root, t.nodes[root_id(&t)].lo, 3 * sizeof(float));
      memcpy(root + 3, t.nodes[root_id(&t)].hi, 3 * sizeof(float));

      const size_t mark = ctx->used;
      uint8_t *image[2];
      for (unsigned fixed = 0; fixed < 2; ++fixed) {
         ctx->used = mark;
         uint32_t jobs, end;
         const uint8_t *encoded =
            encode_native_image(ctx, &t, PLAN, 0, fixed, &jobs, &end);
         /* The boxes of the second one have the slack, up to rounding it. */
         for (uint32_t i = 0; i < COUNT && fixed; ++i) {
            const float slack = 0.999f * box_slack(boxes[i]);
            for (unsigned a = 0; a < 3; ++a) {
               t.nodes[i].lo[a] = boxes[i][a] - slack;
               t.nodes[i].hi[a] = boxes[i][a + 3] + slack;
            }
         }
         bool *seen = calloc(COUNT, sizeof(*seen));
         assert(seen);
         float lo[3], hi[3];
         validate_native_subtree(&t, encoded, end, 0, seen, lo, hi);
         for (uint32_t i = 0; i < COUNT; ++i)
            assert(seen[i]);
         free(seen);
         image[fixed] = malloc((size_t)end * 64u);
         assert(image[fixed]);
         memcpy(image[fixed], encoded, (size_t)end * 64u);
      }

      /* Structures close to the origin stay as they are. */
      const bool ordinary = reach <= AGX3_AS_BOX_NEAR;
      assert(!ordinary || same_boxes((const uint8_t *const *)image, 0, 0));

      /* Together, a ray and a box have at least the margin of the paper for
       * that box: 5 * 2^-24 of the distances along the major and a minor axis. */
      for (uint32_t i = 0; i < COUNT; i += i ? 37 : 1) {
         const float added = box_slack(boxes[i]);
         double slack = INFINITY;
         for (unsigned a = 0; a < 3; ++a) {
            const float lo = boxes[i][a] - added, hi = boxes[i][a + 3] + added;
            assert(isfinite(lo) && isfinite(hi));
            slack = fmin(slack, fmin((double)boxes[i][a] - lo, (double)hi - boxes[i][a + 3]));
         }
         assert(slack >= 0);
         for (unsigned k = 0; k < 8 && reach < AGX3_AS_BOX_FAR; ++k) {
            float o[3];
            double far[3];
            for (unsigned a = 0; a < 3; ++a) {
               o[a] = random_float(i * 24 + k * 3 + a, k * 4);
               far[a] = fmax(fabs((double)o[a] - boxes[i][a]),
                             fabs((double)o[a] - boxes[i][a + 3]));
            }
            for (unsigned major = 0; major < 3; ++major) {
               const double paper =
                  0x1.4p-22 * (far[major] + fmax(far[(major + 1) % 3], far[(major + 2) % 3]));
               for (unsigned m5 = 0; m5 < 2; ++m5) {
                  const float margin = ray_margin(m5, o, major, root, root + 3, AGX3_AS_NEAR);
                  assert(margin + slack >= paper * (1 - 0x1p-20));
                  if (ordinary)
                     assert(margin == ray_margin(m5, o, major, root, root + 3, INFINITY));
               }
            }
         }
      }

      uint64_t visits[2][2] = {{0}}, entered[2][2] = {{0}};
      uint32_t hits = 0, long_hits = 0, lost[2][2] = {{0}};
      for (uint32_t r = 0; r < RAYS; ++r) {
         /* Half of the rays have random directions. The others aim at the edge
          * of an instance, or far out along that of the long one. */
         const uint32_t h = (s * RAYS + r) * 16;
         const bool aimed = r & 1, at_long = (r & 3) == 3;
         const uint32_t target = at_long ? 0 : hash(h) % COUNT;
         const unsigned along = hash(h + 1) % 3;
         float o[3], d[3], length = 0;
         unsigned major = 0;
         for (unsigned a = 0; a < 3; ++a) {
            const float u = hash(h + 2 + a) * 0x1p-32f, v = hash(h + 5 + a) * 0x1p-32f;
            o[a] = scenes[s].offset + 1000 * u;
            d[a] = 2 * v - 1;
            if (aimed) {
               const float *box = boxes[target];
               const bool is_long = box[a + 3] - box[a] > 1000;
               const float edge = v < 0.5f ? box[a] : box[a + 3];
               /* From the origin of the ray to 1e8 out, on a log scale. */
               const float out = o[a] + (v < 0.5f ? -1 : 1) * exp2f(26.5f * u);
               d[a] = (is_long ? CLAMP(out, box[a], box[a + 3])
                       : a == along ? box[a] + (box[a + 3] - box[a]) * v : edge) - o[a];
            }
            if (d[a] == 0)
               d[a] = 1e-6f;
            length += d[a] * d[a];
         }
         for (unsigned a = 0; a < 3; ++a) {
            d[a] /= sqrtf(length);
            if (fabsf(d[a]) > fabsf(d[major]))
               major = a;
         }

         const float inv_d[3] = {1.0f / d[0], 1.0f / d[1], 1.0f / d[2]};
         struct ray_hit reference = {.prim = NONE, .t = INFINITY};
         for (uint32_t i = 0; i < COUNT; ++i) {
            float th;
            if (ray_shell_hit(o, inv_d, boxes[i], &th) && th < reference.t) {
               reference.t = th;
               reference.prim = i;
            }
         }
         hits += reference.prim != NONE;
         long_hits += reference.prim == 0;
         for (unsigned m5 = 0; m5 < 2; ++m5) {
            for (unsigned fixed = 0; fixed < 2; ++fixed) {
               const float margin = ray_margin(m5, o, major, root, root + 3,
                                               fixed ? AGX3_AS_NEAR : INFINITY);
               uint64_t n = 0;
               const struct ray_hit hit =
                  trace_instances(image[fixed], boxes, o, d, major, margin, &n);
               lost[m5][fixed] += hit.prim != reference.prim || hit.t != reference.t;
               if (!aimed) {
                  visits[m5][fixed] += hit.visits;
                  entered[m5][fixed] += n;
               }
            }
         }
      }
      for (unsigned m5 = 0; m5 < 2; ++m5) {
         const bool ok = !lost[m5][0] && !lost[m5][1] && hits > RAYS / 8 && long_hits > 0 &&
                         entered[m5][1] <= scenes[s].max_entered * entered[m5][0] &&
                         visits[m5][1] <= 1.1 * visits[m5][0];
         printf("long instances, %s margin, %s: a random ray visits %.1f to %.1f nodes "
                "and enters %.2f to %.2f instances; %u hits, %u of the long one, "
                "%u and %u lost%s\n",
                m5 ? "M5" : "GEN1", scenes[s].name, visits[m5][0] / (RAYS / 2.0),
                visits[m5][1] / (RAYS / 2.0), entered[m5][0] / (RAYS / 2.0),
                entered[m5][1] / (RAYS / 2.0), hits, long_hits, lost[m5][0], lost[m5][1],
                ok ? "" : ": FAILED");
         failures += !ok;
         if (ordinary)
            assert(visits[m5][0] == visits[m5][1] && entered[m5][0] == entered[m5][1]);
      }
      free(image[0]);
      free(image[1]);
      free_tree(&t);
   }
   fflush(stdout);
   assert(!failures);
   free(boxes);
   vkDestroyPipeline(ctx->device, sort, NULL);
   vkDestroyPipeline(ctx->device, hploc, NULL);
}

/* A node that reaches far out has a base far from its other children. When a
 * bound of theirs is on the node's grid, rounding the base relative to the ray
 * moves the bound across the ray, so top-level nodes take the next step. */
static void
check_far_nodes(struct context *ctx)
{
   static const float children[2][3][6] = {
      /* The base is -2^27, and 64 steps of 2^21 end at zero. The slack of the
       * first box, 48, fits before the base. */
      {{-0x1p27 + 64, 0, 0, 0x1p26, 1000, 1000}, {-10, 10, 0, 0, 20, 1000},
       {0, 30, 0, 10, 40, 1000}},
      /* All bounds are on the grid, close to the origin. */
      {{-512, 0, 0, 256, 1000, 1000}, {-8, 10, 0, 0, 20, 1000}, {0, 30, 0, 8, 40, 1000}},
   };
   static const struct {
      const char *name;
      bool gen1, instances;
   } encoders[] = {
      {"M5", false, false}, {"M5, top level", false, true},
      {"GEN1", true, false}, {"GEN1, instances", true, true},
   };
   enum { CHILDREN = 3 };
   for (unsigned far = 0; far < 2; ++far) {
      const float (*boxes)[6] = children[!far];
      uint64_t words[ARRAY_SIZE(encoders)][8];
      for (unsigned e = 0; e < ARRAY_SIZE(encoders); ++e) {
         ctx->used = 0;
         uint64_t ir_gpu, job_gpu, node_gpu, status_gpu, state_gpu;
         struct vk_ir_instance_node *ir =
            alloc_arena(ctx, CHILDREN * sizeof(*ir), 64, &ir_gpu);
         struct hk_agx3_leaf_job *job = alloc_arena(ctx, sizeof(*job), 64, &job_gpu);
         uint64_t *node = alloc_arena(ctx, 1024, 1024, &node_gpu);
         uint32_t *status = alloc_arena(ctx, 4, 64, &status_gpu);
         struct hk_agx3_plan_state *state =
            alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &state_gpu);
         *state = (struct hk_agx3_plan_state){.job_count = 1};
         memset(ir, 0, CHILDREN * sizeof(*ir));
         memset(node, 0xee, 1024);
         *status = NONE;
         *job = (struct hk_agx3_leaf_job){
            .intermediate_bvh = ir_gpu, .output_bvh = node_gpu,
            .child_slot = 3, .child_count = CHILDREN, .node_kind = HK_AGX3_NODE_INNER,
         };
         for (unsigned c = 0; c < CHILDREN; ++c) {
            memcpy(&ir[c].base.aabb, boxes[c], sizeof(boxes[c]));
            job->triangle_offsets[c] = c * sizeof(*ir);
         }
         const struct hk_agx3_leaf_args args = {
            .jobs = job_gpu, .status = status_gpu, .job_count = 1, .counts = state_gpu,
            .flags = !encoders[e].gen1 && encoders[e].instances
                        ? HK_M5_LEAF_FLAG_TOP_LEVEL : 0,
         };
         dispatch(ctx,
                  !encoders[e].gen1        ? ctx->node
                  : encoders[e].instances ? ctx->gen1_node_instances
                                          : ctx->gen1_node,
                  &args, sizeof(args), 1);
         assert(*status == HK_AGX3_LEAF_SUCCESS);
         memcpy(words[e], node, sizeof(words[e]));
      }
      for (unsigned e = 0; e < ARRAY_SIZE(encoders); ++e) {
         if (!far) {
            /* No change close to the origin. */
            assert(!memcmp(words[e], words[e & ~1u], sizeof(words[e])));
            continue;
         }
         uint32_t kind, count, child_slot, lost = 0, hits = 0;
         float base[3], step[3];
         decode_node_header(words[e], &kind, &count, &child_slot, base, step);
         assert(kind == HK_AGX3_NODE_INNER && count == CHILDREN);
         assert(base[0] == -0x1p27f && step[0] == 0x1p21f);
         for (unsigned c = 0; c < CHILDREN; ++c) {
            float lo[3], hi[3];
            decode_child_bounds(words[e][c], base, step, lo, hi);
            const float next = encoders[e].instances ? step[0] : 0;
            if (c == 1)
               assert(hi[0] == next);
            else if (c == 2)
               assert(lo[0] == -next);
            for (unsigned a = 0; a < 3; ++a)
               assert(lo[a] <= boxes[c][a] && hi[a] >= boxes[c][a + 3]);
         }
         /* Rays that start within a rounding error of the bound. */
         for (uint32_t r = 0; r < 4000; ++r) {
            const unsigned c = 1 + r % 2;
            const float side = c == 1 ? -1 : 1;
            const float o[3] = {side * 8 * (hash(r * 4) * 0x1p-32f), 0,
                                300 + 400 * (hash(r * 4 + 1) * 0x1p-32f)};
            const float d[3] = {0.4f * (hash(r * 4 + 2) * 0x1p-32f) - 0.2f, 1,
                                0.4f * (hash(r * 4 + 3) * 0x1p-32f) - 0.2f};
            const float inv_d[3] = {1.0f / d[0], 1.0f / d[1], 1.0f / d[2]};
            const float *box = boxes[c];
            float t;
            if (!d[0] || !d[2] || !ray_shell_hit(o, inv_d, box, &t))
               continue;
            const float root[6] = {-0x1p27, 0, 0, 0x1p26, 1000, 1000};
            const float margin =
               ray_margin(!encoders[e].gen1, o, 1, root, root + 3, AGX3_AS_NEAR);
            ++hits;
            lost += !ray_grid_hit(o, inv_d, 1, margin, base, step, words[e][c],
                                  INFINITY, &t);
         }
         printf("far node, %s: %u of %u hits lost\n", encoders[e].name, lost, hits);
         fflush(stdout);
         assert(hits > 1000 && (encoders[e].instances ? lost == 0 : lost > 0));
      }
   }

   /* One-sided far-negative instance, symmetric far-positive, and high-exponent
    * FLT_MAX boundary cases. When a far base puts the last grid line on or
    * within AGX3_AS_STEP_SLACK of a child's upper bound, top-level nodes must
    * take the next exponent so clamping to `last` does not drop the slack. */
   static const struct {
      const char *name;
      float boxes[2][6];
      float expect_base_x;
      float base_step_x;
      bool expect_bump;
      unsigned near_child; /* child index to test rays against, or UINT32_MAX */
      bool check_exact_ray;
      bool plain_misses_ray;
      float ray_o[3], ray_d[3];
      bool sweep_rays;
      bool plain_loses_sweep;
   } edge_cases[] = {
      {
         /* Exact counterexample: base = -127 * 2^20 = -133169152, step = 2^20,
          * last = 0 sits right on near_hi.x = 0. */
         .name = "one-sided last=0",
         .boxes = {{-133000000.0f, 0.0f, 0.0f, -1000.0f, 10.0f, 10.0f},
                   {-10.0f, 10.0f, 0.0f, 0.0f, 20.0f, 10.0f}},
         .expect_base_x = -133169152.0f,
         .base_step_x = 0x1p20f,
         .expect_bump = true,
         .near_child = 1,
         .check_exact_ray = true,
         .plain_misses_ray = true,
         .ray_o = {-3.0f, 0.0f, 5.0f},
         .ray_d = {0.2f, 1.0f, 0.0f},
         .sweep_rays = true,
         .plain_loses_sweep = true,
      },
      {
         /* Strictly below last=0, within unit * AGX3_AS_STEP_SLACK (64.0). */
         .name = "one-sided within slack",
         .boxes = {{-133000000.0f, 0.0f, 0.0f, -1000.0f, 10.0f, 10.0f},
                   {-10.0f, 10.0f, 0.0f, -1.0f, 20.0f, 10.0f}},
         .expect_base_x = -133169152.0f,
         .base_step_x = 0x1p20f,
         .expect_bump = true,
         .near_child = 1,
         .check_exact_ray = true,
         .plain_misses_ray = true,
         .ray_o = {-4.0f, 0.0f, 5.0f},
         .ray_d = {0.2f, 1.0f, 0.0f},
         .sweep_rays = true,
         .plain_loses_sweep = true,
      },
      {
         /* Exact boundary: near_hi.x + 64 == 0 == last; full slack fits on
          * line 127 without bumping the exponent. */
         .name = "one-sided exact boundary (-64)",
         .boxes = {{-133000000.0f, 0.0f, 0.0f, -1000.0f, 10.0f, 10.0f},
                   {-100.0f, 10.0f, 0.0f, -64.0f, 20.0f, 10.0f}},
         .expect_base_x = -133169152.0f,
         .base_step_x = 0x1p20f,
         .expect_bump = false,
         .near_child = 1,
         .check_exact_ray = true,
         .plain_misses_ray = false,
         .ray_o = {-67.0f, 0.0f, 5.0f},
         .ray_d = {0.2f, 1.0f, 0.0f},
         .sweep_rays = true,
         .plain_loses_sweep = false,
      },
      {
         /* Symmetric one-sided far-positive with near box at origin: base = 0
          * (<= AGX3_AS_BOX_NEAR), so base - o is exact and no bump is needed. */
         .name = "one-sided far-positive near origin",
         .boxes = {{0.0f, 10.0f, 0.0f, 10.0f, 20.0f, 10.0f},
                   {1000.0f, 0.0f, 0.0f, 133000000.0f, 10.0f, 10.0f}},
         .expect_base_x = 0.0f,
         .base_step_x = 0x1p20f,
         .expect_bump = false,
         .near_child = 0,
         .check_exact_ray = false,
         .sweep_rays = true,
         .plain_loses_sweep = false,
      },
      {
         /* Far-positive base > AGX3_AS_BOX_NEAR (65280) with widened node_hi
          * landing on last = 65280 + 127 * 2^20 = 133234432. */
         .name = "far-positive base > near at last",
         .boxes = {{65281.0f, 0.0f, 0.0f, 65546.0f, 10.0f, 10.0f},
                   {100000.0f, 0.0f, 0.0f, 133234384.0f, 10.0f, 10.0f}},
         .expect_base_x = 65280.0f,
         .base_step_x = 0x1p20f,
         .expect_bump = true,
         .near_child = UINT32_MAX,
      },
      {
         /* High-exponent one-sided far-negative: base = -127 * 2^121, e = 248,
          * last = 0. Top-level bumps e = 248 -> 249 cleanly without overflow. */
         .name = "far-negative e=248->249",
         .boxes = {{-3.37e38f, 0.0f, 0.0f, -1e24f, 10.0f, 10.0f},
                   {-10.0f, 10.0f, 0.0f, 0.0f, 20.0f, 10.0f}},
         .expect_base_x = -0x1.fcp127f,
         .base_step_x = 0x1p121f,
         .expect_bump = true,
         .near_child = 1,
         .check_exact_ray = true,
         .plain_misses_ray = true,
         .ray_o = {-3.0f, 0.0f, 5.0f},
         .ray_d = {0.2f, 1.0f, 0.0f},
      },
      {
         /* Near-FLT_MAX finite last at e = 248: base = 0x7bff0000,
          * last = 0x7f7ffe00 < FLT_MAX. Top-level bumps e = 248 -> 249. */
         .name = "far-positive near-FLT_MAX e=248->249",
         .boxes = {{0x1.fep120f, 0.0f, 0.0f, 0x1p121f, 10.0f, 10.0f},
                   {0x1.ep127f, 0.0f, 0.0f, 0x1.fffcp127f, 10.0f, 10.0f}},
         .expect_base_x = 0x1.fep120f,
         .base_step_x = 0x1p121f,
         .expect_bump = true,
         .near_child = UINT32_MAX,
      },
      {
         /* FLT_MAX upper bound: fit_root already selects e = 249 (last = +inf,
          * hi + slack = +inf). Must stay at e = 249 with no overflow. */
         .name = "far-positive FLT_MAX e=249",
         .boxes = {{0x1.fep120f, 0.0f, 0.0f, 0x1p121f, 10.0f, 10.0f},
                   {0x1.ep127f, 0.0f, 0.0f, FLT_MAX, 10.0f, 10.0f}},
         .expect_base_x = 0x1.fep120f,
         .base_step_x = 0x1p122f,
         .expect_bump = false,
         .near_child = UINT32_MAX,
      },
      {
         /* Most negative valid bf16 base (-0x1.fep127f): fit_root selects
          * e = 249 (last = +inf). Must stay at e = 249 and hit cleanly. */
         .name = "far-negative most-negative base e=249",
         .boxes = {{-0x1.fep127f, 0.0f, 0.0f, -1e24f, 10.0f, 10.0f},
                   {-10.0f, 10.0f, 0.0f, 0.0f, 20.0f, 10.0f}},
         .expect_base_x = -0x1.fep127f,
         .base_step_x = 0x1p122f,
         .expect_bump = false,
         .near_child = 1,
         .check_exact_ray = true,
         .plain_misses_ray = false,
         .ray_o = {-3.0f, 0.0f, 5.0f},
         .ray_d = {0.2f, 1.0f, 0.0f},
      },
   };

   for (unsigned s = 0; s < ARRAY_SIZE(edge_cases); ++s) {
      float root[6];
      for (unsigned a = 0; a < 3; ++a) {
         root[a] = fminf(edge_cases[s].boxes[0][a], edge_cases[s].boxes[1][a]);
         root[a + 3] = fmaxf(edge_cases[s].boxes[0][a + 3], edge_cases[s].boxes[1][a + 3]);
      }
      for (unsigned e = 0; e < ARRAY_SIZE(encoders); ++e) {
         ctx->used = 0;
         uint64_t ir_gpu, job_gpu, node_gpu, status_gpu, state_gpu;
         struct vk_ir_instance_node *ir =
            alloc_arena(ctx, 2 * sizeof(*ir), 64, &ir_gpu);
         struct hk_agx3_leaf_job *job = alloc_arena(ctx, sizeof(*job), 64, &job_gpu);
         uint64_t *node = alloc_arena(ctx, 1024, 1024, &node_gpu);
         uint32_t *status = alloc_arena(ctx, 4, 64, &status_gpu);
         struct hk_agx3_plan_state *state =
            alloc_arena(ctx, HK_AGX3_M5_PLAN_TAIL_B, 64, &state_gpu);
         *state = (struct hk_agx3_plan_state){.job_count = 1};
         memset(ir, 0, 2 * sizeof(*ir));
         memset(node, 0xee, 1024);
         *status = NONE;
         *job = (struct hk_agx3_leaf_job){
            .intermediate_bvh = ir_gpu, .output_bvh = node_gpu,
            .child_slot = 3, .child_count = 2, .node_kind = HK_AGX3_NODE_INNER,
         };
         for (unsigned c = 0; c < 2; ++c) {
            memcpy(&ir[c].base.aabb, edge_cases[s].boxes[c], sizeof(edge_cases[s].boxes[c]));
            job->triangle_offsets[c] = c * sizeof(*ir);
         }
         const struct hk_agx3_leaf_args args = {
            .jobs = job_gpu, .status = status_gpu, .job_count = 1, .counts = state_gpu,
            .flags = !encoders[e].gen1 && encoders[e].instances
                        ? HK_M5_LEAF_FLAG_TOP_LEVEL : 0,
         };
         dispatch(ctx,
                  !encoders[e].gen1        ? ctx->node
                  : encoders[e].instances ? ctx->gen1_node_instances
                                          : ctx->gen1_node,
                  &args, sizeof(args), 1);
         assert(*status == HK_AGX3_LEAF_SUCCESS);

         uint32_t kind, count, child_slot;
         float base[3], step[3];
         decode_node_header(node, &kind, &count, &child_slot, base, step);
         assert(kind == HK_AGX3_NODE_INNER && count == 2);
         assert(base[0] == edge_cases[s].expect_base_x);
         assert(isfinite(step[0]));
         for (unsigned c = 0; c < 2; ++c) {
            float lo[3], hi[3];
            decode_child_bounds(node[c], base, step, lo, hi);
            for (unsigned a = 0; a < 3; ++a)
               assert(lo[a] <= edge_cases[s].boxes[c][a] &&
                      hi[a] >= edge_cases[s].boxes[c][a + 3]);
         }

         if (edge_cases[s].check_exact_ray) {
            const unsigned c = edge_cases[s].near_child;
            const float inv_d0[3] = {
               1.0f / edge_cases[s].ray_d[0],
               1.0f / edge_cases[s].ray_d[1],
               1.0f / edge_cases[s].ray_d[2],
            };
            float t = 0.0f;
            assert(ray_shell_hit(edge_cases[s].ray_o, inv_d0, edge_cases[s].boxes[c], &t));
            const float margin0 =
               ray_margin(!encoders[e].gen1, edge_cases[s].ray_o, 1, root, root + 3, AGX3_AS_NEAR);
            const bool hit0 = ray_grid_hit(edge_cases[s].ray_o, inv_d0, 1, margin0,
                                           base, step, node[c], INFINITY, &t);
            const bool want_hit = encoders[e].instances || !edge_cases[s].plain_misses_ray;
            assert(hit0 == want_hit);
         }

         const float want_step =
            edge_cases[s].expect_bump && encoders[e].instances
               ? edge_cases[s].base_step_x * 2.0f
               : edge_cases[s].base_step_x;
         assert(step[0] == want_step);

         if (edge_cases[s].sweep_rays) {
            const unsigned c = edge_cases[s].near_child;
            const float *box = edge_cases[s].boxes[c];
            uint32_t lost = 0, hits = 0;
            for (uint32_t r = 0; r < 4000; ++r) {
               const float o[3] = {
                  box[3] - 8.0f * (hash(r * 4) * 0x1p-32f), 0.0f,
                  1.0f + 8.0f * (hash(r * 4 + 1) * 0x1p-32f),
               };
               const float d[3] = {
                  0.4f * (hash(r * 4 + 2) * 0x1p-32f) - 0.2f, 1.0f,
                  0.4f * (hash(r * 4 + 3) * 0x1p-32f) - 0.2f,
               };
               const float inv_d[3] = {1.0f / d[0], 1.0f / d[1], 1.0f / d[2]};
               float t;
               if (!d[0] || !d[2] || !ray_shell_hit(o, inv_d, box, &t))
                  continue;
               const float margin =
                  ray_margin(!encoders[e].gen1, o, 1, root, root + 3, AGX3_AS_NEAR);
               ++hits;
               lost += !ray_grid_hit(o, inv_d, 1, margin, base, step, node[c],
                                     INFINITY, &t);
            }
            printf("far node (%s), %s: %u of %u hits lost\n",
                   edge_cases[s].name, encoders[e].name, lost, hits);
            fflush(stdout);
            const bool expect_lost = !encoders[e].instances && edge_cases[s].plain_loses_sweep;
            assert(hits > 500 && (expect_lost ? lost > 0 : lost == 0));
         }
      }
   }
}

int
main(int argc, char **argv)
{
   /* The common Morton shader can also run on a native Vulkan device. */
   const bool morton_only = argc == 2 && !strcmp(argv[1], "--morton-only");
   if (argc != 1 && !morton_only)
      return 1;
   struct context ctx = {.morton_only = morton_only};
   if (!init(&ctx)) {
      printf("Skipping AGX3C build test: no matching Vulkan device with the "
             "required features\n");
      return 77;
   }

   if (morton_only) {
      if (ctx.can_sort) {
         check_packed_merge(&ctx);
         check_morton_sort(&ctx);
      }
      fini(&ctx);
      return ctx.can_sort ? 0 : 77;
   }

   const VkGeometryTypeKHR types[] = {TRIANGLES, AABBS, INSTANCES};
   const uint32_t sizes[] = {1, 2, 8, 9, 10, 33, 100, 384, 385, 700};
   for (unsigned g = 0; g < 3; ++g)
      for (unsigned s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s)
         for (enum shape shape = BALANCED; shape <= SKEWED; ++shape) {
            check_tree(&ctx, types[g], shape, OPAQUE, sizes[s], sizes[s]);
            /* Inactive leaves, down to a single active one. */
            check_tree(&ctx, types[g], shape, OPAQUE, sizes[s], (sizes[s] + 2) / 3);
            for (enum opacity o = UNHINTED; types[g] == TRIANGLES && o <= HINT_WINS; ++o)
               check_tree(&ctx, types[g], shape, o, sizes[s], sizes[s]);
         }

   /* Large BLAS & TLAS coverage: specifically verifying TLAS builds > 4096
    * instances (10k-36k) without PREFER_FAST_BUILD stay on optimal SAH DP
    * collapse with instance-cluster splitting. */
   check_tree(&ctx, TRIANGLES, RANDOM, MIXED, 20000, 20000);
   check_tree(&ctx, TRIANGLES, BALANCED, OPAQUE, 5000, 4500);
   check_tree(&ctx, AABBS, RANDOM, OPAQUE, 5000, 4800);
   check_tree(&ctx, INSTANCES, RANDOM, OPAQUE, 2000, 2000);
   check_tree(&ctx, INSTANCES, BALANCED, OPAQUE, 4097, 4097);
   check_tree(&ctx, INSTANCES, RANDOM, OPAQUE, 10000, 9500);
   check_tree(&ctx, INSTANCES, RANDOM, OPAQUE, 20000, 19000);
   check_tree(&ctx, INSTANCES, RANDOM, OPAQUE, 36000, 36000);

   /* Batched multi-phase M5 planning (unpaired, pure FAST_BUILD, and paired). */
   check_batched_plans(&ctx);

   /* Degenerate bounds (zero-area points and INF/NaN) across fused and
    * multi-phase builds, triangles (paired/unpaired) and instances. */
   const uint32_t degen_sizes[] = {300, 1500};
   for (unsigned i = 0; i < ARRAY_SIZE(degen_sizes); ++i) {
      for (enum shape shape = BALANCED; shape <= SKEWED; ++shape) {
         check_tree_ex(&ctx, TRIANGLES, shape, BOUNDS_POINT, OPAQUE,
                       degen_sizes[i], degen_sizes[i]);
         check_tree_ex(&ctx, INSTANCES, shape, BOUNDS_POINT, OPAQUE,
                       degen_sizes[i], degen_sizes[i]);
         check_tree_ex(&ctx, TRIANGLES, shape, BOUNDS_UNDEFINED, OPAQUE,
                       degen_sizes[i], degen_sizes[i]);
         check_tree_ex(&ctx, INSTANCES, shape, BOUNDS_UNDEFINED, OPAQUE,
                       degen_sizes[i], degen_sizes[i]);
      }
   }

   /* Malformed tree rejection across all planner variants and both BLAS & TLAS. */
   check_failures(&ctx, TRIANGLES, PLAN_PAIRS, 0);
   check_failures(&ctx, TRIANGLES, PLAN_FUSED_PAIRS, 0);
   const uint32_t fail_flags[] = {0, UPDATE, FAST_BUILD, UPDATE | FAST_BUILD};
   for (unsigned g = 0; g < 2; ++g) {
      const VkGeometryTypeKHR type = g ? INSTANCES : TRIANGLES;
      for (unsigned f = 0; f < ARRAY_SIZE(fail_flags); ++f) {
         check_failures(&ctx, type, PLAN, fail_flags[f]);
         check_failures(&ctx, type, fused_planner(fail_flags[f]), fail_flags[f]);
      }
   }

   const struct vk_aabb box = {{-1, 2, 3}, {1, 4, 5}}; /* area sum 12 */
   check_envelope(&ctx, TRIANGLES, 0, box, 0x3daaaaab);
   check_envelope(&ctx, TRIANGLES, 9, box, 0x3daaaaab);
   check_envelope(&ctx, AABBS, 9, box, 0x3daaaaab);
   check_envelope(&ctx, INSTANCES, 9, box, 0x3daaaaab);
   check_envelope_range(&ctx, TRIANGLES);
   check_envelope_range(&ctx, INSTANCES);
   if (ctx.can_encode) {
      check_root_bounds(&ctx);
      /* Plans by area against binary collapse. */
      check_end_to_end_native(&ctx, "TLAS 2k", INSTANCES, PLAN, 0,
                              PLAN, FAST_BUILD, 2000);
      check_end_to_end_native(&ctx, "TLAS 2k, updates", INSTANCES, PLAN,
                              UPDATE, PLAN, UPDATE | FAST_BUILD, 2000);
      check_end_to_end_native(&ctx, "TLAS 384", INSTANCES, PLAN_FUSED_AREA, 0,
                              PLAN_FUSED, FAST_BUILD, 384);
      check_end_to_end_native(&ctx, "TLAS 384, updates", INSTANCES,
                              PLAN_FUSED_AREA, UPDATE, PLAN_FUSED,
                              UPDATE | FAST_BUILD, 384);
      check_end_to_end_native(&ctx, "BLAS 1k tris", TRIANGLES, PLAN, 0,
                              PLAN, FAST_BUILD, 1024);
      check_end_to_end_native(&ctx, "BLAS 1k tris, updates", TRIANGLES, PLAN,
                              UPDATE, PLAN, UPDATE | FAST_BUILD, 1024);
      check_end_to_end_native(&ctx, "BLAS 384 tris, updates", TRIANGLES,
                              PLAN_FUSED_AREA, UPDATE, PLAN_FUSED, UPDATE, 384);
      check_end_to_end_native(&ctx, "BLAS 1k pairs", TRIANGLES, PLAN_PAIRS, 0,
                              PLAN, FAST_BUILD, 1024);
      check_end_to_end_native(&ctx, "BLAS 512 AABBs", AABBS, PLAN, 0,
                              PLAN, FAST_BUILD, 512);
      check_end_to_end_native(&ctx, "BLAS 512 AABBs, updates", AABBS, PLAN,
                              UPDATE, PLAN, UPDATE | FAST_BUILD, 512);
      /* Pairs against single triangles, both by area. */
      check_end_to_end_native(&ctx, "BLAS 384 pairs", TRIANGLES,
                              PLAN_FUSED_PAIRS, 0, PLAN_FUSED_AREA, 0, 384);
      for (enum leaf_pass pass = 0; pass < LEAF_PASS_COUNT; ++pass)
         check_instance_bounds(&ctx, pass);
      check_fused_morton(&ctx, leaf_morton_spv, sizeof(leaf_morton_spv));
      check_fused_morton(&ctx, gen1_leaf_morton_spv, sizeof(gen1_leaf_morton_spv));
   } else {
      printf("Skipping node encoding: no subgroup of eight lanes with "
             "clustered and shuffle operations\n");
   }
   if (ctx.can_sort) {
      check_packed_merge(&ctx);
      check_morton_sort(&ctx);
      check_long_leaves(&ctx);
   } else {
      printf("Skipping Morton sorting: no workgroups of 512 threads that "
             "alias 24 KiB of shared memory\n");
   }

   if (ctx.can_encode)
      check_far_nodes(&ctx);
   if (ctx.can_build) {
      check_build_quality(&ctx);
      if (ctx.can_encode)
         check_long_instances(&ctx);
      check_triangle_presplit_bvh(&ctx);
   } else {
      printf("Skipping the common builder: no subgroup of eight lanes with "
             "vote and shuffle operations\n");
   }

   printf("hk_agx3c_build: all plans and images match the model\n");
   fini(&ctx);
   return 0;
}
