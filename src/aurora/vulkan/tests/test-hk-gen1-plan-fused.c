/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Execute the production GEN1 fused and unfused planner SPIR-V shaders on a
 * Vulkan CPU device (Lavapipe) and verify graph-isomorphic output across
 * single- and multi-chunk small builds, triangle pairing, mixed opacity,
 * updatable plans, TLAS pointer-table clearing, and error paths. The
 * multi-phase planner also runs, alone and batched, over larger and
 * irregular trees against a reference planner on the CPU, and plans by surface
 * area against the cost of the best plan. The production refit shaders then
 * retain the jobs of updatable plans and run an update from them. The envelope
 * of a build and of the refit that follows it are compared over bounds of every
 * size.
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
#include "libagx/gen1_as.h"
#include "libagx/gen1_as_metadata.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"
#include "util/macros.h"
#include "util/u_math.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t plan_spv[] = {
#include "bvh/hk_agx3_gen1_plan.spv.h"
};
static const uint32_t plan_pairs_spv[] = {
#include "bvh/hk_agx3_gen1_plan_pairs.spv.h"
};
static const uint32_t plan_batched_spv[] = {
#include "bvh/hk_agx3_gen1_plan_batched.spv.h"
};
static const uint32_t plan_pairs_batched_spv[] = {
#include "bvh/hk_agx3_gen1_plan_pairs_batched.spv.h"
};
static const uint32_t plan_fused_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused.spv.h"
};
static const uint32_t plan_fused_pairs_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused_pairs.spv.h"
};
static const uint32_t envelope_spv[] = {
#include "bvh/hk_agx3_gen1_envelope.spv.h"
};
static const uint32_t plan_fused_area_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused_area.spv.h"
};
static const uint32_t plan_fused_pairs_area_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused_pairs_area.spv.h"
};
static const uint32_t plan_collapse_spv[] = {
#include "bvh/hk_agx3_gen1_plan_collapse.spv.h"
};
static const uint32_t plan_collapse_batched_spv[] = {
#include "bvh/hk_agx3_gen1_plan_collapse_batched.spv.h"
};
static const uint32_t m5_plan_spv[] = {
#include "bvh/hk_agx3c_legacy_plan.spv.h"
};
static const uint32_t m5_plan_pairs_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_pairs.spv.h"
};
static const uint32_t m5_plan_collapse_spv[] = {
#include "bvh/hk_agx3c_legacy_plan_collapse.spv.h"
};
static const uint32_t refit_spv[] = {
#include "bvh/hk_agx3_refit.spv.h"
};
static const uint32_t refit_propagate_spv[] = {
#include "bvh/hk_agx3_refit_propagate.spv.h"
};
static const uint32_t refit_inner_spv[] = {
#include "bvh/hk_agx3_refit_inner.spv.h"
};
static const uint32_t refit_top_spv[] = {
#include "bvh/hk_agx3_refit_top.spv.h"
};
static const uint32_t leaf_rf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_records_first.spv.h"
};
static const uint32_t leaf_pairs_rf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_pairs_records_first.spv.h"
};
static const uint32_t leaf_bf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf.spv.h"
};

/* The largest push constants of these. */
#define PUSH_BYTES                                                             \
   MAX2(MAX4(sizeof(struct hk_agx3_plan_args),                                 \
             sizeof(struct hk_agx3_envelope_args),                             \
             sizeof(struct hk_agx3_refit_args),                                \
             sizeof(struct hk_agx3_refit_top_args)),                           \
        sizeof(struct hk_agx3_leaf_args))

enum { ARENA_BYTES = 64 * 1024 * 1024 };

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
   VkPipeline plan, plan_pairs, plan_fused, plan_fused_pairs;
   VkPipeline plan_batched, plan_pairs_batched;
   VkPipeline plan_fused_area, plan_fused_pairs_area;
   VkPipeline plan_collapse, plan_collapse_batched;
   VkPipeline m5_plan, m5_plan_pairs, m5_plan_collapse;
   VkPipeline envelope;
   VkPipeline refit, refit_propagate, refit_inner, refit_top;
   VkPipeline leaf_rf, leaf_pairs_rf, leaf_bf;
   uint32_t subgroup_size;
   uint8_t *map;
   uint64_t address;
   size_t used;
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
make_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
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
      },
      .layout = ctx->layout,
   };
   VkPipeline pipe;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                  &pipe));
   vkDestroyShaderModule(ctx->device, mod, NULL);
   return pipe;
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
      VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_CLUSTERED_BIT;

   for (uint32_t i = 0; i < count && !ctx->physical; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &subgroup,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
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
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          props.properties.limits.maxPushConstantsSize < PUSH_BYTES ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          !features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderInt8 || !f12.bufferDeviceAddress || !f12.scalarBlockLayout ||
          !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope ||
          !f12.vulkanMemoryModelAvailabilityVisibilityChains)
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
            ctx->subgroup_size = subgroup.subgroupSize;
            printf("Executing GEN1 planner SPIR-V on %s (subgroupSize=%u)\n",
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
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
      .vulkanMemoryModel = VK_TRUE,
      .vulkanMemoryModelDeviceScope = VK_TRUE,
      .vulkanMemoryModelAvailabilityVisibilityChains = VK_TRUE,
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
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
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
      .size = PUSH_BYTES,
   };
   const VkPipelineLayoutCreateInfo linfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pc,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &linfo, NULL, &ctx->layout));
   ctx->plan = make_pipeline(ctx, plan_spv, sizeof(plan_spv));
   ctx->plan_pairs = make_pipeline(ctx, plan_pairs_spv, sizeof(plan_pairs_spv));
   ctx->plan_fused = make_pipeline(ctx, plan_fused_spv, sizeof(plan_fused_spv));
   ctx->plan_fused_pairs =
      make_pipeline(ctx, plan_fused_pairs_spv, sizeof(plan_fused_pairs_spv));
   ctx->plan_fused_area =
      make_pipeline(ctx, plan_fused_area_spv, sizeof(plan_fused_area_spv));
   ctx->plan_fused_pairs_area = make_pipeline(
      ctx, plan_fused_pairs_area_spv, sizeof(plan_fused_pairs_area_spv));
   ctx->plan_collapse =
      make_pipeline(ctx, plan_collapse_spv, sizeof(plan_collapse_spv));
   ctx->plan_collapse_batched = make_pipeline(
      ctx, plan_collapse_batched_spv, sizeof(plan_collapse_batched_spv));
   ctx->m5_plan = make_pipeline(ctx, m5_plan_spv, sizeof(m5_plan_spv));
   ctx->m5_plan_pairs =
      make_pipeline(ctx, m5_plan_pairs_spv, sizeof(m5_plan_pairs_spv));
   ctx->m5_plan_collapse =
      make_pipeline(ctx, m5_plan_collapse_spv, sizeof(m5_plan_collapse_spv));
   ctx->plan_batched =
      make_pipeline(ctx, plan_batched_spv, sizeof(plan_batched_spv));
   ctx->plan_pairs_batched =
      make_pipeline(ctx, plan_pairs_batched_spv, sizeof(plan_pairs_batched_spv));
   ctx->envelope = make_pipeline(ctx, envelope_spv, sizeof(envelope_spv));
   ctx->refit = make_pipeline(ctx, refit_spv, sizeof(refit_spv));
   ctx->refit_propagate =
      make_pipeline(ctx, refit_propagate_spv, sizeof(refit_propagate_spv));
   ctx->refit_inner = make_pipeline(ctx, refit_inner_spv, sizeof(refit_inner_spv));
   ctx->refit_top = make_pipeline(ctx, refit_top_spv, sizeof(refit_top_spv));
   ctx->leaf_rf = make_pipeline(ctx, leaf_rf_spv, sizeof(leaf_rf_spv));
   ctx->leaf_pairs_rf =
      make_pipeline(ctx, leaf_pairs_rf_spv, sizeof(leaf_pairs_rf_spv));
   ctx->leaf_bf = make_pipeline(ctx, leaf_bf_spv, sizeof(leaf_bf_spv));
   return true;
}

static void
fini(struct context *ctx)
{
   vkDestroyPipeline(ctx->device, ctx->plan, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_pairs, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_fused, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_fused_pairs, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_fused_area, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_fused_pairs_area, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_collapse, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_collapse_batched, NULL);
   vkDestroyPipeline(ctx->device, ctx->m5_plan, NULL);
   vkDestroyPipeline(ctx->device, ctx->m5_plan_pairs, NULL);
   vkDestroyPipeline(ctx->device, ctx->m5_plan_collapse, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_batched, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_pairs_batched, NULL);
   vkDestroyPipeline(ctx->device, ctx->envelope, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit_propagate, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit_inner, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit_top, NULL);
   vkDestroyPipeline(ctx->device, ctx->leaf_rf, NULL);
   vkDestroyPipeline(ctx->device, ctx->leaf_pairs_rf, NULL);
   vkDestroyPipeline(ctx->device, ctx->leaf_bf, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

static uint32_t
pack_ir_id(uint32_t offset, uint32_t type)
{
   return offset | type;
}

static void
include_bounds(struct vk_aabb *box, const struct vk_aabb *other)
{
   box->min.x = MIN2(box->min.x, other->min.x);
   box->min.y = MIN2(box->min.y, other->min.y);
   box->min.z = MIN2(box->min.z, other->min.z);
   box->max.x = MAX2(box->max.x, other->max.x);
   box->max.y = MAX2(box->max.y, other->max.y);
   box->max.z = MAX2(box->max.z, other->max.z);
}

/* Bound a node by its two children. All IR nodes start with their bounds. */
static void
join_bounds(uint8_t *ir_base, struct vk_ir_box_node *box)
{
   const struct vk_ir_node *c[2];
   for (unsigned i = 0; i < 2; ++i)
      c[i] = (const struct vk_ir_node *)(ir_base + (box->children[i] & ~3u));
   box->base.aabb = c[0]->aabb;
   include_bounds(&box->base.aabb, &c[1]->aabb);
}

/* Build a complete binary IR tree over `leaf_count` leaves in bottom-up order
 * so the root is always at internal index `internal_count - 1`. */
static uint32_t
build_binary_ir(uint8_t *ir_base, uint32_t leaf_count, uint32_t geom_type,
                bool mixed_opacity, bool shared_edge_pairs,
                uint32_t *out_root_offset)
{
   const uint32_t leaf_stride =
      geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR
         ? sizeof(struct vk_ir_instance_node)
         : sizeof(struct vk_ir_triangle_node);
   const uint32_t leaf_type =
      geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR ? vk_ir_node_instance
                                                  : vk_ir_node_triangle;
   const uint32_t root_off = leaf_count * leaf_stride;
   *out_root_offset = root_off;

   for (uint32_t i = 0; i < leaf_count; ++i) {
      if (geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
         struct vk_ir_instance_node *inst =
            (struct vk_ir_instance_node *)(ir_base + i * leaf_stride);
         memset(inst, 0, sizeof(*inst));
         inst->base.aabb.min.x = (float)i;
         inst->base.aabb.max.x = (float)(i + 1);
         inst->base.aabb.max.y = (float)(1 + i % 5);
         inst->base.aabb.max.z = 1.0f;
         inst->instance_id = i;
      } else {
         struct vk_ir_triangle_node *tri =
            (struct vk_ir_triangle_node *)(ir_base + i * leaf_stride);
         memset(tri, 0, sizeof(*tri));
         const uint32_t quad = i / 2;
         const bool odd = (i & 1u) != 0;
         if (shared_edge_pairs) {
            /* Even/odd pairs share edge (v1, v2) = ((q+1,0,0), (q,1,0)). */
            tri->coords[0][0] = odd ? (float)(quad + 1) : (float)quad;
            tri->coords[0][1] = odd ? 1.0f : 0.0f;
            tri->coords[0][2] = 0.0f;
            tri->coords[1][0] = (float)(quad + 1);
            tri->coords[1][1] = 0.0f;
            tri->coords[1][2] = 0.0f;
            tri->coords[2][0] = (float)quad;
            tri->coords[2][1] = 1.0f;
            tri->coords[2][2] = 0.0f;
         } else {
            tri->coords[0][0] = (float)(i * 3);
            tri->coords[1][0] = (float)(i * 3 + 1);
            tri->coords[2][1] = 1.0f;
         }
         tri->base.aabb.min.x = tri->base.aabb.max.x = tri->coords[0][0];
         for (unsigned v = 0; v < 3; ++v) {
            tri->base.aabb.min.x = MIN2(tri->base.aabb.min.x, tri->coords[v][0]);
            tri->base.aabb.max.x = MAX2(tri->base.aabb.max.x, tri->coords[v][0]);
         }
         tri->base.aabb.max.y = 1.0f;
         tri->triangle_id = i;
         const bool opaque = !mixed_opacity || ((i % 3u) != 0);
         tri->geometry_id_and_flags = opaque ? VK_GEOMETRY_OPAQUE : 0u;
      }
   }

   if (leaf_count == 0)
      return 0;

   uint32_t cur[512], next[512];
   assert(leaf_count <= 512);
   for (uint32_t i = 0; i < leaf_count; ++i)
      cur[i] = pack_ir_id(i * leaf_stride, leaf_type);

   uint32_t cur_n = leaf_count;
   uint32_t box_n = 0;
   if (cur_n == 1) {
      struct vk_ir_box_node *box =
         (struct vk_ir_box_node *)(ir_base + root_off);
      memset(box, 0, sizeof(*box));
      box->children[0] = cur[0];
      box->children[1] = VK_BVH_INVALID_NODE;
      return 1;
   }

   while (cur_n > 1) {
      uint32_t next_n = 0;
      for (uint32_t i = 0; i < cur_n; i += 2) {
         if (i + 1 < cur_n) {
            const uint32_t off =
               root_off + box_n * sizeof(struct vk_ir_box_node);
            struct vk_ir_box_node *box =
               (struct vk_ir_box_node *)(ir_base + off);
            memset(box, 0, sizeof(*box));
            box->children[0] = cur[i];
            box->children[1] = cur[i + 1];
            join_bounds(ir_base, box);
            next[next_n++] = pack_ir_id(off, vk_ir_node_internal);
            box_n++;
         } else {
            next[next_n++] = cur[i];
         }
      }
      memcpy(cur, next, next_n * sizeof(uint32_t));
      cur_n = next_n;
   }
   return box_n;
}

struct plan_output {
   struct hk_agx3_plan_state *state;
   uint32_t *dispatch;
   struct hk_agx3_envelope_job *envelope;
   struct hk_agx3_plan_node *nodes;
   struct hk_agx3_leaf_job *jobs;
   uint8_t *output_bvh;
   uint64_t output_bvh_gpu;
   size_t output_bvh_bytes;
};

/* The phases of a multi-phase plan in order. */
static const uint32_t plan_phases[] = {0, 1, HK_AGX3_PLAN_COLLAPSE, 2, 3, 4};

/* Threads of a multi-phase plan's phase, as hk_agx3_plan_threads(). */
static uint32_t
phase_threads(const struct hk_agx3_plan_args *args, uint32_t phase)
{
   if (phase == 4)
      return args->geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR
                ? args->leaf_bound : 1;
   if (phase == HK_AGX3_PLAN_COLLAPSE &&
       !HK_AGX3B_PLAN_BY_AREA(args->build_flags, args->geometry_type))
      return 0;
   if (phase == 1 || phase == 2 || phase == HK_AGX3_PLAN_COLLAPSE)
      return args->node_bound > args->leaf_bound
                ? args->node_bound - args->leaf_bound : 1;
   return args->node_bound;
}

static void
begin_commands(struct context *ctx)
{
   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo binfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &binfo));
}

static void
submit_commands(struct context *ctx)
{
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo sinfo = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &sinfo, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

/* Record the first `count` phases of a multi-phase plan. */
static void
cmd_plan_phases(struct context *ctx, VkPipeline plan, VkPipeline collapse,
                const struct hk_agx3_plan_args *args, unsigned count)
{
   const VkMemoryBarrier bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   for (unsigned p = 0; p < count; ++p) {
      const uint32_t phase = plan_phases[p];
      if (!phase_threads(args, phase))
         continue;
      vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                        phase == HK_AGX3_PLAN_COLLAPSE ? collapse : plan);
      struct hk_agx3_plan_args push = *args;
      push.phase = phase;
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
      vkCmdDispatch(ctx->cmd, (phase_threads(args, phase) + 63u) / 64u, 1, 1);
      if (phase != 4) {
         vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar,
                              0, NULL, 0, NULL);
      }
   }
}

static void
run_plan(struct context *ctx, bool fused, bool pairs,
         const struct hk_agx3_plan_args *base_args)
{
   begin_commands(ctx);
   if (fused) {
      VkPipeline pipe =
         HK_AGX3B_PLAN_BY_AREA(base_args->build_flags, base_args->geometry_type)
            ? (pairs ? ctx->plan_fused_pairs_area : ctx->plan_fused_area)
            : (pairs ? ctx->plan_fused_pairs : ctx->plan_fused);
      vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      struct hk_agx3_plan_args push = *base_args;
      push.phase = 0;
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
   } else {
      cmd_plan_phases(ctx, pairs ? ctx->plan_pairs : ctx->plan,
                      ctx->plan_collapse, base_args, ARRAY_SIZE(plan_phases));
   }
   submit_commands(ctx);
}

static uint32_t
find_root_job(const struct hk_agx3_leaf_job *jobs, uint32_t count)
{
   uint32_t root = UINT32_MAX;
   for (uint32_t i = 0; i < count; ++i) {
      if (jobs[i].root_slot == 0) {
         assert(root == UINT32_MAX);
         root = i;
      }
   }
   assert(root != UINT32_MAX);
   return root;
}

static uint32_t
find_job_by_root_slot(const struct hk_agx3_leaf_job *jobs, uint32_t count,
                      uint32_t root_slot)
{
   for (uint32_t i = 0; i < count; ++i) {
      if (jobs[i].root_slot == root_slot)
         return i;
   }
   assert(!"missing child job for root_slot");
   return UINT32_MAX;
}

static uint32_t
job_slots(const struct hk_agx3_leaf_job *j)
{
   const uint32_t c = j->child_count;
   if (j->node_kind == HK_AGX3_NODE_INNER)
      return c;
   if (j->node_kind == HK_AGX3_NODE_INSTANCES)
      return 2u * c;
   if (j->node_kind == HK_AGX3_NODE_AABBS)
      return c;
   return c + (c + 3u) / 4u;
}

static void
verify_isomorphic(const struct hk_agx3_leaf_job *ref_jobs,
                  const struct hk_agx3_leaf_job *got_jobs, uint32_t job_count,
                  uint32_t ref_idx, uint32_t got_idx, bool *ref_seen,
                  bool *got_seen, uint32_t *ref_to_got, bool *slot_used,
                  uint32_t slot_bound)
{
   assert(!ref_seen[ref_idx] && !got_seen[got_idx]);
   ref_seen[ref_idx] = true;
   got_seen[got_idx] = true;
   ref_to_got[ref_idx] = got_idx;

   const struct hk_agx3_leaf_job *r = &ref_jobs[ref_idx];
   const struct hk_agx3_leaf_job *g = &got_jobs[got_idx];
   assert(r->node_kind == g->node_kind);
   assert(r->child_count == g->child_count);
   assert(g->child_count >= 1 && g->child_count <= 8);

   const uint32_t slots = job_slots(g);
   assert(g->child_slot >= 3u && g->child_slot + slots <= slot_bound);
   for (uint32_t s = 0; s < slots; ++s) {
      assert(!slot_used[g->child_slot + s]);
      slot_used[g->child_slot + s] = true;
   }

   for (uint32_t c = 0; c < r->child_count; ++c) {
      assert(r->triangle_offsets[c] == g->triangle_offsets[c]);
      if (r->node_kind == HK_AGX3_NODE_INNER) {
         const uint32_t rc =
            find_job_by_root_slot(ref_jobs, job_count, r->child_slot + c);
         const uint32_t gc =
            find_job_by_root_slot(got_jobs, job_count, g->child_slot + c);
         verify_isomorphic(ref_jobs, got_jobs, job_count, rc, gc, ref_seen,
                           got_seen, ref_to_got, slot_used, slot_bound);
      }
   }
}

static void
alloc_plan_output(struct context *ctx, const struct hk_agx3_as_layout *layout,
                  uint32_t leaf_bound, uint32_t geom_type,
                  struct plan_output *out, struct hk_agx3_plan_args *args)
{
   uint64_t state_gpu, env_gpu, nodes_gpu, jobs_gpu;
   out->state = alloc_arena(ctx, 64, 64, &state_gpu);
   out->dispatch = (uint32_t *)((uint8_t *)out->state + HK_AGX3_PLAN_ENCODE_DISPATCH);
   out->envelope = alloc_arena(ctx, sizeof(*out->envelope), 64, &env_gpu);
   out->nodes = alloc_arena(ctx, layout->node_bound * sizeof(*out->nodes), 64,
                            &nodes_gpu);
   out->jobs = alloc_arena(ctx, layout->node_bound * sizeof(*out->jobs), 64,
                           &jobs_gpu);
   memset(out->state, 0xaa, 64);
   memset(out->envelope, 0xbb, sizeof(*out->envelope));
   memset(out->nodes, 0xcc, layout->node_bound * sizeof(*out->nodes));
   memset(out->jobs, 0xdd, layout->node_bound * sizeof(*out->jobs));

   out->output_bvh_bytes =
      (size_t)layout->slot_bound * 64u +
      (geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR ? (size_t)leaf_bound * 80u
                                                   : 0u) +
      256u;
   out->output_bvh =
      alloc_arena(ctx, out->output_bvh_bytes, 64, &out->output_bvh_gpu);
   memset(out->output_bvh, 0xee, out->output_bvh_bytes);

   args->nodes = nodes_gpu;
   args->jobs = jobs_gpu;
   args->envelope = env_gpu;
   args->state = state_gpu;
   args->output_bvh = out->output_bvh_gpu;
}

/* Planning leaves the structure to node encoding and the envelope but for the
 * instance pointer table of a TLAS, which it clears: all of it, and nothing
 * around it. A plan that failed does not know where the table is. */
static void
check_output_bvh(const struct plan_output *out, uint32_t leaf_count,
                 VkGeometryTypeKHR geom_type)
{
   size_t begin = 0, end = 0;
   if (geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR && !out->state->error) {
      begin = ((size_t)out->state->next_slot + leaf_count) * 64u;
      end = begin + (size_t)leaf_count * 16u;
   }
   assert(end <= out->output_bvh_bytes);
   for (size_t i = 0; i < out->output_bvh_bytes; ++i)
      assert(out->output_bvh[i] == (i >= begin && i < end ? 0 : 0xee));
}

static void
test_case(struct context *ctx, uint32_t leaf_count, uint32_t geom_type,
          bool pairs, bool allow_update, bool mixed_opacity,
          bool shared_edge_pairs)
{
   ctx->used = 0;

   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(leaf_count, &layout));
   assert(layout.node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES);

   const size_t ir_bytes =
      (size_t)leaf_count * sizeof(struct vk_ir_instance_node) +
      (size_t)(leaf_count + 1) * sizeof(struct vk_ir_box_node) + 256u;
   uint64_t ir_gpu, hdr_gpu;
   uint8_t *ir = alloc_arena(ctx, ir_bytes, 64, &ir_gpu);
   struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
   memset(ir, 0, ir_bytes);
   memset(hdr, 0, sizeof(*hdr));

   uint32_t root_off = 0;
   const uint32_t internal_count = build_binary_ir(
      ir, leaf_count, geom_type, mixed_opacity, shared_edge_pairs, &root_off);
   hdr->active_leaf_count = leaf_count;
   hdr->ir_internal_node_count = internal_count;

   struct hk_agx3_plan_args base = {
      .intermediate_bvh = ir_gpu,
      .header = hdr_gpu,
      .root_offset = root_off,
      .leaf_bound = leaf_count,
      .node_bound = layout.node_bound,
      .slot_bound = layout.slot_bound,
      .resource_id = 7,
      .geometry_type = geom_type,
      .build_flags = allow_update ? 1u : 0u,
      .pairs = pairs ? 1u : 0u,
      .homogeneous_opacity = mixed_opacity ? 0u : 1u,
   };

   struct plan_output ref_out, fused_out;
   struct hk_agx3_plan_args ref_args = base;
   struct hk_agx3_plan_args fused_args = base;
   alloc_plan_output(ctx, &layout, leaf_count, geom_type, &ref_out, &ref_args);
   alloc_plan_output(ctx, &layout, leaf_count, geom_type, &fused_out,
                     &fused_args);

   run_plan(ctx, false, pairs, &ref_args);
   run_plan(ctx, true, pairs, &fused_args);

   assert(ref_out.state->error == 0);
   assert(fused_out.state->error == 0);
   assert(ref_out.state->job_count == fused_out.state->job_count);
   assert(ref_out.state->job_count > 0);
   assert(ref_out.state->next_slot == fused_out.state->next_slot);
   assert(ref_out.state->depth == fused_out.state->depth);
   assert(ref_out.dispatch[0] == fused_out.dispatch[0]);
   assert(ref_out.dispatch[1] == 1 && fused_out.dispatch[1] == 1);
   assert(ref_out.dispatch[2] == 1 && fused_out.dispatch[2] == 1);

   assert(ref_out.envelope->end_slot == fused_out.envelope->end_slot);
   assert(ref_out.envelope->primitive_count == leaf_count &&
          fused_out.envelope->primitive_count == leaf_count);
   assert(ref_out.envelope->node_count == fused_out.envelope->node_count);
   assert(ref_out.envelope->depth == fused_out.envelope->depth);
   assert(ref_out.envelope->opaque_build_word == 0 &&
          fused_out.envelope->opaque_build_word == 0);

   const uint32_t jn = ref_out.state->job_count;
   bool *ref_seen = calloc(jn, sizeof(bool));
   bool *got_seen = calloc(jn, sizeof(bool));
   uint32_t *ref_to_got = calloc(jn, sizeof(uint32_t));
   bool *slot_used = calloc(layout.slot_bound, sizeof(bool));
   assert(ref_seen && got_seen && ref_to_got && slot_used);

   const uint32_t ref_root = find_root_job(ref_out.jobs, jn);
   const uint32_t fused_root = find_root_job(fused_out.jobs, jn);
   verify_isomorphic(ref_out.jobs, fused_out.jobs, jn, ref_root, fused_root,
                     ref_seen, got_seen, ref_to_got, slot_used,
                     layout.slot_bound);
   for (uint32_t j = 0; j < jn; ++j)
      assert(ref_seen[j] && got_seen[j]);

   if (allow_update) {
      for (uint32_t n = 0; n < layout.node_bound; ++n) {
         const uint32_t rj = ref_out.nodes[n].job;
         const uint32_t fj = fused_out.nodes[n].job;
         if (rj == UINT32_MAX) {
            assert(fj == UINT32_MAX);
         } else {
            assert(rj < jn && fj == ref_to_got[rj]);
         }
         assert(ref_out.nodes[n].parent == fused_out.nodes[n].parent);
      }
   }

   check_output_bvh(&ref_out, leaf_count, geom_type);
   check_output_bvh(&fused_out, leaf_count, geom_type);

   free(ref_seen);
   free(got_seen);
   free(ref_to_got);
   free(slot_used);
}

/* A binary IR tree of any shape and the reference plan of it. */
enum tree_shape {
   SHAPE_BALANCED,
   SHAPE_RANDOM,
   /* One leaf per level: the deepest tree. */
   SHAPE_CHAIN,
};

enum tree_bounds {
   /* Boxes of many sizes along a random walk. */
   BOUNDS_WALK,
   /* Every plan costs nothing. */
   BOUNDS_POINT,
   /* Some areas are infinite or undefined: any valid plan will do. */
   BOUNDS_UNDEFINED,
   /* Small whole numbers: exact sums of areas, and many of them equal. */
   BOUNDS_GRID,
   /* The same with some areas infinite or undefined. */
   BOUNDS_GRID_UNDEFINED,
};

struct tree_case {
   uint32_t leaves;
   VkGeometryTypeKHR geometry_type;
   enum tree_shape shape;
   enum tree_bounds bounds;
   bool pairs, allow_update, fast_build, mixed_opacity;
};

struct tree {
   struct tree_case info;
   uint8_t *ir;
   uint32_t internal_count, slot_bound;
   uint32_t (*child)[2]; /* plan indices by internal node */
   uint32_t *parent;     /* plan index by plan index, UINT32_MAX for the root */
   uint32_t seed;
};

static uint32_t
random_u32(uint32_t *seed)
{
   *seed ^= *seed << 13;
   *seed ^= *seed >> 17;
   *seed ^= *seed << 5;
   return *seed;
}

static float
random_float(uint32_t *seed)
{
   return (float)(random_u32(seed) >> 8) * 0x1p-24f;
}

static uint32_t
leaf_bytes(VkGeometryTypeKHR type)
{
   return type == VK_GEOMETRY_TYPE_INSTANCES_KHR ? sizeof(struct vk_ir_instance_node)
          : type == VK_GEOMETRY_TYPE_AABBS_KHR   ? sizeof(struct vk_ir_aabb_node)
                                                 : sizeof(struct vk_ir_triangle_node);
}

/* Triangles 2q and 2q + 1 form a quad, except that every seventh quad has its
 * triangles in two geometries. Opacity changes every 21 triangles. */
static uint32_t
leaf_geometry(const struct tree *tree, uint32_t leaf)
{
   const uint32_t quad = leaf / 2;
   const uint32_t geometry = quad % 7 == 3 ? leaf % 2 : 0;
   const bool opaque = !tree->info.mixed_opacity || (leaf / 21) % 2;
   return geometry | (opaque ? VK_GEOMETRY_OPAQUE : 0);
}

static uint32_t
build_tree(struct tree *tree, uint32_t first, uint32_t count)
{
   if (count == 1)
      return first;
   uint32_t split = count / 2;
   if (tree->info.shape == SHAPE_RANDOM)
      split = 1 + random_u32(&tree->seed) % (count - 1);
   else if (tree->info.shape == SHAPE_CHAIN)
      split = random_u32(&tree->seed) % 2 ? 1 : count - 1;
   const uint32_t a = build_tree(tree, first, split);
   const uint32_t b = build_tree(tree, first + split, count - split);
   tree->child[tree->internal_count][0] = a;
   tree->child[tree->internal_count][1] = b;
   return tree->info.leaves + tree->internal_count++;
}

static uint32_t
node_offset(const struct tree *tree, uint32_t index)
{
   const uint32_t leaves = tree->info.leaves;
   const uint32_t stride = leaf_bytes(tree->info.geometry_type);
   return index < leaves
             ? index * stride
             : leaves * stride + (index - leaves) * (uint32_t)sizeof(struct vk_ir_box_node);
}

static const struct vk_aabb *
node_bounds(const struct tree *tree, uint32_t index)
{
   return &((const struct vk_ir_node *)(tree->ir + node_offset(tree, index)))->aabb;
}

static void
make_leaf_bounds(struct tree *tree)
{
   float at[3] = {0};
   for (uint32_t i = 0; i < tree->info.leaves; ++i) {
      struct vk_aabb *box = (struct vk_aabb *)node_bounds(tree, i);
      float size[3];
      const float scale = i % 11 == 5 ? 40.0f : 2.0f;
      if (tree->info.bounds >= BOUNDS_GRID) {
         for (unsigned a = 0; a < 3; ++a) {
            at[a] = random_u32(&tree->seed) % 16;
            size[a] = random_u32(&tree->seed) % 4;
         }
         if (tree->info.bounds == BOUNDS_GRID_UNDEFINED && i % 37 == 11)
            size[i % 3] = INFINITY;
         box->min = (vec3){at[0], at[1], at[2]};
         box->max = (vec3){at[0] + size[0], at[1] + size[1], at[2] + size[2]};
         continue;
      }
      for (unsigned a = 0; a < 3; ++a) {
         at[a] += (random_float(&tree->seed) - 0.5f) * 8.0f;
         size[a] = tree->info.bounds == BOUNDS_POINT
                      ? 0.0f : random_float(&tree->seed) * scale;
      }
      if (tree->info.bounds == BOUNDS_UNDEFINED && i % 37 == 11)
         size[i % 3] = i % 2 ? INFINITY : NAN;
      box->min = (vec3){at[0], at[1], at[2]};
      box->max = (vec3){at[0] + size[0], at[1] + size[1], at[2] + size[2]};
   }
}

static void
make_tree(struct context *ctx, struct tree *tree, const struct tree_case *info,
          struct plan_output *out, struct hk_agx3_plan_args *args)
{
   const uint32_t leaves = info->leaves;
   const uint32_t stride = leaf_bytes(info->geometry_type);
   *tree = (struct tree){.info = *info, .seed = 0x9e3779b9u ^ leaves};
   tree->child = calloc(leaves, sizeof(*tree->child));
   assert(tree->child && leaves > 1);
   const uint32_t root = build_tree(tree, 0, leaves);
   assert(root == 2 * leaves - 2 && tree->internal_count == leaves - 1);
   tree->parent = malloc((2 * leaves - 1) * sizeof(*tree->parent));
   assert(tree->parent);
   tree->parent[root] = UINT32_MAX;
   for (uint32_t i = 0; i < tree->internal_count; ++i) {
      for (unsigned c = 0; c < 2; ++c)
         tree->parent[tree->child[i][c]] = leaves + i;
   }

   uint64_t ir_gpu, hdr_gpu;
   const size_t ir_bytes = node_offset(tree, 2 * leaves - 1);
   tree->ir = alloc_arena(ctx, ir_bytes, 64, &ir_gpu);
   memset(tree->ir, 0, ir_bytes);
   const uint32_t leaf_type =
      info->geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR ? vk_ir_node_instance
      : info->geometry_type == VK_GEOMETRY_TYPE_AABBS_KHR   ? vk_ir_node_aabb
                                                            : vk_ir_node_triangle;
   if (info->geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
      for (uint32_t i = 0; i < leaves; ++i) {
         struct vk_ir_triangle_node *tri =
            (struct vk_ir_triangle_node *)(tree->ir + i * stride);
         /* (0,0) (1,0) (0,1) and (1,1) (0,1) (1,0), quads apart from each
          * other. */
         const float x = (float)(i / 2) * 4.0f;
         const bool odd = i & 1;
         tri->coords[0][0] = odd ? x + 1.0f : x;
         tri->coords[0][1] = odd ? 1.0f : 0.0f;
         tri->coords[1][0] = odd ? x : x + 1.0f;
         tri->coords[1][1] = odd ? 1.0f : 0.0f;
         tri->coords[2][0] = odd ? x + 1.0f : x;
         tri->coords[2][1] = odd ? 0.0f : 1.0f;
         tri->triangle_id = i;
         tri->geometry_id_and_flags = leaf_geometry(tree, i);
      }
   }
   make_leaf_bounds(tree);
   for (uint32_t i = 0; i < tree->internal_count; ++i) {
      struct vk_ir_box_node *box =
         (struct vk_ir_box_node *)(tree->ir + node_offset(tree, leaves + i));
      for (unsigned c = 0; c < 2; ++c) {
         const uint32_t child = tree->child[i][c];
         box->children[c] = pack_ir_id(node_offset(tree, child),
                                       child < leaves ? leaf_type : vk_ir_node_internal);
      }
      join_bounds(tree->ir, box);
      box->bvh_offset = VK_UNKNOWN_BVH_OFFSET;
      box->flags = 0xa5a5a5a5u;
   }

   struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
   memset(hdr, 0, sizeof(*hdr));
   hdr->active_leaf_count = leaves;
   hdr->ir_internal_node_count = tree->internal_count;

   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(leaves, &layout));
   tree->slot_bound = layout.slot_bound;
   *args = (struct hk_agx3_plan_args){
      .intermediate_bvh = ir_gpu,
      .header = hdr_gpu,
      .root_offset = leaves * stride,
      .leaf_bound = leaves,
      .node_bound = layout.node_bound,
      .slot_bound = layout.slot_bound,
      .resource_id = 7,
      .geometry_type = info->geometry_type,
      .build_flags =
         (info->allow_update ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0) |
         (info->fast_build ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR : 0),
      .pairs = info->pairs ? 1u : 0u,
      .homogeneous_opacity = info->mixed_opacity ? 0u : 1u,
   };
   alloc_plan_output(ctx, &layout, leaves, info->geometry_type, out, args);
}

static void
free_tree(struct tree *tree)
{
   free(tree->child);
   free(tree->parent);
}

static bool
reference_pair(const struct tree *tree, uint32_t index)
{
   const uint32_t leaves = tree->info.leaves;
   if (!tree->info.pairs || index < leaves)
      return false;
   const uint32_t a = tree->child[index - leaves][0];
   const uint32_t b = tree->child[index - leaves][1];
   return a < leaves && b < leaves && a / 2 == b / 2 &&
          leaf_geometry(tree, a) == leaf_geometry(tree, b);
}

/* List the records under `index` in order; false past eight or with both
 * opacities. */
static bool
reference_records(const struct tree *tree, uint32_t index, uint32_t *records,
                  uint32_t *count, uint32_t *opacities)
{
   const uint32_t leaves = tree->info.leaves;
   if (index < leaves || reference_pair(tree, index)) {
      if (*count == 8)
         return false;
      records[(*count)++] = index;
      if (tree->info.geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
         const uint32_t leaf = index < leaves ? index : tree->child[index - leaves][0];
         *opacities |= leaf_geometry(tree, leaf) & VK_GEOMETRY_OPAQUE ? 2 : 1;
      }
      return *opacities != 3;
   }
   return reference_records(tree, tree->child[index - leaves][0], records, count,
                            opacities) &&
          reference_records(tree, tree->child[index - leaves][1], records, count,
                            opacities);
}

static bool
reference_cluster(const struct tree *tree, uint32_t index, uint32_t *records,
                  uint32_t *count)
{
   uint32_t opacities = 0;
   *count = 0;
   return reference_records(tree, index, records, count, &opacities);
}

static void
reference_children(const struct tree *tree, uint32_t index, unsigned level,
                   uint32_t *children, uint32_t *count)
{
   uint32_t records[8], n;
   if (level == 3 || (level && reference_cluster(tree, index, records, &n))) {
      children[(*count)++] = index;
      return;
   }
   for (unsigned c = 0; c < 2; ++c)
      reference_children(tree, tree->child[index - tree->info.leaves][c],
                         level + 1, children, count);
}

/* A bottom level build that prefers speed does not spend any on its plan. */
static bool
reference_by_area(const struct tree_case *info)
{
   return !info->fast_build || info->geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR;
}

static double
reference_area(const struct tree *tree, uint32_t index)
{
   const struct vk_aabb *box = node_bounds(tree, index);
   const double x = box->max.x - box->min.x, y = box->max.y - box->min.y,
                z = box->max.z - box->min.z;
   return x * y + y * z + z * x;
}

/* The least summed area of the native nodes of any plan. Only instance
 * clusters may be split. */
static double
reference_cost(const struct tree *tree)
{
   const uint32_t leaves = tree->info.leaves, nodes = leaves + tree->internal_count;
   const bool split = tree->info.geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR;
   double (*cost)[9] = calloc(nodes, sizeof(*cost)); /* by native nodes */
   assert(cost);
   for (uint32_t n = 0; n < nodes; ++n) {
      uint32_t records[8], count;
      const bool cluster = reference_cluster(tree, n, records, &count);
      const double area = reference_area(tree, n);
      if (n < leaves || (cluster && !split)) {
         for (unsigned i = 1; i <= 8; ++i)
            cost[n][i] = area;
         continue;
      }
      const double *a = cost[tree->child[n - leaves][0]];
      const double *b = cost[tree->child[n - leaves][1]];
      double best[9];
      for (unsigned i = 2; i <= 8; ++i) {
         best[i] = INFINITY;
         for (unsigned j = 1; j < i; ++j)
            best[i] = MIN2(best[i], a[j] + b[i - j]);
      }
      cost[n][1] = cluster ? area : area + best[8];
      for (unsigned i = 2; i <= 8; ++i)
         cost[n][i] = MIN2(cost[n][i - 1], best[i]);
   }
   const double root = cost[nodes - 1][1];
   free(cost);
   return root;
}

/* Take the children of an inner node over `index` from its job: whatever nodes
 * they are, they cover every leaf once and in order. */
static void
planned_children(const struct tree *tree, const struct hk_agx3_leaf_job *job,
                 uint32_t index, bool top, uint32_t *children, uint32_t *count)
{
   assert(*count < job->child_count);
   if (!top && job->triangle_offsets[*count] == node_offset(tree, index)) {
      children[(*count)++] = index;
      return;
   }
   uint32_t records[8], n;
   assert(index >= tree->info.leaves);
   assert(tree->info.geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR ||
          !reference_cluster(tree, index, records, &n));
   for (unsigned c = 0; c < 2; ++c)
      planned_children(tree, job, tree->child[index - tree->info.leaves][c],
                       false, children, count);
}

struct reference_walk {
   const struct tree *tree;
   const struct plan_output *out;
   const uint32_t *job_by_slot;
   bool *slot_used, *node_seen;
   bool nodes_valid;
   uint32_t jobs, levels, slots;
   double cost;
};

static void
check_job(struct reference_walk *walk, uint32_t index, uint32_t slot,
          uint32_t level)
{
   const struct tree *tree = walk->tree;
   const struct plan_output *out = walk->out;
   const uint32_t id = walk->job_by_slot[slot];
   assert(id < out->state->job_count);
   const struct hk_agx3_leaf_job *job = &out->jobs[id];
   assert(job->child_count >= 1 && job->child_count <= 8);
   uint32_t children[8], count = 0;
   const bool cluster = reference_cluster(tree, index, children, &count);
   if (!cluster) {
      count = 0;
      if (reference_by_area(&tree->info))
         planned_children(tree, job, index, true, children, &count);
      else
         reference_children(tree, index, 0, children, &count);
   }
   walk->cost += reference_area(tree, index);

   assert(job->root_slot == slot);
   assert(job->child_count == count);
   assert(job->node_kind ==
          (!cluster ? HK_AGX3_NODE_INNER
           : tree->info.geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR
              ? HK_AGX3_NODE_INSTANCES
           : tree->info.geometry_type == VK_GEOMETRY_TYPE_AABBS_KHR
              ? HK_AGX3_NODE_AABBS : HK_AGX3_NODE_LEAF));
   const uint32_t slots = job_slots(job);
   assert(job->child_slot >= 3 && slots <= tree->slot_bound &&
          job->child_slot <= tree->slot_bound - slots);
   for (uint32_t s = 0; s < slots; ++s) {
      assert(!walk->slot_used[job->child_slot + s]);
      walk->slot_used[job->child_slot + s] = true;
   }
   assert(!walk->node_seen[index]);
   walk->node_seen[index] = true;
   assert(!walk->nodes_valid || out->nodes[index].job == id);
   if (tree->info.allow_update && tree->info.pairs)
      assert(((out->nodes[index].depth & HK_AGX3_PLAN_PAIR) != 0) ==
             reference_pair(tree, index));
   walk->jobs++;
   walk->slots += slots;
   walk->levels = MAX2(walk->levels, level);

   for (uint32_t c = 0; c < count; ++c) {
      const uint32_t child = children[c];
      const bool pair = cluster && child >= tree->info.leaves;
      assert(job->triangle_offsets[c] ==
             (node_offset(tree, child) | (pair ? HK_AGX3_LEAF_PAIR_OFFSET : 0)));
      if (!cluster)
         check_job(walk, child, job->child_slot + c, level + 1);
   }
}

/* The fused planner only leaves its nodes for an update. */
static void
check_plan(const struct tree *tree, const struct plan_output *out,
           uint32_t node_bound, bool nodes_valid)
{
   const uint32_t jobs = out->state->job_count;
   assert(out->state->error == 0 && jobs && jobs <= node_bound);
   uint32_t *job_by_slot = malloc(tree->slot_bound * sizeof(uint32_t));
   struct reference_walk walk = {
      .tree = tree,
      .out = out,
      .job_by_slot = job_by_slot,
      .slot_used = calloc(tree->slot_bound, sizeof(bool)),
      .node_seen = calloc(node_bound, sizeof(bool)),
      .nodes_valid = nodes_valid,
   };
   assert(job_by_slot && walk.slot_used && walk.node_seen);
   memset(job_by_slot, 0xff, tree->slot_bound * sizeof(uint32_t));
   for (uint32_t j = 0; j < jobs; ++j) {
      const uint32_t slot = out->jobs[j].root_slot;
      assert(slot < tree->slot_bound && job_by_slot[slot] == UINT32_MAX);
      job_by_slot[slot] = j;
   }
   check_job(&walk, 2 * tree->info.leaves - 2, 0, 1);
   assert(walk.jobs == jobs);
   assert(out->state->next_slot == 3 + walk.slots);
   assert(out->state->depth == walk.levels);
   assert(out->dispatch[0] ==
          (jobs + HK_AGX3_NODE_JOBS_PER_GROUP - 1) / HK_AGX3_NODE_JOBS_PER_GROUP);
   assert(out->envelope->node_count == jobs);
   assert(out->envelope->depth == walk.levels);
   assert(out->envelope->end_slot == out->state->next_slot);
   assert(out->envelope->primitive_count == tree->info.leaves);
   check_output_bvh(out, tree->info.leaves, tree->info.geometry_type);
   for (uint32_t n = 0; n < node_bound && nodes_valid; ++n) {
      assert(walk.node_seen[n] || out->nodes[n].job == UINT32_MAX);
      assert(out->nodes[n].parent == tree->parent[n]);
   }
   if (reference_by_area(&tree->info) && tree->info.bounds != BOUNDS_UNDEFINED) {
      const double best = reference_cost(tree);
      assert(fabs(walk.cost - best) <= best * 1e-5);
      /* Empty boxes leave the cost of any plan the same, but not its depth. */
      if (tree->info.bounds == BOUNDS_POINT && tree->info.shape == SHAPE_BALANCED)
         assert(walk.levels <= util_logbase2_ceil(tree->info.leaves) / 2 + 1);
   }
   free(job_by_slot);
   free(walk.slot_used);
   free(walk.node_seen);
}

static void
run_refit(struct context *ctx, VkPipeline pipe, const void *push, size_t push_size,
          uint32_t groups)
{
   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &begin));
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      push_size, push);
   vkCmdDispatch(ctx->cmd, groups, 1, 1);
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

/* An updatable structure's retained jobs and what they should be. */
struct retained {
   const struct tree *tree;
   const struct hk_agx3_retained_state *state;
   const struct hk_agx3_retained_job *records;
   const uint32_t *level_counts; /* inner jobs of the first HK_AGX3_REFIT_LEVELS */
   uint64_t gpu;
   uint32_t *node; /* plan index by retained id */
};

static uint32_t
retained_level(const struct hk_agx3_retained_job *record)
{
   return record->kind_count >> 8;
}

/* Keep the jobs of a plan as hk_agx3_refit_save_batch() does, in the room that
 * hk_get_native_as_size() reserves without knowing the plan, and check them
 * against the tree. */
static void
save_jobs(struct context *ctx, const struct tree *tree,
          const struct plan_output *out, const struct hk_agx3_plan_args *plan,
          struct retained *saved)
{
   const uint32_t leaves = tree->info.leaves, jobs = out->state->job_count;
   const size_t reserved = HK_AGX3_RETAINED_BYTES((size_t)plan->node_bound, leaves);
   const size_t bytes = HK_AGX3_RETAINED_BYTES((size_t)jobs, leaves);
   uint64_t ids_gpu;
   uint8_t *retained = alloc_arena(ctx, reserved, 8, &saved->gpu);
   uint32_t *ids = alloc_arena(ctx, plan->node_bound * sizeof(*ids), 4, &ids_gpu);
   memset(retained, 0x5a, reserved);

   static const uint32_t phases[] = {
      HK_AGX3_REFIT_SAVE, HK_AGX3_REFIT_NUMBER, HK_AGX3_REFIT_COUNT_LEVELS,
      HK_AGX3_REFIT_LIST_LEVELS,
   };
   for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
      const struct hk_agx3_refit_args args = {
         .retained = saved->gpu, .intermediate_bvh = plan->intermediate_bvh,
         .header = plan->header, .plan_nodes = plan->nodes, .plan_jobs = plan->jobs,
         .plan_state = plan->state, .output_bvh = plan->output_bvh,
         .root_offset = plan->root_offset, .leaf_bound = leaves,
         .node_bound = plan->node_bound, .phase = phases[p],
         .geometry_type = plan->geometry_type, .status = ids_gpu,
      };
      run_refit(ctx, ctx->refit, &args, sizeof(args),
                DIV_ROUND_UP(plan->node_bound, HK_AGX3_REFIT_GROUP_SIZE));
   }

   const struct hk_agx3_retained_state *state = (void *)retained;
   const struct hk_agx3_retained_job *records =
      (void *)(retained + HK_AGX3_RETAINED_STATE_BYTES);
   const uint32_t *table = (void *)(retained + HK_AGX3_RETAINED_LEVELS(jobs, leaves));
   const uint32_t *list = table + HK_AGX3_RETAINED_LEVEL_BYTES / 4;
   saved->tree = tree;
   saved->state = state;
   saved->records = records;
   saved->level_counts = table;
   saved->node = malloc(jobs * sizeof(*saved->node));
   bool *placed = calloc(jobs, sizeof(*placed)), *listed = calloc(jobs, sizeof(*listed));
   assert(saved->node && placed && listed);

   /* Whatever the plan, its jobs fit the reservation. */
   assert(jobs <= plan->node_bound && bytes <= reserved);
   assert(out->state->saved_offsets == leaves && out->state->saved_positions == jobs - 1);
   for (size_t i = bytes; i < reserved; ++i)
      assert(retained[i] == 0x5a);

   memset(saved->node, 0xff, jobs * sizeof(*saved->node));
   for (uint32_t n = 0; n < plan->node_bound; ++n) {
      const uint32_t job = out->nodes[n].job;
      if (job == UINT32_MAX)
         continue;
      assert(job < jobs && ids[job] < jobs && saved->node[ids[job]] == UINT32_MAX);
      saved->node[ids[job]] = n;
   }

   uint32_t inner_jobs = 0, deepest = 0, counts[HK_AGX3_REFIT_LEVELS] = {0};
   for (uint32_t id = 0; id < jobs; ++id) {
      const struct hk_agx3_retained_job *record = &records[id];
      const bool inner = ((record->kind_count >> 4) & 15) == HK_AGX3_NODE_INNER;
      const uint32_t n = saved->node[id], level = retained_level(record);
      uint32_t parent = UINT32_MAX, above = 0, depth = 0;
      for (uint32_t p = tree->parent[n]; p != UINT32_MAX; p = tree->parent[p]) {
         ++depth;
         if (out->nodes[p].job == UINT32_MAX)
            continue;
         if (!above++)
            parent = ids[out->nodes[p].job];
      }
      assert(record->root_slot == out->jobs[out->nodes[n].job].root_slot);
      assert(inner == (id >= state->leaf_jobs));
      assert(record->parent == parent && record->position < jobs);
      assert(!placed[record->position]);
      placed[record->position] = true;
      if (parent == UINT32_MAX) {
         assert(id == state->root_job && record->position == jobs - 1);
      } else {
         const struct hk_agx3_retained_job *up = &records[parent];
         assert(record->position - up->first < (up->kind_count & 15));
         /* Updates encode deeper levels first. */
         assert(!inner || level > retained_level(up));
      }
      assert(level == (inner ? above : 0));
      if (!inner)
         continue;
      assert(reference_by_area(&tree->info) || level == depth / 3);
      deepest = MAX2(deepest, level);
      if (level < HK_AGX3_REFIT_LEVELS)
         counts[level]++;
      else
         inner_jobs++;
   }

   uint32_t next = 0;
   for (uint32_t level = 0; level < HK_AGX3_REFIT_LEVELS; ++level) {
      assert(table[level] == counts[level]);
      for (uint32_t i = 0; i < counts[level]; ++i) {
         const uint32_t id = list[next++];
         assert(id >= state->leaf_jobs && id < jobs && !listed[id]);
         assert(retained_level(&records[id]) == level);
         listed[id] = true;
      }
      inner_jobs += counts[level];
   }
   assert(state->job_count == jobs && state->end_slot == out->state->next_slot);
   assert(state->inner_jobs == inner_jobs && state->leaf_jobs + inner_jobs == jobs);
   assert(state->deepest_level == deepest);
   free(placed);
   free(listed);
}

/* Run an update from retained jobs, with the encoding of its leaf jobs left
 * out: their bounds are those of the build. It encodes `levels` levels one by
 * one and any deeper ones by propagation; or, with `top`, all of them in the
 * one workgroup of a small update, which propagates past
 * HK_AGX3_REFIT_LEVELS. Every inner job must get the bounds of its node. */
static void
run_update(struct context *ctx, const struct retained *saved,
           const struct hk_agx3_plan_args *plan, uint32_t levels, bool top)
{
   const struct hk_agx3_retained_state *state = saved->state;
   const uint32_t jobs = state->job_count;
   uint64_t refit_gpu, counters_gpu, bounds_gpu, status_gpu, grids_gpu, metadata_gpu;
   struct hk_agx3_refit_state *refit = alloc_arena(ctx, sizeof(*refit), 8, &refit_gpu);
   uint32_t *counters = alloc_arena(ctx, jobs * sizeof(*counters), 4, &counters_gpu);
   struct vk_aabb *bounds = alloc_arena(ctx, jobs * sizeof(*bounds), 8, &bounds_gpu);
   uint32_t *status = alloc_arena(ctx, (jobs + 1) * sizeof(*status), 4, &status_gpu);
   uint32_t (*grids)[HK_AGX3_REFIT_GRID_BYTES / 4] =
      alloc_arena(ctx, HK_AGX3_REFIT_GRID_COUNT * sizeof(*grids), 8, &grids_gpu);
   struct libagx_gen1_as_metadata *metadata =
      alloc_arena(ctx, sizeof(*metadata), 8, &metadata_gpu);
   *metadata = (struct libagx_gen1_as_metadata){
      .native_base = saved->gpu,
      .retained_bytes = HK_AGX3_RETAINED_BYTES(jobs, state->active_leaves),
      .leaf_bound = plan->leaf_bound,
      .node_bound = plan->node_bound,
      .version = LIBAGX_GEN1_AS_METADATA_VERSION,
   };
   memset(counters, 0xa5, jobs * sizeof(*counters));
   memset(bounds, 0xff, jobs * sizeof(*bounds)); /* NaN */
   memset(status, 0xff, (jobs + 1) * sizeof(*status));
   memset(grids, 0xa5, HK_AGX3_REFIT_GRID_COUNT * sizeof(*grids));

   struct hk_agx3_refit_args args = {
      .retained = saved->gpu, .metadata = metadata_gpu,
      .header = plan->header, .refit = refit_gpu,
      .counters = top ? 0 : counters_gpu, .bounds = bounds_gpu,
      .output_bvh = plan->output_bvh, .root_offset = plan->root_offset,
      .leaf_bound = plan->leaf_bound, .node_bound = plan->node_bound,
      .phase = HK_AGX3_REFIT_PREPARE, .geometry_type = plan->geometry_type,
      .status = status_gpu, .grids = top ? 0 : grids_gpu, .level = levels,
   };
   run_refit(ctx, ctx->refit, &args, sizeof(args), 1);
   const bool deeper = state->deepest_level >= levels;
   assert(refit->job_count == jobs && refit->retained == saved->gpu &&
          refit->leaf_bound == plan->leaf_bound);
   assert(refit->dispatch[0] ==
          DIV_ROUND_UP(state->leaf_jobs, HK_AGX3_NODE_JOBS_PER_GROUP));
   /* The launch geometries of every indirect pass: the command processor
    * fetches all of them, so those that launch nothing are written too. */
   for (uint32_t g = 0; !top && g < HK_AGX3_REFIT_GRID_COUNT; ++g) {
      const uint32_t local_x = g == HK_AGX3_REFIT_GRID_ENCODE
                                  ? HK_AGX3_REFIT_ENCODE_GROUP_SIZE
                                  : HK_AGX3_REFIT_GROUP_SIZE;
      uint32_t groups = 0;
      if (g == HK_AGX3_REFIT_GRID_ENCODE)
         groups = refit->dispatch[0];
      else if (g == HK_AGX3_REFIT_GRID_PROPAGATE)
         groups = deeper ? DIV_ROUND_UP(state->leaf_jobs, local_x) : 0;
      else if (g - HK_AGX3_REFIT_GRID_LEVEL < levels)
         groups = DIV_ROUND_UP(saved->level_counts[g - HK_AGX3_REFIT_GRID_LEVEL],
                               local_x / 8);
      const uint32_t want[] = {groups * local_x, 1, 1, local_x, 1, 1};
      static_assert(sizeof(want) == sizeof(*grids), "Six words a geometry");
      assert(memcmp(grids[g], want, sizeof(want)) == 0);
   }

   for (uint32_t id = 0; id < state->leaf_jobs; ++id)
      bounds[saved->records[id].position] = *node_bounds(saved->tree, saved->node[id]);

   if (top) {
      const struct hk_agx3_refit_top_args top_args = {
         .refit = refit_gpu, .counters = counters_gpu, .bounds = bounds_gpu,
         .output_bvh = plan->output_bvh, .status = status_gpu,
         .envelope_status = status_gpu + jobs * sizeof(*status),
         .header = plan->header, .leaf_bound = plan->leaf_bound,
         .node_bound = plan->node_bound, .resource_id = plan->resource_id,
         .geometry_type = plan->geometry_type, .build_flags = plan->build_flags,
         .top_levels = levels,
      };
      run_refit(ctx, ctx->refit_top, &top_args, sizeof(top_args), 1);
      assert(status[jobs] == HK_AGX3_LEAF_SUCCESS);
   } else {
      if (deeper) {
         args.phase = HK_AGX3_REFIT_PROPAGATE;
         run_refit(ctx, ctx->refit_propagate, &args, sizeof(args),
                   grids[HK_AGX3_REFIT_GRID_PROPAGATE][0] / HK_AGX3_REFIT_GROUP_SIZE);
      }
      /* Propagation stops at the levels that follow one by one. */
      for (uint32_t id = state->leaf_jobs; id < jobs; ++id)
         assert((status[id] == HK_AGX3_LEAF_SUCCESS) ==
                (retained_level(&saved->records[id]) >= levels));
      args.phase = HK_AGX3_REFIT_INNER;
      for (args.level = levels; args.level-- > 0;) {
         const uint32_t groups = grids[HK_AGX3_REFIT_GRID_LEVEL + args.level][0] /
                                 HK_AGX3_REFIT_GROUP_SIZE;
         if (groups)
            run_refit(ctx, ctx->refit_inner, &args, sizeof(args), groups);
      }
   }

   for (uint32_t id = 0; id < jobs; ++id) {
      const struct vk_aabb *got = &bounds[saved->records[id].position];
      const struct vk_aabb *want = node_bounds(saved->tree, saved->node[id]);
      assert(id < state->leaf_jobs || status[id] == HK_AGX3_LEAF_SUCCESS);
      assert(got->min.x == want->min.x && got->min.y == want->min.y &&
             got->min.z == want->min.z && got->max.x == want->max.x &&
             got->max.y == want->max.y && got->max.z == want->max.z);
   }
}

struct update_coverage {
   uint32_t deepest;       /* level of a plan by area */
   bool uneven;            /* a job of one not at a whole level of three */
   bool top_past_levels;   /* one propagated in a small update's workgroup */
};

/* Refit nodes take eight lanes of a subgroup. Lavapipe has only four where
 * vectors are 128 bits wide, as on ARM64. */
static bool
can_update(const struct context *ctx)
{
   return ctx->subgroup_size >= 8 && ctx->subgroup_size <= 32;
}

/* Retain an updatable plan and, if the device can, update from it both ways. */
static void
check_updates(struct context *ctx, const struct tree *tree,
              const struct plan_output *out, const struct hk_agx3_plan_args *plan,
              struct update_coverage *coverage)
{
   const size_t used = ctx->used;
   struct retained saved;
   save_jobs(ctx, tree, out, plan, &saved);
   const uint32_t deepest = saved.state->deepest_level;

   if (can_update(ctx)) {
      /* hk_agx3_refit_levels() */
      const int bits = util_logbase2_ceil(tree->info.leaves);
      run_update(ctx, &saved, plan, CLAMP(bits - 6, 4, (int)HK_AGX3_REFIT_LEVELS), false);
      run_update(ctx, &saved, plan, HK_AGX3_REFIT_LEVELS, false);
      /* The first subgroup loads the counts of the levels, one per lane. */
      if (MIN2(deepest, HK_AGX3_REFIT_LEVELS - 1) < ctx->subgroup_size) {
         run_update(ctx, &saved, plan, HK_AGX3_REFIT_LEVELS, true);
         coverage->top_past_levels |= deepest >= HK_AGX3_REFIT_LEVELS;
      }
   }

   if (reference_by_area(&tree->info)) {
      coverage->deepest = MAX2(coverage->deepest, deepest);
      for (uint32_t id = saved.state->leaf_jobs; id < saved.state->job_count; ++id) {
         uint32_t depth = 0;
         for (uint32_t p = tree->parent[saved.node[id]]; p != UINT32_MAX; p = tree->parent[p])
            ++depth;
         coverage->uneven |= depth != 3 * retained_level(&saved.records[id]);
      }
   }
   free(saved.node);
   ctx->used = used;
}

/* Plan several builds as hk_cmd_build_agx3_batch_from_ir() batches them. */
static void
run_plan_batched(struct context *ctx, bool pairs,
                 const struct hk_agx3_plan_args *args, uint32_t count)
{
   struct hk_agx3_plan_batch_args push = {.count = count};
   uint32_t *ends[ARRAY_SIZE(plan_phases)], groups[ARRAY_SIZE(plan_phases)] = {0};
   uint64_t ends_gpu[ARRAY_SIZE(plan_phases)];
   memcpy(alloc_arena(ctx, count * sizeof(*args), 8, &push.tasks), args,
          count * sizeof(*args));
   for (unsigned p = 0; p < ARRAY_SIZE(plan_phases); ++p) {
      ends[p] = alloc_arena(ctx, count * sizeof(uint32_t), 4, &ends_gpu[p]);
      for (uint32_t i = 0; i < count; ++i) {
         groups[p] += (phase_threads(&args[i], plan_phases[p]) + 63u) / 64u;
         ends[p][i] = groups[p];
      }
   }

   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &begin));
   for (unsigned p = 0; p < ARRAY_SIZE(plan_phases); ++p) {
      if (!groups[p])
         continue;
      vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                        plan_phases[p] == HK_AGX3_PLAN_COLLAPSE
                           ? ctx->plan_collapse_batched
                           : pairs ? ctx->plan_pairs_batched : ctx->plan_batched);
      push.phase = plan_phases[p];
      push.group_ends = ends_gpu[p];
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
      vkCmdDispatch(ctx->cmd, groups[p], 1, 1);
      vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                           0, NULL, 0, NULL);
   }
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

/* The fused planner checks the reference on small trees; the reference then
 * checks the multi-phase planner on trees the fused one cannot hold. */
static void
test_reference(struct context *ctx)
{
   static const VkGeometryTypeKHR types[] = {
      VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      VK_GEOMETRY_TYPE_INSTANCES_KHR,
      VK_GEOMETRY_TYPE_AABBS_KHR,
   };
   static const uint32_t sizes[] = {2, 9, 47, 300, 385, 1500, 4096};
   struct tree_case cases[ARRAY_SIZE(sizes) * 3 * 4 * 4 + 12];
   uint32_t n = 0;
   for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
      for (unsigned shape = SHAPE_BALANCED; shape <= SHAPE_CHAIN; ++shape) {
         for (unsigned kind = 0; kind < 4; ++kind) {
            const struct tree_case base = {
               .leaves = shape == SHAPE_CHAIN ? MIN2(sizes[s], 700) : sizes[s],
               .shape = shape,
               .allow_update = kind & 1,
               .fast_build = kind & 2,
            };
            /* Triangles alone, in pairs, and in pairs of mixed opacity; then
             * instances or boxes. */
            for (unsigned k = 0; k < 4; ++k) {
               struct tree_case c = base;
               c.geometry_type = types[k < 3 ? 0 : 1 + (s + kind) % 2];
               c.pairs = k == 1 || k == 2;
               c.mixed_opacity = k == 2 || (k == 0 && s % 2);
               cases[n++] = c;
            }
         }
      }
   }
   for (unsigned k = 0; k < 12; ++k) {
      cases[n++] = (struct tree_case){
         .leaves = k % 4 < 2 ? 300 : 1500,
         .shape = k % 3,
         .bounds = k % 2 ? BOUNDS_POINT : BOUNDS_UNDEFINED,
         .geometry_type = types[k < 6 ? 0 : 1],
         .pairs = k < 3,
      };
   }
   assert(n <= ARRAY_SIZE(cases));

   struct tree tree;
   struct plan_output out;
   struct hk_agx3_plan_args args;
   struct update_coverage coverage = {0};
   for (uint32_t i = 0; i < n; ++i) {
      /* Updatable builds do not pair triangles. */
      const bool updates = cases[i].allow_update && !cases[i].pairs;
      ctx->used = 0;
      make_tree(ctx, &tree, &cases[i], &out, &args);
      if (args.node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES) {
         run_plan(ctx, true, cases[i].pairs, &args);
         check_plan(&tree, &out, args.node_bound, cases[i].allow_update);
         if (updates)
            check_updates(ctx, &tree, &out, &args, &coverage);
         memset(out.nodes, 0xcc, args.node_bound * sizeof(*out.nodes));
         memset(out.jobs, 0xdd, args.node_bound * sizeof(*out.jobs));
         memset(out.output_bvh, 0xee, out.output_bvh_bytes);
      }
      run_plan(ctx, false, cases[i].pairs, &args);
      check_plan(&tree, &out, args.node_bound, true);
      if (updates)
         check_updates(ctx, &tree, &out, &args, &coverage);
      free_tree(&tree);
   }
   /* Plans by area had jobs that are not whole levels of three apart, and more
    * levels than an update encodes one by one. */
   assert(coverage.uneven && coverage.deepest > 64 + HK_AGX3_REFIT_LEVELS);
   printf("Retained the jobs of plans by area of up to %u levels\n",
          coverage.deepest + 1);
   if (!can_update(ctx))
      printf("Skipped the updates from retained jobs: they need subgroups of 8 to "
             "32, not %u\n", ctx->subgroup_size);
   else if (!coverage.top_past_levels)
      printf("Skipped updates of more than %u levels in one workgroup: they need "
             "subgroups of 16, not %u\n", HK_AGX3_REFIT_LEVELS, ctx->subgroup_size);

   /* The same trees again, batched by plan program. */
   for (unsigned pairs = 0; pairs < 2; ++pairs) {
      for (uint32_t i = 0; i < n;) {
         struct tree trees[8];
         struct plan_output outs[8];
         struct hk_agx3_plan_args batch[8];
         uint32_t count = 0;
         ctx->used = 0;
         for (; i < n && count < ARRAY_SIZE(trees); ++i) {
            if (cases[i].pairs == (bool)pairs) {
               make_tree(ctx, &trees[count], &cases[i], &outs[count], &batch[count]);
               count++;
            }
         }
         if (!count)
            continue;
         run_plan_batched(ctx, pairs, batch, count);
         for (uint32_t t = 0; t < count; ++t) {
            check_plan(&trees[t], &outs[t], batch[t].node_bound, true);
            free_tree(&trees[t]);
         }
      }
   }
}

/* The terms and their order are those of the planners' half_area(): an infinite
 * extent times none is undefined. */
static float
half_area(const struct tree *tree, uint32_t index)
{
   const struct vk_aabb *box = node_bounds(tree, index);
   const float x = box->max.x - box->min.x, y = box->max.y - box->min.y,
               z = box->max.z - box->min.z;
   return x * (y + z) + y * z;
}

static bool
same_cost(float a, float b)
{
   return a == b || (isnan(a) && isnan(b));
}

struct budget_coverage {
   uint32_t solved;
   uint32_t even;      /* the even split, although others cost the same */
   uint32_t uneven;    /* the first of several others that cost the same */
   uint32_t undefined; /* the even split at an undefined cost */
};

/* The records of the solved nodes hold for each budget the cost, the levels and
 * the budgets of the children, exactly: of splits that cost the same, the even
 * one, else the one with the least for the child of the greater index. */
static void
check_forests(const struct tree *tree, const struct plan_output *out,
              struct budget_coverage *coverage)
{
   const uint32_t leaves = tree->info.leaves, nodes = leaves + tree->internal_count;
   const bool split = tree->info.geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR;
   const struct hk_agx3_plan_forest *records =
      (const struct hk_agx3_plan_forest *)out->jobs;
   float (*cost)[9] = calloc(nodes, sizeof(*cost)); /* by budget */
   uint32_t (*levels)[9] = calloc(nodes, sizeof(*levels));
   assert(cost && levels);
   for (uint32_t n = 0; n < nodes; ++n) {
      uint32_t list[8], count;
      const bool cluster = reference_cluster(tree, n, list, &count);
      const float area = half_area(tree, n);
      if (n < leaves || (cluster && !split)) {
         for (unsigned i = 1; i <= 8; ++i) {
            cost[n][i] = area;
            levels[n][i] = 1;
         }
         continue;
      }
      const uint32_t *child = tree->child[n - leaves];
      const uint32_t a = MAX2(child[0], child[1]), b = MIN2(child[0], child[1]);
      float best[9];
      uint32_t share[9], height[9];
      for (unsigned i = 2; i <= 8; ++i) {
         const uint32_t even = i / 2;
         uint32_t equal = 0;
         share[i] = even;
         best[i] = cost[a][even] + cost[b][i - even];
         for (unsigned j = 1; j < i; ++j) {
            const float c = cost[a][j] + cost[b][i - j];
            if (c < best[i]) {
               best[i] = c;
               share[i] = j;
            }
         }
         for (unsigned j = 1; j < i; ++j)
            equal += cost[a][j] + cost[b][i - j] == best[i];
         height[i] = MAX2(levels[a][share[i]], levels[b][i - share[i]]);
         coverage->undefined += isnan(best[i]);
         coverage->even += share[i] == even && equal > 1;
         coverage->uneven += share[i] != even && equal > 1;
      }

      uint32_t first = cluster ? 0 : share[8], second = cluster ? 0 : 8 - share[8];
      uint32_t first_budgets = first, second_budgets = second;
      bool native = true;
      cost[n][1] = area + (cluster ? 0.0f : best[8]);
      levels[n][1] = cluster ? 1 : height[8] + 1;
      for (unsigned i = 2; i <= 8; ++i) {
         cost[n][i] = cost[n][i - 1];
         levels[n][i] = levels[n][i - 1];
         if (cluster ? best[i] < cost[n][i] : best[i] <= cost[n][i]) {
            cost[n][i] = best[i];
            levels[n][i] = height[i];
            first = share[i];
            second = i - share[i];
            native = false;
         }
         first_budgets |= first << (4 * i - 4);
         second_budgets |= second << (4 * i - 4);
      }

      /* The flags are the planners' own: a cluster, native at a budget of 8. */
      const struct hk_agx3_plan_forest *got = &records[n];
      const uint32_t parent = MIN2(tree->parent[n], 0x3ffffffu);
      assert(got->first == (a | (cluster ? 1u << 31 : 0)));
      assert(got->parent == (parent | (native ? 1u << 31 : 0)));
      assert(got->first_budgets == first_budgets);
      assert(got->second_budgets == second_budgets);
      for (unsigned i = 1; i <= 8; ++i) {
         assert(same_cost(got->cost[i - 1], cost[n][i]));
         assert(((got->height[(i - 1) / 2] >> ((i - 1) % 2 * 16)) & 0xffff) ==
                levels[n][i]);
      }
      coverage->solved++;
      if (n == nodes - 1)
         assert(out->state->depth == levels[n][1]);
   }
   free(cost);
   free(levels);
}

/* Both families solve the budgets of every node alike, in any order of arrival,
 * ties and undefined costs included. */
static void
test_forests(struct context *ctx)
{
   static const VkGeometryTypeKHR types[] = {
      VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      VK_GEOMETRY_TYPE_INSTANCES_KHR,
      VK_GEOMETRY_TYPE_AABBS_KHR,
   };
   static const uint32_t sizes[] = {2, 9, 47, 300, 700};
   struct budget_coverage coverage = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(sizes) * 3 * 3 * 2 * 2; ++i) {
      const unsigned type = i / 4 % 3;
      const struct tree_case info = {
         .leaves = sizes[i / 36],
         .shape = i / 12 % 3,
         .geometry_type = types[type],
         .bounds = i & 1 ? BOUNDS_GRID_UNDEFINED : BOUNDS_GRID,
         .pairs = type == 0 && (i & 2),
         .mixed_opacity = type == 0 && (i & 1),
      };
      for (unsigned family = 0; family < 2; ++family) {
         struct tree tree;
         struct plan_output out;
         struct hk_agx3_plan_args args;
         ctx->used = 0;
         make_tree(ctx, &tree, &info, &out, &args);
         begin_commands(ctx);
         if (family) {
            cmd_plan_phases(ctx, info.pairs ? ctx->m5_plan_pairs : ctx->m5_plan,
                            ctx->m5_plan_collapse, &args, 3);
         } else {
            cmd_plan_phases(ctx, info.pairs ? ctx->plan_pairs : ctx->plan,
                            ctx->plan_collapse, &args, 3);
         }
         submit_commands(ctx);
         check_forests(&tree, &out, &coverage);
         free_tree(&tree);
      }
   }
   assert(coverage.even && coverage.uneven && coverage.undefined);
   printf("Checked the budgets of %u nodes: %u even and %u other splits of equal "
          "cost, %u of undefined cost\n", coverage.solved, coverage.even,
          coverage.uneven, coverage.undefined);
}

/* Above 384 instances the multi-phase planner clears the pointer table in its
 * last phase. Node encoding follows without another pass over the table, so
 * every entry has to be clear by then: the memory starts out filled. */
static void
test_unfused_instance_pointers(struct context *ctx)
{
   static const uint32_t sizes[] = {385, 1000, 4096};
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      for (unsigned fault = 0; fault < 2; ++fault) {
         ctx->used = 0;
         struct tree tree;
         struct hk_agx3_plan_args args;
         struct plan_output out;
         make_tree(ctx, &tree, &(struct tree_case){.leaves = sizes[i],
                      .geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR,
                      .shape = SHAPE_RANDOM}, &out, &args);
         assert(args.node_bound > HK_AGX3_PLAN_FUSED_MAX_NODES);
         assert(phase_threads(&args, 4) == sizes[i]);
         if (fault) {
            struct vk_ir_box_node *box =
               (struct vk_ir_box_node *)(tree.ir + args.root_offset);
            box[tree.internal_count - 1].children[0] += 16;
         }
         run_plan(ctx, false, false, &args);
         assert(!out.state->error == !fault);
         check_output_bvh(&out, sizes[i], VK_GEOMETRY_TYPE_INSTANCES_KHR);
         free_tree(&tree);
      }
   }
}

static void
test_negative_controls(struct context *ctx)
{
   /* 1. Empty tree reports HK_AGX3_PLAN_EMPTY and zero jobs. */
   {
      ctx->used = 0;
      struct hk_agx3_as_layout layout;
      assert(hk_gen1_as_layout_init(4, &layout));
      uint64_t ir_gpu, hdr_gpu;
      alloc_arena(ctx, 4096, 64, &ir_gpu);
      struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
      memset(hdr, 0, sizeof(*hdr));
      struct hk_agx3_plan_args args = {
         .intermediate_bvh = ir_gpu,
         .header = hdr_gpu,
         .root_offset = 4u * sizeof(struct vk_ir_triangle_node),
         .leaf_bound = 4,
         .node_bound = layout.node_bound,
         .slot_bound = layout.slot_bound,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      struct plan_output out;
      alloc_plan_output(ctx, &layout, 4, VK_GEOMETRY_TYPE_TRIANGLES_KHR, &out,
                        &args);
      run_plan(ctx, true, false, &args);
      assert(out.state->error == HK_AGX3_PLAN_EMPTY);
      assert(out.state->job_count == 0);
      assert(out.envelope->opaque_build_word == HK_AGX3_PLAN_EMPTY);
   }

   /* 2. node_bound > HK_AGX3_PLAN_FUSED_MAX_NODES reports HK_AGX3_PLAN_INDEX. */
   {
      ctx->used = 0;
      struct hk_agx3_as_layout layout;
      assert(hk_gen1_as_layout_init(4, &layout));
      uint64_t ir_gpu, hdr_gpu;
      alloc_arena(ctx, 4096, 64, &ir_gpu);
      struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
      memset(hdr, 0, sizeof(*hdr));
      hdr->active_leaf_count = 4;
      hdr->ir_internal_node_count = 3;
      struct hk_agx3_plan_args args = {
         .intermediate_bvh = ir_gpu,
         .header = hdr_gpu,
         .root_offset = 4u * sizeof(struct vk_ir_triangle_node),
         .leaf_bound = 4,
         .node_bound = HK_AGX3_PLAN_FUSED_MAX_NODES + 1u,
         .slot_bound = layout.slot_bound,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      struct plan_output out;
      alloc_plan_output(ctx, &layout, 4, VK_GEOMETRY_TYPE_TRIANGLES_KHR, &out,
                        &args);
      run_plan(ctx, true, false, &args);
      assert((out.state->error & HK_AGX3_PLAN_INDEX) != 0);
      assert(out.state->job_count == 0);
   }

   /* 3. Cycle in internal nodes reports HK_AGX3_PLAN_CYCLE and zero jobs. */
   {
      ctx->used = 0;
      struct hk_agx3_as_layout layout;
      assert(hk_gen1_as_layout_init(2, &layout));
      uint64_t ir_gpu, hdr_gpu;
      uint8_t *ir = alloc_arena(ctx, 4096, 64, &ir_gpu);
      struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
      memset(ir, 0, 4096);
      memset(hdr, 0, sizeof(*hdr));
      const uint32_t root_off = 2u * sizeof(struct vk_ir_triangle_node);
      hdr->active_leaf_count = 2;
      hdr->ir_internal_node_count = 1;
      struct vk_ir_box_node *box = (struct vk_ir_box_node *)(ir + root_off);
      box->children[0] = pack_ir_id(root_off, vk_ir_node_internal);
      box->children[1] = VK_BVH_INVALID_NODE;
      struct hk_agx3_plan_args args = {
         .intermediate_bvh = ir_gpu,
         .header = hdr_gpu,
         .root_offset = root_off,
         .leaf_bound = 2,
         .node_bound = layout.node_bound,
         .slot_bound = layout.slot_bound,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      struct plan_output out;
      alloc_plan_output(ctx, &layout, 2, VK_GEOMETRY_TYPE_TRIANGLES_KHR, &out,
                        &args);
      run_plan(ctx, true, false, &args);
      assert((out.state->error & HK_AGX3_PLAN_CYCLE) != 0);
      assert(out.state->job_count == 0);
      for (unsigned pairs = 0; pairs < 2; ++pairs) {
         run_plan(ctx, false, pairs, &args);
         assert(out.state->error != 0);
         assert(out.state->job_count == 0 && out.dispatch[0] == 0);
      }
   }

   /* 4. The multi-phase planner rejects malformed trees: a reference out of
    * range, a misaligned one, one of another type, a child with two parents,
    * an internal node with one internal child, one outside the tree, and a
    * cycle outside the tree. */
   for (unsigned fault = 0; fault < 7; ++fault) {
      for (unsigned variant = 0; variant < 6; ++variant) {
         const bool pairs = variant & 1;
         ctx->used = 0;
         const uint32_t leaves = 400;
         struct tree tree;
         struct hk_agx3_plan_args args;
         struct plan_output out;
         make_tree(ctx, &tree, &(struct tree_case){.leaves = leaves,
                      .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                      .shape = SHAPE_BALANCED, .pairs = pairs,
                      .allow_update = variant >> 1,
                      .fast_build = variant >> 1 == 2}, &out, &args);
         struct vk_ir_box_node *box =
            (struct vk_ir_box_node *)(tree.ir + args.root_offset);
         struct vk_ir_box_node *root = &box[tree.internal_count - 1];
         uint32_t expected = HK_AGX3_PLAN_INDEX;
         switch (fault) {
         case 0:
            root->children[1] = pack_ir_id(
               args.root_offset + (uint32_t)sizeof(*box) * tree.internal_count,
               vk_ir_node_internal);
            break;
         case 1:
            root->children[0] += 16;
            break;
         case 2:
            root->children[0] = pack_ir_id(0, vk_ir_node_instance);
            break;
         case 3:
            root->children[0] = root->children[1];
            expected = HK_AGX3_PLAN_SHAPE;
            break;
         case 4:
            /* An internal node with one child that is not a leaf. */
            root->children[0] = VK_BVH_INVALID_NODE;
            break;
         case 5:
         case 6: {
            uint32_t orphan = 0, records[8], count;
            while (reference_cluster(&tree, leaves + orphan, records, &count) ||
                   !reference_cluster(&tree, tree.child[orphan][0], records, &count) ||
                   !reference_cluster(&tree, tree.child[orphan][1], records, &count))
               ++orphan;
            uint32_t parent = orphan + 1;
            while (tree.child[parent][0] != leaves + orphan &&
                   tree.child[parent][1] != leaves + orphan)
               ++parent;
            uint32_t *link =
               &box[parent].children[tree.child[parent][1] == leaves + orphan];
            /* A node over two leaves gives one up to the orphan's parent, and
             * takes the orphan for it (a cycle) or nothing. */
            uint32_t node = orphan;
            while (tree.child[node][0] >= leaves || tree.child[node][1] >= leaves)
               node = tree.child[node][tree.child[node][0] < leaves] - leaves;
            const uint32_t leaf = box[node].children[0];
            if (fault == 6)
               expected = HK_AGX3_PLAN_CYCLE;
            box[node].children[0] = fault == 6 ? *link : VK_BVH_INVALID_NODE;
            *link = leaf;
            break;
         }
         }
         run_plan(ctx, false, pairs, &args);
         assert((out.state->error & expected) != 0);
         assert(out.state->job_count == 0 && out.dispatch[0] == 0);
         free_tree(&tree);
      }
   }
}

static void
run_single(struct context *ctx, VkPipeline pipeline, const void *push,
           uint32_t push_size)
{
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &begin));
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      push_size, push);
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

/* The envelope that a build writes around its nodes, and the one that a refit
 * of the same structure writes in its single top pass. `inverse` holds the
 * bits of one over the area sum of the bounds, or 0 for bounds that both give
 * a header that is never hit. */
static void
check_envelope(struct context *ctx, VkGeometryTypeKHR type, struct vk_aabb box,
               uint32_t inverse)
{
   enum { END_SLOT = 9, LEAVES = 5, PRIMITIVES = 4, JOBS = 1, DEPTH = 1 };
   const bool instances = type == VK_GEOMETRY_TYPE_INSTANCES_KHR;
   const uint32_t tail = END_SLOT * 64;
   const uint32_t pointers = instances ? tail + LEAVES * 64 : tail;
   const uint32_t descriptor = instances ? pointers + LEAVES * 16 : tail;
   const uint32_t bytes = descriptor + 184 + 64;
   const uint32_t want_status = inverse             ? HK_AGX3_LEAF_SUCCESS
                                : isfinite(box.min.x) ? HK_AGX3_LEAF_RANGE
                                                      : HK_AGX3_LEAF_NONFINITE;

   ctx->used = 0;
   uint64_t image_gpu, node_gpu, box_gpu, job_gpu, status_gpu, state_gpu, refit_gpu;
   uint64_t header_gpu;
   uint32_t *image = alloc_arena(ctx, bytes, 1024, &image_gpu);
   struct vk_ir_node *node = alloc_arena(ctx, sizeof(*node), 64, &node_gpu);
   struct vk_aabb *bounds = alloc_arena(ctx, sizeof(*bounds), 64, &box_gpu);
   struct hk_agx3_envelope_job *job = alloc_arena(ctx, sizeof(*job), 64, &job_gpu);
   uint32_t *status = alloc_arena(ctx, 4, 64, &status_gpu);
   struct hk_agx3_retained_state *state =
      alloc_arena(ctx, HK_AGX3_RETAINED_BYTES(JOBS, LEAVES), 64, &state_gpu);
   struct hk_agx3_refit_state *refit = alloc_arena(ctx, sizeof(*refit), 64, &refit_gpu);
   struct vk_ir_header *header = alloc_arena(ctx, sizeof(*header), 64, &header_gpu);
   uint32_t built[512];
   assert(bytes <= sizeof(built));

   node->aabb = *bounds = box;
   *job = (struct hk_agx3_envelope_job){
      .bounds = node_gpu, .output_bvh = image_gpu, .end_slot = END_SLOT,
      .primitive_count = PRIMITIVES, .node_count = JOBS, .depth = DEPTH,
      .resource_id = 9, .geometry_type = type, .leaf_bound = LEAVES,
   };
   memset(state, 0, HK_AGX3_RETAINED_BYTES(JOBS, LEAVES));
   *state = (struct hk_agx3_retained_state){
      .job_count = JOBS, .end_slot = END_SLOT, .depth = DEPTH,
      .active_leaves = PRIMITIVES, .leaf_jobs = JOBS,
   };
   *refit = (struct hk_agx3_refit_state){
      .job_count = JOBS, .retained = state_gpu, .end_slot = END_SLOT,
   };

   /* An update that generates no leaves does not count them in its header. The
    * pass ignores the count, but the driver always passes a header, and
    * Lavapipe loads the count even so. */
   memset(header, 0, sizeof(*header));

   const struct hk_agx3_envelope_args build_args = {
      .jobs = job_gpu, .status = status_gpu, .job_count = 1,
      /* The header byte of a structure that can be updated, and no instance
       * pointers to clear: what a refit writes. */
      .reserved = 2, .refit = 1,
   };
   const struct hk_agx3_refit_top_args refit_args = {
      .refit = refit_gpu, .bounds = box_gpu, .output_bvh = image_gpu,
      .envelope_status = status_gpu, .header = header_gpu, .leaf_bound = LEAVES,
      .node_bound = JOBS, .resource_id = 9, .geometry_type = type,
      .flags = HK_AGX3_REFIT_TOP_NO_LEAVES,
   };
   for (unsigned pass = 0; pass < 2; ++pass) {
      memset(image, 0xee, bytes);
      *status = UINT32_MAX;
      if (pass == 0)
         run_single(ctx, ctx->envelope, &build_args, sizeof(build_args));
      else
         run_single(ctx, ctx->refit_top, &refit_args, sizeof(refit_args));
      if (*status != want_status)
         fprintf(stderr, "%s envelope of (%g %g %g)-(%g %g %g): status %u, not %u\n",
                 pass ? "refit" : "build", box.min.x, box.min.y, box.min.z,
                 box.max.x, box.max.y, box.max.z, *status, want_status);
      assert(*status == want_status);
      if (pass == 0)
         memcpy(built, image, bytes);
      assert(memcmp(built, image, bytes) == 0);
   }

   if (!inverse) {
      /* NaN bounds and no readiness, but the size and offsets of the image. The
       * descriptor counts no primitives, and the rest of it is not written. */
      const uint32_t nan = 0x7fc00000;
      const uint32_t want_header[32] = {
         instances ? 0x8200f032 : 0x2200f032, 0x08000000, descriptor + 184, 0,
         nan, nan, nan, nan, nan, nan, tail, 0, descriptor, 0, descriptor, 0,
         pointers, 0, tail, 0, image_gpu, image_gpu >> 32, tail, 0, 0, 0, 0, 0,
         9, 0, instances ? 0x41d00000 : 0, 0x01000000,
      };
      uint32_t want[ARRAY_SIZE(built)];
      memset(want, 0xee, sizeof(want));
      memcpy(&want[64 / 4], want_header, sizeof(want_header));
      want[descriptor / 4] = 0;
      for (uint32_t i = 0; i < bytes / 4; ++i) {
         if (image[i] != want[i])
            fprintf(stderr, "refused envelope word %u: %08x, not %08x\n", i,
                    image[i], want[i]);
         assert(image[i] == want[i]);
      }
      return;
   }
   /* The header is at byte 64, its bounds at byte 16 of it. */
   struct vk_aabb bound;
   memcpy(&bound, &image[(64 + 16) / 4], sizeof(bound));
   if (box.min.x == box.max.x) { /* a flat axis is padded */
      assert(isfinite(bound.min.x) && isfinite(bound.max.x));
      assert(bound.min.x < bound.max.x);
      assert(bound.min.x <= box.min.x && bound.max.x >= box.max.x);
      bound.min.x = bound.max.x = box.min.x;
   }
   assert(memcmp(&bound, &box, sizeof(box)) == 0);
   if (image[descriptor / 4 + 27] != inverse)
      fprintf(stderr, "envelope of (%g ..)-(%g ..): inverse area %08x, not %08x\n",
              box.min.x, box.max.x, image[descriptor / 4 + 27], inverse);
   assert(image[descriptor / 4 + 27] == inverse);
}

static struct vk_aabb
cube(float half)
{
   return (struct vk_aabb){{-half, -half, -half}, {half, half, half}};
}

/* Bounds that fit the nodes build, also where their area sum leaves the range
 * of float32: the sum is clamped to the closest normal value. */
static void
test_envelope(struct context *ctx, VkGeometryTypeKHR type)
{
   const uint32_t largest = 0x00200000; /* 1 / FLT_MAX */
   const uint32_t smallest = 0x7e800000; /* 1 / FLT_MIN */
   const struct vk_aabb flat = {{0, -1e20f, -1e20f}, {0, 1e20f, 1e20f}};
   /* The last 256 floats up to FLT_MAX leave no room to pad a plane upwards. It
    * is padded downwards instead, to the same thickness as the planes before it,
    * 2^112. From -0x1.fe0002p127 down, no node origin is as low as the plane. */
   static const struct {
      float x;
      uint32_t inverse;
   } planes[] = {
      {0x1.fffcp127f, 0x06800000}, {0x1.fffdfep127f, 0x06800000},
      {0x1.fffep127f, 0x06800000}, {FLT_MAX, 0x06800000},
      {-0x1.fep127f, 0x06808081}, {-0x1.fe0002p127f, 0}, {-0x1.fffep127f, 0},
      {-FLT_MAX, 0}, {INFINITY, 0}, {-INFINITY, 0}, {NAN, 0},
   };

   check_envelope(ctx, type, (struct vk_aabb){{-1, 2, 3}, {1, 4, 5}}, 0x3daaaaab);
   check_envelope(ctx, type, cube(1e18f), 0x01e2dadd);
   check_envelope(ctx, type, cube(5e18f), 0x00244bfa);
   check_envelope(ctx, type, cube(1e19f), largest);
   check_envelope(ctx, type, cube(1e20f), largest);
   check_envelope(ctx, type, cube(1e38f), largest);
   check_envelope(ctx, type, flat, largest);
   check_envelope(ctx, type, cube(1e-20f), smallest);
   check_envelope(ctx, type, cube(1e-30f), smallest);
   check_envelope(ctx, type, cube(FLT_MAX / 2), 0); /* from its rounded origin */
   check_envelope(ctx, type, cube(FLT_MAX), 0);
   for (unsigned i = 0; i < ARRAY_SIZE(planes); ++i) {
      const float x = planes[i].x;
      check_envelope(ctx, type, (struct vk_aabb){{x, -1, -1}, {x, 1, 1}},
                     planes[i].inverse);
   }
}

/* All four inner-node encoding sites in agx3_refit.comp (refit_inner,
 * refit_propagate, refit_top level loop, and refit_top propagate_top) must
 * bump exponent.x on top-level far nodes where node_hi + slack > last, and
 * must not overflow at e = 249 / FLT_MAX. */
static void
test_refit_far_one_sided(struct context *ctx)
{
   if (!can_update(ctx))
      return;

   enum { JOBS = 3, LEAVES = 2, END_SLOT = 9 };
   const VkGeometryTypeKHR types[2] = {
      VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      VK_GEOMETRY_TYPE_INSTANCES_KHR,
   };
   static const struct {
      struct vk_aabb leaves[2];
      float expect_base_x;
      uint32_t plain_exp_x;
      uint32_t inst_exp_x;
      uint32_t plain_qhi_x;
      uint32_t inst_qhi_x;
   } cases[] = {
      {
         /* One-sided far-negative instance + near box at last = 0. */
         .leaves = {
            {{-133000048.0f, 0.0f, 0.0f}, {-952.0f, 10.0f, 10.0f}},
            {{-10.0f, 10.0f, 0.0f}, {0.0f, 20.0f, 10.0f}},
         },
         .expect_base_x = -133169152.0f,
         .plain_exp_x = 147u,
         .inst_exp_x = 148u,
         .plain_qhi_x = 127u,
         .inst_qhi_x = 64u,
      },
      {
         /* FLT_MAX upper bound at e = 249 (last = +inf): no overflow. */
         .leaves = {
            {{0x1.fep120f, 0.0f, 0.0f}, {0x1p121f, 10.0f, 10.0f}},
            {{0x1.ep127f, 0.0f, 0.0f}, {FLT_MAX, 10.0f, 10.0f}},
         },
         .expect_base_x = 0x1.fep120f,
         .plain_exp_x = 249u,
         .inst_exp_x = 249u,
         .plain_qhi_x = 64u,
         .inst_qhi_x = 64u,
      },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      for (unsigned t = 0; t < 2; ++t) {
         const bool instances = types[t] == VK_GEOMETRY_TYPE_INSTANCES_KHR;
         const uint32_t want_exp = instances ? cases[c].inst_exp_x : cases[c].plain_exp_x;
         const uint32_t want_qhi = instances ? cases[c].inst_qhi_x : cases[c].plain_qhi_x;

         for (unsigned mode = 0; mode < 4; ++mode) {
            /* mode 0: refit_inner, 1: refit_propagate,
             * mode 2: refit_top (level loop), 3: refit_top (propagate_top) */
            const bool deep = mode == 3;
            if (deep && ctx->subgroup_size < HK_AGX3_REFIT_LEVELS)
               continue;
            const uint32_t inner_level = deep ? HK_AGX3_REFIT_LEVELS : 0u;
            ctx->used = 0;

            uint64_t retained_gpu, refit_gpu, counters_gpu, bounds_gpu, status_gpu;
            uint64_t image_gpu, header_gpu;
            uint8_t *retained = alloc_arena(ctx, HK_AGX3_RETAINED_BYTES(JOBS, LEAVES),
                                            64, &retained_gpu);
            struct hk_agx3_refit_state *refit =
               alloc_arena(ctx, sizeof(*refit), 64, &refit_gpu);
            uint32_t *counters =
               alloc_arena(ctx, JOBS * sizeof(*counters), 64, &counters_gpu);
            struct vk_aabb *bounds =
               alloc_arena(ctx, JOBS * sizeof(*bounds), 64, &bounds_gpu);
            uint32_t *status =
               alloc_arena(ctx, (JOBS + 1) * sizeof(*status), 64, &status_gpu);
            uint64_t *image = alloc_arena(ctx, 2048, 1024, &image_gpu);
            struct vk_ir_header *header =
               alloc_arena(ctx, sizeof(*header), 64, &header_gpu);

            memset(retained, 0, HK_AGX3_RETAINED_BYTES(JOBS, LEAVES));
            memset(counters, 0, JOBS * sizeof(*counters));
            memset(bounds, 0xff, JOBS * sizeof(*bounds));
            memset(status, 0xff, (JOBS + 1) * sizeof(*status));
            memset(image, 0xee, 2048);
            memset(header, 0, sizeof(*header));
            header->active_leaf_count = LEAVES;

            struct hk_agx3_retained_state *saved =
               (struct hk_agx3_retained_state *)retained;
            *saved = (struct hk_agx3_retained_state){
               .job_count = JOBS,
               .root_job = 2u,
               .end_slot = END_SLOT,
               .depth = 2u,
               .deepest_level = inner_level,
               .active_leaves = LEAVES,
               .leaf_jobs = 2u,
               .inner_jobs = 1u,
            };
            struct hk_agx3_retained_job *records =
               (struct hk_agx3_retained_job *)(retained + HK_AGX3_RETAINED_STATE_BYTES);
            const uint32_t leaf_kind =
               instances ? HK_AGX3_NODE_INSTANCES : HK_AGX3_NODE_LEAF;
            for (uint32_t i = 0; i < 2; ++i) {
               records[i] = (struct hk_agx3_retained_job){
                  .root_slot = 3u + i,
                  .child_slot = 5u + i,
                  .kind_count = 1u | (leaf_kind << 4),
                  .first = i,
                  .parent = 2u,
                  .position = i,
               };
               bounds[i] = cases[c].leaves[i];
            }
            records[2] = (struct hk_agx3_retained_job){
               .root_slot = 0u,
               .child_slot = 3u,
               .kind_count = 2u | (HK_AGX3_NODE_INNER << 4) | (inner_level << 8),
               .first = 0u,
               .parent = UINT32_MAX,
               .position = 2u,
            };
            uint32_t *table =
               (uint32_t *)(retained + HK_AGX3_RETAINED_LEVELS(JOBS, LEAVES));
            if (!deep) {
               table[0] = 1u;
               table[HK_AGX3_REFIT_LEVELS * 2u] = 2u;
            }
            *refit = (struct hk_agx3_refit_state){
               .job_count = JOBS,
               .retained = retained_gpu,
               .end_slot = END_SLOT,
               .leaf_bound = LEAVES,
            };

            if (mode == 0 || mode == 1) {
               const struct hk_agx3_refit_args args = {
                  .retained = retained_gpu,
                  .header = header_gpu,
                  .refit = refit_gpu,
                  .counters = counters_gpu,
                  .bounds = bounds_gpu,
                  .output_bvh = image_gpu,
                  .leaf_bound = LEAVES,
                  .node_bound = JOBS,
                  .phase = mode == 0 ? HK_AGX3_REFIT_INNER : HK_AGX3_REFIT_PROPAGATE,
                  .geometry_type = types[t],
                  .status = status_gpu,
                  .level = 0u,
               };
               run_refit(ctx, mode == 0 ? ctx->refit_inner : ctx->refit_propagate,
                         &args, sizeof(args), 1);
            } else {
               const struct hk_agx3_refit_top_args top_args = {
                  .refit = refit_gpu,
                  .counters = counters_gpu,
                  .bounds = bounds_gpu,
                  .output_bvh = image_gpu,
                  .status = status_gpu,
                  .envelope_status = status_gpu + JOBS * sizeof(*status),
                  .header = header_gpu,
                  .leaf_bound = LEAVES,
                  .node_bound = JOBS,
                  .resource_id = 9u,
                  .geometry_type = types[t],
                  .top_levels = deep ? HK_AGX3_REFIT_LEVELS : 1u,
                  .flags = HK_AGX3_REFIT_TOP_NO_LEAVES,
               };
               run_refit(ctx, ctx->refit_top, &top_args, sizeof(top_args), 1);
               assert(status[JOBS] == HK_AGX3_LEAF_SUCCESS);
            }

            assert(status[2] == HK_AGX3_LEAF_SUCCESS);
            const uint32_t exp_x = (uint32_t)((image[0] >> 8) & 0xffu);
            const uint32_t base_x_bits = (uint32_t)((image[1] & 0xffffu) << 16);
            const uint32_t qhi_x = (uint32_t)((image[1] >> 36) & 127u);
            float base_x;
            memcpy(&base_x, &base_x_bits, sizeof(base_x));
            assert(base_x == cases[c].expect_base_x);
            assert(exp_x == want_exp);
            assert(qhi_x == want_qhi);
         }
      }
   }
}

/* G15 records-first ALLOW_UPDATE builds omit QTB slots from triangle leaves in
 * both the fused and multi-phase planners, saving ceil(child_count / 4) slots
 * per leaf cluster while keeping pure leaf+inner topology (zero mixed nodes)
 * for retained direct refit compatibility. */
static void
test_records_first_no_qtb(struct context *ctx)
{
   const uint32_t sizes[] = {1, 2, 8, 33, 256};
   for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
      const uint32_t leaf_count = sizes[s];
      for (unsigned mixed = 0; mixed < 2; ++mixed) {
         ctx->used = 0;
         struct hk_agx3_as_layout qtb_layout, noqtb_layout;
         assert(hk_gen1_as_layout_init(leaf_count, &qtb_layout));
         assert(hk_gen1_as_layout_init_no_qtb(leaf_count, true, &noqtb_layout));

         const size_t ir_bytes =
            (size_t)leaf_count * sizeof(struct vk_ir_instance_node) +
            (size_t)(leaf_count + 1) * sizeof(struct vk_ir_box_node) + 256u;
         uint64_t ir_gpu, hdr_gpu;
         uint8_t *ir = alloc_arena(ctx, ir_bytes, 64, &ir_gpu);
         struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
         memset(ir, 0, ir_bytes);
         memset(hdr, 0, sizeof(*hdr));

         uint32_t root_off = 0;
         const uint32_t internal_count = build_binary_ir(
            ir, leaf_count, VK_GEOMETRY_TYPE_TRIANGLES_KHR, mixed != 0, false,
            &root_off);
         hdr->active_leaf_count = leaf_count;
         hdr->ir_internal_node_count = internal_count;

         struct hk_agx3_plan_args base = {
            .intermediate_bvh = ir_gpu,
            .header = hdr_gpu,
            .root_offset = root_off,
            .leaf_bound = leaf_count,
            .node_bound = noqtb_layout.node_bound,
            .slot_bound = noqtb_layout.slot_bound,
            .resource_id = 7,
            .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
            .homogeneous_opacity = mixed ? 0u : 1u,
            .records_first = 1u,
         };

         struct plan_output qtb_out, ref_out, fused_out;
         struct hk_agx3_plan_args qtb_args = base;
         qtb_args.slot_bound = qtb_layout.slot_bound;
         qtb_args.records_first = 0u;
         struct hk_agx3_plan_args ref_args = base;
         struct hk_agx3_plan_args fused_args = base;
         alloc_plan_output(ctx, &qtb_layout, leaf_count,
                           VK_GEOMETRY_TYPE_TRIANGLES_KHR, &qtb_out, &qtb_args);
         alloc_plan_output(ctx, &noqtb_layout, leaf_count,
                           VK_GEOMETRY_TYPE_TRIANGLES_KHR, &ref_out, &ref_args);
         alloc_plan_output(ctx, &noqtb_layout, leaf_count,
                           VK_GEOMETRY_TYPE_TRIANGLES_KHR, &fused_out,
                           &fused_args);

         run_plan(ctx, false, false, &qtb_args);
         run_plan(ctx, false, false, &ref_args);
         run_plan(ctx, true, false, &fused_args);

         assert(qtb_out.state->error == 0 && ref_out.state->error == 0 &&
                fused_out.state->error == 0);
         assert(ref_out.state->job_count == qtb_out.state->job_count &&
                fused_out.state->job_count == qtb_out.state->job_count);
         assert(ref_out.state->next_slot == fused_out.state->next_slot);
         assert(ref_out.state->next_slot <= noqtb_layout.slot_bound);

         uint32_t saved_qtb_slots = 0;
         bool *used = calloc(noqtb_layout.slot_bound, sizeof(bool));
         assert(used);
         for (uint32_t j = 0; j < ref_out.state->job_count; ++j) {
            const struct hk_agx3_leaf_job *job = &ref_out.jobs[j];
            assert(job->node_kind != HK_AGX3_NODE_MIXED);
            assert(fused_out.jobs[j].node_kind != HK_AGX3_NODE_MIXED);
            if (job->node_kind == HK_AGX3_NODE_LEAF)
               saved_qtb_slots += (job->child_count + 3u) / 4u;
            assert(job->child_slot >= 3u &&
                   job->child_slot + job->child_count <= ref_out.state->next_slot);
            for (uint32_t c = 0; c < job->child_count; ++c) {
               assert(!used[job->child_slot + c]);
               used[job->child_slot + c] = true;
            }
         }
         free(used);
         assert(saved_qtb_slots > 0);
         assert(qtb_out.state->next_slot ==
                ref_out.state->next_slot + saved_qtb_slots);
      }
   }
}

static void
run_leaf_encoder(struct context *ctx, VkPipeline pipe,
                 const struct hk_agx3_leaf_args *args, uint32_t job_count)
{
   begin_commands(ctx);
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(*args), args);
   vkCmdDispatch(ctx->cmd,
                 (job_count + HK_AGX3_NODE_JOBS_PER_GROUP - 1u) /
                    HK_AGX3_NODE_JOBS_PER_GROUP,
                 1, 1);
   submit_commands(ctx);
}

static void
decode_gen1_node_box(const uint64_t words[8], uint32_t lane,
                     struct vk_aabb *out_box, uint32_t *out_low,
                     uint32_t *out_high)
{
   const uint32_t w0 = (uint32_t)words[0];
   const uint32_t w4 = (uint32_t)words[4];
   float base[3];
   uint32_t exp[3];
   for (unsigned a = 0; a < 3; ++a) {
      const uint32_t bits = ((uint32_t)words[1 + a] & 0xffffu) << 16;
      memcpy(&base[a], &bits, sizeof(float));
   }
   exp[0] = (w0 >> 8) & 0xffu;
   exp[1] = (w4 >> 8) & 0xffu;
   exp[2] = w4 & 0xffu;

   const uint32_t lo_w = (uint32_t)words[lane];
   const uint32_t hi_w = (uint32_t)(words[lane] >> 32);
   *out_low = (lo_w >> 16) & 15u;
   *out_high = (lo_w >> 20) & 3u;

   const uint32_t lq[3] = {
      (hi_w >> 25) & 127u,
      (hi_w >> 18) & 127u,
      (hi_w >> 11) & 127u,
   };
   const uint32_t hq[3] = {
      (hi_w >> 4) & 127u,
      ((lo_w >> 29) & 7u) | ((hi_w & 15u) << 3),
      (lo_w >> 22) & 127u,
   };
   float mins[3], maxs[3];
   for (unsigned a = 0; a < 3; ++a) {
      float step;
      const uint32_t sbits = exp[a] << 23;
      memcpy(&step, &sbits, sizeof(float));
      mins[a] = base[a] + (float)lq[a] * step;
      maxs[a] = base[a] + (float)hq[a] * step;
   }
   out_box->min.x = mins[0];
   out_box->min.y = mins[1];
   out_box->min.z = mins[2];
   out_box->max.x = maxs[0];
   out_box->max.y = maxs[1];
   out_box->max.z = maxs[2];
}

static bool
aabb_encloses(const struct vk_aabb *outer, const struct vk_aabb *inner)
{
   return outer->min.x <= inner->min.x && outer->min.y <= inner->min.y &&
          outer->min.z <= inner->min.z && outer->max.x >= inner->max.x &&
          outer->max.y >= inner->max.y && outer->max.z >= inner->max.z;
}

static uint32_t
job_total_children_mixed(const struct hk_agx3_leaf_job *j, uint32_t *out_inner,
                         uint32_t *out_leaf)
{
   if (j->node_kind == HK_AGX3_NODE_MIXED) {
      const uint32_t ic = HK_AGX3_MIXED_INNER_COUNT(j->child_count);
      const uint32_t lc = HK_AGX3_MIXED_LEAF_COUNT(j->child_count);
      assert(ic >= 1u && lc >= 1u && ic + lc <= 8u);
      assert((j->child_count & ~0x3fu) == 0u);
      if (out_inner)
         *out_inner = ic;
      if (out_leaf)
         *out_leaf = lc;
      return ic + lc;
   }
   assert(j->child_count >= 1u && j->child_count <= 8u);
   if (out_inner)
      *out_inner = j->node_kind == HK_AGX3_NODE_INNER ? j->child_count : 0u;
   if (out_leaf)
      *out_leaf = j->node_kind == HK_AGX3_NODE_LEAF ? j->child_count : 0u;
   return j->child_count;
}

static void
verify_isomorphic_mixed(const struct hk_agx3_leaf_job *ref_jobs,
                        const struct hk_agx3_leaf_job *got_jobs,
                        uint32_t job_count, uint32_t ref_idx, uint32_t got_idx,
                        bool *ref_seen, bool *got_seen, bool *slot_used,
                        uint32_t slot_bound)
{
   assert(!ref_seen[ref_idx] && !got_seen[got_idx]);
   ref_seen[ref_idx] = true;
   got_seen[got_idx] = true;

   const struct hk_agx3_leaf_job *r = &ref_jobs[ref_idx];
   const struct hk_agx3_leaf_job *g = &got_jobs[got_idx];
   assert(r->node_kind == g->node_kind);
   assert(r->child_count == g->child_count);

   uint32_t inner = 0, leaf = 0;
   const uint32_t total = job_total_children_mixed(g, &inner, &leaf);
   assert(g->child_slot >= 3u && g->child_slot + total <= slot_bound);
   for (uint32_t s = 0; s < total; ++s) {
      assert(!slot_used[g->child_slot + s]);
      slot_used[g->child_slot + s] = true;
   }

   for (uint32_t c = 0; c < total; ++c) {
      assert(r->triangle_offsets[c] == g->triangle_offsets[c]);
      if (c < inner) {
         const uint32_t rc =
            find_job_by_root_slot(ref_jobs, job_count, r->child_slot + c);
         const uint32_t gc =
            find_job_by_root_slot(got_jobs, job_count, g->child_slot + c);
         verify_isomorphic_mixed(ref_jobs, got_jobs, job_count, rc, gc,
                                 ref_seen, got_seen, slot_used, slot_bound);
      }
   }
}

/* Walk a materialized Gen1 binary BVH8 (records-first, with mixed nodes) from
 * `slot` (relative to `slot_bias`), verifying hardware header encoding, child
 * slots, opacity homogeneity on every leaf/mixed node, quantized AABB
 * enclosure, and exact 1-to-1 coverage of every source triangle. */
struct walk_state {
   const uint8_t *bvh;
   const uint8_t *ir;
   uint32_t slot_count;
   uint32_t slot_bias;
   uint32_t leaf_count;
   bool paired;
   bool *tri_seen;
   uint32_t *tri_count;
   uint32_t mixed_nodes;
   uint32_t pure_leaf_nodes;
   uint32_t pure_inner_nodes;
};

static struct vk_aabb
walk_gen1_bvh(struct walk_state *st, uint32_t slot, uint32_t depth)
{
   assert(depth <= 64u);
   assert(slot < st->slot_count);
   uint64_t words[8];
   memcpy(words, st->bvh + (size_t)slot * 64u, 64u);

   const uint32_t w0 = (uint32_t)words[0];
   const uint32_t w7 = (uint32_t)words[7];
   assert(libagx_gen1_as_is_node(w0));
   const uint32_t marker = w0 & 0xffu;
   const uint32_t ctrl = w7 & 0x3fu;
   const uint32_t child_slot_raw =
      (((uint32_t)words[5] & 0xffffu) << 16) | ((uint32_t)words[6] & 0xffffu);
   assert(child_slot_raw >= st->slot_bias);
   const uint32_t child_slot = child_slot_raw - st->slot_bias;

   uint32_t inner = 0, leaves = 0;
   if (ctrl == 0x00u) {
      inner = 8u;
   } else if (ctrl == 0x3fu) {
      leaves = 8u;
   } else {
      inner = ctrl & 7u;
      leaves = (ctrl >> 3) & 7u;
   }
   const uint32_t total = inner + leaves;
   assert(total >= 1u && total <= 8u);
   assert(child_slot >= 3u && child_slot + total <= st->slot_count);

   if (inner > 0 && leaves > 0) {
      assert(marker == 0xa2u); /* capacity = 1 */
      assert((w7 & 0xe0c0u) == 0x40c0u);
      st->mixed_nodes++;
   } else if (leaves > 0) {
      const uint32_t cap = leaves < 4u ? leaves : 4u;
      assert(marker == (0xa0u | (cap << 1)));
      assert((w7 & 0xe0c0u) == 0x40c0u);
      st->pure_leaf_nodes++;
   } else {
      assert(marker == 0xa0u);
      assert((w7 & 0xffc0u) == 0x1f00u);
      st->pure_inner_nodes++;
   }
   const uint32_t node_tri_type = (w7 >> 8) & 0x1fu;

   struct vk_aabb subtree = {
      .min = {FLT_MAX, FLT_MAX, FLT_MAX},
      .max = {-FLT_MAX, -FLT_MAX, -FLT_MAX},
   };
   for (uint32_t lane = 0; lane < 8u; ++lane) {
      struct vk_aabb box;
      uint32_t low = 0, high = 0;
      decode_gen1_node_box(words, lane, &box, &low, &high);
      if (lane >= total) {
         assert(low == 0u && high == 0u);
         assert((words[lane] >> 32) == 0u);
         continue;
      }
      if (lane < inner) {
         assert(low == 0u && high == 0u);
         struct vk_aabb child_box =
            walk_gen1_bvh(st, child_slot + lane, depth + 1u);
         assert(aabb_encloses(&box, &child_box));
         include_bounds(&subtree, &child_box);
      } else {
         const uint32_t k = lane - inner;
         assert(low == k && high == 1u);
         uint32_t rec[16];
         memcpy(rec, st->bvh + (size_t)(child_slot + lane) * 64u, 64u);
         assert(!libagx_gen1_as_is_node(rec[0]));
         const uint32_t rec_type = rec[0] & 0x1fu;
         assert(rec_type == 8u || rec_type == 16u);
         assert(rec_type == node_tri_type);
         assert((rec[0] & ~0x1fu) == 0x40u);

         const uint32_t p0 = rec[14] & 0x3fffffffu;
         const uint32_t p1 = rec[15] & 0x3fffffffu;
         assert(p0 < st->leaf_count && p1 < st->leaf_count);
         const uint32_t prims[2] = {p0, p1};
         const uint32_t nprims = (p1 != p0) ? 2u : 1u;
         if (!st->paired)
            assert(nprims == 1u);
         struct vk_aabb rec_box = {
            .min = {FLT_MAX, FLT_MAX, FLT_MAX},
            .max = {-FLT_MAX, -FLT_MAX, -FLT_MAX},
         };
         for (uint32_t pi = 0; pi < nprims; ++pi) {
            const uint32_t pid = prims[pi];
            assert(!st->tri_seen[pid]);
            st->tri_seen[pid] = true;
            (*st->tri_count)++;
            const struct vk_ir_triangle_node *src_tri =
               (const struct vk_ir_triangle_node *)(st->ir +
                                                    (size_t)pid *
                                                       sizeof(*src_tri));
            assert(src_tri->triangle_id == pid);
            const bool src_opaque =
               (src_tri->geometry_id_and_flags & VK_GEOMETRY_OPAQUE) != 0;
            assert(rec_type == (src_opaque ? 8u : 16u));
            include_bounds(&rec_box, &src_tri->base.aabb);
         }
         assert(aabb_encloses(&box, &rec_box));
         include_bounds(&subtree, &rec_box);
      }
   }
   return subtree;
}

/* Build an unbalanced architectural-style binary IR tree where individual large
 * wall triangles sit high in the tree next to deeper dense clusters. */
static uint32_t
build_skewed_ir(uint8_t *ir_base, uint32_t leaf_count, bool mixed_opacity,
                uint32_t *out_root_offset)
{
   const uint32_t stride = sizeof(struct vk_ir_triangle_node);
   const uint32_t root_off = leaf_count * stride;
   *out_root_offset = root_off;

   for (uint32_t i = 0; i < leaf_count; ++i) {
      struct vk_ir_triangle_node *tri =
         (struct vk_ir_triangle_node *)(ir_base + i * stride);
      memset(tri, 0, sizeof(*tri));
      const float x0 = (float)(i * 4);
      const float w = (i % 7u == 0u) ? 20.0f : 1.0f;
      tri->coords[0][0] = x0;
      tri->coords[0][1] = 0.0f;
      tri->coords[0][2] = (float)(i % 5u);
      tri->coords[1][0] = x0 + w;
      tri->coords[1][1] = 0.0f;
      tri->coords[1][2] = (float)(i % 5u);
      tri->coords[2][0] = x0;
      tri->coords[2][1] = w;
      tri->coords[2][2] = (float)(i % 5u) + 0.5f;
      tri->base.aabb.min.x = x0;
      tri->base.aabb.min.y = 0.0f;
      tri->base.aabb.min.z = (float)(i % 5u);
      tri->base.aabb.max.x = x0 + w;
      tri->base.aabb.max.y = w;
      tri->base.aabb.max.z = (float)(i % 5u) + 0.5f;
      tri->triangle_id = i;
      const bool opaque = !mixed_opacity || ((i % 4u) != 0u);
      tri->geometry_id_and_flags = opaque ? VK_GEOMETRY_OPAQUE : 0u;
   }

   /* Build a comb of small 3-leaf and 5-leaf clusters paired with lone leaves
    * to force mixed inner+leaf opportunities at every level. */
   uint32_t cur[512];
   assert(leaf_count >= 2 && leaf_count <= 512);
   for (uint32_t i = 0; i < leaf_count; ++i)
      cur[i] = pack_ir_id(i * stride, vk_ir_node_triangle);

   uint32_t box_n = 0;
   uint32_t acc = cur[0];
   for (uint32_t i = 1; i < leaf_count; ++i) {
      /* Group every 3rd..5th leaf into a tiny subtree before attaching to spine. */
      uint32_t rhs = cur[i];
      if ((i % 5u) == 2u && i + 2u < leaf_count) {
         const uint32_t off1 = root_off + box_n++ * sizeof(struct vk_ir_box_node);
         struct vk_ir_box_node *b1 = (struct vk_ir_box_node *)(ir_base + off1);
         memset(b1, 0, sizeof(*b1));
         b1->children[0] = cur[i];
         b1->children[1] = cur[i + 1];
         join_bounds(ir_base, b1);
         const uint32_t off2 = root_off + box_n++ * sizeof(struct vk_ir_box_node);
         struct vk_ir_box_node *b2 = (struct vk_ir_box_node *)(ir_base + off2);
         memset(b2, 0, sizeof(*b2));
         b2->children[0] = pack_ir_id(off1, vk_ir_node_internal);
         b2->children[1] = cur[i + 2];
         join_bounds(ir_base, b2);
         rhs = pack_ir_id(off2, vk_ir_node_internal);
         i += 2;
      }
      const uint32_t off = root_off + box_n++ * sizeof(struct vk_ir_box_node);
      struct vk_ir_box_node *box = (struct vk_ir_box_node *)(ir_base + off);
      memset(box, 0, sizeof(*box));
      box->children[0] = acc;
      box->children[1] = rhs;
      join_bounds(ir_base, box);
      acc = pack_ir_id(off, vk_ir_node_internal);
   }
   return box_n;
}

/* Verify G15 mixed inner+leaf BVH8 nodes end to end:
 *  1) Direct GPU encoder round-trip over all 28 valid (I, L) counts x opaque/
 *     non-opaque x unpaired/paired + non-zero slot_bias + invalid rejections.
 *  2) Full multi-phase vs fused planner parity, real GPU node encoding,
 *     simulated rebase, and binary BVH8 tree traversal verifying exact triangle
 *     coverage, opacity safety, quantized AABB enclosure, and node/slot savings. */
static void
test_records_first_mixed_bvh8(struct context *ctx)
{
   /* Part 1: Direct encoder round-trip for all 28 valid (I, L) pairs.
    * Node encoding uses 8-lane subgroup operations (same as refit). */
   if (can_update(ctx))
   for (unsigned paired = 0; paired < 2; ++paired) {
      for (unsigned opaque = 0; opaque < 2; ++opaque) {
         ctx->used = 0;
         const uint32_t n_tris = 16;
         const uint32_t n_boxes = 16;
         const uint32_t root_off = n_tris * sizeof(struct vk_ir_triangle_node);
         const size_t ir_bytes =
            root_off + n_boxes * sizeof(struct vk_ir_box_node);
         uint64_t ir_gpu, jobs_gpu, status_gpu, counts_gpu, bvh_gpu;
         uint8_t *ir = alloc_arena(ctx, ir_bytes, 64, &ir_gpu);
         memset(ir, 0, ir_bytes);

         for (uint32_t i = 0; i < n_tris; ++i) {
            struct vk_ir_triangle_node *t =
               (struct vk_ir_triangle_node *)(ir + i * sizeof(*t));
            const uint32_t q = i / 2u;
            const bool odd = (i & 1u) != 0;
            if (paired) {
               /* Manifold opposite-winding quad sharing diagonal edge. */
               t->coords[0][0] = odd ? (float)(q * 4 + 2) : (float)(q * 4);
               t->coords[0][1] = odd ? 2.0f : 0.0f;
               t->coords[0][2] = (float)q;
               t->coords[1][0] = odd ? (float)(q * 4) : (float)(q * 4 + 2);
               t->coords[1][1] = odd ? 2.0f : 0.0f;
               t->coords[1][2] = (float)q;
               t->coords[2][0] = odd ? (float)(q * 4 + 2) : (float)(q * 4);
               t->coords[2][1] = odd ? 0.0f : 2.0f;
               t->coords[2][2] = (float)q;
            } else {
               t->coords[0][0] = (float)(i * 3);
               t->coords[0][1] = 0.0f;
               t->coords[0][2] = (float)i;
               t->coords[1][0] = (float)(i * 3 + 1);
               t->coords[1][1] = 0.0f;
               t->coords[1][2] = (float)i;
               t->coords[2][0] = (float)(i * 3);
               t->coords[2][1] = 1.0f;
               t->coords[2][2] = (float)i;
            }
            t->base.aabb.min.x = t->coords[0][0];
            t->base.aabb.max.x = t->coords[0][0];
            t->base.aabb.min.y = t->coords[0][1];
            t->base.aabb.max.y = t->coords[0][1];
            t->base.aabb.min.z = t->coords[0][2];
            t->base.aabb.max.z = t->coords[0][2];
            for (unsigned v = 1; v < 3; ++v) {
               t->base.aabb.min.x = MIN2(t->base.aabb.min.x, t->coords[v][0]);
               t->base.aabb.max.x = MAX2(t->base.aabb.max.x, t->coords[v][0]);
               t->base.aabb.min.y = MIN2(t->base.aabb.min.y, t->coords[v][1]);
               t->base.aabb.max.y = MAX2(t->base.aabb.max.y, t->coords[v][1]);
               t->base.aabb.min.z = MIN2(t->base.aabb.min.z, t->coords[v][2]);
               t->base.aabb.max.z = MAX2(t->base.aabb.max.z, t->coords[v][2]);
            }
            t->triangle_id = i;
            t->geometry_id_and_flags =
               (3u & 0x0fffffffu) | (opaque ? VK_GEOMETRY_OPAQUE : 0u);
         }
         /* Boxes 0..7: inner child AABBs; Boxes 8..15: quad pair nodes. */
         for (uint32_t i = 0; i < 8u; ++i) {
            struct vk_ir_box_node *b =
               (struct vk_ir_box_node *)(ir + root_off + i * sizeof(*b));
            b->base.aabb.min.x = (float)(100 + i * 5);
            b->base.aabb.min.y = -2.0f;
            b->base.aabb.min.z = (float)i;
            b->base.aabb.max.x = (float)(103 + i * 5);
            b->base.aabb.max.y = 4.0f;
            b->base.aabb.max.z = (float)(i + 2);
         }
         for (uint32_t q = 0; q < 8u; ++q) {
            struct vk_ir_box_node *p =
               (struct vk_ir_box_node *)(ir + root_off + (8u + q) * sizeof(*p));
            p->children[0] =
               pack_ir_id((2u * q) * sizeof(struct vk_ir_triangle_node),
                          vk_ir_node_triangle);
            p->children[1] =
               pack_ir_id((2u * q + 1u) * sizeof(struct vk_ir_triangle_node),
                          vk_ir_node_triangle);
            join_bounds(ir, p);
         }

         const uint32_t n_valid = 28u;
         const uint32_t n_invalid = 5u;
         const uint32_t n_jobs = n_valid + n_invalid;
         const uint32_t slot_bias = 19u;
         struct hk_agx3_leaf_job *jobs =
            alloc_arena(ctx, n_jobs * sizeof(*jobs), 64, &jobs_gpu);
         uint32_t *status =
            alloc_arena(ctx, n_jobs * sizeof(uint32_t), 64, &status_gpu);
         uint32_t *counts =
            alloc_arena(ctx, sizeof(uint32_t), 64, &counts_gpu);
         const uint32_t total_slots = 400u;
         uint8_t *bvh = alloc_arena(ctx, total_slots * 64u, 64, &bvh_gpu);
         memset(jobs, 0, n_jobs * sizeof(*jobs));
         memset(status, 0xaa, n_jobs * sizeof(uint32_t));
         *counts = n_jobs;
         memset(bvh, 0xdd, total_slots * 64u);

         uint32_t j = 0;
         uint32_t next_slot = 3u;
         for (uint32_t ic = 1; ic <= 7; ++ic) {
            for (uint32_t lc = 1; ic + lc <= 8; ++lc) {
               jobs[j].intermediate_bvh = ir_gpu;
               jobs[j].output_bvh = bvh_gpu;
               jobs[j].root_slot = next_slot++;
               jobs[j].child_slot = next_slot;
               next_slot += ic + lc;
               jobs[j].child_count = HK_AGX3_MIXED_COUNTS(ic, lc);
               jobs[j].node_kind = HK_AGX3_NODE_MIXED;
               for (uint32_t i = 0; i < ic; ++i)
                  jobs[j].triangle_offsets[i] =
                     root_off + i * sizeof(struct vk_ir_box_node);
               for (uint32_t l = 0; l < lc; ++l) {
                  if (paired && (l & 1u) == 0u) {
                     jobs[j].triangle_offsets[ic + l] =
                        (root_off + (8u + l) * sizeof(struct vk_ir_box_node)) |
                        HK_AGX3_LEAF_PAIR_OFFSET;
                  } else {
                     jobs[j].triangle_offsets[ic + l] =
                        (l * 2u) * sizeof(struct vk_ir_triangle_node);
                  }
               }
               ++j;
            }
         }
         assert(j == n_valid);

         /* Invalid mixed counts must fail with HK_AGX3_LEAF_INVALID_COUNT. */
         const uint32_t bad_counts[5] = {
            0u,
            HK_AGX3_MIXED_COUNTS(0, 3),
            HK_AGX3_MIXED_COUNTS(3, 0),
            HK_AGX3_MIXED_COUNTS(5, 4),
            0x40u | HK_AGX3_MIXED_COUNTS(1, 1),
         };
         for (uint32_t b = 0; b < n_invalid; ++b) {
            jobs[j].intermediate_bvh = ir_gpu;
            jobs[j].output_bvh = bvh_gpu;
            jobs[j].root_slot = next_slot++;
            jobs[j].child_slot = next_slot;
            next_slot += 2u;
            jobs[j].child_count = bad_counts[b];
            jobs[j].node_kind = HK_AGX3_NODE_MIXED;
            ++j;
         }

         struct hk_agx3_leaf_args args = {
            .jobs = jobs_gpu,
            .status = status_gpu,
            .job_count = n_jobs,
            .slot_bias = slot_bias,
            .counts = counts_gpu,
         };
         run_leaf_encoder(ctx, paired ? ctx->leaf_pairs_rf : ctx->leaf_rf,
                          &args, n_jobs);

         const uint32_t want_type = opaque ? 8u : 16u;
         j = 0;
         for (uint32_t ic = 1; ic <= 7; ++ic) {
            for (uint32_t lc = 1; ic + lc <= 8; ++lc) {
               assert(status[j] == 0u);
               uint64_t words[8];
               memcpy(words, bvh + (size_t)jobs[j].root_slot * 64u, 64u);
               const uint32_t w0 = (uint32_t)words[0];
               const uint32_t w7 = (uint32_t)words[7];
               assert((w0 & 0xffu) == 0xa2u);
               assert(libagx_gen1_as_is_node(w0));
               assert((w7 & 0xffffu) ==
                      (0x40c0u | (want_type << 8) |
                       HK_AGX3_MIXED_COUNTS(ic, lc)));
               const uint32_t enc_cslot =
                  (((uint32_t)words[5] & 0xffffu) << 16) |
                  ((uint32_t)words[6] & 0xffffu);
               assert(enc_cslot == jobs[j].child_slot + slot_bias);

               for (uint32_t lane = 0; lane < 8u; ++lane) {
                  struct vk_aabb box;
                  uint32_t low = 0, high = 0;
                  decode_gen1_node_box(words, lane, &box, &low, &high);
                  if (lane < ic) {
                     assert(low == 0u && high == 0u);
                     const struct vk_ir_box_node *src_b =
                        (const struct vk_ir_box_node *)(ir +
                                                        jobs[j].triangle_offsets[lane]);
                     assert(aabb_encloses(&box, &src_b->base.aabb));
                  } else if (lane < ic + lc) {
                     const uint32_t k = lane - ic;
                     assert(low == k && high == 1u);
                     uint32_t rec[16];
                     memcpy(rec,
                            bvh + (size_t)(jobs[j].child_slot + lane) * 64u,
                            64u);
                     assert(rec[0] == (0x40u | want_type));
                     assert(rec[13] == 3u);
                     if (paired && (k & 1u) == 0u) {
                        assert((rec[14] & 0x3fffffffu) == 2u * k);
                        assert((rec[15] & 0x3fffffffu) == 2u * k + 1u);
                        const struct vk_ir_box_node *src_p =
                           (const struct vk_ir_box_node *)(ir +
                              (jobs[j].triangle_offsets[lane] &
                               ~HK_AGX3_LEAF_PAIR_OFFSET));
                        assert(aabb_encloses(&box, &src_p->base.aabb));
                     } else {
                        assert(rec[14] == 2u * k);
                        assert(rec[15] == 2u * k);
                        const struct vk_ir_triangle_node *src_t =
                           (const struct vk_ir_triangle_node *)(ir +
                              jobs[j].triangle_offsets[lane]);
                        assert(aabb_encloses(&box, &src_t->base.aabb));
                     }
                  } else {
                     assert(low == 0u && high == 0u);
                     assert((words[lane] >> 32) == 0u);
                  }
               }
               ++j;
            }
         }
         for (uint32_t b = 0; b < n_invalid; ++b)
            assert(status[n_valid + b] == HK_AGX3_LEAF_INVALID_COUNT);

         /* Blocks-first encoder must reject HK_AGX3_NODE_MIXED. */
         if (!paired && opaque) {
            memset(status, 0xaa, sizeof(uint32_t));
            args.job_count = 1u;
            *counts = 1u;
            run_leaf_encoder(ctx, ctx->leaf_bf, &args, 1u);
            assert(status[0] == HK_AGX3_LEAF_INVALID_COUNT);
         }
      }
   }

   /* Part 2: End-to-end Planner + GPU Encoder + Rebase + Binary BVH8 Walker. */
   const uint32_t sizes[] = {1, 2, 5, 8, 9, 17, 33, 64, 128, 256, 384};
   uint64_t total_sep_jobs = 0, total_mix_jobs = 0;
   uint64_t total_sep_slots = 0, total_mix_slots = 0;
   uint64_t total_mixed_nodes = 0;
   uint64_t total_skew_sep_jobs = 0, total_skew_mix_jobs = 0;
   uint64_t total_skew_sep_slots = 0, total_skew_mix_slots = 0;
   uint64_t total_skew_mixed_nodes = 0;

   for (unsigned shape = 0; shape < 2; ++shape) {
      for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
         const uint32_t leaf_count = sizes[s];
         if (shape == 1 && leaf_count < 2)
            continue;
         for (unsigned opacity_mode = 0; opacity_mode < 3; ++opacity_mode) {
            /* 0: homogeneous opaque, 1: homogeneous non-opaque, 2: mixed */
            for (unsigned paired = 0; paired < 2; ++paired) {
               if (shape == 1 && paired)
                  continue;
               ctx->used = 0;
               struct hk_agx3_as_layout layout;
               assert(hk_gen1_as_layout_init_no_qtb(leaf_count, true, &layout));

               const size_t ir_bytes =
                  (size_t)leaf_count * sizeof(struct vk_ir_instance_node) +
                  (size_t)(leaf_count + 1) * sizeof(struct vk_ir_box_node) + 256u;
               uint64_t ir_gpu, hdr_gpu;
               uint8_t *ir = alloc_arena(ctx, ir_bytes, 64, &ir_gpu);
               struct vk_ir_header *hdr =
                  alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
               memset(ir, 0, ir_bytes);
               memset(hdr, 0, sizeof(*hdr));

               uint32_t root_off = 0;
               uint32_t internal_count;
               if (shape == 0) {
                  internal_count = build_binary_ir(
                     ir, leaf_count, VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                     opacity_mode == 2, paired != 0, &root_off);
                  if (paired) {
                     /* Make odd triangles opposite-winding so hk_agx3_shared_edge
                      * pairs real manifold quads inside mixed nodes. */
                     for (uint32_t i = 1; i < leaf_count; i += 2) {
                        struct vk_ir_triangle_node *tri =
                           (struct vk_ir_triangle_node *)(ir + i * sizeof(*tri));
                        for (unsigned c = 0; c < 3; ++c) {
                           const float tmp = tri->coords[1][c];
                           tri->coords[1][c] = tri->coords[2][c];
                           tri->coords[2][c] = tmp;
                        }
                     }
                  }
                  if (opacity_mode == 1) {
                     for (uint32_t i = 0; i < leaf_count; ++i) {
                        struct vk_ir_triangle_node *tri =
                           (struct vk_ir_triangle_node *)(ir + i * sizeof(*tri));
                        tri->geometry_id_and_flags = 0u;
                     }
                  }
               } else {
                  internal_count = build_skewed_ir(
                     ir, leaf_count, opacity_mode == 2, &root_off);
                  if (opacity_mode == 1) {
                     for (uint32_t i = 0; i < leaf_count; ++i) {
                        struct vk_ir_triangle_node *tri =
                           (struct vk_ir_triangle_node *)(ir + i * sizeof(*tri));
                        tri->geometry_id_and_flags = 0u;
                     }
                  }
               }
               hdr->active_leaf_count = leaf_count;
               hdr->ir_internal_node_count = internal_count;

               struct hk_agx3_plan_args base = {
                  .intermediate_bvh = ir_gpu,
                  .header = hdr_gpu,
                  .root_offset = root_off,
                  .leaf_bound = leaf_count,
                  .node_bound = layout.node_bound,
                  .slot_bound = layout.slot_bound,
                  .resource_id = 7,
                  .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                  .build_flags = 0u,
                  .homogeneous_opacity = opacity_mode == 2 ? 0u : 1u,
                  .records_first = 1u,
               };

               /* Baseline: Phase A zero-QTB without mixed nodes (ALLOW_UPDATE). */
               struct hk_agx3_plan_args sep_args = base;
               sep_args.build_flags =
                  VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
               struct hk_agx3_plan_args ref_args = base;
               struct hk_agx3_plan_args fused_args = base;
               struct plan_output sep_out, ref_out, fused_out;
               alloc_plan_output(ctx, &layout, leaf_count,
                                 VK_GEOMETRY_TYPE_TRIANGLES_KHR, &sep_out,
                                 &sep_args);
               alloc_plan_output(ctx, &layout, leaf_count,
                                 VK_GEOMETRY_TYPE_TRIANGLES_KHR, &ref_out,
                                 &ref_args);
               alloc_plan_output(ctx, &layout, leaf_count,
                                 VK_GEOMETRY_TYPE_TRIANGLES_KHR, &fused_out,
                                 &fused_args);

               run_plan(ctx, false, paired != 0, &sep_args);
               run_plan(ctx, false, paired != 0, &ref_args);
               run_plan(ctx, true, paired != 0, &fused_args);

               assert(sep_out.state->error == 0 && ref_out.state->error == 0 &&
                      fused_out.state->error == 0);
               assert(ref_out.state->job_count == fused_out.state->job_count);
               assert(ref_out.state->next_slot == fused_out.state->next_slot);
               assert(ref_out.state->depth == fused_out.state->depth);
               assert(ref_out.state->next_slot <= layout.slot_bound);
               assert(ref_out.state->job_count <= sep_out.state->job_count);
               assert(ref_out.state->next_slot <= sep_out.state->next_slot);

               /* Graph-isomorphic parity between multi-phase and fused plans. */
               const uint32_t jn = ref_out.state->job_count;
               bool *ref_seen = calloc(jn, sizeof(bool));
               bool *got_seen = calloc(jn, sizeof(bool));
               bool *slot_used = calloc(layout.slot_bound, sizeof(bool));
               assert(ref_seen && got_seen && slot_used);
               verify_isomorphic_mixed(
                  ref_out.jobs, fused_out.jobs, jn,
                  find_root_job(ref_out.jobs, jn),
                  find_root_job(fused_out.jobs, jn), ref_seen, got_seen,
                  slot_used, layout.slot_bound);
               uint32_t planned_mixed_nodes = 0;
               for (uint32_t i = 0; i < jn; ++i) {
                  assert(ref_seen[i] && got_seen[i]);
                  if (ref_out.jobs[i].node_kind == HK_AGX3_NODE_MIXED)
                     planned_mixed_nodes++;
               }
               free(ref_seen);
               free(got_seen);
               free(slot_used);

               /* Materialize the real binary Gen1 BVH8 via GPU leaf encoder
                * (requires 8-lane subgroups, same as refit). */
               if (can_update(ctx)) {
                  uint64_t status_gpu;
                  uint32_t *status =
                     alloc_arena(ctx, jn * sizeof(uint32_t), 64, &status_gpu);
                  memset(status, 0xaa, jn * sizeof(uint32_t));
                  struct hk_agx3_leaf_args enc_args = {
                     .jobs = ref_args.jobs,
                     .status = status_gpu,
                     .job_count = jn,
                     .slot_bias = 0u,
                     .counts = ref_args.state,
                  };
                  run_leaf_encoder(ctx,
                                   paired ? ctx->leaf_pairs_rf : ctx->leaf_rf,
                                   &enc_args, jn);
                  for (uint32_t i = 0; i < jn; ++i)
                     assert(status[i] == 0u);

                  /* Walk binary BVH8 from slot 0 and verify exact coverage. */
                  bool *tri_seen = calloc(leaf_count, sizeof(bool));
                  assert(tri_seen);
                  uint32_t tri_count = 0;
                  struct walk_state ws = {
                     .bvh = ref_out.output_bvh,
                     .ir = ir,
                     .slot_count = ref_out.state->next_slot,
                     .slot_bias = 0u,
                     .leaf_count = leaf_count,
                     .paired = paired != 0,
                     .tri_seen = tri_seen,
                     .tri_count = &tri_count,
                  };
                  walk_gen1_bvh(&ws, 0u, 0u);
                  assert(tri_count == leaf_count);
                  assert(ws.mixed_nodes == planned_mixed_nodes);
                  assert(ws.mixed_nodes + ws.pure_leaf_nodes +
                            ws.pure_inner_nodes ==
                         jn);
                  for (uint32_t i = 0; i < leaf_count; ++i)
                     assert(tri_seen[i]);

                  /* Simulate libagx_gen1_as_rebase(delta = 137) and re-walk. */
                  const uint32_t delta = 137u;
                  for (uint32_t sl = 0; sl < ref_out.state->next_slot; ++sl) {
                     if (sl == 1u || sl == 2u)
                        continue;
                     uint32_t *node =
                        (uint32_t *)(ref_out.output_bvh + (size_t)sl * 64u);
                     if (libagx_gen1_as_is_node(node[0])) {
                        const uint32_t child =
                           ((node[10] << 16) | (node[12] & 0xffffu)) + delta;
                        node[10] = (node[10] & 0xffff0000u) | (child >> 16);
                        node[12] = (node[12] & 0xffff0000u) | (child & 0xffffu);
                     }
                  }
                  memset(tri_seen, 0, leaf_count * sizeof(bool));
                  tri_count = 0;
                  ws.slot_bias = delta;
                  ws.mixed_nodes = ws.pure_leaf_nodes = ws.pure_inner_nodes = 0;
                  walk_gen1_bvh(&ws, 0u, 0u);
                  assert(tri_count == leaf_count);
                  free(tri_seen);
               }

               if (shape == 0) {
                  total_sep_jobs += sep_out.state->job_count;
                  total_mix_jobs += ref_out.state->job_count;
                  total_sep_slots += sep_out.state->next_slot;
                  total_mix_slots += ref_out.state->next_slot;
                  total_mixed_nodes += planned_mixed_nodes;
               } else {
                  total_skew_sep_jobs += sep_out.state->job_count;
                  total_skew_mix_jobs += ref_out.state->job_count;
                  total_skew_sep_slots += sep_out.state->next_slot;
                  total_skew_mix_slots += ref_out.state->next_slot;
                  total_skew_mixed_nodes += planned_mixed_nodes;
               }
            }
         }
      }
   }

   assert(total_mixed_nodes > 0 && total_skew_mixed_nodes > 0);
   assert(total_mix_jobs < total_sep_jobs && total_skew_mix_jobs < total_skew_sep_jobs);
   assert(total_mix_slots < total_sep_slots && total_skew_mix_slots < total_skew_sep_slots);
   printf("G15 mixed BVH8 (balanced): jobs %llu -> %llu (-%.2f%%), "
          "slots %llu -> %llu (-%.2f%%), mixed_nodes=%llu\n",
          (unsigned long long)total_sep_jobs, (unsigned long long)total_mix_jobs,
          100.0 * (double)(total_sep_jobs - total_mix_jobs) / (double)total_sep_jobs,
          (unsigned long long)total_sep_slots, (unsigned long long)total_mix_slots,
          100.0 * (double)(total_sep_slots - total_mix_slots) / (double)total_sep_slots,
          (unsigned long long)total_mixed_nodes);
   printf("G15 mixed BVH8 (skewed):   jobs %llu -> %llu (-%.2f%%), "
          "slots %llu -> %llu (-%.2f%%), mixed_nodes=%llu\n",
          (unsigned long long)total_skew_sep_jobs,
          (unsigned long long)total_skew_mix_jobs,
          100.0 * (double)(total_skew_sep_jobs - total_skew_mix_jobs) /
             (double)total_skew_sep_jobs,
          (unsigned long long)total_skew_sep_slots,
          (unsigned long long)total_skew_mix_slots,
          100.0 * (double)(total_skew_sep_slots - total_skew_mix_slots) /
             (double)total_skew_sep_slots,
          (unsigned long long)total_skew_mixed_nodes);
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      printf("Skipping GEN1 fused planner test: no Vulkan CPU device with "
             "required subgroup/BDA features\n");
      return 77;
   }

   const uint32_t sizes[] = {1, 8, 33, 256, 384};
   for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
      test_case(&ctx, sizes[i], VK_GEOMETRY_TYPE_TRIANGLES_KHR, false, false,
                false, false);
      test_case(&ctx, sizes[i], VK_GEOMETRY_TYPE_TRIANGLES_KHR, false, true,
                true, false);
      test_case(&ctx, sizes[i], VK_GEOMETRY_TYPE_TRIANGLES_KHR, true, false,
                false, true);
      test_case(&ctx, sizes[i], VK_GEOMETRY_TYPE_TRIANGLES_KHR, true, false,
                true, true);
   }
   test_case(&ctx, 256, VK_GEOMETRY_TYPE_INSTANCES_KHR, false, false, false,
             false);
   test_case(&ctx, 384, VK_GEOMETRY_TYPE_INSTANCES_KHR, false, true, false,
             false);
   test_records_first_no_qtb(&ctx);
   test_records_first_mixed_bvh8(&ctx);
   test_reference(&ctx);
   test_forests(&ctx);
   test_unfused_instance_pointers(&ctx);
   test_negative_controls(&ctx);
   test_envelope(&ctx, VK_GEOMETRY_TYPE_TRIANGLES_KHR);
   test_envelope(&ctx, VK_GEOMETRY_TYPE_INSTANCES_KHR);
   test_refit_far_one_sided(&ctx);

   printf("hk_gen1_plan_fused: all fused-vs-unfused parity, reference, error and envelope checks passed\n");
   fini(&ctx);
   return 0;
}
