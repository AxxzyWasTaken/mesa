/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify the GEN1 (AGX3B) single-dispatch bottom-up direct triangle BLAS refit
 * shader (agx3_direct_refit.comp) and its GPU grid-sizing pass
 * (hk_agx3_refit_direct_grid) on a Vulkan CPU device against full GEN1 builds:
 *   - both leaf layouts (blocks-first for G16/G17 and records-first for G15),
 *   - all three vertex-fetch modes (generic + transform, aligned f32, aligned f16),
 *   - empty, single-WG (<= 4 leaves), medium, deep skewed (> 16 levels), and
 *     large (> 8192 leaves) trees,
 *   - mixed-size multi-BLAS batches with multi-slice indirect grids,
 *   - non-zero slot_bias and production status == 0,
 *   - back-to-back refits with NaN inactive triangles, huge surface areas, and
 *     overflowing/refused bounds followed by clean recovery,
 *   - exact bit-for-bit image and metadata parity plus zeroed retained arrival
 *     counters after every refit (including refused updates).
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
#include "libagx/gen1_as_metadata.h"
#include "util/half_float.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t gen1_leaf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf.spv.h"
};
static const uint32_t gen1_leaf_rf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_records_first.spv.h"
};
static const uint32_t gen1_envelope_spv[] = {
#include "bvh/hk_agx3_gen1_envelope.spv.h"
};
static const uint32_t gen1_refit_spv[] = {
#include "bvh/hk_agx3_refit.spv.h"
};
static const uint32_t gen1_direct_grid_spv[] = {
#include "bvh/hk_agx3_refit_direct_grid.spv.h"
};
static const uint32_t gen1_direct_generic_spv[] = {
#include "bvh/hk_agx3_direct_refit.spv.h"
};
static const uint32_t gen1_direct_f32_spv[] = {
#include "bvh/hk_agx3_direct_refit_f32.spv.h"
};
static const uint32_t gen1_direct_f16_spv[] = {
#include "bvh/hk_agx3_direct_refit_f16.spv.h"
};
static const uint32_t gen1_direct_rf_generic_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first.spv.h"
};
static const uint32_t gen1_direct_rf_f32_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first_f32.spv.h"
};
static const uint32_t gen1_direct_rf_f16_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first_f16.spv.h"
};

enum refit_mode { MODE_GENERIC, MODE_F32, MODE_F16, MODE_COUNT };
enum {
   ARENA_BYTES = 128 * 1024 * 1024,
   REFIT_GROUP_LIMIT = 17,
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
   VkPipeline leaf[2];
   VkPipeline envelope;
   VkPipeline refit;
   VkPipeline direct_grid;
   VkPipeline direct[2][MODE_COUNT];
   VkPipeline tiny[2][MODE_COUNT];
   uint8_t *map;
   uint64_t address;
   size_t used;
};

static VkPipeline
make_pipeline_variant(struct context *ctx, const uint32_t *spv, size_t bytes,
                      bool tiny)
{
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes, .pCode = spv,
   };
   VkShaderModule module;
   VK_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module));
   const VkBool32 enabled = VK_TRUE;
   const VkSpecializationMapEntry entry = {
      .constantID = HK_AGX3_REFIT_TINY_ID, .size = sizeof(enabled),
   };
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1, .pMapEntries = &entry,
      .dataSize = sizeof(enabled), .pData = &enabled,
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
         .pSpecializationInfo = tiny ? &spec : NULL,
      },
      .layout = ctx->layout,
   };
   VkPipeline result;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info,
                                  NULL, &result));
   vkDestroyShaderModule(ctx->device, module, NULL);
   return result;
}

static VkPipeline
make_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
{
   return make_pipeline_variant(ctx, spv, bytes, false);
}

static bool
select_device(struct context *ctx, uint32_t *family)
{
   uint32_t count;
   VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, NULL));
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   assert(devices || !count);
   if (count)
      VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, devices));

   const VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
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
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          subgroup.subgroupSize < 8 || subgroup.subgroupSize > 32 ||
          !features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderFloat16 || !f12.shaderInt8 || !f12.bufferDeviceAddress ||
          !f12.scalarBlockLayout || !f12.vulkanMemoryModel ||
          !f12.vulkanMemoryModelAvailabilityVisibilityChains)
         continue;

      uint32_t queue_count;
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, NULL);
      VkQueueFamilyProperties *queues = calloc(queue_count, sizeof(*queues));
      assert(queues || !queue_count);
      if (queue_count)
         vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, queues);
      for (uint32_t q = 0; q < queue_count; ++q) {
         if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = q;
            ctx->physical = devices[i];
            printf("Executing GEN1 direct refit SPIR-V on %s\n",
                   props.properties.deviceName);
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
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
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
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE,
      .shaderFloat16 = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .vulkanMemoryModel = VK_TRUE,
      .vulkanMemoryModelAvailabilityVisibilityChains = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f12,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f11,
      .features = { .shaderInt16 = VK_TRUE, .shaderInt64 = VK_TRUE },
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info,
   };
   VK_OK(vkCreateDevice(ctx->physical, &device_info, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = family,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pool_info, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &cmd_info, &ctx->cmd));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &buffer_info, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &props);
   uint32_t type = UINT32_MAX;
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & want) == want) {
         type = i;
         break;
      }
   }
   assert(type != UINT32_MAX);
   const VkMemoryAllocateFlagsInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags_info, .allocationSize = req.size, .memoryTypeIndex = type,
   };
   VK_OK(vkAllocateMemory(ctx->device, &alloc_info, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, ARENA_BYTES, 0,
                     (void **)&ctx->map));
   const VkBufferDeviceAddressInfo addr_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &addr_info);

   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 256,
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &push,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &layout_info, NULL, &ctx->layout));

   ctx->leaf[0] = make_pipeline(ctx, gen1_leaf_spv, sizeof(gen1_leaf_spv));
   ctx->leaf[1] = make_pipeline(ctx, gen1_leaf_rf_spv, sizeof(gen1_leaf_rf_spv));
   ctx->envelope = make_pipeline(ctx, gen1_envelope_spv, sizeof(gen1_envelope_spv));
   ctx->refit = make_pipeline(ctx, gen1_refit_spv, sizeof(gen1_refit_spv));
   ctx->direct_grid =
      make_pipeline(ctx, gen1_direct_grid_spv, sizeof(gen1_direct_grid_spv));
   const struct {
      const uint32_t *spv;
      size_t size;
   } variants[2][MODE_COUNT] = {
      {
         {gen1_direct_generic_spv, sizeof(gen1_direct_generic_spv)},
         {gen1_direct_f32_spv, sizeof(gen1_direct_f32_spv)},
         {gen1_direct_f16_spv, sizeof(gen1_direct_f16_spv)},
      },
      {
         {gen1_direct_rf_generic_spv, sizeof(gen1_direct_rf_generic_spv)},
         {gen1_direct_rf_f32_spv, sizeof(gen1_direct_rf_f32_spv)},
         {gen1_direct_rf_f16_spv, sizeof(gen1_direct_rf_f16_spv)},
      },
   };
   for (unsigned rf = 0; rf < 2; ++rf) {
      for (unsigned m = 0; m < MODE_COUNT; ++m) {
         ctx->direct[rf][m] = make_pipeline_variant(
            ctx, variants[rf][m].spv, variants[rf][m].size, false);
         ctx->tiny[rf][m] = make_pipeline_variant(
            ctx, variants[rf][m].spv, variants[rf][m].size, true);
      }
   }
   return true;
}

static void
finish(struct context *ctx)
{
   for (unsigned rf = 0; rf < 2; ++rf) {
      vkDestroyPipeline(ctx->device, ctx->leaf[rf], NULL);
      for (unsigned m = 0; m < MODE_COUNT; ++m) {
         vkDestroyPipeline(ctx->device, ctx->direct[rf][m], NULL);
         vkDestroyPipeline(ctx->device, ctx->tiny[rf][m], NULL);
      }
   }
   vkDestroyPipeline(ctx->device, ctx->envelope, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit, NULL);
   vkDestroyPipeline(ctx->device, ctx->direct_grid, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

static void *
reserve(struct context *ctx, size_t bytes, size_t align)
{
   size_t offset = align_uintptr(ctx->used, align);
   assert(offset + bytes <= ARENA_BYTES);
   ctx->used = offset + bytes;
   memset(ctx->map + offset, 0, bytes);
   return ctx->map + offset;
}

static uint64_t
va(const struct context *ctx, const void *ptr)
{
   return ctx->address + (uint64_t)((const uint8_t *)ptr - ctx->map);
}

static void
begin(struct context *ctx)
{
   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &info));
}

static void
barrier(struct context *ctx)
{
   const VkMemoryBarrier mem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mem,
                        0, NULL, 0, NULL);
}

static void
bind_push(struct context *ctx, VkPipeline pipe, const void *push, size_t bytes)
{
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      bytes, push);
}

static void
submit(struct context *ctx)
{
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &info, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

static void
triangle_coords(uint32_t prim, uint32_t phase, float scale, bool make_nan,
                float out[3][3])
{
   if (make_nan) {
      out[0][0] = NAN;
      out[0][1] = 0.0f;
      out[0][2] = 0.0f;
      out[1][0] = 1.0f;
      out[1][1] = 2.0f;
      out[1][2] = 3.0f;
      out[2][0] = 4.0f;
      out[2][1] = 5.0f;
      out[2][2] = 6.0f;
      return;
   }
   const float bx = (float)((int32_t)(prim % 37u) - 18) * 1.25f + (float)phase * 0.5f;
   const float by = (float)((int32_t)((prim / 37u) % 29u) - 14) * 1.5f - (float)phase * 0.25f;
   const float bz = (float)((int32_t)((prim / 1073u) % 19u) - 9) * 2.0f + (float)phase * 0.75f;
   const float dx = 0.375f + 0.0625f * (float)((prim + phase) & 7u);
   const float dy = 0.25f + 0.125f * (float)((prim * 3u + phase) & 3u);
   const float dz = 0.5f + 0.0625f * (float)((prim * 5u + phase) & 7u);
   out[0][0] = bx * scale;
   out[0][1] = by * scale;
   out[0][2] = bz * scale;
   out[1][0] = (bx + dx) * scale;
   out[1][1] = (by + dy * 0.5f) * scale;
   out[1][2] = bz * scale;
   out[2][0] = bx * scale;
   out[2][1] = (by + dy) * scale;
   out[2][2] = (bz + dz) * scale;
}

static void
write_geom_vertices(void *dst, bool half, uint32_t count, uint32_t first_prim,
                    bool reversed_index, uint32_t phase, float scale,
                    bool include_nans)
{
   for (uint32_t p = 0; p < count; ++p) {
      const uint32_t prim = first_prim + p;
      const bool is_nan = include_nans && ((prim + phase) % 19u == 5u);
      float tri[3][3];
      triangle_coords(prim, phase, scale, is_nan, tri);
      for (uint32_t v = 0; v < 3; ++v) {
         const uint32_t idx =
            reversed_index ? (count * 3u - 1u - (p * 3u + v)) : (p * 3u + v);
         if (half) {
            uint16_t *h = (uint16_t *)dst + idx * 4u;
            h[0] = _mesa_float_to_half(tri[v][0]);
            h[1] = _mesa_float_to_half(tri[v][1]);
            h[2] = _mesa_float_to_half(tri[v][2]);
            h[3] = _mesa_float_to_half(1.0f);
         } else {
            float *f = (float *)dst + idx * 4u;
            f[0] = tri[v][0];
            f[1] = tri[v][1];
            f[2] = tri[v][2];
            f[3] = 1.0f;
         }
      }
   }
}

struct gen1_as {
   uint32_t active;
   uint32_t capacity;
   uint32_t clusters;
   uint32_t jobs;
   uint32_t nodes;
   uint32_t next_slot;
   uint32_t depth;
   uint32_t root_offset;
   uint32_t slot_bias;
   uint32_t resource_id;
   uint32_t geometry_count;
   bool skewed;
   bool half0, half1;
   uint32_t n0, n1;
   void *vertices0, *vertices1;
   struct vk_bvh_geometry_data *geoms;
   float *transform;

   uint8_t *image;
   uint8_t *ref_image;
   uint64_t retained_offset;
   uint64_t total_bytes;
   struct libagx_gen1_as_metadata *meta;
   struct libagx_gen1_as_metadata *ref_meta;

   /* Scratch & retained build artifacts */
   uint8_t *ir;
   struct vk_ir_header *header;
   struct hk_agx3_plan_node *plan_nodes;
   struct hk_agx3_leaf_job *plan_jobs;
   struct hk_agx3_plan_state *plan_state;
   struct hk_agx3_envelope_job *env_job;
   struct vk_aabb *bounds;
   uint32_t *status;
   uint32_t *env_status;
   uint32_t *ref_status;
   uint32_t *ref_env_status;
};

static void
populate_ir_from_geoms(const struct gen1_as *as)
{
   struct vk_ir_triangle_node *leaves = (void *)as->ir;
   for (uint32_t p = 0; p < as->active; ++p) {
      const bool second = as->geometry_count > 1 && p >= as->n0;
      const struct vk_bvh_geometry_data *g = &as->geoms[second ? 1 : 0];
      const uint32_t local = p - g->first_id;
      const bool half = second ? as->half1 : as->half0;
      const void *vbuf = second ? as->vertices1 : as->vertices0;
      const uint32_t n = second ? as->n1 : as->n0;
      const bool reversed = g->index_format != VK_INDEX_TYPE_NONE_KHR;

      float coords[3][3];
      bool inactive = false;
      for (uint32_t v = 0; v < 3; ++v) {
         const uint32_t idx =
            reversed ? (n * 3u - 1u - (local * 3u + v)) : (local * 3u + v);
         float p4[4];
         if (half) {
            const uint16_t *h = (const uint16_t *)vbuf + idx * 4u;
            for (unsigned a = 0; a < 4; ++a)
               p4[a] = _mesa_half_to_float(h[a]);
         } else {
            const float *f = (const float *)vbuf + idx * 4u;
            for (unsigned a = 0; a < 4; ++a)
               p4[a] = f[a];
         }
         if (g->transform) {
            const float *m = as->transform;
            float tx = m[0] * p4[0] + m[1] * p4[1] + m[2] * p4[2] + m[3];
            float ty = m[4] * p4[0] + m[5] * p4[1] + m[6] * p4[2] + m[7];
            float tz = m[8] * p4[0] + m[9] * p4[1] + m[10] * p4[2] + m[11];
            coords[v][0] = tx;
            coords[v][1] = ty;
            coords[v][2] = tz;
         } else {
            coords[v][0] = p4[0];
            coords[v][1] = p4[1];
            coords[v][2] = p4[2];
         }
         if (isnan(coords[v][0]) || isnan(coords[v][1]) || isnan(coords[v][2]))
            inactive = true;
      }
      if (inactive)
         memset(coords, 0, sizeof(coords));

      struct vk_ir_triangle_node *leaf = &leaves[p];
      memset(leaf, 0, sizeof(*leaf));
      float lo3[3], hi3[3];
      for (unsigned a = 0; a < 3; ++a) {
         lo3[a] = fminf(coords[0][a], fminf(coords[1][a], coords[2][a]));
         hi3[a] = fmaxf(coords[0][a], fmaxf(coords[1][a], coords[2][a]));
      }
      memcpy(&leaf->base.aabb.min, lo3, sizeof(lo3));
      memcpy(&leaf->base.aabb.max, hi3, sizeof(hi3));
      for (unsigned v = 0; v < 3; ++v)
         for (unsigned a = 0; a < 3; ++a)
            leaf->coords[v][a] = coords[v][a];
      leaf->triangle_id = local;
      leaf->geometry_id_and_flags = g->geometry_id;
   }

   /* Propagate binary/cluster box bounds bottom-up into internal IR boxes. */
   struct vk_ir_box_node *boxes = (void *)(as->ir + as->root_offset);
   for (uint32_t id = 0; id < as->jobs; ++id) {
      const uint32_t job_id = as->jobs - 1u - id;
      const struct hk_agx3_leaf_job *job = &as->plan_jobs[job_id];
      float lo[3] = { INFINITY, INFINITY, INFINITY };
      float hi[3] = { -INFINITY, -INFINITY, -INFINITY };
      for (uint32_t c = 0; c < job->child_count; ++c) {
         const struct vk_ir_node *child =
            (const void *)(as->ir + job->triangle_offsets[c]);
         float clo[3], chi[3];
         memcpy(clo, &child->aabb.min, sizeof(clo));
         memcpy(chi, &child->aabb.max, sizeof(chi));
         for (unsigned a = 0; a < 3; ++a) {
            lo[a] = fminf(lo[a], clo[a]);
            hi[a] = fmaxf(hi[a], chi[a]);
         }
      }
      memcpy(&boxes[id].base.aabb.min, lo, sizeof(lo));
      memcpy(&boxes[id].base.aabb.max, hi, sizeof(hi));
   }
   as->header->active_leaf_count = as->active;
   as->header->ir_internal_node_count = as->jobs;
}

static void
setup_as(struct context *ctx, struct gen1_as *as, enum refit_mode mode,
         uint32_t active, uint32_t capacity, bool multiple, bool skewed,
         uint32_t slot_bias, uint32_t resource_id, bool records_first)
{
   memset(as, 0, sizeof(*as));
   as->active = active;
   as->capacity = capacity;
   as->skewed = skewed;
   as->slot_bias = slot_bias;
   as->resource_id = resource_id;
   as->clusters = DIV_ROUND_UP(active, 8u);
   as->jobs = as->clusters ? as->clusters * 2u - 1u : 0u;

   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init_no_qtb(capacity, records_first, &layout));
   as->nodes = layout.node_bound;
   as->root_offset = capacity * sizeof(struct vk_ir_triangle_node);
   const uint32_t box_bytes =
      (as->nodes - capacity) * sizeof(struct vk_ir_box_node);
   as->retained_offset = align64(layout.as_bytes, 8);
   const uint64_t retained_bytes =
      HK_AGX3_RETAINED_BYTES((uint64_t)as->nodes, (uint64_t)capacity);
   as->total_bytes = as->retained_offset + retained_bytes;

   as->image = reserve(ctx, as->total_bytes, 64);
   as->ref_image = reserve(ctx, as->total_bytes, 64);
   as->meta = reserve(ctx, sizeof(*as->meta), 8);
   as->ref_meta = reserve(ctx, sizeof(*as->ref_meta), 8);
   as->ir = reserve(ctx, MAX2(as->root_offset + box_bytes, 64u), 16);
   as->header = reserve(ctx, sizeof(*as->header), 16);
   as->plan_nodes = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(*as->plan_nodes), 16);
   as->plan_jobs = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(*as->plan_jobs), 16);
   as->plan_state = reserve(ctx, sizeof(*as->plan_state), 16);
   as->env_job = reserve(ctx, sizeof(*as->env_job), 16);
   as->bounds = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(*as->bounds), 16);
   as->status = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(uint32_t), 16);
   as->env_status = reserve(ctx, sizeof(uint32_t), 16);
   as->ref_status = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(uint32_t), 16);
   as->ref_env_status = reserve(ctx, sizeof(uint32_t), 16);

   as->geoms = reserve(ctx, 2 * sizeof(*as->geoms), 8);
   as->transform = reserve(ctx, 12 * sizeof(float), 16);
   as->transform[0] = 1.0f;
   as->transform[5] = 1.0f;
   as->transform[10] = 1.0f;
   as->transform[3] = 0.25f;
   as->transform[7] = -0.125f;
   as->transform[11] = 0.5f;

   as->geometry_count = (multiple && capacity > 1) ? 2u : 1u;
   as->n0 = as->geometry_count > 1 ? capacity / 2u : capacity;
   as->n1 = capacity - as->n0;
   as->half0 = mode == MODE_F16;
   as->half1 = mode == MODE_F16;
   as->vertices0 = reserve(ctx, MAX2(as->n0, 1u) * (as->half0 ? 24u : 48u), 16);
   as->vertices1 = reserve(ctx, MAX2(as->n1, 1u) * (as->half1 ? 24u : 48u), 16);

   const bool use_u16 = multiple && as->n0 > 0 && as->n0 * 3u <= UINT16_MAX;
   uint16_t *indices0 = reserve(ctx, MAX2(as->n0, 1u) * 3u * sizeof(uint16_t), 4);
   uint32_t *indices1 = reserve(ctx, MAX2(as->n1, 1u) * 3u * sizeof(uint32_t), 4);
   for (uint32_t v = 0; v < as->n0 * 3u && use_u16; ++v)
      indices0[v] = (uint16_t)(as->n0 * 3u - 1u - v);
   for (uint32_t v = 0; v < as->n1 * 3u; ++v)
      indices1[v] = as->n1 * 3u - 1u - v;

   as->geoms[0] = (struct vk_bvh_geometry_data){
      .data = va(ctx, as->vertices0),
      .geometry_id = VK_GEOMETRY_OPAQUE,
      .transform = mode == MODE_GENERIC ? va(ctx, as->transform) : 0,
      .stride = as->half0 ? 8 : 16,
      .indices = use_u16 ? va(ctx, indices0) : 0,
      .index_format = use_u16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_NONE_KHR,
      .vertex_format = as->half0 ? VK_FORMAT_R16G16B16A16_SFLOAT
                                 : VK_FORMAT_R32G32B32A32_SFLOAT,
      .first_id = 0,
   };
   as->geoms[1] = (struct vk_bvh_geometry_data){
      .data = va(ctx, as->vertices1),
      .geometry_id = 3u,
      .transform = 0,
      .stride = as->half1 ? 8 : 16,
      .indices = va(ctx, indices1),
      .index_format = VK_INDEX_TYPE_UINT32,
      .vertex_format = as->half1 ? VK_FORMAT_R16G16B16A16_SFLOAT
                                 : VK_FORMAT_R32G32B32A32_SFLOAT,
      .first_id = as->n0,
   };

   assert(as->jobs <= as->nodes - capacity || as->jobs == 0);
   memset(as->plan_nodes, 0xff, MAX2(as->nodes, 1u) * sizeof(*as->plan_nodes));

   uint32_t next_slot = as->jobs ? MAX2(3u, as->jobs + 2u) : 3u;
   for (uint32_t id = 0; id < as->jobs; ++id) {
      const uint32_t job_id = as->jobs - 1u - id;
      const uint32_t root = capacity + id;
      as->plan_nodes[root].job = job_id;
      struct hk_agx3_leaf_job *job = &as->plan_jobs[job_id];
      job->intermediate_bvh = va(ctx, as->ir);
      job->output_bvh = va(ctx, as->image);
      job->root_slot = job_id == 0 ? 0 : job_id + 2u;
      if (id < as->clusters) {
         job->node_kind = HK_AGX3_NODE_LEAF;
         job->child_count = MIN2(8u, active - id * 8u);
         job->child_slot = next_slot;
         next_slot += job->child_count +
                      (records_first ? 0u : DIV_ROUND_UP(job->child_count, 4u));
         for (uint32_t c = 0; c < job->child_count; ++c)
            job->triangle_offsets[c] =
               (id * 8u + c) * sizeof(struct vk_ir_triangle_node);
      } else {
         const uint32_t n = id - as->clusters;
         const uint32_t left = (skewed && n) ? id - 1u : n * 2u;
         const uint32_t right = (skewed && n) ? n + 1u : left + 1u;
         as->plan_nodes[capacity + left].parent = root;
         as->plan_nodes[capacity + right].parent = root;
         job->node_kind = HK_AGX3_NODE_INNER;
         job->child_count = 2u;
         /* Inner node child_slot points at the first child's root_slot.
          * Give each inner job consecutive child root_slots? No: plan_jobs
          * only needs valid child_slot for root_word encoding, matching full
          * build bit-for-bit. */
         job->child_slot = (as->jobs - 1u - left) + 2u;
         job->triangle_offsets[0] =
            as->root_offset + left * sizeof(struct vk_ir_box_node);
         job->triangle_offsets[1] =
            as->root_offset + right * sizeof(struct vk_ir_box_node);
      }
   }
   as->next_slot = next_slot;
   as->depth = as->jobs ? (skewed ? as->clusters : 8u) : 0u;
   *as->plan_state = (struct hk_agx3_plan_state){
      .job_count = as->jobs, .groups_y = 1, .groups_z = 1,
      .next_slot = next_slot, .depth = as->depth,
   };
   *as->env_job = (struct hk_agx3_envelope_job){
      .bounds = va(ctx, as->ir) + as->root_offset +
                (as->jobs ? as->jobs - 1u : 0u) * sizeof(struct vk_ir_box_node),
      .output_bvh = va(ctx, as->image),
      .end_slot = next_slot,
      .primitive_count = active,
      .node_count = as->jobs,
      .depth = as->depth,
      .opaque_build_word = as->jobs ? 0u : HK_AGX3_PLAN_EMPTY,
      .resource_id = resource_id,
      .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .leaf_bound = capacity,
   };

   /* Run initial GEN1 full build + retained save phases. */
   write_geom_vertices(as->vertices0, as->half0, as->n0, 0, use_u16, 0, 1.0f, false);
   if (as->geometry_count > 1)
      write_geom_vertices(as->vertices1, as->half1, as->n1, as->n0, true, 0, 1.0f, false);
   populate_ir_from_geoms(as);

   uint32_t *save_ids = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(uint32_t), 4);
   memset(as->image + as->retained_offset, 0x5a, retained_bytes);

   begin(ctx);
   if (as->jobs) {
      const struct hk_agx3_leaf_args leaf_args = {
         .jobs = va(ctx, as->plan_jobs),
         .status = va(ctx, as->status),
         .job_count = as->jobs,
         .counts = va(ctx, as->plan_state),
         .leaf_bound = capacity,
         .slot_bias = slot_bias,
      };
      bind_push(ctx, ctx->leaf[records_first], &leaf_args, sizeof(leaf_args));
      vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(as->jobs, HK_AGX3_NODE_JOBS_PER_GROUP), 1, 1);
      barrier(ctx);
   }
   const struct hk_agx3_envelope_args env_args = {
      .jobs = va(ctx, as->env_job),
      .status = va(ctx, as->env_status),
      .job_count = 1,
      .reserved = 2,
      .metadata = va(ctx, as->meta),
      .ir_header = va(ctx, as->header),
      .retained_offset = as->retained_offset,
      .build_flags = BUILD_FLAGS,
      .node_bound = as->nodes,
      .keep_retained = 0,
      .refit = 0,
   };
   bind_push(ctx, ctx->envelope, &env_args, sizeof(env_args));
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   barrier(ctx);

   {
      static const uint32_t phases[] = {
         HK_AGX3_REFIT_SAVE, HK_AGX3_REFIT_NUMBER,
         HK_AGX3_REFIT_COUNT_LEVELS, HK_AGX3_REFIT_LIST_LEVELS,
      };
      for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
         const struct hk_agx3_refit_args rargs = {
            .retained = va(ctx, as->image) + as->retained_offset,
            .intermediate_bvh = va(ctx, as->ir),
            .header = va(ctx, as->header),
            .plan_nodes = va(ctx, as->plan_nodes),
            .plan_jobs = va(ctx, as->plan_jobs),
            .plan_state = va(ctx, as->plan_state),
            .output_bvh = va(ctx, as->image),
            .root_offset = as->root_offset,
            .leaf_bound = capacity,
            .node_bound = as->nodes,
            .phase = phases[p],
            .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .status = va(ctx, save_ids),
         };
         bind_push(ctx, ctx->refit, &rargs, sizeof(rargs));
         vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(MAX2(as->nodes, 1u), HK_AGX3_REFIT_GROUP_SIZE), 1, 1);
         barrier(ctx);
      }
   }
   submit(ctx);

   assert(*as->env_status == HK_AGX3_LEAF_SUCCESS);
   for (uint32_t j = 0; j < as->jobs; ++j)
      assert(as->status[j] == HK_AGX3_LEAF_SUCCESS);

   /* Verify save() zeroed every arrival counter word in retained storage. */
   if (as->jobs) {
      const uint32_t *arrivals = (const uint32_t *)(as->image + as->retained_offset +
         HK_AGX3_RETAINED_ARRIVALS(as->jobs, as->active));
      for (uint32_t j = 0; j < as->jobs; ++j)
         assert(arrivals[j] == 0u);
   }
}

static void
run_reference_build(struct context *ctx, struct gen1_as *as, bool records_first)
{
   populate_ir_from_geoms(as);
   for (uint32_t j = 0; j < as->jobs; ++j)
      as->plan_jobs[j].output_bvh = va(ctx, as->ref_image);
   as->env_job->output_bvh = va(ctx, as->ref_image);
   memset(as->ref_image, 0, as->retained_offset);
   memset(as->ref_status, 0xff, MAX2(as->nodes, 1u) * sizeof(uint32_t));
   *as->ref_env_status = UINT32_MAX;

   begin(ctx);
   if (as->jobs) {
      const struct hk_agx3_leaf_args leaf_args = {
         .jobs = va(ctx, as->plan_jobs),
         .status = va(ctx, as->ref_status),
         .job_count = as->jobs,
         .counts = va(ctx, as->plan_state),
         .leaf_bound = as->capacity,
         .slot_bias = as->slot_bias,
      };
      bind_push(ctx, ctx->leaf[records_first], &leaf_args, sizeof(leaf_args));
      vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(as->jobs, HK_AGX3_NODE_JOBS_PER_GROUP), 1, 1);
      barrier(ctx);
   }
   const struct hk_agx3_envelope_args env_args = {
      .jobs = va(ctx, as->env_job),
      .status = va(ctx, as->ref_env_status),
      .job_count = 1,
      .reserved = 2,
      .metadata = va(ctx, as->ref_meta),
      .ir_header = va(ctx, as->header),
      .retained_offset = as->retained_offset,
      .build_flags = BUILD_FLAGS,
      .node_bound = as->nodes,
      .keep_retained = 0,
      .refit = 0,
   };
   bind_push(ctx, ctx->envelope, &env_args, sizeof(env_args));
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   submit(ctx);

   /* Restore output_bvh pointers on plan_jobs / env_job. */
   for (uint32_t j = 0; j < as->jobs; ++j)
      as->plan_jobs[j].output_bvh = va(ctx, as->image);
   as->env_job->output_bvh = va(ctx, as->image);
}

static void
verify_arrivals_zero(const struct gen1_as *as)
{
   if (!as->jobs)
      return;
   const uint32_t *arrivals = (const uint32_t *)(as->image + as->retained_offset +
      HK_AGX3_RETAINED_ARRIVALS(as->jobs, as->active));
   for (uint32_t j = 0; j < as->jobs; ++j) {
      if (arrivals[j] != 0u) {
         fprintf(stderr, "LEAKED arrival[%u]=%u (active=%u jobs=%u)\n",
                 j, arrivals[j], as->active, as->jobs);
         abort();
      }
   }
}

static void
verify_image_matches_ref(const struct context *ctx, const struct gen1_as *as)
{
   assert(*as->env_status == HK_AGX3_LEAF_SUCCESS);
   assert(*as->ref_env_status == HK_AGX3_LEAF_SUCCESS);
   assert(as->meta->image_bytes == as->ref_meta->image_bytes);
   assert(as->meta->retained_offset == as->ref_meta->retained_offset);
   assert(as->meta->retained_bytes == as->ref_meta->retained_bytes);
   assert(as->meta->storage_bytes == as->ref_meta->storage_bytes);
   assert(as->meta->build_flags == as->ref_meta->build_flags);
   assert(as->meta->leaf_bound == as->ref_meta->leaf_bound);
   assert(as->meta->node_bound == as->ref_meta->node_bound);
   assert(as->meta->geometry_type == as->ref_meta->geometry_type);
   assert(as->meta->resource_id == as->ref_meta->resource_id);
   assert(as->meta->version == as->ref_meta->version);
   assert(as->meta->native_base == va(ctx, as->image));

   const uint64_t image_bytes = as->meta->image_bytes;
   const uint64_t *got = (const uint64_t *)as->image;
   const uint64_t *ref = (const uint64_t *)as->ref_image;
   assert(image_bytes % 8u == 0u);
   for (uint64_t w = 0; w < image_bytes / 8u; ++w) {
      if (w == 18u) {
         /* Offset +144 holds the image's own native base address. */
         assert(got[w] == va(ctx, as->image));
         assert(ref[w] == va(ctx, as->ref_image));
         continue;
      }
      if (got[w] != ref[w]) {
         fprintf(stderr,
                 "MISMATCH active=%u jobs=%u byte=+%llu: got=0x%016llx ref=0x%016llx\n",
                 as->active, as->jobs, (unsigned long long)(w * 8u),
                 (unsigned long long)got[w], (unsigned long long)ref[w]);
         abort();
      }
   }
}

static void
run_batch_refit(struct context *ctx, struct gen1_as *ases, uint32_t count,
                enum refit_mode mode, bool records_first, bool use_grid,
                bool null_status, uint32_t group_limit)
{
   struct hk_agx3_refit_direct_task *tasks =
      reserve(ctx, count * sizeof(*tasks), 8);
   uint32_t *group_ends = reserve(ctx, count * sizeof(uint32_t), 8);
   uint64_t worst_groups = 0;
   for (uint32_t i = 0; i < count; ++i) {
      struct gen1_as *as = &ases[i];
      memset(as->status, 0xff, MAX2(as->nodes, 1u) * sizeof(uint32_t));
      *as->env_status = UINT32_MAX;
      memset(as->image, 0xcc, as->retained_offset);
      tasks[i] = (struct hk_agx3_refit_direct_task){
         .metadata = va(ctx, as->meta),
         .bounds = va(ctx, as->bounds),
         .output_bvh = va(ctx, as->image),
         .status = null_status ? 0 : va(ctx, as->status),
         .envelope_status = va(ctx, as->env_status),
         .geometries = va(ctx, as->geoms),
         .geometry_count = as->geometry_count,
         .slot_bias = as->slot_bias,
         .leaf_bound = as->capacity,
         .node_bound = as->nodes,
         .resource_id = as->resource_id,
         .build_flags = BUILD_FLAGS,
      };
      worst_groups += MAX2(1u, DIV_ROUND_UP(as->capacity, HK_AGX3_NODE_JOBS_PER_GROUP));
   }

   if (!use_grid) {
      assert(count == 1u);
      const struct hk_agx3_refit_direct_batch_args push = {
         .tasks = va(ctx, tasks),
         .group_ends = 0,
         .count = 1u,
         .base_group = 0u,
      };
      begin(ctx);
      bind_push(ctx, ctx->tiny[records_first][mode], &push, sizeof(push));
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
      submit(ctx);
      return;
   }

   const uint32_t grid_count =
      (uint32_t)DIV_ROUND_UP(worst_groups, (uint64_t)group_limit);
   uint32_t *grids = reserve(ctx, grid_count * HK_AGX3_REFIT_GRID_BYTES, 16);
   const struct hk_agx3_refit_direct_grid_args grid_args = {
      .tasks = va(ctx, tasks),
      .group_ends = va(ctx, group_ends),
      .grid = va(ctx, grids),
      .count = count,
      .max_groups = group_limit,
      .grid_count = grid_count,
   };
   begin(ctx);
   bind_push(ctx, ctx->direct_grid, &grid_args, sizeof(grid_args));
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   submit(ctx);

   uint32_t expected_total = 0;
   for (uint32_t i = 0; i < count; ++i) {
      const uint32_t expected =
         MAX2(1u, DIV_ROUND_UP(ases[i].clusters, HK_AGX3_NODE_JOBS_PER_GROUP));
      const struct hk_agx3_refit_direct_source *src = &tasks[i].source;
      assert(src->first_group == expected_total);
      assert(src->retained == (ases[i].meta->retained_bytes
                                 ? va(ctx, ases[i].image) + ases[i].retained_offset
                                 : 0));
      assert(src->job_count == ases[i].jobs);
      assert(src->active_leaves == ases[i].active);
      assert(src->leaf_jobs == ases[i].clusters);
      expected_total += expected;
      assert(group_ends[i] == expected_total);
   }

   begin(ctx);
   for (uint32_t s = 0; s < grid_count; ++s) {
      const uint32_t *g = grids + s * (HK_AGX3_REFIT_GRID_BYTES / 4u);
      const uint32_t start = s * group_limit;
      const uint32_t expect_groups =
         expected_total > start ? MIN2(expected_total - start, group_limit) : 0u;
      assert(g[0] == expect_groups * HK_AGX3_REFIT_ENCODE_GROUP_SIZE);
      assert(g[1] == 1u && g[2] == 1u);
      assert(g[3] == HK_AGX3_REFIT_ENCODE_GROUP_SIZE);
      assert(g[4] == 1u && g[5] == 1u);
      if (expect_groups) {
         const struct hk_agx3_refit_direct_batch_args push = {
            .tasks = va(ctx, tasks),
            .group_ends = va(ctx, group_ends),
            .count = count,
            .base_group = start,
         };
         bind_push(ctx, ctx->direct[records_first][mode], &push, sizeof(push));
         vkCmdDispatch(ctx->cmd, expect_groups, 1, 1);
      }
   }
   submit(ctx);
}

static void
update_vertices(struct gen1_as *as, uint32_t phase, float scale, bool include_nans)
{
   const bool rev0 = as->geoms[0].index_format != VK_INDEX_TYPE_NONE_KHR;
   write_geom_vertices(as->vertices0, as->half0, as->n0, 0, rev0, phase, scale,
                       include_nans);
   if (as->geometry_count > 1)
      write_geom_vertices(as->vertices1, as->half1, as->n1, as->n0, true, phase,
                          scale, include_nans);
}

static void
test_single_tiny_no_grid(struct context *ctx, enum refit_mode mode,
                         bool records_first)
{
   ctx->used = 0;
   struct gen1_as as;
   setup_as(ctx, &as, mode, 4, 4, false, false, 7, 11, records_first);
   for (uint32_t phase = 1; phase <= 3; ++phase) {
      update_vertices(&as, phase, 1.0f, phase == 2);
      run_reference_build(ctx, &as, records_first);
      run_batch_refit(ctx, &as, 1, mode, records_first, false, phase == 3, 17);
      verify_arrivals_zero(&as);
      verify_image_matches_ref(ctx, &as);
      if (phase != 3)
         assert(as.status[0] == HK_AGX3_LEAF_SUCCESS);
   }
}

static void
test_mixed_size_batch(struct context *ctx, enum refit_mode mode,
                      bool records_first)
{
   ctx->used = 0;
   enum { NUM = 5 };
   static const struct {
      uint32_t active, capacity, slot_bias, res_id;
      bool multiple, skewed;
   } specs[NUM] = {
      {    0,    8,  0,  3, false, false },
      {    1,    1,  5,  4, false, false },
      {   13,   13, 13,  5, true,  false },
      {  257,  257,  9,  6, true,  true  }, /* depth 33 (> 16 levels!) */
      { 8500, 8500, 21,  7, true,  false }, /* > 8192 leaves! */
   };
   struct gen1_as ases[NUM];
   for (unsigned i = 0; i < NUM; ++i) {
      setup_as(ctx, &ases[i], mode, specs[i].active, specs[i].capacity,
               specs[i].multiple, specs[i].skewed, specs[i].slot_bias,
               specs[i].res_id, records_first);
   }

   /* Three consecutive refits (phase 2 tests NaN inactive triangles, phase 3
    * tests production status == 0). */
   for (uint32_t phase = 1; phase <= 3; ++phase) {
      for (unsigned i = 0; i < NUM; ++i) {
         update_vertices(&ases[i], phase, 1.0f, phase == 2);
         run_reference_build(ctx, &ases[i], records_first);
      }
      run_batch_refit(ctx, ases, NUM, mode, records_first, true,
                      phase == 3, REFIT_GROUP_LIMIT);
      for (unsigned i = 0; i < NUM; ++i) {
         verify_arrivals_zero(&ases[i]);
         verify_image_matches_ref(ctx, &ases[i]);
         if (phase != 3) {
            for (uint32_t j = 0; j < ases[i].jobs; ++j)
               assert(ases[i].status[j] == HK_AGX3_LEAF_SUCCESS);
         }
      }
   }
   printf("gen1_direct_refit batch ok: records_first=%u mode=%u (0, 1, 13, 257 skewed, 8500)\n",
          records_first, mode);
}

/* Cross both the subgroup search window and the 64-task grid scan.
 * Uneven work counts and slices exercise starts in the middle of a task. */
static void
test_multi_chunk_batch(struct context *ctx)
{
   ctx->used = 0;
   enum { NUM = HK_AGX3_REFIT_GROUP_SIZE + 3 };
   struct gen1_as ases[NUM];
   for (unsigned i = 0; i < NUM; ++i) {
      const uint32_t n = 1 + (i * 17) % 97;
      setup_as(ctx, &ases[i], MODE_F32, n, n, false, false, i, i + 1, true);
      update_vertices(&ases[i], 1, 1.0f, false);
      run_reference_build(ctx, &ases[i], true);
   }
   run_batch_refit(ctx, ases, NUM, MODE_F32, true, true, true, REFIT_GROUP_LIMIT);
   for (unsigned i = 0; i < NUM; ++i) {
      verify_arrivals_zero(&ases[i]);
      verify_image_matches_ref(ctx, &ases[i]);
   }
}

static void
test_refused_and_recovery(struct context *ctx, bool records_first)
{
   ctx->used = 0;
   struct gen1_as as;
   setup_as(ctx, &as, MODE_F32, 257, 257, true, true, 3, 19, records_first);

   /* Huge surface area (area overflows f32 -> clamped reciprocal). */
   update_vertices(&as, 1, 1e19f, false);
   run_reference_build(ctx, &as, records_first);
   run_batch_refit(ctx, &as, 1, MODE_F32, records_first, true, false, REFIT_GROUP_LIMIT);
   verify_arrivals_zero(&as);
   verify_image_matches_ref(ctx, &as);

   /* Overflowing bounds (hi - origin_down(lo) == +inf -> refused header,
    * readiness == 0, NaN bounds, AND every arrival counter still reset to 0!). */
   update_vertices(&as, 2, 1e38f, false);
   run_batch_refit(ctx, &as, 1, MODE_F32, records_first, true, false, REFIT_GROUP_LIMIT);
   assert(*as.env_status != HK_AGX3_LEAF_SUCCESS);
   const uint32_t *hdr = (const uint32_t *)as.image;
   assert(hdr[160 / 4] == 0u); /* readiness == 0 */
   for (unsigned i = 0; i < 6; ++i)
      assert(hdr[80 / 4 + i] == 0x7fc00000u); /* NaN bounds */
   verify_arrivals_zero(&as);

   /* Immediate valid refit on the same BLAS recovers cleanly bit-for-bit! */
   update_vertices(&as, 3, 1.0f, true);
   run_reference_build(ctx, &as, records_first);
   run_batch_refit(ctx, &as, 1, MODE_F32, records_first, true, false, REFIT_GROUP_LIMIT);
   verify_arrivals_zero(&as);
   verify_image_matches_ref(ctx, &as);
   printf("gen1_direct_refit refused+recovery ok: records_first=%u\n", records_first);
}

static void
test_invalid_metadata_and_bounds(struct context *ctx)
{
   for (unsigned mode_case = 0; mode_case < 3; ++mode_case) {
      for (unsigned use_grid = 0; use_grid < 2; ++use_grid) {
         ctx->used = 0;
         struct gen1_as as;
         setup_as(ctx, &as, MODE_F32, 8, 8, false, false, 1, 7, true);
         if (mode_case == 0)
            as.meta->version = 0;
         else if (mode_case == 1)
            as.meta->native_base = 0;
         else {
            struct hk_agx3_retained_state *saved =
               (void *)(as.image + as.retained_offset);
            saved->job_count = as.nodes + 1;
         }

         struct hk_agx3_refit_direct_task *task =
            reserve(ctx, sizeof(*task), 8);
         uint32_t *group_ends = reserve(ctx, sizeof(uint32_t), 8);
         uint32_t *grid = reserve(ctx, HK_AGX3_REFIT_GRID_BYTES, 8);
         *as.env_status = UINT32_MAX;
         memset(as.image, 0xcc, as.retained_offset);
         *task = (struct hk_agx3_refit_direct_task){
            .metadata = va(ctx, as.meta),
            .bounds = va(ctx, as.bounds),
            .output_bvh = va(ctx, as.image),
            .status = va(ctx, as.status),
            .envelope_status = va(ctx, as.env_status),
            .geometries = va(ctx, as.geoms),
            .geometry_count = as.geometry_count,
            .slot_bias = as.slot_bias,
            .leaf_bound = as.capacity,
            .node_bound = as.nodes,
            .resource_id = as.resource_id,
            .build_flags = BUILD_FLAGS,
         };

         if (use_grid) {
            const struct hk_agx3_refit_direct_grid_args gargs = {
               .tasks = va(ctx, task),
               .group_ends = va(ctx, group_ends),
               .grid = va(ctx, grid),
               .count = 1u,
               .max_groups = REFIT_GROUP_LIMIT,
               .grid_count = 1u,
            };
            begin(ctx);
            bind_push(ctx, ctx->direct_grid, &gargs, sizeof(gargs));
            vkCmdDispatch(ctx->cmd, 1, 1, 1);
            barrier(ctx);
            const struct hk_agx3_refit_direct_batch_args bargs = {
               .tasks = va(ctx, task),
               .group_ends = va(ctx, group_ends),
               .count = 1u,
               .base_group = 0u,
            };
            bind_push(ctx, ctx->direct[1][MODE_F32], &bargs, sizeof(bargs));
            vkCmdDispatch(ctx->cmd, 1, 1, 1);
            submit(ctx);
            assert(task->source.retained == 0);
            assert(task->source.job_count == 0);
            assert(task->source.leaf_jobs == 0);
         } else {
            const struct hk_agx3_refit_direct_batch_args bargs = {
               .tasks = va(ctx, task),
               .group_ends = 0,
               .count = 1u,
               .base_group = 0u,
            };
            begin(ctx);
            bind_push(ctx, ctx->tiny[1][MODE_F32], &bargs, sizeof(bargs));
            vkCmdDispatch(ctx->cmd, 1, 1, 1);
            submit(ctx);
         }
         assert(*as.env_status == HK_AGX3_LEAF_SUCCESS);
         const uint32_t *hdr = (const uint32_t *)as.image;
         assert(hdr[160 / 4] == 0u);
         for (unsigned i = 0; i < 6; ++i)
            assert(hdr[80 / 4 + i] == 0x7fc00000u);
      }
   }
   puts("gen1_direct_refit invalid metadata+bounds ok");
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      puts("A Vulkan CPU device with clustered subgroups of 8 to 32 lanes is required");
      return 77;
   }

   for (unsigned rf = 0; rf < 2; ++rf) {
      for (enum refit_mode mode = MODE_GENERIC; mode < MODE_COUNT; ++mode) {
         test_single_tiny_no_grid(&ctx, mode, rf != 0);
         test_mixed_size_batch(&ctx, mode, rf != 0);
      }
      test_refused_and_recovery(&ctx, rf != 0);
   }

   test_multi_chunk_batch(&ctx);
   test_invalid_metadata_and_bounds(&ctx);
   finish(&ctx);
   puts("PASS hk_gen1_direct_refit");
   return 0;
}
