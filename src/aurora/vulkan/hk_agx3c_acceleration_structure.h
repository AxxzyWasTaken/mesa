#pragma once
#include "hk_acceleration_structure.h"

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdBuildAccelerationStructuresKHR(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdBuildAccelerationStructuresIndirectKHR(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkDeviceAddress *pIndirectDeviceAddresses,
   const uint32_t *pIndirectStrides,
   const uint32_t *const *ppMaxPrimitiveCounts);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyAccelerationStructureKHR(
   VkCommandBuffer commandBuffer, const VkCopyAccelerationStructureInfoKHR *info);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureToMemoryInfoKHR *info);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyMemoryToAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToAccelerationStructureInfoKHR *info);
VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CreateAccelerationStructureKHR(VkDevice device,
   const VkAccelerationStructureCreateInfoKHR *info,
   const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out);
VKAPI_ATTR VkResult VKAPI_CALL hk_m5_backend_CreateAccelerationStructure2KHR(
   VkDevice device, const VkAccelerationStructureCreateInfo2KHR *info,
   const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out);
VkResult hk_m5_backend_register_as(VkDevice device,
                                   const VkAllocationCallbacks *alloc,
                                   VkAccelerationStructureKHR *out,
                                   VkDeviceAddress replay_address);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_DestroyAccelerationStructureKHR(VkDevice device, VkAccelerationStructureKHR handle,
                                   const VkAllocationCallbacks *alloc);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_GetAccelerationStructureBuildSizesKHR(
   VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
   const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
   const uint32_t *pMaxPrimitiveCounts,
   VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo);
VKAPI_ATTR VkDeviceAddress VKAPI_CALL
hk_m5_backend_GetAccelerationStructureDeviceAddressKHR(
   VkDevice _device, const VkAccelerationStructureDeviceAddressInfoKHR *info);
VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_GetDeviceAccelerationStructureCompatibilityKHR(
   VkDevice _device, const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility);
VkResult
hk_m5_backend_cmd_build_agx3_from_ir(VkCommandBuffer command_buffer,
                        const struct hk_agx3_plan_args *args,
                        VkDeviceAddress node_status,
                        VkDeviceAddress envelope_status);
VkResult
hk_m5_backend_device_init_accel_struct_state(struct hk_device *dev);

/* The generated grid and refit data are private to CDM. Keep dstStageMask
 * compute-only so hk_sync_dependency_kinds() does not pull graphics tiling
 * behind refit grid setup, while naming INDIRECT_COMMAND_READ_BIT so
 * pending_indirect_arg_flush tracks indirect refit visibility on chips
 * without agx_chip_cdm_indirect_arg_weak().
 */
static inline const VkDependencyInfo *
hk_m5_update_barrier_info(void)
{
   static const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   static const VkDependencyInfo dependency = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
   };
   return &dependency;
}

bool hk_m5_can_batch_static_envelopes(
   const struct vk_acceleration_structure_build_state *states, uint32_t count);

bool hk_m5_as_build_pending_try_queue(
   struct hk_cmd_buffer *cmd, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   bool *flushed_prior_out);

/* Match the phase numbers in agx3c_legacy_plan.comp. */
enum hk_m5_plan_phase {
   HK_M5_PLAN_INIT,
   HK_M5_PLAN_LINK,
   HK_M5_PLAN_CLASSIFY,
   HK_M5_PLAN_EMIT,
   HK_M5_PLAN_FINISH,
   HK_M5_PLAN_EXPAND = 6,
   HK_M5_PLAN_ADVANCE,
   HK_M5_PLAN_DRAIN,
   HK_M5_PLAN_PREFIX,
};

#define HK_M5_MAX_PARALLEL_WAVES 5
#define HK_M5_PLAN_PREFIX_CAPACITY (8u * 8u * 8u)

struct hk_m5_plan_schedule {
   uint8_t count;
   uint8_t phase[3 + 2 * HK_M5_MAX_PARALLEL_WAVES];
};

/* Updatable builds retain binary-collapse topology for refit; fast builds
 * select the same fixed-round binary-collapse planner without saving refit
 * metadata. Matches agx3c_legacy_plan.comp. */
static inline bool
hk_m5_plan_use_binary_collapse(VkBuildAccelerationStructureFlagsKHR build_flags)
{
   return (build_flags &
           (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR)) != 0;
}

/* Above one parallel expansion (512 * 8 leaves), the greedy planner
 * needs at least seven phases, including an indirect expansion for each
 * wave and a single-workgroup drain. Bound large TLAS builds to the five
 * direct phases of binary collapse. Leave BLAS topology and pairing alone.
 *
 * Only the private encoding push and its host schedule see this hint. The
 * common IR builder, Morton sort and retained metadata use the API flags.
 */
static inline VkBuildAccelerationStructureFlagsKHR
hk_m5_plan_encode_flags(VkGeometryTypeKHR geometry_type, uint32_t leaves,
                        VkBuildAccelerationStructureFlagsKHR flags)
{
   if (geometry_type != VK_GEOMETRY_TYPE_INSTANCES_KHR ||
       leaves <= HK_M5_PLAN_PREFIX_CAPACITY * 8u ||
       hk_m5_plan_use_binary_collapse(flags))
      return flags;

   return (flags & ~VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR) |
          VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
}

/* Pair adjacent triangles only on multi-dispatch static trace-oriented BLASes.
 * Small static builds stay on the single-workgroup fused planner, fast builds
 * skip pairing to minimize build latency, and updatable builds keep one record
 * per triangle because shared coordinates at build time can diverge on refit. */
static inline bool
hk_m5_plan_use_pairs(VkGeometryTypeKHR geometry_type, uint32_t node_bound,
                     uint32_t fused_max_nodes,
                     VkBuildAccelerationStructureFlagsKHR build_flags)
{
   return node_bound > fused_max_nodes &&
          geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
          !hk_m5_plan_use_binary_collapse(build_flags);
}

static inline bool
hk_m5_plan_is_fused(uint32_t node_bound, uint32_t fused_max_nodes, bool pairs)
{
   return !pairs && node_bound <= fused_max_nodes;
}

/* Whether every geometry of a build has the same opacity, so that no triangle
 * leaf can mix opaque and non-opaque records and the planner need not look. */
static inline bool
hk_m5_plan_homogeneous_opacity(
   const VkAccelerationStructureBuildGeometryInfoKHR *info)
{
   VkGeometryFlagsKHR first = 0;
   for (uint32_t i = 0; i < info->geometryCount; ++i) {
      const VkGeometryFlagsKHR flags =
         info->pGeometries ? info->pGeometries[i].flags
                           : info->ppGeometries[i]->flags;
      if (i == 0)
         first = flags;
      else if ((flags ^ first) & VK_GEOMETRY_OPAQUE_BIT_KHR)
         return false;
   }
   return true;
}

/* Schedule each build independently. Round i of all schedules shares one
 * barrier. Updatable and PREFER_FAST_BUILD plans use the fixed parallel
 * binary-collapse schedule, as do large TLASes. Other static builds run
 * greedy BVH8 expansion and drain any remaining skewed subtrees.
 */
static inline struct hk_m5_plan_schedule
hk_m5_schedule_plan(uint32_t leaves, bool fused, bool use_binary_collapse)
{
   struct hk_m5_plan_schedule s = {0};
   s.phase[s.count++] = HK_M5_PLAN_INIT;
   if (fused)
      return s;

   s.phase[s.count++] = HK_M5_PLAN_LINK;
   if (use_binary_collapse) {
      s.phase[s.count++] = HK_M5_PLAN_CLASSIFY;
      s.phase[s.count++] = HK_M5_PLAN_EMIT;
      s.phase[s.count++] = HK_M5_PLAN_FINISH;
      return s;
   }

   /* One workgroup can process the first three frontiers (1, 8, 64). */
   uint32_t capacity = HK_M5_PLAN_PREFIX_CAPACITY;
   if (leaves <= capacity) {
      s.phase[s.count++] = HK_M5_PLAN_DRAIN;
      return s;
   }

   s.phase[s.count++] = HK_M5_PLAN_PREFIX;
   for (unsigned w = 0; w < HK_M5_MAX_PARALLEL_WAVES; w++) {
      s.phase[s.count++] = HK_M5_PLAN_EXPAND;
      capacity *= 8;
      if (capacity >= leaves || w + 1 == HK_M5_MAX_PARALLEL_WAVES)
         break;
      s.phase[s.count++] = HK_M5_PLAN_ADVANCE;
   }
   s.phase[s.count++] = HK_M5_PLAN_DRAIN;
   return s;
}

enum hk_m5_direct_refit_mode {
   HK_M5_DIRECT_REFIT_GENERIC,
   HK_M5_DIRECT_REFIT_F32,
   HK_M5_DIRECT_REFIT_F16,
   HK_M5_DIRECT_REFIT_MODE_COUNT,
};

struct hk_m5_direct_refit_batch {
   uint32_t *order;
   uint32_t count;
};

uint32_t hk_m5_partition_updates(
   const struct vk_acceleration_structure_build_state *states,
   uint32_t *order, uint32_t count,
   struct hk_m5_direct_refit_batch direct[HK_M5_DIRECT_REFIT_MODE_COUNT]);
void
hk_m5_native_build_config(VkDevice device,
                          struct vk_acceleration_structure_build_state *state);
VkDeviceSize
hk_m5_get_as_size(VkDevice _device,
                  const struct vk_acceleration_structure_build_state *state);
VkDeviceSize
hk_m5_encode_scratch_size(VkDevice _device,
                          const struct vk_acceleration_structure_build_state *state);
VkDeviceSize
hk_m5_update_scratch_size(VkDevice device,
                          const struct vk_acceleration_structure_build_state *state);

struct nir_shader;
VkResult
hk_m5_direct_refit_stage_to_nir(struct vk_device *device,
                                const VkPipelineShaderStageCreateInfo *stage,
                                struct nir_shader **nir);
