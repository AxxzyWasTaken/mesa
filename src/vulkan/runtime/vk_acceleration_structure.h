/*
 * Copyright © 2021 Bas Nieuwenhuizen
 * Copyright © 2023 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#ifndef VK_ACCELERATION_STRUCTURE_H
#define VK_ACCELERATION_STRUCTURE_H

#include "vk_buffer.h"
#include "vk_meta.h"
#include "vk_object.h"

#include "bvh/vk_bvh_defines.h"

#ifdef __cplusplus
extern "C" {
#endif

enum vk_acceleration_structure_build_step {
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_TOP,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_INIT_SCRATCH,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_BUILD_LEAVES,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_PRESPLIT_TRIANGLES,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_MORTON_SORT,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_PAIR_TRIANGLES,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_ID_PREFIX_SUM,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_LBVH_MAIN,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_LBVH_GENERATE_IR,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_PLOC_BUILD_INTERNAL,
   VK_ACCELERATION_STRUCTURE_BUILD_STEP_HPLOC_BUILD_INTERNAL,
};

struct vk_acceleration_structure_build_marker {
   enum vk_acceleration_structure_build_step step;
   union {
      struct {
         uint32_t blas_count;
         uint32_t tlas_count;
      } top; /* Used for VK_ACCELERATION_STRUCTURE_BUILD_STEP_TOP */
      struct {
         uint32_t pass;
         uint32_t key;
         uint32_t leaf_node_count;
         uint32_t internal_node_count;
      } encode; /* Used for VK_ACCELERATION_STRUCTURE_BUILD_STEP_ENCODE, VK_ACCELERATION_STRUCTURE_BUILD_STEP_UPDATE */
   };
};

struct vk_acceleration_structure {
   struct vk_object_base base;

   struct vk_buffer *buffer;

   uint64_t addr;
   uint64_t offset;
   uint64_t size;

   /* Optional driver index into a native acceleration-structure table. */
   uint32_t driver_resource_id;
};

static inline VkDeviceAddress
vk_acceleration_structure_get_va(const struct vk_acceleration_structure *accel_struct)
{
   if (accel_struct->buffer) {
      return vk_buffer_address(accel_struct->buffer, accel_struct->offset);
   } else {
      assert(accel_struct->addr != 0);
      return accel_struct->addr;
   }
}

VK_DEFINE_NONDISP_HANDLE_CASTS(vk_acceleration_structure, base, VkAccelerationStructureKHR,
                               VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR)

#define MAX_ENCODE_PASSES 5
#define MAX_UPDATE_PASSES 2

enum vk_internal_build_type {
   VK_INTERNAL_BUILD_TYPE_LBVH,
   VK_INTERNAL_BUILD_TYPE_PLOC,
   VK_INTERNAL_BUILD_TYPE_HPLOC,
   VK_INTERNAL_BUILD_TYPE_UPDATE,
};

struct vk_build_config {
   enum vk_internal_build_type internal_type;
   bool updateable;
   bool u64_keys;
   bool packed_u64_keys;
   /* Give Morton codes the same cell size on every axis, within the limits of
    * morton_extent(). */
   bool uniform_morton;
   /* H-PLOC credits a merge with part of the surface area of the two clusters,
    * for trees of less surface area. */
   bool hploc_merge_credit;
   /* Leave out instances whose bounds are infinite. For encoders that refuse a
    * structure with such bounds; others can keep and hit them. */
   bool finite_instance_bounds;
   bool late_pair_compression;
   /* Spatially pre-split large diagonal opaque triangles before Morton sort
    * and tree construction to reduce AABB overlap and traversal work. */
   bool triangle_presplit;
   uint32_t build_flags;
};

struct vk_scratch_layout {
   uint32_t size;
   uint32_t update_size;

   uint32_t header_offset;

   /* Used for BUILD only. */

   uint32_t sort_buffer_offset[2];
   uint32_t sort_internal_offset;

   uint32_t prefix_sum_partition_offset;
   uint32_t lbvh_node_offset;
   uint32_t hploc_ranges_offset;

   uint32_t ir_offset;
   uint32_t internal_node_offset;
};

struct vk_acceleration_structure_build_state {
   const VkAccelerationStructureBuildGeometryInfoKHR *build_info;
   const VkAccelerationStructureBuildRangeInfoKHR *build_range_infos;
   VkDeviceAddress indirect_addr;
   uint32_t indirect_stride;
   uint32_t orig_leaf_node_count;
   uint32_t leaf_node_count;
   uint32_t internal_node_count;
   struct vk_scratch_layout scratch;
   struct vk_build_config config;

   /* Internal state of vk_acceleration_structure.c */
   uint32_t scratch_offset;
   bool processed;
   bool fused_leaf_morton;
   uint32_t fused_geom_index;

   uint32_t morton_sort_dispatch_size;
   uint32_t morton_sort_passes;

   uint32_t last_encode_pass;
};

struct vk_acceleration_structure_build_args {
   uint32_t subgroup_size;
   uint32_t bvh_bounds_offset;
   uint32_t root_flags_offset;
   uint32_t morton_sort_workgroup_size;
   uint32_t morton_sort_kvs_per_thread;
   bool propagate_cull_flags;
   bool emit_markers;
   bool has_update;
   bool morton_phase_dispatch;
   /* H-PLOC builds of at most this many leaves use the neighbour search that
    * exchanges candidates by subgroup shuffles instead of shared atomics: the
    * same tree, with shorter dependency chains, which wins on small builds and
    * can lose on large ones. 0 = never.
    */
   uint32_t hploc_shuffle_max_leaves;
   /* Top-level H-PLOC builds larger than that look for a merge partner among
    * 5 neighbours on each side instead of 16, also by subgroup shuffles. The
    * tree differs, but its surface area cost stays within a few percent. A
    * top level is usually rebuilt every frame, so its build time counts.
    */
   bool hploc_short_search_tlas;
};

struct vk_acceleration_structure_build_ops {
   void (*begin_debug_marker)(VkCommandBuffer commandBuffer,
                              struct vk_acceleration_structure_build_marker *marker);
   void (*end_debug_marker)(VkCommandBuffer commandBuffer,
                            struct vk_acceleration_structure_build_marker *marker);

   void (*get_build_config)(VkDevice device, struct vk_acceleration_structure_build_state *state);

   VkDeviceSize (*get_as_size)(VkDevice device, const struct vk_acceleration_structure_build_state *state);
   VkDeviceSize (*get_encode_scratch_size)(VkDevice device, const struct vk_acceleration_structure_build_state *state);
   VkDeviceSize (*get_update_scratch_size)(VkDevice device, const struct vk_acceleration_structure_build_state *state);

   /* Initialize the scratch of every build: the IR header of non-update
    * builds and the update scratch. The driver emits whatever barriers its
    * writes need before compute shaders read them. Takes precedence over
    * init_update_scratch.
    */
   void (*init_scratch)(VkCommandBuffer cmd_buffer, const struct vk_acceleration_structure_build_state *states, uint32_t build_count);
   /* Alternative to init_scratch: the common code writes the IR headers via
    * vk_device::write_buffer_cp and calls this only for update builds.
    * Return true when update scratch was written and needs a flush.
    */
   bool (*init_update_scratch)(VkCommandBuffer cmd_buffer, const struct vk_acceleration_structure_build_state *states, uint32_t build_count);

   void (*encode)(VkCommandBuffer commandBuffer, struct vk_device *device, struct vk_meta_device *meta,
                  const struct vk_acceleration_structure_build_args *args, struct vk_acceleration_structure_build_state *states,
                  uint32_t build_count, bool flushed_compute_after_init_scratch);

   VkResult (*build_leaves)(VkCommandBuffer commandBuffer, struct vk_device *device,
                            struct vk_meta_device *meta,
                            const struct vk_acceleration_structure_build_args *args,
                            struct vk_acceleration_structure_build_state *states,
                            uint32_t build_count, uint32_t build_flags);
   bool allow_fused_leaf_morton;
   /* Number the leaves of updateable indirect builds, and of their updates, by
    * the real primitive counts instead of the largest possible ones. Only the
    * real counts of an update have to match those of the build, so a driver
    * that finds a primitive by its leaf place in an update needs this.
    */
   bool dense_indirect_leaves;

   const uint32_t *leaf_spirv_override;
   size_t leaf_spirv_override_size;

   /* Replaces the fused leaf and Morton pass. Unlike leaf_spirv_override, this
    * does not turn that pass off. */
   const uint32_t *leaf_morton_spirv_override;
   size_t leaf_morton_spirv_override_size;

   const uint32_t *pair_triangles_spirv_override;
   size_t pair_triangles_spirv_override_size;

   /* Optional hook called on a vk_meta pipeline cache miss before compiling
    * a common BVH build pipeline, so a driver pre-warming BVH pipelines in
    * the background can join or cancel the matching pre-warm job. */
   void (*prewarm_wait)(struct vk_device *device,
                        enum vk_meta_object_key_type type,
                        uint32_t build_flags);
};

typedef VkResult (*vk_build_stage_cb)(VkCommandBuffer commandBuffer, struct vk_device *device,
                                      struct vk_meta_device *meta,
                                      const struct vk_acceleration_structure_build_args *args,
                                      struct vk_acceleration_structure_build_state *states,
                                      uint32_t build_count, uint32_t build_flags);

VkResult
vk_build_stage(vk_build_stage_cb cb, VkCommandBuffer commandBuffer, struct vk_device *device,
               struct vk_meta_device *meta, const struct vk_acceleration_structure_build_args *args,
               struct vk_acceleration_structure_build_state *states, uint32_t build_count,
               uint32_t build_flags_mask, bool update);

void vk_bvh_build_barrier_compute_to_compute(VkCommandBuffer commandBuffer, bool indirect_dst);
void vk_bvh_build_barrier_transfer_to_compute(VkCommandBuffer commandBuffer);
void vk_bvh_build_barrier_compute_to_host(VkCommandBuffer commandBuffer);

VkResult vk_get_bvh_build_pipeline_layout(struct vk_device *device, struct vk_meta_device *meta,
                                          unsigned push_constant_size, VkPipelineLayout *layout);

VkResult vk_get_bvh_build_pipeline_spv(struct vk_device *device, struct vk_meta_device *meta,
                                       enum vk_meta_object_key_type type, const uint32_t *spv,
                                       uint32_t spv_size, unsigned push_constant_size,
                                       const struct vk_acceleration_structure_build_args *args,
                                       uint32_t flags, VkPipeline *pipeline,
                                       bool unaligned_dispatch);

VkResult vk_prewarm_bvh_build_pipeline_spv(struct vk_device *device, struct vk_meta_device *meta,
                                           enum vk_meta_object_key_type type, const uint32_t *spv,
                                           uint32_t spv_size, unsigned push_constant_size,
                                           const struct vk_acceleration_structure_build_args *args,
                                           uint32_t flags, bool unaligned_dispatch);

VkResult vk_prewarm_bvh_build_pipeline(struct vk_device *device, struct vk_meta_device *meta,
                                       enum vk_meta_object_key_type type,
                                       const struct vk_acceleration_structure_build_args *args,
                                       uint32_t flags);

/* Refresh leaf IR while retaining an existing internal topology. */
VkResult vk_cmd_build_as_leaves(VkCommandBuffer commandBuffer, struct vk_device *device,
                                struct vk_meta_device *meta,
                                const struct vk_acceleration_structure_build_args *args,
                                const struct vk_acceleration_structure_build_state *state);

void vk_cmd_build_acceleration_structures(VkCommandBuffer cmdbuf,
                                          struct vk_device *device,
                                          struct vk_meta_device *meta,
                                          uint32_t info_count,
                                          const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
                                          const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
                                          const struct vk_acceleration_structure_build_args *args);

void vk_cmd_build_acceleration_structures_indirect(VkCommandBuffer cmdbuf,
                                                   struct vk_device *device,
                                                   struct vk_meta_device *meta,
                                                   uint32_t info_count,
                                                   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
                                                   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
                                                   const VkDeviceAddress *pIndirectDeviceAddresses,
                                                   const uint32_t *pIndirectStrides,
                                                   const struct vk_acceleration_structure_build_args *args);

void vk_get_as_build_sizes(VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
                           const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
                           const uint32_t *pMaxPrimitiveCounts,
                           VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo,
                           const struct vk_acceleration_structure_build_args *args);

bool vk_acceleration_struct_vtx_format_supported(VkFormat format);

static inline VkGeometryTypeKHR
vk_get_as_geometry_type(const VkAccelerationStructureBuildGeometryInfoKHR *build_info)
{
   if (build_info->geometryCount) {
      if (build_info->pGeometries)
         return build_info->pGeometries[0].geometryType;
      else
         return build_info->ppGeometries[0]->geometryType;
   }

   /* If there are no geometries, the geometry type shouldn't matter, but
    * return something.
    */
   return VK_GEOMETRY_TYPE_TRIANGLES_KHR;
}

#define VK_PRESPLIT_MIN_LEAVES       64u
#define VK_PRESPLIT_MAX_TOTAL_LEAVES 8000000u

/* Extra leaf slots reserved for spatial triangle pre-splitting. The total
 * leaf count (orig_leaf_count + extra) is monotonically non-decreasing in
 * orig_leaf_count so size queries for max primitive counts always cover
 * builds with fewer primitives. */
static inline uint32_t
vk_presplit_extra_leaf_count(uint32_t orig_leaf_count)
{
   if (orig_leaf_count < VK_PRESPLIT_MIN_LEAVES ||
       orig_leaf_count >= VK_PRESPLIT_MAX_TOTAL_LEAVES)
      return 0;
   uint32_t extra = orig_leaf_count / 4u;
   uint32_t max_extra = VK_PRESPLIT_MAX_TOTAL_LEAVES - orig_leaf_count;
   return extra < max_extra ? extra : max_extra;
}

/* Whether a bottom-level triangle build reserves extra leaf slots for spatial
 * triangle pre-splitting. Depends only on fields guaranteed to match between
 * vkGetAccelerationStructureBuildSizesKHR and vkCmdBuildAccelerationStructuresKHR
 * (independent of build_info->mode and per-geometry flags). */
static inline bool
vk_as_can_presplit_triangles(const VkAccelerationStructureBuildGeometryInfoKHR *build_info,
                             uint32_t orig_leaf_count)
{
   if (build_info->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
      return false;
   if (vk_presplit_extra_leaf_count(orig_leaf_count) == 0)
      return false;
   if (build_info->flags & (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR))
      return false;
   if (build_info->geometryCount == 0 ||
       vk_get_as_geometry_type(build_info) != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
      return false;

   for (uint32_t i = 0; i < build_info->geometryCount; ++i) {
      const VkAccelerationStructureGeometryKHR *geom =
         build_info->pGeometries ? &build_info->pGeometries[i]
                                 : build_info->ppGeometries[i];
      if (geom->geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
         return false;
   }
   return true;
}

/* Whether a build-time command should execute the triangle pre-split passes.
 * Requires at least one opaque geometry and skips splitting whenever any
 * opaque geometry forbids duplicate any-hit invocations (for rays/instances
 * that override opacity with FORCE_NO_OPAQUE). */
static inline bool
vk_as_should_run_presplit(const VkAccelerationStructureBuildGeometryInfoKHR *build_info)
{
   bool any_opaque = false;
   for (uint32_t i = 0; i < build_info->geometryCount; ++i) {
      const VkAccelerationStructureGeometryKHR *geom =
         build_info->pGeometries ? &build_info->pGeometries[i]
                                 : build_info->ppGeometries[i];
      if (geom->geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
         return false;
      if (geom->flags & VK_GEOMETRY_OPAQUE_BIT_KHR) {
         if (geom->flags & VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR)
            return false;
         any_opaque = true;
      }
   }
   return any_opaque;
}

struct vk_bvh_geometry_data
vk_fill_geometry_data(VkAccelerationStructureTypeKHR type, uint32_t first_id, uint32_t geom_index,
                      const VkAccelerationStructureGeometryKHR *geometry,
                      const VkAccelerationStructureBuildRangeInfoKHR *build_range_info);

void vk_accel_struct_cmd_begin_debug_marker_formatted(VkCommandBuffer commandBuffer, const char *format, ...);

void vk_accel_struct_cmd_begin_debug_marker(VkCommandBuffer commandBuffer,
                                            struct vk_acceleration_structure_build_marker *marker);

void vk_accel_struct_cmd_end_debug_marker(VkCommandBuffer commandBuffer,
                                          struct vk_acceleration_structure_build_marker *marker);

/* leaf_args::leaf_count of a driver that sets dense_indirect_leaves. */
static inline uint32_t
vk_dense_indirect_leaf_count(const struct vk_acceleration_structure_build_state *state)
{
   if (!state->indirect_addr ||
       !(state->config.build_flags & VK_BUILD_FLAG_ALWAYS_ACTIVE))
      return 0;

   uint32_t leaf_count = 0;
   for (uint32_t i = 0; i < state->build_info->geometryCount; i++)
      leaf_count += state->build_range_infos[i].primitiveCount;
   return leaf_count;
}

static inline uint32_t
vk_ir_node_size(VkGeometryTypeKHR geometry_type, uint32_t build_flags)
{
   uint32_t size = 0;
   if (geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
      size = sizeof(struct vk_ir_triangle_node);
      if (build_flags & VK_BUILD_FLAG_HAS_QUADS)
         size += sizeof(struct vk_ir_triangle_node_quad);
   } else if (geometry_type == VK_GEOMETRY_TYPE_AABBS_KHR) {
      size = sizeof(struct vk_ir_aabb_node);
   } else {
      size = sizeof(struct vk_ir_instance_node);
   }
   return size;
}

/* The internal node count is updated in lbvh_build_internal for LBVH
 * and from the PLOC shader for PLOC.
 */
#define VK_IR_HEADER_INIT                                             \
   (struct vk_ir_header) {                                            \
      .min_bounds = {0x7fffffff, 0x7fffffff, 0x7fffffff},             \
      .max_bounds = {0x80000000, 0x80000000, 0x80000000},             \
      .dispatch_size_y = 1,                                           \
      .dispatch_size_z = 1,                                           \
      .sync_data =                                                    \
         {                                                            \
            /* Will be updated by the first PLOC shader invocation */ \
            .task_counts = {TASK_INDEX_INVALID, TASK_INDEX_INVALID},  \
            .current_phase_end_counter = TASK_INDEX_INVALID,          \
         },                                                           \
   }

#ifdef __cplusplus
}
#endif

#endif
