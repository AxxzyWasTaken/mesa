/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for M5 cross-call vkCmdBuildAccelerationStructuresKHR coalescing,
 * deep-copy isolation, conservative VA hazard detection, and drain points.
 */

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "hk_agx3c_acceleration_structure.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "vk_acceleration_structure.h"

struct recorded_batch {
   uint32_t info_count;
   VkAccelerationStructureTypeKHR type;
   VkAccelerationStructureKHR dst[16];
   VkAccelerationStructureKHR src[16];
   VkBuildAccelerationStructureModeKHR mode[16];
   VkDeviceAddress scratch[16];
   uint32_t geom_count[16];
   uint32_t first_prim_count[16];
   VkDeviceAddress first_vtx_addr[16];
};

static struct recorded_batch g_batches[32];
static uint32_t g_batch_count = 0;

void __real_hk_m5_as_build_pending_flush(struct hk_cmd_buffer *cmd);
void __wrap_hk_m5_as_build_pending_flush(struct hk_cmd_buffer *cmd);
void __wrap_vk_cmd_build_acceleration_structures_indirect(
   VkCommandBuffer cmdbuf, struct vk_device *device,
   struct vk_meta_device *meta, uint32_t info_count,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   const VkDeviceAddress *pIndirectDeviceAddresses,
   const uint32_t *pIndirectStrides,
   const struct vk_acceleration_structure_build_args *args);

void
__wrap_vk_cmd_build_acceleration_structures_indirect(
   VkCommandBuffer cmdbuf, struct vk_device *device,
   struct vk_meta_device *meta, uint32_t info_count,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   const VkDeviceAddress *pIndirectDeviceAddresses,
   const uint32_t *pIndirectStrides,
   const struct vk_acceleration_structure_build_args *args)
{
   (void)cmdbuf;
   (void)device;
   (void)meta;
   (void)pIndirectDeviceAddresses;
   (void)pIndirectStrides;
   (void)args;

   assert(info_count > 0);
   assert(g_batch_count < ARRAY_SIZE(g_batches));
   struct recorded_batch *b = &g_batches[g_batch_count++];
   memset(b, 0, sizeof(*b));

   b->info_count = info_count;
   b->type = pInfos[0].type;
   assert(info_count <= ARRAY_SIZE(b->dst));
   for (uint32_t i = 0; i < info_count; ++i) {
      b->dst[i] = pInfos[i].dstAccelerationStructure;
      b->src[i] = pInfos[i].srcAccelerationStructure;
      b->mode[i] = pInfos[i].mode;
      b->scratch[i] = pInfos[i].scratchData.deviceAddress;
      b->geom_count[i] = pInfos[i].geometryCount;
      if (pInfos[i].geometryCount) {
         const VkAccelerationStructureGeometryKHR *g =
            pInfos[i].pGeometries ? &pInfos[i].pGeometries[0]
                                  : pInfos[i].ppGeometries[0];
         b->first_prim_count[i] = ppBuildRangeInfos[i][0].primitiveCount;
         if (g->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR)
            b->first_vtx_addr[i] =
               g->geometry.triangles.vertexData.deviceAddress;
         else if (g->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR)
            b->first_vtx_addr[i] =
               g->geometry.instances.data.deviceAddress;
      }
   }
}

void
__wrap_hk_m5_as_build_pending_flush(struct hk_cmd_buffer *cmd)
{
   struct hk_as_build_pending *p = &cmd->as_build_pending;
   if (!p->infos.size)
      return;

   assert(g_batch_count < ARRAY_SIZE(g_batches));
   struct recorded_batch *b = &g_batches[g_batch_count++];
   memset(b, 0, sizeof(*b));

   const uint32_t count = util_dynarray_num_elements(
      &p->infos, VkAccelerationStructureBuildGeometryInfoKHR);
   const VkAccelerationStructureBuildGeometryInfoKHR *infos = p->infos.data;
   const VkAccelerationStructureGeometryKHR *geoms = p->geoms.data;
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = p->ranges.data;
   const uint32_t *offsets = p->geom_offsets.data;

   b->info_count = count;
   b->type = p->type;
   assert(count <= ARRAY_SIZE(b->dst));
   for (uint32_t i = 0; i < count; ++i) {
      b->dst[i] = infos[i].dstAccelerationStructure;
      b->src[i] = infos[i].srcAccelerationStructure;
      b->mode[i] = infos[i].mode;
      b->scratch[i] = infos[i].scratchData.deviceAddress;
      b->geom_count[i] = infos[i].geometryCount;
      if (infos[i].geometryCount) {
         const uint32_t off = offsets[i];
         b->first_prim_count[i] = ranges[off].primitiveCount;
         if (geoms[off].geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR)
            b->first_vtx_addr[i] =
               geoms[off].geometry.triangles.vertexData.deviceAddress;
         else if (geoms[off].geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR)
            b->first_vtx_addr[i] =
               geoms[off].geometry.instances.data.deviceAddress;
      }
   }

   hk_as_build_pending_clear(p);
}

static const struct vk_acceleration_structure_build_ops test_build_ops = {
   .get_build_config = hk_m5_native_build_config,
   .get_as_size = hk_m5_get_as_size,
   .get_encode_scratch_size = hk_m5_encode_scratch_size,
   .get_update_scratch_size = hk_m5_update_scratch_size,
};

struct test_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   g_batch_count = 0;

   f->pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.dev.chip = AGX_CHIP_G17S;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.m5_native_as = true;
   f->dev.accel_struct_args = (struct vk_acceleration_structure_build_args){
      .subgroup_size = 32,
      .bvh_bounds_offset = 0x50,
      .morton_sort_workgroup_size = 512,
      .morton_sort_kvs_per_thread = 2,
      .has_update = true,
      .hploc_shuffle_max_leaves = 4096,
      .morton_phase_dispatch = true,
   };
   f->dev.vk.as_build_ops = &test_build_ops;

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   hk_as_build_pending_init(&f->cmd.as_build_pending);
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_as_build_pending_fini(&f->cmd.as_build_pending);
}

static void
init_as(struct vk_acceleration_structure *as, uint64_t addr, uint64_t size)
{
   memset(as, 0, sizeof(*as));
   as->base.type = VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR;
   as->addr = addr;
   as->size = size;
}

static VkAccelerationStructureBuildGeometryInfoKHR
make_blas_info(struct vk_acceleration_structure *dst,
               struct vk_acceleration_structure *src,
               VkBuildAccelerationStructureModeKHR mode,
               VkBuildAccelerationStructureFlagsKHR flags,
               uint64_t scratch_addr,
               const VkAccelerationStructureGeometryKHR *geom,
               const VkAccelerationStructureGeometryKHR *const *pgeom)
{
   return (VkAccelerationStructureBuildGeometryInfoKHR){
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = flags,
      .mode = mode,
      .srcAccelerationStructure =
         src ? vk_acceleration_structure_to_handle(src) : VK_NULL_HANDLE,
      .dstAccelerationStructure = vk_acceleration_structure_to_handle(dst),
      .geometryCount = (geom || pgeom) ? 1 : 0,
      .pGeometries = geom,
      .ppGeometries = pgeom,
      .scratchData.deviceAddress = scratch_addr,
   };
}

static VkAccelerationStructureBuildGeometryInfoKHR
make_tlas_info(struct vk_acceleration_structure *dst, uint64_t scratch_addr,
               const VkAccelerationStructureGeometryKHR *geom)
{
   return (VkAccelerationStructureBuildGeometryInfoKHR){
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .dstAccelerationStructure = vk_acceleration_structure_to_handle(dst),
      .geometryCount = 1,
      .pGeometries = geom,
      .scratchData.deviceAddress = scratch_addr,
   };
}

static void
test_interval_conflict_matrix(void)
{
   struct hk_as_build_va_interval r1 = {0x1000, 0x2000, false};
   struct hk_as_build_va_interval r2 = {0x1800, 0x2800, false};
   struct hk_as_build_va_interval w1 = {0x1000, 0x2000, true};
   struct hk_as_build_va_interval w_adj = {0x2000, 0x3000, true};
   struct hk_as_build_va_interval w_ov = {0x1fff, 0x3000, true};
   struct hk_as_build_va_interval w_in = {0x1200, 0x1400, true};

   /* Read-Read overlap is safe; adjacent half-open ranges do not overlap. */
   assert(!hk_as_build_va_intervals_conflict(&r1, &r2));
   assert(!hk_as_build_va_intervals_conflict(&w1, &w_adj));
   assert(!hk_as_build_va_intervals_conflict(&w_adj, &w1));

   /* Any WAW, RAW, or WAR overlap conflicts. */
   assert(hk_as_build_va_intervals_conflict(&w1, &w1));
   assert(hk_as_build_va_intervals_conflict(&w1, &w_ov));
   assert(hk_as_build_va_intervals_conflict(&w_ov, &w1));
   assert(hk_as_build_va_intervals_conflict(&w1, &w_in));
   assert(hk_as_build_va_intervals_conflict(&r1, &w_ov));
   assert(hk_as_build_va_intervals_conflict(&w_ov, &r1));
   assert(hk_as_build_va_intervals_conflict(&r2, &w1));
}

static void
test_coalesce_and_deep_copy(void)
{
   struct test_fixture f;
   fixture_init(&f);

   struct vk_acceleration_structure as[4];
   for (unsigned i = 0; i < 4; ++i)
      init_as(&as[i], 0x100000ULL + i * 0x10000ULL, 0x8000ULL);

   /* Queue 4 consecutive infoCount=1 BLAS calls:
    *  - call 0: pGeometries, 12 tris
    *  - call 1: ppGeometries, 24 tris
    *  - call 2: empty BLAS (0 geometries)
    *  - call 3: pGeometries, 8 tris
    * Immediately poison all caller stack inputs after each call returns to
    * verify deep-copy isolation. */
   for (unsigned i = 0; i < 4; ++i) {
      VkAccelerationStructureGeometryKHR geom = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = 0x500000ULL + i * 0x1000ULL,
            .vertexStride = 12,
            .maxVertex = 64,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
      };
      const VkAccelerationStructureGeometryKHR *geom_ptr = &geom;
      VkAccelerationStructureBuildRangeInfoKHR range = {
         .primitiveCount = i == 0 ? 12 : i == 1 ? 24 : i == 2 ? 0 : 8,
      };
      const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;
      VkAccelerationStructureBuildGeometryInfoKHR info = make_blas_info(
         &as[i], NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
         0x2000000ULL + i * 0x100000ULL,
         i == 2 ? NULL : (i == 1 ? NULL : &geom),
         i == 1 ? &geom_ptr : NULL);

      hk_m5_backend_CmdBuildAccelerationStructuresKHR(
         hk_cmd_buffer_to_handle(&f.cmd), 1, &info,
         i == 2 ? NULL : &range_ptr);

      /* Poison caller stack structs. */
      memset(&info, 0xaa, sizeof(info));
      memset(&geom, 0xbb, sizeof(geom));
      memset(&range, 0xcc, sizeof(range));
   }

   assert(g_batch_count == 0);
   assert(util_dynarray_num_elements(
             &f.cmd.as_build_pending.infos,
             VkAccelerationStructureBuildGeometryInfoKHR) == 4);

   /* Barrier must drain the coalesced batch of 4. */
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);

   assert(g_batch_count == 1);
   assert(f.cmd.as_build_pending.infos.size == 0);
   assert(g_batches[0].info_count == 4);
   assert(g_batches[0].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
   for (unsigned i = 0; i < 4; ++i) {
      assert(g_batches[0].dst[i] == vk_acceleration_structure_to_handle(&as[i]));
      assert(g_batches[0].scratch[i] == 0x2000000ULL + i * 0x100000ULL);
      assert(g_batches[0].geom_count[i] == (i == 2 ? 0u : 1u));
      if (i != 2) {
         assert(g_batches[0].first_prim_count[i] ==
                (i == 0 ? 12u : i == 1 ? 24u : 8u));
         assert(g_batches[0].first_vtx_addr[i] == 0x500000ULL + i * 0x1000ULL);
      }
   }

   fixture_fini(&f);
}

static void
test_hazards_and_type_boundaries(void)
{
   struct test_fixture f;
   fixture_init(&f);

   struct vk_acceleration_structure as_a, as_b, as_c, tlas;
   init_as(&as_a, 0x100000ULL, 0x8000ULL);
   init_as(&as_b, 0x110000ULL, 0x8000ULL);
   init_as(&as_c, 0x120000ULL, 0x8000ULL);
   init_as(&tlas, 0x130000ULL, 0x8000ULL);

   VkAccelerationStructureGeometryKHR tri_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = 0x500000ULL,
         .vertexStride = 12,
         .maxVertex = 64,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureGeometryKHR inst_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = 0x600000ULL,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 16};
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;

   /* 1. Build A, then update A -> B (RAW on A): must flush Build A first. */
   VkAccelerationStructureBuildGeometryInfoKHR build_a = make_blas_info(
      &as_a, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR, 0x2000000ULL,
      &tri_geom, NULL);
   VkAccelerationStructureBuildGeometryInfoKHR upd_ab = make_blas_info(
      &as_b, &as_a, VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR, 0x2100000ULL,
      &tri_geom, NULL);
   VkAccelerationStructureBuildGeometryInfoKHR upd_ac = make_blas_info(
      &as_c, &as_a, VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR, 0x2200000ULL,
      &tri_geom, NULL);

   bool flushed = false;
   assert(hk_m5_as_build_pending_try_queue(&f.cmd, 1, &build_a, &range_ptr, &flushed));
   assert(!flushed && g_batch_count == 0);

   assert(hk_m5_as_build_pending_try_queue(&f.cmd, 1, &upd_ab, &range_ptr, &flushed));
   assert(flushed && g_batch_count == 1 && g_batches[0].info_count == 1);

   /* 2. Out-of-place update A -> C shares read-only src A with A -> B:
    *    must coalesce (Read-Read is safe)! */
   assert(hk_m5_as_build_pending_try_queue(&f.cmd, 1, &upd_ac, &range_ptr, &flushed));
   assert(!flushed && g_batch_count == 1);

   /* 3. Overwriting A (WAR against pending src A): must flush [A->B, A->C]. */
   assert(hk_m5_as_build_pending_try_queue(&f.cmd, 1, &build_a, &range_ptr, &flushed));
   assert(flushed && g_batch_count == 2 && g_batches[1].info_count == 2);

   /* 4. Overlapping scratch (0x2000000 + 128) on disjoint dst B: must flush. */
   VkAccelerationStructureBuildGeometryInfoKHR build_b_ov = make_blas_info(
      &as_b, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR, 0x2000080ULL,
      &tri_geom, NULL);
   assert(hk_m5_as_build_pending_try_queue(&f.cmd, 1, &build_b_ov, &range_ptr, &flushed));
   assert(flushed && g_batch_count == 3 && g_batches[2].info_count == 1);

   /* 5. Exact adjacent non-overlapping scratch on dst C: must coalesce. */
   uint32_t max_prim = range.primitiveCount;
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   vk_get_as_build_sizes(hk_device_to_handle(&f.dev),
                         VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                         &build_b_ov, &max_prim, &sizes,
                         &f.dev.accel_struct_args);
   VkAccelerationStructureBuildGeometryInfoKHR build_c_adj = make_blas_info(
      &as_c, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
      build_b_ov.scratchData.deviceAddress + sizes.buildScratchSize,
      &tri_geom, NULL);
   assert(hk_m5_as_build_pending_try_queue(&f.cmd, 1, &build_c_adj, &range_ptr, &flushed));
   assert(!flushed && g_batch_count == 3);

   /* 6. BLAS -> TLAS switch: must flush pending BLAS batch of 2. */
   VkAccelerationStructureBuildGeometryInfoKHR build_tlas =
      make_tlas_info(&tlas, 0x2400000ULL, &inst_geom);
   assert(hk_m5_as_build_pending_try_queue(&f.cmd, 1, &build_tlas, &range_ptr, &flushed));
   assert(flushed && g_batch_count == 4 && g_batches[3].info_count == 2);
   assert(g_batches[3].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);

   /* 7. Drain via hk_copy_pending_drain flushes pending TLAS batch of 1. */
   hk_copy_pending_drain(&f.cmd);
   assert(g_batch_count == 5 && g_batches[4].info_count == 1);
   assert(g_batches[4].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
   assert(g_batches[4].dst[0] == vk_acceleration_structure_to_handle(&tlas));

   fixture_fini(&f);
}

static void
test_ineligible_fallback_conditions(void)
{
   struct test_fixture f;
   fixture_init(&f);

   struct vk_acceleration_structure as_a;
   init_as(&as_a, 0x100000ULL, 0x8000ULL);

   VkAccelerationStructureGeometryKHR tri_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = 0x500000ULL,
         .vertexStride = 12,
         .maxVertex = 64,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 4};
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;
   VkAccelerationStructureBuildGeometryInfoKHR info = make_blas_info(
      &as_a, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x2000000ULL, &tri_geom, NULL);

   /* pNext present -> ineligible. */
   int dummy = 0;
   info.pNext = &dummy;
   assert(!hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   info.pNext = NULL;

   tri_geom.pNext = &dummy;
   assert(!hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   tri_geom.pNext = NULL;

   tri_geom.geometry.triangles.pNext = &dummy;
   assert(!hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   tri_geom.geometry.triangles.pNext = NULL;

   /* Command buffer modes that disallow deferral. */
   f.cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   assert(!hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   f.cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;

   f.cmd.in_meta = true;
   assert(!hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   f.cmd.in_meta = false;

   f.cmd.state.as_build_recording = true;
   assert(!hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   f.cmd.state.as_build_recording = false;

   f.cmd.state.conditional.active = true;
   assert(!hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   f.cmd.state.conditional.active = false;

   f.dev.m5_native_as = false;
   f.dev.g17p_native_as = false;
   assert(!hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   f.dev.m5_native_as = true;

   /* Valid again once conditions clear. */
   assert(hk_m5_as_build_pending_try_queue(&f.cmd, 1, &info, &range_ptr, NULL));
   hk_as_build_pending_clear(&f.cmd.as_build_pending);

   fixture_fini(&f);
}

static void
test_gen1_coalesce_and_hazards(void)
{
   struct test_fixture f;
   fixture_init(&f);
   f.dev.dev.chip = AGX_CHIP_G15S;
   f.dev.m5_native_as = false;
   f.dev.g17p_native_as = true;

   struct vk_acceleration_structure as[3], tlas;
   for (unsigned i = 0; i < 3; ++i)
      init_as(&as[i], 0x300000ULL + i * 0x10000ULL, 0x8000ULL);
   init_as(&tlas, 0x340000ULL, 0x8000ULL);

   for (unsigned i = 0; i < 3; ++i) {
      VkAccelerationStructureGeometryKHR geom = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = 0x700000ULL + i * 0x1000ULL,
            .vertexStride = 12,
            .maxVertex = 64,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
      };
      VkAccelerationStructureBuildRangeInfoKHR range = {
         .primitiveCount = 16 + i * 8,
      };
      const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;
      VkAccelerationStructureBuildGeometryInfoKHR info = make_blas_info(
         &as[i], &as[i], VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
         VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
         0x4000000ULL + i * 0x100000ULL, &geom, NULL);

      hk_CmdBuildAccelerationStructuresKHR(
         hk_cmd_buffer_to_handle(&f.cmd), 1, &info, &range_ptr);
      memset(&info, 0xaa, sizeof(info));
      memset(&geom, 0xbb, sizeof(geom));
      memset(&range, 0xcc, sizeof(range));
   }

   /* All 3 disjoint Gen1 in-place BLAS refits coalesce into one pending batch. */
   assert(g_batch_count == 0);
   assert(util_dynarray_num_elements(
             &f.cmd.as_build_pending.infos,
             VkAccelerationStructureBuildGeometryInfoKHR) == 3);

   /* Switching to a TLAS build must flush the 3 BLAS refits first, then queue TLAS. */
   VkAccelerationStructureGeometryKHR inst_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = 0x800000ULL,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR tlas_range = {.primitiveCount = 3};
   const VkAccelerationStructureBuildRangeInfoKHR *tlas_range_ptr = &tlas_range;
   VkAccelerationStructureBuildGeometryInfoKHR tlas_info =
      make_tlas_info(&tlas, 0x4500000ULL, &inst_geom);
   hk_CmdBuildAccelerationStructuresKHR(
      hk_cmd_buffer_to_handle(&f.cmd), 1, &tlas_info, &tlas_range_ptr);

   assert(g_batch_count == 1);
   assert(g_batches[0].info_count == 3);
   assert(g_batches[0].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
   for (unsigned i = 0; i < 3; ++i) {
      assert(g_batches[0].dst[i] == vk_acceleration_structure_to_handle(&as[i]));
      assert(g_batches[0].mode[i] ==
             VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR);
      assert(g_batches[0].first_prim_count[i] == 16 + i * 8);
      assert(g_batches[0].first_vtx_addr[i] == 0x700000ULL + i * 0x1000ULL);
   }

   /* Barrier drains the pending Gen1 TLAS build. */
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(g_batch_count == 2);
   assert(g_batches[1].info_count == 1);
   assert(g_batches[1].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
   assert(g_batches[1].dst[0] == vk_acceleration_structure_to_handle(&tlas));

   fixture_fini(&f);
}

int
main(void)
{
   test_interval_conflict_matrix();
   test_coalesce_and_deep_copy();
   test_hazards_and_type_boundaries();
   test_ineligible_fallback_conditions();
   test_gen1_coalesce_and_hazards();
   printf("hk_m5_as_batch: all checks passed\n");
   return 0;
}
