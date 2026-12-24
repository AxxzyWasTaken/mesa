/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for M5 cross-call vkCmdBuildAccelerationStructuresKHR coalescing,
 * deep-copy isolation, conservative VA hazard detection, and drain points.
 */

#include <stdio.h>
#include <string.h>

#include "hk_agx3c_acceleration_structure.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "vk_acceleration_structure.h"

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG
#include <assert.h>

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
   uint32_t prop_write_count;
   VkAccelerationStructureKHR prop_as[16];
   uint32_t prop_query[16];
   VkQueryType prop_type[16];
   uint32_t qcopy_count;
   uint32_t qcopy_first[16];
   uint32_t qcopy_n[16];
   VkDeviceSize qcopy_dst_offset[16];
   VkDeviceSize qcopy_stride[16];
   VkQueryResultFlags qcopy_flags[16];
   bool had_kept_barrier;
   VkPipelineStageFlags2 kept_src_stages;
   VkAccessFlags2 kept_src_access;
   VkPipelineStageFlags2 kept_dst_stages;
   VkAccessFlags2 kept_dst_access;
   bool has_pre_barrier;
   VkPipelineStageFlags2 pre_src_stages;
   VkAccessFlags2 pre_src_access;
   VkPipelineStageFlags2 pre_dst_stages;
   VkAccessFlags2 pre_dst_access;
};

static struct recorded_batch g_batches[32];
static uint32_t g_batch_count = 0;
static bool g_flush_passthrough = false;
static VkMemoryBarrier2 g_emitted_bars[32];
static uint32_t g_emitted_bar_count = 0;
static struct hk_sync_dep g_build_cdm_req[32];
static uint32_t g_imm_prop_calls = 0;
static uint32_t g_last_imm_prop_count = 0;
static VkAccelerationStructureKHR g_last_prop_as[16];
static uint32_t g_last_prop_query[16];
static uint32_t g_imm_qcopy_calls = 0;
static uint32_t g_last_imm_qcopy_first = 0;
static uint32_t g_last_imm_qcopy_count = 0;
static VkDeviceSize g_last_imm_qcopy_offset = 0;
static VkDeviceSize g_last_imm_qcopy_stride = 0;
static VkQueryResultFlags g_last_imm_qcopy_flags = 0;
static uint32_t g_batch_qcopy_calls = 0;
static uint32_t g_last_batch_qcopy_count = 0;
static uint32_t g_query_cs_calls = 0;
static char g_events[64];
static uint32_t g_event_count = 0;

static void
record_event(char ev)
{
   assert(g_event_count < ARRAY_SIZE(g_events) - 1);
   g_events[g_event_count++] = ev;
   g_events[g_event_count] = 0;
}

void __real_hk_m5_as_build_pending_flush(struct hk_cmd_buffer *cmd);
void __wrap_hk_m5_as_build_pending_flush(struct hk_cmd_buffer *cmd);
void __real_hk_cmd_write_as_properties_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_prop_write *writes,
   uint32_t count);
void __wrap_hk_cmd_write_as_properties_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_prop_write *writes,
   uint32_t count);
void __real_hk_cmd_copy_query_pool_results_immediate(
   struct hk_cmd_buffer *cmd, struct hk_query_pool *pool, uint32_t firstQuery,
   uint32_t queryCount, struct hk_buffer *dst_buffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags);
void __wrap_hk_cmd_copy_query_pool_results_immediate(
   struct hk_cmd_buffer *cmd, struct hk_query_pool *pool, uint32_t firstQuery,
   uint32_t queryCount, struct hk_buffer *dst_buffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags);
void __real_hk_cmd_copy_query_pool_results_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_qcopy *qcopies,
   uint32_t count);
void __wrap_hk_cmd_copy_query_pool_results_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_qcopy *qcopies,
   uint32_t count);

void
__wrap_hk_cmd_write_as_properties_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_prop_write *writes,
   uint32_t count)
{
   if (!g_flush_passthrough) {
      __real_hk_cmd_write_as_properties_batch(cmd, writes, count);
      return;
   }
   g_imm_prop_calls++;
   g_last_imm_prop_count = count;
   assert(count <= ARRAY_SIZE(g_last_prop_as));
   for (uint32_t i = 0; i < count; ++i) {
      g_last_prop_as[i] = writes[i].as;
      g_last_prop_query[i] = writes[i].query;
   }
   record_event(80); /* P */
}

void
__wrap_hk_cmd_copy_query_pool_results_immediate(
   struct hk_cmd_buffer *cmd, struct hk_query_pool *pool, uint32_t firstQuery,
   uint32_t queryCount, struct hk_buffer *dst_buffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags)
{
   if (!g_flush_passthrough) {
      __real_hk_cmd_copy_query_pool_results_immediate(
         cmd, pool, firstQuery, queryCount, dst_buffer, dstOffset, stride,
         flags);
      return;
   }
   g_imm_qcopy_calls++;
   g_last_imm_qcopy_first = firstQuery;
   g_last_imm_qcopy_count = queryCount;
   g_last_imm_qcopy_offset = dstOffset;
   g_last_imm_qcopy_stride = stride;
   g_last_imm_qcopy_flags = flags;
   record_event(81); /* Q */
}

void
__wrap_hk_cmd_copy_query_pool_results_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_qcopy *qcopies,
   uint32_t count)
{
   if (!g_flush_passthrough) {
      __real_hk_cmd_copy_query_pool_results_batch(cmd, qcopies, count);
      return;
   }
   g_batch_qcopy_calls++;
   g_last_batch_qcopy_count = count;
   record_event(82); /* R */
}

struct hk_cs *__wrap_hk_query_command_cs(struct hk_cmd_buffer *cmd);

struct hk_cs *
__wrap_hk_query_command_cs(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   g_query_cs_calls++;
   record_event(67); /* C */
   return NULL;
}

VKAPI_ATTR void VKAPI_CALL __real_hk_CmdPipelineBarrier2(
   VkCommandBuffer commandBuffer, const VkDependencyInfo *pDependencyInfo);
VKAPI_ATTR void VKAPI_CALL __wrap_hk_CmdPipelineBarrier2(
   VkCommandBuffer commandBuffer, const VkDependencyInfo *pDependencyInfo);

VKAPI_ATTR void VKAPI_CALL
__wrap_hk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                              const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   const bool was_pending = cmd->as_build_pending.infos.size != 0;
   if (!was_pending && pDependencyInfo->memoryBarrierCount == 1) {
      assert(g_emitted_bar_count < ARRAY_SIZE(g_emitted_bars));
      g_emitted_bars[g_emitted_bar_count++] = pDependencyInfo->pMemoryBarriers[0];
      record_event(68); /* D */
   }
   __real_hk_CmdPipelineBarrier2(commandBuffer, pDependencyInfo);
}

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
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cmdbuf);
   (void)device;
   (void)meta;
   (void)pIndirectDeviceAddresses;
   (void)pIndirectStrides;
   (void)args;

   assert(info_count > 0);
   assert(g_batch_count < ARRAY_SIZE(g_batches));
   g_build_cdm_req[g_batch_count] = cmd->sync.req[1][HK_SYNC_CDM];
   struct recorded_batch *b = &g_batches[g_batch_count++];
   memset(b, 0, sizeof(*b));

   record_event(73); /* I */
   b->info_count = info_count;
   b->type = pInfos[0].type;
   const uint32_t rec_count = MIN2(info_count, (uint32_t)ARRAY_SIZE(b->dst));
   for (uint32_t i = 0; i < rec_count; ++i) {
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
   if (g_flush_passthrough) {
      __real_hk_m5_as_build_pending_flush(cmd);
      return;
   }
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
   const uint32_t rec_count = MIN2(count, (uint32_t)ARRAY_SIZE(b->dst));
   for (uint32_t i = 0; i < rec_count; ++i) {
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

   const uint32_t prop_count = util_dynarray_num_elements(
      &p->prop_writes, struct hk_as_pending_prop_write);
   const struct hk_as_pending_prop_write *props = p->prop_writes.data;
   b->prop_write_count = prop_count;
   assert(prop_count <= ARRAY_SIZE(b->prop_as));
   for (uint32_t i = 0; i < prop_count; ++i) {
      b->prop_as[i] = props[i].as;
      b->prop_query[i] = props[i].query;
      b->prop_type[i] = props[i].query_type;
   }

   const uint32_t qcopy_count =
      util_dynarray_num_elements(&p->qcopies, struct hk_as_pending_qcopy);
   const struct hk_as_pending_qcopy *qcopies = p->qcopies.data;
   b->qcopy_count = qcopy_count;
   assert(qcopy_count <= ARRAY_SIZE(b->qcopy_first));
   for (uint32_t i = 0; i < qcopy_count; ++i) {
      b->qcopy_first[i] = qcopies[i].first_query;
      b->qcopy_n[i] = qcopies[i].query_count;
      b->qcopy_dst_offset[i] = qcopies[i].dst_offset;
      b->qcopy_stride[i] = qcopies[i].stride;
      b->qcopy_flags[i] = qcopies[i].flags;
   }

   b->had_kept_barrier = p->had_kept_barrier;
   b->kept_src_stages = p->kept_src_stages;
   b->kept_src_access = p->kept_src_access;
   b->kept_dst_stages = p->kept_dst_stages;
   b->kept_dst_access = p->kept_dst_access;
   b->has_pre_barrier = p->has_pre_barrier;
   b->pre_src_stages = p->pre_src_stages;
   b->pre_src_access = p->pre_src_access;
   b->pre_dst_stages = p->pre_dst_stages;
   b->pre_dst_access = p->pre_dst_access;

   record_event(66); /* B */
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
   g_flush_passthrough = false;
   g_emitted_bar_count = 0;
   memset(g_emitted_bars, 0, sizeof(g_emitted_bars));
   memset(g_build_cdm_req, 0, sizeof(g_build_cdm_req));
   g_imm_prop_calls = 0;
   g_last_imm_prop_count = 0;
   g_imm_qcopy_calls = 0;
   g_last_imm_qcopy_count = 0;
   g_batch_qcopy_calls = 0;
   g_last_batch_qcopy_count = 0;
   g_query_cs_calls = 0;
   g_event_count = 0;
   g_events[0] = 0;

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
   g_flush_passthrough = true;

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
   g_flush_passthrough = true;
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

static void
init_query_pool(struct hk_query_pool *qp, VkQueryType type, uint32_t count)
{
   memset(qp, 0, sizeof(*qp));
   qp->vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   qp->vk.query_type = type;
   qp->vk.query_count = count;
}

static void
init_buffer(struct hk_buffer *buf, uint64_t addr, uint64_t size)
{
   memset(buf, 0, sizeof(*buf));
   buf->vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf->vk.device_address = addr;
   buf->vk.size = size;
}

static void
test_postbuild_query_coalesce(bool gen1)
{
   struct test_fixture f;
   fixture_init(&f);
   g_flush_passthrough = true;
   if (gen1) {
      f.dev.dev.chip = AGX_CHIP_G15S;
      f.dev.m5_native_as = false;
      f.dev.g17p_native_as = true;
   }

   struct vk_acceleration_structure as[4], tlas;
   for (unsigned i = 0; i < 4; ++i)
      init_as(&as[i], 0x500000ULL + i * 0x10000ULL, 0x8000ULL);
   init_as(&tlas, 0x580000ULL, 0x8000ULL);

   struct hk_query_pool qp;
   init_query_pool(&qp, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                   64);
   struct hk_buffer csize_buf;
   init_buffer(&csize_buf, 0x9000000ULL, 0x1000ULL);

   const VkMemoryBarrier2 post_build_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   const VkDependencyInfo post_build_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &post_build_bar,
   };
   const VkMemoryBarrier2 post_copy_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = 0,
   };
   const VkDependencyInfo post_copy_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &post_copy_bar,
   };

   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
   for (unsigned i = 0; i < 4; ++i) {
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
         .primitiveCount = 16 + i * 4,
      };
      const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;
      VkAccelerationStructureBuildGeometryInfoKHR info = make_blas_info(
         &as[i], NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
         0x6000000ULL + i * 0x100000ULL, &geom, NULL);

      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info, &range_ptr);
      hk_CmdPipelineBarrier2(cb, &post_build_dep);
      VkAccelerationStructureKHR h_as = vk_acceleration_structure_to_handle(&as[i]);
      hk_CmdWriteAccelerationStructuresPropertiesKHR(
         cb, 1, &h_as, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
         hk_query_pool_to_handle(&qp), 10 + i);
      hk_CmdCopyQueryPoolResults(
         cb, hk_query_pool_to_handle(&qp), 10 + i, 1,
         hk_buffer_to_handle(&csize_buf), (VkDeviceSize)(10 + i) * 8, 8,
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      hk_CmdPipelineBarrier2(cb, &post_copy_dep);
   }

   /* Entire 4-BLAS build + compacted-size query/copy loop coalesces into one
    * pending batch with 4 builds, 4 property writes, and 1 coalesced qcopy. */
   assert(g_batch_count == 0);
   assert(g_imm_prop_calls == 0);
   assert(g_imm_qcopy_calls == 0);
   assert(util_dynarray_num_elements(
             &f.cmd.as_build_pending.infos,
             VkAccelerationStructureBuildGeometryInfoKHR) == 4);
   assert(util_dynarray_num_elements(&f.cmd.as_build_pending.prop_writes,
                                     struct hk_as_pending_prop_write) == 4);
   assert(util_dynarray_num_elements(&f.cmd.as_build_pending.qcopies,
                                     struct hk_as_pending_qcopy) == 1);
   assert(f.cmd.as_build_pending.had_kept_barrier);
   assert(f.cmd.as_build_pending.has_pre_barrier);

   assert(f.cmd.as_build_pending.kept_src_stages ==
          (VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
           VK_PIPELINE_STAGE_2_COPY_BIT));
   assert(f.cmd.as_build_pending.kept_dst_access ==
          VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   assert(f.cmd.as_build_pending.pre_src_stages ==
          (VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
           VK_PIPELINE_STAGE_2_COPY_BIT));
   assert(f.cmd.as_build_pending.pre_dst_access ==
          VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

   /* Subsequent TLAS build triggers the real hk_m5_as_build_pending_flush:
    * 1 batched AS build (4 BLASes) -> 1 batched prop write (4 ASes) ->
    * 1 coalesced qcopy (queries 10..13) -> consolidated barrier. */
   VkAccelerationStructureGeometryKHR inst_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = 0x800000ULL,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR tlas_range = {.primitiveCount = 4};
   const VkAccelerationStructureBuildRangeInfoKHR *tlas_range_ptr = &tlas_range;
   VkAccelerationStructureBuildGeometryInfoKHR tlas_info =
      make_tlas_info(&tlas, 0x6500000ULL, &inst_geom);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &tlas_info, &tlas_range_ptr);

   assert(g_batch_count == 1);
   assert(g_batches[0].info_count == 4);
   assert(g_imm_prop_calls == 1);
   assert(g_last_imm_prop_count == 4);
   assert(g_imm_qcopy_calls == 1);
   assert(g_last_imm_qcopy_first == 10);
   assert(g_last_imm_qcopy_count == 4);
   assert(g_last_imm_qcopy_offset == 80);
   assert(g_last_imm_qcopy_stride == 8);
   assert(g_last_imm_qcopy_flags ==
          (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   assert(strcmp(g_events, "DIPQD") == 0);
   assert(g_emitted_bar_count == 2);
   assert(g_emitted_bars[0].srcStageMask ==
          (VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
           VK_PIPELINE_STAGE_2_COPY_BIT));
   assert(g_emitted_bars[0].dstAccessMask ==
          VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   assert(g_emitted_bars[1].srcStageMask ==
          (VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
           VK_PIPELINE_STAGE_2_COPY_BIT));
   for (unsigned i = 0; i < 4; ++i) {
      assert(g_last_prop_as[i] == vk_acceleration_structure_to_handle(&as[i]));
      assert(g_last_prop_query[i] == 10 + i);
   }

   /* Compute barrier drains the pending TLAS build. */
   const VkMemoryBarrier2 comp_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   const VkDependencyInfo comp_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &comp_bar,
   };
   hk_CmdPipelineBarrier2(cb, &comp_dep);
   assert(g_batch_count == 2);
   assert(g_batches[1].info_count == 1);
   assert(g_batches[1].prop_write_count == 0);
   assert(g_batches[1].qcopy_count == 0);
   assert(!g_batches[1].had_kept_barrier);

   fixture_fini(&f);
}

static void
test_postbuild_query_hazards(void)
{
   struct test_fixture f;
   fixture_init(&f);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct vk_acceleration_structure as[3];
   for (unsigned i = 0; i < 3; ++i)
      init_as(&as[i], 0x500000ULL + i * 0x10000ULL, 0x8000ULL);

   struct hk_query_pool qp, ts_qp;
   init_query_pool(&qp, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                   64);
   init_query_pool(&ts_qp, VK_QUERY_TYPE_TIMESTAMP, 16);

   struct hk_buffer dst_buf, ov_buf;
   init_buffer(&dst_buf, 0x9000000ULL, 0x1000ULL);
   init_buffer(&ov_buf, 0x6000000ULL, 0x1000ULL); /* overlaps BLAS 0 scratch */

   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = 0x700000ULL,
         .vertexStride = 12,
         .maxVertex = 64,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 16};
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;

   /* 1. Non-contiguous qcopies stay separate in the same batch. */
   for (unsigned i = 0; i < 2; ++i) {
      VkAccelerationStructureBuildGeometryInfoKHR info = make_blas_info(
         &as[i], NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
         0x6000000ULL + i * 0x100000ULL, &geom, NULL);
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info, &range_ptr);
      VkAccelerationStructureKHR h_as = vk_acceleration_structure_to_handle(&as[i]);
      hk_CmdWriteAccelerationStructuresPropertiesKHR(
         cb, 1, &h_as, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
         hk_query_pool_to_handle(&qp), i * 2);
      hk_CmdCopyQueryPoolResults(
         cb, hk_query_pool_to_handle(&qp), i * 2, 1,
         hk_buffer_to_handle(&dst_buf), (VkDeviceSize)(i * 2) * 8, 8,
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   }
   assert(g_batch_count == 0);
   assert(util_dynarray_num_elements(&f.cmd.as_build_pending.qcopies,
                                     struct hk_as_pending_qcopy) == 2);

   /* 2. Query-slot reuse (query 0 again) must drain pending batch FIRST,
    *    then execute the second WriteASProps immediately. */
   VkAccelerationStructureKHR h_as0 = vk_acceleration_structure_to_handle(&as[0]);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_as0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 0);
   assert(g_batch_count == 1 && g_batches[0].qcopy_count == 2);
   assert(g_query_cs_calls == 1);
   assert(strcmp(g_events, "BC") == 0);

   /* 3. CopyQueryPoolResults targeting a query NOT produced in the batch must
    *    drain pending batch first, then execute copy immediately. */
   VkAccelerationStructureBuildGeometryInfoKHR b0 = make_blas_info(
      &as[0], NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
      0x6000000ULL, &geom, NULL);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b0, &range_ptr);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_as0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 5);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp), 6, 1,
      hk_buffer_to_handle(&dst_buf), 48, 8,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_batch_count == 2 && g_query_cs_calls == 2);
   assert(strcmp(g_events, "BCBC") == 0);

   /* 4. CopyQueryPoolResults whose dst buffer overlaps pending scratch VA must
    *    drain first. */
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b0, &range_ptr);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_as0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 7);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp), 7, 1,
      hk_buffer_to_handle(&ov_buf), 0, 8,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_batch_count == 3 && g_query_cs_calls == 3);
   assert(strcmp(g_events, "BCBCBC") == 0);

   /* 5. Subsequent BuildAS whose scratch overlaps pending qcopy dst buffer must
    *    flush prior batch before queueing the new build. */
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b0, &range_ptr);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_as0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 8);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp), 8, 1,
      hk_buffer_to_handle(&dst_buf), 64, 8,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   VkAccelerationStructureBuildGeometryInfoKHR b1_ov_qcopy = make_blas_info(
      &as[1], NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x9000000ULL, &geom, NULL);
   g_flush_passthrough = true;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b1_ov_qcopy, &range_ptr);
   g_flush_passthrough = false;
   assert(g_batch_count == 4 && g_imm_prop_calls == 1 && g_imm_qcopy_calls == 1);
   assert(g_last_imm_qcopy_first == 8 && g_last_imm_qcopy_count == 1);
   assert(strcmp(g_events, "BCBCBCIPQ") == 0);
   assert(util_dynarray_num_elements(
             &f.cmd.as_build_pending.infos,
             VkAccelerationStructureBuildGeometryInfoKHR) == 1);

   /* 6. COPY -> AS_BUILD barrier with NO pending qcopies must drain! */
   const VkMemoryBarrier2 copy_exec_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = 0,
   };
   const VkDependencyInfo copy_exec_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &copy_exec_bar,
   };
   hk_CmdPipelineBarrier2(cb, &copy_exec_dep);
   assert(g_batch_count == 5);

   /* 7. COPY -> AS_BUILD barrier with non-zero dstAccessMask must drain even
    *    when qcopies are pending! */
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b0, &range_ptr);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_as0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 9);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp), 9, 1,
      hk_buffer_to_handle(&dst_buf), 72, 8,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   const VkMemoryBarrier2 copy_access_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo copy_access_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &copy_access_bar,
   };
   hk_CmdPipelineBarrier2(cb, &copy_access_dep);
   assert(g_batch_count == 6);

   /* 8. AS_BUILD -> AS_BUILD with AS_WRITE dstAccess keeps the batch, but a
    *    rebuild of the same AS must drain, and so must a non-AS
    *    CopyQueryPoolResults (TIMESTAMP). */
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b0, &range_ptr);
   const VkMemoryBarrier2 as_write_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
   };
   const VkDependencyInfo as_write_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_write_bar,
   };
   hk_CmdPipelineBarrier2(cb, &as_write_dep);
   assert(g_batch_count == 6 && f.cmd.as_build_pending.had_kept_barrier);

   /* The new build ends the batch from inside the driver, a call that only
    * some linkers wrap: run the real flush. It repeats the kept barrier once,
    * after the batch. */
   const uint32_t bars = g_emitted_bar_count;
   g_flush_passthrough = true;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b0, &range_ptr);
   g_flush_passthrough = false;
   assert(g_batch_count == 7 && g_batches[6].info_count == 1);
   assert(g_emitted_bar_count == bars + 1);
   assert(strcmp(g_events + g_event_count - 2, "ID") == 0);
   assert(g_emitted_bars[bars].srcStageMask == as_write_bar.srcStageMask);
   assert(g_emitted_bars[bars].srcAccessMask == as_write_bar.srcAccessMask);
   assert(g_emitted_bars[bars].dstStageMask == as_write_bar.dstStageMask);
   assert(g_emitted_bars[bars].dstAccessMask == as_write_bar.dstAccessMask);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&ts_qp), 0, 1,
      hk_buffer_to_handle(&dst_buf), 0, 8,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_batch_count == 8 && g_query_cs_calls == 4);

   fixture_fini(&f);
}

static void
test_as_query_copy_wait_no_split(void)
{
   struct test_fixture f;
   fixture_init(&f);
   f.dev.dev.chip = AGX_CHIP_G15S;
   list_inithead(&f.cmd.control_streams);
   list_inithead(&f.pool.free_cs);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct hk_query_pool as_qp, ts_qp;
   init_query_pool(&as_qp,
                   VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, 16);
   init_query_pool(&ts_qp, VK_QUERY_TYPE_TIMESTAMP, 16);
   struct hk_buffer dst_buf;
   init_buffer(&dst_buf, 0x9000000ULL, 0x1000ULL);

   uint8_t dummy_buf[64] = {0};
   struct hk_cs cs = {
      .type = HK_CS_CDM,
      .start = dummy_buf,
      .current = dummy_buf,
      .end = dummy_buf + sizeof(dummy_buf),
   };
   list_addtail(&cs.node, &f.cmd.control_streams);
   f.cmd.current_cs.cs = &cs;

   /* AS property query copy with WAIT_BIT must NOT split the compute stream. */
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&as_qp), 0, 1,
      hk_buffer_to_handle(&dst_buf), 0, 8,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_query_cs_calls == 1);
   assert(f.cmd.current_cs.cs == &cs);

   /* Non-AS timestamp query copy with WAIT_BIT must still split the stream. */
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&ts_qp), 0, 1,
      hk_buffer_to_handle(&dst_buf), 0, 8,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_query_cs_calls == 2);
   assert(f.cmd.current_cs.cs == NULL);

   fixture_fini(&f);
}


static void
test_geometry_input_war_and_unbounded_drain(void)
{
   struct test_fixture f;
   fixture_init(&f);
   g_flush_passthrough = true;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct vk_acceleration_structure as_a, as_b, as_v, tlas1, tlas2;
   init_as(&as_a, 0x100000ULL, 0x8000ULL);
   init_as(&as_b, 0x110000ULL, 0x8000ULL);
   /* dst overlapping vertex buffer at 0x500000 */
   init_as(&as_v, 0x500000ULL, 0x8000ULL);
   init_as(&tlas1, 0x130000ULL, 0x8000ULL);
   init_as(&tlas2, 0x140000ULL, 0x8000ULL);

   const VkMemoryBarrier2 exec_only_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = 0,
   };
   const VkDependencyInfo exec_only_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &exec_only_bar,
   };

   const VkMemoryBarrier2 as_rw_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   const VkDependencyInfo as_rw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_rw_bar,
   };

   const VkDependencyInfo drain_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };

   VkAccelerationStructureGeometryKHR tri_a = {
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
   VkAccelerationStructureGeometryKHR tri_b = tri_a;
   tri_b.geometry.triangles.vertexData.deviceAddress = 0x520000ULL;
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 16};
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;

   /* Case 1: Build A (vertices at V) -> AS_BUILD/0 -> AS_BUILD/0 -> Build B
    * with scratch overlapping V. Must flush A before B (WAR). */
   VkAccelerationStructureBuildGeometryInfoKHR build_a = make_blas_info(
      &as_a, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x2000000ULL, &tri_a, NULL);
   VkAccelerationStructureBuildGeometryInfoKHR build_b_scratch_v = make_blas_info(
      &as_b, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x500000ULL, &tri_b, NULL);

   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_a, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &exec_only_dep);
   assert(g_batch_count == 0 && f.cmd.as_build_pending.had_kept_barrier);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_b_scratch_v, &range_ptr);
   assert(g_batch_count == 1 && g_batches[0].info_count == 1);
   assert(g_batches[0].dst[0] == vk_acceleration_structure_to_handle(&as_a));
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 2 && g_batches[1].info_count == 1);

   /* Case 2: Build A (vertices at V) -> AS_WRITE -> AS_READ -> Build B with
    * scratch overlapping V. Must flush A before B (WAR). */
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_a, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &as_rw_dep);
   assert(g_batch_count == 2 && f.cmd.as_build_pending.had_kept_barrier);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_b_scratch_v, &range_ptr);
   assert(g_batch_count == 3 && g_batches[2].info_count == 1);
   assert(g_batches[2].dst[0] == vk_acceleration_structure_to_handle(&as_a));
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 4 && g_batches[3].info_count == 1);

   /* Case 3: Build A (vertices at V) -> AS_WRITE -> AS_READ -> Build B with
    * destination AS overlapping V. Must flush A before B (WAR). */
   VkAccelerationStructureBuildGeometryInfoKHR build_b_dst_v = make_blas_info(
      &as_v, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x2100000ULL, &tri_b, NULL);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_a, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &as_rw_dep);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_b_dst_v, &range_ptr);
   assert(g_batch_count == 5 && g_batches[4].info_count == 1);
   assert(g_batches[4].dst[0] == vk_acceleration_structure_to_handle(&as_a));
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 6 && g_batches[5].info_count == 1);

   /* Case 4: Shared vertex buffer (RAR) across kept barrier must still batch! */
   VkAccelerationStructureBuildGeometryInfoKHR build_b_shared_v = make_blas_info(
      &as_b, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x2100000ULL, &tri_a, NULL);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_a, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &as_rw_dep);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_b_shared_v, &range_ptr);
   assert(g_batch_count == 6);
   assert(util_dynarray_num_elements(
             &f.cmd.as_build_pending.infos,
             VkAccelerationStructureBuildGeometryInfoKHR) == 2);
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 7 && g_batches[6].info_count == 2);

   /* Case 5: Indexed triangles (indexData WAR) and transformData WAR. */
   VkAccelerationStructureGeometryKHR tri_idx = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = 0x540000ULL,
         .vertexStride = 12,
         .maxVertex = 32,
         .indexType = VK_INDEX_TYPE_UINT16,
         .indexData.deviceAddress = 0x560000ULL,
         .transformData.deviceAddress = 0x580000ULL,
      },
   };
   VkAccelerationStructureBuildGeometryInfoKHR build_idx = make_blas_info(
      &as_a, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x2000000ULL, &tri_idx, NULL);
   VkAccelerationStructureBuildGeometryInfoKHR build_ov_idx = make_blas_info(
      &as_b, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x560020ULL, &tri_b, NULL);
   VkAccelerationStructureBuildGeometryInfoKHR build_ov_xform = make_blas_info(
      &as_b, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x580010ULL, &tri_b, NULL);

   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_idx, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &as_rw_dep);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_ov_idx, &range_ptr);
   assert(g_batch_count == 8 && g_batches[7].info_count == 1);
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 9);

   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_idx, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &as_rw_dep);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_ov_xform, &range_ptr);
   assert(g_batch_count == 10 && g_batches[9].info_count == 1);
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 11);

   /* Case 6: AABB buffer WAR. */
   VkAccelerationStructureGeometryKHR aabb_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
         .data.deviceAddress = 0x5a0000ULL,
         .stride = 24,
      },
   };
   VkAccelerationStructureBuildGeometryInfoKHR build_aabb = make_blas_info(
      &as_a, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x2000000ULL, &aabb_geom, NULL);
   VkAccelerationStructureBuildGeometryInfoKHR build_ov_aabb = make_blas_info(
      &as_b, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x5a0040ULL, &tri_b, NULL);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_aabb, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &as_rw_dep);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_ov_aabb, &range_ptr);
   assert(g_batch_count == 12 && g_batches[11].info_count == 1);
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 13);

   /* Case 7: Unbounded inputs (arrayOfPointers TLAS): parallel builds without
    * a barrier still coalesce, but a kept barrier forces a drain. */
   VkAccelerationStructureGeometryKHR ptr_inst1 = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .arrayOfPointers = VK_TRUE,
         .data.deviceAddress = 0x600000ULL,
      },
   };
   VkAccelerationStructureGeometryKHR ptr_inst2 = ptr_inst1;
   ptr_inst2.geometry.instances.data.deviceAddress = 0x610000ULL;
   VkAccelerationStructureBuildGeometryInfoKHR build_t1 =
      make_tlas_info(&tlas1, 0x2200000ULL, &ptr_inst1);
   VkAccelerationStructureBuildGeometryInfoKHR build_t2 =
      make_tlas_info(&tlas2, 0x2300000ULL, &ptr_inst2);

   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_t1, &range_ptr);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_t2, &range_ptr);
   assert(g_batch_count == 13);
   assert(util_dynarray_num_elements(
             &f.cmd.as_build_pending.infos,
             VkAccelerationStructureBuildGeometryInfoKHR) == 2);
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 14 && g_batches[13].info_count == 2);

   /* Across a kept barrier, unbounded TLAS inputs must drain before build_t2. */
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_t1, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &as_rw_dep);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_t2, &range_ptr);
   assert(g_batch_count == 15 && g_batches[14].info_count == 1);
   assert(g_batches[14].dst[0] == vk_acceleration_structure_to_handle(&tlas1));
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 16 && g_batches[15].info_count == 1);

   /* Bounded BLAS -> kept barrier -> unbounded BLAS (undefined vertexFormat)
    * must also drain! */
   VkAccelerationStructureGeometryKHR tri_undef = tri_b;
   tri_undef.geometry.triangles.vertexFormat = VK_FORMAT_UNDEFINED;
   VkAccelerationStructureBuildGeometryInfoKHR build_undef = make_blas_info(
      &as_b, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x2100000ULL, &tri_undef, NULL);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_a, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &as_rw_dep);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build_undef, &range_ptr);
   assert(g_batch_count == 17 && g_batches[16].info_count == 1);
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 18 && g_batches[17].info_count == 1);

   fixture_fini(&f);
}

static void
test_pre_batch_barrier_ordering(bool gen1)
{
   struct test_fixture f;
   fixture_init(&f);
   g_flush_passthrough = true;
   if (gen1) {
      f.dev.dev.chip = AGX_CHIP_G15S;
      f.dev.m5_native_as = false;
      f.dev.g17p_native_as = true;
   }
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   /* Simulate an earlier CDM stream that built BLAS A before this batch. */
   struct hk_cs earlier_cdm = {
      .type = HK_CS_CDM,
      .sync = {.seq = 1},
   };
   f.cmd.sync.next_seq = 2;
   f.cmd.sync.last[1][HK_SYNC_CDM] = &earlier_cdm;
   f.cmd.sync.last_any[HK_SYNC_CDM] = &earlier_cdm;

   struct vk_acceleration_structure as_a, as_b1, as_b2;
   init_as(&as_a, 0x100000ULL, 0x8000ULL);
   init_as(&as_b1, 0x110000ULL, 0x8000ULL);
   init_as(&as_b2, 0x120000ULL, 0x8000ULL);

   VkAccelerationStructureGeometryKHR tri1 = {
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
   VkAccelerationStructureGeometryKHR tri2 = tri1;
   tri2.geometry.triangles.vertexData.deviceAddress = 0x510000ULL;
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 16};
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;

   /* Build B1, kept AS_BUILD -> AS_BUILD barrier, then out-of-place update
    * reading src BLAS A (built in earlier_cdm). B1 and B2 coalesce, and flush
    * must emit the merged kept barrier BEFORE the batch so B2 waits on
    * earlier_cdm before reading A! */
   VkAccelerationStructureBuildGeometryInfoKHR b1 = make_blas_info(
      &as_b1, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR, 0x2000000ULL,
      &tri1, NULL);
   VkAccelerationStructureBuildGeometryInfoKHR b2 = make_blas_info(
      &as_b2, &as_a, VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR, 0x2100000ULL,
      &tri2, NULL);

   const VkMemoryBarrier2 kept_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   const VkDependencyInfo kept_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &kept_bar,
   };

   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b1, &range_ptr);
   assert(!f.cmd.as_build_pending.has_pre_barrier);
   hk_CmdPipelineBarrier2(cb, &kept_dep);
   assert(f.cmd.as_build_pending.had_kept_barrier);
   assert(!f.cmd.as_build_pending.has_pre_barrier);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b2, &range_ptr);
   assert(g_batch_count == 0);
   assert(f.cmd.as_build_pending.has_pre_barrier);

   /* Drain with an empty dependency: must emit pre-barrier (D) BEFORE batch
    * build (I), and post-barrier (D) AFTER batch build. */
   const VkDependencyInfo drain_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 1 && g_batches[0].info_count == 2);
   assert(strcmp(g_events, "DID") == 0);
   assert(g_emitted_bar_count == 2);
   assert(g_emitted_bars[0].srcStageMask ==
          VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);
   assert(g_emitted_bars[0].dstAccessMask ==
          VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
   /* Confirm real hk_sync raised req[HK_SYNC_COMPUTE][CDM] to wait on
    * earlier_cdm BEFORE vk_cmd_build_acceleration_structures_indirect ran! */
   assert(g_build_cdm_req[0].cut == &earlier_cdm);

   /* Single-BLAS batch + kept barrier + WriteASProps on the SAME BLAS does NOT
    * need a pre-barrier; WriteASProps on an EXTERNAL earlier-stream AS DOES! */
   struct hk_query_pool qp;
   init_query_pool(&qp, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                   16);
   VkAccelerationStructureKHR h_b1 = vk_acceleration_structure_to_handle(&as_b1);
   VkAccelerationStructureKHR h_a = vk_acceleration_structure_to_handle(&as_a);

   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &b1, &range_ptr);
   hk_CmdPipelineBarrier2(cb, &kept_dep);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_b1, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 0);
   assert(!f.cmd.as_build_pending.has_pre_barrier);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_a, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 1);
   assert(f.cmd.as_build_pending.has_pre_barrier);
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 2);
   assert(strcmp(g_events, "DIDDIPD") == 0);

   fixture_fini(&f);
}

static void
test_input_interval_fastpath_and_qcopy_hazard(void)
{
   struct test_fixture f;
   fixture_init(&f);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   const VkMemoryBarrier2 kept_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   const VkDependencyInfo kept_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &kept_bar,
   };
   const VkDependencyInfo drain_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };

   /* 1. Shared vertex pool with wide maxVertex, NO barriers: indexed
    *    firstVertex + maxVertex spills past the vertex pool into later
    *    builds' scratch, but without a barrier Vulkan imposes no order,
    *    so all 207 builds stay in ONE batch (matching base). */
   struct vk_acceleration_structure pool_as[207];
   const uint64_t pool_vtx_base = 0x10000000ULL;
   const uint64_t pool_idx_base = 0x11000000ULL;
   const uint64_t pool_scratch_base = 0x10080000ULL; /* inside wide maxVertex */
   for (uint32_t i = 0; i < 207; ++i) {
      init_as(&pool_as[i], 0x20000000ULL + i * 0x40000ULL, 0x20000ULL);
      VkAccelerationStructureGeometryKHR tri = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = pool_vtx_base,
            .vertexStride = 12,
            .maxVertex = 100000, /* spans 1.2 MB -> covers pool_scratch_base */
            .indexType = VK_INDEX_TYPE_UINT16,
            .indexData.deviceAddress = pool_idx_base + i * 0x1000ULL,
         },
      };
      VkAccelerationStructureBuildRangeInfoKHR range = {
         .primitiveCount = 32,
         .firstVertex = i * 96,
      };
      const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;
      VkAccelerationStructureBuildGeometryInfoKHR info = make_blas_info(
         &pool_as[i], NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
         pool_scratch_base + i * 0x100000ULL, &tri, NULL);
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info, &range_ptr);
   }
   assert(g_batch_count == 0);
   hk_m5_as_build_pending_flush(&f.cmd);
   assert(g_batch_count == 1 && g_batches[0].info_count == 207);

   /* 2. New build input overlapping a pending qcopy destination MUST drain
    *    (with or without a kept barrier after qcopy) because a joined build
    *    executes BEFORE the pending qcopy! */
   struct vk_acceleration_structure qa, qb;
   init_as(&qa, 0x30000000ULL, 0x8000ULL);
   init_as(&qb, 0x30010000ULL, 0x8000ULL);
   struct hk_query_pool qp;
   init_query_pool(&qp, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                   8);
   struct hk_buffer qdst;
   init_buffer(&qdst, 0x31000000ULL, 0x1000ULL);

   VkAccelerationStructureGeometryKHR tri_a = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = 0x32000000ULL,
         .vertexStride = 12,
         .maxVertex = 32,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureGeometryKHR tri_b = tri_a;
   tri_b.geometry.triangles.vertexData.deviceAddress = 0x31000000ULL; /* overlaps qdst */
   VkAccelerationStructureBuildRangeInfoKHR r1 = { .primitiveCount = 8 };
   const VkAccelerationStructureBuildRangeInfoKHR *r1_ptr = &r1;
   VkAccelerationStructureBuildGeometryInfoKHR info_a = make_blas_info(
      &qa, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x33000000ULL, &tri_a, NULL);
   VkAccelerationStructureBuildGeometryInfoKHR info_b = make_blas_info(
      &qb, NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
      0x33010000ULL, &tri_b, NULL);
   VkAccelerationStructureKHR h_qa = vk_acceleration_structure_to_handle(&qa);

   /* Use passthrough flush so intra-TU flushes (under both bfd and lld)
    * exercise the real flush + deferred prop_write + qcopy emission path. */
   g_flush_passthrough = true;

   /* Case 2a: with kept barrier before prop_write; build B input overlaps qdst */
   g_batch_count = 0;
   g_imm_prop_calls = 0;
   g_imm_qcopy_calls = 0;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info_a, &r1_ptr);
   hk_CmdPipelineBarrier2(cb, &kept_dep);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_qa, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 0);
   hk_CmdCopyQueryPoolResults(cb, hk_query_pool_to_handle(&qp), 0, 1,
                              hk_buffer_to_handle(&qdst), 0, 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_batch_count == 0 && g_imm_qcopy_calls == 0);
   assert(util_dynarray_num_elements(&f.cmd.as_build_pending.qcopies,
                                     struct hk_as_pending_qcopy) == 1);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info_b, &r1_ptr);
   assert(g_batch_count == 1 && g_batches[0].info_count == 1);
   assert(g_imm_prop_calls == 1 && g_imm_qcopy_calls == 1);
   hk_m5_as_build_pending_flush(&f.cmd);
   assert(g_batch_count == 2 && g_batches[1].info_count == 1);

   /* Case 2b: NO kept barrier at all, but pending qcopy still forces input-vs-
    * pending-write check so build B (reading qdst) drains batch 1 first. */
   g_batch_count = 0;
   g_imm_prop_calls = 0;
   g_imm_qcopy_calls = 0;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info_a, &r1_ptr);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_qa, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 0);
   hk_CmdCopyQueryPoolResults(cb, hk_query_pool_to_handle(&qp), 0, 1,
                              hk_buffer_to_handle(&qdst), 0, 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_batch_count == 0 && !f.cmd.as_build_pending.had_kept_barrier);
   assert(util_dynarray_num_elements(&f.cmd.as_build_pending.qcopies,
                                     struct hk_as_pending_qcopy) == 1);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info_b, &r1_ptr);
   assert(g_batch_count == 1 && g_batches[0].info_count == 1);
   assert(g_imm_prop_calls == 1 && g_imm_qcopy_calls == 1);
   hk_m5_as_build_pending_flush(&f.cmd);
   assert(g_batch_count == 2 && g_batches[1].info_count == 1);

   /* Case 2c: qcopy destination overlapping pending build1 inputs drains qcopy */
   struct hk_buffer qdst_over_a;
   init_buffer(&qdst_over_a, 0x32000000ULL, 0x1000ULL);
   g_batch_count = 0;
   g_imm_prop_calls = 0;
   g_imm_qcopy_calls = 0;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info_a, &r1_ptr);
   hk_CmdPipelineBarrier2(cb, &kept_dep);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_qa, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp), 0);
   assert(!hk_as_build_pending_try_queue_qcopy(
      &f.cmd, &qp, 0, 1, &qdst_over_a, 0, 8,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   hk_m5_as_build_pending_flush(&f.cmd);
   g_flush_passthrough = false;

   /* 3. 512 builds x 8 geometries (indexed + transform), both no-barriers and
    *    barrier-after-each, in both separate and interleaved buffer layouts:
    *    all 512 coalesce into 1 batch of 512 infos / 4096 geoms cleanly. */
   struct vk_acceleration_structure big_as[512];
   VkAccelerationStructureGeometryKHR geoms[8];
   VkAccelerationStructureBuildRangeInfoKHR ranges[8];
   const VkAccelerationStructureBuildRangeInfoKHR *ranges_ptr = ranges;
   for (unsigned mode = 0; mode < 3; ++mode) {
      /* mode 0: no barriers (separate), mode 1: kept barrier each (separate),
       * mode 2: kept barrier each (interleaved single-buffer layout). */
      const bool with_bar = (mode != 0);
      const bool interleaved = (mode == 2);
      g_batch_count = 0;
      for (uint32_t i = 0; i < 512; ++i) {
         uint64_t dst_va, scratch_va, in_base;
         if (interleaved) {
            uint64_t stride = 0x200000ULL;
            in_base = 0x40000000ULL + i * stride;
            dst_va = in_base + 0x10000ULL;
            scratch_va = in_base + 0x80000ULL;
         } else {
            in_base = 0x50000000ULL + i * 0x8000ULL;
            dst_va = 0x60000000ULL + i * 0x40000ULL;
            scratch_va = 0x100000000ULL + i * 0x200000ULL;
         }
         init_as(&big_as[i], dst_va, 0x20000ULL);
         for (uint32_t g = 0; g < 8; ++g) {
            geoms[g] = (VkAccelerationStructureGeometryKHR){
               .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
               .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
               .geometry.triangles = {
                  .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                  .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                  .vertexData.deviceAddress = in_base + g * 0x1000ULL,
                  .vertexStride = 12,
                  .maxVertex = 64,
                  .indexType = VK_INDEX_TYPE_UINT16,
                  .indexData.deviceAddress = in_base + g * 0x1000ULL + 0x600ULL,
                  .transformData.deviceAddress = in_base + g * 0x1000ULL + 0x900ULL,
               },
            };
            ranges[g] = (VkAccelerationStructureBuildRangeInfoKHR){
               .primitiveCount = 32,
            };
         }
         VkAccelerationStructureBuildGeometryInfoKHR info = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            .dstAccelerationStructure = vk_acceleration_structure_to_handle(&big_as[i]),
            .geometryCount = 8,
            .pGeometries = geoms,
            .scratchData.deviceAddress = scratch_va,
         };
         hk_CmdBuildAccelerationStructuresKHR(cb, 1, &info, &ranges_ptr);
         if (with_bar)
            hk_CmdPipelineBarrier2(cb, &kept_dep);
      }
      assert(g_batch_count == 0);
      hk_CmdPipelineBarrier2(cb, &drain_dep);
      assert(g_batch_count == 1 && g_batches[0].info_count == 512);
   }

   fixture_fini(&f);
}

/* Builds separated by the dependencies a D3D12 UAV barrier becomes. */
static void
test_uav_barrier_coalesce(bool gen1)
{
   struct test_fixture f;
   fixture_init(&f);
   if (gen1) {
      f.dev.dev.chip = AGX_CHIP_G17P;
      f.dev.m5_native_as = false;
      f.dev.g17p_native_as = true;
   }
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   const VkPipelineStageFlags2 build_stage =
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
   const VkPipelineStageFlags2 rt_stage =
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
   const VkPipelineStageFlags2 cs_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkAccessFlags2 as_rw = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
   const VkAccessFlags2 shader_rw =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

   VkMemoryBarrier2 bar = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bar,
   };
   const VkDependencyInfo drain_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };

   struct vk_acceleration_structure as[4];
   VkAccelerationStructureGeometryKHR tri[4];
   VkAccelerationStructureBuildGeometryInfoKHR build[4];
   for (unsigned i = 0; i < 4; ++i) {
      init_as(&as[i], 0x100000ULL + i * 0x10000ULL, 0x8000ULL);
      tri[i] = (VkAccelerationStructureGeometryKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = 0x500000ULL + i * 0x10000ULL,
            .vertexStride = 12,
            .maxVertex = 64,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
      };
      build[i] = make_blas_info(
         &as[i], NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
         0x2000000ULL + i * 0x100000ULL, &tri[i], NULL);
   }
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 16};
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;

   /* Four builds, a barrier on the acceleration structure after the first two
    * and a global one after the third: one batch, with the dependency on both
    * sides of it. */
   for (unsigned i = 0; i < 4; ++i) {
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[i], &range_ptr);
      bar.srcStageMask = bar.dstStageMask =
         build_stage | rt_stage | (i == 2 ? cs_stage : 0);
      bar.srcAccessMask = bar.dstAccessMask = as_rw | (i == 2 ? shader_rw : 0);
      if (i < 3)
         hk_CmdPipelineBarrier2(cb, &dep);
      assert(g_batch_count == 0);
   }
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 1 && g_batches[0].info_count == 4);
   assert(g_batches[0].has_pre_barrier && g_batches[0].had_kept_barrier);
   assert(g_batches[0].pre_src_stages == (build_stage | rt_stage | cs_stage));
   assert(g_batches[0].pre_dst_stages == (build_stage | rt_stage | cs_stage));
   assert(g_batches[0].pre_src_access == (as_rw | shader_rw));
   assert(g_batches[0].pre_dst_access == (as_rw | shader_rw));
   assert(g_batches[0].kept_src_stages == (build_stage | rt_stage | cs_stage));
   assert(g_batches[0].kept_dst_access == (as_rw | shader_rw));

   /* The memory of the builds decides, not the masks: shared scratch, a
    * vertex buffer in the pending destination, and scratch over pending
    * vertices each split. */
   bar.srcStageMask = bar.dstStageMask = build_stage | rt_stage;
   bar.srcAccessMask = bar.dstAccessMask = as_rw;
   for (unsigned hazard = 0; hazard < 3; ++hazard) {
      const uint32_t base = g_batch_count, bars = g_emitted_bar_count;
      VkAccelerationStructureGeometryKHR geom = tri[1];
      VkAccelerationStructureBuildGeometryInfoKHR second = build[1];
      second.pGeometries = &geom;
      if (hazard == 0)
         second.scratchData = build[0].scratchData;
      else if (hazard == 1)
         geom.geometry.triangles.vertexData.deviceAddress = as[0].addr;
      else
         second.scratchData.deviceAddress =
            tri[0].geometry.triangles.vertexData.deviceAddress;
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
      hk_CmdPipelineBarrier2(cb, &dep);
      assert(g_batch_count == base && g_emitted_bar_count == bars);
      /* The real flush, as above: the barrier lands between the builds. */
      g_flush_passthrough = true;
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &second, &range_ptr);
      g_flush_passthrough = false;
      assert(g_batch_count == base + 1);
      assert(g_batches[base].info_count == 1);
      assert(g_emitted_bar_count == bars + 1);
      assert(strcmp(g_events + g_event_count - 2, "ID") == 0);
      assert(g_emitted_bars[bars].srcStageMask == bar.srcStageMask);
      assert(g_emitted_bars[bars].srcAccessMask == bar.srcAccessMask);
      assert(g_emitted_bars[bars].dstStageMask == bar.dstStageMask);
      assert(g_emitted_bars[bars].dstAccessMask == bar.dstAccessMask);
      hk_CmdPipelineBarrier2(cb, &drain_dep);
      assert(g_batch_count == base + 2);
   }

   /* Everything else still ends the batch at the barrier. */
   const struct {
      VkPipelineStageFlags2 src_stage, dst_stage;
      VkAccessFlags2 src_access, dst_access;
   } drains[] = {
      {build_stage | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, build_stage,
       as_rw | shader_rw, as_rw},
      {build_stage, build_stage | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
       as_rw, as_rw | shader_rw},
      {build_stage, build_stage | VK_PIPELINE_STAGE_2_HOST_BIT, as_rw,
       as_rw | VK_ACCESS_2_HOST_READ_BIT},
      {cs_stage, build_stage, shader_rw,
       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT},
      {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
       VK_ACCESS_2_MEMORY_READ_BIT},
      {build_stage, rt_stage, as_rw, as_rw},
      {build_stage, cs_stage, as_rw, as_rw},
   };
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
   assert(hk_as_build_pending_barrier_keeps(&f.cmd, &dep));
   for (unsigned i = 0; i < ARRAY_SIZE(drains); ++i) {
      bar.srcStageMask = drains[i].src_stage;
      bar.dstStageMask = drains[i].dst_stage;
      bar.srcAccessMask = drains[i].src_access;
      bar.dstAccessMask = drains[i].dst_access;
      assert(!hk_as_build_pending_barrier_keeps(&f.cmd, &dep));
   }

   fixture_fini(&f);
}

/* One memory object can be bound at two addresses, which the intervals show as
 * disjoint. Every address a build names counts, in the pending build and in
 * the new one: with one of them in memory that can have a second address, a
 * barrier splits the batch. Other memory, right next to it, does not. */
static void
test_second_address(bool gen1)
{
   enum { DST, SRC, SCRATCH, VERTEX, INDEX, TRANSFORM, BOX_DST, BOX_SCRATCH,
          BOX_AABB, ADDRESSES };
   static const uint64_t addr[ADDRESSES] = {
      [DST] = 0x1000000ULL,       [SRC] = 0x2000000ULL,
      [SCRATCH] = 0x3000000ULL,   [VERTEX] = 0x4000000ULL,
      [INDEX] = 0x5000000ULL,     [TRANSFORM] = 0x6000000ULL,
      [BOX_DST] = 0x7000000ULL,   [BOX_SCRATCH] = 0x8000000ULL,
      [BOX_AABB] = 0x9000000ULL,
   };
   const VkMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bar,
   };
   const VkDependencyInfo drain_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };

   struct vk_acceleration_structure dst, src, box_dst;
   init_as(&dst, addr[DST], 0x8000ULL);
   init_as(&src, addr[SRC], 0x8000ULL);
   init_as(&box_dst, addr[BOX_DST], 0x8000ULL);
   const VkAccelerationStructureGeometryKHR tri = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = addr[VERTEX],
         .vertexStride = 12,
         .maxVertex = 64,
         .indexType = VK_INDEX_TYPE_UINT16,
         .indexData.deviceAddress = addr[INDEX],
         .transformData.deviceAddress = addr[TRANSFORM],
      },
   };
   const VkAccelerationStructureGeometryKHR box = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
         .data.deviceAddress = addr[BOX_AABB],
         .stride = sizeof(VkAabbPositionsKHR),
      },
   };
   const VkAccelerationStructureBuildGeometryInfoKHR build[2] = {
      make_blas_info(&dst, &src,
                     VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
                     VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
                     addr[SCRATCH], &tri, NULL),
      make_blas_info(&box_dst, NULL,
                     VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, 0,
                     addr[BOX_SCRATCH], &box, NULL),
   };
   const VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 16};
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;

   /* where 0: over the first bytes of the address, 1: right before it,
    * 2: over it, but no barrier between the builds. */
   for (unsigned test = 0; test < ADDRESSES * 2 * 3; ++test) {
      const unsigned which = test / 6, first = (test / 3) & 1, where = test % 3;
      struct test_fixture f;
      fixture_init(&f);
      if (gen1) {
         f.dev.dev.chip = AGX_CHIP_G17P;
         f.dev.m5_native_as = false;
         f.dev.g17p_native_as = true;
      }
      u_rwlock_init(&f.dev.alias_ranges.lock);
      /* The real flush, whichever linker (see above). */
      g_flush_passthrough = true;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      struct hk_alias_range far = {0}, near = {0};
      hk_alias_range_add(&f.dev, &far, 0xf000000ULL, 0x1000);
      hk_alias_range_add(&f.dev, &near,
                         where == 1 ? addr[which] - 0x100 : addr[which], 0x100);

      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[first], &range_ptr);
      if (where != 2)
         hk_CmdPipelineBarrier2(cb, &dep);
      assert(g_batch_count == 0);
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[!first], &range_ptr);
      if (where == 0) {
         /* Split, with the barrier between the two. */
         assert(g_batch_count == 1 && g_batches[0].info_count == 1);
         assert(g_batches[0].dst[0] == build[first].dstAccelerationStructure);
         assert(strcmp(g_events, "ID") == 0);
         assert(g_emitted_bars[0].dstAccessMask == bar.dstAccessMask);
      } else {
         assert(g_batch_count == 0);
      }
      hk_CmdPipelineBarrier2(cb, &drain_dep);
      assert(g_batch_count == (where == 0 ? 2 : 1));
      assert(g_batches[g_batch_count - 1].info_count == (where == 0 ? 1 : 2));

      /* The memory is gone: ordinary builds join again. */
      hk_alias_range_remove(&f.dev, &near);
      hk_alias_range_remove(&f.dev, &near);
      assert(f.dev.alias_ranges.count == 1);
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[first], &range_ptr);
      hk_CmdPipelineBarrier2(cb, &dep);
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[!first], &range_ptr);
      hk_CmdPipelineBarrier2(cb, &drain_dep);
      assert(g_batches[g_batch_count - 1].info_count == 2);

      hk_alias_range_remove(&f.dev, &far);
      assert(!f.dev.alias_ranges.count && !f.dev.alias_ranges.tree.root);
      u_rwlock_destroy(&f.dev.alias_ranges.lock);
      fixture_fini(&f);
   }

   /* A joined build runs ahead of the queries and query copies in the batch,
    * so their memory counts too. */
   for (unsigned test = 0; test < 3; ++test) {
      struct test_fixture f;
      fixture_init(&f);
      if (gen1) {
         f.dev.dev.chip = AGX_CHIP_G17P;
         f.dev.m5_native_as = false;
         f.dev.g17p_native_as = true;
      }
      u_rwlock_init(&f.dev.alias_ranges.lock);
      g_flush_passthrough = true;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      struct vk_acceleration_structure other;
      init_as(&other, 0xa000000ULL, 0x8000ULL);
      VkAccelerationStructureKHR h_other =
         vk_acceleration_structure_to_handle(&other);
      struct hk_query_pool qp;
      init_query_pool(
         &qp, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, 4);
      struct hk_buffer copy_dst;
      init_buffer(&copy_dst, 0xb000000ULL, 0x1000ULL);
      struct hk_alias_range near = {0};
      if (test)
         hk_alias_range_add(&f.dev, &near, test == 1 ? other.addr : 0xb000000ULL,
                            0x100);

      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
      hk_CmdPipelineBarrier2(cb, &dep);
      hk_CmdWriteAccelerationStructuresPropertiesKHR(
         cb, 1, &h_other,
         VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
         hk_query_pool_to_handle(&qp), 0);
      hk_CmdCopyQueryPoolResults(
         cb, hk_query_pool_to_handle(&qp), 0, 1, hk_buffer_to_handle(&copy_dst),
         0, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      hk_CmdPipelineBarrier2(cb, &dep);
      assert(g_batch_count == 0 && f.cmd.as_build_pending.qcopies.size);
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[1], &range_ptr);
      assert(g_batch_count == (test ? 1 : 0));

      hk_CmdPipelineBarrier2(cb, &drain_dep);
      hk_alias_range_remove(&f.dev, &near);
      u_rwlock_destroy(&f.dev.alias_ranges.lock);
      fixture_fini(&f);
   }
}

/* Compute-queue UAV/buffer-transition barriers and vkd3d-style postbuild
 * begin/end query barriers coalesce disjoint builds, interleaved property
 * writes, and non-contiguous query copies into one batch while preserving
 * pre/post barriers and draining on every unsafe stage, access, overlap, or
 * alias hazard. */
static void
test_compute_queue_uav_and_postbuild_batch(bool gen1)
{
   struct test_fixture f;
   fixture_init(&f);
   if (gen1) {
      f.dev.dev.chip = AGX_CHIP_G15S;
      f.dev.m5_native_as = false;
      f.dev.g17p_native_as = true;
   }
   u_rwlock_init(&f.dev.alias_ranges.lock);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   const VkPipelineStageFlags2 build_stage =
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
   const VkPipelineStageFlags2 rt_stage =
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
   const VkPipelineStageFlags2 cs_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 copy_stage = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 transfer_stage =
      VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkPipelineStageFlags2 clear_stage = VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkPipelineStageFlags2 top_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   const VkPipelineStageFlags2 indirect_stage =
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const VkAccessFlags2 as_rw =
      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
   const VkAccessFlags2 shader_rw =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 xfer_rw =
      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;

   struct vk_acceleration_structure as[4];
   VkAccelerationStructureGeometryKHR tri[4];
   VkAccelerationStructureBuildGeometryInfoKHR build[4];
   for (unsigned i = 0; i < 4; ++i) {
      init_as(&as[i], 0x1000000ULL + i * 0x20000ULL, 0x8000ULL);
      tri[i] = (VkAccelerationStructureGeometryKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = 0x2000000ULL + i * 0x20000ULL,
            .vertexStride = 12,
            .maxVertex = 64,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
      };
      build[i] = make_blas_info(
         &as[i], NULL, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
         0x3000000ULL + i * 0x100000ULL, &tri[i], NULL);
   }
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 16};
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;
   const VkDependencyInfo drain_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   };

   /* 1. Compute-queue global UAV + transfer/indirect barriers keep builds
    *    batched with pre+post barrier preservation. */
   const VkMemoryBarrier2 q_bars[] = {
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = top_stage | cs_stage | rt_stage | build_stage,
         .srcAccessMask = shader_rw | as_rw,
         .dstStageMask = indirect_stage | cs_stage | rt_stage | build_stage,
         .dstAccessMask =
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | shader_rw | as_rw,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = top_stage | cs_stage | transfer_stage | rt_stage |
                         build_stage | copy_stage | clear_stage,
         .srcAccessMask = shader_rw | xfer_rw | as_rw,
         .dstStageMask = indirect_stage | cs_stage | transfer_stage |
                         rt_stage | build_stage | copy_stage | clear_stage,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | shader_rw |
                          xfer_rw | as_rw,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask =
            cs_stage | transfer_stage | rt_stage | build_stage | copy_stage,
         .srcAccessMask = shader_rw | VK_ACCESS_2_TRANSFER_WRITE_BIT | as_rw,
         .dstStageMask = cs_stage | transfer_stage | rt_stage | build_stage |
                         copy_stage | clear_stage,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | xfer_rw,
      },
   };
   for (unsigned i = 0; i < 4; ++i) {
      hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[i], &range_ptr);
      if (i < ARRAY_SIZE(q_bars)) {
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &q_bars[i],
         };
         hk_CmdPipelineBarrier2(cb, &dep);
      }
      assert(g_batch_count == 0);
   }
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 1 && g_batches[0].info_count == 4);
   assert(g_batches[0].has_pre_barrier && g_batches[0].had_kept_barrier);
   assert(g_batches[0].pre_dst_stages & indirect_stage);
   assert(g_batches[0].pre_dst_access & VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
   assert(g_batches[0].kept_src_stages & clear_stage);

   /* 2. Full postbuild query pattern: Build(as[0], as[1]) -> begin_query_bar ->
    *    interleaved non-contiguous WriteProp+CopyQuery across two pools ->
    *    end_query_bar (COPY -> COMPUTE|RT, dstAccess == 0) ->
    *    begin_query_bar(uav_incoming) -> Build(as[2]) + WriteProp + CopyQuery
    *    -> end_query_bar. Flushes as ONE build batch, ONE prop batch, and ONE
    *    batched qcopy call (R), bracketed by pre/post barriers (DIPRD). */
   struct hk_query_pool qp0, qp1;
   init_query_pool(&qp0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                   16);
   init_query_pool(&qp1, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR, 16);
   struct hk_buffer dst_buf;
   init_buffer(&dst_buf, 0x8000000ULL, 0x1000ULL);

   const VkMemoryBarrier2 begin_q_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = build_stage,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = build_stage | copy_stage,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   const VkDependencyInfo begin_q_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &begin_q_bar,
   };
   const VkMemoryBarrier2 begin_q_uav_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = build_stage | cs_stage | rt_stage,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = build_stage | copy_stage,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   const VkDependencyInfo begin_q_uav_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &begin_q_uav_bar,
   };
   const VkMemoryBarrier2 end_q_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = copy_stage,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = cs_stage | rt_stage,
      .dstAccessMask = 0,
   };
   const VkDependencyInfo end_q_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &end_q_bar,
   };

   g_batch_count = 0;
   g_imm_prop_calls = 0;
   g_imm_qcopy_calls = 0;
   g_batch_qcopy_calls = 0;
   g_emitted_bar_count = 0;
   g_event_count = 0;
   g_events[0] = 0;
   g_flush_passthrough = true;

   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[1], &range_ptr);
   hk_CmdPipelineBarrier2(cb, &begin_q_dep);
   VkAccelerationStructureKHR h0 = vk_acceleration_structure_to_handle(&as[0]);
   VkAccelerationStructureKHR h1 = vk_acceleration_structure_to_handle(&as[1]);
   VkAccelerationStructureKHR h2 = vk_acceleration_structure_to_handle(&as[2]);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 0);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 0, 1, hk_buffer_to_handle(&dst_buf),
      0, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h1, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 1);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 1, 1, hk_buffer_to_handle(&dst_buf),
      64, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR,
      hk_query_pool_to_handle(&qp1), 0);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp1), 0, 1, hk_buffer_to_handle(&dst_buf),
      128, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   hk_CmdPipelineBarrier2(cb, &end_q_dep);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[2], &range_ptr);
   hk_CmdPipelineBarrier2(cb, &begin_q_uav_dep);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h2, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 2);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 2, 1, hk_buffer_to_handle(&dst_buf),
      192, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   hk_CmdPipelineBarrier2(cb, &end_q_dep);
   assert(g_batch_count == 0);
   assert(util_dynarray_num_elements(&f.cmd.as_build_pending.qcopies,
                                     struct hk_as_pending_qcopy) == 4);

   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 1 && g_batches[0].info_count == 3);
   assert(g_imm_prop_calls == 1 && g_last_imm_prop_count == 4);
   assert(g_imm_qcopy_calls == 0);
   assert(g_batch_qcopy_calls == 1 && g_last_batch_qcopy_count == 4);
   assert(strcmp(g_events, "DIPRD") == 0);
   assert(g_emitted_bar_count == 2);
   assert(g_emitted_bars[0].dstStageMask & copy_stage);
   assert(g_emitted_bars[0].dstAccessMask & VK_ACCESS_2_TRANSFER_WRITE_BIT);
   assert(g_emitted_bars[1].srcStageMask & copy_stage);
   assert(g_emitted_bars[1].dstStageMask & (cs_stage | rt_stage));

   /* 3. Single-BLAS batch + begin_query_barrier + WriteProp + CopyQuery MUST
    *    promote pre_barrier so earlier readers/writers of dst_buf are ordered
    *    before the query copy even when no second build joins. */
   g_batch_count = 0;
   g_imm_prop_calls = 0;
   g_imm_qcopy_calls = 0;
   g_batch_qcopy_calls = 0;
   g_emitted_bar_count = 0;
   g_event_count = 0;
   g_events[0] = 0;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
   hk_CmdPipelineBarrier2(cb, &begin_q_dep);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 3);
   assert(!f.cmd.as_build_pending.has_pre_barrier);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 3, 1, hk_buffer_to_handle(&dst_buf),
      256, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(f.cmd.as_build_pending.has_pre_barrier);
   hk_CmdPipelineBarrier2(cb, &drain_dep);
   assert(g_batch_count == 1 && g_imm_qcopy_calls == 1 &&
          g_batch_qcopy_calls == 0);
   assert(strcmp(g_events, "DIPQD") == 0);

   /* 4. Negative barrier predicate cases MUST drain. */
   g_flush_passthrough = false;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
   /* end_q_dep drains when qcopies.size == 0 */
   assert(!hk_as_build_pending_barrier_keeps(&f.cmd, &end_q_dep));
   const struct {
      VkPipelineStageFlags2 src_stage, dst_stage;
      VkAccessFlags2 src_access, dst_access;
   } bad_bars[] = {
      /* Missing AS stage on src with transfer/indirect access */
      {copy_stage, build_stage | copy_stage, VK_ACCESS_2_TRANSFER_WRITE_BIT,
       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
          VK_ACCESS_2_TRANSFER_WRITE_BIT},
      /* INDIRECT_COMMAND_READ without DRAW_INDIRECT stage */
      {build_stage | cs_stage, build_stage | cs_stage, as_rw | shader_rw,
       as_rw | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT},
      /* BLIT / RESOLVE / FRAGMENT / HOST stages */
      {build_stage, build_stage | VK_PIPELINE_STAGE_2_BLIT_BIT, as_rw,
       as_rw | VK_ACCESS_2_TRANSFER_WRITE_BIT},
      {build_stage, build_stage | VK_PIPELINE_STAGE_2_RESOLVE_BIT, as_rw,
       as_rw | VK_ACCESS_2_TRANSFER_WRITE_BIT},
      {build_stage | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
       build_stage | copy_stage, as_rw, as_rw | VK_ACCESS_2_TRANSFER_WRITE_BIT},
      {build_stage, build_stage | VK_PIPELINE_STAGE_2_HOST_BIT, as_rw,
       as_rw | VK_ACCESS_2_HOST_READ_BIT},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_bars); ++i) {
      const VkMemoryBarrier2 b = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = bad_bars[i].src_stage,
         .srcAccessMask = bad_bars[i].src_access,
         .dstStageMask = bad_bars[i].dst_stage,
         .dstAccessMask = bad_bars[i].dst_access,
      };
      const VkDependencyInfo d = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &b,
      };
      assert(!hk_as_build_pending_barrier_keeps(&f.cmd, &d));
   }
   /* Even with a pending qcopy, end_q_bar with graphics dstStage or non-zero
    * dstAccess MUST drain. */
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 4);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 4, 1, hk_buffer_to_handle(&dst_buf),
      320, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(hk_as_build_pending_barrier_keeps(&f.cmd, &end_q_dep));
   {
      VkMemoryBarrier2 gfx_end = end_q_bar;
      gfx_end.dstStageMask |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      const VkDependencyInfo d = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &gfx_end,
      };
      assert(!hk_as_build_pending_barrier_keeps(&f.cmd, &d));

      VkMemoryBarrier2 acc_end = end_q_bar;
      acc_end.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
      const VkDependencyInfo d2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &acc_end,
      };
      assert(!hk_as_build_pending_barrier_keeps(&f.cmd, &d2));
   }
   hk_CmdPipelineBarrier2(cb, &drain_dep);

   /* 5. prop_write reading an AS whose VA overlaps a pending qcopy dst MUST
    *    drain (reordering prop_write ahead of qcopy would break RAW). */
   struct vk_acceleration_structure as_ov_qdst;
   init_as(&as_ov_qdst, 0x8000000ULL, 0x1000ULL);
   VkAccelerationStructureKHR h_ov =
      vk_acceleration_structure_to_handle(&as_ov_qdst);
   const uint32_t base_b = g_batch_count;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 5);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 5, 1, hk_buffer_to_handle(&dst_buf),
      0, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h_ov, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 6);
   assert(g_batch_count == base_b + 1);

   /* 6. Across a kept barrier with a VA alias, a later prop_write (when qcopy
    *    is pending) OR a 2nd qcopy MUST drain rather than reorder/overlap. */
   struct hk_alias_range alias = {0};
   hk_alias_range_add(&f.dev, &alias, 0x8000000ULL, 0x1000);
   const uint32_t base_a = g_batch_count;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[1], &range_ptr);
   hk_CmdPipelineBarrier2(cb, &begin_q_dep);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 7);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 7, 1, hk_buffer_to_handle(&dst_buf),
      0, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_batch_count == base_a && f.cmd.as_build_pending.qcopies.size);
   /* Second prop_write while qcopy pending + kept barrier + alias drains! */
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h1, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 8);
   assert(g_batch_count == base_a + 1);

   /* Same for a 2nd qcopy after a kept barrier when both props were queued
    * before the 1st qcopy. */
   const uint32_t base_q = g_batch_count;
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[0], &range_ptr);
   hk_CmdBuildAccelerationStructuresKHR(cb, 1, &build[1], &range_ptr);
   hk_CmdPipelineBarrier2(cb, &begin_q_dep);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 9);
   hk_CmdWriteAccelerationStructuresPropertiesKHR(
      cb, 1, &h1, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
      hk_query_pool_to_handle(&qp0), 10);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 9, 1, hk_buffer_to_handle(&dst_buf),
      0, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_batch_count == base_q);
   hk_CmdCopyQueryPoolResults(
      cb, hk_query_pool_to_handle(&qp0), 10, 1, hk_buffer_to_handle(&dst_buf),
      64, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(g_batch_count == base_q + 1);

   hk_alias_range_remove(&f.dev, &alias);
   u_rwlock_destroy(&f.dev.alias_ranges.lock);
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
   test_postbuild_query_coalesce(false);
   test_postbuild_query_coalesce(true);
   test_postbuild_query_hazards();
   test_as_query_copy_wait_no_split();
   test_geometry_input_war_and_unbounded_drain();
   test_pre_batch_barrier_ordering(false);
   test_pre_batch_barrier_ordering(true);
   test_uav_barrier_coalesce(false);
   test_uav_barrier_coalesce(true);
   test_second_address(false);
   test_second_address(true);
   test_input_interval_fastpath_and_qcopy_hazard();
   test_compute_queue_uav_and_postbuild_batch(false);
   test_compute_queue_uav_and_postbuild_batch(true);
   printf("hk_m5_as_batch: all checks passed\n");
   return 0;
}
