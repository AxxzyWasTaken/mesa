/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verifies explicit, minimal precompiled-launch barriers and global-store /
 * AS-build state tracking across Gen1 RT (G15/G16G/G17P), M5 (G17G/S/C/D),
 * and G18G acceleration-structure builds, copies, serializations, and
 * deserializations.
 */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_device_aurora.h"
#include "aurora/libagx/gen1_as.h"
#include "hk_acceleration_structure.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "libagx_shaders.h"
#include "util/hash_table.h"
#include "vk_acceleration_structure.h"
#include "vk_alloc.h"
#include "vk_instance.h"

static struct hk_device dev;
static struct hk_physical_device pdev;
static struct vk_instance instance;

static struct {
   enum libagx_program idx;
   enum agx_barrier barrier;
   bool xfer_global_store;
   bool as_build_recording;
   bool indirect;
} launches[16];
static unsigned launch_count;
static unsigned barrier2_count;
static bool overlap_end_cleared_before_barrier;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *, size_t, unsigned,
                                    enum agx_bo_flags, const char *);
struct agx_bo *
__wrap_agx_bo_create(struct agx_device *d, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   assert(bo);
   bo->size = size;
   bo->flags = flags;
   bo->_map = calloc(1, size);
   bo->_map_size = size;
   assert(bo->_map);
   return bo;
}

__typeof__(agx_bo_bind) __wrap_agx_bo_bind;
int
__wrap_agx_bo_bind(struct agx_device *d, struct agx_bo *b, uint64_t addr,
                   size_t size, uint64_t offset, uint32_t flags)
{
   return 0;
}

static uint64_t next_va = 0x1000000000ull;
struct agx_va *__wrap_agx_va_alloc(struct agx_device *, uint64_t, uint64_t,
                                   enum agx_va_flags, uint64_t);
struct agx_va *
__wrap_agx_va_alloc(struct agx_device *d, uint64_t size, uint64_t align,
                    enum agx_va_flags flags, uint64_t fixed)
{
   struct agx_va *va = calloc(1, sizeof(*va));
   assert(va);
   va->addr = next_va;
   va->size_B = size;
   next_va += ALIGN_POT(size, MAX2(align, 4096u));
   return va;
}

void __wrap_agx_va_free(struct agx_device *, struct agx_va *, bool);
void
__wrap_agx_va_free(struct agx_device *d, struct agx_va *va, bool unbind)
{
   free(va);
}

void __wrap_hk_meta_begin(struct hk_cmd_buffer *, struct hk_meta_save *,
                          VkPipelineBindPoint);
void __wrap_hk_meta_end(struct hk_cmd_buffer *, struct hk_meta_save *,
                        VkPipelineBindPoint);
void
__wrap_hk_meta_begin(struct hk_cmd_buffer *c, struct hk_meta_save *s,
                     VkPipelineBindPoint p)
{
}
void
__wrap_hk_meta_end(struct hk_cmd_buffer *c, struct hk_meta_save *s,
                   VkPipelineBindPoint p)
{
}

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   assert(launch_count < ARRAY_SIZE(launches));
   launches[launch_count].idx = idx;
   launches[launch_count].barrier = barrier;
   launches[launch_count].xfer_global_store =
      cmd->state.xfer_global_store_recording;
   launches[launch_count].as_build_recording = cmd->state.as_build_recording;
   launches[launch_count].indirect = agx_is_indirect(grid);
   struct hk_cs *cs = cmd->current_cs.cs;
   if (cs) {
      cs->current = (uint32_t *)cs->current + 1;
      cs->overlap_precomp_end =
         (barrier & AGX_BARRIER_OVERLAP) ? cs->current : NULL;
      cs->stats.cmds++;
   }
   launch_count++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_pipeline_barrier2(VkCommandBuffer commandBuffer,
                           const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   overlap_end_cleared_before_barrier =
      !cmd->current_cs.cs || cmd->current_cs.cs->overlap_precomp_end == NULL;
   barrier2_count++;
}

static void
init_sparse_table(struct hk_gen1_sparse_table *t, struct agx_va *va,
                  unsigned entry_bytes)
{
   *t = (struct hk_gen1_sparse_table){.va = va, .entry_bytes = entry_bytes};
   util_dynarray_init(&t->pages, NULL);
}

static void
finish_sparse_table(struct hk_gen1_sparse_table *t)
{
   util_dynarray_foreach(&t->pages, struct agx_bo *, bo) {
      free((*bo)->_map);
      free(*bo);
   }
   util_dynarray_fini(&t->pages);
}

static VkCommandBuffer
seed_cmd(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint32_t *stream,
         size_t stream_words, uint8_t *upload_buf, size_t upload_bytes)
{
   memset(cmd, 0, sizeof(*cmd));
   vk_object_base_init(&dev.vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   list_inithead(&cmd->control_streams);
   cmd->uploader.main = (struct hk_uploader){
      .map = upload_buf,
      .base = 0x50000000ull,
      .capacity = upload_bytes,
      .cpu_cached = true,
   };
   memset(cs, 0, sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->start = stream;
   cs->current = stream;
   cs->end = stream + stream_words;
   cmd->current_cs.cs = cs;
   return hk_cmd_buffer_to_handle(cmd);
}

static struct hk_buffer as_buffers[16];
static unsigned as_buffer_count;

static VkAccelerationStructureKHR
create_as(uint64_t addr, uint64_t offset, uint64_t size)
{
   assert(as_buffer_count < ARRAY_SIZE(as_buffers));
   struct hk_buffer *buffer = &as_buffers[as_buffer_count++];
   memset(buffer, 0, sizeof(*buffer));
   buffer->vk.device_address = addr;
   vk_object_base_init(&dev.vk, &buffer->vk.base, VK_OBJECT_TYPE_BUFFER);
   const VkAccelerationStructureCreateInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = hk_buffer_to_handle(buffer),
      .offset = offset,
      .size = size,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
   };
   VkAccelerationStructureKHR out = VK_NULL_HANDLE;
   assert(hk_CreateAccelerationStructureKHR(hk_device_to_handle(&dev), &info,
                                            NULL, &out) == VK_SUCCESS);
   return out;
}

static void
destroy_as(VkAccelerationStructureKHR as)
{
   hk_DestroyAccelerationStructureKHR(hk_device_to_handle(&dev), as, NULL);
}

static void
test_gen1_as_barriers(void)
{
   static struct agx_va addr_va = {.addr = 0x1100000000ull};
   static struct agx_va table_va = {.addr = 0x1200000000ull};
   static struct agx_va meta_va = {.addr = 0x1300000000ull};
   static uint32_t stream[256];
   static uint8_t upload_buf[65536];

   dev.g17p_native_as = true;
   dev.m5_native_as = false;
   dev.gen1_as_lock_ready = true;
   simple_mtx_init(&dev.gen1_as_lock, mtx_plain);
   util_dynarray_init(&dev.gen1_ases, NULL);
   util_dynarray_init(&dev.gen1_as_windows, NULL);
   dev.gen1_as_free_head = UINT32_MAX;
   dev.gen1_as_ids = _mesa_pointer_hash_table_create(NULL);
   init_sparse_table(&dev.gen1_as_address_pages, &addr_va, 8);
   init_sparse_table(&dev.gen1_as_table_pages, &table_va, 16);
   init_sparse_table(&dev.gen1_as_metadata_pages, &meta_va, 64);

   /* Aligned ASes (slot bias == 0) and unaligned ASes (slot bias != 0). */
   VkAccelerationStructureKHR aligned_as = create_as(0x2000000000ull, 0, 20000);
   VkAccelerationStructureKHR aligned_as2 =
      create_as(0x2000000000ull, 32768, 20000);
   VkAccelerationStructureKHR biased_as[3];
   for (unsigned i = 0; i < ARRAY_SIZE(biased_as); ++i)
      biased_as[i] = create_as(0x2000000000ull, 256 + i * 512, 20000);

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   struct hk_cs cs;
   VkCommandBuffer cb;

   const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      dev.dev.chip = chips[c];

      /* 1. Empty-AS batch uses AGX_BARRIER_OVERLAP under xfer_global_store +
       *    as_build_recording, clears overlap_precomp_end before the trailing
       *    barrier, and respects FULLCDMBARRIER. */
      for (unsigned full = 0; full < 2; ++full) {
         dev.perftest = full ? HK_PERF_FULLCDMBARRIER : 0;
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         VkAccelerationStructureBuildGeometryInfoKHR infos[3];
         VkAccelerationStructureBuildRangeInfoKHR ranges[3];
         const VkAccelerationStructureBuildRangeInfoKHR *range_ptrs[3];
         for (unsigned i = 0; i < 3; ++i) {
            infos[i] = (VkAccelerationStructureBuildGeometryInfoKHR){
               .sType =
                  VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
               .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
               .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
               .dstAccelerationStructure = biased_as[i],
            };
            ranges[i] = (VkAccelerationStructureBuildRangeInfoKHR){0};
            range_ptrs[i] = &ranges[i];
         }
         launch_count = 0;
         barrier2_count = 0;
         overlap_end_cleared_before_barrier = false;
         hk_cmd_build_acceleration_structures(cb, 3, infos, range_ptrs, NULL,
                                              NULL);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(launch_count == 3);
         assert(barrier2_count == 1);
         assert(overlap_end_cleared_before_barrier);
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         const enum agx_barrier expected_empty =
            full ? AGX_BARRIER_ALL : AGX_BARRIER_OVERLAP;
         for (unsigned i = 0; i < 3; ++i) {
            assert(launches[i].idx == LIBAGX_GEN1_AS_EMPTY);
            assert(launches[i].barrier == expected_empty);
            assert(launches[i].xfer_global_store);
            assert(launches[i].as_build_recording);
         }
         vk_object_base_finish(&cmd->vk.base);
      }
      dev.perftest = 0;

      /* 2. Serialize & deserialize internal chains across normal, alias, and
       *    FULLCDMBARRIER modes. */
      for (unsigned mode = 0; mode < 3; ++mode) {
         dev.may_alias_memory = (mode == 1);
         dev.perftest = (mode == 2) ? HK_PERF_FULLCDMBARRIER : 0;
         const enum agx_barrier chain =
            (mode == 2 || (mode == 1 && hk_va_tagged_caches(chips[c])))
               ? AGX_BARRIER_ALL
               : AGX_BARRIER_NONE;

         /* Serialize with non-zero slot bias: serialize -> rebase -> restore
          * (buffer write, not an AS-build target; final launch uses
          * AGX_BARRIER_NONE so explicit Vulkan barriers govern consumers). */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyAccelerationStructureToMemoryInfoKHR ser_biased = {
            .sType =
               VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
            .src = biased_as[0],
            .dst = {.deviceAddress = 0x3000000000ull},
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
         };
         hk_CmdCopyAccelerationStructureToMemoryKHR(cb, &ser_biased);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 3);
         assert(launches[0].idx == LIBAGX_GEN1_AS_SERIALIZE &&
                launches[0].barrier == chain &&
                launches[0].xfer_global_store &&
                !launches[0].as_build_recording);
         assert(launches[1].idx == LIBAGX_GEN1_AS_REBASE &&
                launches[1].barrier == chain &&
                launches[1].xfer_global_store &&
                !launches[1].as_build_recording);
         assert(launches[2].idx == LIBAGX_GEN1_AS_RESTORE_RECORDS &&
                launches[2].barrier == AGX_BARRIER_NONE &&
                launches[2].xfer_global_store &&
                !launches[2].as_build_recording);
         vk_object_base_finish(&cmd->vk.base);

         /* Serialize with zero slot bias: single launch uses AGX_BARRIER_NONE. */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyAccelerationStructureToMemoryInfoKHR ser_aligned = {
            .sType =
               VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
            .src = aligned_as,
            .dst = {.deviceAddress = 0x3000000000ull},
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
         };
         hk_CmdCopyAccelerationStructureToMemoryKHR(cb, &ser_aligned);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 1);
         assert(launches[0].idx == LIBAGX_GEN1_AS_SERIALIZE &&
                launches[0].barrier == AGX_BARRIER_NONE &&
                launches[0].xfer_global_store &&
                !launches[0].as_build_recording);
         vk_object_base_finish(&cmd->vk.base);

         /* Copy with non-zero slot-bias delta: copy -> rebase -> restore
          * (marks as_build_recording; final launch uses AGX_BARRIER_NONE). */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyAccelerationStructureInfoKHR copy_biased = {
            .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
            .src = aligned_as,
            .dst = biased_as[0],
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
         };
         hk_CmdCopyAccelerationStructureKHR(cb, &copy_biased);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 3);
         assert(launches[0].idx == LIBAGX_GEN1_AS_COPY &&
                launches[0].barrier == chain &&
                launches[0].xfer_global_store &&
                launches[0].as_build_recording);
         assert(launches[1].idx == LIBAGX_GEN1_AS_REBASE &&
                launches[1].barrier == chain &&
                launches[1].xfer_global_store &&
                launches[1].as_build_recording);
         assert(launches[2].idx == LIBAGX_GEN1_AS_RESTORE_RECORDS &&
                launches[2].barrier == AGX_BARRIER_NONE &&
                launches[2].xfer_global_store &&
                launches[2].as_build_recording);
         vk_object_base_finish(&cmd->vk.base);

         /* Copy with zero slot-bias delta: single launch uses AGX_BARRIER_NONE
          * under as_build_recording. */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyAccelerationStructureInfoKHR copy_aligned = {
            .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
            .src = aligned_as,
            .dst = aligned_as2,
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
         };
         hk_CmdCopyAccelerationStructureKHR(cb, &copy_aligned);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 1);
         assert(launches[0].idx == LIBAGX_GEN1_AS_COPY &&
                launches[0].barrier == AGX_BARRIER_NONE &&
                launches[0].xfer_global_store &&
                launches[0].as_build_recording);
         vk_object_base_finish(&cmd->vk.base);

         /* Deserialize with non-zero slot bias:
          * deserialize -> rebase -> restore_records -> refs (refs must run
          * last so restore_records does not clobber relocated BLAS VAs in
          * instance-record slot 1). Marks as_build_recording; final launch
          * uses AGX_BARRIER_NONE. */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyMemoryToAccelerationStructureInfoKHR deser_biased = {
            .sType =
               VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
            .src = {.deviceAddress = 0x3000000000ull},
            .dst = biased_as[0],
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
         };
         hk_CmdCopyMemoryToAccelerationStructureKHR(cb, &deser_biased);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 4);
         assert(launches[0].idx == LIBAGX_GEN1_AS_DESERIALIZE &&
                launches[0].barrier == chain &&
                launches[0].xfer_global_store &&
                launches[0].as_build_recording);
         assert(launches[1].idx == LIBAGX_GEN1_AS_REBASE &&
                launches[1].barrier == chain &&
                launches[1].xfer_global_store &&
                launches[1].as_build_recording);
         assert(launches[2].idx == LIBAGX_GEN1_AS_RESTORE_RECORDS &&
                launches[2].barrier == chain &&
                launches[2].xfer_global_store &&
                launches[2].as_build_recording);
         assert(launches[3].idx == LIBAGX_GEN1_AS_DESERIALIZE_REFERENCES &&
                launches[3].barrier == AGX_BARRIER_NONE &&
                launches[3].xfer_global_store &&
                launches[3].as_build_recording);
         vk_object_base_finish(&cmd->vk.base);

         /* Deserialize with zero slot bias:
          * deserialize (chain) -> refs (final AGX_BARRIER_NONE). */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyMemoryToAccelerationStructureInfoKHR deser_aligned = {
            .sType =
               VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
            .src = {.deviceAddress = 0x3000000000ull},
            .dst = aligned_as,
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
         };
         hk_CmdCopyMemoryToAccelerationStructureKHR(cb, &deser_aligned);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 2);
         assert(launches[0].idx == LIBAGX_GEN1_AS_DESERIALIZE &&
                launches[0].barrier == chain &&
                launches[0].xfer_global_store &&
                launches[0].as_build_recording);
         assert(launches[1].idx == LIBAGX_GEN1_AS_DESERIALIZE_REFERENCES &&
                launches[1].barrier == AGX_BARRIER_NONE &&
                launches[1].xfer_global_store &&
                launches[1].as_build_recording);
         vk_object_base_finish(&cmd->vk.base);
      }
      dev.may_alias_memory = false;
      dev.perftest = 0;
   }

   free(cmd);
   destroy_as(aligned_as);
   destroy_as(aligned_as2);
   for (unsigned i = 0; i < ARRAY_SIZE(biased_as); ++i)
      destroy_as(biased_as[i]);
   util_dynarray_foreach(&dev.gen1_as_windows, struct hk_gen1_as_window, win) {
      free(win->trampolines->_map);
      free(win->trampolines);
      free(win->va);
   }
   util_dynarray_fini(&dev.gen1_as_windows);
   if (dev.gen1_as_window_roots) {
      free(dev.gen1_as_window_roots->_map);
      free(dev.gen1_as_window_roots);
      dev.gen1_as_window_roots = NULL;
   }
   finish_sparse_table(&dev.gen1_as_metadata_pages);
   finish_sparse_table(&dev.gen1_as_table_pages);
   finish_sparse_table(&dev.gen1_as_address_pages);
   _mesa_hash_table_destroy(dev.gen1_as_ids, NULL);
   util_dynarray_fini(&dev.gen1_ases);
   simple_mtx_destroy(&dev.gen1_as_lock);
   dev.gen1_as_lock_ready = false;
   dev.g17p_native_as = false;
}

static void
test_m5_and_g18_as_barriers(void)
{
   static struct agx_va m5_va = {.addr = 0x3000000000ull};
   static uint32_t stream[256];
   static uint8_t upload_buf[65536];

   dev.g17p_native_as = false;
   dev.m5_native_as = true;
   dev.m5_as_table_va = &m5_va;
   simple_mtx_init(&dev.m5_as_lock, mtx_plain);
   util_dynarray_init(&dev.m5_ases, NULL);
   util_dynarray_init(&dev.m5_as_table_pages, NULL);
   util_dynarray_init(&dev.m5_pending_as_ids, NULL);
   dev.dev.chip = AGX_CHIP_G17S;

   /* Size > HK_M5_AS_COPY_DIRECT_MAX_B (64 KiB) exercises the indirect setup
    * launches as well as the deserialize -> relink phase boundary. */
   VkAccelerationStructureKHR src = create_as(0x2100000000ull, 0, 128 * 1024);
   VkAccelerationStructureKHR dst = create_as(0x2200000000ull, 0, 128 * 1024);

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   struct hk_cs cs;
   VkCommandBuffer cb;

   const struct {
      enum agx_chip chip;
      bool weak_expected;
   } chips[] = {
      {AGX_CHIP_G17G, true},
      {AGX_CHIP_G17S, true},
      {AGX_CHIP_G17C, true},
      {AGX_CHIP_G17D, false},
      {AGX_CHIP_G18G, false},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      dev.dev.chip = chips[c].chip;

      for (unsigned mode = 0; mode < 3; ++mode) {
         dev.may_alias_memory = (mode == 1);
         dev.perftest = (mode == 2) ? HK_PERF_FULLCDMBARRIER : 0;
         const enum agx_barrier expected =
            (chips[c].weak_expected && mode == 0) ? AGX_BARRIER_NONE
                                                  : AGX_BARRIER_ALL;

         /* Copy: indirect setup -> indirect copy (marks as_build_recording). */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyAccelerationStructureInfoKHR copy_info = {
            .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
            .src = src,
            .dst = dst,
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
         };
         hk_CmdCopyAccelerationStructureKHR(cb, &copy_info);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 2);
         assert(launches[0].idx == LIBAGX_AGX3_AS_COPY_INDIRECT_SETUP &&
                launches[0].barrier == expected &&
                launches[0].xfer_global_store &&
                !launches[0].as_build_recording && !launches[0].indirect);
         assert(launches[1].idx == LIBAGX_AGX3_AS_COPY &&
                launches[1].barrier == AGX_BARRIER_NONE &&
                launches[1].xfer_global_store &&
                launches[1].as_build_recording && launches[1].indirect);
         vk_object_base_finish(&cmd->vk.base);

         /* Serialize: indirect setup -> indirect serialize (buffer write, not
          * an AS-build target). */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyAccelerationStructureToMemoryInfoKHR ser_info = {
            .sType =
               VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
            .src = src,
            .dst = {.deviceAddress = 0x3100000000ull},
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
         };
         hk_CmdCopyAccelerationStructureToMemoryKHR(cb, &ser_info);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 2);
         assert(launches[0].idx == LIBAGX_AGX3_AS_SERIALIZE_INDIRECT_SETUP &&
                launches[0].barrier == expected &&
                launches[0].xfer_global_store &&
                !launches[0].as_build_recording && !launches[0].indirect);
         assert(launches[1].idx == LIBAGX_AGX3_AS_SERIALIZE &&
                launches[1].barrier == AGX_BARRIER_NONE &&
                launches[1].xfer_global_store &&
                !launches[1].as_build_recording && launches[1].indirect);
         vk_object_base_finish(&cmd->vk.base);

         /* Deserialize: indirect setup -> deserialize -> relink. */
         cb = seed_cmd(cmd, &cs, stream, ARRAY_SIZE(stream),
                                             upload_buf, sizeof(upload_buf));
         launch_count = 0;
         const VkCopyMemoryToAccelerationStructureInfoKHR deser_info = {
            .sType =
               VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
            .src = {.deviceAddress = 0x3100000000ull},
            .dst = dst,
            .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
         };
         hk_CmdCopyMemoryToAccelerationStructureKHR(cb, &deser_info);
         assert(!vk_command_buffer_has_error(&cmd->vk));
         assert(!cmd->state.xfer_global_store_recording);
         assert(!cmd->state.as_build_recording);
         assert(launch_count == 3);
         assert(launches[0].idx == LIBAGX_AGX3_AS_DESERIALIZE_INDIRECT_SETUP &&
                launches[0].barrier == expected &&
                launches[0].xfer_global_store &&
                !launches[0].as_build_recording && !launches[0].indirect);
         assert(launches[1].idx == LIBAGX_AGX3_AS_DESERIALIZE &&
                launches[1].barrier == expected &&
                launches[1].xfer_global_store &&
                launches[1].as_build_recording && launches[1].indirect);
         assert(launches[2].idx == LIBAGX_AGX3_AS_RELINK &&
                launches[2].barrier == AGX_BARRIER_NONE &&
                launches[2].xfer_global_store &&
                launches[2].as_build_recording && launches[2].indirect);
         vk_object_base_finish(&cmd->vk.base);
      }
      dev.may_alias_memory = false;
      dev.perftest = 0;
   }

   free(cmd);
   destroy_as(dst);
   destroy_as(src);
   util_dynarray_foreach(&dev.m5_as_table_pages, struct agx_bo *, bo) {
      free((*bo)->_map);
      free(*bo);
   }
   util_dynarray_fini(&dev.m5_as_table_pages);
   util_dynarray_fini(&dev.m5_pending_as_ids);
   util_dynarray_fini(&dev.m5_ases);
   simple_mtx_destroy(&dev.m5_as_lock);
   dev.m5_as_table_va = NULL;
   dev.m5_native_as = false;
}

int
main(void)
{
   vk_object_base_init(NULL, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   instance.base.client_visible = true;
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev.vk.instance = &instance;
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   dev.vk.dispatch_table.CmdPipelineBarrier2 = stub_cmd_pipeline_barrier2;

   test_gen1_as_barriers();
   test_m5_and_g18_as_barriers();

   for (unsigned i = 0; i < as_buffer_count; ++i)
      vk_object_base_finish(&as_buffers[i].vk.base);
   vk_object_base_finish(&dev.vk.base);
   vk_object_base_finish(&pdev.vk.base);
   vk_object_base_finish(&instance.base);
   printf("hk_rt_as_barriers: all checks passed\n");
   return 0;
}
