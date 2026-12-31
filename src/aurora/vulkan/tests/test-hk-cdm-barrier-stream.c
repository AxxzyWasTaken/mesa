/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Stream-level CPU-only test for AGX2 CDM barrier narrowing, sparse-site
 * patching, and stream-open gating through libhk. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "agx_nir.h"
#include "aurora/libagx/query.h"
#include "drm-uapi/drm_fourcc.h"
#include "hk_agx3c_acceleration_structure.h"
#include "hk_barrier.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_event.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_pack.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_shaders.h"
#include "nir_builder.h"
#include "wsi_common_private.h"

static bool force_next_chunk_switch;
static uint8_t alt_chunk[0x4000];

void __real_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs, size_t space);
void __wrap_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs, size_t space);

void
__wrap_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              size_t space)
{
   if (force_next_chunk_switch && space >= 0x2000) {
      force_next_chunk_switch = false;
      cs->current = alt_chunk;
      cs->end = alt_chunk + sizeof(alt_chunk);
      cs->stream_linked = true;
      return;
   }
   __real_hk_ensure_cs_has_space(cmd, cs, space);
}

static uint32_t
barrier_record(uint32_t mask)
{
   return mask | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
}

struct fixture {
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   uint8_t stream[0x8000];
   /* The passes of fs2cs_target() use VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    * not a layout shaders can read. */
   bool fs2cs_att_layout;
};

static void
fixture_init(struct fixture *f, enum agx_chip chip, uint32_t gpu_gen,
             uint32_t perftest)
{
   memset(f, 0, sizeof(*f));
   force_next_chunk_switch = false;

   f->dev.dev.chip = chip;
   f->dev.dev.params.gpu_generation = gpu_gen;
   f->dev.perftest = perftest;
   f->dev.cdm_barrier_default_mask =
      agx2_cdm_barrier_default_word(chip);
   u_rwlock_init(&f->dev.host_alias.patch_lock);
   u_rwlock_init(&f->dev.descriptor_buffers.lock);
   list_inithead(&f->dev.descriptor_buffers.list);

   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.sparse_sites = UTIL_DYNARRAY_INIT;

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->stream;
   f->cs.current = f->stream;
   f->cs.end = f->stream + sizeof(f->stream);
   f->cmd.current_cs.cs = &f->cs;
}

static void
fixture_fini(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sparse_sites);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
}

static bool
sparse_site_recorded(const struct hk_cmd_buffer *cmd, const uint32_t *word)
{
   util_dynarray_foreach(&cmd->sparse_sites, struct hk_sparse_site, site) {
      if (site->word == word)
         return true;
   }
   return false;
}

static VkDependencyInfo
make_ssbo_dep(VkMemoryBarrier2 *mb)
{
   *mb = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
   };
   return (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = mb,
   };
}

static VkDependencyInfo
make_broad_dep(VkMemoryBarrier2 *mb)
{
   *mb = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   return (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = mb,
   };
}

static struct agx_shader_info
make_compute_shader_info(bool uses_images)
{
   struct agx_shader_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .texture_state_count = uses_images ? 1 : 0,
   };
   return info;
}

static uint32_t *
emit_launch(struct fixture *f, struct agx_shader_info *info)
{
   hk_dispatch_with_usc(&f->dev, &f->cs, info, 0x1000, agx_1d(64),
                        agx_workgroup(64, 1, 1));
   return (uint32_t *)f->cs.current - 1;
}

static uint32_t *
emit_precomp_launch(struct fixture *f)
{
   struct agx_cdm_launch_word_0_packed launch = {0};
   f->cmd.state.cs.cdm_barrier_full_needed = true;
   f->cmd.state.cs.cdm_stream_has_images = true;
   hk_dispatch_with_usc_launch(&f->dev, &f->cs, launch, 0x1000, agx_1d(64),
                               agx_workgroup(64, 1, 1), false);
   return (uint32_t *)f->cs.current - 1;
}

/* Pure SSBO barrier between two AGX2 launches emits 0x170 between them and
 * defers the second launch's tail until stream close (0x1ff), while late
 * submit-time sparse patching upgrades both records to 0xfffff. */
static void
test_pure_ssbo_narrows_between_launches(enum agx_chip chip, uint32_t gen)
{
   struct fixture f;
   fixture_init(&f, chip, gen, 0);

   struct agx_shader_info pure = make_compute_shader_info(false);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);

   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cmd.state.cs.cdm_barrier_pending);
   assert(!f.cmd.state.cs.cdm_barrier_full_needed);

   emit_launch(&f, &pure);
   uint32_t *b1 = (uint32_t *)after_l1;
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   assert(f.cs.stats.cmds == 2);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(f.cs.cdm_flush_pending);
   assert(sparse_site_recorded(&f.cmd, b1));

   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   uint32_t *b2 = (uint32_t *)f.cs.current - 1;
   assert(*b2 == barrier_record(0x1ffu));
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.stats.flushes == 2);
   assert(sparse_site_recorded(&f.cmd, b2));
   assert((uint8_t *)b2 > (uint8_t *)after_l1);

   /* Late sparse creation upgrades both the narrowed 0x170 record and the
    * trailing 0x1ff record to the full word at submit. */
   struct vk_command_buffer *cmds[] = { &f.cmd.vk };
   hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(*b2 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));

   fixture_fini(&f);
}

/* Even if the second launch triggers a chunk switch, the pending pure SSBO
 * barrier still emits 0x170 before launch 2 and 0x1ff on stream close. */
static void
test_pure_ssbo_narrows_before_chunk_switch(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);

   struct agx_shader_info pure = make_compute_shader_info(false);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(f.cs.cdm_flush_pending);

   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));

   force_next_chunk_switch = true;
   emit_launch(&f, &pure);
   assert(f.cs.stream_linked);
   uint32_t *b1 = (uint32_t *)after_l1;
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   uint32_t *b2 = (uint32_t *)f.cs.current - 1;
   assert(*b2 == barrier_record(0x1ffu));

   fixture_fini(&f);
}

/* Broad/image/merged barriers and stream close keep the conservative 0x1ff
 * default word; independent launches defer until stream close. */
static void
test_conservative_cases_keep_default_word(void)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   struct agx_shader_info img = make_compute_shader_info(true);
   VkMemoryBarrier2 mb_ssbo, mb_broad;
   VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb_ssbo);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);

   /* 1. No barrier between two launches: zero mid-stream barriers, 0x1ff at close. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   emit_launch(&f, &pure);
   assert(f.cs.stats.flushes == 0);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
   assert(f.cs.stats.flushes == 1);
   fixture_fini(&f);

   /* 2. Broad ALL_COMMANDS barrier between two launches. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   assert(f.cmd.state.cs.cdm_barrier_full_needed);
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 3. Pure SSBO barrier merged with a broader barrier before launch 2. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 4. Image producer -> pure SSBO barrier -> pure consumer. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &img);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 5. Pure producer -> pure SSBO barrier -> image consumer. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &img);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 6. Pure producer -> pure SSBO barrier -> stream close (no launch 2). */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
   assert(f.cs.stats.flushes == 1);
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(!f.cmd.state.cs.cdm_stream_has_images);
   fixture_fini(&f);
}

/* G14G narrowing, sparse devices, and fullcdmbarrier overrides. */
static void
test_full_word_and_overrides(void)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);

   /* G14G uses the reduced 0x1ff AGX2 default word and narrows pure SSBO
    * barriers to 0x170 like G13G/G13X/G14X. */
   fixture_init(&f, AGX_CHIP_G14G, 14, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   fixture_fini(&f);

   /* Sparse resource created before launch 2 inhibits narrowing. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   p_atomic_set(&f.dev.sparse_used, 1);
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);

   /* fullcdmbarrier ends the stream at the barrier and emits 0xfffff. */
   fixture_init(&f, AGX_CHIP_G13X, 13, HK_PERF_FULLCDMBARRIER);
   uint32_t *b1 = emit_launch(&f, &pure);
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);
}

/* Non-M5 HAL300 (G18G) keeps open unsealed compute streams alive across
 * non-host pipeline barriers without AGX2 narrowing state, while sealed/empty
 * streams, pending immediate writes, end timestamps, host barriers,
 * fullcdmbarrier, and open graphics batches still end the compute stream. */
static void
test_stream_open_limits(void)
{
   struct fixture f;
   VkMemoryBarrier2 mb, mb_broad, mb_host;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);
   mb_host = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   VkDependencyInfo dep_host = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_host,
   };

   /* G18G open unsealed stream stays open across compute/general barriers. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   f.cs.stats.cmds = 1;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   assert(!f.cmd.state.cs.cdm_barrier_pending);

   /* Host access, sealed stream, empty stream, imm_writes, end timestamp,
    * open graphics batch, and FULLCDMBARRIER still close the G18G stream. */
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(f.cs.cdm_barrier_split);
   f.cs.cdm_barrier_split = false;
   f.cs.g18_dispatch_sealed = true;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!hk_cdm_visibility_flush_needed(&f.dev, &f.cs, false));
   f.cs.g18_dispatch_sealed = false;

   f.cs.stats.cmds = 0;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.stats.cmds = 1;

   f.cs.imm_writes.size = sizeof(uint64_t);
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.imm_writes.size = 0;

   f.cs.timestamp.end.handle = 1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.timestamp.end.handle = 0;

   struct hk_cs g18_gfx = {0};
   f.cmd.current_cs.gfx = &g18_gfx;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cmd.current_cs.gfx = NULL;

   f.dev.perftest = HK_PERF_FULLCDMBARRIER;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cs.cdm_barrier_split);
   fixture_fini(&f);

   /* Open graphics batch on AGX2 must also end the compute stream. */
   fixture_init(&f, AGX_CHIP_G13X, 13, 0);
   struct hk_cs gfx_cs = {0};
   f.cs.stats.cmds = 1;
   f.cmd.current_cs.gfx = &gfx_cs;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cmd.state.cs.cdm_barrier_full_needed);
   fixture_fini(&f);
}

static void
test_defer_flush_g13(enum agx_chip chip)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   VkMemoryBarrier2 mb_ssbo, mb_broad;
   VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb_ssbo);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);

   /* 1. Two independent launches: zero barriers between them, 0x1ff at close. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   size_t len1 = (uint8_t *)f.cs.current - f.stream;
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   assert((size_t)((uint8_t *)f.cs.current - f.stream) == 2 * len1);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 1);
   uint32_t *end_w = (uint32_t *)f.cs.current - 1;
   assert(*end_w == barrier_record(0x1ffu));
   assert(sparse_site_recorded(&f.cmd, end_w));
   fixture_fini(&f);

   /* 2. Pure SSBO barrier between two launches emits 0x170; stream close emits
    * 0x1ff; late sparse patching upgrades both to 0xfffff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &pure);
   uint32_t *mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x170u));
   assert(sparse_site_recorded(&f.cmd, mid_w));
   assert(f.cs.cdm_flush_pending);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(!f.cs.cdm_flush_pending);
   uint32_t *tail_w = (uint32_t *)f.cs.current - 1;
   assert(*tail_w == barrier_record(0x1ffu));
   assert(sparse_site_recorded(&f.cmd, tail_w));
   p_atomic_set(&f.dev.sparse_used, 1);
   struct vk_command_buffer *cmds[] = {&f.cmd.vk};
   hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
   assert(*mid_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);

   /* 3. Broad barrier between two launches emits 0x1ff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   emit_launch(&f, &pure);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(f.cs.cdm_flush_pending);
   fixture_fini(&f);

   /* 4. Deferred launch followed by in_meta launch flushes 0x1ff before meta
    * and meta emits trailing 0x1ff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   f.cmd.in_meta = true;
   uint32_t *meta_tail = emit_launch(&f, &pure);
   f.cmd.in_meta = false;
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*meta_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   fixture_fini(&f);

   /* 5. Internal precomp launches (e.g. query reset -> query copy on the same
    * stream) never defer: each emits its own trailing 0x1ff flush. */
   fixture_init(&f, chip, 13, 0);
   uint32_t *p1_tail = emit_precomp_launch(&f);
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 1);
   uint32_t *p2_tail = emit_precomp_launch(&f);
   assert(*p2_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 6. Deferred app dispatch followed by precomp drains 0x1ff before precomp
    * and emits trailing 0x1ff after precomp. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   after_l1 = f.cs.current;
   p1_tail = emit_precomp_launch(&f);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 7. Deferred app dispatch -> pure SSBO barrier -> precomp must upgrade the
    * pending barrier to full 0x1ff (not 0x170) and flush after precomp. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   p1_tail = emit_precomp_launch(&f);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 8. fullcdmbarrier disables deferral and emits 0xfffff per launch. */
   fixture_init(&f, chip, 13, HK_PERF_FULLCDMBARRIER);
   uint32_t *b1 = emit_launch(&f, &pure);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(!f.cs.cdm_flush_pending);
   fixture_fini(&f);
}

/* hk_cdm_flush_recorded() and hk_cdm_flush_orders_image_writes() describe what
 * the flush does: a chip whose stream gets no record must not claim that the
 * stream orders anything. */
static void
test_flush_capability_matches_stream(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen, clusters;
   } cases[] = {
      {AGX_CHIP_G13G, 13, 1}, {AGX_CHIP_G13X, 13, 2}, {AGX_CHIP_G14G, 14, 1},
      {AGX_CHIP_G14X, 14, 2}, {AGX_CHIP_G15G, 15, 1}, {AGX_CHIP_G15S, 15, 2},
      {AGX_CHIP_G15C, 15, 4}, {AGX_CHIP_G16G, 16, 1}, {AGX_CHIP_G17P, 17, 1},
      {AGX_CHIP_G17G, 17, 1}, {AGX_CHIP_G17S, 17, 2}, {AGX_CHIP_G17C, 17, 4},
      {AGX_CHIP_G17D, 17, 8}, {AGX_CHIP_G18G, 18, 1},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned memory = 0; memory < 2; ++memory) {
         struct fixture f;
         fixture_init(&f, cases[i].chip, cases[i].gen, 0);
         f.dev.dev.params.num_clusters_total = cases[i].clusters;
         f.cs.stats.cmds = 1;
         hk_cdm_visibility_flush(&f.dev, &f.cs, memory);

         const bool recorded = f.cs.current != f.cs.start;
         assert(recorded == (f.cs.strong_flush_end != NULL));
         assert(recorded == hk_cdm_flush_recorded(&f.dev));
         assert(recorded || !hk_cdm_flush_orders_image_writes(&f.dev));
         fixture_fini(&f);
      }
   }
}

static void
agx3_reset_cs_with_weak_barrier(struct fixture *f)
{
   f->cs.current = f->stream + 64;
   f->cs.weak_barrier_end = f->cs.current;
   f->cs.strong_flush_end = NULL;
   f->cs.memory_flush_end = NULL;
   f->cs.pending_ssbo_barrier_end = NULL;
   f->cs.pending_ssbo_image_flush = false;
   f->cs.pending_image_write_flush = false;
   f->cs.pending_gfx_visibility_flush = false;
   f->cs.pending_gfx_visibility_alias = false;
   f->cs.pending_gfx_chain = HK_SYNC_GFX_STAGE_NONE;
   f->cs.pending_indirect_arg_flush = false;
   f->cs.pending_memory_read_flush = false;
   f->cs.pending_indirect_geom_flush = false;
   f->cs.pending_indirect_geom_word = NULL;
   f->cs.has_indirect_groups = false;
   f->cs.fs2cs_flushed = false;
   f->cs.has_unflushed_xfer_write = false;
   f->cs.xfer_writes_flushed = false;
   f->cs.has_unflushed_tiled_upload = false;
   f->cs.has_unflushed_xfer_image_write = false;
   f->cs.pending_xfer_visibility_flush = false;
   f->cs.pending_xfer_requires_global_store = false;
   f->cs.pending_xfer_chain = false;
   f->cs.pending_xfer_reaches = 0;
   f->cs.pending_xfer_one_address = false;
   f->cs.pending_att_flush = false;
   f->cs.pending_att_read_order = false;
   memset(&f->cs.fs2cs_reads, 0, sizeof(f->cs.fs2cs_reads));
   f->cs.unflushed_cut = false;
   f->cs.unflushed_avail = false;
   f->cs.app_dispatch_end = f->cs.current;
   f->cs.stats.cmds = 1;
   f->cs.one_address_cmds = 0;
   f->cs.stats.flushes = 0;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.state.cs.cdm_stream_optimal_images_only = false;
   f->cmd.sync.xfer_write_count = 0;
   f->cmd.sync.xfer_any = NULL;
}

static void
test_agx3_war_and_layout_barrier_flushes(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
   } chips[] = {
      {AGX_CHIP_G15G, 15},
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
      {AGX_CHIP_G17S, 17},
      {AGX_CHIP_G17C, 17},
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.dev.params.num_clusters_total = 1;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      struct hk_image plain_img;
      memset(&plain_img, 0, sizeof(plain_img));
      plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      plain_img.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_STORAGE_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;

      /* 1. Empty VkDependencyInfo is a complete no-op: preserves suspended
       * pass, sync.epoch, and open weak barrier. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.suspended_pass.valid = true;
      const uint32_t epoch0 = f.cmd.sync.epoch;
      const VkDependencyInfo empty = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      };
      hk_CmdPipelineBarrier2(cb, &empty);
      assert(f.cmd.suspended_pass.valid);
      assert(f.cmd.sync.epoch == epoch0);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == f.cs.current);

      /* 2. TOP_OF_PIPE -> FRAGMENT_SHADER (src_kinds == 0) does not bump
       * sync.epoch or emit a CDM flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      const uint32_t epoch1 = f.cmd.sync.epoch;
      VkImageMemoryBarrier2 init_bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&plain_img),
      };
      const VkDependencyInfo init_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &init_bar,
      };
      hk_CmdPipelineBarrier2(cb, &init_dep);
      assert(f.cmd.sync.epoch == epoch1);
      assert(f.cs.strong_flush_end == NULL);

      /* 3. WAR image layout transition (SHADER_READ_ONLY -> GENERAL,
       * COMPUTE -> COMPUTE, SHADER_READ -> SHADER_WRITE) keeps the weak
       * ordering record instead of upgrading to a strong flags=5 flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 war_img = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&plain_img),
      };
      const VkDependencyInfo war_img_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &war_img,
      };
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);

      /* 4. Cross-stage WAR (ALL_COMMANDS -> ALL_COMMANDS, SHADER_READ ->
       * SHADER_WRITE) also keeps the weak ordering record. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 all_war = war_img;
      all_war.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      all_war.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      all_war.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      all_war.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      const VkDependencyInfo all_war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &all_war,
      };
      hk_CmdPipelineBarrier2(cb, &all_war_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);

      /* 5. Safety: RAW image transition MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 raw_img = war_img;
      raw_img.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      raw_img.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      raw_img.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      raw_img.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      const VkDependencyInfo raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &raw_img,
      };
      hk_CmdPipelineBarrier2(cb, &raw_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 6. Safety: WAW image barrier MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 waw_img = war_img;
      waw_img.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      waw_img.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      const VkDependencyInfo waw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &waw_img,
      };
      hk_CmdPipelineBarrier2(cb, &waw_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 7. Safety: visibility-only half (srcAccess = 0, dstAccess = READ)
       * MUST emit a strong flush (Vulkan dependency chain). */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 vis_img = war_img;
      vis_img.srcAccessMask = 0;
      vis_img.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      const VkDependencyInfo vis_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &vis_img,
      };
      hk_CmdPipelineBarrier2(cb, &vis_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 8. Safety: queue-family ownership transfer MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 qf_img = war_img;
      qf_img.srcAccessMask = 0;
      qf_img.dstAccessMask = 0;
      qf_img.srcQueueFamilyIndex = 0;
      qf_img.dstQueueFamilyIndex = 1;
      const VkDependencyInfo qf_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &qf_img,
      };
      hk_CmdPipelineBarrier2(cb, &qf_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 9. Safety: pending transfer write forgotten into graphics MUST flush
       * even on a WAR access mask. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.sync.xfer_any = &f.cs;
      VkMemoryBarrier2 xfer_gfx_war = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      };
      const VkDependencyInfo xfer_gfx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &xfer_gfx_war,
      };
      hk_CmdPipelineBarrier2(cb, &xfer_gfx_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 10. Dynamic host-alias tracking: a pure WAR barrier with alias_live==0
       * records no alias patch site (it has no writes to make available even if
       * an alias is imported later). */
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cmd.alias_sites.size == 0 && f.cs.alias_sites == 0);

      VkMemoryBarrier2 cs_raw = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      const VkDependencyInfo cs_raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_raw,
      };
      f.dev.host_alias.dynamic = false;

      /* 11. Active VA aliasing (alias_live > 0): pure WAR/execution barriers
       * still keep the weak ordering tail and never upgrade an existing
       * non-memory-scoped strong flush, while RAW, WAW, visibility-only, QFOT,
       * and xfer-to-gfx barriers still take memory scope on VA-tagged chips. */
      const bool expect_mem_scope =
         hk_va_tagged_caches(chips[ci].chip) &&
         hk_cdm_memory_scope_form(&f.dev);
      p_atomic_set(&f.dev.alias_live, 1);

      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.stats.flushes == 0);

      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &all_war_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.stats.flushes == 0);

      /* Existing non-memory strong flush is not upgraded by a pure WAR. */
      agx3_reset_cs_with_weak_barrier(&f);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == NULL);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.stats.flushes == 1);

      /* Safety under alias_live > 0: RAW, WAW, visibility-only, QFOT, and
       * pending xfer-to-gfx MUST emit a strong (memory-scoped where applicable)
       * flush. */
      const VkDependencyInfo *must_flush[] = {
         &raw_dep,
         &waw_dep,
         &vis_dep,
         &qf_dep,
      };
      for (unsigned mi = 0; mi < ARRAY_SIZE(must_flush); ++mi) {
         agx3_reset_cs_with_weak_barrier(&f);
         hk_CmdPipelineBarrier2(cb, must_flush[mi]);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert((f.cs.memory_flush_end == f.cs.current) == expect_mem_scope);
      }

      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.sync.xfer_any = &f.cs;
      hk_CmdPipelineBarrier2(cb, &xfer_gfx_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem_scope);

      p_atomic_set(&f.dev.alias_live, 0);

      /* 12. Pure compute-stream SSBO barriers on
       * agx_chip_cdm_pure_ssbo_weak() chips keep the weak 0x60000160 ordering
       * record when !alias_scope, !cdm_stream_has_images, !gfx_open, and
       * !xfer_pending, while recording pending_ssbo_barrier_end and an alias
       * patch site; other chips, image-stream, fullcdmbarrier, and
       * active-alias cases still emit a strong flush. */
      const bool weak_ssbo_chip =
         agx_chip_cdm_pure_ssbo_weak(chips[ci].chip);
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.app_dispatch_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* Broad SHADER_READ (covering UBO/sampled/storage reads) stays weak on
       * weak_ssbo_chip with pending_ssbo_image_flush set when no prior
       * image/ray-query dispatch ran, and upgrades on the next
       * image/texel/ray-query dispatch; other chips emit a strong flush
       * immediately. */
      VkMemoryBarrier2 cs_broad_read = cs_raw;
      cs_broad_read.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
      const VkDependencyInfo cs_broad_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_broad_read,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_broad_read_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* DRAW_INDIRECT / INDIRECT_COMMAND_READ and COPY / TRANSFER_READ/WRITE
       * stay deferred on weak_ssbo_chip (with pending_ssbo_image_flush set so
       * any actual indirect or transfer dispatch upgrades the barrier in place
       * before executing), while other chips and pending transfers/imm_writes
       * still flush immediately. */
      VkMemoryBarrier2 cs_ind_raw = cs_raw;
      cs_ind_raw.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_2_COPY_BIT;
      cs_ind_raw.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT;
      cs_ind_raw.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_2_COPY_BIT;
      cs_ind_raw.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                 VK_ACCESS_2_TRANSFER_READ_BIT;
      const VkDependencyInfo cs_ind_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_ind_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* With an unflushed coherent transfer write on an SSBO-only stream
       * (!cdm_stream_has_images), weak_ssbo_chip defers the flush onto
       * pending_xfer_visibility_flush + pending_xfer_requires_global_store so
       * later pure-SSBO dispatches and coherent buffer transfers stay weak
       * while an image/indirect consumer still materializes the strong flush.
       * When cdm_stream_has_images is set (image/PBE transfer write) or on
       * non-weak_ssbo_chip, it MUST flush immediately and clear
       * has_unflushed_xfer_write. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cmd.sync.xfer_any = &f.cs;
      f.cs.has_unflushed_xfer_write = true;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_xfer_visibility_flush);
         assert(f.cs.pending_xfer_requires_global_store);
         assert(f.cs.has_unflushed_xfer_write);
         /* A subsequent image/indirect consumer materializes the strong flush. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_xfer_visibility_flush);
         assert(!f.cs.pending_xfer_requires_global_store);
         assert(!f.cs.has_unflushed_xfer_write);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cs.has_unflushed_xfer_write);
      }
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      f.cmd.sync.xfer_any = &f.cs;
      f.cs.has_unflushed_xfer_write = true;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.pending_ssbo_barrier_end == NULL);
      assert(!f.cs.pending_ssbo_image_flush);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);
      f.cmd.sync.xfer_any = NULL;

      /* An unrelated SSBO-only dispatch between a narrowed SSBO barrier and a
       * later storage-texel/image or indirect dispatch MUST retain
       * pending_ssbo_image_flush so the later dispatch still emits a strong
       * flush. A read-only texture or SSBO-only indirect dispatch flushes
       * before running (`needs_flush = true`) without poisoning
       * `cdm_stream_has_images` (`writes_images = false`) for subsequent SSBO
       * barriers. */
      if (weak_ssbo_chip) {
         agx3_reset_cs_with_weak_barrier(&f);
         util_dynarray_clear(&f.cmd.alias_sites);
         f.cs.alias_sites = 0;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);

         /* Unrelated SSBO-only dispatch runs and appends its own weak tail. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;

         /* Read-only texture or indirect SSBO-only dispatch flushes pending
          * SSBO writes before executing, but leaves cdm_stream_has_images false. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cs.stats.flushes == 1);

         /* Next SSBO barrier after that read-only/indirect dispatch stays weak. */
         f.cs.current = f.stream + 192;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
         assert(f.cs.strong_flush_end != f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);

         /* Later storage-image-writing dispatch triggers the deferred flush
          * AND sets cdm_stream_has_images so the following barrier flushes. */
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cs.stats.flushes == 2);

         /* Closing a stream with an unfulfilled pending_ssbo_image_flush also
          * flushes at stream end so later streams/merges see the writes. */
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, false);
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 1);
      }

      /* Compute + graphics shader stages with storage-only access also stay weak
       * on weak_ssbo_chip when no graphics stream is open. */
      VkMemoryBarrier2 cs_gfx_raw = cs_raw;
      cs_gfx_raw.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      cs_gfx_raw.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      const VkDependencyInfo cs_gfx_raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_gfx_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &cs_gfx_raw_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
      }

      /* Stream with prior image dispatch MUST emit a strong flush and clear
       * cdm_stream_has_images. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.pending_ssbo_barrier_end == NULL);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* UNIFORM_READ and MEMORY_READ stay weak on weak_ssbo_chip (coherent
       * with prior SSBO writes for main-program/CProg loads; MEMORY_READ arms
       * pending_memory_read_flush so descriptor-buffer and RT SBT launches
       * materialize the flush), while non-weak chips and explicit
       * DESCRIPTOR_BUFFER_READ_BIT_EXT emit a strong flush immediately. */
      VkMemoryBarrier2 cs_ubo_raw = cs_raw;
      cs_ubo_raw.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
      const VkDependencyInfo cs_ubo_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_ubo_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_ubo_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(!f.cs.pending_memory_read_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
      }

      VkMemoryBarrier2 cs_mem_raw = cs_raw;
      cs_mem_raw.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
      const VkDependencyInfo cs_mem_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_mem_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_mem_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.pending_memory_read_flush);
         /* Pure-SSBO dispatch without descriptor buffer keeps the weak record. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_memory_read_flush);
         /* Bound descriptor buffer materializes the strong flush. */
         f.cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         f.cmd.state.cs.descriptors.buffer_active = 0;
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_memory_read_flush);
         assert(!f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_memory_read_flush);
      }

      VkMemoryBarrier2 cs_desc_raw = cs_raw;
      cs_desc_raw.dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
      const VkDependencyInfo cs_desc_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_desc_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_desc_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_memory_read_flush);

      /* FULLCDMBARRIER override forces a strong flush. */
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;

      f.dev.host_alias.dynamic = false;

      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

static void
test_m5_indirect_refit_visibility(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G17S, 2},
      {AGX_CHIP_G17C, 4},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;
      fixture_init(&f, chips[i].chip, 17, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      f.dev.dev.params.num_clusters_total = chips[i].clusters;
      f.cs.stats.cmds = 1;
      f.cs.current = f.stream + AGX3_CDM_BARRIER_SIZE;
      f.cs.weak_barrier_end = f.cs.current;

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                             hk_m5_update_barrier_info());

      if (agx_chip_cdm_pure_ssbo_weak(chips[i].chip)) {
         /* On agx_chip_cdm_pure_ssbo_weak() M5 chips, the pure compute
          * barrier defers the visibility flush until the indirect refit
          * dispatch calls hk_agx3_prepare_cdm_dispatch_ex(...,
          * needs_flush=true, ...), which upgrades the barrier word in place
          * before the indirect grid fetch. */
         assert(f.cs.stats.flushes == 0 && f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.pending_indirect_arg_flush);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cs.pending_indirect_arg_flush);
      }

      uint8_t flush[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(&f.dev, false, flush));
      assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.current == f.stream + sizeof(flush));
      assert(memcmp(f.stream, flush, sizeof(flush)) == 0);
      fixture_fini(&f);
   }
}


static struct hk_cs *
alloc_g18g_cdm_cs(struct hk_cmd_buffer *cmd, uint8_t *buf, size_t cap,
                  size_t used, uint32_t cmds)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(cs != NULL);
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->start = buf;
   cs->current = buf + used;
   cs->end = buf + cap;
   cs->stats.cmds = cmds;
   cs->stats.calls = cmds;
   cs->sync.kind = HK_SYNC_COMPUTE;
   list_addtail(&cs->node, &cmd->control_streams);
   return cs;
}

static void
destroy_all_control_streams(struct hk_cmd_buffer *cmd)
{
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
}

/* A waiting query copy to a storage buffer must run after the kernel
 * publishes the start timestamp at command retirement. Disabling the fixed
 * carrier must not let the final merge undo the WAIT_BIT split. */
static void
test_g18g_timestamp_query_copy_split(void)
{
   struct fixture f;
   uint8_t a[0x1000], b[0x1000];
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
   struct hk_cmd_buffer *cmd = &f.cmd;
   list_inithead(&cmd->control_streams);
   cmd->current_cs.cs = NULL;

   hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                           (struct agx_timestamp_req){.handle = 1, .addr = 0x10000});
   struct hk_cs *producer = alloc_g18g_cdm_cs(cmd, a, sizeof(a), 64, 1);
   cmd->current_cs.cs = producer;
   hk_sync_stream_created(cmd, producer, &cmd->current_cs.cs, true);
   assert(producer->timestamp.start.handle == 1);

   /* CmdCopyQueryPoolResults with WAIT ends compute before acquiring the
    * query stream. Model the copy launch with the same recording hooks. */
   hk_cmd_buffer_end_compute(cmd);
   struct hk_cs *copy = alloc_g18g_cdm_cs(cmd, b, sizeof(b), 64, 1);
   cmd->current_cs.cs = copy;
   hk_sync_stream_created(cmd, copy, &cmd->current_cs.cs, true);
   assert(hk_query_command_cs(cmd) == copy);
   hk_cmd_buffer_end_compute(cmd);
   hk_cmd_buffer_merge_control_streams(cmd);
   assert(list_length(&cmd->control_streams) == 2);

   destroy_all_control_streams(cmd);
   fixture_fini(&f);
}

/* Final stream-list test: hk_cmd_buffer_merge_control_streams() merges
 * ordinary adjacent G18G compute streams up to HK_AGX3D_BATCH_LAUNCHES, while
 * preserving mandatory boundaries from HOST-access barriers and
 * FULLCDMBARRIER (including through an earlier merge into the preceding
 * stream). */
static void
test_g18g_merge_control_streams_preserves_barrier_splits(void)
{
   struct fixture f;
   VkMemoryBarrier2 mb_comp, mb_host;
   VkDependencyInfo dep_comp = make_ssbo_dep(&mb_comp);
   mb_host = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   VkDependencyInfo dep_host = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_host,
   };
   uint8_t buf_a[0x1000], buf_b[0x1000], buf_c[0x1000];

   /* 1. Control: two ordinary adjacent G18G streams (63 + 1 launches) merge. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, HK_AGX3D_BATCH_LAUNCHES - 1);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 1);
   struct hk_cs *only = list_first_entry(&f.cmd.control_streams, struct hk_cs, node);
   assert(only->stats.cmds == HK_AGX3D_BATCH_LAUNCHES);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 2. HOST-access barrier closes stream 1 and final merge keeps both separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   struct hk_cs *s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   f.cmd.current_cs.cs = s1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(s1->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 3. FULLCDMBARRIER closes stream 1 and final merge keeps both separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, HK_PERF_FULLCDMBARRIER);
   list_inithead(&f.cmd.control_streams);
   s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   f.cmd.current_cs.cs = s1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_comp));
   assert(s1->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 4. Three streams [A, B(host-split), C]: A+B merge preserving B's split, C stays separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   struct hk_cs *sa = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   struct hk_cs *sb = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   f.cmd.current_cs.cs = sb;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(sb->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_c, sizeof(buf_c), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   assert(sa->stats.cmds == 2 && sa->cdm_barrier_split);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 5. Launch cap still splits 63 + 2 launches. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, HK_AGX3D_BATCH_LAUNCHES - 1);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 2);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);
}


static void
test_hal200_flush_pending_indirect_for_chip(enum agx_chip chip, unsigned arch)
{
   assert(hk_agx3_can_batch_indirect_compute(chip));
   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = chip,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));

   /* 1. Three overlap-eligible launches elide the two interior weak barriers
    *    (24 + 24 + 28 = 76 bytes) and leave weak_barrier_end / app_dispatch_end
    *    pointing to the final launch's weak barrier. */
   struct fixture f;
   fixture_init(&f, chip, arch, 0);
   f.cs.current = f.stream;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 2. A non-overlap launch in the middle suppresses barrier elision on both
    *    adjacent boundaries (28 + 28 + 28 = 84 bytes). */
   fixture_init(&f, chip, arch, 0);
   f.cs.current = f.stream;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   const bool flags[3] = {true, false, true};
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = flags[i],
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          3 * AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 3. A pipeline barrier flushes pending indirect launches before recording
    *    its barrier flush on the final launch's weak barrier. */
   fixture_init(&f, chip, arch, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 4;
   f.cs.current = f.stream;
   f.cs.stats.cmds = 2;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 4. A batch is not cut at 64 launches: 200 overlap-eligible launches
    *    flush as one run, 199 bare launches and one with its weak barrier. */
   fixture_init(&f, chip, arch, 0);
   f.cs.current = f.stream;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 200; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          199 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

static void
test_g17p_flush_pending_indirect(void)
{
   test_hal200_flush_pending_indirect_for_chip(AGX_CHIP_G17P, 17);
   test_hal200_flush_pending_indirect_for_chip(AGX_CHIP_G16G, 16);
}

static void
test_g15s_flush_pending_indirect(void)
{
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G17P));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15S));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G16G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G13G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G14X));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15G));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15C));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G17G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G18G));

   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G15S,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));

   uint8_t weak_bytes[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info weak_info = {
      .chip = AGX_CHIP_G15S,
      .flags = 0,
      .wide_visibility = false,
   };
   assert(agx3_cdm_barrier_pack(&weak_info, weak_bytes));

   uint8_t strong_bytes[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info strong_info = {
      .chip = AGX_CHIP_G15S,
      .flags = 0x5,
      .wide_visibility = false,
   };
   assert(agx3_cdm_barrier_pack(&strong_info, strong_bytes));

   uint8_t wide_bytes[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info wide_info = {
      .chip = AGX_CHIP_G15S,
      .flags = 0x5,
      .wide_visibility = true,
   };
   assert(agx3_cdm_barrier_pack(&wide_info, wide_bytes));

   /* 1. Normal path: K grid helpers end with a trailing weak barrier.
    *    hk_flush_pending_indirect() upgrades that single weak barrier in place
    *    to G15 wide visibility (0x600215fe, 0 extra bytes), then emits 3
    *    overlap-eligible launches (24 + 24 + 28 = 76 bytes). */
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert(f.cs.stats.flushes == 1);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE +
             2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 2. Chunk-switch path (weak_barrier_end == NULL): appends one 4-byte G15
    *    wide visibility flush before the 3 indirect launches. */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   f.cs.current = (uint32_t *)f.stream;
   f.cs.weak_barrier_end = NULL;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE +
             2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 3. Non-overlap middle launch suppresses barrier elision on both adjacent
    *    boundaries (28 + 28 + 28 = 84 bytes after the upgraded wide flush). */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   const bool flags[3] = {true, false, true};
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = flags[i],
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE + 3 * AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 4. Pipeline barrier flushes pending indirect launches first (upgrading
    *    the helper tail to G15 wide visibility for the CDM indirect fetch);
    *    a pure compute-stream SSBO barrier then leaves the final indirect
    *    tail weak (0x60000160) on G15S, while a subsequent non-SSBO barrier
    *    upgrades that final tail in place to the standard strong flush
    *    (0x60001560) when no VA alias is active. */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 2;
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.stats.cmds = 2;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   const size_t expected_len = AGX3_CDM_BARRIER_SIZE +
                               AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
                               AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE;
   assert((uint8_t *)f.cs.current - f.stream == expected_len);
   assert(memcmp(f.stream + expected_len - sizeof(weak_bytes), weak_bytes,
                 sizeof(weak_bytes)) == 0);

   mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert((uint8_t *)f.cs.current - f.stream == expected_len);
   assert(memcmp(f.stream + expected_len - sizeof(weak_bytes), weak_bytes,
                 sizeof(weak_bytes)) == 0);
   assert(f.cs.pending_indirect_arg_flush);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert((uint8_t *)f.cs.current - f.stream == expected_len);
   assert(memcmp(f.stream + expected_len - sizeof(strong_bytes), strong_bytes,
                 sizeof(strong_bytes)) == 0);
   assert(!f.cs.pending_indirect_arg_flush);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

/* Indirect-local launches of an acceleration-structure build wait in the
 * batch without a grid helper: the shader behind the preceding barrier wrote
 * their geometry. No helper may take that barrier away, and on G15 the
 * barrier nearest the launches must have wide visibility when CDM fetches
 * the geometry. */
static void
test_pending_indirect_local_for_chip(enum agx_chip chip, unsigned arch)
{
   const bool g15 = agx_chip_indirect_geometry_flush(chip);
   assert(g15 == (arch == 15));
   assert(hk_agx3_can_batch_indirect_compute(chip));
   assert(hk_g17p_batches_indirect_mode(AGX_CDM_MODE_INDIRECT_LOCAL, true));
   assert(!hk_g17p_batches_indirect_mode(AGX_CDM_MODE_INDIRECT_LOCAL, false));
   assert(hk_g17p_batches_indirect_mode(AGX_CDM_MODE_INDIRECT_GLOBAL, true));
   assert(hk_g17p_batches_indirect_mode(AGX_CDM_MODE_INDIRECT_GLOBAL, false));
   assert(!hk_g17p_batches_indirect_mode(AGX_CDM_MODE_DIRECT, true));

   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   struct agx3_compute_program main_prog, helper_prog;
   struct agx3_g17p_native_compute_program_desc desc = {
      .chip = chip,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   assert(agx3_g17p_native_compute_program_bind(&desc, &main_prog));
   /* The grid helper makes no resource-info query, so it has no
    * thread-invariant spill. The direct launch of legacy G15 firmware has no
    * field for one and would be refused. */
   assert(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                   &desc.launch_sources));
   desc.program_va = UINT64_C(0x100000c0000);
   assert(agx3_g17p_native_compute_program_bind(&desc, &helper_prog));

   /* The ordering record of a launch, the plain strong flush of a dependency
    * (0x60001560), and the flush G15 needs before CDM fetches a geometry
    * (0x600215fe). The other chips have no use for the last here. */
   uint8_t weak[AGX3_CDM_BARRIER_SIZE], plain[AGX3_CDM_BARRIER_SIZE],
      wide[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info weak_info = {.chip = chip};
   assert(agx3_cdm_barrier_pack(&weak_info, weak));
   const struct agx3_cdm_barrier_info plain_info = {.chip = chip, .flags = 0x5};
   assert(agx3_cdm_barrier_pack(&plain_info, plain));
   const struct agx3_cdm_barrier_info wide_info = {
      .chip = chip, .flags = 0x5, .wide_visibility = g15,
   };
   assert(agx3_cdm_barrier_pack(&wide_info, wide));
   assert(memcmp(weak, plain, sizeof(weak)));
   assert((memcmp(plain, wide, sizeof(plain)) != 0) == g15);

   /* A helper alone, with its barrier. */
   uint8_t helper[128];
   struct fixture f;
   fixture_init(&f, chip, arch, 0);
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   assert(hk_g17p_append_indirect_helper(&f.cmd, &f.cs, &helper_prog));
   const size_t helper_B = (uint8_t *)f.cs.current - f.stream;
   assert(helper_B > AGX3_CDM_BARRIER_SIZE && helper_B <= sizeof(helper));
   memcpy(helper, f.stream, helper_B);
   const size_t bare_B = helper_B - AGX3_CDM_BARRIER_SIZE;
   assert(!memcmp(helper + bare_B, weak, sizeof(weak)));
   fixture_fini(&f);

   static const enum agx_cdm_mode L = AGX_CDM_MODE_INDIRECT_LOCAL,
                                  G = AGX_CDM_MODE_INDIRECT_GLOBAL;
   const struct {
      unsigned count;
      enum agx_cdm_mode modes[4];
   } cases[] = {
      {1, {L}},          {3, {L, L, L}},    {2, {L, G}},
      {3, {L, G, G}},    {3, {G, L, G}},    {4, {L, G, L, G}},
      {2, {G, L}},       {3, {G, G, L}},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      /* The producer's launch ends in a weak barrier, or in the plain strong
       * one that a dependency already made of it, which G15 has to widen. */
      for (unsigned strong = 0; strong < 2; ++strong) {
         uint8_t expect[1024];
         struct agx3_compute_dispatch_sink sink = {
            .data = expect, .capacity = sizeof(expect),
         };
         fixture_init(&f, chip, arch, 0);
         f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
         memset(f.stream, 0xa5, 16);
         memcpy(f.stream + 16, strong ? plain : weak, sizeof(weak));
         memcpy(expect, f.stream, 16 + sizeof(weak));
         sink.length = 16 + sizeof(weak);
         f.cs.current = f.stream + sink.length;
         if (strong)
            f.cs.strong_flush_end = f.cs.current;
         else
            f.cs.weak_barrier_end = f.cs.current;

         unsigned helpers = 0;
         for (unsigned i = 0; i < cases[c].count; ++i) {
            const uint8_t *before = f.cs.current;
            if (cases[c].modes[i] == G) {
               assert(hk_g17p_append_indirect_helper(&f.cmd, &f.cs, &helper_prog));
               /* Later helpers take the place of the last one's barrier,
                * and of no other. */
               if (helpers++)
                  sink.length -= sizeof(weak);
               memcpy(expect + sink.length, helper, helper_B);
               sink.length += helper_B;
            }
            hk_g17p_queue_indirect(&f.cs, &main_prog,
                                   UINT64_C(0x100001014c0) + i * 24, true);
            if (cases[c].modes[i] == L)
               assert(f.cs.current == before);
            assert((size_t)((uint8_t *)f.cs.current - f.stream) == sink.length);
            assert(!memcmp(f.stream, expect, sink.length));
         }
         assert(util_dynarray_num_elements(&f.cs.pending_indirect,
                                           struct hk_g17p_pending_indirect) ==
                cases[c].count);

         /* G15 widens the barrier the launches follow, in place. */
         if (g15)
            memcpy(expect + sink.length - sizeof(wide), wide, sizeof(wide));
         for (unsigned i = 0; i < cases[c].count; ++i) {
            const uint64_t geometry_va = UINT64_C(0x100001014c0) + i * 24;
            assert(i + 1 < cases[c].count
                      ? agx3_g17p_native_indirect_compute_launch_append_bare(
                           &main_prog, geometry_va, &sink)
                      : agx3_g17p_native_indirect_compute_launch_append(
                           &main_prog, geometry_va, 0, &sink));
         }
         hk_flush_pending_indirect(&f.cmd, &f.cs);
         assert(!f.cs.pending_indirect.size && !f.cs.indirect_helper_end);
         assert((size_t)((uint8_t *)f.cs.current - f.stream) == sink.length);
         assert(!memcmp(f.stream, expect, sink.length));
         assert(f.cs.weak_barrier_end == f.cs.current);

         /* The next batch may not take the last one's closing barrier. */
         hk_g17p_queue_indirect(&f.cs, &main_prog, UINT64_C(0x10000200000), true);
         assert(hk_g17p_append_indirect_helper(&f.cmd, &f.cs, &helper_prog));
         assert(!memcmp(f.stream, expect, sink.length));
         assert((size_t)((uint8_t *)f.cs.current - f.stream) ==
                sink.length + helper_B);
         util_dynarray_fini(&f.cs.pending_indirect);
         fixture_fini(&f);
      }
   }

   /* The barrier after a pass flushes a batch without helpers too, before it
    * records its own dependency on the launches. */
   fixture_init(&f, chip, arch, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 4;
   f.cmd.in_meta = true;
   f.cmd.state.as_build_recording = true;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   memcpy(f.stream, weak, sizeof(weak));
   f.cs.current = f.stream + sizeof(weak);
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.stats.cmds = 2;
   for (unsigned i = 0; i < 2; ++i)
      hk_g17p_queue_indirect(&f.cs, &main_prog, UINT64_C(0x100001014c0) + i * 24, true);
   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(!f.cs.pending_indirect.size);
   assert(!memcmp(f.stream, g15 ? wide : weak, sizeof(weak)));
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE + AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

static void
test_pending_indirect_local(void)
{
   test_pending_indirect_local_for_chip(AGX_CHIP_G17P, 17);
   test_pending_indirect_local_for_chip(AGX_CHIP_G16G, 16);
   test_pending_indirect_local_for_chip(AGX_CHIP_G15G, 15);
   test_pending_indirect_local_for_chip(AGX_CHIP_G15S, 15);
}

/* The barriers of an acceleration-structure update: behind the pass that
 * writes the launch geometries, and between the launches that use them. */
static const VkMemoryBarrier2 refit_grid_mb = {
   .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
   .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
   .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                   VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
   .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                    VK_ACCESS_2_SHADER_WRITE_BIT |
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
};
static const VkMemoryBarrier2 refit_level_mb = {
   .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
   .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
   .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                    VK_ACCESS_2_SHADER_WRITE_BIT,
};
static const VkDependencyInfo refit_grid_dep = {
   .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   .memoryBarrierCount = 1,
   .pMemoryBarriers = &refit_grid_mb,
};
static const VkDependencyInfo refit_level_dep = {
   .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
   .memoryBarrierCount = 1,
   .pMemoryBarriers = &refit_level_mb,
};

/* Two updates in one command buffer that share scratch memory write their
 * launch geometries to the same addresses, so CDM must not launch the second
 * one with what it fetched for the first. The first indirect-local launch
 * behind the barrier that publishes the geometries takes the strong flush
 * this barrier deferred. The barriers between the levels cover shader accesses
 * only, so the later launches take none, except on G15, which flushes before
 * every fetch of a geometry. */
static void
test_indirect_local_arg_flush_for_chip(enum agx_chip chip, unsigned arch)
{
   const bool g15 = agx_chip_indirect_geometry_flush(chip);
   assert(g15 == (arch == 15));

   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = chip,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));

   uint8_t weak[AGX3_CDM_BARRIER_SIZE], plain[AGX3_CDM_BARRIER_SIZE],
      wide[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info weak_info = {.chip = chip};
   assert(agx3_cdm_barrier_pack(&weak_info, weak));
   const struct agx3_cdm_barrier_info plain_info = {.chip = chip, .flags = 0x5};
   assert(agx3_cdm_barrier_pack(&plain_info, plain));
   const struct agx3_cdm_barrier_info wide_info = {
      .chip = chip, .flags = 0x5, .wide_visibility = g15,
   };
   assert(agx3_cdm_barrier_pack(&wide_info, wide));

   struct fixture f;
   fixture_init(&f, chip, arch, 0);
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 4;
   f.cmd.in_meta = true;
   f.cmd.state.as_build_recording = true;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   unsigned flushes = 0;
   for (unsigned update = 0; update < 2; ++update) {
      /* The pass that writes the geometries ends in a weak barrier, which
       * its pipeline barrier leaves as it is. */
      memcpy(f.cs.current, weak, sizeof(weak));
      f.cs.current = (uint8_t *)f.cs.current + sizeof(weak);
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_CmdPipelineBarrier2(cb, &refit_grid_dep);
      assert(f.cs.pending_ssbo_image_flush && f.cs.pending_indirect_arg_flush);
      assert(f.cs.stats.flushes == flushes);

      /* A grid helper loads its arguments like any other shader. */
      assert(!hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0,
                                                AGX_CDM_MODE_INDIRECT_GLOBAL));

      for (unsigned level = 0; level < 4; ++level) {
         uint8_t *const launch = f.cs.current;
         uint8_t *const before = launch - AGX3_CDM_BARRIER_SIZE;
         assert(!memcmp(before, weak, sizeof(weak)));

         /* As hk_dispatch_g17p_native() records the launch. */
         const bool needs_flush = hk_g17p_indirect_needs_ssbo_flush(
            &f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_LOCAL);
         assert(needs_flush == (g15 || level == 0));
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, needs_flush, false);
         flushes += needs_flush;
         assert(f.cs.stats.flushes == flushes);
         assert(f.cs.current == launch && !f.cs.pending_indirect_arg_flush);
         assert(!memcmp(before, needs_flush ? plain : weak, sizeof(weak)));
         hk_g17p_queue_indirect(&f.cs, &prog,
                                UINT64_C(0x100001014c0) + level * 24, true);
         f.cs.stats.cmds++;

         hk_CmdPipelineBarrier2(cb, &refit_level_dep);
         assert(!f.cs.pending_indirect.size);
         assert((uint8_t *)f.cs.current ==
                launch + AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
         assert(!memcmp(before, g15 ? wide : needs_flush ? plain : weak,
                        sizeof(weak)));
         assert(f.cs.pending_ssbo_image_flush && !f.cs.pending_indirect_arg_flush);
         assert(f.cs.stats.flushes == flushes);
      }
   }
   assert(flushes == (g15 ? 8 : 2));
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

/* A stand-in for a launch without a flush in front of it, and the ordering
 * record it ends in. */
static void
append_direct_launch(struct fixture *f, const uint8_t weak[AGX3_CDM_BARRIER_SIZE])
{
   hk_agx3_prepare_cdm_dispatch_ex(&f->cmd, &f->cs, false, false);
   uint8_t *const launch = f->cs.current;
   memset(launch, 0xa5, 16);
   memcpy(launch + 16, weak, AGX3_CDM_BARRIER_SIZE);
   f->cs.current = launch + 16 + AGX3_CDM_BARRIER_SIZE;
   f->cs.weak_barrier_end = f->cs.current;
   f->cs.stats.cmds++;
}

/* One call that updates several small structures and a large one, twice over the
 * same scratch memory. The pass that sizes the encoder of the small ones,
 * prepare, and the encoder of the large one are the first step. One barrier
 * publishes the geometries that the first two wrote. CDM fetches that of the
 * small ones right behind it, and prepare's only behind later barriers, which
 * publish none. So the strong flush at the first fetch has to come after the
 * whole first step, and the later fetches rely on it. A direct launch in between
 * may not use it up. */
static void
test_mixed_refit_arg_flush_for_chip(enum agx_chip chip, unsigned arch)
{
   const bool g15 = agx_chip_indirect_geometry_flush(chip);
   assert(g15 == (arch == 15));

   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = chip,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));

   uint8_t weak[AGX3_CDM_BARRIER_SIZE], plain[AGX3_CDM_BARRIER_SIZE],
      wide[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info weak_info = {.chip = chip};
   assert(agx3_cdm_barrier_pack(&weak_info, weak));
   const struct agx3_cdm_barrier_info plain_info = {.chip = chip, .flags = 0x5};
   assert(agx3_cdm_barrier_pack(&plain_info, plain));
   const struct agx3_cdm_barrier_info wide_info = {
      .chip = chip, .flags = 0x5, .wide_visibility = g15,
   };
   assert(agx3_cdm_barrier_pack(&wide_info, wide));

   for (unsigned direct = 0; direct < 2; ++direct) {
      struct fixture f;
      fixture_init(&f, chip, arch, 0);
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.dev.dev.params.num_clusters_total = 4;
      f.cmd.in_meta = true;
      f.cmd.state.as_build_recording = true;
      f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      unsigned flushes = 0;
      for (unsigned call = 0; call < 2; ++call) {
         for (unsigned pass = 0; pass < 3; ++pass)
            append_direct_launch(&f, weak);
         assert(!f.cs.pending_indirect_arg_flush);
         hk_CmdPipelineBarrier2(cb, &refit_grid_dep);
         assert(f.cs.pending_indirect_arg_flush);

         /* The leaf jobs of an update that is not direct, say. */
         if (direct)
            append_direct_launch(&f, weak);
         assert(f.cs.pending_indirect_arg_flush && f.cs.stats.flushes == flushes);

         /* The encoder of the small updates, then propagation and two levels
          * of the large one. */
         for (unsigned fetch = 0; fetch < 4; ++fetch) {
            const uint64_t geometry_va = fetch == 0
               ? UINT64_C(0x10000200000) + call * 0x1000 /* command buffer memory */
               : UINT64_C(0x100001014c0) + fetch * 24;   /* scratch, both times */
            uint8_t *const launch = f.cs.current;
            uint8_t *const before = launch - AGX3_CDM_BARRIER_SIZE;
            assert(!memcmp(before, weak, sizeof(weak)));

            const bool needs_flush = hk_g17p_indirect_needs_ssbo_flush(
               &f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_LOCAL);
            assert(needs_flush == (g15 || fetch == 0));
            hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, needs_flush, false);
            flushes += needs_flush;
            assert(f.cs.stats.flushes == flushes);
            assert(f.cs.current == launch && !f.cs.pending_indirect_arg_flush);
            hk_g17p_queue_indirect(&f.cs, &prog, geometry_va, true);
            f.cs.stats.cmds++;

            hk_CmdPipelineBarrier2(cb, &refit_level_dep);
            assert(!f.cs.pending_indirect.size);
            assert((uint8_t *)f.cs.current ==
                   launch + AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
            assert(!memcmp(before, g15 ? wide : needs_flush ? plain : weak,
                           sizeof(weak)));
            assert(!f.cs.pending_indirect_arg_flush);
            assert(f.cs.stats.flushes == flushes);
         }
      }
      assert(flushes == (g15 ? 8 : 2));
      util_dynarray_fini(&f.cs.pending_indirect);
      fixture_fini(&f);
   }
}

static void
test_mixed_refit_arg_flush(void)
{
   test_mixed_refit_arg_flush_for_chip(AGX_CHIP_G17P, 17);
   test_mixed_refit_arg_flush_for_chip(AGX_CHIP_G16G, 16);
   test_mixed_refit_arg_flush_for_chip(AGX_CHIP_G15G, 15);
   test_mixed_refit_arg_flush_for_chip(AGX_CHIP_G15S, 15);
}

static void
test_indirect_local_arg_flush(void)
{
   test_indirect_local_arg_flush_for_chip(AGX_CHIP_G17P, 17);
   test_indirect_local_arg_flush_for_chip(AGX_CHIP_G16G, 16);
   test_indirect_local_arg_flush_for_chip(AGX_CHIP_G15G, 15);
   test_indirect_local_arg_flush_for_chip(AGX_CHIP_G15S, 15);

   /* hk_dispatch_m5_native() decides for itself. CDM reads the arguments
    * coherently on single-die M5, so the launch leaves the flush to the end of
    * the stream; G17D flushes at the barrier. */
   static const struct {
      enum agx_chip chip;
      unsigned clusters;
   } m5[] = {
      {AGX_CHIP_G17G, 1}, {AGX_CHIP_G17S, 2}, {AGX_CHIP_G17C, 4},
      {AGX_CHIP_G17D, 8},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(m5); ++i) {
      assert(!agx_chip_native_agx3(m5[i].chip));
      const bool weak = agx_chip_cdm_indirect_arg_weak(m5[i].chip);
      assert(weak == (m5[i].chip != AGX_CHIP_G17D));

      struct fixture f;
      fixture_init(&f, m5[i].chip, 17, 0);
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.dev.dev.params.num_clusters_total = m5[i].clusters;
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &refit_grid_dep);
      assert(f.cs.pending_indirect_arg_flush == weak);
      assert(f.cs.stats.flushes == (weak ? 0 : 1));
      hk_agx3_prepare_cdm_dispatch_ex(
         &f.cmd, &f.cs, f.cs.pending_indirect_arg_flush && !weak, false);
      assert(f.cs.pending_indirect_arg_flush == weak);
      assert(f.cs.stats.flushes == (weak ? 0 : 1));
      fixture_fini(&f);
   }
}

/* G18G in-pass barriers use hk_classify_pass_barrier() to keep non-splitting
 * attachment/execution barriers inside the active render pass (splitting only
 * on real split reasons), and outside-pass barriers update render-pack head
 * and tail edges so cross-CB render packing tracks framebuffer-local barriers
 * while refusing non-local ones. */
static void
test_g18g_inpass_and_render_pack_barriers(void)
{
   struct fixture f;
   uint8_t gfx_buf[0x1000];
   struct hk_cs gfx_cs;

   /* 1-2. In-pass barriers on G18G and AGX2 (G13G/G14G):
    *      COLOR_ATTACHMENT_OUTPUT -> COLOR_ATTACHMENT_OUTPUT (BY_REGION) stays
    *      in the active render pass without splitting, while a non-local
    *      sampled read splits the render pass and records pass_req. */
   const VkMemoryBarrier2 local_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo local_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &local_mb,
   };
   const VkMemoryBarrier2 split_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   const VkDependencyInfo split_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &split_mb,
   };
   const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned rev;
   } inpass_chips[] = {
      {AGX_CHIP_G18G, 18, 0},
      {AGX_CHIP_G13G, 13, 0},
      {AGX_CHIP_G14G, 14, 0},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(inpass_chips); ++ci) {
      uint8_t upload_buf[0x1000];
      fixture_init(&f, inpass_chips[ci].chip, inpass_chips[ci].gen,
                   inpass_chips[ci].rev);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      f.cmd.uploader.main.map = upload_buf;
      f.cmd.uploader.main.base = UINT64_C(0x100000);
      f.cmd.uploader.main.capacity = sizeof(upload_buf);
      f.cmd.current_cs.cs = NULL;
      memset(&gfx_cs, 0, sizeof(gfx_cs));
      memset(gfx_buf, 0, sizeof(gfx_buf));
      gfx_cs.cmd = &f.cmd;
      gfx_cs.type = HK_CS_VDM;
      gfx_cs.start = gfx_buf;
      gfx_cs.current = gfx_buf;
      gfx_cs.end = gfx_buf + sizeof(gfx_buf);
      gfx_cs.stats.cmds = 1;
      gfx_cs.sync.seq = 1;
      gfx_cs.sync.kind = HK_SYNC_GFX;
      list_addtail(&gfx_cs.node, &f.cmd.control_streams);
      f.cmd.current_cs.gfx = &gfx_cs;
      f.cmd.sync.in_pass = true;
      f.cmd.sync.pass_start_seq = 0;
      f.cmd.sync.next_seq = 2;
      f.cmd.sync.last[HK_SYNC_VDM][util_logbase2(HK_SYNC_GFX)] = &gfx_cs;

      const uint32_t epoch_before = f.cmd.sync.epoch;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &local_dep);
      assert(f.cmd.current_cs.gfx == &gfx_cs);
      assert(f.cmd.state.barrier_stats.kept == 1);
      assert(f.cmd.state.barrier_stats.splits == 0);
      assert(!f.cmd.state.gfx.render.kept_local_read_barrier);
      assert(f.cmd.sync.epoch == epoch_before + 1);

      struct hk_image att_img = {0};
      att_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      struct hk_image_view att_view = {0};
      att_view.vk.image = &att_img.vk;
      f.cmd.state.gfx.render.color_att_count = 1;
      f.cmd.state.gfx.render.color_att[0].iview = &att_view;
      f.cmd.state.gfx.render.color_att[0].layout =
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      f.cmd.state.gfx.render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &split_dep);
      assert(f.cmd.current_cs.gfx == NULL);
      assert(f.cmd.state.barrier_stats.splits == 1);
      assert(f.cmd.sync.pass_req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
             &gfx_cs);
      list_del(&gfx_cs.node);
      fixture_fini(&f);
   }

   /* 3. Outside-pass render-pack edge barriers on non-AGX3BC pass-merge chips
    *    (G18G and AGX2 G13G/G14G): framebuffer-local barrier keeps
    *    head_open/tail_open and advances epochs; non-local barrier closes
    *    tail_open and marks head_dep as END. */
   const struct {
      enum agx_chip chip;
      unsigned arch;
   } edge_chips[] = {
      {AGX_CHIP_G18G, 18},
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G14G, 14},
   };
   const VkBufferMemoryBarrier2 xfer_bb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .srcQueueFamilyIndex = 0,
      .dstQueueFamilyIndex = 1,
   };
   const VkDependencyInfo xfer_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &xfer_bb,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(edge_chips); ++i) {
      fixture_init(&f, edge_chips[i].chip, edge_chips[i].arch, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      f.cmd.current_cs.cs = NULL;
      f.cmd.render_pack.head_open = true;
      f.cmd.render_pack.head_epoch = f.cmd.sync.epoch;
      f.cmd.render_pack.tail_open = true;
      f.cmd.render_pack.tail_epoch = f.cmd.sync.epoch;

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &local_dep);
      assert(f.cmd.render_pack.head_open);
      assert(f.cmd.render_pack.tail_open);
      assert(f.cmd.render_pack.head_dep == HK_M5_MERGE_DEP_LOCAL);
      assert(f.cmd.render_pack.tail_dep == HK_M5_MERGE_DEP_LOCAL);
      assert(f.cmd.render_pack.head_epoch == f.cmd.sync.epoch);
      assert(f.cmd.render_pack.tail_epoch == f.cmd.sync.epoch);

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &split_dep);
      assert(f.cmd.render_pack.head_open);
      assert(f.cmd.render_pack.tail_open);
      assert(f.cmd.render_pack.head_dep == HK_M5_MERGE_DEP_ORDERED);
      assert(f.cmd.render_pack.tail_dep == HK_M5_MERGE_DEP_ORDERED);
      assert(f.cmd.render_pack.head_epoch == f.cmd.sync.epoch);
      assert(f.cmd.render_pack.tail_epoch == f.cmd.sync.epoch);

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &xfer_dep);
      assert(!f.cmd.render_pack.tail_open);
      assert(f.cmd.render_pack.tail_dep == HK_M5_MERGE_DEP_END);
      assert(f.cmd.render_pack.head_dep == HK_M5_MERGE_DEP_END);
      fixture_fini(&f);
   }
}

static void
test_agx3_defer_xfer_visibility_flush(void)
{
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   VkImageMemoryBarrier2 undef_to_dst = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_to_dst,
   };

   VkImageMemoryBarrier2 xfer_to_shader = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo xfer_shader_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_to_shader,
   };

   VkImageMemoryBarrier2 xfer_to_xfer_raw = xfer_to_shader;
   xfer_to_xfer_raw.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   xfer_to_xfer_raw.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   xfer_to_xfer_raw.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   const VkDependencyInfo xfer_raw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_to_xfer_raw,
   };

   const struct {
      enum agx_chip chip;
      unsigned arch;
   } chips[] = {
      { AGX_CHIP_G17P, 16 },
      { AGX_CHIP_G17S, 17 },
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].arch, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* 1. 32 batched CopyBufferToImage uploads with per-texture UNDEFINED->DST
       *    and DST->SHADER_READ barriers coalesce to 0 mid-stream flushes and
       *    1 single flush at stream close (with 1 alias patch site). */
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.cs.pending_xfer_visibility_flush = false;
      f.cs.has_unflushed_xfer_write = false;

      for (unsigned i = 0; i < 32; ++i) {
         hk_CmdPipelineBarrier2(cb, &undef_dep);
         f.cmd.state.xfer_upload_recording = true;
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         f.cs.current = f.stream + 64 + i * 16;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.app_dispatch_end = f.cs.current;
         f.cs.stats.cmds++;
         f.cmd.state.xfer_upload_recording = false;

         hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_xfer_visibility_flush);
         assert(f.cs.has_unflushed_xfer_write);
         assert(f.cs.app_dispatch_end == f.cs.current);
      }

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);
      assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);

      /* 2. Next non-upload app compute dispatch (even with needs_flush=false)
       *    materializes the deferred transfer flush immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      f.cmd.state.xfer_upload_recording = false;
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.weak_barrier_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);

      /* 3. Non-upload transfer (e.g. CopyImage/CopyImageToBuffer) flushes. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_xfer_visibility_flush);

      /* 4. TRANSFER -> TRANSFER RAW barrier flushes immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_raw_dep);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);

      /* 5. Active VA aliasing (alias_live > 0) still coalesces across uploads
       *    and materializes one memory-scoped flush at stream close. */
      p_atomic_set(&f.dev.alias_live, 1);
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      for (unsigned i = 0; i < 8; ++i) {
         f.cmd.state.xfer_upload_recording = true;
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         f.cs.current = f.stream + 64 + i * 16;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         f.cmd.state.xfer_upload_recording = false;
         hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_xfer_visibility_flush);
      }
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      p_atomic_set(&f.dev.alias_live, 0);

      /* 6. HK_PERF_FULLCDMBARRIER stays conservative and flushes immediately. */
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_xfer_visibility_flush);
      f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;

      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 7. G15S defers transfer visibility barriers like other single-die AGX3
    *    chips and materializes the wide-visibility flush (0x600215fe) before
    *    the first non-upload consumer. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G15S, 15, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      fixture_fini(&f);
   }

   /* 8. G17G (M5) sets has_unflushed_xfer_write through the common transfer
    *    stream-acquisition path (hk_cmd_buffer_get_cs) even without chip-specific
    *    hk_sync_note_xfer_write(), so batched upload barriers defer cleanly. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G17G, 17, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      f.cs.has_unflushed_xfer_write = false;

      f.cmd.sync.xfer_depth = 1;
      f.cmd.state.xfer_upload_recording = true;
      struct hk_cs *cs = hk_cmd_buffer_get_cs(&f.cmd, true);
      assert(cs == &f.cs);
      assert(f.cs.has_unflushed_xfer_write);
      hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
      f.cs.current = f.stream + 80;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.app_dispatch_end = f.cs.current;
      f.cs.stats.cmds++;
      f.cmd.state.xfer_upload_recording = false;
      f.cmd.sync.xfer_depth = 0;

      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);

      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

/* Two uploads to one image are ordered by a chain of two barriers even when no
 * draw runs between them: TRANSFER -> FRAGMENT, then FRAGMENT -> TRANSFER. The
 * first barrier is deferred so that independent uploads can overlap; the second
 * must stop the next upload from dropping the ordering record. */
static void
test_agx3_xfer_chain_orders_uploads(void)
{
   struct hk_image img = {0};
   img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img.vk.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   const VkImageMemoryBarrier2 to_shader = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&img),
   };
   VkImageMemoryBarrier2 to_xfer = to_shader;
   to_xfer.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   to_xfer.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   to_xfer.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   to_xfer.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   to_xfer.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   to_xfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   const VkMemoryBarrier2 to_xfer_exec = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   const VkDependencyInfo first = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_shader,
   };
   const VkDependencyInfo second[] = {
      {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &to_xfer,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &to_xfer_exec,
      },
   };

   /* What may follow the first link before a compute dispatch that only reads
    * buffers. The dispatch must not start before the strong flush that the
    * first link deferred. */
   const VkMemoryBarrier2 frag_to_all = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   const VkMemoryBarrier2 frag_to_copy_desc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT,
   };
   const VkMemoryBarrier2 frag_to_desc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT,
   };
   const VkMemoryBarrier2 ssbo_to_ssbo = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const struct {
      const char *name;
      const VkMemoryBarrier2 *links[2];
      bool upload_between;
   } readers[] = {
      {"FRAGMENT -> ALL_COMMANDS memory read", {&frag_to_all}},
      {"FRAGMENT -> COPY and COMPUTE descriptor read", {&frag_to_copy_desc}},
      {"FRAGMENT -> COPY, FRAGMENT -> COMPUTE descriptor read",
       {&to_xfer_exec, &frag_to_desc}},
      {"FRAGMENT -> COPY, upload, FRAGMENT -> COMPUTE descriptor read",
       {&to_xfer_exec, &frag_to_desc}, true},
      {"FRAGMENT -> COPY, COMPUTE -> COMPUTE storage read",
       {&to_xfer_exec, &ssbo_to_ssbo}},
   };
   /* A transfer read by storage buffer loads alone: may stay weak. */
   const VkMemoryBarrier2 copy_to_ssbo = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo copy_to_ssbo_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &copy_to_ssbo,
   };
   unsigned failures = 0;

   const struct {
      enum agx_chip chip;
      unsigned gen;
   } chips[] = {
      {AGX_CHIP_G15S, 15}, {AGX_CHIP_G16G, 16}, {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17}, {AGX_CHIP_G17S, 17},
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      for (unsigned i = 0; i < ARRAY_SIZE(second); ++i) {
         /* 1. Raw uploads keep the weak ordering record, with no overlap. */
         agx3_reset_cs_with_weak_barrier(&f);
         f.cs.overlap_precomp_end = f.cs.current;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         hk_CmdPipelineBarrier2(cb, &first);
         assert(f.cs.pending_xfer_visibility_flush);
         assert(f.cs.app_dispatch_end == f.cs.current);
         assert(f.cs.overlap_precomp_end == f.cs.current);

         hk_CmdPipelineBarrier2(cb, &second[i]);
         assert(f.cs.app_dispatch_end == NULL);
         assert(f.cs.overlap_precomp_end == NULL);
         assert(f.cs.weak_barrier_end == f.cs.current);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_xfer_visibility_flush);
         assert(f.cs.pending_xfer_requires_global_store);

         f.cmd.state.xfer_upload_recording = true;
         f.cmd.state.xfer_global_store_recording = true;
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         f.cmd.state.xfer_global_store_recording = false;
         assert(f.cs.stats.flushes == 0);

         /* An upload through the image hardware needs the strong flush. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
         f.cmd.state.xfer_upload_recording = false;
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_xfer_visibility_flush);

         /* 2. After an image write the chain flushes at the barrier. */
         agx3_reset_cs_with_weak_barrier(&f);
         f.cs.overlap_precomp_end = f.cs.current;
         f.cmd.state.cs.cdm_stream_has_images = true;
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         hk_CmdPipelineBarrier2(cb, &first);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_xfer_visibility_flush);
         hk_CmdPipelineBarrier2(cb, &second[i]);
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.overlap_precomp_end == NULL);
         assert(!f.cs.pending_xfer_visibility_flush);

         /* 3. With no first link there is no chain: independent uploads still
          *    overlap. */
         agx3_reset_cs_with_weak_barrier(&f);
         f.cs.overlap_precomp_end = f.cs.current;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         hk_CmdPipelineBarrier2(cb, &second[i]);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.overlap_precomp_end == f.cs.current);
         assert(!f.cs.pending_xfer_visibility_flush);
      }

      /* 4. A compute dispatch behind the chain gets the first link's flush,
       *    whatever extended the chain to it. */
      for (unsigned i = 0; i < ARRAY_SIZE(readers); ++i) {
         agx3_reset_cs_with_weak_barrier(&f);
         f.cs.overlap_precomp_end = f.cs.current;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         hk_CmdPipelineBarrier2(cb, &first);
         for (unsigned l = 0; l < ARRAY_SIZE(readers[i].links); ++l) {
            if (!readers[i].links[l])
               continue;
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = readers[i].links[l],
            };
            hk_CmdPipelineBarrier2(cb, &dep);
            if (l == 0 && readers[i].upload_between) {
               f.cmd.state.xfer_upload_recording = true;
               f.cmd.state.xfer_global_store_recording = true;
               hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
               hk_sync_note_xfer_write(&f.cmd, &f.cs);
               f.cmd.state.xfer_global_store_recording = false;
               f.cmd.state.xfer_upload_recording = false;
               assert(f.cs.stats.flushes == 0);
            }
         }
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         if (f.cs.stats.flushes != 1 || f.cs.pending_xfer_visibility_flush) {
            fprintf(stderr, "chip %u, %s: %u flushes before the dispatch\n",
                    chips[ci].chip, readers[i].name,
                    (unsigned)f.cs.stats.flushes);
            failures++;
         }

         /* The flush ends the chain. A later transfer that only storage
          * buffer loads read stays weak again. */
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.flushes = 0;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         hk_CmdPipelineBarrier2(cb, &copy_to_ssbo_dep);
         assert(f.cs.pending_xfer_requires_global_store);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         if (f.cs.stats.flushes != 0) {
            fprintf(stderr, "chip %u, after %s: the chain did not end\n",
                    chips[ci].chip, readers[i].name);
            failures++;
         }
      }

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }
   assert(failures == 0);
}

static void
agx3_xfer_fixture_init(struct fixture *f, enum agx_chip chip, unsigned gen,
                       unsigned dies)
{
   fixture_init(f, chip, gen, 0);
   list_inithead(&f->cmd.control_streams);
   list_addtail(&f->cs.node, &f->cmd.control_streams);
   f->cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->dev.dev.params.num_clusters_total = 2 * dies;
   f->dev.dev.params.num_dies = dies;
}

/* One launch, with the weak ordering record in its tail. */
static void
agx3_launch(struct fixture *f)
{
   f->cs.current = (uint8_t *)f->cs.current + 32;
   assert((uint8_t *)f->cs.current < f->stream + sizeof(f->stream));
   f->cs.weak_barrier_end = f->cs.current;
   f->cs.app_dispatch_end = f->cs.current;
}

static void
agx3_upload(struct fixture *f, bool image_writes)
{
   f->cmd.state.xfer_upload_recording = true;
   f->cmd.state.xfer_global_store_recording = !image_writes;
   hk_agx3_prepare_cdm_dispatch_ex(&f->cmd, &f->cs, true, image_writes);
   f->cmd.state.xfer_global_store_recording = false;
   f->cmd.state.xfer_upload_recording = false;
   agx3_launch(f);
   f->cs.overlap_precomp_end = f->cs.current;
   hk_sync_note_xfer_write(&f->cmd, &f->cs);
}

static void
agx3_barrier(struct fixture *f, VkPipelineStageFlags2 src,
             VkAccessFlags2 src_access, VkPipelineStageFlags2 dst,
             VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &dep);
}

/* One call with up to two barriers of no source access, as memory or as buffer
 * barriers. */
struct agx3_link {
   VkPipelineStageFlags2 src, dst;
   VkAccessFlags2 access;
};

static void
agx3_links(struct fixture *f, const struct agx3_link links[2], bool buffers)
{
   VkMemoryBarrier2 memory[2];
   VkBufferMemoryBarrier2 buffer[2];
   uint32_t count = 0;
   for (; count < 2 && links[count].dst; ++count) {
      memory[count] = (VkMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = links[count].src,
         .dstStageMask = links[count].dst,
         .dstAccessMask = links[count].access,
      };
      buffer[count] = (VkBufferMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = links[count].src,
         .dstStageMask = links[count].dst,
         .dstAccessMask = links[count].access,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .size = VK_WHOLE_SIZE,
      };
   }
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = buffers ? 0 : count,
      .pMemoryBarriers = memory,
      .bufferMemoryBarrierCount = buffers ? count : 0,
      .pBufferMemoryBarriers = buffer,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &dep);
}

/* Which barriers end a dependency chain from an upload to a later one, and what
 * each chain costs. Uploads through the image hardware need the strong flush
 * between them; raw uploads, and dispatches that only load what a barrier made
 * visible to storage buffer loads, keep the weak ordering record. */
static void
test_agx3_xfer_chain_links(void)
{
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 frag = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 vert = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
   const VkPipelineStageFlags2 index = VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
   const VkPipelineStageFlags2 vs = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
   const VkPipelineStageFlags2 indirect = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const VkPipelineStageFlags2 gfx = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkAccessFlags2 write = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const VkAccessFlags2 ssbo = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   const VkAccessFlags2 desc = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;

   const struct {
      enum agx_chip chip;
      unsigned gen;
   } chips[] = {
      {AGX_CHIP_G15S, 15}, {AGX_CHIP_G16G, 16}, {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17}, {AGX_CHIP_G17S, 17},
   };
   /* The stages the first link reaches, the stages the last one starts from,
    * and whether Vulkan (with graphics split in front of its first shader and
    * of the fragment shader) joins them. */
   const struct {
      const char *name;
      VkPipelineStageFlags2 first_dst, last_src;
      bool chain;
   } links[] = {
      {"FRAGMENT, FRAGMENT", frag, frag, true},
      {"FRAGMENT, COMPUTE", frag, comp, false},
      {"FRAGMENT, FRAGMENT|COMPUTE", frag, frag | comp, true},
      {"FRAGMENT, ALL_COMMANDS", frag, all, true},
      {"FRAGMENT, COPY", frag, copy, false},
      {"COMPUTE, FRAGMENT", comp, frag, false},
      {"COMPUTE, VERTEX_INPUT", comp, vert, false},
      {"COMPUTE, COMPUTE", comp, comp, true},
      {"COMPUTE, FRAGMENT|COMPUTE", comp, frag | comp, true},
      {"COMPUTE, ALL_COMMANDS", comp, all, true},
      {"COMPUTE, COPY", comp, copy, false},
      {"FRAGMENT|COMPUTE, FRAGMENT", frag | comp, frag, true},
      {"FRAGMENT|COMPUTE, COMPUTE", frag | comp, comp, true},
      {"FRAGMENT|COMPUTE, FRAGMENT|COMPUTE", frag | comp, frag | comp, true},
      {"FRAGMENT|COMPUTE, ALL_COMMANDS", frag | comp, all, true},
      /* Stages before the fragment shader do not wait for what it waits for. */
      {"FRAGMENT, DRAW_INDIRECT", frag, indirect, false},
      {"FRAGMENT, VERTEX_INPUT", frag, vert, false},
      {"FRAGMENT, INDEX_INPUT", frag, index, false},
      {"FRAGMENT, VERTEX_ATTRIBUTE_INPUT", frag,
       VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT, false},
      {"FRAGMENT, VERTEX_SHADER", frag, vs, false},
      {"FRAGMENT, TESSELLATION_CONTROL", frag,
       VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT, false},
      {"FRAGMENT, TESSELLATION_EVALUATION", frag,
       VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT, false},
      {"FRAGMENT, GEOMETRY_SHADER", frag,
       VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT, false},
      {"FRAGMENT, TASK_SHADER", frag, VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT,
       false},
      {"FRAGMENT, MESH_SHADER", frag, VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
       false},
      {"FRAGMENT, PRE_RASTERIZATION", frag,
       VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT, false},
      {"FRAGMENT, DRAW_INDIRECT|VERTEX_INPUT|VERTEX_SHADER", frag,
       indirect | vert | vs, false},
      {"FRAGMENT, TOP_OF_PIPE", frag, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
       false},
      {"COLOR_ATTACHMENT_OUTPUT, VERTEX_INPUT",
       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, vert, false},
      {"FRAGMENT|COMPUTE, VERTEX_INPUT", frag | comp, vert, false},
      /* The fragment shader and later stages do, and so do masks that hold
       * one of them. */
      {"FRAGMENT, EARLY_FRAGMENT_TESTS", frag,
       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, true},
      {"FRAGMENT, LATE_FRAGMENT_TESTS", frag,
       VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, true},
      {"FRAGMENT, COLOR_ATTACHMENT_OUTPUT", frag,
       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, true},
      {"FRAGMENT, VERTEX_INPUT|FRAGMENT", frag, vert | frag, true},
      {"FRAGMENT, ALL_GRAPHICS", frag, gfx, true},
      {"FRAGMENT, BOTTOM_OF_PIPE", frag, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
       true},
      /* Draw indirect and vertex input do not wait for what the shaders wait
       * for: textures for all shaders, then an index or indirect buffer that
       * turns into a copy target. */
      {"VERTEX_SHADER, VERTEX_INPUT", vs, vert, false},
      {"VERTEX_SHADER|FRAGMENT, VERTEX_INPUT", vs | frag, vert, false},
      {"VERTEX_SHADER|FRAGMENT, INDEX_INPUT", vs | frag, index, false},
      {"VERTEX_SHADER|FRAGMENT, VERTEX_ATTRIBUTE_INPUT", vs | frag,
       VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT, false},
      {"VERTEX_SHADER|FRAGMENT, DRAW_INDIRECT", vs | frag, indirect, false},
      {"VERTEX_SHADER|FRAGMENT|COMPUTE, INDEX_INPUT", vs | frag | comp, index,
       false},
      {"VERTEX_SHADER|FRAGMENT|COMPUTE, DRAW_INDIRECT", vs | frag | comp,
       indirect, false},
      {"PRE_RASTERIZATION, DRAW_INDIRECT|VERTEX_INPUT",
       VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT, indirect | vert,
       false},
      {"SHADING_RATE_ATTACHMENT, VERTEX_SHADER",
       VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, vs, false},
      /* What a stage waits for, it and the later ones continue. */
      {"VERTEX_INPUT, VERTEX_INPUT", vert, vert, true},
      {"VERTEX_INPUT, VERTEX_SHADER", vert, vs, true},
      {"VERTEX_INPUT, FRAGMENT", vert, frag, true},
      {"INDEX_INPUT, INDEX_INPUT", index, index, true},
      {"INDEX_INPUT, PRE_RASTERIZATION", index,
       VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT, true},
      {"VERTEX_SHADER, VERTEX_SHADER", vs, vs, true},
      {"VERTEX_SHADER, FRAGMENT", vs, frag, true},
      {"VERTEX_SHADER|FRAGMENT, VERTEX_SHADER", vs | frag, vs, true},
      {"VERTEX_SHADER|FRAGMENT, VERTEX_INPUT|VERTEX_SHADER", vs | frag,
       vert | vs, true},
      {"VERTEX_SHADER|FRAGMENT, ALL_GRAPHICS", vs | frag, gfx, true},
      {"VERTEX_INPUT|FRAGMENT, INDEX_INPUT", vert | frag, index, true},
      {"ALL_GRAPHICS, VERTEX_INPUT", gfx, vert, true},
      {"ALL_GRAPHICS, FRAGMENT", gfx, frag, true},
      /* Draw indirect comes before the compute shader of a dispatch, and is
       * part of ALL_GRAPHICS. The other graphics stages are not. */
      {"DRAW_INDIRECT, DRAW_INDIRECT", indirect, indirect, true},
      {"DRAW_INDIRECT, COMPUTE", indirect, comp, true},
      {"ALL_GRAPHICS, COMPUTE", gfx, comp, true},
      {"COMPUTE, DRAW_INDIRECT", comp, indirect, false},
      {"COMPUTE, ALL_GRAPHICS", comp, gfx, false},
      {"VERTEX_INPUT, COMPUTE", vert, comp, false},
      {"VERTEX_SHADER|FRAGMENT, COMPUTE", vs | frag, comp, false},
   };
   /* The barrier in front of each upload of a loop. The last one orders
    * everything and names no access. */
   const struct agx3_link loops[] = {
      {vert, copy, write}, {comp, copy, write}, {vert | comp, copy, write},
      {all, copy, write},  {copy, copy, write}, {all, all, 0},
   };
   /* A raw upload that storage loads in first_dst read, ALL_COMMANDS ->
    * ALL_COMMANDS with no access if through_all is set, and a last call. A
    * dispatch that only loads from buffers takes the flush if one barrier of
    * the last call both continues the chain and lets compute work read
    * descriptor buffers or anything. */
   const struct {
      const char *name;
      VkPipelineStageFlags2 first_dst;
      bool through_all;
      struct agx3_link last[2];
      bool flush;
   } fetches[] = {
      {"COMPUTE, ALL_COMMANDS, FRAGMENT -> COMPUTE descriptor read", comp, true,
       {{frag, comp, desc}}, true},
      {"COMPUTE, ALL_COMMANDS, VERTEX_INPUT -> COMPUTE descriptor read", comp,
       true, {{vert, comp, desc}}, true},
      {"COMPUTE, ALL_COMMANDS, FRAGMENT -> COMPUTE storage read", comp, true,
       {{frag, comp, ssbo}}, false},
      {"FRAGMENT, FRAGMENT -> COMPUTE descriptor read", frag, false,
       {{frag, comp, desc}}, true},
      {"FRAGMENT, FRAGMENT -> COMPUTE memory read", frag, false,
       {{frag, comp, VK_ACCESS_2_MEMORY_READ_BIT}}, true},
      {"VERTEX_SHADER, VERTEX_SHADER -> COMPUTE descriptor read", vs, false,
       {{vs, comp, desc}}, true},
      {"FRAGMENT|COMPUTE, FRAGMENT -> COMPUTE storage read", frag | comp, false,
       {{frag, comp, ssbo}}, false},
      {"COMPUTE, FRAGMENT -> COMPUTE descriptor read", comp, false,
       {{frag, comp, desc}}, false},
      {"FRAGMENT|COMPUTE, VERTEX_SHADER -> COMPUTE descriptor read",
       frag | comp, false, {{vs, comp, desc}}, false},
      {"VERTEX_SHADER|COMPUTE, VERTEX_INPUT -> COMPUTE descriptor read",
       vs | comp, false, {{vert, comp, desc}}, false},
      {"VERTEX_INPUT|COMPUTE, VERTEX_SHADER -> COMPUTE descriptor read",
       vert | comp, false, {{vs, comp, desc}}, true},
      /* ALL_GRAPHICS waits for the chain, but no dispatch reads there. */
      {"FRAGMENT|COMPUTE, FRAGMENT -> ALL_GRAPHICS memory read", frag | comp,
       false, {{frag, gfx, VK_ACCESS_2_MEMORY_READ_BIT}}, false},
      /* The two barriers of a call do not add up. */
      {"FRAGMENT|COMPUTE, storage read next to NONE -> COMPUTE descriptor read",
       frag | comp, false,
       {{frag, comp, ssbo}, {VK_PIPELINE_STAGE_2_NONE, comp, desc}}, false},
      {"FRAGMENT|COMPUTE, storage read next to VERTEX_INPUT -> COMPUTE "
       "descriptor read", frag | comp, false,
       {{frag, comp, ssbo}, {vert, comp, desc}}, false},
      {"FRAGMENT|COMPUTE, storage read next to FRAGMENT -> FRAGMENT descriptor "
       "read", frag | comp, false,
       {{frag, comp, ssbo}, {frag, frag, desc}}, false},
      {"FRAGMENT|COMPUTE, storage read next to FRAGMENT -> COMPUTE descriptor "
       "read", frag | comp, false,
       {{frag, comp, ssbo}, {frag, comp, desc}}, true},
   };
   unsigned failures = 0;

#define CHECK_FLUSHES(want, ...)                                               \
   do {                                                                        \
      if (f.cs.stats.flushes != (want)) {                                      \
         fprintf(stderr, "chip %u, ", f.dev.dev.chip);                         \
         fprintf(stderr, __VA_ARGS__);                                         \
         fprintf(stderr, ": %u flushes, not %u\n",                             \
                 (unsigned)f.cs.stats.flushes, (unsigned)(want));              \
         failures++;                                                           \
      }                                                                        \
   } while (0)

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      agx3_xfer_fixture_init(&f, chips[ci].chip, chips[ci].gen, 1);
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      struct hk_image img = {0};
      img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img.vk.usage =
         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      VkImageMemoryBarrier2 to_shader = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = copy,
         .srcAccessMask = write,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img),
      };
      const VkDependencyInfo to_shader_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &to_shader,
      };
#define RESET()                                                                \
   do {                                                                        \
      agx3_reset_cs_with_weak_barrier(&f);                                     \
      f.cs.overlap_precomp_end = NULL;                                         \
      f.cmd.state.cs.cdm_stream_has_images = false;                            \
   } while (0)

      /* 1. An upload, a barrier to its readers, a barrier back, an upload. */
      for (unsigned i = 0; i < ARRAY_SIZE(links); ++i) {
         to_shader.dstStageMask = links[i].first_dst;
         /* Last links that start in this stream always keep the order. */
         const bool ordered =
            links[i].chain || (links[i].last_src & (comp | copy | indirect));

         for (unsigned mode = 0; mode < 4; ++mode) {
            const bool first_image = mode & 1, last_image = mode & 2;
            RESET();
            agx3_upload(&f, first_image);
            hk_CmdPipelineBarrier2(cb, &to_shader_dep);
            assert(f.cs.stats.flushes == 0);
            assert(f.cs.pending_xfer_visibility_flush);
            assert(f.cs.overlap_precomp_end == f.cs.current);
            agx3_barrier(&f, links[i].last_src, 0, copy, write);
            if ((f.cs.app_dispatch_end == NULL) != ordered ||
                (f.cs.overlap_precomp_end == NULL) != ordered) {
               fprintf(stderr, "chip %u, %s: the uploads are%s ordered\n",
                       chips[ci].chip, links[i].name, ordered ? " not" : "");
               failures++;
            }
            agx3_upload(&f, last_image);
            CHECK_FLUSHES(links[i].chain && (first_image || last_image),
                          "%s, %s upload then %s upload", links[i].name,
                          first_image ? "image" : "raw",
                          last_image ? "image" : "raw");
         }
      }

      /* 2. If a dispatch reads the first upload, that takes the flush, and the
       *    barrier back is an ordinary write after read. */
      RESET();
      to_shader.dstStageMask = comp;
      agx3_upload(&f, true);
      hk_CmdPipelineBarrier2(cb, &to_shader_dep);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
      agx3_launch(&f);
      CHECK_FLUSHES(1, "sampled dispatch");
      agx3_barrier(&f, comp, 0, copy, write);
      agx3_upload(&f, true);
      CHECK_FLUSHES(1, "image upload after a sampled dispatch");
      assert(f.cs.overlap_precomp_end == f.cs.current);

      /* 3. A link back to a transfer, batched with the first use of another
       *    image. A dispatch that only loads from buffers, with descriptor
       *    buffers among them, still gets the flush. */
      to_shader.dstStageMask = frag;
      for (unsigned i = 0; i < 2; ++i) {
         RESET();
         agx3_upload(&f, false);
         hk_CmdPipelineBarrier2(cb, &to_shader_dep);
         VkImageMemoryBarrier2 batch[2] = {to_shader, to_shader};
         batch[0].srcStageMask = frag;
         batch[0].srcAccessMask = 0;
         batch[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
         batch[1].srcStageMask = i ? copy : VK_PIPELINE_STAGE_2_NONE;
         batch[1].srcAccessMask = 0;
         batch[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
         for (unsigned b = 0; b < 2; ++b) {
            batch[b].dstStageMask = copy;
            batch[b].dstAccessMask = write;
            batch[b].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
         }
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 2,
            .pImageMemoryBarriers = batch,
         };
         hk_CmdPipelineBarrier2(cb, &dep);
         agx3_upload(&f, false);
         CHECK_FLUSHES(0, "raw uploads around batch %u", i);
         agx3_barrier(&f, frag, 0, comp, desc);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         CHECK_FLUSHES(1, "descriptor read after batch %u", i);
      }

      /* 4. Through compute, then graphics: COPY -> COMPUTE, COMPUTE ->
       *    FRAGMENT, then FRAGMENT -> COPY and COMPUTE. */
      for (unsigned i = 0; i < 2; ++i) {
         RESET();
         agx3_upload(&f, false);
         agx3_barrier(&f, copy, write, comp, i ? ssbo : desc);
         agx3_barrier(&f, comp, 0, frag, 0);
         agx3_barrier(&f, frag, 0, copy | comp, write | desc);
         assert(f.cs.app_dispatch_end == NULL);
         assert(f.cs.overlap_precomp_end == NULL);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         CHECK_FLUSHES(1, "chain %u through COMPUTE and FRAGMENT", i);
      }

      /* 5. A chain that lets a dispatch fetch descriptors, or not. */
      for (unsigned i = 0; i < 2 * ARRAY_SIZE(fetches); ++i) {
         const unsigned c = i / 2;
         RESET();
         agx3_upload(&f, false);
         agx3_barrier(&f, copy, write, fetches[c].first_dst, ssbo);
         if (fetches[c].through_all)
            agx3_barrier(&f, all, 0, all, 0);
         agx3_links(&f, fetches[c].last, i & 1);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         CHECK_FLUSHES(fetches[c].flush, "%s (%s barriers)", fetches[c].name,
                       i & 1 ? "buffer" : "memory");
      }

      /* 6. What storage buffer loads read stays weak: two raw uploads in a
       *    row, a raw upload next to one for fragment shaders, and a loop of
       *    uploads, whatever the barrier back to the next upload names. */
      RESET();
      agx3_upload(&f, false);
      agx3_barrier(&f, copy, write, copy, write);
      agx3_upload(&f, false);
      agx3_barrier(&f, copy, write, comp, ssbo);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      CHECK_FLUSHES(0, "two raw uploads");

      RESET();
      agx3_upload(&f, false);
      hk_CmdPipelineBarrier2(cb, &to_shader_dep);
      agx3_upload(&f, false);
      agx3_barrier(&f, copy, write, comp, ssbo);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      CHECK_FLUSHES(0, "raw uploads for FRAGMENT and COMPUTE");

      for (unsigned i = 0; i < ARRAY_SIZE(loops); ++i) {
         RESET();
         for (unsigned n = 0; n < 16; ++n) {
            agx3_barrier(&f, loops[i].src, 0, loops[i].dst, loops[i].access);
            agx3_upload(&f, false);
            agx3_barrier(&f, copy, write, comp, ssbo);
            assert(f.cs.app_dispatch_end == NULL);
            hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
            agx3_launch(&f);
         }
         CHECK_FLUSHES(0, "16 raw uploads read as storage buffers, loop %u", i);
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         CHECK_FLUSHES(1, "end of loop %u", i);
      }

      /* 7. Textures uploaded one at a time through the image hardware, for
       *    the stages in dst. Only a barrier that starts from a stage which
       *    waits for them orders an upload's writes before the next one's. */
      const struct {
         VkPipelineStageFlags2 dst, src;
         unsigned flushes;
      } textures[] = {
         {frag, VK_PIPELINE_STAGE_2_NONE, 0},
         {frag, copy, 0},
         {frag, comp, 0},
         {frag, vert, 0},
         {frag, frag, 15},
         {frag, all, 15},
         {vs | frag, vert, 0},
         {vs | frag, index, 0},
         {vs | frag, indirect, 0},
         {vs | frag, vs, 15},
         {vs | frag | comp, index, 0},
         {vs | frag | comp, indirect, 0},
         {vs | frag | comp, comp, 15},
         {vert, vert, 15},
         {vert, vs, 15},
         {gfx, vert, 15},
         {gfx, comp, 15},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(textures); ++i) {
         RESET();
         to_shader.dstStageMask = textures[i].dst;
         for (unsigned n = 0; n < 16; ++n) {
            agx3_barrier(&f, textures[i].src, 0, copy, write);
            agx3_upload(&f, true);
            hk_CmdPipelineBarrier2(cb, &to_shader_dep);
         }
         CHECK_FLUSHES(textures[i].flushes, "16 image uploads, loop %u", i);
      }

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }

   /* 8. Two M5 dies: the ordering record has memory scope and stands in for
    *    the flush behind compute work, but not for the one that the image
    *    writes of a chain wait for. */
   for (unsigned i = 0; i < 8; ++i) {
      const VkPipelineStageFlags2 first_dst[] = {comp, comp | frag, gfx, frag};
      const bool last_writes = i & 1;
      const bool chain = i < 6;
      struct fixture f;
      agx3_xfer_fixture_init(&f, AGX_CHIP_G17D, 17, 2);
      assert(agx_cdm_ordering_memory_scope(&f.dev.dev));

      RESET();
      agx3_upload(&f, true);
      agx3_barrier(&f, copy, write, first_dst[i / 2],
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      CHECK_FLUSHES(0, "two dies, case %u, first link", i);
      agx3_barrier(&f, comp,
                   last_writes ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : 0, copy,
                   write);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.overlap_precomp_end == NULL);
      agx3_upload(&f, true);
      CHECK_FLUSHES(chain, "two dies, case %u", i);

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }

   /* 9. Two dies again: textures behind VERTEX_INPUT, which continues no chain
    *    to shaders, and behind FRAGMENT, which does. Then the descriptor fetch
    *    through ALL_COMMANDS. */
   for (unsigned i = 0; i < 4; ++i) {
      struct fixture f;
      agx3_xfer_fixture_init(&f, AGX_CHIP_G17D, 17, 2);

      RESET();
      for (unsigned n = 0; i < 3 && n < 16; ++n) {
         agx3_barrier(&f, i == 2 ? frag : vert, 0, copy, write);
         agx3_upload(&f, true);
         agx3_barrier(&f, copy, write, i ? vs | frag : frag,
                      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
      }
      if (i == 3) {
         agx3_upload(&f, false);
         agx3_barrier(&f, copy, write, comp, ssbo);
         agx3_barrier(&f, all, 0, all, 0);
         agx3_barrier(&f, frag, 0, comp, desc);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      }
      const unsigned want[] = {0, 0, 15, 1};
      CHECK_FLUSHES(want[i], "two dies, sequence %u", i);

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }
#undef RESET
#undef CHECK_FLUSHES
   assert(failures == 0);
}

/* Pure GPU query-reset streams touch only driver-internal query pool and
 * occlusion-query storage, never user-bound or host-aliased memory. On G17P
 * with dynamic host-alias tracking and alias_live == 0, ending such a stream
 * must not record a dynamic alias patch site (which would otherwise disqualify
 * consecutive query-reset command buffers from submit-time packing). Ordinary
 * compute streams and mixed streams keep dynamic alias tracking unchanged, and
 * pack with memory scope in the packet's copy of their sites. */
static void
test_g17p_query_reset_skips_alias_site(void)
{
   struct fixture f;

   /* 1. Pure query-reset stream on G17P with dynamic aliasing, alias_live == 0. */
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0xdeadbeefu;
   p_atomic_set(&f.dev.alias_live, 0);
   f.cs.type = HK_CS_CDM;
   f.cs.query_access = true;
   f.cs.query_reset_pending = false;
   f.cs.stats.cmds = 1;
   f.cs.stats.calls = 0;
   f.cs.stats.query_reset_dispatches = 1;
   f.cs.stats.query_reset_queries = 4;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.alias_sites == 0);
   assert(f.cmd.alias_sites.size == 0);
   assert(hk_pack_stream_copy_eligible(&f.cs));
   fixture_fini(&f);

   /* 2. Pure query-reset stream with alias_live == 1 still skips memory scope. */
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0xdeadbeefu;
   p_atomic_set(&f.dev.alias_live, 1);
   f.cs.type = HK_CS_CDM;
   f.cs.query_access = true;
   f.cs.query_reset_pending = false;
   f.cs.stats.cmds = 1;
   f.cs.stats.calls = 0;
   f.cs.stats.query_reset_dispatches = 1;
   f.cs.stats.query_reset_queries = 4;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.alias_sites == 0);
   assert(f.cs.memory_flush_end == NULL);
   assert(hk_pack_stream_copy_eligible(&f.cs));
   fixture_fini(&f);

   /* 3. Ordinary compute stream on G17P still records an alias patch site. */
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0xdeadbeefu;
   p_atomic_set(&f.dev.alias_live, 0);
   f.cs.type = HK_CS_CDM;
   f.cs.stats.cmds = 1;
   f.cs.stats.calls = 1;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.alias_sites == 1);
   assert(hk_pack_stream_copy_eligible(&f.cs));
   fixture_fini(&f);

   /* 4. Mixed stream (1 query reset + 1 user dispatch) still records alias site. */
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0xdeadbeefu;
   p_atomic_set(&f.dev.alias_live, 0);
   f.cs.type = HK_CS_CDM;
   f.cs.query_access = true;
   f.cs.stats.cmds = 2;
   f.cs.stats.calls = 1;
   f.cs.stats.query_reset_dispatches = 1;
   f.cs.stats.query_reset_queries = 4;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.alias_sites == 1);
   assert(hk_pack_stream_copy_eligible(&f.cs));
   fixture_fini(&f);
}

static void
test_g17p_indirect_ssbo_weak_barrier(void)
{
   /* Single-die AGX3B (G15/G16G/G17P) elides the strong flush before
    * non-sparse INDIRECT_GLOBAL grid-helper launches when prior work is pure
    * SSBO compute, while sparse indirect buffers, G15S INDIRECT_LOCAL (direct
    * CDM geometry fetch without helper), and chips without
    * agx_chip_cdm_pure_ssbo_weak() keep flushing. */
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G17P, 16, 0);
   assert(!hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
   assert(!hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_LOCAL));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0x10000, AGX_CDM_MODE_INDIRECT_GLOBAL));

   /* Simulated pure-SSBO producer -> DRAW_INDIRECT barrier -> non-sparse
    * indirect SSBO consumer keeps the weak barrier and flushes once at
    * stream close. */
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   VkMemoryBarrier2 ind_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo ind_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &ind_bar,
   };
   agx3_reset_cs_with_weak_barrier(&f);
   for (unsigned i = 0; i < 16; ++i) {
      hk_CmdPipelineBarrier2(cb, &ind_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      const bool needs_flush = hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL);
      assert(!needs_flush);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, needs_flush, false);
      assert(f.cs.stats.flushes == 0);
      f.cs.current = f.stream + 64 + (i + 1) * 16;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
   }
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.stats.flushes == 1);
   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);

   fixture_init(&f, AGX_CHIP_G16G, 16, 0);
   assert(!hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
   assert(!hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_LOCAL));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0x10000, AGX_CDM_MODE_INDIRECT_GLOBAL));
   fixture_fini(&f);

   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   assert(!hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_LOCAL));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0x10000, AGX_CDM_MODE_INDIRECT_GLOBAL));
   /* With COMPUTE_TI_SPILL_LAUNCH, G15 uses native Mode-1 GROUPS_MODE, which
    * feeds grid.ptr directly to CDM and therefore requires the G15 indirect
    * geometry flush. */
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_LOCAL));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0x10000, AGX_CDM_MODE_INDIRECT_GLOBAL));
   fixture_fini(&f);

   fixture_init(&f, AGX_CHIP_G17D, 17, 0);
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0, AGX_CDM_MODE_INDIRECT_LOCAL));
   fixture_fini(&f);
}

/* On G15 with COMPUTE_TI_SPILL_LAUNCH, Mode-1 indirect group counts need the
 * wide-visibility flush (0x600215fe). Only dependencies covering indirect
 * command reads arm pending_indirect_geom_flush (plain compute and FS2CS
 * attachment barriers do not, preserving attachment deferral and avoiding
 * spurious DRAM writebacks at stream close); an intervening plain strong flush
 * (0x60001560) preserves it until a wide flush or G15 inline strong tail; and
 * merging a predecessor CDM stream ahead of an indirect-groups successor
 * upgrades the boundary barrier to 0x600215fe. */
static void
test_agx3b_native_indirect_groups_g15_barrier(void)
{
   static const enum agx_chip g15_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G15C,
   };
   const VkMemoryBarrier2 cs_cs_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo cs_cs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_cs_bar,
   };
   const VkMemoryBarrier2 att_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_bar,
   };
   const VkMemoryBarrier2 cs_ind_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   const VkDependencyInfo cs_ind_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_ind_bar,
   };
   const VkMemoryBarrier2 chain_ind_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   const VkDependencyInfo chain_ind_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &chain_ind_bar,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(g15_chips); ++i) {
      struct fixture f;
      fixture_init(&f, g15_chips[i], 15, 0);
      f.dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* Pure compute-to-compute SSBO barrier MUST NOT arm
       * pending_indirect_geom_flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) =
         0x60000160u;
      hk_CmdPipelineBarrier2(cb, &cs_cs_dep);
      assert(f.cs.pending_ssbo_image_flush);
      assert(!f.cs.pending_indirect_geom_flush);
      assert(f.cs.stats.flushes == 0);

      /* FS2CS color-attachment barrier MUST NOT arm
       * pending_indirect_geom_flush or break hk_cdm_defer_att_barrier(). */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.sync.kind = HK_SYNC_GFX;
      *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) =
         0x60000160u;
      assert(hk_cdm_defer_att_barrier(&f.cmd, &f.cs, &att_dep));
      hk_CmdPipelineBarrier2(cb, &att_dep);
      assert(f.cs.pending_att_flush);
      assert(!f.cs.pending_indirect_geom_flush);
      assert(hk_cdm_defer_att_barrier(&f.cmd, &f.cs, &att_dep));
      f.cs.sync.kind = 0;

      /* Weak SSBO/indirect barrier marks pending_indirect_geom_flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) =
         0x60000160u;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      assert(f.cs.pending_indirect_geom_flush);
      assert(f.cs.stats.flushes == 0);

      /* Plain strong flush (0x60001560) clears strong/SSBO state but MUST
       * preserve pending_indirect_geom_flush on G15. */
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end != f.cs.current);
      assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
             0x60001560u);
      assert(f.cs.pending_indirect_geom_flush);

      /* Wide-visibility flush (0x600215fe) upgrades in place and clears
       * pending_indirect_geom_flush. */
      hk_cdm_visibility_flush(&f.dev, &f.cs, true);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
             0x600215feu);
      assert(!f.cs.pending_indirect_geom_flush);

      /* Chained visibility-only barrier (srcAccessMask == 0 -> DRAW_INDIRECT)
       * after a plain strong flush (0x60001560) MUST still arm
       * pending_indirect_geom_flush on G15. */
      agx3_reset_cs_with_weak_barrier(&f);
      *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) =
         0x60000160u;
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
             0x60001560u);
      assert(!f.cs.pending_indirect_geom_flush);
      hk_CmdPipelineBarrier2(cb, &chain_ind_dep);
      assert(f.cs.pending_indirect_geom_flush);

      /* Inline strong tail on G15 packs 0x600215fe, advancing memory_flush_end
       * and clearing pending_indirect_geom_flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_indirect_geom_flush = true;
      hk_cdm_note_g17p_inline_strong_tail(&f.cmd, &f.cs);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(!f.cs.pending_indirect_geom_flush);

      /* Stream close MUST NOT force DRAM-writeback 0x600215fe on a plain
       * strong tail (0x60001560) when no Mode-1 successor is merged behind
       * it; it simply clears pending_indirect_geom_flush and keeps 0x60001560. */
      agx3_reset_cs_with_weak_barrier(&f);
      *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) =
         0x60000160u;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      assert(f.cs.pending_indirect_geom_flush);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
             0x60001560u);
      assert(f.cs.pending_indirect_geom_flush);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.memory_flush_end == NULL);
      assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
             0x60001560u);
      assert(!f.cs.pending_indirect_geom_flush);

      /* Merging a non-indirect successor behind a plain strong tail keeps
       * 0x60001560 at the boundary. */
      {
         memset(&f.cmd.sync, 0, sizeof(f.cmd.sync));
         memset(&f.cs.sync, 0, sizeof(f.cs.sync));
         uint8_t s2_buf[128];
         memset(s2_buf, 0xaa, sizeof(s2_buf));
         *(uint32_t *)(s2_buf + 64 - AGX3_CDM_BARRIER_SIZE) = 0x60000160u;
         struct hk_cs *cs2 = calloc(1, sizeof(*cs2));
         assert(cs2);
         cs2->cmd = &f.cmd;
         cs2->type = HK_CS_CDM;
         cs2->start = s2_buf;
         cs2->current = s2_buf + 64;
         cs2->end = s2_buf + sizeof(s2_buf);
         cs2->weak_barrier_end = cs2->current;
         cs2->stats.cmds = 1;
         cs2->sync.dep[HK_SYNC_CDM].cut = &f.cs;
         list_addtail(&cs2->node, &f.cmd.control_streams);

         uint32_t *boundary =
            (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
         hk_cmd_buffer_merge_control_streams(&f.cmd);
         assert(list_length(&f.cmd.control_streams) == 1);
         assert(*boundary == 0x60001560u);
         assert(!f.cs.has_indirect_groups);
      }

      /* Merging a successor with has_indirect_groups upgrades the
       * predecessor's trailing barrier (even plain strong 0x60001560) in place
       * to wide-visibility 0x600215fe and propagates has_indirect_groups. */
      {
         memset(&f.cmd.sync, 0, sizeof(f.cmd.sync));
         memset(&f.cs.sync, 0, sizeof(f.cs.sync));
         agx3_reset_cs_with_weak_barrier(&f);
         *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) =
            0x60000160u;
         hk_cdm_visibility_flush(&f.dev, &f.cs, false);
         assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
                0x60001560u);

         uint8_t s2_buf[128];
         memset(s2_buf, 0xbb, sizeof(s2_buf));
         *(uint32_t *)(s2_buf + 64 - AGX3_CDM_BARRIER_SIZE) = 0x60000160u;
         struct hk_cs *cs2 = calloc(1, sizeof(*cs2));
         assert(cs2);
         cs2->cmd = &f.cmd;
         cs2->type = HK_CS_CDM;
         cs2->start = s2_buf;
         cs2->current = s2_buf + 64;
         cs2->end = s2_buf + sizeof(s2_buf);
         cs2->weak_barrier_end = cs2->current;
         cs2->stats.cmds = 1;
         cs2->has_indirect_groups = true;
         list_addtail(&cs2->node, &f.cmd.control_streams);

         uint32_t *boundary =
            (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
         hk_cmd_buffer_merge_control_streams(&f.cmd);
         assert(list_length(&f.cmd.control_streams) == 1);
         assert(*boundary == 0x600215feu);
         assert(f.cs.has_indirect_groups);
      }

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }
}

/* Full CDM visibility flushes (including inline strong-tail flushes and AGX2
 * default-word flushes) clear cdm_stream_has_images so subsequent pure-SSBO
 * barriers regain CDM_PURE_SSBO_WEAK / AGX2 0x170 narrowing, without altering
 * cross-stream hk_sync stream kinds or skipping flushes for later image writes. */
static void
test_cdm_stream_has_images_reset_after_full_flush(void)
{
   /* 1. AGX3 (G17P): image_write -> strong flush -> SSBO dispatch -> weak SSBO
    * barrier; and already-strong-flushed stream (inline flags=5 tail) clears
    * cdm_stream_has_images cleanly on visibility flush / barrier. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G17P, 16, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      VkMemoryBarrier2 cs_raw = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      VkDependencyInfo cs_raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_raw,
      };

      /* (a) Image write -> barrier emits strong flush & resets
       * cdm_stream_has_images -> subsequent SSBO dispatch + SSBO barrier stays
       * weak while cs->sync.kind stays intact for cross-stream consumers. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.sync.kind = HK_SYNC_COMPUTE;
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.sync.kind == HK_SYNC_COMPUTE);

      /* Next SSBO-only dispatch + SSBO barrier stays weak (0 extra flushes). */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end != f.cs.current);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cs.stats.flushes == 1);

      /* (b) Stream already ending in strong_flush_end (e.g. inline flags=5
       * precomp tail) with sticky cdm_stream_has_images=true: both
       * hk_cdm_visibility_flush() and hk_CmdPipelineBarrier2() reset
       * cdm_stream_has_images=false without emitting a duplicate flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.strong_flush_end = f.cs.current;
      f.cs.weak_barrier_end = NULL;
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 0);

      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 0);

      /* Subsequent SSBO dispatch + SSBO barrier now takes pure_ssbo_weak. */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end != f.cs.current);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cs.stats.flushes == 0);

      /* (c) Negative control: an unflushed image-writing dispatch after a
       * strong flush sets cdm_stream_has_images=true again, so the next SSBO
       * barrier MUST emit a strong flush. */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 1);
      f.cs.current = f.stream + 192;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 2);

      /* (d) Regression: G17P inline flags=5 tail does NOT advance
       * memory_flush_end, so under active VA aliasing (alias_live > 0 /
       * may_alias_memory) it MUST clear cdm_stream_has_images WITHOUT
       * dropping pending_xfer_visibility_flush or has_unflushed_xfer_write.
       * Stream close then upgrades the tail in place to memory scope. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      p_atomic_set(&f.dev.alias_live, 1);
      f.cmd.state.cs.cdm_stream_has_images = true;
      f.cs.has_unflushed_xfer_write = true;
      f.cs.pending_xfer_visibility_flush = true;
      hk_cdm_note_g17p_inline_strong_tail(&f.cmd, &f.cs);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == NULL);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.has_unflushed_xfer_write);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
             f.dev.host_alias.flush_word);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);
      p_atomic_set(&f.dev.alias_live, 0);

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }

   /* 2. AGX2 (G14X): full 0x1ff flush after image launch clears
    * cdm_stream_has_images so a subsequent pure->pure SSBO barrier narrows to
    * 0x170; negative control: pure -> barrier -> img keeps
    * cdm_stream_has_images=true after img launches so the next barrier emits
    * 0x1ff. */
   {
      struct fixture f;
      struct agx_shader_info pure = make_compute_shader_info(false);
      struct agx_shader_info img = make_compute_shader_info(true);
      VkMemoryBarrier2 mb;
      VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb);

      /* (a) img -> barrier (0x1ff, clears flag) -> pure -> barrier (0x170) -> pure */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &img);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      void *after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);

      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      void *after_l2 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_l2 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      fixture_fini(&f);

      /* (b) Negative control: pure -> barrier -> img -> barrier -> pure:
       * both barriers MUST emit 0x1ff (img's writes are not yet flushed until
       * the second barrier!). */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &pure);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      assert(f.cmd.state.cs.cdm_stream_has_images);

      after_l2 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      fixture_fini(&f);

      /* (c) Regression: non-deferred image/meta 0x1ff flush followed by a
       * pure-SSBO barrier and pure-SSBO dispatch MUST preserve the already-
       * emitted 0x1ff flush in place (never overwrite it to 0x170), while a
       * subsequent pure-SSBO barrier narrows to 0x170. */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      uint32_t *precomp_flush = emit_precomp_launch(&f);
      assert(*precomp_flush == barrier_record(0x1ffu));
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 1);

      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cmd.state.cs.cdm_barrier_full_needed);

      emit_launch(&f, &pure);
      assert(*precomp_flush == barrier_record(0x1ffu));
      assert(f.cs.stats.flushes == 1);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      void *after_pure1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_pure1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      assert(*precomp_flush == barrier_record(0x1ffu));
      fixture_fini(&f);
   }
}

static void
test_cdm_war_exec_only_narrowing(void)
{
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

   const VkImageMemoryBarrier2 war_img = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo war_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &war_img,
   };

   const VkMemoryBarrier2 war_zero_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   const VkDependencyInfo war_zero_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &war_zero_mb,
   };

   const VkMemoryBarrier2 raw_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo raw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &raw_mb,
   };

   const VkMemoryBarrier2 waw_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   const VkDependencyInfo waw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &waw_mb,
   };

   const VkMemoryBarrier2 vis_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo vis_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &vis_mb,
   };

   /* 1. AGX3 (G17P & M5 G17G): pure-WAR with cdm_stream_has_images == true
    *    keeps weak ordering record, preserves cdm_stream_has_images and
    *    existing strong_flush_end, while subsequent RAW/WAW and
    *    FULLCDMBARRIER emit full flags=5 flushes. */
   const struct {
      enum agx_chip chip;
      unsigned gen;
   } agx3_chips[] = {
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(agx3_chips); ++ci) {
      struct fixture f;
      fixture_init(&f, agx3_chips[ci].chip, agx3_chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* Positive: pure WAR preserves cdm_stream_has_images and skips flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      /* Subsequent RAW barrier MUST still see cdm_stream_has_images and flush. */
      hk_CmdPipelineBarrier2(cb, &raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* Pure 0 -> SHADER_WRITE WAR also skips flush and preserves images. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &war_zero_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.stats.flushes == 0);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      /* Subsequent WAW barrier MUST flush. */
      hk_CmdPipelineBarrier2(cb, &waw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);

      /* Already-emitted strong_flush_end is preserved across pure WAR. */
      agx3_reset_cs_with_weak_barrier(&f);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);

      /* FULLCDMBARRIER forces flags=5 flush on WAR. */
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);
      f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }

   /* 2. AGX2 (G14X): pure-WAR narrows to 0x170 even with image launches,
    *    preserves cdm_stream_has_images and existing strong_flush_end, while
    *    RAW/WAW/visibility/merged barriers keep 0x1ff. */
   {
      struct fixture f;
      struct agx_shader_info img = make_compute_shader_info(true);

      /* Positive: image launch -> pure WAR image barrier -> image launch emits
       * 0x170, preserves cdm_stream_has_images, and RAW afterwards emits 0x1ff. */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &img);
      void *after_l1 = f.cs.current;
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_img_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      assert(f.cmd.state.cs.cdm_barrier_war_only);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      void *after_l2 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &raw_dep));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      assert(!f.cmd.state.cs.cdm_barrier_war_only);
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
      fixture_fini(&f);

      /* Positive: 0 -> SHADER_WRITE WAR narrows to 0x170 on image stream. */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &img);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_zero_dep));
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      fixture_fini(&f);

      /* Negative: WAW, visibility-only, and WAR+RAW merged keep 0x1ff. */
      const VkDependencyInfo *agx2_full[] = {&raw_dep, &waw_dep, &vis_dep};
      for (unsigned i = 0; i < ARRAY_SIZE(agx2_full); ++i) {
         fixture_init(&f, AGX_CHIP_G14X, 14, 0);
         emit_launch(&f, &img);
         after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, agx2_full[i]));
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
         fixture_fini(&f);
      }

      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &img);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_img_dep));
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &raw_dep));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      assert(!f.cmd.state.cs.cdm_barrier_war_only);
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      fixture_fini(&f);

      /* Preservation: already-emitted strong_flush_end (0x1ff) is NEVER
       * downgraded to 0x170 by a following pure-WAR barrier. */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      uint32_t *pre_b = emit_precomp_launch(&f);
      assert(*pre_b == barrier_record(0x1ffu));
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_img_dep));
      emit_launch(&f, &img);
      assert(*pre_b == barrier_record(0x1ffu));
      fixture_fini(&f);
   }
}

static bool
test_replace_image_atomic_addr(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   if (intr->intrinsic != nir_intrinsic_image_deref_texel_address)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *addr = nir_imm_int64(b, 0x100000ull);
   nir_def_rewrite_uses(&intr->def, addr);
   nir_instr_remove(&intr->instr);
   return true;
}

static void
test_wave7_cdm_flush_narrowing(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned clusters;
      bool expect_narrow;
   } agx3_chips[] = {
      {AGX_CHIP_G17P, 16, 2, true},
      {AGX_CHIP_G16G, 16, 1, true},
      {AGX_CHIP_G17G, 17, 1, true},
      {AGX_CHIP_G17S, 17, 2, true},
      {AGX_CHIP_G17C, 17, 4, true},
      /* G15 single-die chips participate in CDM barrier narrowing while
       * emitting the wide-visibility flush word when a strong flush runs. */
      {AGX_CHIP_G15S, 15, 2, true},
   };

   /* 1. NIR texel-buffer & lowered image-atomic detection. */
   {
      glsl_type_singleton_init_or_ref();
      const nir_shader_compiler_options opts = {0};
      nir_builder b =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "ro_tex2d");
      nir_tex_instr *tex2d = nir_tex_instr_create(b.shader, 1);
      tex2d->op = nir_texop_txf;
      tex2d->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex2d->dest_type = nir_type_float32;
      tex2d->coord_components = 2;
      tex2d->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                          nir_imm_ivec2(&b, 0, 0));
      nir_def_init(&tex2d->instr, &tex2d->def, 4, 32);
      nir_builder_instr_insert(&b, &tex2d->instr);
      assert(!hk_shader_reads_texel_buffers(b.shader));
      assert(!hk_shader_writes_texel_buffers(b.shader));
      assert(!hk_shader_writes_images(b.shader));
      ralloc_free(b.shader);

      /* Buffer txs (size query) is not a texel read; buffer txf IS a texel
       * read, NOT a texel write. */
      nir_builder bb =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "txs_buf");
      nir_tex_instr *txs = nir_tex_instr_create(bb.shader, 0);
      txs->op = nir_texop_txs;
      txs->sampler_dim = GLSL_SAMPLER_DIM_BUF;
      txs->dest_type = nir_type_int32;
      nir_def_init(&txs->instr, &txs->def, 1, 32);
      nir_builder_instr_insert(&bb, &txs->instr);
      assert(!hk_shader_reads_texel_buffers(bb.shader));
      assert(!hk_shader_writes_texel_buffers(bb.shader));

      nir_tex_instr *txf = nir_tex_instr_create(bb.shader, 1);
      txf->op = nir_texop_txf;
      txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
      txf->dest_type = nir_type_float32;
      txf->coord_components = 1;
      txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_int(&bb, 0));
      nir_def_init(&txf->instr, &txf->def, 4, 32);
      nir_builder_instr_insert(&bb, &txf->instr);
      assert(hk_shader_reads_texel_buffers(bb.shader));
      assert(!hk_shader_writes_texel_buffers(bb.shader));
      /* BITSET persistence after lowering removes DIM_BUF tex ops. */
      BITSET_SET(bb.shader->info.texture_buffers, 0);
      nir_instr_remove(&txf->instr);
      assert(hk_shader_reads_texel_buffers(bb.shader));
      assert(!hk_shader_writes_texel_buffers(bb.shader));
      ralloc_free(bb.shader);

      /* A store to a texel buffer is a PBE write like a store to an image,
       * before and after the AGX3 texture lowering makes a 2D image store of
       * it: variants record this fact from the lowered shader. */
      nir_builder bs = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                      &opts, "store_buf");
      nir_def *zero = nir_imm_int(&bs, 0);
      nir_def *handle = nir_bindless_image_agx(&bs, zero, .desc_set = 0);
      nir_bindless_image_store(
         &bs, handle, nir_imm_ivec4(&bs, 0, 0, 0, 0), zero,
         nir_imm_ivec4(&bs, 1, 1, 1, 1), zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT,
         .access = ACCESS_NON_READABLE, .src_type = nir_type_uint32);
      assert(hk_shader_reads_texel_buffers(bs.shader));
      assert(hk_shader_writes_texel_buffers(bs.shader));
      assert(hk_shader_writes_images(bs.shader));
      BITSET_SET(bs.shader->info.texture_buffers, 0);
      BITSET_SET(bs.shader->info.texture_buffers, 1);
      agx_nir_lower_texture_with_buffer_metadata(bs.shader, 9, true, 0, false);
      assert(hk_shader_writes_texel_buffers(bs.shader));
      assert(hk_shader_writes_images(bs.shader));
      ralloc_free(bs.shader);

      /* Real nir_lower_image_atomics_to_global() sets use_lowered_image_to_global
       * and leaves no image intrinsic behind; hk_shader_writes_images() and
       * hk_shader_writes_texel_buffers() MUST fail closed. */
      nir_builder ba =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "img_atom");
      const struct glsl_type *img_type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT);
      nir_variable *var =
         nir_variable_create(ba.shader, nir_var_image, img_type, "img");
      var->data.image.format = PIPE_FORMAT_R32_UINT;
      nir_deref_instr *deref = nir_build_deref_var(&ba, var);
      nir_image_deref_atomic(&ba, 32, &deref->def,
                             nir_imm_ivec4(&ba, 0, 0, 0, 0),
                             nir_imm_int(&ba, 0), nir_imm_int(&ba, 1),
                             .image_dim = GLSL_SAMPLER_DIM_2D,
                             .atomic_op = nir_atomic_op_iadd);
      assert(nir_lower_image_atomics_to_global(ba.shader, NULL, NULL));
      nir_shader_intrinsics_pass(ba.shader, test_replace_image_atomic_addr,
                                 nir_metadata_none, NULL);
      assert(ba.shader->info.use_lowered_image_to_global);
      assert(hk_shader_writes_images(ba.shader));
      assert(hk_shader_writes_texel_buffers(ba.shader));
      ralloc_free(ba.shader);
      glsl_type_singleton_decref();
   }

   /* 2. Per-chip AGX3 narrowing (G17P, G16G, M5 G17G/S/C vs conservative G15S). */
   for (unsigned ci = 0; ci < ARRAY_SIZE(agx3_chips); ++ci) {
      struct fixture f;
      fixture_init(&f, agx3_chips[ci].chip, agx3_chips[ci].gen, 0);
      f.dev.dev.params.num_clusters_total = agx3_chips[ci].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      f.dev.vk.enabled_extensions.EXT_descriptor_buffer = true;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      list_inithead(&f.dev.host_alias.cmd_buffers);
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      const bool expect_narrow = agx3_chips[ci].expect_narrow;
      struct hk_image dummy_img = {0};
      dummy_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      dummy_img.vk.image_type = VK_IMAGE_TYPE_2D;
      dummy_img.vk.mip_levels = 1;
      dummy_img.vk.array_layers = 1;
      dummy_img.plane_count = 1;

      /* 2a. Wukong-shape barrier: ALL_COMMANDS + MEMORY_WRITE (no MEMORY_READ)
       * batched with a same-layout GENERAL -> GENERAL VkImageMemoryBarrier2. */
      VkMemoryBarrier2 wukong_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT,
      };
      VkImageMemoryBarrier2 noop_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&dummy_img),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
      };
      VkDependencyInfo wukong_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &wukong_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &noop_ib,
      };

      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &wukong_dep);
      if (expect_narrow) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
      }

      /* 2b. Optimal read-only texture shader defers flush on narrow chips while
       * texel-buffer shader, image-writing shader, and linear-image device
       * force an immediate flush. */
      struct hk_shader ro_tex = {0};
      ro_tex.info.stage = MESA_SHADER_COMPUTE;
      ro_tex.info.reads_images = true;
      struct hk_shader texel_buf = ro_tex;
      texel_buf.info.reads_texel_buffers = true;
      struct hk_shader img_writer = ro_tex;
      img_writer.info.writes_images = true;

      if (expect_narrow) {
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex, NULL));
         assert(f.cmd.linear_img_deferred_ro_tex);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);

         /* Texel buffer MUST flush pending_ssbo_image_flush immediately. */
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &texel_buf, NULL));
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* Optimal image writer does NOT flush prior SSBO barrier when
          * live_linear_image_buffer_aliases == 0 (defers via linear_img_deferred_ro_tex),
          * while still setting cdm_stream_has_images so the following
          * VkMemoryBarrier2 flushes strongly. */
         f.cmd.linear_img_deferred_ro_tex = false;
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL));
         assert(f.cmd.linear_img_deferred_ro_tex);
         agx3_reset_cs_with_weak_barrier(&f);
         hk_CmdPipelineBarrier2(cb, &wukong_dep);
         assert(f.cs.stats.flushes == 0);
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &img_writer));
         assert(f.cs.stats.flushes == 0);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &wukong_dep);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* Linear shader image/buffer alias increments live_linear_image_buffer_aliases ->
          * forces flush on ro_tex and img_writer AND patches only
          * linear_img_deferred_ro_tex CBs. */
         agx3_reset_cs_with_weak_barrier(&f);
         util_dynarray_clear(&f.cmd.alias_sites);
         f.cs.alias_sites = 0;
         f.cmd.linear_img_deferred_ro_tex = false;
         hk_CmdPipelineBarrier2(cb, &wukong_dep);
         assert(f.cmd.alias_sites.size > 0);
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex, NULL));
         assert(f.cmd.linear_img_deferred_ro_tex);
         list_addtail(&f.cmd.alias_link, &f.dev.host_alias.cmd_buffers);
         p_atomic_set(&f.cmd.alias_registered, 1);
         p_atomic_set(&f.cmd.alias_patched, 0);
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex, NULL));
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL));
         assert(hk_device_patch_linear_image_sites(&f.dev) == 1);
         assert(p_atomic_read(&f.cmd.alias_patched) == 1);
         assert(!p_atomic_read(&f.cmd.alias_registered));
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      } else {
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex, NULL));
      }

      /* 2c. Per-stream has_unflushed_xfer_write isolation AND pre-launch
       * re-arm ordering fix. */
      if (expect_narrow) {
         /* Retired earlier-stream transfer (xfer_any != NULL, but this stream
          * has !has_unflushed_xfer_write) must NOT poison pure-SSBO barrier. */
         struct hk_cs earlier_cs = {0};
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.sync.xfer_any = &earlier_cs;
         f.cs.has_unflushed_xfer_write = false;
         VkMemoryBarrier2 cs_only = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
         };
         VkDependencyInfo cs_only_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &cs_only,
         };
         hk_CmdPipelineBarrier2(cb, &cs_only_dep);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);

         /* Pre-launch re-arm ordering fix: a transfer launch entering
          * prepare(true) while pending_ssbo_image_flush is armed flushes the
          * prior SSBO work AND keeps has_unflushed_xfer_write == true so the
          * transfer's own subsequent barrier MUST flush! */
         f.cmd.sync.xfer_depth = 1;
         f.cs.has_unflushed_xfer_write = true;
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cs.has_unflushed_xfer_write);
         f.cmd.sync.xfer_depth = 0;

         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_CmdPipelineBarrier2(cb, &cs_only_dep);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 2);
         assert(!f.cs.has_unflushed_xfer_write);
         f.cmd.sync.xfer_any = NULL;
      }

      /* 2d. CDM-scoped WAR/VDM-batched barrier: VDM COLOR_ATTACHMENT_WRITE ->
       * COLOR_ATTACHMENT_READ batched with CDM WAR (COMPUTE SHADER_READ ->
       * COPY TRANSFER_WRITE) needs NO CDM cache flush! */
      VkMemoryBarrier2 vdm_plus_cdm_war = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_COPY_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      VkDependencyInfo vdm_war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &vdm_plus_cdm_war,
      };
      assert(hk_dependency_needs_cache_flush(&f.cmd, &vdm_war_dep));
      assert(!hk_dependency_needs_cdm_cache_flush(&f.cmd, &vdm_war_dep));
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &vdm_war_dep);
      if (expect_narrow) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.stats.flushes == 0);
      } else {
         /* G15 wide-visibility firmware stays conservative for no_cache_flush
          * when a barrier carries VDM/graphics accesses during an open CDM
          * stream. */
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
      }

      /* Graphics-only memory accesses batched with a compute execution scope
       * during an open CDM stream MUST keep the strong flush on G15
       * wide-visibility firmware. */
      if (!expect_narrow) {
         VkMemoryBarrier2 gfx_mem_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         };
         VkDependencyInfo gfx_mem_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &gfx_mem_mb,
         };
         assert(hk_dependency_needs_cache_flush(&f.cmd, &gfx_mem_dep));
         assert(!hk_dependency_needs_cdm_cache_flush(&f.cmd, &gfx_mem_dep));
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.state.cs.cdm_stream_has_images = true;
         hk_CmdPipelineBarrier2(cb, &gfx_mem_dep);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
      }

      /* Negative: adding DRAW_INDIRECT + INDIRECT_COMMAND_READ in dst MUST
       * require a CDM cache flush. */
      VkMemoryBarrier2 ind_dst = vdm_plus_cdm_war;
      ind_dst.dstStageMask |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
      ind_dst.dstAccessMask |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
      VkDependencyInfo ind_dst_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &ind_dst,
      };
      assert(hk_dependency_needs_cdm_cache_flush(&f.cmd, &ind_dst_dep));
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &ind_dst_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);

      /* 2e. MEMORY_READ defers on narrow chips via pending_memory_read_flush
       * until a descriptor-buffer/RT-SBT/image/stream-end consumer runs;
       * explicit DESCRIPTOR_BUFFER_READ_BIT_EXT, HOST, and alias_scope MUST
       * all emit strong flushes immediately. */
      VkMemoryBarrier2 mem_read_mb = wukong_mb;
      mem_read_mb.dstAccessMask |= VK_ACCESS_2_MEMORY_READ_BIT;
      VkDependencyInfo mem_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_read_mb,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &mem_read_dep);
      if (expect_narrow) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.pending_memory_read_flush);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 0);
         f.cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         f.cmd.state.cs.descriptors.buffer_active = 0;
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_memory_read_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
      }

      VkMemoryBarrier2 desc_read_mb = wukong_mb;
      desc_read_mb.dstAccessMask |= VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
      VkDependencyInfo desc_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &desc_read_mb,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &desc_read_dep);
      assert(f.cs.strong_flush_end == f.cs.current);

      VkMemoryBarrier2 host_mb = wukong_mb;
      host_mb.dstStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
      host_mb.dstAccessMask |= VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo host_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &host_mb,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &host_dep);
      assert(f.cs.strong_flush_end == f.cs.current);

      if (hk_va_tagged_caches(agx3_chips[ci].chip)) {
         p_atomic_set(&f.dev.alias_live, 1);
         agx3_reset_cs_with_weak_barrier(&f);
         hk_CmdPipelineBarrier2(cb, &wukong_dep);
         assert(f.cs.strong_flush_end == f.cs.current);
         p_atomic_set(&f.dev.alias_live, 0);
      }

      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 3. AGX2 (G13G/G14X): pure WAR & VDM-batched WAR narrowing +
    * preserve_strong_flush negative guard. */
   static const struct {
      enum agx_chip chip;
      unsigned gen;
   } agx2_chips[] = {
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G14X, 14},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(agx2_chips); ++ci) {
      struct fixture f;
      fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
      const uint32_t ssbo_word =
         agx2_cdm_barrier_ssbo_word(f.dev.cdm_barrier_default_mask) |
         (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
      const uint32_t default_word =
         f.dev.cdm_barrier_default_mask | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
      struct agx_shader_info img_shader = {
         .stage = MESA_SHADER_COMPUTE,
         .texture_state_count = 1,
      };
      struct agx_grid grid = agx_1d(64);
      struct agx_workgroup wg = agx_workgroup(64, 1, 1);

      /* Pure WAR + VDM-batched WAR stays narrowed on AGX2 even after an
       * image-reading compute dispatch, emitting the reduced word. */
      VkMemoryBarrier2 war_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
      };
      VkDependencyInfo war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &war_mb,
      };
      hk_dispatch_with_usc(&f.dev, &f.cs, &img_shader, 0, grid, wg);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      assert(f.cmd.state.cs.cdm_barrier_war_only);

      uint32_t *before = (uint32_t *)f.cs.current;
      hk_dispatch_with_usc(&f.dev, &f.cs, &img_shader, 0, grid, wg);
      assert(*before == ssbo_word);

      /* preserve_strong_flush: if a strong flush ALREADY ended the stream,
       * a subsequent WAR barrier MUST NOT downgrade that word. */
      hk_cdm_cache_flush(&f.dev, &f.cs);
      uint32_t *strong_word = (uint32_t *)f.cs.current - 1;
      assert(*strong_word == default_word);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending &&
             f.cmd.state.cs.cdm_barrier_full_needed);
      hk_dispatch_with_usc(&f.dev, &f.cs, &img_shader, 0, grid, wg);
      assert(*strong_word == default_word);

      /* Negative: RAW barrier on image stream MUST request full word. */
      VkMemoryBarrier2 raw_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      VkDependencyInfo raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &raw_mb,
      };
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &raw_dep));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      assert(!f.cmd.state.cs.cdm_barrier_war_only);

      fixture_fini(&f);
   }
}

static void
test_g17p_scoped_alias_fd(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f.dev.dev.params.num_clusters_total = 2;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.scoped_fd = true;
   simple_mtx_init(&f.dev.host_alias.lock, mtx_plain);
   simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
   list_inithead(&f.dev.host_alias.cmd_buffers);

   const struct agx3_cdm_barrier_info mem_info = {
      .chip = AGX_CHIP_G17P,
      .flags = 0x5,
      .flush_memory = true,
   };
   const struct agx3_cdm_barrier_info va_info = {
      .chip = AGX_CHIP_G17P,
      .flags = 0x5,
      .flush_memory = false,
   };
   uint8_t mem_packed[AGX3_CDM_BARRIER_SIZE];
   uint8_t va_packed[AGX3_CDM_BARRIER_SIZE];
   assert(agx3_cdm_barrier_pack(&mem_info, mem_packed));
   assert(agx3_cdm_barrier_pack(&va_info, va_packed));
   const uint32_t mem_word = agx3_cmdstream_load_le32(mem_packed);
   const uint32_t va_word = agx3_cmdstream_load_le32(va_packed);
   assert(mem_word != va_word);
   f.dev.host_alias.flush_word = mem_word;
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;

   /* Simulate a live non-BDA DMA-BUF import on the device (alias_live == 0). */
   struct hk_device_memory fd_mem = {
      .alias_fd = true,
      .alias_fd_scoped = true,
   };
   p_atomic_set(&f.dev.host_alias.scoped_fd_live, 1);

   struct hk_buffer fd_buf = {
      .alias_fd = true,
      .alias_fd_mem = &fd_mem,
   };
   vk_object_base_init(&f.dev.vk, &fd_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   VkMemoryBarrier2 ssbo_mb;
   const VkDependencyInfo ssbo_dep = make_ssbo_dep(&ssbo_mb);
   const VkMemoryBarrier2 img_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   const VkDependencyInfo img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &img_mb,
   };

   /* (a) Unrelated CB does NOT get poisoned: pure_ssbo_weak preserved (0
    *     flushes), image barrier gets VA-local word (not memory-scoped), and
    *     vkCmdBindDescriptorBuffersEXT does not mark touches_alias_fd (any
    *     FD resource reachable via descriptor buffers is promoted via
    *     vkGetDescriptorEXT or DEVICE_ADDRESS). */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   const VkDescriptorBufferBindingInfoEXT db_bind = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = 0x100000,
      .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
   };
   hk_CmdBindDescriptorBuffersEXT(cb, 1, &db_bind);
   assert(!f.cmd.state.touches_alias_fd);
   assert(!hk_cmd_alias_scope(&f.cmd));
   uint32_t *weak_word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(f.cs.stats.flushes == 0);
   assert(*weak_word != mem_word && *weak_word != va_word);
   assert(f.cmd.alias_sites.size == sizeof(struct hk_alias_site));

   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_CmdPipelineBarrier2(cb, &img_dep);
   f.cmd.state.cs.cdm_stream_has_images = false;
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.memory_flush_end == NULL);
   assert(*weak_word == va_word);

   /* (b) Fail-closed device-wide promotion while unrelated CB is registered in
    *     host_alias.cmd_buffers patches its recorded barrier to mem_word! */
   simple_mtx_lock(&f.dev.host_alias.cmd_lock);
   list_addtail(&f.cmd.alias_link, &f.dev.host_alias.cmd_buffers);
   p_atomic_set(&f.cmd.alias_registered, 1);
   simple_mtx_unlock(&f.dev.host_alias.cmd_lock);
   hk_device_memory_promote_alias_fd(&f.dev, &fd_mem);
   assert(p_atomic_read(&f.dev.alias_live) == 1);
   assert(*weak_word == mem_word);
   assert(p_atomic_read(&f.cmd.alias_patched) == 1);
   assert(p_atomic_read(&f.cmd.alias_registered) == 0);

   /* Undo promotion to test per-CB scoping directly. */
   hk_device_alias_put(&f.dev, 1);
   p_atomic_set(&fd_mem.alias_fd_global, 0);
   p_atomic_set(&f.cmd.alias_patched, 0);
   assert(p_atomic_read(&f.dev.alias_live) == 0);

   /* (c) CB touching an alias_fd buffer gets memory-scoped flush even on a
    *     pure SSBO barrier, and sets touches_alias_fd (pack opt-out verified
    *     in test-hk-pack.c). */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.state.touches_alias_fd = false;
   const VkBufferMemoryBarrier2 fd_bmb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .buffer = hk_buffer_to_handle(&fd_buf),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo fd_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &fd_bmb,
   };
   weak_word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *weak_word = 0;
   hk_CmdPipelineBarrier2(cb, &fd_dep);
   assert(f.cmd.state.touches_alias_fd);
   assert(hk_cmd_alias_scope(&f.cmd));
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(*weak_word == mem_word);

   /* (d) Late mid-CB touch upgrades earlier recorded patch sites via
    *     hk_cmd_buffer_patch_alias_sites(). */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.state.touches_alias_fd = false;
   p_atomic_set(&f.cmd.alias_patched, 0);
   uint32_t *early_word =
      (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *early_word = 0;
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(*early_word != mem_word);
   hk_cmd_note_alias_fd(&f.cmd);
   assert(hk_cmd_alias_scope(&f.cmd));
   hk_cmd_buffer_patch_alias_sites(&f.cmd);
   assert(*early_word == mem_word);

   /* (e) HK_SCOPED_ALIAS_FD=0 (device-wide alias_live > 0) restores full
    *     memory-scoped flush on unrelated CBs. */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.state.touches_alias_fd = false;
   p_atomic_set(&f.dev.alias_live, 1);
   weak_word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *weak_word = 0;
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(*weak_word == mem_word);
   p_atomic_set(&f.dev.alias_live, 0);

   vk_object_base_finish(&fd_buf.vk.base);
   util_dynarray_fini(&f.cmd.alias_sites);
   simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
   simple_mtx_destroy(&f.dev.host_alias.lock);
   fixture_fini(&f);
}

static void
test_agx2_cdm_barrier_tracking_regressions(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
   } agx2_chips[] = {
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G14X, 14},
   };

   VkMemoryBarrier2 ssbo_mb;
   const VkDependencyInfo ssbo_dep = make_ssbo_dep(&ssbo_mb);

   const VkMemoryBarrier2 war_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   const VkDependencyInfo war_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &war_mb,
   };

   const VkMemoryBarrier2 host_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &host_mb,
   };

   const struct agx_grid direct_grid = agx_1d(64);
   const struct agx_grid indirect_grid = {
      .mode = AGX_CDM_MODE_INDIRECT_LOCAL,
      .ptr = UINT64_C(0x100000),
   };
   const struct agx_workgroup wg = agx_workgroup(64, 1, 1);

   /* 1. hk_agx2_shader_uses_images() covers writes_images (lowered image
    *    atomics / MSAA stores), uses_ray_traversal, and linked->b.uses_txf. */
   {
      struct hk_shader s = {0};
      struct hk_linked_shader linked = {0};
      s.info.stage = MESA_SHADER_COMPUTE;
      s.b.info.stage = MESA_SHADER_COMPUTE;
      assert(!hk_agx2_shader_uses_images(&s, &linked));

      s.info.writes_images = true;
      assert(hk_agx2_shader_uses_images(&s, &linked));
      s.info.writes_images = false;

      s.b.info.uses_ray_traversal = true;
      assert(hk_agx2_shader_uses_images(&s, &linked));
      s.b.info.uses_ray_traversal = false;

      linked.b.uses_txf = true;
      assert(hk_agx2_shader_uses_images(&s, &linked));
      linked.b.uses_txf = false;

      s.info.reads_texel_buffers = true;
      assert(hk_agx2_shader_uses_images(&s, &linked));
      s.info.reads_texel_buffers = false;
      assert(!hk_agx2_shader_uses_images(&s, &linked));
   }

   for (unsigned ci = 0; ci < ARRAY_SIZE(agx2_chips); ++ci) {
      struct agx_shader_info pure = make_compute_shader_info(false);
      struct agx_shader_info img = make_compute_shader_info(true);
      struct agx_shader_info ray = make_compute_shader_info(false);
      ray.uses_ray_traversal = true;

      /* 2. hk_cmd_invalidate_compute_state() (called at vkCmdExecuteCommands()
       *    boundary) MUST clear bound compute pipeline/descriptor state while
       *    preserving CDM barrier and image tracking flags. */
      for (unsigned used_cs = 0; used_cs < 2; ++used_cs) {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         f.cmd.used_cs = used_cs != 0;
         f.cmd.state.cs.shader = (struct hk_api_shader *)(uintptr_t)0x1234;
         f.cmd.state.cs.descriptors.generation = 77;
         f.cmd.state.cs.cdm_barrier_pending = true;
         f.cmd.state.cs.cdm_barrier_full_needed = true;
         f.cmd.state.cs.cdm_barrier_war_only = true;
         f.cmd.state.cs.cdm_stream_has_images = true;

         hk_cmd_invalidate_compute_state(&f.cmd);
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         assert(f.cmd.state.cs.cdm_barrier_war_only);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         if (used_cs) {
            assert(f.cmd.state.cs.shader == NULL);
            assert(f.cmd.state.cs.descriptors.generation == 0);
         }
         fixture_fini(&f);
      }

      /* End-to-end: secondary CB ends with image launch + barrier, then
       * hk_cmd_invalidate_compute_state() runs before primary launch; primary
       * MUST still emit the pending 0x1ff barrier rather than dropping it. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         f.cmd.used_cs = true;
         emit_launch(&f, &img);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(f.cmd.state.cs.cdm_barrier_full_needed);

         hk_cmd_invalidate_compute_state(&f.cmd);
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         assert(f.cmd.state.cs.cdm_stream_has_images);

         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
         assert(f.cs.stats.flushes == 1);
         fixture_fini(&f);
      }

      /* 3. End-to-end hk_dispatch_with_local_size(): writes_images (lowered
       *    image atomic with reads_images==false, texture_state_count==0) and
       *    linked->b.uses_txf MUST force 0x1ff and mark cdm_stream_has_images. */
      {
         struct fixture f;
         uint8_t usc_buf[0x4000] = {0};
         uint8_t root_buf[0x4000] = {0};
         uint8_t main_buf[0x4000] = {0};
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         f.dev.dev.shader_base = UINT64_C(0x10000000);
         f.cmd.uploader.usc.map = usc_buf;
         f.cmd.uploader.usc.base = f.dev.dev.shader_base + 0x1000;
         f.cmd.uploader.usc.capacity = sizeof(usc_buf);
         f.cmd.uploader.root.map = root_buf;
         f.cmd.uploader.root.base = UINT64_C(0x20000000);
         f.cmd.uploader.root.capacity = sizeof(root_buf);
         f.cmd.uploader.main.map = main_buf;
         f.cmd.uploader.main.base = UINT64_C(0x30000000);
         f.cmd.uploader.main.capacity = sizeof(main_buf);

         struct hk_linked_shader pure_linked = {.usc.size = 4};
         struct hk_shader pure_s = {0};
         pure_s.info.stage = MESA_SHADER_COMPUTE;
         pure_s.b.info.stage = MESA_SHADER_COMPUTE;
         pure_s.b.info.stats.instrs = 2;
         pure_s.only_linked = &pure_linked;

         struct hk_linked_shader write_linked = {.usc.size = 4};
         struct hk_shader write_img_s = pure_s;
         write_img_s.info.writes_images = true;
         write_img_s.only_linked = &write_linked;

         struct hk_linked_shader txf_linked = {.usc.size = 4, .b.uses_txf = true};
         struct hk_shader txf_s = pure_s;
         txf_s.only_linked = &txf_linked;

         /* writes_images producer -> SSBO barrier -> pure consumer => 0x1ff */
         hk_dispatch_with_local_size(&f.cmd, &f.cs, &write_img_s, direct_grid,
                                     wg);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         void *after_w = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         hk_dispatch_with_local_size(&f.cmd, &f.cs, &pure_s, direct_grid, wg);
         assert(*(uint32_t *)after_w == barrier_record(0x1ffu));
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* pure producer -> SSBO barrier -> linked->b.uses_txf consumer => 0x1ff */
         void *after_p = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         assert(!f.cmd.state.cs.cdm_barrier_full_needed);
         hk_dispatch_with_local_size(&f.cmd, &f.cs, &txf_s, direct_grid, wg);
         assert(*(uint32_t *)after_p == barrier_record(0x1ffu));
         assert(f.cmd.state.cs.cdm_stream_has_images);

         fixture_fini(&f);
      }

      /* 4. Transitive visibility after narrowed 0x170 (pending_ssbo_image_flush):
       *    (a) pure -> SSBO RAW (0x170) -> pure -> img (no 2nd barrier) MUST
       *        materialize 0x1ff before img and clear pending_ssbo_image_flush. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 1);

         void *after_l2 = f.cs.current;
         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cs.stats.flushes == 2);
         fixture_fini(&f);
      }

      /*    (b) pure -> SSBO RAW (0x170) -> pure -> WAR -> img MUST upgrade the
       *        intervening WAR barrier to 0x1ff so L1's writes become visible. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);

         void *after_l2 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
         assert(f.cmd.state.cs.cdm_barrier_war_only);
         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));
         assert(!f.cs.pending_ssbo_image_flush);
         fixture_fini(&f);
      }

      /*    (c) Pure-SSBO chain stays narrowed (0x170 -> 0x170) with no extra
       *        flushes, and ray-traversal consumer flushes 0x1ff. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);

         void *after_l2 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l2 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 2);

         void *after_l3 = f.cs.current;
         emit_launch(&f, &ray);
         assert(*(uint32_t *)after_l3 == barrier_record(0x1ffu));
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         fixture_fini(&f);
      }

      /*    (d) Pure WAR barrier does NOT arm pending_ssbo_image_flush, so an
       *        unrelated following image launch emits no extra barrier. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 1);

         emit_launch(&f, &img);
         assert(f.cs.stats.flushes == 1);
         fixture_fini(&f);
      }

      /*    (e) Indirect pure-SSBO dispatch materializes pending_ssbo_image_flush
       *        (0x1ff before indirect) WITHOUT poisoning cdm_stream_has_images. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);

         void *after_l2 = f.cs.current;
         hk_dispatch_with_usc(&f.dev, &f.cs, &pure, 0x1000, indirect_grid, wg);
         assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* Next direct pure-SSBO barrier still narrows to 0x170. */
         void *after_l3 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l3 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         fixture_fini(&f);
      }

      /*    (f) Sparse override upgrades 0x170 -> 0xfffff so pending_ssbo_image_flush
       *        is not set. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         p_atomic_set(&f.dev.sparse_used, 1);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(!f.cs.pending_ssbo_image_flush);
         fixture_fini(&f);
      }

      /*    (g) Non-current stream (e.g. pre_gfx) launch does not clobber
       *        current_cs.cs barrier tracking flags. */
      {
         struct fixture f;
         uint8_t pre_buf[0x4000] = {0};
         struct hk_cs pre_cs = {0};
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         pre_cs.cmd = &f.cmd;
         pre_cs.type = HK_CS_CDM;
         pre_cs.start = pre_buf;
         pre_cs.current = pre_buf;
         pre_cs.end = pre_buf + sizeof(pre_buf);

         emit_launch(&f, &pure);
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(!f.cmd.state.cs.cdm_barrier_full_needed);
         assert(f.cmd.state.cs.cdm_barrier_war_only);

         f.cmd.current_cs.pre_gfx = &pre_cs;
         struct agx_shader_info sw_vs = {.stage = MESA_SHADER_VERTEX};
         hk_dispatch_with_usc(&f.dev, &pre_cs, &sw_vs, 0x1000, direct_grid, wg);
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(!f.cmd.state.cs.cdm_barrier_full_needed);
         assert(f.cmd.state.cs.cdm_barrier_war_only);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         fixture_fini(&f);
      }

      /* 5. host_barrier on AGX2 closes the open compute stream, marks
       *    cdm_barrier_split, and prevents stream merging across the split. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         list_inithead(&f.cmd.control_streams);
         list_addtail(&f.cs.node, &f.cmd.control_streams);
         emit_launch(&f, &pure);
         assert(hk_cdm_record_pipeline_barrier(&f.cmd, &host_dep));
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         assert(!f.cmd.state.cs.cdm_barrier_war_only);
         assert(f.cs.cdm_barrier_split);

         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
         assert(!f.cmd.state.cs.cdm_barrier_pending);

         uint8_t s2_buf[0x1000] = {0};
         struct hk_cs cs2 = {0};
         cs2.cmd = &f.cmd;
         cs2.type = HK_CS_CDM;
         cs2.start = s2_buf;
         cs2.current = s2_buf + 32;
         cs2.end = s2_buf + sizeof(s2_buf);
         cs2.stats.cmds = 1;
         list_addtail(&cs2.node, &f.cmd.control_streams);
         hk_cmd_buffer_merge_control_streams(&f.cmd);
         assert(list_length(&f.cmd.control_streams) == 2);
         list_del(&cs2.node);
         list_del(&f.cs.node);

         /* FULLCDMBARRIER also marks cdm_barrier_split on AGX2. */
         f.cs.cdm_barrier_split = false;
         f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
         assert(hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         assert(f.cs.cdm_barrier_split);
         fixture_fini(&f);
      }
   }
}

static void
test_agx3_coherent_global_store_xfer_barrier_chip(enum agx_chip chip,
                                                 unsigned gen)
{
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   /* Batched COMMON->COPY_DEST + COPY_DEST->SRV upload barrier. */
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo upload_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };

   struct fixture f;
   fixture_init(&f, chip, gen, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f.dev.dev.params.num_clusters_total = 2;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0x6000157cu;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   /* 1. 16 global-store uploads separated by ALL_COMMANDS/MEMORY_RW ->
    *    COPY/TRANSFER_WRITE barriers keep weak 0x60000160 ordering (clearing
    *    app_dispatch_end) with 0 mid-stream flushes and 1 flush at close. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   for (unsigned i = 0; i < 16; ++i) {
      f.cmd.state.xfer_upload_recording = true;
      f.cmd.state.xfer_global_store_recording = true;
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      f.cs.current = f.stream + 64 + i * 16;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.app_dispatch_end = f.cs.current;
      f.cs.stats.cmds++;
      f.cmd.state.xfer_global_store_recording = false;
      f.cmd.state.xfer_upload_recording = false;

      hk_CmdPipelineBarrier2(cb, &upload_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.overlap_precomp_end == NULL);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
   }
   assert(f.cmd.alias_sites.size > 0);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.pending_xfer_visibility_flush);
   assert(!f.cs.pending_xfer_requires_global_store);

   /* 2. A non-global-store transfer (e.g. PBE copy/fill with
    *    xfer_upload_recording=true, xfer_global_store_recording=false) MUST
    *    materialize pending_xfer_requires_global_store immediately. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   hk_CmdPipelineBarrier2(cb, &upload_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_requires_global_store);

   f.cmd.state.xfer_upload_recording = true;
   f.cmd.state.xfer_global_store_recording = false;
   hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
   f.cmd.state.xfer_upload_recording = false;
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.pending_xfer_visibility_flush);
   assert(!f.cs.pending_xfer_requires_global_store);
   assert(f.cmd.state.cs.cdm_stream_has_images);

   /* 3. Once cdm_stream_has_images is set (e.g. after a PBE write), the same
    *    upload_dep barrier MUST flush immediately instead of staying weak. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   hk_CmdPipelineBarrier2(cb, &upload_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(!f.cs.pending_xfer_requires_global_store);

   /* 4. With active VA aliasing (alias_live > 0), upload_dep MUST flush. */
   p_atomic_set(&f.dev.alias_live, 1);
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   hk_CmdPipelineBarrier2(cb, &upload_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   p_atomic_set(&f.dev.alias_live, 0);

   /* 5. A pure transfer-to-transfer barrier while copy_pending stays open
    *    must keep the weak barrier on cs instead of falling through to a
    *    strong CDM flush. */
   const VkMemoryBarrier2 copy_raw_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   const VkDependencyInfo copy_raw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &copy_raw_mb,
   };
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   f.cmd.copy_pending.batch.count = 1;
   f.cmd.copy_pending.crossed_barrier = false;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   hk_CmdPipelineBarrier2(cb, &copy_raw_dep);
   assert(f.cmd.copy_pending.batch.count == 1);
   assert(f.cmd.copy_pending.crossed_barrier);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_visibility_flush);
   assert(f.cs.pending_xfer_requires_global_store);
   f.cmd.copy_pending.batch.count = 0;
   f.cmd.copy_pending.crossed_barrier = false;

   /* 6. MEMORY_READ stays weak between copies and defers across ALL_COMMANDS
    * via pending_memory_read_flush when no VA alias is live: pure-SSBO
    * dispatches stay weak, while a bound descriptor buffer materializes the
    * strong flush and explicit DESCRIPTOR_BUFFER_READ flushes immediately. */
   agx3_reset_cs_with_weak_barrier(&f);
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   VkMemoryBarrier2 publish = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   const VkDependencyInfo publish_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &publish,
   };
   hk_CmdPipelineBarrier2(cb, &publish_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_requires_global_store);
   assert(!f.cs.pending_memory_read_flush);

   publish.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   hk_CmdPipelineBarrier2(cb, &publish_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_visibility_flush);
   assert(f.cs.pending_xfer_requires_global_store);
   assert(f.cs.pending_memory_read_flush);
   assert(!f.cs.pending_xfer_chain);

   hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_memory_read_flush);

   f.cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
   f.cmd.state.cs.descriptors.buffer_active = 0;
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(!f.cs.pending_xfer_visibility_flush);
   assert(!f.cs.pending_xfer_requires_global_store);
   assert(!f.cs.pending_memory_read_flush);

   agx3_reset_cs_with_weak_barrier(&f);
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   publish.dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
   hk_CmdPipelineBarrier2(cb, &publish_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(!f.cs.pending_xfer_visibility_flush);
   assert(!f.cs.pending_xfer_requires_global_store);
   assert(!f.cs.pending_memory_read_flush);

   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

/* The same coherent global-store transfer deferral on G17P and on M5 (G17C),
 * where every strong flush also has memory scope. */
static void
test_agx3_coherent_global_store_xfer_barrier(void)
{
   test_agx3_coherent_global_store_xfer_barrier_chip(AGX_CHIP_G17P, 16);
   test_agx3_coherent_global_store_xfer_barrier_chip(AGX_CHIP_G17C, 17);
}

static void
test_agx3_tiled_upload_pending_barrier_keep_chip(enum agx_chip chip,
                                                 unsigned gen)
{
   /* Empty-source UNDEFINED -> TRANSFER_DST_OPTIMAL image transitions keep
    * tiled_upload_pending open so consecutive per-texture uploads batch into
    * one dispatch; non-empty source stages or memory barriers drain it. */
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   VkImageMemoryBarrier2 undef_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };

   struct fixture f;
   fixture_init(&f, chip, gen, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   /* 1. Empty-source UNDEFINED -> TRANSFER_DST keeps the batch open without
    *    marking crossed_barrier. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   f.cmd.tiled_upload_pending.count = 1;
   f.cmd.tiled_upload_pending.groups = 4;
   f.cmd.tiled_upload_pending.block_B = 16;
   f.cmd.tiled_upload_pending.single_address_ok = true;
   hk_CmdPipelineBarrier2(cb, &undef_dep);
   assert(f.cmd.tiled_upload_pending.count == 1);
   assert(!f.cmd.tiled_upload_pending.crossed_barrier);
   assert(f.cs.stats.flushes == 0);

   /* 2. A deferrable TRANSFER_DST -> SHADER_READ_ONLY visibility barrier keeps
    *    a single-VA batch open and records its consumer stages/access without
    *    flushing an open global-store upload stream. */
   VkImageMemoryBarrier2 ro_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo ro_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ro_ib,
   };
   hk_CmdPipelineBarrier2(cb, &ro_dep);
   assert(f.cmd.tiled_upload_pending.count == 1);
   assert(f.cmd.tiled_upload_pending.crossed_barrier);
   assert(f.cmd.tiled_upload_pending.crossed_dst_stages ==
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   assert(f.cmd.tiled_upload_pending.crossed_dst_access ==
          VK_ACCESS_2_SHADER_READ_BIT);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_visibility_flush);

   /* 3. A coherent ALL_COMMANDS|COPY -> COPY|COMPUTE|FRAGMENT barrier also
    *    keeps the single-VA batch open and unions consumer stages/access. */
   const VkMemoryBarrier2 coh_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask =
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask =
         VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo coh_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &coh_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };
   hk_CmdPipelineBarrier2(cb, &coh_dep);
   assert(f.cmd.tiled_upload_pending.count == 1);
   assert(f.cmd.tiled_upload_pending.crossed_barrier);
   assert(f.cmd.tiled_upload_pending.crossed_dst_stages ==
          (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
           VK_PIPELINE_STAGE_2_COPY_BIT |
           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
   assert(f.cmd.tiled_upload_pending.crossed_dst_access ==
          (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT));
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_requires_global_store);

   /* 4. The transitions around a copy, all between copy stages, keep the batch
    *    open too, whatever the stream holds: image writes, a strong flush with
    *    no transfer behind it, or, as long as the batch reaches its memory at
    *    the only address, other memory with a second address. */
   VkImageMemoryBarrier2 copy_ib = ro_ib;
   copy_ib.srcAccessMask = 0;
   copy_ib.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
   copy_ib.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   copy_ib.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   copy_ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   const VkDependencyInfo copy_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &copy_ib,
   };
   for (unsigned i = 0; i < 8; ++i) {
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = i & 1;
      if (i & 2)
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
      p_atomic_set(&f.dev.alias_live, i >> 2);
      f.cmd.tiled_upload_pending.crossed_barrier = false;
      f.cmd.tiled_upload_pending.crossed_dst_stages = 0;
      f.cmd.tiled_upload_pending.crossed_dst_access = 0;
      hk_CmdPipelineBarrier2(cb, &copy_dep);
      assert(f.cmd.tiled_upload_pending.count == 1);
      assert(f.cmd.tiled_upload_pending.crossed_barrier);
      assert(f.cmd.tiled_upload_pending.crossed_dst_stages ==
             VK_PIPELINE_STAGE_2_COPY_BIT);
      assert(f.cmd.tiled_upload_pending.crossed_dst_access ==
             VK_ACCESS_2_TRANSFER_WRITE_BIT);
      /* The barrier still orders the stream before the batch. */
      assert(!f.cs.app_dispatch_end && !f.cs.overlap_precomp_end);
   }
   p_atomic_set(&f.dev.alias_live, 0);

   /* Reset fake count cleanly before teardown (avoid flushing NULL table). */
   f.cmd.tiled_upload_pending.count = 0;
   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

/* Batch keeping across barriers on G17P, M5 (G17C), and G18G. */
static void
test_agx3_tiled_upload_pending_barrier_keep(void)
{
   test_agx3_tiled_upload_pending_barrier_keep_chip(AGX_CHIP_G17P, 16);
   test_agx3_tiled_upload_pending_barrier_keep_chip(AGX_CHIP_G17C, 17);

   /* On G18G (agx_chip_cdm_pure_ssbo_weak == false), xfer-only transitions
    * (e.g. UNDEFINED -> TRANSFER_DST and COPY -> COPY) keep
    * tiled_upload_pending open so consecutive tiled uploads batch into one
    * dispatch. */
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   struct fixture f;
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cs.current = f.stream + 64;
   f.cs.stats.cmds = 1;
   f.cs.strong_flush_end = f.cs.current;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   f.cmd.tiled_upload_pending.count = 1;
   f.cmd.tiled_upload_pending.groups = 4;
   f.cmd.tiled_upload_pending.block_B = 16;
   f.cmd.tiled_upload_pending.single_address_ok = true;

   const VkImageMemoryBarrier2 undef_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };
   hk_CmdPipelineBarrier2(cb, &undef_dep);
   assert(f.cmd.tiled_upload_pending.count == 1);
   assert(!f.cmd.tiled_upload_pending.crossed_barrier);

   const VkImageMemoryBarrier2 copy_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo copy_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &copy_ib,
   };
   hk_CmdPipelineBarrier2(cb, &copy_dep);
   assert(f.cmd.tiled_upload_pending.count == 1);
   assert(f.cmd.tiled_upload_pending.crossed_barrier);
   assert(f.cmd.tiled_upload_pending.crossed_dst_stages ==
          VK_PIPELINE_STAGE_2_COPY_BIT);
   assert(f.cmd.tiled_upload_pending.crossed_dst_access ==
          VK_ACCESS_2_TRANSFER_WRITE_BIT);

   f.cmd.tiled_upload_pending.count = 0;
   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

/* Pure-SSBO acceleration-structure build/update barriers stay weak on
 * single-die agx_chip_cdm_pure_ssbo_weak() chips (direct-to-direct AS phases),
 * while indirect launches, ray-traversal shaders, transfers, non-AS meta,
 * dual-die chips, and stream end still materialize a strong CDM visibility
 * flush. */
static void
test_as_build_pure_ssbo_weak_barrier(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned arch;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G17P, 16, 1},
      {AGX_CHIP_G16G, 16, 1},
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17C, 17, 4},
      {AGX_CHIP_G17D, 17, 8},
   };

   /* Mirrors real AS_BUILD API barriers (TOP_OF_PIPE | COMPUTE | AS_BUILD |
    * RT | COPY | CLEAR -> DRAW_INDIRECT | COMPUTE | AS_BUILD | RT | COPY). */
   const VkMemoryBarrier2 as_api_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
   };
   const VkDependencyInfo as_api_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_api_mb,
   };

   /* Pure AS_BUILD -> AS_BUILD barrier without COMPUTE_SHADER_BIT. */
   const VkMemoryBarrier2 as_only_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
   };
   const VkDependencyInfo as_only_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_only_mb,
   };

   /* Non-empty endpoint stages (BOTTOM_OF_PIPE in src, TOP_OF_PIPE in dst)
    * MUST still be rejected by pure_ssbo_weak. */
   VkMemoryBarrier2 bad_src_mb = as_only_mb;
   bad_src_mb.srcStageMask |= VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   const VkDependencyInfo bad_src_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bad_src_mb,
   };
   VkMemoryBarrier2 bad_dst_mb = as_only_mb;
   bad_dst_mb.dstStageMask |= VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   const VkDependencyInfo bad_dst_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bad_dst_mb,
   };

   struct hk_shader pure_as_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
   };
   struct hk_shader rq_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader img_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.writes_images = true,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;
      fixture_init(&f, chips[i].chip, chips[i].arch, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      util_dynarray_init(&f.cmd.alias_sites, NULL);
      f.dev.dev.params.num_clusters_total = chips[i].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      const bool weak_chip = agx_chip_cdm_pure_ssbo_weak(chips[i].chip);

      /* 1. Pure-SSBO compute shader inside as_build_recording meta does not
       *    force an SSBO flush; non-AS meta, xfer_depth, ray traversal, and
       *    image writers still force a flush. */
      f.cmd.in_meta = true;
      f.cmd.state.as_build_recording = true;
      f.cmd.sync.xfer_depth = 0;
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_as_cs, NULL));
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_cs, NULL));
      assert(hk_agx3_shader_writes_images_for_cdm(&f.cmd, &img_cs));
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_cs, NULL));
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      f.cmd.sync.xfer_depth = 1;
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_as_cs, NULL));
      f.cmd.sync.xfer_depth = 0;
      f.cmd.state.as_build_recording = false;
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_as_cs, NULL));

      /* 2. Internal and API AS_BUILD barriers stay weak on single-die
       *    pure_ssbo_weak chips and flush on dual-die G17D. */
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.cmd.in_meta = true;
      f.cmd.state.as_build_recording = true;
      f.cs.as_build = true;
      hk_CmdPipelineBarrier2(cb, &as_api_dep);
      if (weak_chip) {
         assert(f.cs.stats.flushes == 0 && f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);

         /* Follow-up direct pure-SSBO AS dispatch stays weak. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 0 && f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);

         /* Next pure AS_BUILD -> AS_BUILD barrier also stays weak. */
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &as_only_dep);
         assert(f.cs.stats.flushes == 0 && f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);

         /* Stream end materializes the strong visibility flush for consumers. */
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* 3. Indirect AS dispatch (needs_flush=true) materializes the flush once
       *    at the phase boundary; subsequent indirect and direct dispatches
       *    (e.g. batched STAGE_NODE -> SAVE_PLAN -> STAGE_ENVELOPE) emit no
       *    further flushes. */
      if (weak_chip) {
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.in_meta = true;
         f.cmd.state.as_build_recording = true;
         f.cs.as_build = true;
         hk_CmdPipelineBarrier2(cb, &as_only_dep);
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 1 && !f.cs.pending_ssbo_image_flush);
      }

      /* 4. BOTTOM_OF_PIPE in src and TOP_OF_PIPE in dst still flush immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.as_build = true;
      hk_CmdPipelineBarrier2(cb, &bad_src_dep);
      assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);

      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.as_build = true;
      hk_CmdPipelineBarrier2(cb, &bad_dst_dep);
      assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);

      /* 5. Unflushed transfer write in the AS stream still flushes immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.as_build = true;
      f.cs.has_unflushed_xfer_write = true;
      hk_CmdPipelineBarrier2(cb, &as_api_dep);
      assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.has_unflushed_xfer_write);

      f.dev.host_alias.dynamic = false;
      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

/* FS2CS CDM stream barriers on M5:
 * - Pure WAR / execution-only barriers keep the weak ordering barrier (no
 *   strong cache flush) while clearing app_dispatch_end.
 * - Real RAW (COLOR_ATTACHMENT_WRITE -> SHADER_READ) barriers MUST emit a
 *   strong visibility flush and clear fs2cs_dirty_att_bloom.
 * - Disjoint attachment-only image barriers on a pure FS2CS stream skip the
 *   strong flush while retaining fs2cs_dirty_att_bloom; overlapping attachment
 *   barriers emit the strong flush. */
static void
test_fs2cs_stream_war_and_disjoint_att_barriers_for_chip(enum agx_chip chip,
                                                         unsigned arch_gen)
{
   struct fixture f;
   fixture_init(&f, chip, arch_gen, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 2;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct hk_image img_a = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_IMAGE},
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      },
      .plane_count = 1,
      .planes = {{.addr = 0x1000000}},
   };
   struct hk_image img_b = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_IMAGE},
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      },
      .plane_count = 1,
      .planes = {{.addr = 0x2000000}},
   };
   const uint64_t bloom_a = hk_image_att_bloom_cmd(&f.cmd, &img_a.vk);
   const uint64_t bloom_b = hk_image_att_bloom_cmd(&f.cmd, &img_b.vk);
   assert(bloom_a && bloom_b && bloom_a != bloom_b);

   /* 1. Pure WAR barrier (FRAGMENT_SHADER/SHADER_READ -> COLOR_ATTACHMENT_WRITE):
    *    keeps weak barrier, clears app_dispatch_end, zero strong flushes. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_GFX;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.fs2cs_dirty_att_bloom = bloom_a;
   const VkImageMemoryBarrier2 war_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo war_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &war_ib,
   };
   hk_CmdPipelineBarrier2(cb, &war_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.strong_flush_end == NULL);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.fs2cs_dirty_att_bloom == bloom_a);

   /* 2. RAW barrier (COLOR_ATTACHMENT_WRITE -> SHADER_READ): MUST emit strong
    *    visibility flush and clear fs2cs_dirty_att_bloom (must NOT be ignored
    *    as a VDM-only stage). */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_GFX;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.fs2cs_dirty_att_bloom = bloom_a;
   const VkImageMemoryBarrier2 raw_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = hk_image_to_handle(&img_a),
   };
   const VkDependencyInfo raw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &raw_ib,
   };
   hk_CmdPipelineBarrier2(cb, &raw_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.fs2cs_dirty_att_bloom == 0);

   /* 3. Disjoint attachment-only WAW barrier on img_b while only img_a is
    *    dirty in the pure FS2CS stream skips the strong flush; matching img_a
    *    emits the strong flush. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_GFX;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.fs2cs_dirty_att_bloom = bloom_a;
   const VkImageMemoryBarrier2 disj_att_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo disj_att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &disj_att_ib,
   };
   hk_CmdPipelineBarrier2(cb, &disj_att_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.fs2cs_dirty_att_bloom == bloom_a);

   VkImageMemoryBarrier2 match_att_ib = disj_att_ib;
   match_att_ib.image = hk_image_to_handle(&img_a);
   const VkDependencyInfo match_att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &match_att_ib,
   };
   hk_CmdPipelineBarrier2(cb, &match_att_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.fs2cs_dirty_att_bloom == 0);

   fixture_fini(&f);
}

static void
test_fs2cs_stream_war_and_disjoint_att_barriers(void)
{
   test_fs2cs_stream_war_and_disjoint_att_barriers_for_chip(AGX_CHIP_G17S, 17);
   test_fs2cs_stream_war_and_disjoint_att_barriers_for_chip(AGX_CHIP_G17P, 16);
}

/* What a full-screen pass that joins the stream does around its launch
 * (hk_fs2cs_execute_pending()). Returns whether it could overlap the launch
 * before it. */
static bool
fs2cs_join(struct fixture *f, const struct hk_cs *render, bool overlaps)
{
   const bool deferred =
      hk_fs2cs_order_in_stream(&f->cmd, render, &f->cs, overlaps);
   const void *const last_flush = f->cs.strong_flush_end;
   hk_agx3_prepare_cdm_dispatch_ex(&f->cmd, &f->cs, true, true);
   const bool overlapped = f->cs.app_dispatch_end == f->cs.current;
   f->cs.current = (uint8_t *)f->cs.current + (overlapped ? 48 : 64);
   f->cs.weak_barrier_end = f->cs.current;
   f->cs.app_dispatch_end = f->cs.current;
   f->cs.stats.cmds++;
   f->cs.fs2cs_flushed = false;
   if (deferred && f->cs.strong_flush_end == last_flush)
      f->cs.pending_att_flush = true;
   return overlapped;
}

/* A global barrier from color attachment output to color attachment output
 * between passes of an open compute stream orders only passes that share
 * attachment memory. It emits nothing until such a pass, or anything else
 * that could depend on it, follows. */
static void
test_fs2cs_deferred_att_barrier_for_chip(enum agx_chip chip, unsigned arch_gen)
{
   struct fixture f;
   fixture_init(&f, chip, arch_gen, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 2;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   /* The render a pass replaces waits for the stream, as the barrier's cut
    * makes it. */
   struct hk_cs render = {.type = HK_CS_VDM};
   render.sync.dep[HK_SYNC_CDM].cut = &f.cs;

   const VkMemoryBarrier2 att_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_mb,
   };

#define RESET()                                                                \
   do {                                                                        \
      agx3_reset_cs_with_weak_barrier(&f);                                     \
      f.cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE;                          \
      f.cmd.state.cs.cdm_stream_has_images = true;                             \
      memset(f.cmd.sync.req, 0, sizeof(f.cmd.sync.req));                       \
   } while (0)
#define DEFER()                                                                \
   do {                                                                        \
      hk_CmdPipelineBarrier2(cb, &att_dep);                                    \
      assert(f.cs.pending_att_flush && !f.cs.unflushed_cut);                   \
      assert(f.cs.stats.flushes == 0 && !f.cs.strong_flush_end);               \
   } while (0)
#define FLUSHED()                                                              \
   (f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current &&        \
    !f.cs.pending_att_flush && !f.cs.app_dispatch_end)

   /* 1. Passes on other attachments overlap across any number of barriers. */
   RESET();
   for (unsigned i = 0; i < 5; ++i) {
      DEFER();
      assert(fs2cs_join(&f, &render, false));
      assert(f.cs.pending_att_flush && f.cs.stats.flushes == 0);
   }

   /* 2. A pass on the same attachment memory flushes, also when a pass on
    *    other memory came in between. */
   RESET();
   DEFER();
   assert(!fs2cs_join(&f, &render, true));
   assert(f.cs.stats.flushes == 1 && !f.cs.pending_att_flush);

   RESET();
   DEFER();
   assert(fs2cs_join(&f, &render, false));
   assert(!fs2cs_join(&f, &render, true));
   assert(f.cs.stats.flushes == 1 && !f.cs.pending_att_flush);

   /* 3. Any other launch flushes. */
   RESET();
   DEFER();
   hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
   assert(FLUSHED());

   /* 4. A read of the attachment in a shader flushes, and so does every
    *    dependency that may only continue the chain: no source access, no
    *    access at all, or other stages. */
   const VkMemoryBarrier2 next[] = {
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(next); ++i) {
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &next[i],
      };
      RESET();
      DEFER();
      assert(fs2cs_join(&f, &render, false));
      hk_CmdPipelineBarrier2(cb, &dep);
      assert(FLUSHED());

      /* The same dependency with no deferral before it. */
      RESET();
      hk_CmdPipelineBarrier2(cb, &dep);
      assert(!f.cs.pending_att_flush);
   }

   /* 5. One dependency with a second, wider barrier is not deferred. */
   const VkMemoryBarrier2 two[] = {att_mb, next[0]};
   const VkDependencyInfo two_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 2,
      .pMemoryBarriers = two,
   };
   RESET();
   hk_CmdPipelineBarrier2(cb, &two_dep);
   assert(FLUSHED());

   /* 6. The end of the stream flushes for renders and later submissions. */
   RESET();
   DEFER();
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
   assert(!f.cs.pending_att_flush);

   /* 7. Work another deferral left unflushed keeps the flush: this barrier
    *    may be the first record to cover it. */
   for (unsigned i = 0; i < 5; ++i) {
      RESET();
      if (i == 0)
         f.cs.pending_ssbo_image_flush = true;
      else if (i == 1)
         f.cs.has_unflushed_xfer_write = true;
      else if (i == 2)
         f.cs.pending_xfer_visibility_flush = true;
      else if (i == 3)
         f.cs.pending_indirect_arg_flush = true;
      else
         f.cs.unflushed_cut = true;
      hk_CmdPipelineBarrier2(cb, &att_dep);
      assert(FLUSHED());
   }

   /* 8. A dependency of the driver's own on this stream, recorded after the
    *    deferral, makes the next pass flush whatever it writes. */
   RESET();
   DEFER();
   hk_sync_after_stream(&f.cmd, &f.cs, HK_SYNC_GFX_FRAG);
   assert(f.cs.unflushed_cut);
   assert(!fs2cs_join(&f, &render, false));
   assert(f.cs.stats.flushes == 1 && !f.cs.pending_att_flush);

   /* 9. A stream without full-screen passes is not deferred. */
   RESET();
   f.cs.sync.kind = HK_SYNC_COMPUTE;
   hk_CmdPipelineBarrier2(cb, &att_dep);
   assert(!f.cs.pending_att_flush);

   /* 10. An ordering record kept for an earlier dependency stays: the barrier
    *     must not let the next pass drop it. */
   RESET();
   f.cs.app_dispatch_end = NULL;
   DEFER();
   assert(!f.cs.app_dispatch_end);
   assert(!fs2cs_join(&f, &render, false));

   /* 11. The same dependency inside a render pass orders what the pass does
    *     next, which is not a pass that joins the stream: it flushes. */
   RESET();
   DEFER();
   f.cmd.sync.in_pass = true;
   hk_CmdPipelineBarrier2(cb, &att_dep);
   f.cmd.sync.in_pass = false;
   assert(FLUSHED());

   /* 12. An event may carry the dependency on to any later wait, and a wait
    *     may chain from it. */
   struct hk_event event = {.addr = 0x100000};
   vk_object_base_init(&f.dev.vk, &event.base, VK_OBJECT_TYPE_EVENT);
   RESET();
   DEFER();
   /* Record the dependency only, not the write of the event's status. */
   static uint8_t event_stream[0x8000];
   f.cmd.uploader.streams.map = event_stream;
   f.cmd.uploader.streams.base = UINT64_C(0x200000);
   f.cmd.uploader.streams.capacity = sizeof(event_stream);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
   hk_CmdSetEvent2(cb, hk_event_to_handle(&event), &att_dep);
   f.cmd.vk.record_result = VK_SUCCESS;
   assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end);
   assert(!f.cs.pending_att_flush);
   list_del(&f.cs.node);
   destroy_all_control_streams(&f.cmd);
   memset(&f.cmd.uploader.streams, 0, sizeof(f.cmd.uploader.streams));
   f.cmd.current_cs.cs = &f.cs;

   RESET();
   DEFER();
   hk_CmdWaitEvents2(cb, 0, NULL, NULL);
   assert(FLUSHED());

   /* 13. A stream another one was appended to holds launches this stream's
    *     state does not describe: no deferral until a strong flush. */
   RESET();
   struct hk_cs tail = f.cs;
   uint8_t tail_stream[AGX3_CDM_BARRIER_SIZE] = {0};
   tail.start = tail_stream;
   tail.current = tail_stream + sizeof(tail_stream);
   tail.end = tail.current;
   tail.weak_barrier_end = tail.current;
   tail.strong_flush_end = NULL;
   tail.app_dispatch_end = NULL;
   assert(hk_cs_merge_cdm_until(&f.cs, &tail, tail.current));
   assert(f.cs.unflushed_cut && !f.cs.pending_att_flush);
   f.cs.stats.flushes = 0;
   hk_CmdPipelineBarrier2(cb, &att_dep);
   assert(FLUSHED() && !f.cs.unflushed_cut);

   /* 14. Memory that gets a second address after the deferral, which the
    *     comparison of addresses cannot see: the next pass flushes. */
   RESET();
   DEFER();
   f.dev.host_alias.dynamic = true;
   f.cmd.state.touches_alias_fd = true;
   assert(hk_cmd_alias_scope(&f.cmd));
   assert(!fs2cs_join(&f, &render, false));
   assert(f.cs.stats.flushes == 1 && !f.cs.pending_att_flush);
   f.dev.host_alias.dynamic = false;
   f.cmd.state.touches_alias_fd = false;

   /* 15. Combined color + depth/stencil attachment-only global barriers (e.g.
    *     vkd3d-proton post-renderpass barriers) also defer on FS2CS streams
    *     and still flush on overlapping attachments or non-attachment work. */
   const VkMemoryBarrier2 color_ds_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo color_ds_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &color_ds_mb,
   };
   RESET();
   hk_CmdPipelineBarrier2(cb, &color_ds_dep);
   assert(f.cs.pending_att_flush && !f.cs.unflushed_cut);
   assert(f.cs.stats.flushes == 0 && !f.cs.strong_flush_end);
   assert(fs2cs_join(&f, &render, false));
   assert(f.cs.pending_att_flush && f.cs.stats.flushes == 0);
   assert(!fs2cs_join(&f, &render, true));
   assert(f.cs.stats.flushes == 1 && !f.cs.pending_att_flush);

#undef FLUSHED
#undef DEFER
#undef RESET
   fixture_fini(&f);
}

static void
test_fs2cs_deferred_att_barrier(void)
{
   test_fs2cs_deferred_att_barrier_for_chip(AGX_CHIP_G17S, 17);
   test_fs2cs_deferred_att_barrier_for_chip(AGX_CHIP_G17C, 17);
   test_fs2cs_deferred_att_barrier_for_chip(AGX_CHIP_G17P, 16);
}

/* The images of the tests below, all in memory of their own. */
struct fs2cs_images {
   struct hk_image image[40];
};

static void
fs2cs_images_init(struct fs2cs_images *t)
{
   memset(t, 0, sizeof(*t));
   for (unsigned i = 0; i < ARRAY_SIZE(t->image); ++i) {
      t->image[i] = (struct hk_image){
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
         },
         .plane_count = 1,
         .planes = {{.addr = UINT64_C(0x1000000) * (i + 1)}},
      };
   }
}

/* What writing image descriptors leaves in a set. */
static void
fs2cs_set_images(struct hk_descriptor_set *set,
                 const struct hk_image *const *images, unsigned count)
{
   set->gfx_img_view_bloom = 0;
   for (unsigned i = 0; i < count; ++i) {
      set->gfx_img_view_bloom |= hk_sync_image_bloom(images[i]->planes[0].addr);
      if (i < ARRAY_SIZE(set->gfx_att_imgs))
         set->gfx_att_imgs[i] = &images[i]->vk;
   }
   set->gfx_att_img_count = MIN2(count, ARRAY_SIZE(set->gfx_att_imgs) + 1);
}

/* Begin a pass that writes one image, in a layout for attachments alone or in
 * one that shaders can read too. */
static void
fs2cs_target(struct fixture *f, const struct hk_image *target)
{
   const uint64_t addr = target->planes[0].addr;
   f->cmd.sync.pass_fp_count = 0;
   f->cmd.sync.pass_fp_exact = true;
   hk_sync_pass_footprint_va_layout(
      &f->cmd, &target->vk, 0, 0, 1, 64, 64, (VkRect2D){.extent = {64, 64}},
      false, false, true,
      (target->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0,
      !f->fs2cs_att_layout, addr, addr + 0x10000);
}

/* A full-screen pass that writes one image and reads what is bound, if its
 * shaders read images. No earlier pass of these tests wrote the same image.
 * Returns whether it could overlap the pass before it. */
static bool
fs2cs_pass(struct fixture *f, const struct hk_cs *render,
           const struct hk_image *target, const struct hk_shader *vs,
           const struct hk_shader *fs)
{
   fs2cs_target(f, target);
   const bool overlapped = fs2cs_join(f, render, false);
   hk_fs2cs_note_reads(&f->cmd, &f->cs, vs, fs);
   return overlapped;
}

/* A barrier from color attachment output to color attachment output also covers
 * the shaders of earlier passes: a pass that writes an image one of them may
 * read waits for it, and passes on unrelated images still overlap. */
static void
test_fs2cs_att_barrier_orders_reads_for_chip(enum agx_chip chip,
                                             unsigned arch_gen)
{
   struct fixture f;
   fixture_init(&f, chip, arch_gen, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 2;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   /* The render a pass replaces waits for the stream once a barrier was
    * recorded after its work. */
   struct hk_cs render = {.type = HK_CS_VDM};

   static struct fs2cs_images t;
   fs2cs_images_init(&t);
   const struct hk_image *const w = &t.image[0], *const x = &t.image[1],
                         *const y = &t.image[2], *const z = &t.image[3];

   struct hk_shader *plain = calloc(1, sizeof(*plain));
   struct hk_shader *reads = calloc(1, sizeof(*reads));
   struct hk_descriptor_set_layout *layout = calloc(1, sizeof(*layout));
   struct hk_descriptor_set *set = calloc(1, sizeof(*set));
   struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
   assert(plain && reads && layout && set && push);
   reads->info.reads_images = true;
   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;

   const VkMemoryBarrier2 att_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_mb,
   };

/* Pass A writes X, and set 0 holds W alone. */
#define RESET()                                                                \
   do {                                                                        \
      agx3_reset_cs_with_weak_barrier(&f);                                     \
      f.cs.sync.kind = HK_SYNC_GFX;                                            \
      render.sync.dep[HK_SYNC_CDM].cut = NULL;                                 \
      f.cmd.state.cs.cdm_stream_has_images = true;                             \
      memset(f.cmd.sync.req, 0, sizeof(f.cmd.sync.req));                       \
      memset(layout, 0, sizeof(*layout));                                      \
      memset(set, 0, sizeof(*set));                                            \
      memset(push, 0, sizeof(*push));                                          \
      set->layout = layout;                                                    \
      fs2cs_set_images(set, &w, 1);                                            \
      desc->sets[0] = set;                                                     \
      desc->push[0] = NULL;                                                    \
      desc->bound_sets_mask = BITFIELD_BIT(0);                                 \
      desc->push_active = 0;                                                   \
      desc->buffer_active = 0;                                                 \
      f.fs2cs_att_layout = false;                                              \
      f.cmd.state.gfx.render.color_att_count = 0;                              \
   } while (0)
#define BARRIER()                                                              \
   do {                                                                        \
      hk_CmdPipelineBarrier2(cb, &att_dep);                                    \
      assert(f.cs.pending_att_flush);                                          \
      render.sync.dep[HK_SYNC_CDM].cut = &f.cs;                                \
   } while (0)
/* The next pass begins with the transition of its attachment. */
#define INITIAL_TRANSITION()                                                   \
   do {                                                                        \
      f.fs2cs_att_layout = true;                                               \
      f.cmd.state.gfx.render.color_att_count = 1;                              \
      f.cmd.state.gfx.render.color_att[0].initial_transition = true;           \
   } while (0)
/* Pass C ran ordered behind Pass B's weak ordering record (0x60000160) on
 * single-die AGX3 without emitting a strong cache flush, while preserving the
 * deferred attachment dependency for earlier unflushed writes on other
 * attachments and clearing the drained read tracking. */
#define ORDERED(target)                                                        \
   (!fs2cs_pass(&f, &render, target, NULL, plain) &&                           \
    f.cs.stats.flushes == 0 && f.cs.pending_att_flush &&                       \
    !f.cs.fs2cs_reads.bloom && !f.cs.fs2cs_reads.count)
#define OVERLAPS(target)                                                       \
   (fs2cs_pass(&f, &render, target, NULL, plain) && f.cs.stats.flushes == 0 && \
    f.cs.pending_att_flush)

   /* 1. Pass B samples W and writes Z, then the barrier, then pass C writes
    *    W. A vertex shader that reads W is ordered the same way. */
   RESET();
   assert(fs2cs_pass(&f, &render, z, NULL, reads));
   BARRIER();
   assert(ORDERED(w));

   RESET();
   assert(fs2cs_pass(&f, &render, z, reads, plain));
   BARRIER();
   assert(ORDERED(w));

   /*    In a layout no shader can read, W had a transition after pass B, and
    *    the image barrier for that orders the two. A transition that comes
    *    with pass C has only this barrier. */
   RESET();
   assert(fs2cs_pass(&f, &render, z, NULL, reads));
   BARRIER();
   f.fs2cs_att_layout = true;
   assert(OVERLAPS(w));

   RESET();
   assert(fs2cs_pass(&f, &render, z, NULL, reads));
   BARRIER();
   INITIAL_TRANSITION();
   assert(ORDERED(w));

   /* 2. Pass C writes Y instead: it overlaps, and so do any number of further
    *    passes and barriers, until one writes W. */
   RESET();
   assert(fs2cs_pass(&f, &render, z, NULL, reads));
   for (unsigned i = 0; i < 16; ++i) {
      BARRIER();
      assert(OVERLAPS(&t.image[4 + i]));
   }
   BARRIER();
   assert(OVERLAPS(y));
   BARRIER();
   assert(ORDERED(w));

   /* 3. Every pass of a chain samples one image and writes another. */
   RESET();
   for (unsigned i = 0; i < 8; ++i) {
      const struct hk_image *sampled = &t.image[4 + 2 * i];
      fs2cs_set_images(set, &sampled, 1);
      assert(fs2cs_pass(&f, &render, &t.image[5 + 2 * i], NULL, reads));
      assert(f.cs.stats.flushes == 0);
      BARRIER();
   }
   assert(OVERLAPS(y));
   BARRIER();
   assert(ORDERED(&t.image[4 + 2 * 3]));

   /* 4. No barrier, or shaders that read no image: nothing to order. */
   RESET();
   assert(fs2cs_pass(&f, &render, z, NULL, reads));
   assert(fs2cs_pass(&f, &render, w, NULL, plain) && f.cs.stats.flushes == 0);

   RESET();
   assert(fs2cs_pass(&f, &render, z, plain, plain));
   BARRIER();
   assert(OVERLAPS(w));

   /* 5. A strong flush between the read and the barrier orders both. */
   RESET();
   assert(fs2cs_pass(&f, &render, z, NULL, reads));
   hk_ensure_cs_has_space(&f.cmd, &f.cs, AGX3_CDM_BARRIER_SIZE);
   hk_cdm_visibility_flush(&f.dev, &f.cs, false);
   assert(!f.cs.fs2cs_reads.bloom && !f.cs.fs2cs_reads.count);
   f.cs.stats.flushes = 0;
   fs2cs_pass(&f, &render, z, NULL, plain);
   BARRIER();
   assert(OVERLAPS(w));

   /* 6. Reads through descriptors whose images are not known may be of W: a
    *    descriptor buffer, a set that may change after it is bound, one with a
    *    descriptor that could not be tracked, no set where one is due, and the
    *    driver's own passes. An image that no shader can read, in its layout or
    *    at all, stays free, unless its transition comes with the pass. */
   const struct {
      bool sampled_usage, att_layout, initial_transition, ordered;
   } targets[] = {
      {true, false, false, true},   {true, true, false, false},
      {true, true, true, true},     {false, false, false, false},
      {false, true, false, false},  {false, true, true, true},
   };
   for (unsigned i = 0; i < 7; ++i) {
      for (unsigned j = 0; j < ARRAY_SIZE(targets); ++j) {
         RESET();
         fs2cs_set_images(set, &x, 1);
         if (i == 0)
            desc->buffer_active = BITFIELD_BIT(1);
         else if (i == 1)
            layout->has_uab_gfx_images = true;
         else if (i == 2)
            set->gfx_img_view_unsafe = true;
         else if (i == 3)
            set->layout = NULL;
         else if (i == 4)
            desc->sets[0] = NULL;
         else if (i == 5)
            desc->push_active = BITFIELD_BIT(1);
         else
            f.cmd.in_meta = true;
         assert(fs2cs_pass(&f, &render, z, NULL, reads));
         f.cmd.in_meta = false;
         assert(f.cs.fs2cs_reads.bloom == UINT64_MAX);
         BARRIER();
         struct hk_image target = *w;
         if (!targets[j].sampled_usage)
            target.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
         f.fs2cs_att_layout = targets[j].att_layout;
         if (targets[j].initial_transition)
            INITIAL_TRANSITION();
         if (targets[j].ordered)
            assert(ORDERED(&target));
         else
            assert(OVERLAPS(&target));
      }
   }

   /* 7. The bloom alone decides once a set, or the passes of the stream
    *    together, read more images than are kept: an image whose bit another
    *    one set is ordered too. Without that many, the images decide. */
   const uint64_t bit = hk_sync_image_bloom(w->planes[0].addr);
   struct hk_image twin = *w;
   do {
      twin.planes[0].addr += UINT64_C(0x100000000);
   } while (hk_sync_image_bloom(twin.planes[0].addr) != bit);

   RESET();
   assert(fs2cs_pass(&f, &render, z, NULL, reads));
   BARRIER();
   assert(OVERLAPS(&twin));
   BARRIER();
   assert(ORDERED(w));

   const struct hk_image *many[ARRAY_SIZE(set->gfx_att_imgs) + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(many); ++i)
      many[i] = i + 1 < ARRAY_SIZE(many) ? &t.image[4 + i] : w;
   for (unsigned i = 0; i < 2; ++i) {
      RESET();
      fs2cs_set_images(set, many, ARRAY_SIZE(many));
      assert(set->gfx_att_img_count > ARRAY_SIZE(set->gfx_att_imgs));
      assert(fs2cs_pass(&f, &render, z, NULL, reads));
      BARRIER();
      assert(ORDERED(i ? &twin : w));
   }

   for (unsigned i = 0; i < 2; ++i) {
      RESET();
      for (unsigned j = 0; j <= ARRAY_SIZE(f.cs.fs2cs_reads.images); ++j) {
         const struct hk_image *sampled =
            j < ARRAY_SIZE(f.cs.fs2cs_reads.images) ? &t.image[4 + j] : w;
         fs2cs_set_images(set, &sampled, 1);
         assert(fs2cs_pass(&f, &render, z, NULL, reads));
      }
      assert(f.cs.fs2cs_reads.count > ARRAY_SIZE(f.cs.fs2cs_reads.images));
      BARRIER();
      assert(ORDERED(i ? &twin : w));
   }

   /* 8. Push descriptors, beside a set of other images. */
   for (unsigned i = 0; i < 3; ++i) {
      RESET();
      fs2cs_set_images(set, &x, 1);
      push->gfx_img_view_bloom = bit;
      push->gfx_att_imgs[0] = &w->vk;
      push->gfx_att_img_count = 1;
      push->gfx_img_view_unsafe = i == 2;
      desc->push[1] = push;
      desc->push_active = BITFIELD_BIT(1);
      assert(fs2cs_pass(&f, &render, z, NULL, reads));
      BARRIER();
      if (i == 0)
         assert(OVERLAPS(y));
      else
         assert(ORDERED(i == 1 ? w : y));
   }

   /* 9. An attachment whose memory is not known exactly may share it with an
    *    image an earlier pass read, whatever its own layout. */
   for (unsigned i = 0; i < 2; ++i) {
      RESET();
      assert(fs2cs_pass(&f, &render, z, NULL, reads));
      BARRIER();
      f.fs2cs_att_layout = i == 1;
      fs2cs_target(&f, y);
      hk_sync_pass_footprint_inexact(&f.cmd);
      assert(!fs2cs_join(&f, &render, false) && f.cs.stats.flushes == 1);
   }

   /* 10. The reads of a stream that was appended are not merged. */
   RESET();
   struct hk_cs tail = f.cs;
   uint8_t tail_stream[AGX3_CDM_BARRIER_SIZE] = {0};
   tail.start = tail_stream;
   tail.current = tail_stream + sizeof(tail_stream);
   tail.end = tail.current;
   tail.weak_barrier_end = tail.current;
   assert(hk_cs_merge_cdm_until(&f.cs, &tail, tail.current));
   assert(f.cs.fs2cs_reads.bloom == UINT64_MAX);

#undef OVERLAPS
#undef ORDERED
#undef INITIAL_TRANSITION
#undef BARRIER
#undef RESET
   free(push);
   free(set);
   free(layout);
   free(reads);
   free(plain);
   fixture_fini(&f);
}

/* On AGX2 nothing orders consecutive passes but a flush, and an attachment
 * dependency on images that no pass of the stream wrote gets none. It still
 * orders what these passes read, whatever image it names. */
static void
test_fs2cs_disjoint_att_barrier_orders_reads_agx2(enum agx_chip chip,
                                                  unsigned arch_gen)
{
   struct fixture f;
   fixture_init(&f, chip, arch_gen, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 1;

   struct hk_cs render = {.type = HK_CS_VDM};
   static struct fs2cs_images t;
   fs2cs_images_init(&t);
   const struct hk_image *const w = &t.image[0], *const x = &t.image[1],
                         *const y = &t.image[2], *const z = &t.image[3],
                         *const other = &t.image[4];

   struct hk_shader *reads = calloc(1, sizeof(*reads));
   struct hk_descriptor_set_layout *layout = calloc(1, sizeof(*layout));
   struct hk_descriptor_set *set = calloc(1, sizeof(*set));
   assert(reads && layout && set);
   reads->info.reads_images = true;
   set->layout = layout;
   fs2cs_set_images(set, &w, 1);
   f.cmd.state.gfx.descriptors.sets[0] = set;
   f.cmd.state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);

   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = hk_image_to_handle((struct hk_image *)other),
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };

   /* An image that no shader can read. */
   struct hk_image bare = *w;
   bare.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

   /* Pass A writes X, pass B samples W and writes Z, then the barrier. Pass C
    * writes W, or Y, or writes W without the barrier. The barrier can be the
    * transition of W, so an attachment layout tells nothing here (4). If what
    * pass B reads is not known (5), it can be an image that is bound to the
    * memory of the target after recording, but not otherwise (6). */
   for (unsigned i = 0; i < 7; ++i) {
      struct agx_shader_info info = make_compute_shader_info(true);
      f.fs2cs_att_layout = i >= 4;
      layout->has_uab_gfx_images = i == 5;
      f.cs.current = f.stream;
      f.cs.strong_flush_end = NULL;
      f.cs.cdm_flush_pending = false;
      f.cs.stats.cmds = f.cs.stats.flushes = 0;
      memset(&f.cmd.state.cs, 0, sizeof(f.cmd.state.cs));
      f.cs.sync.kind = HK_SYNC_GFX;

      emit_launch(&f, &info);
      emit_launch(&f, &info);
      f.cs.fs2cs_dirty_att_bloom = hk_image_att_bloom_cmd(&f.cmd, &x->vk) |
                                   hk_image_att_bloom_cmd(&f.cmd, &z->vk);
      hk_fs2cs_note_reads(&f.cmd, &f.cs, NULL, reads);
      const unsigned flushes = f.cs.stats.flushes;

      if (i != 2)
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
      assert(!f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cs.pending_att_read_order == (i != 2));
      if (i == 3) {
         /* A pass on another image in between changes nothing. */
         fs2cs_target(&f, y);
         hk_fs2cs_order_in_stream(&f.cmd, &render, &f.cs, false);
         emit_launch(&f, &info);
         assert(f.cs.stats.flushes == flushes);
      }
      fs2cs_target(&f, i == 1 ? y : i >= 5 ? &bare : w);
      assert(!hk_fs2cs_order_in_stream(&f.cmd, &render, &f.cs, false));
      const bool ordered = i == 0 || (i >= 3 && i <= 5);
      assert(f.cs.stats.flushes == flushes + ordered);
      assert(!ordered || (f.cs.current == f.cs.strong_flush_end &&
                          !f.cs.pending_att_read_order &&
                          !f.cs.fs2cs_reads.bloom));
      emit_launch(&f, &info);

      hk_ensure_cs_has_space(&f.cmd, &f.cs, AGX_CDM_BARRIER_LENGTH);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(!f.cs.pending_att_read_order && !f.cs.fs2cs_reads.bloom);
   }

   free(set);
   free(layout);
   free(reads);
   fixture_fini(&f);
}

static void
test_fs2cs_att_barrier_orders_reads(void)
{
   test_fs2cs_att_barrier_orders_reads_for_chip(AGX_CHIP_G15S, 15);
   test_fs2cs_att_barrier_orders_reads_for_chip(AGX_CHIP_G16G, 16);
   test_fs2cs_att_barrier_orders_reads_for_chip(AGX_CHIP_G17P, 16);
   test_fs2cs_att_barrier_orders_reads_for_chip(AGX_CHIP_G17S, 17);
   test_fs2cs_att_barrier_orders_reads_for_chip(AGX_CHIP_G17C, 17);
   test_fs2cs_disjoint_att_barrier_orders_reads_agx2(AGX_CHIP_G13G, 13);
   test_fs2cs_disjoint_att_barrier_orders_reads_agx2(AGX_CHIP_G14X, 14);
}

/* Ray-traversal compute dispatches only read the BVH through the RT unit and
 * write coherent SSBO/global stores (unless the shader itself writes images):
 * - When no AS build/update ran since the last strong visibility flush, a
 *   ray-query dispatch neither forces a pre-dispatch SSBO flush nor marks
 *   cdm_stream_has_images, so SSBO <-> ray-query <-> SSBO chains stay on weak
 *   0x60000160 ordering on pure_ssbo_weak chips.
 * - After an AS build dispatch in the open stream sets cdm_stream_has_as_build,
 *   the first ray-traversal dispatch materializes the deferred strong flush and
 *   clears cdm_stream_has_as_build so subsequent ray-traversal dispatches stay
 *   weak.
 * - Dual-die chips (G17D) and ray-query shaders that also write images or
 *   read texel buffers/linear images still flush conservatively. */
static void
test_agx3_ray_traversal_ssbo_weak_barrier(void)
{
   const struct {
      enum agx_chip chip;
      unsigned arch;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17P, 17, 1},
      {AGX_CHIP_G16G, 16, 1},
      {AGX_CHIP_G15S, 15, 2},
      {AGX_CHIP_G17D, 17, 4},
   };

   struct hk_shader pure_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
   };
   struct hk_shader rq_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader rq_img_write_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.writes_images = true,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader rq_texel_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_texel_buffers = true,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader rq_ro_tex_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_images = true,
      .b.info.uses_ray_traversal = true,
   };

   VkMemoryBarrier2 ssbo_mb;
   const VkDependencyInfo ssbo_dep = make_ssbo_dep(&ssbo_mb);

   const VkMemoryBarrier2 as_to_cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   const VkDependencyInfo as_to_cs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_to_cs_mb,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;
      fixture_init(&f, chips[i].chip, chips[i].arch, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      util_dynarray_init(&f.cmd.alias_sites, NULL);
      f.dev.dev.params.num_clusters_total = chips[i].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      const bool weak_chip = agx_chip_cdm_pure_ssbo_weak(chips[i].chip);

      /* 1. Pure SSBO -> barrier -> rq_cs -> barrier -> pure_cs with no AS
       *    build in this stream: zero strong flushes on single-die
       *    pure_ssbo_weak chips (including G15S), conservative flush on
       *    dual-die G17D. */
      agx3_reset_cs_with_weak_barrier(&f);
      assert(!hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_cs));
      assert(hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_img_write_cs));
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_img_write_cs,
                                                     NULL));
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_texel_cs,
                                                     NULL));
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_ro_tex_cs,
                                                     NULL));

      hk_CmdPipelineBarrier2(cb, &ssbo_dep);
      if (weak_chip) {
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);
         const bool rq_needs_flush =
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL);
         const bool rq_writes_img =
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_cs);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, rq_needs_flush,
                                         rq_writes_img);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         assert(!f.cmd.state.cs.cdm_stream_has_as_build);
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);

         /* Subsequent rq_cs -> pure_cs SSBO barrier stays weak too. */
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &ssbo_dep);
         assert(f.cs.stats.flushes == 0u);
         assert(f.cs.pending_ssbo_image_flush);
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &pure_cs));
         assert(f.cs.stats.flushes == 0u);
      } else {
         assert(f.cs.stats.flushes == 1 && !f.cs.pending_ssbo_image_flush);
      }

      /* 2. Ray-query shader that also samples textures or writes images
       *    respects live_linear_image_buffer_aliases. */
      if (weak_chip) {
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_ro_tex_cs,
                                                        NULL));
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_img_write_cs,
                                                        NULL));
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      }

      /* 3. AS build -> barrier -> rq_cs MUST materialize the strong flush and
       *    clear cdm_stream_has_as_build so later rq_cs dispatches stay weak. */
      if (weak_chip) {
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.in_meta = true;
         f.cmd.state.as_build_recording = true;
         f.cs.as_build = true;
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &pure_cs));
         assert(f.cmd.state.cs.cdm_stream_has_as_build);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         f.cmd.state.as_build_recording = false;
         f.cmd.in_meta = false;

         hk_CmdPipelineBarrier2(cb, &as_to_cs_dep);
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_as_build);

         /* Unrelated pure SSBO dispatch keeps cdm_stream_has_as_build armed. */
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs,
                                                         NULL));
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_as_build);

         /* First rq_cs after AS build sees cdm_stream_has_as_build and flushes
          * strongly, clearing cdm_stream_has_as_build. */
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs, true,
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_cs));
         assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_as_build);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* Next barrier + rq_cs in the same stream stays weak (no 2nd flush). */
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &ssbo_dep);
         assert(f.cs.stats.flushes == 1 && f.cs.pending_ssbo_image_flush);
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 1 && f.cs.pending_ssbo_image_flush);

         /* Stream close flushes the deferred tail. */
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.stats.flushes == 2 && !f.cs.pending_ssbo_image_flush);
      }

      f.dev.host_alias.dynamic = false;
      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

/* The last launch of a large top-level build is indirect, so it waits in the
 * batch until the build ends. On G15 the batch starts with a strong flush. That
 * flush precedes the launch, so the first ray query behind the build still has
 * to take one of its own. Without a build in the batch, the ray query takes
 * none. */
static void
test_agx3_ray_traversal_batched_as_build_for_chip(enum agx_chip chip,
                                                  unsigned arch, bool as_build)
{
   const bool g15 = agx_chip_indirect_geometry_flush(chip);
   assert(g15 == (arch == 15));
   assert(agx_chip_cdm_pure_ssbo_weak(chip));

   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   struct agx3_g17p_native_compute_program_desc desc = {
      .chip = chip,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog, helper;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));
   assert(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                   &desc.launch_sources));
   desc.program_va = UINT64_C(0x100000c0000);
   assert(agx3_g17p_native_compute_program_bind(&desc, &helper));

   uint8_t weak[AGX3_CDM_BARRIER_SIZE], strong[AGX3_CDM_BARRIER_SIZE],
      wide[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info weak_info = {.chip = chip};
   assert(agx3_cdm_barrier_pack(&weak_info, weak));
   const struct agx3_cdm_barrier_info strong_info = {.chip = chip, .flags = 0x5};
   assert(agx3_cdm_barrier_pack(&strong_info, strong));
   const struct agx3_cdm_barrier_info wide_info = {
      .chip = chip, .flags = 0x5, .wide_visibility = g15,
   };
   assert(agx3_cdm_barrier_pack(&wide_info, wide));

   const struct hk_shader pure_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
   };
   const struct hk_shader rq_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .b.info.uses_ray_traversal = true,
   };
   VkMemoryBarrier2 ssbo_mb;
   const VkDependencyInfo ssbo_dep = make_ssbo_dep(&ssbo_mb);
   const VkMemoryBarrier2 as_to_cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   const VkDependencyInfo as_to_cs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_to_cs_mb,
   };

   struct fixture f;
   fixture_init(&f, chip, arch, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 4;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   /* The envelope is a direct launch. The nodes wait for it. */
   f.cmd.in_meta = as_build;
   f.cmd.state.as_build_recording = as_build;
   f.cs.as_build = as_build;
   append_direct_launch(&f, weak);
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(f.cs.pending_ssbo_image_flush && f.cs.stats.flushes == 0);

   /* Two launches, as hk_dispatch_g17p_native() queues them. Neither takes the
    * deferred flush. */
   for (unsigned i = 0; i < 2; ++i) {
      const bool needs_flush =
         hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL) ||
         hk_g17p_indirect_needs_ssbo_flush(&f.dev, &f.cs, 0,
                                           AGX_CDM_MODE_INDIRECT_GLOBAL);
      assert(!needs_flush);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, needs_flush, false);
      assert(hk_g17p_append_indirect_helper(&f.cmd, &f.cs, &helper));
      hk_g17p_queue_indirect(&f.cs, &prog, UINT64_C(0x100001014c0) + i * 24,
                             true);
      f.cs.stats.cmds++;
   }
   assert(f.cs.stats.flushes == 0);
   assert(f.cmd.state.cs.cdm_stream_has_as_build == as_build);

   /* The batch is emitted behind the end of the build. */
   f.cmd.in_meta = false;
   f.cmd.state.as_build_recording = false;
   const uint8_t *const launches = f.cs.current;
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(!vk_command_buffer_has_error(&f.cmd.vk));
   assert(!memcmp(launches - sizeof(weak), g15 ? wide : weak, sizeof(weak)));
   assert(f.cs.stats.flushes == (g15 ? 1 : 0));

   /* The barrier keeps the ordering record behind the launches. */
   const uint8_t *const end = f.cs.current;
   assert(end == launches + AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
                    AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   hk_CmdPipelineBarrier2(cb, as_build ? &as_to_cs_dep : &ssbo_dep);
   assert(f.cs.current == end && f.cs.pending_ssbo_image_flush);
   assert(!memcmp(end - sizeof(weak), weak, sizeof(weak)));

   /* The ray query strengthens that record only behind a build. */
   hk_agx3_prepare_cdm_dispatch_ex(
      &f.cmd, &f.cs,
      hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL),
      hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_cs));
   const bool flushed = !memcmp(end - sizeof(strong), strong, sizeof(strong));
   if (flushed != as_build) {
      fprintf(stderr,
              "FAIL: chip %u: %s flush between a batch %s and a ray query\n",
              chip, flushed ? "a needless" : "no",
              as_build ? "of a build" : "without a build");
   }
   assert(flushed == as_build);
   assert(f.cs.current == end);
   const unsigned flushes = (g15 ? 1 : 0) + (as_build ? 1 : 0);
   assert(f.cs.stats.flushes == flushes);
   assert(!f.cmd.state.cs.cdm_stream_has_as_build);
   assert(!f.cmd.state.cs.cdm_stream_has_images);

   /* One flush is enough for the ray queries that follow. */
   append_direct_launch(&f, weak);
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
   assert(f.cs.stats.flushes == flushes);

   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

static void
test_agx3_ray_traversal_batched_as_build(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned arch;
   } chips[] = {
      {AGX_CHIP_G17P, 17}, {AGX_CHIP_G16G, 16}, {AGX_CHIP_G15G, 15},
      {AGX_CHIP_G15S, 15}, {AGX_CHIP_G15C, 15},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      test_agx3_ray_traversal_batched_as_build_for_chip(chips[i].chip,
                                                        chips[i].arch, false);
      test_agx3_ray_traversal_batched_as_build_for_chip(chips[i].chip,
                                                        chips[i].arch, true);
   }
}

/* The strong flush of a dependency while no memory has a second address. */
static const uint32_t agx3_strong_word = 0x60001560u;

/* The stream as hk_trace_rays_single_kick() leaves it: the strong barrier of
 * the select launch, then a Stream Link to the slot that one of the launch
 * templates is copied to. Returns the strong barrier. */
static uint32_t *
agx3_reset_cs_after_trace_link(struct fixture *f, uint32_t *templates,
                               uint32_t count)
{
   const uint32_t T = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4;

   agx3_reset_cs_with_weak_barrier(f);
   uint32_t *tail = f->cs.current;
   tail[0] = agx3_strong_word;
   tail[1] = 0x11111111u;
   tail[2] = 0x22222222u;
   for (uint32_t i = 0; i < count * T; ++i)
      templates[i] = i % T == T - 1 ? 0x60000160u : 0x33333333u;

   f->cs.current = tail + 3;
   f->cs.link_weak_end = f->cs.current;
   f->cs.link_tail = tail;
   f->cs.link_template_tails = templates + T - 1;
   f->cs.link_template_count = count;
   f->cs.alias_pin = NULL;
   f->cs.alias_sites = 0;
   f->cs.calls_stream = true;
   util_dynarray_clear(&f->cmd.alias_sites);
   p_atomic_set(&f->cmd.alias_patched, 0);
   f->cmd.uploader.main.offset = 0;
   f->cmd.uploader.root.offset = 0;
   f->cmd.uploader.usc.offset = 0;
   f->cmd.ioto.cursor = 0;
   f->cmd.state.cs.cdm_stream_has_images = false;
   f->cmd.state.cs.cdm_stream_has_as_build = false;
   return tail;
}

/* Ray-tracing pipelines are compute dispatches of the open CDM stream, so a
 * barrier between RAY_TRACING_SHADER and COMPUTE_SHADER that covers buffers
 * only stays weak like one between two compute shaders. Image writes of a
 * trace, traversal after an acceleration structure build and shader binding
 * table reads still get the strong flush. The same holds behind the Stream
 * Link of a single-kick trace, where a strong flush is appended because the
 * weak record is not in this stream. */
static void
test_agx3_rt_pipeline_ssbo_weak_barrier(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned arch;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G15S, 15, 2},
      {AGX_CHIP_G16G, 16, 1},
      {AGX_CHIP_G17P, 17, 1},
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17D, 17, 8},
   };
   const VkPipelineStageFlags2 cs_stage =
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 rt_stage =
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
   const struct {
      VkPipelineStageFlags2 src, dst;
   } scopes[] = {
      {rt_stage, cs_stage},
      {cs_stage, rt_stage},
      {rt_stage, rt_stage},
      {cs_stage | rt_stage, cs_stage | rt_stage},
   };

   struct hk_shader pure_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
   };
   struct hk_shader raygen = {
      .info.stage = MESA_SHADER_COMPUTE,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader raygen_image_write = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.writes_images = true,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader texel_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_texel_buffers = true,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i].chip;
      const bool weak_chip = agx_chip_cdm_pure_ssbo_weak(chip);
      assert(weak_chip == (chip != AGX_CHIP_G17D));
      const uint32_t strong = agx3_strong_word;

      struct fixture f;
      fixture_init(&f, chip, chips[i].arch, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      util_dynarray_init(&f.cmd.alias_sites, NULL);
      f.dev.dev.params.num_clusters_total = chips[i].clusters;
      f.dev.host_alias.flush_word = 0x6000157cu;
      const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      VkMemoryBarrier2 mb;
      const VkDependencyInfo mem_dep = make_ssbo_dep(&mb);
      VkBufferMemoryBarrier2 bb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      const VkDependencyInfo buf_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb,
      };

      /* 1. RT <-> COMPUTE: the weak tail of the launch stays, and the strong
       *    flush is owed to the first consumer that is not a buffer access. */
      for (unsigned d = 0; d < 2; ++d) {
         f.dev.host_alias.dynamic = d != 0;
         for (unsigned j = 0; j < 2 * ARRAY_SIZE(scopes); ++j) {
            mb.srcStageMask = bb.srcStageMask = scopes[j / 2].src;
            mb.dstStageMask = bb.dstStageMask = scopes[j / 2].dst;

            agx3_reset_cs_with_weak_barrier(&f);
            util_dynarray_clear(&f.cmd.alias_sites);
            f.cs.alias_sites = 0;
            f.cs.alias_pin = NULL;
            uint32_t *const word = (uint32_t *)f.cs.current - 1;
            *word = 0x60000160u;

            hk_CmdPipelineBarrier2(cb, j % 2 ? &buf_dep : &mem_dep);
            assert(f.cs.current == word + 1);
            assert(!f.cs.app_dispatch_end);
            if (!weak_chip) {
               assert(*word != 0x60000160u);
               assert(f.cs.strong_flush_end == f.cs.current);
               assert(!f.cs.pending_ssbo_image_flush);
               continue;
            }
            assert(*word == 0x60000160u);
            assert(f.cs.weak_barrier_end == f.cs.current);
            assert(f.cs.stats.flushes == 0 && !f.cs.strong_flush_end);
            assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
            assert(f.cs.pending_ssbo_image_flush);
            assert(f.cs.alias_sites == d);

            /* A trace or a buffer dispatch behind it adds no flush. */
            hk_agx3_prepare_cdm_dispatch_ex(
               &f.cmd, &f.cs,
               hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &raygen, NULL),
               hk_agx3_shader_writes_images_for_cdm(&f.cmd, &raygen));
            hk_agx3_prepare_cdm_dispatch_ex(
               &f.cmd, &f.cs,
               hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL),
               hk_agx3_shader_writes_images_for_cdm(&f.cmd, &pure_cs));
            assert(*word == 0x60000160u && f.cs.stats.flushes == 0);
            assert(f.cs.pending_ssbo_image_flush);

            /* A texel buffer consumer strengthens the record in place. */
            hk_agx3_prepare_cdm_dispatch_ex(
               &f.cmd, &f.cs,
               hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &texel_cs, NULL),
               hk_agx3_shader_writes_images_for_cdm(&f.cmd, &texel_cs));
            assert(*word == strong && f.cs.stats.flushes == 1);
            assert(f.cs.current == word + 1);
            assert(!f.cs.pending_ssbo_image_flush);
         }
      }
      f.dev.host_alias.dynamic = false;

      /* 2. SHADER_BINDING_TABLE_READ is strong at the barrier. */
      for (unsigned j = 0; j < 2; ++j) {
         mb.srcStageMask = bb.srcStageMask = cs_stage;
         mb.dstStageMask = bb.dstStageMask = rt_stage;
         mb.dstAccessMask = bb.dstAccessMask =
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
            VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR;
         agx3_reset_cs_with_weak_barrier(&f);
         uint32_t *const word = (uint32_t *)f.cs.current - 1;
         *word = 0x60000160u;
         hk_CmdPipelineBarrier2(cb, j ? &buf_dep : &mem_dep);
         assert(*word != 0x60000160u);
         assert(!weak_chip || *word == strong);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.current == word + 1 && f.cs.stats.flushes == 1);
         assert(!f.cs.pending_ssbo_image_flush);
      }
      mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      bb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;

      /* 3. Image writes of the trace are strong at the barrier. */
      {
         mb.srcStageMask = rt_stage;
         mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
         mb.dstStageMask = cs_stage;
         agx3_reset_cs_with_weak_barrier(&f);
         uint32_t *const word = (uint32_t *)f.cs.current - 1;
         *word = 0x60000160u;
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &raygen_image_write,
                                                    NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &raygen_image_write));
         assert(f.cmd.state.cs.cdm_stream_has_images);
         assert(*word == 0x60000160u && f.cs.stats.flushes == 0);
         hk_CmdPipelineBarrier2(cb, &mem_dep);
         assert(*word != 0x60000160u);
         assert(!weak_chip || *word == strong);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      }

      /* 4. AS_BUILD -> RT is strong before the trace: owed at the barrier,
       *    written when the first traversal follows. */
      {
         const VkMemoryBarrier2 as_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask =
               VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            .dstStageMask = rt_stage,
            .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
         };
         const VkDependencyInfo as_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &as_mb,
         };
         agx3_reset_cs_with_weak_barrier(&f);
         uint32_t *const word = (uint32_t *)f.cs.current - 1;
         *word = 0x60000160u;
         f.cmd.in_meta = true;
         f.cmd.state.as_build_recording = true;
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         f.cmd.state.as_build_recording = false;
         f.cmd.in_meta = false;
         assert(f.cmd.state.cs.cdm_stream_has_as_build);

         hk_CmdPipelineBarrier2(cb, &as_dep);
         assert(f.cs.stats.flushes == !weak_chip);
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &raygen, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &raygen));
         assert(*word != 0x60000160u);
         assert(!weak_chip || *word == strong);
         assert(f.cs.current == word + 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_as_build);
      }

      /* 5. Behind the Stream Link of a single-kick trace. */
      const uint32_t T = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4;
      const uint32_t K = 3;
      uint32_t templates[3 * AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE / 4];
      mb.srcStageMask = bb.srcStageMask = rt_stage;
      mb.dstStageMask = bb.dstStageMask = cs_stage;
      for (unsigned d = 0; d < 2; ++d) {
         f.dev.host_alias.dynamic = d != 0;
         uint32_t *tail = agx3_reset_cs_after_trace_link(&f, templates, K);
         uint32_t *const end = f.cs.current;

         hk_CmdPipelineBarrier2(cb, d ? &buf_dep : &mem_dep);
         if (!weak_chip) {
            assert(f.cs.current == end + 1 && *end != 0x60000160u);
            assert(f.cs.strong_flush_end == f.cs.current);
            assert(!f.cs.pending_ssbo_image_flush);
            continue;
         }
         assert(f.cs.current == end && f.cs.stats.flushes == 0);
         assert(!f.cs.strong_flush_end);
         assert(f.cs.pending_ssbo_barrier_end == end);
         assert(f.cs.pending_ssbo_image_flush);
         assert(tail[0] == strong && tail[1] == 0x11111111u &&
                tail[2] == 0x22222222u);

         /* While a resource may still get a second address, one patch site
          * for each record that can end the trace. A second barrier has the
          * same ones. */
         assert(f.cs.alias_sites == (d ? K + 1 : 0));
         assert(!d || f.cs.alias_pin == end);
         hk_CmdPipelineBarrier2(cb, &mem_dep);
         assert(f.cs.current == end && f.cs.stats.flushes == 0);
         assert(f.cs.alias_sites == (d ? K + 1 : 0));
         assert(util_dynarray_num_elements(&f.cmd.alias_sites,
                                           struct hk_alias_site) ==
                f.cs.alias_sites);

         /* Buffer dispatches and traces behind it stay weak. */
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &pure_cs));
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &raygen, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &raygen));
         assert(f.cs.current == end && f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);

         /* The first other consumer gets a strong flush after the link. */
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &texel_cs, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &texel_cs));
         assert(f.cs.current == end + 1 && *end == strong);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1 && !f.cs.pending_ssbo_image_flush);
         assert(tail[0] == strong && tail[1] == 0x11111111u &&
                tail[2] == 0x22222222u);

         if (d) {
            /* An alias that appears before submission gives memory scope to
             * the strong barrier before the link and to every template, and
             * changes nothing else of the launches. */
            hk_cmd_buffer_patch_alias_sites(&f.cmd);
            assert(tail[0] == f.dev.host_alias.flush_word);
            assert(tail[1] == 0x11111111u && tail[2] == 0x22222222u);
            for (uint32_t w = 0; w < K * T; ++w) {
               assert(templates[w] == (w % T == T - 1
                                          ? f.dev.host_alias.flush_word
                                          : 0x33333333u));
            }
         }

         /* The end of the stream does as well when the flush is owed. */
         agx3_reset_cs_after_trace_link(&f, templates, K);
         hk_CmdPipelineBarrier2(cb, &mem_dep);
         assert(f.cs.current == end && f.cs.pending_ssbo_image_flush);
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.current == end + 1 && *end == strong);
         assert(f.cs.strong_flush_end == f.cs.current);

         /* Image writes of the trace, SBT reads, and a link that no strong
          * barrier precedes (M5) are strong at the barrier. */
         agx3_reset_cs_after_trace_link(&f, templates, K);
         f.cmd.state.cs.cdm_stream_has_images = true;
         hk_CmdPipelineBarrier2(cb, &mem_dep);
         assert(f.cs.current == end + 1 && *end == strong);
         assert(f.cs.stats.flushes == 1 && !f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         agx3_reset_cs_after_trace_link(&f, templates, K);
         mb.dstStageMask = rt_stage;
         mb.dstAccessMask = VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR;
         hk_CmdPipelineBarrier2(cb, &mem_dep);
         assert(f.cs.current == end + 1 && *end == strong);
         assert(f.cs.stats.flushes == 1 && !f.cs.pending_ssbo_image_flush);
         mb.dstStageMask = cs_stage;
         mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;

         agx3_reset_cs_after_trace_link(&f, templates, K);
         f.cs.link_weak_end = NULL;
         hk_CmdPipelineBarrier2(cb, &mem_dep);
         assert(f.cs.current == end + 1 && *end == strong);
         assert(f.cs.stats.flushes == 1 && !f.cs.pending_ssbo_image_flush);
      }

      f.dev.host_alias.dynamic = false;
      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

static void
test_agx3_indirect_vdm_deferred_flush(void)
{
   const struct {
      enum agx_chip chip;
      unsigned arch;
   } chips[] = {
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i].chip;
      struct fixture f;
      fixture_init(&f, chip, chips[i].arch, 0);
      assert(agx_chip_elide_app_dispatch_barrier(chip));

      uint8_t strong_dev[AGX3_CDM_BARRIER_SIZE];
      uint8_t strong_mem[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(&f.dev, false, strong_dev));
      assert(hk_cdm_pack_visibility_flush(&f.dev, true, strong_mem));
      const bool expect_mem = hk_cdm_visible_completion(&f.dev);

      /* 1. Adjacent indirect VDM launches stay weak while indirect_vdm_recording
       *    is set, then upgrade in place on stream close with device/memory scope. */
      f.cs.current = f.stream + 64;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.strong_flush_end = NULL;
      f.cs.memory_flush_end = NULL;
      f.cs.stats.cmds = 2;
      f.cs.stats.flushes = 0;
      f.cs.pending_indirect_vdm_flush = true;
      f.cmd.state.indirect_vdm_recording = true;

      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
      assert(f.cs.pending_indirect_vdm_flush);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.weak_barrier_end == f.cs.current);

      f.cmd.state.indirect_vdm_recording = false;
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(!f.cs.pending_indirect_vdm_flush);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.weak_barrier_end == NULL);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);
      assert(memcmp((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE,
                    expect_mem ? strong_mem : strong_dev,
                    AGX3_CDM_BARRIER_SIZE) == 0);

      /* 2. A non-indirect pre_gfx dispatch materializes the deferred flush
       *    immediately before launching. */
      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.strong_flush_end = NULL;
      f.cs.memory_flush_end = NULL;
      f.cs.stats.cmds = 3;
      f.cs.stats.flushes = 0;
      f.cs.pending_indirect_vdm_flush = true;
      f.cmd.state.indirect_vdm_recording = false;

      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(!f.cs.pending_indirect_vdm_flush);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.weak_barrier_end == NULL);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);

      fixture_fini(&f);
   }
}

static void
test_agx3_dgc_prep_deferred_flush(void)
{
   const struct {
      enum agx_chip chip;
      unsigned arch;
   } chips[] = {
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i].chip;
      struct fixture f;
      fixture_init(&f, chip, chips[i].arch, 0);
      assert(agx_chip_elide_app_dispatch_barrier(chip));

      uint8_t strong_dev[AGX3_CDM_BARRIER_SIZE];
      uint8_t strong_mem[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(&f.dev, false, strong_dev));
      assert(hk_cdm_pack_visibility_flush(&f.dev, true, strong_mem));
      const bool expect_mem = hk_cdm_visible_completion(&f.dev);

      /* 1. Adjacent DGC prep launches (select_actions / patch_roots) stay weak
       *    while dgc_prep_recording is set, then upgrade in place on stream
       *    close with device/memory scope. */
      f.cs.current = f.stream + 64;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.strong_flush_end = NULL;
      f.cs.memory_flush_end = NULL;
      f.cs.stats.cmds = 2;
      f.cs.stats.flushes = 0;
      f.cs.pending_dgc_prep_flush = true;
      f.cmd.state.dgc_prep_recording = true;

      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
      assert(f.cs.pending_dgc_prep_flush);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.weak_barrier_end == f.cs.current);

      f.cmd.state.dgc_prep_recording = false;
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(!f.cs.pending_dgc_prep_flush);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.weak_barrier_end == NULL);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);
      assert(memcmp((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE,
                    expect_mem ? strong_mem : strong_dev,
                    AGX3_CDM_BARRIER_SIZE) == 0);

      /* 2. A non-DGC-prep launch (e.g. widen_indices, indirect VDM builder, or
       *    compute DGC consumer) materializes the deferred flush immediately. */
      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.strong_flush_end = NULL;
      f.cs.memory_flush_end = NULL;
      f.cs.stats.cmds = 3;
      f.cs.stats.flushes = 0;
      f.cs.pending_dgc_prep_flush = true;
      f.cmd.state.dgc_prep_recording = false;

      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(!f.cs.pending_dgc_prep_flush);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.weak_barrier_end == NULL);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);

      fixture_fini(&f);
   }
}

static void
test_pre_gfx_overlap_classes(void)
{
   /* 0. hk_cmd_pre_gfx_overlap_class() maps robust_index / indirect_vdm to the
    *    shared VDM domain while letting an explicit class override. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G17G, 17, 0);
      assert(hk_cmd_pre_gfx_overlap_class(&f.cmd) == HK_PRE_GFX_OVERLAP_NONE);
      f.cmd.state.robust_index_recording = true;
      assert(hk_cmd_pre_gfx_overlap_class(&f.cmd) == HK_PRE_GFX_OVERLAP_VDM);
      f.cmd.state.robust_index_recording = false;
      f.cmd.state.indirect_vdm_recording = true;
      assert(hk_cmd_pre_gfx_overlap_class(&f.cmd) == HK_PRE_GFX_OVERLAP_VDM);
      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_ARG_PREP;
      assert(hk_cmd_pre_gfx_overlap_class(&f.cmd) ==
             HK_PRE_GFX_OVERLAP_ARG_PREP);
      fixture_fini(&f);
   }

   /* 1. AGX3 (G15/G16/G17P/G17G): shared VDM overlap domain, producer->consumer
    *    DAG transitions, DECOMP dynamic alias patch site, and defer_att guard,
    *    both with and without DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION. */
   const struct {
      enum agx_chip chip;
      unsigned arch;
   } agx3_chips[] = {
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
   };

   const VkMemoryBarrier2 att_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_mb,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(agx3_chips); ++i) {
      for (unsigned vc = 0; vc < 2; ++vc) {
         const enum agx_chip chip = agx3_chips[i].chip;
         struct fixture f;
         fixture_init(&f, chip, agx3_chips[i].arch, 0);
         if (vc)
            f.dev.dev.params.features |=
               DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION;
         f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
         f.dev.host_alias.flush_word = 0x6000157cu;

         uint8_t strong_dev[AGX3_CDM_BARRIER_SIZE];
         uint8_t strong_mem[AGX3_CDM_BARRIER_SIZE];
         assert(hk_cdm_pack_visibility_flush(&f.dev, false, strong_dev));
         assert(hk_cdm_pack_visibility_flush(&f.dev, true, strong_mem));
         const bool expect_mem = hk_cdm_visible_completion(&f.dev);

         /* (a) VDM domain: robust_index, indirect_vdm, and HK_PRE_GFX_OVERLAP_VDM
          *     overlap freely with 0 intermediate flushes and materialize ONE
          *     strong visibility flush at stream close. */
         f.cs.current = f.stream + 64;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.strong_flush_end = NULL;
         f.cs.memory_flush_end = NULL;
         f.cs.stats.cmds = 2;
         f.cs.stats.flushes = 0;
         f.cs.pending_robust_index_flush = true;
         f.cs.pending_indirect_vdm_flush = true;
         f.cs.pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;

         f.cmd.state.indirect_vdm_recording = true;
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_robust_index_flush);
         assert(f.cs.pending_indirect_vdm_flush);
         assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_VDM);

         f.cmd.state.indirect_vdm_recording = false;
         f.cmd.state.robust_index_recording = true;
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_robust_index_flush);
         assert(f.cs.pending_indirect_vdm_flush);
         assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_VDM);

         f.cmd.state.robust_index_recording = false;
         f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_robust_index_flush);
         assert(f.cs.pending_indirect_vdm_flush);
         assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_VDM);

         f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_robust_index_flush);
         assert(!f.cs.pending_indirect_vdm_flush);
         assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_NONE);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.weak_barrier_end == NULL);
         assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);
         assert(memcmp((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE,
                       expect_mem ? strong_mem : strong_dev,
                       AGX3_CDM_BARRIER_SIZE) == 0);

         /* (b) Producer->consumer DAG transitions: same class keeps 0 flushes;
          *     every cross-class transition materializes 1 strong flush. */
         const struct {
            uint8_t pending_cls;
            uint8_t next_cls;
            bool expect_flush;
         } transitions[] = {
            {HK_PRE_GFX_OVERLAP_ARG_PREP, HK_PRE_GFX_OVERLAP_ARG_PREP, false},
            {HK_PRE_GFX_OVERLAP_ARG_PREP, HK_PRE_GFX_OVERLAP_CONDITIONAL, true},
            {HK_PRE_GFX_OVERLAP_CONDITIONAL, HK_PRE_GFX_OVERLAP_CONDITIONAL,
             false},
            {HK_PRE_GFX_OVERLAP_CONDITIONAL, HK_PRE_GFX_OVERLAP_DGC_WIDEN, true},
            {HK_PRE_GFX_OVERLAP_DGC_WIDEN, HK_PRE_GFX_OVERLAP_DGC_WIDEN, false},
            {HK_PRE_GFX_OVERLAP_DGC_WIDEN, HK_PRE_GFX_OVERLAP_VDM, true},
            {HK_PRE_GFX_OVERLAP_DECOMP, HK_PRE_GFX_OVERLAP_DECOMP, false},
            {HK_PRE_GFX_OVERLAP_VDM, HK_PRE_GFX_OVERLAP_NONE, true},
         };
         for (unsigned t = 0; t < ARRAY_SIZE(transitions); ++t) {
            f.cs.current = f.stream + 128;
            f.cs.weak_barrier_end = f.cs.current;
            f.cs.strong_flush_end = NULL;
            f.cs.memory_flush_end = NULL;
            f.cs.stats.cmds = 3;
            f.cs.stats.flushes = 0;
            f.cs.pending_pre_gfx_overlap_class = transitions[t].pending_cls;
            f.cmd.state.pre_gfx_overlap_class = transitions[t].next_cls;

            hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
            if (transitions[t].expect_flush) {
               assert(f.cs.stats.flushes == 1);
               assert(f.cs.pending_pre_gfx_overlap_class ==
                      HK_PRE_GFX_OVERLAP_NONE);
               assert(f.cs.strong_flush_end == f.cs.current);
               assert(f.cs.weak_barrier_end == NULL);
               assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);
            } else {
               assert(f.cs.stats.flushes == 0);
               assert(f.cs.pending_pre_gfx_overlap_class ==
                      transitions[t].pending_cls);
               assert(f.cs.strong_flush_end == NULL);
               assert(f.cs.weak_barrier_end == f.cs.current);
            }
            f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
         }

         /* (c) pending_dgc_prep_flush flushes before DGC_WIDEN. */
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.strong_flush_end = NULL;
         f.cs.memory_flush_end = NULL;
         f.cs.stats.cmds = 3;
         f.cs.stats.flushes = 0;
         f.cs.pending_dgc_prep_flush = true;
         f.cmd.state.dgc_prep_recording = false;
         f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_DGC_WIDEN;
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(!f.cs.pending_dgc_prep_flush);
         assert(f.cs.stats.flushes == 1);
         f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;

         /* (d) DECOMP -> VDM flushes and records an alias patch site when
          *     host_alias.dynamic is active and !expect_mem. */
         f.dev.host_alias.dynamic = true;
         util_dynarray_clear(&f.cmd.alias_sites);
         f.cs.alias_sites = 0;
         f.cs.current = f.stream + 192;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.strong_flush_end = NULL;
         f.cs.memory_flush_end = NULL;
         f.cs.stats.cmds = 3;
         f.cs.stats.flushes = 0;
         f.cs.pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_DECOMP;
         f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_NONE);
         assert((f.cs.alias_sites == 1) == !expect_mem);
         f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
         f.dev.host_alias.dynamic = false;

         /* (e) hk_cdm_defer_att_barrier() refuses deferral while a pre-gfx
          *     overlap class is pending. */
         f.cs.current = f.stream + 192;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.strong_flush_end = NULL;
         f.cs.stats.cmds = 2;
         f.cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE;
         f.cs.pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;
         assert(!hk_cdm_defer_att_barrier(&f.cmd, &f.cs, &att_dep));

         util_dynarray_fini(&f.cmd.alias_sites);
         fixture_fini(&f);
      }
   }

   /* 2. AGX2 (G13/G14): overlapping pre_gfx launches defer trailing 0x1ff,
    *    flush on non-overlapping launch or stream close, and respect
    *    FULLCDMBARRIER and in_meta. */
   const struct {
      enum agx_chip chip;
      unsigned arch;
   } agx2_chips[] = {
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G13X, 13},
      {AGX_CHIP_G14G, 14},
      {AGX_CHIP_G14X, 14},
   };
   const struct agx_cdm_launch_word_0_packed zero_launch = {0};

   for (unsigned i = 0; i < ARRAY_SIZE(agx2_chips); ++i) {
      struct fixture f;

      /* (a) Two overlapping VDM launches on pre_gfx: 0 barriers between them,
       *     ONE 0x1ff at stream close. */
      fixture_init(&f, agx2_chips[i].chip, agx2_chips[i].arch, 0);
      f.cmd.current_cs.cs = NULL;
      f.cmd.current_cs.pre_gfx = &f.cs;
      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;

      hk_dispatch_with_usc_launch(&f.dev, &f.cs, zero_launch, 0x1000,
                                  agx_1d(64), agx_workgroup(64, 1, 1), true);
      assert(f.cs.cdm_flush_pending);
      assert(f.cs.stats.flushes == 0);
      f.cs.pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;
      const size_t len1 = (uint8_t *)f.cs.current - f.stream;

      hk_dispatch_with_usc_launch(&f.dev, &f.cs, zero_launch, 0x1000,
                                  agx_1d(64), agx_workgroup(64, 1, 1), true);
      assert(f.cs.cdm_flush_pending);
      assert(f.cs.stats.flushes == 0);
      assert((size_t)((uint8_t *)f.cs.current - f.stream) == 2 * len1);

      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(!f.cs.cdm_flush_pending);
      assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_NONE);
      assert(f.cs.stats.flushes == 1);
      uint32_t *end_w = (uint32_t *)f.cs.current - 1;
      assert(*end_w == barrier_record(0x1ffu));
      assert(sparse_site_recorded(&f.cmd, end_w));
      fixture_fini(&f);

      /* (b) Deferred VDM launch followed by a non-overlapping (NONE) launch on
       *     pre_gfx flushes 0x1ff before the consumer and 0x1ff after it. */
      fixture_init(&f, agx2_chips[i].chip, agx2_chips[i].arch, 0);
      f.cmd.current_cs.cs = NULL;
      f.cmd.current_cs.pre_gfx = &f.cs;
      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;
      hk_dispatch_with_usc_launch(&f.dev, &f.cs, zero_launch, 0x1000,
                                  agx_1d(64), agx_workgroup(64, 1, 1), true);
      assert(f.cs.cdm_flush_pending);
      f.cs.pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;
      void *after_l1 = f.cs.current;

      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_NONE;
      hk_dispatch_with_usc_launch(&f.dev, &f.cs, zero_launch, 0x1000,
                                  agx_1d(64), agx_workgroup(64, 1, 1), true);
      assert(!f.cs.cdm_flush_pending);
      assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_NONE);
      assert(f.cs.stats.flushes == 2);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
      fixture_fini(&f);

      /* (c) FULLCDMBARRIER and in_meta disable AGX2 pre_gfx deferral. */
      fixture_init(&f, agx2_chips[i].chip, agx2_chips[i].arch,
                   HK_PERF_FULLCDMBARRIER);
      f.cmd.current_cs.cs = NULL;
      f.cmd.current_cs.pre_gfx = &f.cs;
      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;
      hk_dispatch_with_usc_launch(&f.dev, &f.cs, zero_launch, 0x1000,
                                  agx_1d(64), agx_workgroup(64, 1, 1), true);
      assert(!f.cs.cdm_flush_pending);
      assert(*((uint32_t *)f.cs.current - 1) ==
             barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      fixture_fini(&f);

      fixture_init(&f, agx2_chips[i].chip, agx2_chips[i].arch, 0);
      f.cmd.current_cs.cs = NULL;
      f.cmd.current_cs.pre_gfx = &f.cs;
      f.cmd.in_meta = true;
      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;
      hk_dispatch_with_usc_launch(&f.dev, &f.cs, zero_launch, 0x1000,
                                  agx_1d(64), agx_workgroup(64, 1, 1), true);
      assert(!f.cs.cdm_flush_pending);
      assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
      fixture_fini(&f);
   }

   /* 3. G18G: hk_cdm_end_stream_flush() keeps the inline strong tail when
    *    !visible_completion and upgrades it in place to memory scope when
    *    DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION is set. */
   for (unsigned vc = 0; vc < 2; ++vc) {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G18G, 18, 0);
      if (vc)
         f.dev.dev.params.features |=
            DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION;
      uint8_t strong_dev[AGX3_CDM_BARRIER_SIZE];
      uint8_t strong_mem[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(&f.dev, false, strong_dev));
      assert(hk_cdm_pack_visibility_flush(&f.dev, true, strong_mem));

      f.cs.current = f.stream + 64;
      memcpy((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE, strong_dev,
             AGX3_CDM_BARRIER_SIZE);
      f.cs.strong_flush_end = f.cs.current;
      f.cs.memory_flush_end = NULL;
      f.cs.stats.cmds = 2;
      f.cs.stats.flushes = 0;
      f.cs.pending_pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_VDM;

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_NONE);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 0);
      assert((f.cs.memory_flush_end == f.cs.current) == (vc != 0));
      assert(memcmp((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE,
                    vc ? strong_mem : strong_dev,
                    AGX3_CDM_BARRIER_SIZE) == 0);
      fixture_fini(&f);
   }
}

static void
test_g18g_app_dispatch_barrier_elision_guards(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   assert(agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G18G));

   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cs.current = f.stream + 64;
   f.cs.stats.cmds = 1;
   f.cs.strong_flush_end = f.cs.current;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;

   /* 1. Pipeline barrier keeps an unsealed G18G compute stream open while
    *    preserving the trailing strong flush, preventing the next
    *    application dispatch from eliding it, and clearing stream image/AS
    *    write tracking. */
   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   f.cmd.state.cs.cdm_stream_has_images = true;
   f.cmd.state.cs.cdm_stream_optimal_images_only = true;
   f.cmd.state.cs.cdm_stream_has_as_build = true;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cmd.current_cs.cs == &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);
   assert(!f.cmd.state.cs.cdm_stream_has_images);
   assert(!f.cmd.state.cs.cdm_stream_optimal_images_only);
   assert(!f.cmd.state.cs.cdm_stream_has_as_build);

   /* 2. hk_cdm_cache_flush() likewise keeps the existing strong flush in place
    *    and clears app_dispatch_end so a following independent dispatch cannot
    *    rewind across the flush. */
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);

   /* 3. Full vkCmdPipelineBarrier2 outside a render pass clears
    *    app_dispatch_end on an open unsealed G18G stream. */
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(f.cmd.current_cs.cs == &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);

   fixture_fini(&f);
}

static void
test_g18g_cdm_barrier_alias_scope_upgrade(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0x6000157cu;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);

   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);

   /* 1. No active VA alias: keep 0x60001560 in place and record a patch site
    *    that upgrades to 0x6000157c if an alias becomes live before submit. */
   f.cs.current = f.stream + 64;
   f.cs.stats.cmds = 1;
   f.cs.strong_flush_end = f.cs.current;
   f.cs.memory_flush_end = NULL;
   uint32_t *word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *word = 0x60001560u;

   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(*word == 0x60001560u);
   assert(f.cs.memory_flush_end == NULL);
   assert(f.cs.alias_sites == 1);
   assert(f.cmd.alias_sites.size == sizeof(struct hk_alias_site));

   hk_cmd_buffer_patch_alias_sites(&f.cmd);
   assert(*word == 0x6000157cu);

   /* 2. Active VA alias (alias_live > 0): immediately upgrade trailing
    *    0x60001560 to 0x6000157c and mark memory_flush_end. */
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cs.memory_flush_end = NULL;
   *word = 0x60001560u;
   p_atomic_set(&f.dev.alias_live, 1);

   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(*word == 0x6000157cu);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(f.cs.alias_sites == 0);
   assert(f.cmd.alias_sites.size == 0);

   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

static void
test_g18g_merge_compute_resources_indirect_local(void)
{
   const struct drm_asahi_g18_compute_resources direct_64 = {
      .version = 2,
      .flags = 1u,
      .registers_16 = 32,
      .scratch_bytes = 256,
      .local_size = {64, 1, 1},
   };
   const struct drm_asahi_g18_compute_resources mode1_128 = {
      .version = 2,
      .flags = 1u,
      .registers_16 = 48,
      .scratch_bytes = 128,
      .local_size = {128, 1, 1},
   };
   const struct drm_asahi_g18_compute_resources mode2_unknown = {
      .version = 2,
      .flags = (1u << 0) | (1u << 3),
      .registers_16 = 64,
      .scratch_bytes = 512,
      .local_size = {0, 0, 0},
   };

   /* 1. Direct + Mode-1: preserves bit 3 clear and keeps largest local_size. */
   struct drm_asahi_g18_compute_resources r = direct_64;
   hk_g18_merge_compute_resources(&r, &mode1_128);
   assert(r.version == 2 && r.flags == 1u);
   assert(r.registers_16 == 48 && r.scratch_bytes == 256);
   assert(r.local_size[0] == 128 && r.local_size[1] == 1 && r.local_size[2] == 1);

   /* 2. Direct + Mode-2: sets bit 3 and zeroes local_size for kernel contract. */
   r = direct_64;
   hk_g18_merge_compute_resources(&r, &mode2_unknown);
   assert(r.flags == ((1u << 0) | (1u << 3)));
   assert(r.registers_16 == 64 && r.scratch_bytes == 512);
   assert(r.local_size[0] == 0 && r.local_size[1] == 0 && r.local_size[2] == 0);

   /* 3. Mode-2 + Direct: keeps bit 3 set and local_size zeroed. */
   r = mode2_unknown;
   hk_g18_merge_compute_resources(&r, &mode1_128);
   assert(r.flags == ((1u << 0) | (1u << 3)));
   assert(r.registers_16 == 64 && r.scratch_bytes == 512);
   assert(r.local_size[0] == 0 && r.local_size[1] == 0 && r.local_size[2] == 0);

   /* 4. Unsealed G18G CDM stream merge combines Direct + Mode-2 inline while
    *    satisfying the bit-3 local_size == {0,0,0} contract. */
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   uint8_t buf_a[0x1000] = {0}, buf_b[0x1000] = {0};
   struct hk_cs *sa = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 44, 1);
   struct hk_cs *sb = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 28, 1);
   sa->g18_compute_resources = direct_64;
   sb->g18_compute_resources = mode2_unknown;
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 1);
   assert(sa->stats.cmds == 2 && !sa->g18_dispatch_sealed);
   assert(sa->g18_compute_resources.flags == ((1u << 0) | (1u << 3)));
   assert(sa->g18_compute_resources.local_size[0] == 0 &&
          sa->g18_compute_resources.local_size[1] == 0 &&
          sa->g18_compute_resources.local_size[2] == 0);
   assert(sa->g18_compute_resources.registers_16 == 64 &&
          sa->g18_compute_resources.scratch_bytes == 512);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);
}

static void
test_g18g_cdm_overlap_preservation(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0x6000157cu;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);

   f.cs.current = f.stream + 64;
   f.cs.stats.cmds = 1;
   f.cs.strong_flush_end = f.cs.current;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;
   uint32_t *word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *word = 0x60001560u;

   /* 1. COMPUTE -> strictly graphics-only barrier preserves app_dispatch_end
    *    and overlap_precomp_end while arming pending_gfx_visibility_flush and
    *    pending_gfx_chain; a chaining FRAGMENT -> COMPUTE barrier commits the
    *    trailing flags=5 barrier and disarms overlap (never flags=0). */
   const VkMemoryBarrier2 comp_to_frag_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo comp_to_frag = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &comp_to_frag_mb,
   };
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &comp_to_frag));
   assert(f.cs.app_dispatch_end == f.cs.current);
   assert(f.cs.overlap_precomp_end == f.cs.current);
   assert(f.cs.pending_gfx_visibility_flush);
   assert(f.cs.pending_gfx_chain == HK_SYNC_GFX_STAGE_FRAGMENT);
   assert(*word == 0x60001560u);

   const VkMemoryBarrier2 frag_to_comp_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo frag_to_comp = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &frag_to_comp_mb,
   };
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &frag_to_comp));
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);
   assert(!f.cs.pending_gfx_visibility_flush);
   assert(f.cs.pending_gfx_chain == HK_SYNC_GFX_STAGE_NONE);
   assert(*word == 0x60001560u);

   /* 2. COMPUTE -> ALL_GRAPHICS carries HK_SYNC_GFX_INDIRECT and must disarm
    *    overlap immediately. */
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;
   f.cs.alias_pin = NULL;
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   const VkMemoryBarrier2 comp_to_all_gfx_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo comp_to_all_gfx = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &comp_to_all_gfx_mb,
   };
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &comp_to_all_gfx));
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);
   assert(!f.cs.pending_gfx_visibility_flush);
   assert(*word == 0x60001560u);

   /* 3. Deferrable TRANSFER_WRITE -> FRAGMENT_SHADER upload barrier preserves
    *    overlap for subsequent uploads (xfer_upload_recording == true) and
    *    disarms overlap on the first non-upload consumer or xfer_chain. */
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;
   f.cs.alias_pin = NULL;
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cs.has_unflushed_xfer_write = true;
   const VkMemoryBarrier2 xfer_to_frag_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo xfer_to_frag = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_to_frag_mb,
   };
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &xfer_to_frag));
   assert(f.cs.app_dispatch_end == f.cs.current);
   assert(f.cs.overlap_precomp_end == f.cs.current);
   assert(f.cs.pending_xfer_visibility_flush);

   /* Subsequent tiled upload keeps overlap armed. */
   f.cmd.state.xfer_upload_recording = true;
   hk_g18_prepare_cdm_launch(&f.cmd, &f.cs);
   assert(f.cs.app_dispatch_end == f.cs.current);
   assert(f.cs.overlap_precomp_end == f.cs.current);
   assert(f.cs.pending_xfer_visibility_flush);

   /* Non-upload consumer materializes the flush and disarms overlap. */
   f.cmd.state.xfer_upload_recording = false;
   hk_g18_prepare_cdm_launch(&f.cmd, &f.cs);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);
   assert(!f.cs.pending_xfer_visibility_flush);
   assert(*word == 0x60001560u);

   /* 4. Disjoint FS2CS attachment-only barrier (defer_att) preserves overlap
    *    between FS2CS passes and disarms overlap before non-FS2CS launches. */
   f.cs.sync.kind = HK_SYNC_GFX;
   f.cs.fs2cs_flushed = false;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;
   f.cs.alias_pin = NULL;
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   const VkMemoryBarrier2 att_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_mb,
   };
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &att_dep));
   assert(f.cs.app_dispatch_end == f.cs.current);
   assert(f.cs.pending_att_flush);
   assert(*word == 0x60001560u);

   hk_g18_prepare_cdm_launch(&f.cmd, &f.cs);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);
   assert(!f.cs.pending_att_flush);
   assert(*word == 0x60001560u);

   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

static void
test_m5_indirect_arg_weak_barrier(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G15S, 15, 2},
      {AGX_CHIP_G16G, 16, 1},
      {AGX_CHIP_G17P, 16, 2},
      {AGX_CHIP_G17G, 17, 1},
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17C, 17, 4},
      {AGX_CHIP_G17D, 17, 8},
   };

   const VkMemoryBarrier2 standalone_ind_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   const VkDependencyInfo standalone_ind_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &standalone_ind_mb,
   };

   const VkMemoryBarrier2 combined_ind_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   const VkDependencyInfo combined_ind_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &combined_ind_mb,
   };

   const VkMemoryBarrier2 ind_as_src_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .srcAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
   };
   const VkDependencyInfo ind_as_src_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &ind_as_src_mb,
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = chips[ci].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      const bool pure_weak = agx_chip_cdm_pure_ssbo_weak(chips[ci].chip);
      const bool ind_weak = agx_chip_cdm_indirect_arg_weak(chips[ci].chip);

      /* Case (a): standalone COMPUTE/SHADER_WRITE -> DRAW_INDIRECT/INDIRECT_COMMAND_READ
       * stays weak on all single-die AGX3B/AGX3C chips (agx_chip_cdm_indirect_arg_weak)
       * with pending_indirect_arg_flush armed, and flushes immediately on dual-die G17D. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &standalone_ind_dep);
      if (ind_weak) {
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.pending_indirect_arg_flush);
         /* Indirect pure-SSBO compute dispatch on M5 skips the strong flush
          * (!agx_chip_cdm_indirect_arg_weak is false), leaving stream-end flush
          * armed for any later graphics DRAW_INDIRECT consumer. */
         const bool indirect_needs_flush =
            f.cs.pending_indirect_arg_flush &&
            !agx_chip_cdm_indirect_arg_weak(f.dev.dev.chip);
         assert(!indirect_needs_flush);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, indirect_needs_flush,
                                         false);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_indirect_arg_flush);
         /* Stream close flushes strongly for graphics/external consumers. */
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_indirect_arg_flush);
         assert(!f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_indirect_arg_flush);
      }

      /* DRAW_INDIRECT is never admitted as a producer stage (only dst). */
      assert(!hk_dependency_is_compute_stream_ssbo_ex(
         &ind_as_src_dep, HK_CDM_SSBO_BARRIER_ALLOW_DRAW_INDIRECT_DST));

      /* Case (b): combined COMPUTE -> COMPUTE | DRAW_INDIRECT arms
       * pending_indirect_arg_flush on all pure_ssbo_weak chips and keeps the
       * weak barrier across single-die AGX3B/AGX3C when ind_weak holds. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &combined_ind_dep);
      if (pure_weak) {
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.pending_indirect_arg_flush);
         const bool indirect_needs_flush =
            f.cs.pending_indirect_arg_flush &&
            !agx_chip_cdm_indirect_arg_weak(f.dev.dev.chip);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, indirect_needs_flush,
                                         false);
         if (ind_weak) {
            assert(f.cs.stats.flushes == 0);
            assert(f.cs.pending_indirect_arg_flush);
         } else {
            assert(f.cs.stats.flushes == 1);
            assert(!f.cs.pending_indirect_arg_flush);
            assert(!f.cs.pending_ssbo_image_flush);
         }
      } else {
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_indirect_arg_flush);
      }

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }
}

static void
test_agx3_coherent_xfer_pure_ssbo_compute_deferral(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G16G, 16, 1},
      {AGX_CHIP_G17P, 16, 2},
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17C, 17, 4},
   };

   const VkMemoryBarrier2 xfer_to_cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo xfer_to_cs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_to_cs_mb,
   };

   const VkMemoryBarrier2 cs_to_cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo cs_to_cs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_to_cs_mb,
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = chips[ci].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* 1. Coherent global-store buffer transfer (FillBuffer/CopyBuffer/
       *    UpdateBuffer) -> TRANSFER_WRITE to COMPUTE/SSBO_READ barrier ->
       *    pure-SSBO compute consumer stays deferred with 0 strong flushes,
       *    and a following COMPUTE->COMPUTE SSBO barrier also stays weak. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_to_cs_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);

      /* Pure-SSBO direct compute dispatch skips the flush, keeping the
       * deferred transfer visibility flush armed. */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);

      /* Advance stream as if pure-SSBO compute ran with a weak tail. */
      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;

      /* Follow-on COMPUTE->COMPUTE SSBO barrier stays weak too. */
      hk_CmdPipelineBarrier2(cb, &cs_to_cs_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(f.cs.pending_ssbo_image_flush);

      /* Second pure-SSBO direct compute dispatch also skips flush. */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);

      /* Image/texel/RT/indirect consumer (needs_flush = true) materializes
       * the deferred flush immediately. */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.pending_xfer_requires_global_store);
      assert(!f.cs.pending_ssbo_image_flush);
      assert(!f.cs.has_unflushed_xfer_write);

      /* 2. Active VA alias forces immediate flush on the pure-SSBO compute
       *    consumer even if pending_xfer_requires_global_store was armed. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_to_cs_dep);
      assert(f.cs.stats.flushes == 0);
      p_atomic_set(&f.dev.alias_live, 1);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.pending_xfer_requires_global_store);
      p_atomic_set(&f.dev.alias_live, 0);

      /* 3. Stream close materializes the flush when only pure-SSBO compute
       *    consumers ran. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_to_cs_dep);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(f.cs.stats.flushes == 0);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.pending_xfer_requires_global_store);

      /* 4. Batched D3D12-style VkMemoryBarrier2 carrying explicit read-only
       *    and coherent shader-write srcAccessMask bits alongside
       *    TRANSFER_WRITE stays weak across consecutive global-store
       *    transfers and pure-SSBO dispatches, flushing only on an image
       *    consumer. */
      const VkMemoryBarrier2 batched_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                         VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                         VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COPY_BIT,
         .srcAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_INDEX_READ_BIT |
                          VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                          VK_ACCESS_2_UNIFORM_READ_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_TRANSFER_READ_BIT |
                          VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COPY_BIT,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_TRANSFER_READ_BIT |
                          VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      const VkDependencyInfo batched_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &batched_mb,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &batched_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);

      f.cmd.state.xfer_global_store_recording = true;
      f.cmd.in_meta = true;
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      f.cmd.in_meta = false;
      f.cmd.state.xfer_global_store_recording = false;
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);

      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_xfer_visibility_flush);

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }
}

static void
test_agx3_xfer_batched_att_and_ro_tex_deferral(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G16G, 16, 1},
      {AGX_CHIP_G17P, 16, 2},
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17C, 17, 4},
   };

   struct hk_shader pure_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
   };
   struct hk_shader ro_tex_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_images = true,
      .b.info.texture_state_count = 1,
   };
   struct hk_shader img_writer_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.writes_images = true,
   };
   struct hk_shader texel_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_texel_buffers = true,
   };
   struct hk_shader rq_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .b.info.uses_ray_traversal = true,
   };

   /* Batched D3D12-style COPY|RESOLVE|COMPUTE|attachment barrier whose
    * srcAccessMask carries coherent shader + attachment bits without
    * TRANSFER_WRITE. */
   const VkMemoryBarrier2 batched_no_xfer_w_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   const VkDependencyInfo batched_no_xfer_w_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &batched_no_xfer_w_mb,
   };

   /* Batched COPY|COMPUTE|attachment barrier carrying TRANSFER_WRITE and
    * attachment writes together. */
   const VkMemoryBarrier2 batched_with_att_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo batched_with_att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &batched_with_att_mb,
   };

   struct hk_image opt_img = {
      .vk.base.type = VK_OBJECT_TYPE_IMAGE,
      .vk.tiling = VK_IMAGE_TILING_OPTIMAL,
   };
   const VkMemoryBarrier2 cs_ssbo_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkImageMemoryBarrier2 att_same_layout_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = 0,
      .dstQueueFamilyIndex = 0,
      .image = hk_image_to_handle(&opt_img),
   };
   const VkDependencyInfo ssbo_plus_att_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_ssbo_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &att_same_layout_ib,
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = chips[ci].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* 1. Pure global-store meta shaders (CopyBuffer/FillBuffer/copy-batch)
       *    do not require an SSBO flush, whereas ordinary meta or texel-buffer
       *    meta shaders still do. */
      f.cmd.in_meta = true;
      f.cmd.state.xfer_global_store_recording = false;
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL));
      f.cmd.state.xfer_global_store_recording = true;
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL));
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &texel_cs, NULL));
      f.cmd.state.xfer_global_store_recording = false;
      f.cmd.in_meta = false;

      /* 2. Buffer-only global-store transfer keeps has_unflushed_xfer_image_write
       *    clear so optimal-texture-reading compute shaders stay deferred when
       *    no linear image/buffer alias is live; image/unknown transfers,
       *    storage-image writes, texel reads, ray traversal, and live linear
       *    image aliases still require a flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cmd.sync.xfer_dst = (struct hk_sync_xfer_dst){
         .img_bloom_known = true,
         .img_bloom = 0,
      };
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      assert(f.cs.has_unflushed_xfer_write);
      assert(!f.cs.has_unflushed_xfer_image_write);

      f.cmd.linear_img_deferred_ro_tex = false;
      assert(hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &ro_tex_cs,
                                                  NULL));
      assert(f.cmd.linear_img_deferred_ro_tex);
      assert(!hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs,
                                                   &img_writer_cs, NULL));
      assert(!hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &texel_cs,
                                                   NULL));
      assert(!hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &rq_cs,
                                                   NULL));

      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      assert(!hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &ro_tex_cs,
                                                   NULL));
      assert(hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &pure_cs,
                                                  NULL));
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);

      /* An image transfer (non-zero img_bloom) sets has_unflushed_xfer_image_write
       * and blocks texture-reading compute shaders while keeping pure SSBO ok. */
      f.cmd.sync.xfer_dst = (struct hk_sync_xfer_dst){
         .img_bloom_known = true,
         .img_bloom = 0x5ull,
      };
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      assert(f.cs.has_unflushed_xfer_image_write);
      assert(!hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &ro_tex_cs,
                                                   NULL));
      assert(hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &pure_cs,
                                                  NULL));

      /* An unknown transfer destination (img_bloom_known = false) fails closed. */
      f.cs.has_unflushed_xfer_image_write = false;
      f.cmd.sync.xfer_dst = (struct hk_sync_xfer_dst){0};
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      assert(f.cs.has_unflushed_xfer_image_write);
      assert(!hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &ro_tex_cs,
                                                   NULL));

      /* 3. End-to-end buffer-only transfer -> batched barrier (without
       *    TRANSFER_WRITE, with attachment writes) -> global-store meta copy
       *    -> optimal-texture-reading compute -> batched barrier (with
       *    TRANSFER_WRITE + attachment writes) -> stream close emits 0
       *    mid-stream flushes and 1 flush at stream close. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cs.has_unflushed_xfer_image_write = false;
      f.cmd.sync.xfer_dst = (struct hk_sync_xfer_dst){
         .img_bloom_known = true,
         .img_bloom = 0,
      };
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      assert(!f.cs.has_unflushed_xfer_image_write);

      hk_CmdPipelineBarrier2(cb, &batched_no_xfer_w_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(f.cmd.alias_sites.size > 0);

      f.cmd.in_meta = true;
      f.cmd.state.xfer_global_store_recording = true;
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL));
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      f.cmd.state.xfer_global_store_recording = false;
      f.cmd.in_meta = false;
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);

      const bool ro_xfer_flush =
         f.cs.pending_xfer_visibility_flush &&
         !hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &ro_tex_cs, NULL);
      const bool ro_ssbo_flush =
         hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex_cs, NULL);
      assert(!ro_xfer_flush && !ro_ssbo_flush);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs,
                                      ro_xfer_flush || ro_ssbo_flush, false);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);

      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_CmdPipelineBarrier2(cb, &batched_with_att_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.has_unflushed_xfer_write);
      assert(!f.cs.has_unflushed_xfer_image_write);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.pending_xfer_requires_global_store);

      /* Same batched barrier on an FS2CS stream (HK_SYNC_GFX) must flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cs.sync.kind |= HK_SYNC_GFX;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &batched_with_att_dep);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_xfer_visibility_flush);
      f.cs.sync.kind &= ~HK_SYNC_GFX;

      /* 4. Pure-SSBO compute stream with a batched same-layout attachment-write
       *    image barrier stays weak when !fs2cs_stream, and flushes on FS2CS. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cs.has_unflushed_xfer_write = false;
      f.cs.has_unflushed_xfer_image_write = false;
      hk_CmdPipelineBarrier2(cb, &ssbo_plus_att_img_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);

      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cs.has_unflushed_xfer_write = false;
      f.cs.has_unflushed_xfer_image_write = false;
      f.cs.sync.kind |= HK_SYNC_GFX;
      hk_CmdPipelineBarrier2(cb, &ssbo_plus_att_img_dep);
      assert(f.cs.stats.flushes == 1);
      f.cs.sync.kind &= ~HK_SYNC_GFX;

      f.cmd.sync.xfer_dst = (struct hk_sync_xfer_dst){0};
      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }
}

static void
test_agx3_linear_image_buffer_alias_tracking(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G17S, 17, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f.dev.dev.params.num_clusters_total = 2;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0x6000157cu;
   list_inithead(&f.dev.host_alias.cmd_buffers);
   simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
   u_rwlock_init(&f.dev.host_alias.patch_lock);
   simple_mtx_init(&f.dev.linear_alias_lock, mtx_plain);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct hk_shader ro_tex_shader = {0};
   ro_tex_shader.info.stage = MESA_SHADER_COMPUTE;
   ro_tex_shader.info.reads_images = true;
   ro_tex_shader.b.info.texture_state_count = 1;

   struct hk_device_memory mem_img = {0}, mem_buf = {0}, mem_ext = {0};
   hk_device_memory_init_linear_alias(&mem_img);
   hk_device_memory_init_linear_alias(&mem_buf);
   hk_device_memory_init_linear_alias(&mem_ext);
   mem_ext.vk.import_handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

   struct hk_image lin_img = {0};
   struct hk_buffer buf_other = {0}, buf_alias1 = {0}, buf_alias2 = {0};

   /* 1. Unaliased linear shader image on mem_img + buffer on separate mem_buf:
    *    live_linear_image_buffer_aliases stays 0 and weak-barrier deferral
    *    remains active. */
   hk_device_memory_note_linear_image_create(&f.dev, &lin_img, false);
   hk_device_memory_note_linear_image_bind(&f.dev, &mem_img, &lin_img, 0);
   hk_device_memory_note_buffer_bind(&f.dev, &mem_buf, &buf_other);
   assert(p_atomic_read(&mem_img.bound_linear_shader_images) == 1);
   assert(p_atomic_read(&mem_img.bound_buffers) == 0);
   assert(p_atomic_read(&mem_buf.bound_buffers) == 1);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);
   assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex_shader, NULL));
   assert(f.cmd.linear_img_deferred_ro_tex);

   /* Record a weak barrier site and register CB in host_alias.cmd_buffers. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   uint32_t *weak_word =
      (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *weak_word = 0x60000160u;
   const VkMemoryBarrier2 cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo cs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_mb,
   };
   hk_CmdPipelineBarrier2(cb, &cs_dep);
   assert(f.cs.stats.flushes == 0);
   assert(*weak_word == 0x60000160u);
   list_addtail(&f.cmd.alias_link, &f.dev.host_alias.cmd_buffers);
   p_atomic_set(&f.cmd.alias_registered, 1);

   /* 2. Binding buf_alias1 to the SAME mem_img creates a true alias (0 -> 1),
    *    patches the recorded CB's weak barrier word to strong, and disables
    *    deferral for subsequent shaders. */
   hk_device_memory_note_buffer_bind(&f.dev, &mem_img, &buf_alias1);
   assert(p_atomic_read(&mem_img.bound_buffers) == 1);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   assert(*weak_word == 0x6000157cu);
   assert(p_atomic_read(&f.cmd.alias_patched) == 1);
   assert(p_atomic_read(&f.cmd.alias_registered) == 0);
   assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex_shader, NULL));

   /* 3. Second aliased buffer keeps alias count at 1; destroying both buffers
    *    returns live_linear_image_buffer_aliases to 0 and restores deferral. */
   hk_device_memory_note_buffer_bind(&f.dev, &mem_img, &buf_alias2);
   assert(p_atomic_read(&mem_img.bound_buffers) == 2);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_alias1);
   assert(p_atomic_read(&mem_img.bound_buffers) == 1);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_alias2);
   assert(p_atomic_read(&mem_img.bound_buffers) == 0);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);
   assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex_shader, NULL));

   /* 4. Freeing VkDeviceMemory before destroying bound buffer + linear image
    *    unlinks safely and drops live_linear_image_buffer_aliases to 0. */
   hk_device_memory_note_buffer_bind(&f.dev, &mem_img, &buf_alias1);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_free_linear_alias(&f.dev, &mem_img);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_alias1);
   hk_device_memory_note_linear_image_destroy(&f.dev, &lin_img);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_other);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   /* 5. Sparse/external linear shader image and sparse buffer bind are
    *    conservatively tracked as aliased. */
   struct hk_image sparse_lin = {0}, ext_lin = {0};
   hk_device_memory_note_linear_image_create(&f.dev, &sparse_lin, true);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_linear_image_destroy(&f.dev, &sparse_lin);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   hk_device_memory_note_linear_image_create(&f.dev, &ext_lin, false);
   hk_device_memory_note_linear_image_bind(&f.dev, &mem_ext, &ext_lin, 0);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_linear_image_destroy(&f.dev, &ext_lin);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   hk_device_memory_init_linear_alias(&mem_img);
   hk_device_memory_note_linear_image_create(&f.dev, &lin_img, false);
   hk_device_memory_note_linear_image_bind(&f.dev, &mem_img, &lin_img, 0);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);
   hk_device_memory_note_sparse_buffer_bind(&f.dev, &mem_img);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_free_linear_alias(&f.dev, &mem_img);
   hk_device_memory_note_linear_image_destroy(&f.dev, &lin_img);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   /* 6. Without host_alias.dynamic, post-record buffer binds cannot patch
    *    recorded weak barriers, so creating any linear shader image must keep
    *    the sticky flush decision at record time even while live aliases == 0. */
   f.dev.host_alias.dynamic = false;
   f.dev.had_linear_shader_image = 0;
   f.dev.live_linear_image_buffer_aliases = 0;
   f.cmd.linear_img_deferred_ro_tex = false;
   assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex_shader, NULL));
   struct hk_image non_dyn_lin = {0};
   struct hk_device_memory mem_nondyn = {0};
   hk_device_memory_init_linear_alias(&mem_nondyn);
   hk_device_memory_note_linear_image_create(&f.dev, &non_dyn_lin, false);
   hk_device_memory_note_linear_image_bind(&f.dev, &mem_nondyn, &non_dyn_lin, 0);
   assert(p_atomic_read(&f.dev.had_linear_shader_image) == 1);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);
   assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex_shader, NULL));
   hk_device_memory_note_linear_image_destroy(&f.dev, &non_dyn_lin);
   hk_device_memory_note_free_linear_alias(&f.dev, &mem_nondyn);

   util_dynarray_fini(&f.cmd.alias_sites);
   simple_mtx_destroy(&f.dev.linear_alias_lock);
   u_rwlock_destroy(&f.dev.host_alias.patch_lock);
   simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
   fixture_fini(&f);
}

static void
test_agx3_optimal_image_and_buffer_only_barriers(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G17S, 17, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   list_inithead(&f.dev.host_alias.cmd_buffers);
   simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
   u_rwlock_init(&f.dev.host_alias.patch_lock);
   util_dynarray_init(&f.cmd.alias_sites, NULL);
   f.dev.dev.params.num_clusters_total = 4;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0x6000157cu;
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct hk_shader img_writer = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.writes_images = true,
   };
   struct hk_shader pure_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
   };

   const VkBufferMemoryBarrier2 buf_bar = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .srcQueueFamilyIndex = 0,
      .dstQueueFamilyIndex = 0,
   };
   const VkDependencyInfo buf_only_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &buf_bar,
   };
   const VkMemoryBarrier2 mem_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo mem_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem_bar,
   };
   struct hk_image opt_img = {
      .vk.base.type = VK_OBJECT_TYPE_IMAGE,
      .vk.tiling = VK_IMAGE_TILING_OPTIMAL,
   };
   const VkImageMemoryBarrier2 img_rw_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = 0,
      .dstQueueFamilyIndex = 0,
      .image = hk_image_to_handle(&opt_img),
   };
   const VkDependencyInfo img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_rw_bar,
   };
   const VkImageMemoryBarrier2 img_noop_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = 0,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = 0,
      .dstQueueFamilyIndex = 0,
      .image = hk_image_to_handle(&opt_img),
   };
   const VkDependencyInfo buf_plus_noop_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &buf_bar,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_noop_bar,
   };
   const VkDependencyInfo buf_plus_rw_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &buf_bar,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &img_rw_bar,
   };

   /* 1. Linear shader image refcount 0 -> 1 -> 2 -> 1 -> 0 lifecycle and
    *    optimal writes_images deferral + pre-submit alias patching. */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.linear_img_deferred_ro_tex = false;
   hk_CmdPipelineBarrier2(cb, &buf_only_dep);
   assert(f.cs.stats.flushes == 0);
   assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL));
   assert(f.cmd.linear_img_deferred_ro_tex);
   hk_agx3_prepare_cdm_dispatch_ex(
      &f.cmd, &f.cs,
      hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL),
      hk_agx3_shader_writes_images_for_cdm(&f.cmd, &img_writer));
   assert(f.cs.stats.flushes == 0);
   assert(f.cmd.state.cs.cdm_stream_has_images);

   /* 0 -> 1 triggers device-wide patching of linear_img_deferred_ro_tex CBs,
    * 1 -> 2 -> 1 keeps flush required, 1 -> 0 restores deferral for new CBs. */
   list_addtail(&f.cmd.alias_link, &f.dev.host_alias.cmd_buffers);
   p_atomic_set(&f.cmd.alias_registered, 1);
   p_atomic_set(&f.cmd.alias_patched, 0);
   assert(p_atomic_inc_return(&f.dev.live_linear_image_buffer_aliases) == 1);
   assert(hk_device_patch_linear_image_sites(&f.dev) == 1);
   assert(p_atomic_read(&f.cmd.alias_patched) == 1);
   assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL));
   assert(p_atomic_inc_return(&f.dev.live_linear_image_buffer_aliases) == 2);
   assert(p_atomic_dec_return(&f.dev.live_linear_image_buffer_aliases) == 1);
   assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL));
   assert(p_atomic_dec_return(&f.dev.live_linear_image_buffer_aliases) == 0);
   assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL));

   /* 2. Pure VkBufferMemoryBarrier2 after optimal writes_images stays weak,
    *    sets linear_img_deferred_ro_tex + alias patch site, preserves
    *    cdm_stream_has_images, and subsequent VkImageMemoryBarrier2 flushes. */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.linear_img_deferred_ro_tex = false;
   f.cmd.state.cs.cdm_stream_has_images = true;
   uint32_t *weak_word =
      (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *weak_word = 0x60000160u;

   hk_CmdPipelineBarrier2(cb, &buf_only_dep);
   assert(f.cs.stats.flushes == 0);
   assert(*weak_word == 0x60000160u);
   assert(f.cmd.state.cs.cdm_stream_has_images);
   assert(f.cs.pending_ssbo_image_flush);
   assert(f.cmd.linear_img_deferred_ro_tex);
   assert(f.cmd.alias_sites.size == sizeof(struct hk_alias_site));

   /* Next pure compute dispatch keeps weak barrier and cdm_stream_has_images. */
   hk_agx3_prepare_cdm_dispatch_ex(
      &f.cmd, &f.cs,
      hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL),
      hk_agx3_shader_writes_images_for_cdm(&f.cmd, &pure_cs));
   assert(f.cs.stats.flushes == 0);
   assert(f.cmd.state.cs.cdm_stream_has_images);

   /* Subsequent VkImageMemoryBarrier2 MUST emit strong 0x5 and clear flag. */
   f.cs.current = f.stream + 128;
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.stats.cmds++;
   hk_CmdPipelineBarrier2(cb, &img_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(!f.cmd.state.cs.cdm_stream_has_images);

   /* 3. Pure VkBufferMemoryBarrier2 + no-op VkImageMemoryBarrier2 stays weak,
    *    while subsequent VkMemoryBarrier2 flushes strongly. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_CmdPipelineBarrier2(cb, &buf_plus_noop_img_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cmd.state.cs.cdm_stream_has_images);

   f.cs.current = f.stream + 128;
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.stats.cmds++;
   hk_CmdPipelineBarrier2(cb, &mem_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(!f.cmd.state.cs.cdm_stream_has_images);

   /* 4. VkBufferMemoryBarrier2 + image barrier with availability/visibility
    *    work flushes immediately when cdm_stream_has_images is set. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_CmdPipelineBarrier2(cb, &buf_plus_rw_img_dep);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cmd.state.cs.cdm_stream_has_images);

   /* 5. Pure VkBufferMemoryBarrier2 after optimal writes_images followed by
    *    stream close (hk_cdm_end_stream_flush) MUST emit strong flush. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_CmdPipelineBarrier2(cb, &buf_only_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cmd.state.cs.cdm_stream_has_images);
   assert(f.cs.pending_ssbo_image_flush);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(!f.cmd.state.cs.cdm_stream_has_images);

   /* 6. Live linear shader image disables buffer-only deferral when
    *    cdm_stream_has_images is set; submit-time patching upgrades recorded
    *    sites if a linear image arrives before submission. */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.linear_img_deferred_ro_tex = false;
   p_atomic_set(&f.cmd.alias_patched, 0);
   f.cmd.state.cs.cdm_stream_has_images = true;
   weak_word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *weak_word = 0x60000160u;
   hk_CmdPipelineBarrier2(cb, &buf_only_dep);
   assert(f.cs.stats.flushes == 0);
   assert(*weak_word == 0x60000160u);

   p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
   struct vk_command_buffer *sub_cb = &f.cmd.vk;
   hk_submit_patch_linear_image_sites(&f.dev, &sub_cb, 1);
   assert(*weak_word == 0x6000157cu);
   assert(p_atomic_read(&f.cmd.alias_patched) == 1);

   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_CmdPipelineBarrier2(cb, &buf_only_dep);
   assert(f.cs.stats.flushes == 1);
   p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);

   /* 7. Texel buffer stores are PBE writes of a VkBuffer, which a buffer
    * barrier does publish. It stays weak all the same: later launches see PBE
    * writes at the same address (brl-vulkan-texel-store-barrier tests that on
    * the GPU). A launch that reads texel buffers, a VkMemoryBarrier2 and the
    * end of the stream still flush. */
   struct hk_shader texel_writer = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_texel_buffers = true, /* set for stores, too */
      .info.writes_images = true,
   };
   struct hk_shader texel_reader = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_texel_buffers = true,
   };
   enum { TEXEL_READ, MEMORY_BARRIER, STREAM_END, NUM_FLUSH_CAUSES };
   for (unsigned cause = 0; cause < NUM_FLUSH_CAUSES; ++cause) {
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.cmd.state.cs.cdm_stream_has_images = false;
      weak_word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
      *weak_word = 0x60000160u;

      hk_agx3_prepare_cdm_dispatch_ex(
         &f.cmd, &f.cs,
         hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &texel_writer, NULL),
         hk_agx3_shader_writes_images_for_cdm(&f.cmd, &texel_writer));
      assert(f.cmd.state.cs.cdm_stream_has_images);
      hk_CmdPipelineBarrier2(cb, &buf_only_dep);
      hk_agx3_prepare_cdm_dispatch_ex(
         &f.cmd, &f.cs,
         hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL),
         hk_agx3_shader_writes_images_for_cdm(&f.cmd, &pure_cs));
      assert(f.cs.stats.flushes == 0);
      assert(*weak_word == 0x60000160u);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      if (cause == TEXEL_READ) {
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &texel_reader,
                                                    NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &texel_reader));
      } else if (cause == MEMORY_BARRIER) {
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &mem_dep);
      } else {
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      }
      assert(f.cs.stats.flushes == 1);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
   }

   util_dynarray_fini(&f.cmd.alias_sites);
   u_rwlock_destroy(&f.dev.host_alias.patch_lock);
   simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
   fixture_fini(&f);
}

/* Transfers between buffers whose memory has one GPU address, recorded while
 * other memory of the device has a second one (alias_live). */
#define WEAK_RECORD 0x60000160u

static void
alias_copy_fixture_init(struct fixture *f, enum agx_chip chip, unsigned gen,
                        unsigned clusters, uint32_t alias_live)
{
   fixture_init(f, chip, gen, 0);
   list_inithead(&f->cmd.control_streams);
   list_addtail(&f->cs.node, &f->cmd.control_streams);
   f->cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->dev.dev.params.num_clusters_total = clusters;
   f->dev.dev.params.num_dies = chip == AGX_CHIP_G17D ? 2 : 1;
   f->dev.host_alias.dynamic = true;
   f->dev.host_alias.flush_word = 0x6000157cu;
   p_atomic_set(&f->dev.alias_live, alias_live);
}

static void
alias_copy_fixture_fini(struct fixture *f)
{
   util_dynarray_fini(&f->cmd.alias_sites);
   fixture_fini(f);
}

static uint32_t
memory_flush_record(const struct fixture *f)
{
   uint8_t packed[AGX3_CDM_BARRIER_SIZE];
   uint32_t word;
   static_assert(sizeof(packed) == sizeof(word), "one-word CDM barrier");
   assert(hk_cdm_pack_visibility_flush(&f->dev, true, packed));
   memcpy(&word, packed, sizeof(word));
   assert(word != WEAK_RECORD);
   return word;
}

static unsigned
count_records(const struct fixture *f, uint32_t record)
{
   unsigned count = 0;
   for (const uint32_t *w = f->cs.start; w < (uint32_t *)f->cs.current; ++w)
      count += *w == record;
   return count;
}

/* A launch's packet and its weak ordering record. */
static void
emit_weak_launch(struct fixture *f)
{
   uint32_t *launch = f->cs.current;
   launch[0] = 0;
   launch[1] = WEAK_RECORD;
   f->cs.current = launch + 2;
   f->cs.weak_barrier_end = f->cs.current;
   f->cs.app_dispatch_end = NULL;
   f->cs.overlap_precomp_end = NULL;
}

static void
begin_copy_state(struct fixture *f, bool one_address, bool global_store)
{
   f->cmd.in_meta = true;
   f->cmd.sync.xfer_depth = 1;
   f->cmd.state.xfer_upload_recording = true;
   f->cmd.state.xfer_global_store_recording = global_store;
   f->cmd.state.xfer_one_address_recording = one_address;
   hk_sync_note_xfer_write(&f->cmd, &f->cs);
}

static void
end_copy_state(struct fixture *f)
{
   f->cmd.in_meta = false;
   f->cmd.sync.xfer_depth = 0;
   f->cmd.state.xfer_upload_recording = false;
   f->cmd.state.xfer_global_store_recording = false;
   f->cmd.state.xfer_one_address_recording = false;
}

/* The stream side of a copy's launch, as the native dispatch paths do it. */
static void
record_copy(struct fixture *f, bool one_address, bool global_store)
{
   begin_copy_state(f, one_address, global_store);
   const bool launch_one_address = hk_cmd_xfer_one_address(&f->cmd);
   assert(launch_one_address == (one_address && global_store));
   hk_agx3_prepare_cdm_launch(
      &f->cmd, &f->cs, true,
      hk_agx3_shader_writes_images_for_cdm(&f->cmd, NULL), launch_one_address);
   emit_weak_launch(f);
   hk_cdm_count_launch(&f->cs, launch_one_address);
   end_copy_state(f);
}

/* Any launch that does not go through hk_cdm_count_launch(). */
static void
record_other_launch(struct fixture *f, bool needs_flush, bool writes_images)
{
   hk_agx3_prepare_cdm_dispatch_ex(&f->cmd, &f->cs, needs_flush, writes_images);
   emit_weak_launch(f);
   f->cs.stats.cmds++;
}

static void
record_memory_barrier(struct fixture *f, VkPipelineStageFlags2 src_stage,
                      VkAccessFlags2 src_access,
                      VkPipelineStageFlags2 dst_stage,
                      VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &dep);
}

/* An application's copy-to-copy barrier, and the one the driver records after
 * a queued batch that stayed open across one (hk_copy_pending_flush()). */
static void
record_copy_barrier(struct fixture *f, bool synthetic)
{
   if (synthetic) {
      record_memory_barrier(
         f, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         VK_ACCESS_2_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
         VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
   } else {
      record_memory_barrier(
         f, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
   }
}

static const struct {
   enum agx_chip chip;
   unsigned gen, clusters;
} alias_copy_chips[] = {
   {AGX_CHIP_G15S, 15, 2},
   {AGX_CHIP_G16G, 16, 1},
   {AGX_CHIP_G17P, 17, 1},
   {AGX_CHIP_G17S, 17, 2},
   {AGX_CHIP_G17C, 17, 4},
};

/* Launches and flushes of two compute streams captured on G17S, recorded here
 * as copies and barriers. Copies that may reach their memory through a
 * second address need a memory-scoped flush at every barrier; copies between
 * one-address buffers need the one that ends the stream. */
static void
test_agx3_one_address_copy_stream_flushes(void)
{
   static const struct {
      unsigned launches, barriers;
   } streams[] = {{1939, 562}, {2440, 644}};

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      for (unsigned s = 0; s < ARRAY_SIZE(streams); ++s) {
         for (unsigned one_address = 0; one_address < 2; ++one_address) {
            const unsigned launches = streams[s].launches;
            struct fixture f;
            alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                                    alias_copy_chips[c].gen,
                                    alias_copy_chips[c].clusters, 1);
            const uint32_t flush = memory_flush_record(&f);

            unsigned barriers = 0;
            for (unsigned i = 0; i < launches; ++i) {
               record_copy(&f, one_address, true);
               if ((i + 1) * streams[s].barriers / launches != barriers) {
                  record_copy_barrier(&f, barriers & 1);
                  barriers++;
               }
            }
            assert(barriers == streams[s].barriers);
            assert(f.cs.stats.cmds == launches);
            assert(f.cs.stats.flushes == (one_address ? 0 : barriers));
            assert(f.cs.pending_xfer_one_address == one_address);
            assert(count_records(&f, flush) == f.cs.stats.flushes);

            hk_cdm_end_stream_flush(&f.cmd, &f.cs);
            assert(f.cs.stats.flushes == (one_address ? 1 : barriers));
            assert(count_records(&f, flush) == f.cs.stats.flushes);
            assert(count_records(&f, WEAK_RECORD) ==
                   launches - f.cs.stats.flushes);
            assert(f.cs.memory_flush_end == f.cs.current);
            assert(!f.cs.pending_xfer_visibility_flush);
            assert(!f.cs.pending_xfer_requires_global_store);
            assert(!f.cs.pending_xfer_one_address);
            /* A patch site would become a flush at submission. */
            assert(f.cmd.alias_sites.size == 0);
            alias_copy_fixture_fini(&f);
         }
      }
   }
}

/* Whatever may use another address takes the memory-scoped flush first. */
static void
test_agx3_one_address_copy_consumers(void)
{
   enum consumer {
      ALIASED_COPY,
      PBE_COPY,
      NESTED_HELPER,
      NESTED_DEFERRED_CLEAR,
      APP_SSBO,
      APP_IMAGE,
      APP_SSBO_ALIAS_GONE,
      PLAIN_CACHE_FLUSH,
      NUM_CONSUMERS,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      for (unsigned consumer = 0; consumer < NUM_CONSUMERS; ++consumer) {
         struct fixture f;
         alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                                 alias_copy_chips[c].gen,
                                 alias_copy_chips[c].clusters, 1);
         const uint32_t flush = memory_flush_record(&f);

         record_copy(&f, true, true);
         record_copy_barrier(&f, false);
         record_copy(&f, true, true);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_xfer_visibility_flush);
         assert(f.cs.pending_xfer_one_address);
         const uint32_t *tail = (uint32_t *)f.cs.current - 1;
         assert(*tail == WEAK_RECORD);

         switch (consumer) {
         case ALIASED_COPY:
            record_copy(&f, false, true);
            break;
         case PBE_COPY:
            record_copy(&f, true, false);
            assert(f.cmd.state.cs.cdm_stream_has_images);
            break;
         case NESTED_HELPER:
            /* Queued immediate writes launch while the copy is recorded. */
            begin_copy_state(&f, true, true);
            record_other_launch(&f, true, false);
            end_copy_state(&f);
            break;
         case NESTED_DEFERRED_CLEAR:
            begin_copy_state(&f, true, true);
            f.cmd.state.deferred_clear_flushing = true;
            assert(!hk_cmd_xfer_one_address(&f.cmd));
            hk_agx3_prepare_cdm_launch(&f.cmd, &f.cs, true, false,
                                       hk_cmd_xfer_one_address(&f.cmd));
            f.cmd.state.deferred_clear_flushing = false;
            end_copy_state(&f);
            break;
         case APP_SSBO:
            record_other_launch(&f, false, false);
            break;
         case APP_IMAGE:
            record_other_launch(&f, true, true);
            break;
         case APP_SSBO_ALIAS_GONE:
            p_atomic_set(&f.dev.alias_live, 0);
            record_other_launch(&f, false, false);
            break;
         case PLAIN_CACHE_FLUSH:
            /* Plain flush (e.g. vkCmdResetQueryPool between transfer barrier
             * and aliased read on G16/G17P) must upgrade to memory scope
             * rather than dropping pending_xfer_one_address. */
            hk_cdm_cache_flush(&f.dev, &f.cs);
            assert(f.cs.memory_flush_end == f.cs.current);
            record_copy(&f, false, true);
            break;
         }

         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_xfer_visibility_flush);
         assert(!f.cs.pending_xfer_requires_global_store);
         assert(!f.cs.pending_xfer_one_address);
         assert(*tail != WEAK_RECORD);
         if (consumer == APP_SSBO_ALIAS_GONE) {
            /* A resource created before submission may alias again. */
            assert(*tail == flush ||
                   (f.cmd.alias_sites.size &&
                    util_dynarray_top_ptr(&f.cmd.alias_sites,
                                          struct hk_alias_site)->word == tail));
         } else {
            assert(*tail == flush);
         }
         alias_copy_fixture_fini(&f);
      }
   }
}

/* Only a dependency between transfers may stay weak, and only while nothing
 * else in the stream awaits a memory-scoped flush. */
static void
test_agx3_one_address_copy_barrier_scope(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;
      struct fixture f;

      /* 1. Work of any other kind earlier in the stream: the next barrier
       *    flushes it, and the copies after that flush defer again. */
      for (unsigned app = 0; app < 2; ++app) {
         alias_copy_fixture_init(&f, chip, gen, clusters, 1);
         if (app)
            record_other_launch(&f, false, false);
         else
            record_copy(&f, false, true);
         record_copy(&f, true, true);
         assert(f.cs.one_address_cmds != f.cs.stats.cmds);
         record_copy_barrier(&f, false);
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.memory_flush_end == f.cs.current);

         for (unsigned i = 0; i < 8; ++i) {
            record_copy(&f, true, true);
            record_copy_barrier(&f, i & 1);
            assert(f.cs.stats.flushes == 1);
            assert(f.cs.pending_xfer_one_address);
         }
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.stats.flushes == 2);
         assert(f.cs.memory_flush_end == f.cs.current);
         alias_copy_fixture_fini(&f);
      }

      /* 2. A copy through a second address after a deferred one flushes
       *    before it and at the next barrier. */
      alias_copy_fixture_init(&f, chip, gen, clusters, 1);
      record_copy(&f, true, true);
      record_copy_barrier(&f, false);
      record_copy(&f, false, true);
      assert(f.cs.stats.flushes == 1);
      record_copy_barrier(&f, false);
      assert(f.cs.stats.flushes == 2);
      assert(f.cs.memory_flush_end == f.cs.current);
      alias_copy_fixture_fini(&f);

      /* 3. ALL_COMMANDS reaches more than transfers. */
      alias_copy_fixture_init(&f, chip, gen, clusters, 1);
      record_copy(&f, true, true);
      record_memory_barrier(
         &f, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_one_address);
      alias_copy_fixture_fini(&f);

      /* 4. A copy-to-shader barrier after a deferred one: the shader's launch
       *    takes the flush. */
      alias_copy_fixture_init(&f, chip, gen, clusters, 1);
      record_copy(&f, true, true);
      record_copy_barrier(&f, false);
      record_copy(&f, true, true);
      record_memory_barrier(
         &f, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
      record_other_launch(&f, false, false);
      assert(f.cs.stats.flushes == 1);
      assert(count_records(&f, memory_flush_record(&f)) == 1);
      alias_copy_fixture_fini(&f);

      /* 5. Without a second address anywhere nothing changes: no flush, and
       *    every barrier's record is a patch site. */
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      for (unsigned i = 0; i < 8; ++i) {
         record_copy(&f, true, true);
         record_copy_barrier(&f, false);
      }
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.pending_xfer_one_address);
      assert(util_dynarray_num_elements(&f.cmd.alias_sites,
                                        struct hk_alias_site) == 8);

      /* 6. A second address appears during recording: later barriers defer
       *    under the one-address rule and record no more sites. */
      p_atomic_set(&f.dev.alias_live, 1);
      record_copy(&f, true, true);
      record_copy_barrier(&f, false);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_one_address);
      assert(util_dynarray_num_elements(&f.cmd.alias_sites,
                                        struct hk_alias_site) == 8);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.memory_flush_end == f.cs.current);
      alias_copy_fixture_fini(&f);
   }

   /* 7. Dual-die M5 needs memory scope at every barrier whatever the
    *    addresses are. */
   for (uint32_t alias_live = 0; alias_live < 2; ++alias_live) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G17D, 17, 8, alias_live);
      for (unsigned i = 0; i < 4; ++i) {
         record_copy(&f, true, true);
         record_copy_barrier(&f, i & 1);
         assert(f.cs.stats.flushes == i + 1);
         assert(f.cs.memory_flush_end == f.cs.current);
      }
      alias_copy_fixture_fini(&f);
   }
}

/* Copies behind COPY.write -> COPY.read and COPY.read -> COPY.write in turns.
 * The second barrier makes no write available, but it continues the dependency
 * chain of the first (hk_dependency_chain_links()), so it is judged as a
 * dependency from the writes. Copies between one-address buffers stay weak
 * behind it all the same. */
static void
record_copy_turn(struct fixture *f, bool read_to_write)
{
   record_memory_barrier(
      f, VK_PIPELINE_STAGE_2_COPY_BIT,
      read_to_write ? VK_ACCESS_2_TRANSFER_READ_BIT
                    : VK_ACCESS_2_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_2_COPY_BIT,
      read_to_write ? VK_ACCESS_2_TRANSFER_WRITE_BIT
                    : VK_ACCESS_2_TRANSFER_READ_BIT);
}

static void
test_agx3_one_address_copy_chains(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;
      struct fixture f;

      /* 1. No flush until the stream ends. Copies that may use a second
       *    address flush where their writes are made available, and then no
       *    chain is left to continue. */
      for (unsigned one_address = 0; one_address < 2; ++one_address) {
         alias_copy_fixture_init(&f, chip, gen, clusters, 1);
         const uint32_t flush = memory_flush_record(&f);
         for (unsigned i = 0; i < 16; ++i) {
            record_copy(&f, one_address, true);
            record_copy_turn(&f, i & 1);
            assert(f.cs.stats.flushes == (one_address ? 0 : i / 2 + 1));
            assert(f.cs.pending_xfer_visibility_flush == one_address);
            assert(f.cs.pending_xfer_one_address == one_address);
         }
         assert(f.cmd.alias_sites.size == 0);
         if (one_address) {
            hk_cdm_end_stream_flush(&f.cmd, &f.cs);
            assert(f.cs.stats.flushes == 1);
            assert(f.cs.memory_flush_end == f.cs.current);
            assert(!f.cs.pending_xfer_one_address);
            assert(f.cmd.alias_sites.size == 0);
         }
         assert(count_records(&f, flush) == f.cs.stats.flushes);
         alias_copy_fixture_fini(&f);
      }

      /* 2. Behind the chain, whatever may use another address takes the
       *    memory-scoped flush first: a copy, or application work. */
      for (unsigned app = 0; app < 2; ++app) {
         alias_copy_fixture_init(&f, chip, gen, clusters, 1);
         const uint32_t flush = memory_flush_record(&f);
         for (unsigned i = 0; i < 2; ++i) {
            record_copy(&f, true, true);
            record_copy_turn(&f, i & 1);
         }
         assert(f.cs.stats.flushes == 0);
         const uint32_t *tail = (uint32_t *)f.cs.current - 1;
         if (app)
            record_other_launch(&f, false, false);
         else
            record_copy(&f, false, true);
         assert(f.cs.stats.flushes == 1);
         assert(*tail == flush);
         assert(!f.cs.pending_xfer_visibility_flush);
         assert(!f.cs.pending_xfer_one_address);
         alias_copy_fixture_fini(&f);
      }

      /* 3. The second address appears between the two barriers. The first one
       *    left a patch site, which covers the writes before it, and no mark.
       *    The second leaves no site but sets the mark, so a copy through the
       *    other address takes the flush, as it does behind a single
       *    transfer-to-transfer barrier. */
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      const uint32_t flush = memory_flush_record(&f);
      record_copy(&f, true, true);
      record_copy_turn(&f, false);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.pending_xfer_one_address);
      assert(util_dynarray_num_elements(&f.cmd.alias_sites,
                                        struct hk_alias_site) == 1);
      p_atomic_set(&f.dev.alias_live, 1);
      record_copy(&f, true, true);
      record_copy_turn(&f, true);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_one_address);
      assert(util_dynarray_num_elements(&f.cmd.alias_sites,
                                        struct hk_alias_site) == 1);
      const uint32_t *tail = (uint32_t *)f.cs.current - 1;
      record_copy(&f, false, true);
      assert(f.cs.stats.flushes == 1);
      assert(*tail == flush);
      alias_copy_fixture_fini(&f);
   }

   /* 4. Dual-die M5 flushes every RAW transfer barrier (i = 0, 2) with memory
    *    scope (0x6000157c) while keeping pure WAR transfer barriers (i = 1, 3:
    *    TRANSFER_READ -> TRANSFER_WRITE, zero writes to publish) on its
    *    ordering record with has_unflushed_xfer_write preserved until the next
    *    RAW barrier or stream close. */
   struct fixture f;
   alias_copy_fixture_init(&f, AGX_CHIP_G17D, 17, 8, 1);
   unsigned expected_flushes = 0;
   for (unsigned i = 0; i < 4; ++i) {
      record_copy(&f, true, true);
      record_copy_turn(&f, i & 1);
      if ((i & 1) == 0) {
         expected_flushes++;
         assert(f.cs.memory_flush_end == f.cs.current);
      } else {
         assert(f.cs.has_unflushed_xfer_write);
         assert(!f.cs.app_dispatch_end && !f.cs.overlap_precomp_end);
      }
      assert(f.cs.stats.flushes == expected_flushes);
   }
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.stats.flushes == expected_flushes + 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   alias_copy_fixture_fini(&f);
}

static void
test_buffer_has_one_address(void)
{
   struct hk_buffer buffer = {0};

   /* Unbound, or bound to memory that is shared, exportable or imported. */
   assert(!hk_buffer_has_one_address(NULL));
   assert(!hk_buffer_has_one_address(&buffer));
   buffer.storage_backing_handle = 1;
   assert(hk_buffer_has_one_address(&buffer));
   /* Sparse, or a capture/replay address. */
   buffer.va = (struct agx_va *)&buffer;
   assert(!hk_buffer_has_one_address(&buffer));
}

struct precomp_barrier_fixture {
   struct fixture base;
   struct hk_physical_device physical;
   struct agx_bo prog_bo;
   struct agx_precompiled_shader prog;
   struct agx_bo txf_prog_bo;
   struct agx_precompiled_shader txf_prog;
   struct agx_va code_va;
   struct agx_bo code_bo;
   struct hk_linked_shader linked;
   struct agx_va ioto_va;
   struct agx_bo ioto_bo;
   uint8_t main_buf[0x4000];
   uint8_t root_buf[0x4000];
   uint8_t usc_buf[0x4000];
   uint8_t ioto_buf[0x4000];
};

static void
precomp_barrier_fixture_init(struct precomp_barrier_fixture *pf,
                             enum agx_chip chip, uint32_t gpu_gen,
                             uint32_t perftest)
{
   memset(pf, 0, sizeof(*pf));
   fixture_init(&pf->base, chip, gpu_gen, perftest);

   pf->physical.vk.properties.maxComputeSharedMemorySize = 32768;
   pf->physical.vk.properties.maxComputeWorkGroupInvocations = 1024;
   pf->base.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   pf->base.dev.vk.physical = &pf->physical.vk;
   pf->base.dev.vk.alloc = *vk_default_allocator();
   pf->base.dev.dev.shader_base = UINT64_C(0x100000000);
   pf->base.dev.dev.params.num_clusters_total =
      chip == AGX_CHIP_G17D ? 8 : 2;
   pf->base.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&pf->base.cmd.control_streams);
   pf->base.cmd.large_bos = UTIL_DYNARRAY_INIT;

   list_inithead(&pf->base.cmd.uploader.main.bos);
   pf->base.cmd.uploader.main.map = pf->main_buf;
   pf->base.cmd.uploader.main.capacity = sizeof(pf->main_buf);
   pf->base.cmd.uploader.main.base = UINT64_C(0x30000000);
   pf->base.cmd.uploader.main.cpu_cached = true;

   list_inithead(&pf->base.cmd.uploader.root.bos);
   pf->base.cmd.uploader.root.map = pf->root_buf;
   pf->base.cmd.uploader.root.capacity = sizeof(pf->root_buf);
   pf->base.cmd.uploader.root.base = UINT64_C(0x31000000);
   pf->base.cmd.uploader.root.cpu_cached = true;

   list_inithead(&pf->base.cmd.uploader.usc.bos);
   pf->base.cmd.uploader.usc.map = pf->usc_buf;
   pf->base.cmd.uploader.usc.capacity = sizeof(pf->usc_buf);
   pf->base.cmd.uploader.usc.base = UINT64_C(0x32000000);
   pf->base.cmd.uploader.usc.cpu_cached = true;

   pf->ioto_va = (struct agx_va){
      .addr = UINT64_C(0x10000090000),
      .size_B = sizeof(pf->ioto_buf),
   };
   pf->ioto_bo.dev = &pf->base.dev.dev;
   pf->ioto_bo.va = &pf->ioto_va;
   pf->ioto_bo.size = sizeof(pf->ioto_buf);
   pf->ioto_bo.flags = AGX_BO_HOST_PTR;
   pf->ioto_bo._map = pf->ioto_buf;
   pf->base.cmd.ioto.bo = &pf->ioto_bo;
   pf->base.cmd.ioto.map = pf->ioto_buf;
   pf->base.cmd.ioto.base = pf->ioto_va.addr;
   pf->base.cmd.ioto.capacity = sizeof(pf->ioto_buf);

   pf->prog_bo.dev = &pf->base.dev.dev;
   p_atomic_set(&pf->prog_bo.refcnt, 64);
   pf->prog.bo = &pf->prog_bo;
   pf->prog.ptr = UINT64_C(0x1000003c0);
   pf->prog.info.main_size = 64;
   pf->prog.info.nr_gprs = 8;
   pf->prog.info.agx3_staging_known = true;
   pf->prog.b.workgroup = (struct agx_workgroup){32, 1, 1};

   pf->txf_prog_bo.dev = &pf->base.dev.dev;
   p_atomic_set(&pf->txf_prog_bo.refcnt, 64);
   pf->txf_prog = pf->prog;
   pf->txf_prog.bo = &pf->txf_prog_bo;
   pf->txf_prog.info.uses_txf = true;

   pf->code_va = (struct agx_va){
      .addr = UINT64_C(0x100010000),
      .size_B = 256,
   };
   pf->code_bo.dev = &pf->base.dev.dev;
   pf->code_bo.va = &pf->code_va;
   pf->code_bo.size = 256;
   p_atomic_set(&pf->code_bo.refcnt, 64);
   pf->linked.b = (struct agx_linked_shader){
      .bo = &pf->code_bo,
      .size = 256,
      .nr_gprs = 16,
   };

   pf->base.dev.bg_eot.precomp[LIBAGX_INCREMENT_CS_INVOCATIONS] = &pf->prog;
   pf->base.dev.bg_eot.precomp[LIBAGX_CONDITIONAL_RENDER] = &pf->prog;
   pf->base.dev.bg_eot.precomp[LIBAGX_WRITE_U32S] = &pf->prog;
   pf->base.dev.bg_eot.precomp[LIBAGX_COPY_UINT4] = &pf->prog;
   pf->base.dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &pf->prog;
   pf->base.dev.bg_eot.precomp[LIBAGX_TRACE_RAYS_SELECT_LAUNCH] = &pf->prog;
   pf->base.dev.bg_eot.precomp[LIBAGX_DECOMPRESS_0] = &pf->prog;
}

static void
precomp_barrier_fixture_fini(struct precomp_barrier_fixture *pf)
{
   hk_g17p_linked_compute_cache_finish(&pf->linked);
   hk_g17p_compute_program_cache_finish(&pf->base.dev);
   util_dynarray_fini(&pf->base.cmd.large_bos);
   fixture_fini(&pf->base);
}

static void
seed_weak_pending_ssbo(struct fixture *f)
{
   f->cs.current = f->stream;
   f->cs.strong_flush_end = NULL;
   f->cs.memory_flush_end = NULL;
   f->cs.weak_barrier_end = NULL;
   f->cs.pending_ssbo_barrier_end = NULL;
   f->cs.stats.cmds = 0;
   f->cs.stats.flushes = 0;
   f->cs.anatomy_m5_strong_tails = 0;
   f->cmd.state.cs.cdm_stream_has_images = false;
   f->cmd.state.cs.cdm_stream_optimal_images_only = false;
   f->cmd.state.cs.cdm_stream_has_as_build = false;
   emit_weak_launch(f);
   f->cs.stats.cmds = 1;
   f->cs.pending_ssbo_image_flush = true;
   f->cs.pending_image_write_flush = false;
   f->cs.pending_indirect_arg_flush = false;
   f->cs.pending_indirect_geom_flush = false;
   f->cs.pending_xfer_visibility_flush = false;
   f->cs.pending_xfer_requires_global_store = false;
}

static void
test_precomp_and_dispatch_explicit_barriers(void)
{
   const uint64_t dummy_args[4] = {0x40000000ull, 0x40001000ull, 32, 0};

   /* 1. hk_dispatch_precomp_g17p across G15S, G16G, and G17P. */
   const struct {
      enum agx_chip chip;
      uint32_t gen;
   } g17p_chips[] = {
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(g17p_chips); ++i) {
      struct precomp_barrier_fixture pf;
      precomp_barrier_fixture_init(&pf, g17p_chips[i].chip, g17p_chips[i].gen,
                                   0);
      pf.base.dev.dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;

      /* Pure global-memory helper skips eager pre-launch flush and leaves
       * cdm_stream_has_images clear. */
      seed_weak_pending_ssbo(&pf.base);
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_INCREMENT_CS_INVOCATIONS, dummy_args,
                               sizeof(dummy_args));
      assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
      assert(pf.base.cs.stats.cmds == 2);
      assert(pf.base.cs.stats.flushes == 0);
      assert(pf.base.cs.pending_ssbo_image_flush);
      assert(!pf.base.cmd.state.cs.cdm_stream_has_images);
      assert(pf.base.cs.weak_barrier_end == pf.base.cs.current);
      assert(pf.base.cs.strong_flush_end != pf.base.cs.current);

      /* Fail closed when cdm_stream_has_images is already set. */
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cmd.state.cs.cdm_stream_has_images = true;
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_WRITE_U32S, dummy_args,
                               sizeof(dummy_args));
      assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
      assert(pf.base.cs.stats.flushes == 1);
      assert(!pf.base.cs.pending_ssbo_image_flush);

      /* Fail closed on VA alias scope. */
      seed_weak_pending_ssbo(&pf.base);
      p_atomic_set(&pf.base.dev.alias_live, 1);
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_WRITE_U32S, dummy_args,
                               sizeof(dummy_args));
      p_atomic_set(&pf.base.dev.alias_live, 0);
      assert(pf.base.cs.stats.flushes == 1);

      /* Fail closed on FULLCDMBARRIER. */
      seed_weak_pending_ssbo(&pf.base);
      pf.base.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_WRITE_U32S, dummy_args,
                               sizeof(dummy_args));
      pf.base.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;
      assert(pf.base.cs.stats.flushes == 1);

      /* Non-whitelisted image/copy helpers (COPY_UINT4 without
       * xfer_global_store_recording, DECOMPRESS_0) flush and mark images. */
      seed_weak_pending_ssbo(&pf.base);
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_COPY_UINT4, dummy_args,
                               sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 1);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);

      /* Pure global-mem helpers (WRITE_U32S, buffer COPY_UINT4 and FILL_UINT4
       * under xfer_global_store_recording with no image dest, even inside
       * in_meta) defer across optimal-only image writes, while SBT-reading
       * TRACE_RAYS_SELECT_LAUNCH, image-dest transfers, or live linear aliases
       * fail closed. */
      pf.base.dev.host_alias.dynamic = true;
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cmd.state.cs.cdm_stream_has_images = true;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = true;
      pf.base.cs.pending_image_write_flush = true;
      pf.base.cmd.linear_img_deferred_ro_tex = false;
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_WRITE_U32S, dummy_args,
                               sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 0);
      assert(pf.base.cs.pending_image_write_flush);
      assert(pf.base.cmd.state.cs.cdm_stream_optimal_images_only);
      assert(pf.base.cmd.linear_img_deferred_ro_tex);

      pf.base.cmd.in_meta = true;
      pf.base.cmd.state.xfer_global_store_recording = true;
      pf.base.cmd.sync.xfer_depth = 1;
      pf.base.cmd.sync.xfer_dst.img_bloom_known = true;
      pf.base.cmd.sync.xfer_dst.img_bloom = 0;
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_COPY_UINT4, dummy_args,
                               sizeof(dummy_args));
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_FILL_UINT4, dummy_args,
                               sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 0);
      assert(pf.base.cs.pending_image_write_flush);

      /* Image-destination transfer (known non-zero bloom OR unknown bloom)
       * with COPY_UINT4 MUST fail closed. */
      pf.base.cmd.sync.xfer_dst.img_bloom = 1;
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_COPY_UINT4, dummy_args,
                               sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 1);
      assert(!pf.base.cs.pending_image_write_flush);

      seed_weak_pending_ssbo(&pf.base);
      pf.base.cmd.state.cs.cdm_stream_has_images = true;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = true;
      pf.base.cs.pending_image_write_flush = true;
      pf.base.cmd.sync.xfer_dst.img_bloom_known = false;
      pf.base.cmd.sync.xfer_dst.img_bloom = 0;
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_FILL_UINT4, dummy_args,
                               sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 1);
      assert(!pf.base.cs.pending_image_write_flush);
      pf.base.cmd.sync.xfer_depth = 0;
      pf.base.cmd.state.xfer_global_store_recording = false;
      pf.base.cmd.in_meta = false;

      /* SBT-reading TRACE_RAYS_SELECT_LAUNCH MUST still flush. */
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cmd.state.cs.cdm_stream_has_images = true;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = true;
      pf.base.cs.pending_image_write_flush = true;
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_TRACE_RAYS_SELECT_LAUNCH, dummy_args,
                               sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 1);
      assert(!pf.base.cs.pending_image_write_flush);

      /* Live linear image alias forces optimal-image precomp deferral closed. */
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cmd.state.cs.cdm_stream_has_images = true;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = true;
      pf.base.cs.pending_image_write_flush = true;
      p_atomic_set(&pf.base.dev.live_linear_image_buffer_aliases, 1);
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_WRITE_U32S, dummy_args,
                               sizeof(dummy_args));
      p_atomic_set(&pf.base.dev.live_linear_image_buffer_aliases, 0);
      assert(pf.base.cs.stats.flushes == 1);
      assert(!pf.base.cs.pending_image_write_flush);
      pf.base.dev.host_alias.dynamic = false;

      seed_weak_pending_ssbo(&pf.base);
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_DECOMPRESS_0, dummy_args,
                               sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 1);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);

      /* Even a whitelisted idx fails closed when prog->info.uses_txf is set. */
      pf.base.dev.bg_eot.precomp[LIBAGX_WRITE_U32S] = &pf.txf_prog;
      seed_weak_pending_ssbo(&pf.base);
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                               LIBAGX_WRITE_U32S, dummy_args,
                               sizeof(dummy_args));
      pf.base.dev.bg_eot.precomp[LIBAGX_WRITE_U32S] = &pf.prog;
      assert(pf.base.cs.stats.flushes == 1);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);

      /* Indirect Mode-1 global precomp: HAL200 stays weak when no xfer flush
       * is pending; G15 (agx_chip_indirect_geometry_flush) and pending xfer
       * flushes always flush. */
      seed_weak_pending_ssbo(&pf.base);
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_grid_indirect(0x40002000ull),
                               AGX_BARRIER_NONE, LIBAGX_WRITE_U32S, dummy_args,
                               sizeof(dummy_args));
      assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
      if (agx_chip_indirect_geometry_flush(g17p_chips[i].chip)) {
         assert(pf.base.cs.stats.flushes == 1);
      } else {
         assert(pf.base.cs.stats.flushes == 0);
         assert(pf.base.cs.pending_ssbo_image_flush);
         assert(!pf.base.cmd.state.cs.cdm_stream_has_images);
      }

      /* Indirect precomp MUST flush pending global-store xfer visibility. */
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cs.pending_xfer_visibility_flush = true;
      pf.base.cs.pending_xfer_requires_global_store = true;
      hk_dispatch_precomp_g17p(&pf.base.cmd, agx_grid_indirect(0x40002000ull),
                               AGX_BARRIER_NONE, LIBAGX_WRITE_U32S, dummy_args,
                               sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 1);
      assert(!pf.base.cs.pending_xfer_visibility_flush);

      precomp_barrier_fixture_fini(&pf);
   }

   /* 2. hk_dispatch_precomp_m5 across single-die (G17G/S/C) vs dual-die G17D. */
   const enum agx_chip m5_chips[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(m5_chips); ++i) {
      const enum agx_chip chip = m5_chips[i];
      const bool single_die = agx_chip_cdm_pure_ssbo_weak(chip);
      struct precomp_barrier_fixture pf;
      precomp_barrier_fixture_init(&pf, chip, 17, 0);

      seed_weak_pending_ssbo(&pf.base);
      hk_dispatch_precomp_m5(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                             LIBAGX_INCREMENT_CS_INVOCATIONS, dummy_args,
                             sizeof(dummy_args));
      assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
      assert(pf.base.cs.stats.cmds == 2);
      assert(pf.base.cs.anatomy_m5_strong_tails == 0);
      if (single_die) {
         assert(pf.base.cs.stats.flushes == 0);
         assert(pf.base.cs.pending_ssbo_image_flush);
         assert(!pf.base.cmd.state.cs.cdm_stream_has_images);
      } else {
         assert(pf.base.cs.stats.flushes == 1);
         assert(!pf.base.cs.pending_ssbo_image_flush);
      }

      /* Indirect M5 precomp: single-die stays weak across pending_indirect_arg
       * but flushes pending_xfer_visibility_flush; dual-die always flushes. */
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cs.pending_indirect_arg_flush = true;
      hk_dispatch_precomp_m5(&pf.base.cmd, agx_grid_indirect(0x40002000ull),
                             AGX_BARRIER_NONE, LIBAGX_WRITE_U32S, dummy_args,
                             sizeof(dummy_args));
      assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
      if (single_die) {
         assert(pf.base.cs.stats.flushes == 0);
         assert(pf.base.cs.pending_ssbo_image_flush);
      } else {
         assert(pf.base.cs.stats.flushes == 1);
      }

      seed_weak_pending_ssbo(&pf.base);
      pf.base.cs.pending_xfer_visibility_flush = true;
      pf.base.cs.pending_xfer_requires_global_store = true;
      hk_dispatch_precomp_m5(&pf.base.cmd, agx_grid_indirect(0x40002000ull),
                             AGX_BARRIER_NONE, LIBAGX_WRITE_U32S, dummy_args,
                             sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 1);
      assert(!pf.base.cs.pending_xfer_visibility_flush);

      /* Non-whitelisted image/copy helper flushes and marks images on M5 too. */
      seed_weak_pending_ssbo(&pf.base);
      hk_dispatch_precomp_m5(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                             LIBAGX_COPY_UINT4, dummy_args,
                             sizeof(dummy_args));
      assert(pf.base.cs.stats.flushes == 1);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);

      /* Pure global-mem helpers defer across optimal-only image writes on
       * single-die M5 (and flush on dual-die G17D). */
      pf.base.dev.host_alias.dynamic = true;
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cmd.state.cs.cdm_stream_has_images = true;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = true;
      pf.base.cs.pending_image_write_flush = true;
      pf.base.cmd.linear_img_deferred_ro_tex = false;
      pf.base.cmd.in_meta = true;
      pf.base.cmd.state.xfer_global_store_recording = true;
      pf.base.cmd.sync.xfer_depth = 1;
      pf.base.cmd.sync.xfer_dst.img_bloom_known = true;
      pf.base.cmd.sync.xfer_dst.img_bloom = 0;
      hk_dispatch_precomp_m5(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                             LIBAGX_FILL_UINT4, dummy_args,
                             sizeof(dummy_args));
      pf.base.cmd.sync.xfer_depth = 0;
      pf.base.cmd.sync.xfer_dst.img_bloom_known = false;
      pf.base.cmd.state.xfer_global_store_recording = false;
      pf.base.cmd.in_meta = false;
      pf.base.dev.host_alias.dynamic = false;
      if (single_die) {
         assert(pf.base.cs.stats.flushes == 0);
         assert(pf.base.cs.pending_image_write_flush);
         assert(pf.base.cmd.linear_img_deferred_ro_tex);
      } else {
         assert(pf.base.cs.stats.flushes == 1);
         assert(!pf.base.cs.pending_image_write_flush);
      }

      precomp_barrier_fixture_fini(&pf);
   }

   /* 3. dispatch_grid_shader_impl: CS invocation stats & conditional rendering
    * emit AGX_BARRIER_NONE on single-die AGX3/M5 (except G15 conditional
    * rendering, which needs agx_chip_indirect_geometry_flush) and keep
    * AGX_BARRIER_ALL on G17D, alias scope, and FULLCDMBARRIER. */
   const struct {
      enum agx_chip chip;
      uint32_t gen;
      uint32_t perftest;
      bool alias;
      bool expect_stat_weak;
      bool expect_cond_weak;
   } dispatch_cases[] = {
      {AGX_CHIP_G15S, 15, 0, false, true, false},
      {AGX_CHIP_G16G, 16, 0, false, true, true},
      {AGX_CHIP_G17P, 17, 0, false, true, true},
      {AGX_CHIP_G17S, 17, 0, false, true, true},
      {AGX_CHIP_G17D, 17, 0, false, false, false},
      {AGX_CHIP_G17P, 17, 0, true, false, false},
      {AGX_CHIP_G17S, 17, HK_PERF_FULLCDMBARRIER, false, false, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(dispatch_cases); ++i) {
      struct precomp_barrier_fixture pf;
      precomp_barrier_fixture_init(&pf, dispatch_cases[i].chip,
                                   dispatch_cases[i].gen,
                                   dispatch_cases[i].perftest);
      pf.base.dev.dev.params.features |=
         DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      if (dispatch_cases[i].alias)
         p_atomic_set(&pf.base.dev.alias_live, 1);

      union {
         struct hk_api_shader api;
         uint8_t storage[sizeof(struct hk_api_shader) +
                         sizeof(struct hk_shader)];
      } shader_buf;
      memset(&shader_buf, 0, sizeof(shader_buf));
      shader_buf.api.vk.stage = MESA_SHADER_COMPUTE;
      shader_buf.api.variants[0] = (struct hk_shader){
         .only_linked = &pf.linked,
         .info = {
            .stage = MESA_SHADER_COMPUTE,
            .agx3_uses_root = true,
         },
         .root_descriptor_size =
            offsetof(struct hk_root_descriptor_table, cs) + 32,
         .b.info = {
            .stage = MESA_SHADER_COMPUTE,
            .binary_size = 256,
            .workgroup_size = {32, 1, 1},
            .agx3_staging_known = true,
            .agx3_staging_halfs = 12,
         },
      };
      pf.base.cmd.state.cs.shader = &shader_buf.api;

      /* (a) CS invocation pipeline statistics. */
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cmd.state.conditional.active = false;
      pf.base.cmd.state.gfx.descriptors.root.draw.pipeline_stats_flags =
         VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
      pf.base.cmd.state.gfx.descriptors.root.draw.pipeline_stats =
         UINT64_C(0x50000000);
      hk_cmd_dispatch_unaligned(hk_cmd_buffer_to_handle(&pf.base.cmd), 32, 1,
                                1);
      assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
      assert(pf.base.cs.stats.cmds == 3);
      if (dispatch_cases[i].expect_stat_weak) {
         assert(pf.base.cs.stats.flushes == 0);
         assert(pf.base.cs.pending_ssbo_image_flush);
         assert(!pf.base.cmd.state.cs.cdm_stream_has_images);
         assert(pf.base.cs.anatomy_m5_strong_tails == 0);
      } else {
         assert(!pf.base.cs.pending_ssbo_image_flush);
         if (agx_chip_g17_m5(dispatch_cases[i].chip))
            assert(pf.base.cs.anatomy_m5_strong_tails >= 1);
      }

      /* (b) Conditional rendering on indirect compute dispatch. */
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cmd.state.gfx.descriptors.root.draw.pipeline_stats_flags = 0;
      pf.base.cmd.state.conditional.active = true;
      pf.base.cmd.state.conditional.address = UINT64_C(0x50001000);
      hk_cmd_dispatch_indirect_addr(hk_cmd_buffer_to_handle(&pf.base.cmd),
                                    UINT64_C(0x50002000));
      assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
      assert(pf.base.cs.stats.cmds == 3);
      if (dispatch_cases[i].expect_cond_weak) {
         assert(pf.base.cs.stats.flushes == 0);
         assert(pf.base.cs.pending_ssbo_image_flush);
         assert(!pf.base.cmd.state.cs.cdm_stream_has_images);
         assert(pf.base.cs.anatomy_m5_strong_tails == 0);
      } else {
         assert(!pf.base.cs.pending_ssbo_image_flush);
         if (agx_chip_g17_m5(dispatch_cases[i].chip))
            assert(pf.base.cs.anatomy_m5_strong_tails >= 1);
      }

      precomp_barrier_fixture_fini(&pf);
   }
}

/* A launch's packet and the record that ends it: the weak ordering record, or
 * on G18G a strong flush of its own. */
static void
emit_native_launch(struct fixture *f)
{
   if (!agx_chip_is_agx3d(f->dev.dev.chip)) {
      emit_weak_launch(f);
   } else {
      const bool memory = hk_cmd_alias_scope(&f->cmd);
      uint8_t packed[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(&f->dev, memory, packed));
      uint32_t *launch = f->cs.current;
      launch[0] = 0;
      memcpy(&launch[1], packed, sizeof(packed));
      f->cs.current = launch + 2;
      f->cs.strong_flush_end = f->cs.current;
      f->cs.memory_flush_end = memory ? f->cs.current : NULL;
      f->cs.weak_barrier_end = NULL;
      f->cs.app_dispatch_end = NULL;
      f->cs.overlap_precomp_end = NULL;
   }
   f->cs.stats.cmds++;
}

/* Any launch but a copy or a query reset, which waits for earlier resets
 * (hk_cmd_buffer_get_cs_general()). */
static void
record_app_launch(struct fixture *f, bool images)
{
   hk_flush_query_resets(&f->cmd, &f->cs);
   if (!agx_chip_is_agx3d(f->dev.dev.chip))
      hk_agx3_prepare_cdm_dispatch_ex(&f->cmd, &f->cs, images, images);
   else
      hk_g18_prepare_cdm_launch(&f->cmd, &f->cs);
   emit_native_launch(f);
}

/* A copy that may use a second address of its memory. */
static void
record_aliased_copy(struct fixture *f, bool global_store)
{
   if (!agx_chip_is_agx3d(f->dev.dev.chip)) {
      record_copy(f, false, global_store);
   } else {
      f->cs.has_unflushed_xfer_write = true;
      emit_native_launch(f);
   }
}

/* vkCmdResetQueryPool() in an open stream: the driver's own flush, then the
 * launch (emit_zero_queries_g17p()). The next launch flushes behind it. */
static void
record_query_reset(struct fixture *f)
{
   hk_cdm_cache_flush(&f->dev, &f->cs);
   if (!agx_chip_is_agx3d(f->dev.dev.chip))
      hk_agx3_prepare_cdm_dispatch_ex(&f->cmd, &f->cs, true, true);
   emit_native_launch(f);
   f->cs.query_reset_pending = true;
}

/* vkCmdCopyQueryPoolResults(): the driver's own flush, then the launch. */
static void
record_query_results_copy(struct fixture *f)
{
   hk_cdm_cache_flush(&f->dev, &f->cs);
   if (!agx_chip_is_agx3d(f->dev.dev.chip))
      hk_agx3_prepare_cdm_dispatch_ex(&f->cmd, &f->cs, true, true);
   emit_native_launch(f);
}

/* Memory gets a second address once the commands are recorded. Returns whether
 * a flush with memory scope then stands in [from, to). */
static bool
memory_flushed_between(struct fixture *f, const uint32_t *from,
                       const uint32_t *to)
{
   const uint32_t flush = memory_flush_record(f);
   p_atomic_set(&f->dev.alias_live, 1);
   hk_cmd_buffer_patch_alias_sites(&f->cmd);
   for (const uint32_t *w = from; w < to; ++w) {
      if (*w == flush)
         return true;
   }
   return false;
}

static const struct {
   enum agx_chip chip;
   unsigned gen, clusters;
} query_reset_chips[] = {
   {AGX_CHIP_G15S, 15, 2},
   {AGX_CHIP_G16G, 16, 1},
   {AGX_CHIP_G17P, 17, 1},
   {AGX_CHIP_G17S, 17, 2},
   {AGX_CHIP_G17D, 17, 8},
   {AGX_CHIP_G18G, 18, 1},
};

/* A copy-to-shader barrier leaves its flush to the shader's launch. A flush of
 * the driver's own in between takes its place, and is plain in
 * vkCmdResetQueryPool() on G16G, G17P and G18G: it needs memory scope if
 * memory has a second address by then, and must be a patch site if memory can
 * still get one. It must not cost a flush more either way. */
static void
test_agx3_deferred_xfer_flush_across_query_reset(void)
{
   enum { ALWAYS, AFTER_BARRIER, UNTIL_BARRIER, AFTER_RECORDING, NUM_ALIASED };
   static const char *const aliased_names[] = {
      [ALWAYS] = "always",
      [AFTER_BARRIER] = "after the barrier",
      [UNTIL_BARRIER] = "until the barrier",
      [AFTER_RECORDING] = "after recording",
   };
   enum { NOTHING, RESET_FIRST, RESET, CHAIN, COPY_RESULTS, NUM_BETWEEN };
   static const char *const between_names[] = {
      [NOTHING] = "barrier",
      [RESET_FIRST] = "query reset, barrier",
      [RESET] = "barrier, query reset",
      [CHAIN] = "barrier to fragment, query reset, barrier from fragment",
      [COPY_RESULTS] = "barrier, query results copy",
   };
   unsigned failures = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(query_reset_chips) * NUM_ALIASED *
                               NUM_BETWEEN * 2; ++i) {
      const bool global_store = i & 1;
      const unsigned between = (i / 2) % NUM_BETWEEN;
      const unsigned aliased = (i / 2 / NUM_BETWEEN) % NUM_ALIASED;
      const unsigned c = i / 2 / NUM_BETWEEN / NUM_ALIASED;
      const enum agx_chip chip = query_reset_chips[c].chip;
      const bool g18 = agx_chip_is_agx3d(chip);

      /* Any barrier behind a reset ends the stream on G18G. */
      if (g18 && (between == RESET_FIRST || between == CHAIN))
         continue;

      struct fixture f;
      alias_copy_fixture_init(&f, chip, query_reset_chips[c].gen,
                              query_reset_chips[c].clusters,
                              aliased == ALWAYS || aliased == UNTIL_BARRIER);
      const uint32_t flush = memory_flush_record(&f);
      f.dev.host_alias.flush_word = flush;

      record_aliased_copy(&f, global_store);
      const uint32_t *copy_tail = (uint32_t *)f.cs.current - 1;
      if (between == RESET_FIRST)
         record_query_reset(&f);
      record_memory_barrier(
         &f, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
         between == CHAIN ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                          : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
      if (aliased == AFTER_BARRIER)
         p_atomic_set(&f.dev.alias_live, 1);
      else if (aliased == UNTIL_BARRIER)
         p_atomic_set(&f.dev.alias_live, 0);
      if (between == RESET || between == CHAIN)
         record_query_reset(&f);
      else if (between == COPY_RESULTS)
         record_query_results_copy(&f);
      if (between == CHAIN) {
         record_memory_barrier(
            &f, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT);
      }
      record_app_launch(&f, false);
      const uint32_t *shader = (uint32_t *)f.cs.current - 2;

      assert(!f.cs.pending_xfer_visibility_flush || between == NOTHING);

      /* One flush in front of a reset and one behind it, one in front of a
       * copy of query results or the shader, and none where the shader reads
       * the copy's stores under weak ordering. G18G has them in its
       * launches. */
      const unsigned flushes =
         g18 ? 0
         : between == RESET || between == RESET_FIRST || between == CHAIN ? 2
         : between == NOTHING && aliased == AFTER_RECORDING && global_store &&
               agx_chip_cdm_pure_ssbo_weak(chip)
            ? 0
            : 1;
      assert(f.cs.stats.flushes == flushes);

      /* While memory has one address, nothing asks for memory scope but the
       * driver's own flushes on G15 and M5, and one patch site is enough. */
      if (aliased == AFTER_RECORDING) {
         if (chip == AGX_CHIP_G16G || chip == AGX_CHIP_G17P || g18)
            assert(count_records(&f, flush) == 0);
         assert(f.cs.alias_sites <= 1);
      }

      const uint32_t recorded = *copy_tail;
      if (!memory_flushed_between(&f, copy_tail, shader)) {
         fprintf(stderr,
                 "%s: %s copy, %s, shader; second address %s: 0x%08x behind "
                 "the copy, want 0x%08x\n",
                 agx_chip_name(chip), global_store ? "global store" : "PBE",
                 between_names[between], aliased_names[aliased], recorded,
                 flush);
         failures++;
      }
      alias_copy_fixture_fini(&f);
   }
   assert(failures == 0);
}

/* Likewise for a color attachment dependency between full-screen passes of the
 * stream (hk_cdm_defer_att_barrier()), which is only deferred while memory has
 * one address. */
static void
test_agx3_deferred_att_flush_across_query_reset(void)
{
   unsigned failures = 0;

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      for (unsigned during = 0; during < 2; ++during) {
         const enum agx_chip chip = alias_copy_chips[c].chip;
         struct fixture f;
         alias_copy_fixture_init(&f, chip, alias_copy_chips[c].gen,
                                 alias_copy_chips[c].clusters, 0);
         const uint32_t flush = memory_flush_record(&f);
         f.dev.host_alias.flush_word = flush;
         f.cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE;

         record_app_launch(&f, true);
         const uint32_t *pass_tail = (uint32_t *)f.cs.current - 1;
         record_memory_barrier(
            &f, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         assert(f.cs.pending_att_flush && f.cs.stats.flushes == 0);
         if (during)
            p_atomic_set(&f.dev.alias_live, 1);
         record_query_reset(&f);
         assert(!f.cs.pending_att_flush);
         record_app_launch(&f, true);
         const uint32_t *next_pass = (uint32_t *)f.cs.current - 2;
         assert(f.cs.stats.flushes == 2);

         const uint32_t recorded = *pass_tail;
         if (!memory_flushed_between(&f, pass_tail, next_pass)) {
            fprintf(stderr,
                    "%s: pass, attachment barrier, query reset, pass; second "
                    "address after %s: 0x%08x behind the pass, want 0x%08x\n",
                    agx_chip_name(chip), during ? "the barrier" : "recording",
                    recorded, flush);
            failures++;
         }
         alias_copy_fixture_fini(&f);
      }
   }
   assert(failures == 0);
}

/* A launch may end in a plain strong flush of its own on G16G and G17P
 * (hk_cdm_note_g17p_inline_strong_tail()), as in vkCmdResolveImage2(). A
 * barrier behind it has nothing to defer while memory has one address, but
 * that flush must be a patch site then. */
static void
test_agx3_deferred_barrier_behind_strong_tail(void)
{
   struct hk_image image = {0};
   image.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   image.vk.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkImageMemoryBarrier2 to_shader = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_RESOLVE_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&image),
   };
   const VkDependencyInfo to_shader_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_shader,
   };
   static const enum agx_chip chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17P};
   unsigned failures = 0;

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned pass = 0; pass < 2; ++pass) {
         struct fixture f;
         alias_copy_fixture_init(&f, chips[c], c ? 17 : 16, 1, 0);
         const uint32_t flush = memory_flush_record(&f);
         f.dev.host_alias.flush_word = flush;

         if (pass) {
            f.cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE;
            record_app_launch(&f, true);
         } else {
            record_copy(&f, false, false);
         }
         uint32_t *tail = (uint32_t *)f.cs.current - 1;
         uint8_t packed[AGX3_CDM_BARRIER_SIZE];
         assert(hk_cdm_pack_visibility_flush(&f.dev, false, packed));
         memcpy(tail, packed, sizeof(packed));
         hk_cdm_note_g17p_inline_strong_tail(&f.cmd, &f.cs);

         if (pass) {
            record_memory_barrier(
               &f, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
               VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
         } else {
            hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                                   &to_shader_dep);
         }
         record_app_launch(&f, true);
         assert(f.cs.stats.flushes == 0);
         assert(count_records(&f, flush) == 0);

         const uint32_t recorded = *tail;
         if (!memory_flushed_between(&f, tail, (uint32_t *)f.cs.current - 2)) {
            fprintf(stderr,
                    "%s: %s: 0x%08x behind the strong tail, want 0x%08x\n",
                    agx_chip_name(chips[c]),
                    pass ? "attachment barrier" : "resolve-to-shader barrier",
                    recorded, flush);
            failures++;
         }
         alias_copy_fixture_fini(&f);
      }
   }
   assert(failures == 0);
}

static void
record_dependency(struct fixture *f, const VkImageMemoryBarrier2 *images,
                  unsigned count)
{
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = count,
      .pImageMemoryBarriers = images,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &dep);
}

/* A launch that writes images, in a stream that a first scope with compute
 * work names. */
static void
read_only_fixture_init(struct fixture *f, enum agx_chip chip, unsigned gen,
                       unsigned clusters, bool aliased)
{
   alias_copy_fixture_init(f, chip, gen, clusters, aliased);
   f->cs.sync.kind = HK_SYNC_COMPUTE;
   f->cs.sync.seq = 1;
   f->cmd.sync.next_seq = 1;
   f->cmd.sync.last[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] = &f->cs;
   record_app_launch(f, true);
   assert(f->cmd.state.cs.cdm_stream_has_images);
   assert(f->cs.stats.flushes == 0);
}

/* A dependency whose first scope only reads keeps the ordering record of the
 * last launch, also behind image writes and while memory has a second address
 * (hk_dependency_reads_only()). Any write that compute or transfer work can
 * make, and any dependency that may stand for one, still flushes. */
static void
test_agx3_read_only_first_scope(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 color =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkPipelineStageFlags2 zs =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   /* As vkd3d-proton names a resource that every shader may read. */
   const VkPipelineStageFlags2 shaders =
      comp | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
   const VkAccessFlags2 read = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 write = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 color_rw = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

   const struct {
      const char *name;
      VkPipelineStageFlags2 src_stage;
      VkAccessFlags2 src_access;
      VkPipelineStageFlags2 dst_stage;
      VkAccessFlags2 dst_access;
      bool weak;
   } cases[] = {
      {"shader resource to UAV", comp, read, comp, read | write, true},
      {"shader resource to shader resource", shaders, read, shaders, read,
       true},
      {"constant buffer to copy destination or shader resource",
       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_UNIFORM_READ_BIT,
       shaders | VK_PIPELINE_STAGE_2_COPY_BIT,
       read | VK_ACCESS_2_TRANSFER_WRITE_BIT, true},
      {"indirect arguments to UAV",
       comp | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, comp, read | write, true},
      {"render target and shader resource to UAV", shaders | color,
       read | color_rw, shaders, read | write, true},
      {"depth target and shader resource to shader resource",
       shaders | color | zs,
       read | color_rw | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
       shaders, read, true},

      {"UAV to shader resource", comp, write, comp, read, false},
      {"UAV to UAV", comp, read | write, comp, read | write, false},
      {"UAV write only to UAV write only", comp, write, comp, write, false},
      {"storage write", comp, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, comp, read,
       false},
      {"render target and UAV to shader resource", shaders | color,
       read | write | color_rw, shaders, read, false},
      {"ray tracing UAV to shader resource",
       VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, read | write, shaders,
       read, false},
      {"any write", VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
       VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, comp, read,
       false},
      {"copy destination to shader resource", VK_PIPELINE_STAGE_2_COPY_BIT,
       VK_ACCESS_2_TRANSFER_WRITE_BIT, comp, read, false},
      {"acceleration structure build",
       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
          VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
       comp, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR, false},
      {"visibility alone", comp, VK_ACCESS_2_NONE, comp, read, false},
      {"shader resource to indirect arguments", comp, read,
       VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, false},
      {"shader resource to any read", comp, read,
       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT,
       false},
      {"shader resource to descriptors", comp, read, comp,
       VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT, false},
      {"host and shader resource to shader resource",
       comp | VK_PIPELINE_STAGE_2_HOST_BIT, read | VK_ACCESS_2_HOST_READ_BIT,
       comp, read, false},
   };
   unsigned failures = 0;

   /* 1. What each pair of scopes needs. */
   for (unsigned i = 0;
        i < ARRAY_SIZE(alias_copy_chips) * 2 * ARRAY_SIZE(cases); ++i) {
      const unsigned n = i % ARRAY_SIZE(cases);
      const bool aliased = (i / ARRAY_SIZE(cases)) & 1;
      const unsigned c = i / ARRAY_SIZE(cases) / 2;
      const enum agx_chip chip = alias_copy_chips[c].chip;
      struct fixture f;
      read_only_fixture_init(&f, chip, alias_copy_chips[c].gen,
                             alias_copy_chips[c].clusters, aliased);
      const uint32_t *tail = (uint32_t *)f.cs.current - 1;
      f.cs.app_dispatch_end = f.cs.current;

      record_memory_barrier(&f, cases[n].src_stage, cases[n].src_access,
                            cases[n].dst_stage, cases[n].dst_access);

      /* The next launch may not overlap the last one either way, and no
       * second record follows the first with no launch between them. */
      const bool weak = f.cs.stats.flushes == 0;
      assert(!f.cs.app_dispatch_end);
      assert(tail == (uint32_t *)f.cs.current - 1);
      assert(weak == (*tail == WEAK_RECORD));
      assert(weak == f.cmd.state.cs.cdm_stream_has_images);
      assert(!f.cs.unflushed_avail);
      if (weak != cases[n].weak) {
         fprintf(stderr, "%s: %s%s: %s\n", agx_chip_name(chip), cases[n].name,
                 aliased ? ", second address" : "",
                 weak ? "no flush" : "needless flush");
         failures++;
      }

      /* The writes are still flushed once a dependency names them. */
      if (weak) {
         assert(f.cs.unflushed_cut);
         assert(!f.cs.alias_sites);
         record_app_launch(&f, false);
         record_memory_barrier(&f, cases[n].src_stage, cases[n].src_access,
                               cases[n].dst_stage, cases[n].dst_access);
         assert(f.cs.stats.flushes == 0);
         record_memory_barrier(&f, comp, write, comp, read);
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
      }
      alias_copy_fixture_fini(&f);
   }
   assert(failures == 0);

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;
      struct fixture f;

      /* 2. A dependency that came without a flush, as an event does, may have
       *    made the writes available. The one flush covers it. */
      read_only_fixture_init(&f, chip, gen, clusters, false);
      hk_sync_after_stream(&f.cmd, &f.cs, HK_SYNC_ALL);
      assert(f.cs.unflushed_avail);
      record_memory_barrier(&f, comp, read, comp, read | write);
      assert(f.cs.stats.flushes == 1 && !f.cs.unflushed_avail);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, read, comp, read | write);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      /* 3. So may the flush of a transfer that is still owed. */
      read_only_fixture_init(&f, chip, gen, clusters, false);
      f.cs.has_unflushed_xfer_write = true;
      record_memory_barrier(&f, comp, read, comp, read | write);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      /* 4. Full-screen passes and clears recorded as dispatches write
       *    attachments in the stream. Reads alone still need no flush. */
      read_only_fixture_init(&f, chip, gen, clusters, false);
      f.cs.sync.kind |= HK_SYNC_GFX;
      record_memory_barrier(&f, comp, read, comp, read | write);
      assert(f.cs.stats.flushes == 0);
      record_memory_barrier(&f, shaders | color, read | color_rw, shaders,
                            read | write);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      /* 5. fullcdmbarrier flushes at every dependency. */
      read_only_fixture_init(&f, chip, gen, clusters, false);
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      record_memory_barrier(&f, comp, read, comp, read | write);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      /* 6. A flush that an earlier storage buffer dependency deferred is still
       *    owed to a launch that uses images and to the end of the stream. */
      for (unsigned end = 0; end < 2; ++end) {
         alias_copy_fixture_init(&f, chip, gen, clusters, 0);
         record_app_launch(&f, false);
         record_memory_barrier(&f, comp, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               comp, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
         assert(f.cs.pending_ssbo_image_flush);
         record_app_launch(&f, false);
         record_memory_barrier(&f, comp, read, comp, read | write);
         assert(f.cs.pending_ssbo_image_flush && f.cs.stats.flushes == 0);
         if (end)
            hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         else
            record_app_launch(&f, true);
         assert(f.cs.stats.flushes == 1);
         alias_copy_fixture_fini(&f);
      }
   }

   /* 7. Image barriers. A render's transition batched with one that only reads
    *    costs no more than either alone; a write or a discard still flushes. */
   struct hk_image images[2];
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      images[i] = (struct hk_image){
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x1000000 * (i + 1)}},
      };
   }
   const VkImageMemoryBarrier2 target_to_shaders = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = color,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = comp | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = read,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = hk_image_to_handle(&images[0]),
   };
   const VkImageMemoryBarrier2 resource_to_uav = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = read,
      .dstStageMask = comp,
      .dstAccessMask = read | write,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = hk_image_to_handle(&images[1]),
   };
   VkImageMemoryBarrier2 uav_to_resource = resource_to_uav;
   uav_to_resource.srcAccessMask = read | write;
   uav_to_resource.dstAccessMask = read;
   uav_to_resource.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   uav_to_resource.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   VkImageMemoryBarrier2 discard = resource_to_uav;
   discard.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   const struct {
      VkImageMemoryBarrier2 bars[2];
      unsigned count;
      bool weak;
   } batches[] = {
      {{resource_to_uav}, 1, true},
      {{target_to_shaders, resource_to_uav}, 2, true},
      {{uav_to_resource}, 1, false},
      {{target_to_shaders, uav_to_resource}, 2, false},
      {{resource_to_uav, uav_to_resource}, 2, false},
      {{discard}, 1, false},
   };
   static const struct {
      enum agx_chip chip;
      unsigned gen, clusters;
   } image_chips[] = {
      {AGX_CHIP_G17P, 17, 1},
      {AGX_CHIP_G17S, 17, 2},
   };
   for (unsigned i = 0;
        i < ARRAY_SIZE(image_chips) * 2 * ARRAY_SIZE(batches); ++i) {
      const unsigned n = i % ARRAY_SIZE(batches);
      const bool aliased = (i / ARRAY_SIZE(batches)) & 1;
      const unsigned c = i / ARRAY_SIZE(batches) / 2;
      struct fixture f;
      read_only_fixture_init(&f, image_chips[c].chip, image_chips[c].gen,
                             image_chips[c].clusters, aliased);
      record_dependency(&f, batches[n].bars, batches[n].count);
      assert(f.cs.stats.flushes == !batches[n].weak);
      alias_copy_fixture_fini(&f);
   }

   /* 8. Two dies (G17D) also keep the 0x60000170 ordering record pinned on
    *    zero-write read-only dependencies (nothing to publish to either die),
    *    while flushing 0x6000157c on compute image writes or unflushed_avail. */
   struct fixture f;
   read_only_fixture_init(&f, AGX_CHIP_G17D, 17, 8, false);
   f.cs.app_dispatch_end = f.cs.current;
   record_memory_barrier(&f, shaders | color, read | color_rw, shaders,
                         read | write);
   assert(f.cs.stats.flushes == 0);
   assert(!f.cs.app_dispatch_end);
   /* Image-writing compute launch (cdm_stream_has_images == true) MUST flush
    * 0x6000157c on a global compute->compute memory barrier. */
   record_memory_barrier(&f, comp, write, comp, read);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(!f.cmd.state.cs.cdm_stream_has_images);
   alias_copy_fixture_fini(&f);

   /* Pure-buffer compute launch (!cdm_stream_has_images) stays on G17D's
    * scoped ordering record and sets unflushed_avail, so a following read-only
    * barrier flushes 0x6000157c. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17D, 17, 8, false);
   f.cs.sync.kind = HK_SYNC_COMPUTE;
   f.cs.sync.seq = 1;
   f.cmd.sync.next_seq = 1;
   f.cmd.sync.last[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] = &f.cs;
   record_app_launch(&f, false);
   assert(!f.cmd.state.cs.cdm_stream_has_images);
   record_memory_barrier(&f, comp, write, comp, read);
   assert(f.cs.stats.flushes == 0 && f.cs.unflushed_avail);
   record_memory_barrier(&f, shaders | color, read | color_rw, shaders,
                         read | write);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   alias_copy_fixture_fini(&f);
}

/* vkd3d-proton adds the preprocess stage and its read access to every
 * transition to or from indirect arguments. They must cost what the transition
 * costs without them. A scope with preprocess writes keeps its flush. */
static void
test_agx3_preprocess_reads_are_indirect(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 ind = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const VkPipelineStageFlags2 pre =
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
   const VkAccessFlags2 read = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 write = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 ind_read = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
   const VkAccessFlags2 pre_read = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;
   const VkAccessFlags2 pre_write =
      VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT;
   const unsigned launches = 4;

   const struct {
      const char *name;
      VkPipelineStageFlags2 src_stage;
      VkAccessFlags2 src_access;
      VkPipelineStageFlags2 dst_stage;
      VkAccessFlags2 dst_access;
      bool weak;
   } cases[] = {
      {"UAV to indirect arguments", comp, read | write, ind, ind_read, true},
      {"UAV to indirect arguments and preprocessing", comp, read | write,
       ind | pre, ind_read | pre_read, true},
      {"UAV to indirect arguments of vkd3d-proton", comp, read | write,
       comp | ind | pre, read | ind_read | pre_read, true},
      {"UAV to preprocessing alone", comp, write, pre, pre_read, true},
      {"indirect arguments and preprocessing to UAV", comp | ind | pre,
       read | ind_read | pre_read, comp, read | write, true},

      {"UAV to preprocess writes", comp, write, ind | pre,
       ind_read | pre_read | pre_write, false},
      {"UAV and preprocess writes to indirect arguments", comp | pre,
       write | pre_write, ind, ind_read, false},
      {"UAV to preprocessing and any write", comp, write, ind | pre,
       ind_read | pre_read | VK_ACCESS_2_MEMORY_WRITE_BIT, false},
      {"UAV to preprocessing and descriptors", comp, write, comp | pre,
       pre_read | VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT, false},
   };
   /* Memory barriers, buffer barriers, and more of these than fit on the
    * stack. */
   static const unsigned buffer_counts[] = {0, 1, 20};
   unsigned failures = 0;

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      for (unsigned n = 0; n < ARRAY_SIZE(cases); ++n) {
         for (unsigned k = 0; k < ARRAY_SIZE(buffer_counts); ++k) {
            const enum agx_chip chip = alias_copy_chips[c].chip;
            const VkMemoryBarrier2 memory = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = cases[n].src_stage,
               .srcAccessMask = cases[n].src_access,
               .dstStageMask = cases[n].dst_stage,
               .dstAccessMask = cases[n].dst_access,
            };
            VkBufferMemoryBarrier2 buffers[20];
            for (unsigned i = 0; i < ARRAY_SIZE(buffers); ++i) {
               buffers[i] = (VkBufferMemoryBarrier2){
                  .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                  .srcStageMask = cases[n].src_stage,
                  .srcAccessMask = cases[n].src_access,
                  .dstStageMask = cases[n].dst_stage,
                  .dstAccessMask = cases[n].dst_access,
                  .size = VK_WHOLE_SIZE,
               };
            }
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = buffer_counts[k] ? 0 : 1,
               .pMemoryBarriers = &memory,
               .bufferMemoryBarrierCount = buffer_counts[k],
               .pBufferMemoryBarriers = buffers,
            };

            struct fixture f;
            alias_copy_fixture_init(&f, chip, alias_copy_chips[c].gen,
                                    alias_copy_chips[c].clusters, 0);
            for (unsigned i = 0; i < launches; ++i) {
               record_app_launch(&f, false);
               hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
               /* The next launch may not overlap this one. */
               assert(!f.cs.app_dispatch_end);
               assert(!f.cs.overlap_precomp_end);
            }

            const unsigned expected = cases[n].weak ? 0 : launches;
            if (f.cs.stats.flushes != expected) {
               fprintf(stderr, "%s: %s, %u buffers: %u flushes, not %u\n",
                       agx_chip_name(chip), cases[n].name, buffer_counts[k],
                       (unsigned)f.cs.stats.flushes, expected);
               failures++;
            } else if (cases[n].weak && (cases[n].src_access & write)) {
               /* Whoever fetches the arguments still finds the flush owed. */
               assert(f.cs.pending_indirect_arg_flush);
               hk_cdm_end_stream_flush(&f.cmd, &f.cs);
               assert(f.cs.stats.flushes == 1);
               assert(!f.cs.pending_indirect_arg_flush);
            }
            alias_copy_fixture_fini(&f);
         }
      }
   }
   assert(failures == 0);
}

/* On AGX2 (G13/G14), hk_dispatch_precomp() honors AGX_BARRIER_OVERLAP:
 * - Pure global-store meta transfers (copy/fill/blit/resolve) defer their
 *   trailing barrier, overlap even inside hk_meta_begin/end when
 *   state.meta_overlap is set, and do not poison cdm_stream_has_images.
 * - A subsequent pure-SSBO barrier stays narrowed to 0x170 and sets
 *   pending_ssbo_image_flush; another global-store precomp preserves that
 *   obligation, while a non-global-store precomp flushes 0x1ff before
 *   launching and sets cdm_stream_has_images afterward.
 * - AGX_BARRIER_ALL, in_meta without meta_overlap, FULLCDMBARRIER, and
 *   AGX_PREGFX never defer. */
static void
test_agx2_meta_overlap_and_global_store_coalescing(void)
{
   static const struct {
      enum agx_chip chip;
      uint32_t gen;
   } chips[] = {
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G14X, 14},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;
      fixture_init(&f, chips[i].chip, chips[i].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_XFER;
      f.dev.dev.shader_base = 0x10000000ull;

      uint8_t usc_buf[4096];
      uint8_t data_buf[4096];
      f.cmd.uploader.usc.map = usc_buf;
      f.cmd.uploader.usc.base = 0x10001000ull;
      f.cmd.uploader.usc.capacity = sizeof(usc_buf);
      f.cmd.uploader.main.map = data_buf;
      f.cmd.uploader.main.base = 0x20000000ull;
      f.cmd.uploader.main.capacity = sizeof(data_buf);

      struct agx_precompiled_shader prog;
      memset(&prog, 0, sizeof(prog));
      prog.b.workgroup = agx_workgroup(64, 1, 1);
      f.dev.bg_eot.precomp[LIBAGX_COPY_UINT4] = &prog;
      uint32_t dummy_args[4] = {1, 2, 3, 4};

      /* 1. Three disjoint global-store AGX_BARRIER_OVERLAP launches (including
       * one inside in_meta + meta_overlap) emit zero flushes and keep
       * cdm_stream_has_images clear. */
      f.cmd.state.xfer_global_store_recording = true;
      hk_dispatch_precomp(&f.cmd, agx_1d(64), AGX_BARRIER_OVERLAP,
                          LIBAGX_COPY_UINT4, dummy_args, sizeof(dummy_args));
      hk_dispatch_precomp(&f.cmd, agx_1d(64), AGX_BARRIER_OVERLAP,
                          LIBAGX_COPY_UINT4, dummy_args, sizeof(dummy_args));
      f.cmd.in_meta = true;
      f.cmd.state.meta_overlap = true;
      hk_dispatch_precomp(&f.cmd, agx_1d(64), AGX_BARRIER_OVERLAP,
                          LIBAGX_COPY_UINT4, dummy_args, sizeof(dummy_args));
      f.cmd.in_meta = false;
      f.cmd.state.meta_overlap = false;
      f.cmd.state.xfer_global_store_recording = false;

      assert(f.cs.stats.cmds == 3);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.cdm_flush_pending);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* 2. A following pure-SSBO barrier narrows to 0x170 rather than 0x1ff. */
      VkMemoryBarrier2 mb;
      VkDependencyInfo dep = make_ssbo_dep(&mb);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);

      void *after_meta = f.cs.current;
      struct agx_shader_info pure = make_compute_shader_info(false);
      emit_launch(&f, &pure);
      uint32_t *b1 = (uint32_t *)after_meta;
      assert(*b1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      assert(f.cs.stats.cmds == 4);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.pending_ssbo_image_flush);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(sparse_site_recorded(&f.cmd, b1));

      /* 3. Another pure global-store AGX_BARRIER_OVERLAP precomp keeps
       * pending_ssbo_image_flush deferred; a non-global-store precomp flushes
       * 0x1ff before launching and marks cdm_stream_has_images afterward. */
      f.cmd.state.xfer_global_store_recording = true;
      hk_dispatch_precomp(&f.cmd, agx_1d(64), AGX_BARRIER_OVERLAP,
                          LIBAGX_COPY_UINT4, dummy_args, sizeof(dummy_args));
      f.cmd.state.xfer_global_store_recording = false;
      assert(f.cs.stats.cmds == 5);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.pending_ssbo_image_flush);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      void *before_img_precomp = f.cs.current;
      hk_dispatch_precomp(&f.cmd, agx_1d(64), AGX_BARRIER_OVERLAP,
                          LIBAGX_COPY_UINT4, dummy_args, sizeof(dummy_args));
      uint32_t *b2 = (uint32_t *)before_img_precomp;
      assert(*b2 == barrier_record(0x1ffu));
      assert(f.cs.stats.cmds == 6);
      assert(f.cs.stats.flushes == 2);
      assert(!f.cs.pending_ssbo_image_flush);
      assert(f.cs.cdm_flush_pending);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(sparse_site_recorded(&f.cmd, b2));

      /* 4. Stream close flushes once (0x1ff), and late sparse patching
       * upgrades every narrowed/default record to the full word. */
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      uint32_t *b3 = (uint32_t *)f.cs.current - 1;
      assert(*b3 == barrier_record(0x1ffu));
      assert(f.cs.stats.flushes == 3);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(sparse_site_recorded(&f.cmd, b3));

      struct vk_command_buffer *cmds[] = { &f.cmd.vk };
      hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
      assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      assert(*b2 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      assert(*b3 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));

      /* 5. Non-deferrable guards always flush immediately. */
      f.cs.current = f.stream;
      f.cs.stats.cmds = 0;
      f.cs.stats.flushes = 0;
      f.cs.cdm_flush_pending = false;
      f.cs.strong_flush_end = NULL;
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cmd.uploader.usc.offset = 0;
      f.cmd.uploader.main.offset = 0;

      /* AGX_BARRIER_ALL */
      hk_dispatch_precomp(&f.cmd, agx_1d(64), AGX_BARRIER_ALL,
                          LIBAGX_COPY_UINT4, dummy_args, sizeof(dummy_args));
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.cdm_flush_pending);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* in_meta without meta_overlap */
      f.cmd.in_meta = true;
      f.cmd.state.meta_overlap = false;
      f.cmd.state.xfer_global_store_recording = true;
      hk_dispatch_precomp(&f.cmd, agx_1d(64), AGX_BARRIER_OVERLAP,
                          LIBAGX_COPY_UINT4, dummy_args, sizeof(dummy_args));
      f.cmd.in_meta = false;
      f.cmd.state.xfer_global_store_recording = false;
      assert(f.cs.stats.flushes == 2);
      assert(!f.cs.cdm_flush_pending);
      assert(f.cs.strong_flush_end == f.cs.current);

      /* HK_PERF_FULLCDMBARRIER override */
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      f.cmd.state.xfer_global_store_recording = true;
      hk_dispatch_precomp(&f.cmd, agx_1d(64), AGX_BARRIER_OVERLAP,
                          LIBAGX_COPY_UINT4, dummy_args, sizeof(dummy_args));
      f.cmd.state.xfer_global_store_recording = false;
      f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;
      assert(f.cs.stats.flushes == 3);
      assert(!f.cs.cdm_flush_pending);
      assert(f.cs.strong_flush_end == f.cs.current);

      /* AGX_PREGFX never defers even with AGX_BARRIER_OVERLAP */
      struct hk_cs pre_gfx_cs;
      uint8_t pre_stream[0x4000];
      memset(&pre_gfx_cs, 0, sizeof(pre_gfx_cs));
      pre_gfx_cs.cmd = &f.cmd;
      pre_gfx_cs.type = HK_CS_CDM;
      pre_gfx_cs.start = pre_stream;
      pre_gfx_cs.current = pre_stream;
      pre_gfx_cs.end = pre_stream + sizeof(pre_stream);
      f.cmd.current_cs.pre_gfx = &pre_gfx_cs;
      f.cmd.state.xfer_global_store_recording = true;
      hk_dispatch_precomp(&f.cmd, agx_1d(64),
                          AGX_PREGFX | AGX_BARRIER_OVERLAP, LIBAGX_COPY_UINT4,
                          dummy_args, sizeof(dummy_args));
      f.cmd.state.xfer_global_store_recording = false;
      f.cmd.current_cs.pre_gfx = NULL;
      assert(pre_gfx_cs.stats.cmds == 1);
      assert(pre_gfx_cs.stats.flushes == 1);
      assert(!pre_gfx_cs.cdm_flush_pending);
      assert(pre_gfx_cs.strong_flush_end == pre_gfx_cs.current);

      fixture_fini(&f);
   }
}

/* Global-store meta blits/resolves (libagx_mipmap_unorm8x4*, resolve_unorm8x4)
 * set xfer_global_store_recording and emit AGX_BARRIER_OVERLAP without
 * poisoning cdm_stream_has_images. Across an 8-level GENERAL->GENERAL mip
 * chain on coherent single-die AGX3 chips, each inter-level barrier keeps
 * weak 0x60000160 ordering (clearing overlap_precomp_end so mip N+1 waits for
 * mip N) and defers cache visibility to a single coalesced flush at stream
 * end or the first texture consumer. Dual-die G17D, FULLCDMBARRIER, and prior
 * non-global-store PBE transfers still flush immediately. */
static void
test_agx3_mip_chain_coherent_xfer_coalescing(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G15S, 15, 2},
      {AGX_CHIP_G16G, 16, 2},
      {AGX_CHIP_G17P, 17, 1},
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17D, 17, 8},
   };

   struct hk_image mip_img;
   memset(&mip_img, 0, sizeof(mip_img));
   mip_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   mip_img.vk.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_SAMPLED_BIT;

   const VkImageMemoryBarrier2 mip_bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&mip_img),
   };
   const VkDependencyInfo mip_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &mip_bar,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c].chip;
      const bool single_die = agx_chip_cdm_pure_ssbo_weak(chip);

      for (unsigned consumer = 0; consumer < 2; ++consumer) {
         struct fixture f;
         alias_copy_fixture_init(&f, chip, chips[c].gen, chips[c].clusters, 0);
         f.cs.sync.kind = HK_SYNC_XFER;
         f.cs.sync.xfer_img_bloom = UINT64_MAX;
         VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

         for (unsigned level = 0; level < 8; ++level) {
            f.cmd.sync.xfer_depth = 1;
            f.cmd.state.xfer_upload_recording = false;
            f.cmd.state.xfer_global_store_recording = true;
            f.cs.has_unflushed_xfer_write = true;
            hk_sync_note_xfer_write(&f.cmd, &f.cs);
            hk_agx3_prepare_cdm_dispatch_ex(
               &f.cmd, &f.cs, true, !f.cmd.state.xfer_global_store_recording);
            emit_weak_launch(&f);
            f.cs.overlap_precomp_end = f.cs.current;
            f.cs.stats.cmds++;
            f.cmd.state.xfer_global_store_recording = false;
            f.cmd.sync.xfer_depth = 0;

            hk_CmdPipelineBarrier2(cb, &mip_dep);
            assert(f.cs.overlap_precomp_end == NULL);
            assert(!f.cmd.state.cs.cdm_stream_has_images);
            if (single_die) {
               assert(f.cs.stats.flushes == 0);
               assert(f.cs.strong_flush_end == NULL);
               assert(f.cs.pending_xfer_visibility_flush);
               assert(f.cs.pending_xfer_requires_global_store);
               assert(f.cs.has_unflushed_xfer_write);
            } else {
               assert(f.cs.stats.flushes == level + 1);
               assert(f.cs.strong_flush_end == f.cs.current);
               assert(!f.cs.pending_xfer_visibility_flush);
            }
         }

         if (single_die) {
            if (consumer == 0) {
               hk_cdm_end_stream_flush(&f.cmd, &f.cs);
            } else {
               /* Subsequent texture consumer materializes the single flush. */
               hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
            }
            assert(f.cs.stats.flushes == 1);
            assert(f.cs.strong_flush_end == f.cs.current);
            assert(!f.cs.pending_xfer_visibility_flush);
            assert(!f.cs.pending_xfer_requires_global_store);
            assert(!f.cs.has_unflushed_xfer_write);
         }

         alias_copy_fixture_fini(&f);
      }

      if (single_die) {
         /* Safety 1: a prior non-global-store PBE transfer write
          * (pending_xfer_requires_global_store == false) MUST flush before a
          * global-store blit/resolve (xfer_upload_recording == false). */
         struct fixture f;
         alias_copy_fixture_init(&f, chip, chips[c].gen, chips[c].clusters, 0);
         emit_weak_launch(&f);
         f.cs.stats.cmds = 1;
         f.cs.has_unflushed_xfer_write = true;
         f.cs.pending_xfer_visibility_flush = true;
         f.cs.pending_xfer_requires_global_store = false;
         f.cmd.state.xfer_upload_recording = false;
         f.cmd.state.xfer_global_store_recording = true;
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         f.cmd.state.xfer_global_store_recording = false;
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_xfer_visibility_flush);
         alias_copy_fixture_fini(&f);

         /* Safety 2: FULLCDMBARRIER flushes every mip level immediately. */
         alias_copy_fixture_init(&f, chip, chips[c].gen, chips[c].clusters, 0);
         f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
         f.cs.sync.kind = HK_SYNC_XFER;
         f.cs.sync.xfer_img_bloom = UINT64_MAX;
         VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
         for (unsigned level = 0; level < 4; ++level) {
            f.cmd.sync.xfer_depth = 1;
            f.cmd.state.xfer_global_store_recording = true;
            f.cs.has_unflushed_xfer_write = true;
            hk_sync_note_xfer_write(&f.cmd, &f.cs);
            emit_weak_launch(&f);
            f.cs.stats.cmds++;
            f.cmd.state.xfer_global_store_recording = false;
            f.cmd.sync.xfer_depth = 0;
            hk_CmdPipelineBarrier2(cb, &mip_dep);
            assert(f.cs.stats.flushes == level + 1);
         }
         alias_copy_fixture_fini(&f);
      }
   }
}

/* Compute -> strictly graphics-only barriers (FRAGMENT, VERTEX_SHADER,
 * COLOR_ATTACHMENT_OUTPUT) defer their CDM visibility flush to stream close
 * while keeping app_dispatch_end intact for compute overlap, preserve memory
 * scope if alias_scope was active when deferred, and materialize immediately
 * if a subsequent barrier chains from pending_gfx_chain back to CDM,
 * ALL_GRAPHICS (HK_SYNC_GFX_INDIRECT), or host. */
static void
test_agx3_defer_gfx_visibility_flush(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 frag = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkPipelineStageFlags2 vtx = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
   const VkPipelineStageFlags2 all_gfx = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   const VkPipelineStageFlags2 color =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;

      /* 1. Coalesce multiple COMPUTE -> GFX barriers across compute launches
       *    into ONE stream-end flush, preserving app_dispatch_end. */
      struct fixture f;
      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      record_app_launch(&f, true);
      f.cs.app_dispatch_end = f.cs.current;

      record_memory_barrier(&f, comp, sw, frag, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_gfx_visibility_flush);
      assert(!f.cs.pending_gfx_visibility_alias);
      assert(f.cs.app_dispatch_end == f.cs.current);
      assert(f.cs.pending_gfx_chain == HK_SYNC_GFX_STAGE_FRAGMENT);

      record_app_launch(&f, true);
      f.cs.app_dispatch_end = f.cs.current;
      record_memory_barrier(&f, comp, sw, vtx, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_gfx_visibility_flush);
      assert(f.cs.app_dispatch_end == f.cs.current);
      assert(f.cs.pending_gfx_chain == HK_SYNC_GFX_STAGE_PRE_RASTER);

      record_app_launch(&f, true);
      f.cs.app_dispatch_end = f.cs.current;
      record_memory_barrier(&f, comp, sw, color,
                            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_gfx_visibility_flush);
      assert(f.cs.app_dispatch_end == f.cs.current);

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(!f.cs.pending_gfx_visibility_alias);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.pending_gfx_chain == HK_SYNC_GFX_STAGE_NONE);
      alias_copy_fixture_fini(&f);

      /* 2. Memory scope captured at the deferred barrier survives even if
       *    alias_live drops to 0 before stream close. */
      alias_copy_fixture_init(&f, chip, gen, clusters, true);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, frag, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_gfx_visibility_flush);
      assert(f.cs.pending_gfx_visibility_alias);
      p_atomic_set(&f.dev.alias_live, 0);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(!f.cs.pending_gfx_visibility_alias);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == f.cs.current);
      alias_copy_fixture_fini(&f);

      /* 3. Chaining FRAGMENT -> COMPUTE materializes the deferred flush
       *    immediately (including execution-only / read-only second links). */
      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, frag, VK_ACCESS_2_NONE);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_gfx_visibility_flush);
      record_memory_barrier(&f, frag, VK_ACCESS_2_NONE, comp, sr);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(f.cs.strong_flush_end == f.cs.current);
      alias_copy_fixture_fini(&f);

      /* 4. Chaining FRAGMENT -> HOST materializes with memory scope even when
       *    alias_scope is false. */
      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, frag, VK_ACCESS_2_NONE);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_gfx_visibility_flush);
      record_memory_barrier(&f, frag, VK_ACCESS_2_NONE,
                            VK_PIPELINE_STAGE_2_HOST_BIT,
                            VK_ACCESS_2_HOST_READ_BIT);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(f.cs.memory_flush_end == f.cs.current);
      alias_copy_fixture_fini(&f);

      /* 5. Explicit flush helper (events / render pass) and driver flushes
       *    (vkCmdResetQueryPool) materialize and record alias patch sites. */
      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      record_app_launch(&f, true);
      const uint32_t *from = (uint32_t *)f.cs.current - 1;
      record_memory_barrier(&f, comp, sw, frag, sr);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_gfx_visibility_flush);
      record_query_reset(&f);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(memory_flushed_between(&f, from, f.cs.current));
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, frag, sr);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_gfx_visibility_flush);
      hk_cdm_flush_deferred_gfx_vis(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_gfx_visibility_flush);
      alias_copy_fixture_fini(&f);

      /* 6. Negative guards: FULLCDMBARRIER, DRAW_INDIRECT dst, ALL_GRAPHICS
       *    dst (includes HK_SYNC_GFX_INDIRECT for indirect/predicated compute),
       *    FRAGMENT -> ALL_GRAPHICS chain, and ALL_COMMANDS dst MUST flush
       *    immediately. */
      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, frag, sr);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_gfx_visibility_flush);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_gfx_visibility_flush);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, all_gfx,
                            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_gfx_visibility_flush);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, frag, VK_ACCESS_2_NONE);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_gfx_visibility_flush);
      record_memory_barrier(&f, frag, VK_ACCESS_2_NONE, all_gfx,
                            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_gfx_visibility_flush);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      record_app_launch(&f, true);
      record_memory_barrier(&f, comp, sw, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            sr);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_gfx_visibility_flush);
      alias_copy_fixture_fini(&f);
   }

   /* 7. Dual-die G17D also defers Compute -> strictly graphics-only barriers
    *    to stream close (where hk_cdm_end_stream_flush() emits 0x6000157c)
    *    while still flushing immediately on chaining/indirect/host hazards. */
   struct fixture f;
   alias_copy_fixture_init(&f, AGX_CHIP_G17D, 17, 8, false);
   record_app_launch(&f, true);
   record_memory_barrier(&f, comp, sw, frag, sr);
   assert(f.cs.stats.flushes == 0 && f.cs.pending_gfx_visibility_flush);
   assert(f.cs.pending_gfx_visibility_alias);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.stats.flushes == 1 && !f.cs.pending_gfx_visibility_flush);
   assert(f.cs.memory_flush_end == f.cs.current);
   alias_copy_fixture_fini(&f);
}

/* Optimal-only image writes in an open AGX3 CDM stream (non-meta shader with
 * writes_images && !reads_texel_buffers) keep compute barriers weak across
 * subsequent pure-SSBO dispatches via pending_image_write_flush, materializing
 * before any image-reading/writing dispatch (even read-only optimal texture
 * readers) or at stream close, and patching if a linear image alias appears
 * after recording. */
static void
test_agx3_defer_optimal_image_write_flush(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;

   struct hk_image opt_img = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_IMAGE},
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      },
      .plane_count = 1,
      .planes = {{.addr = 0x2000000}},
   };
   const VkImageMemoryBarrier2 uav_to_srv = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = sw,
      .dstStageMask = comp,
      .dstAccessMask = sr,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&opt_img),
   };

   struct hk_shader ro_tex_shader = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
         .reads_images = true,
         .writes_images = false,
         .reads_texel_buffers = false,
      },
   };
   struct hk_shader pure_ssbo_shader = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
      },
   };
   struct hk_shader opt_img_writer = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
         .writes_images = true,
         .reads_texel_buffers = false,
         .writes_texel_buffers = false,
      },
   };
   struct hk_shader texel_srv_opt_writer = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
         .writes_images = true,
         .reads_texel_buffers = true,
         .writes_texel_buffers = false,
      },
   };
   struct hk_shader texel_writer = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
         .writes_images = true,
         .reads_texel_buffers = true,
         .writes_texel_buffers = true,
      },
   };
   struct hk_shader inline_rq_ssbo = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
      },
      .b = {
         .info = {
            .uses_ray_traversal = true,
         },
      },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;

      for (unsigned use_img_bar = 0; use_img_bar < 2; ++use_img_bar) {
         struct fixture f;
         alias_copy_fixture_init(&f, chip, gen, clusters, false);
         f.dev.host_alias.flush_word = memory_flush_record(&f);

         /* Shader predicate checks. */
         assert(!hk_agx3_shader_accesses_images_for_cdm(
            &f.cmd, &pure_ssbo_shader, NULL));
         assert(hk_agx3_shader_accesses_images_for_cdm(
            &f.cmd, &ro_tex_shader, NULL));
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(
            &f.cmd, &ro_tex_shader, NULL));
         assert(!hk_agx3_shader_writes_texel_buffers_for_cdm(
            &f.cmd, &opt_img_writer));
         assert(!hk_agx3_shader_writes_texel_buffers_for_cdm(
            &f.cmd, &texel_srv_opt_writer));
         assert(hk_agx3_shader_writes_texel_buffers_for_cdm(
            &f.cmd, &texel_writer));
         /* Inline ray-query without images/AS-build defers pending_image_write_flush,
          * but fails closed when an unflushed AS build is in the open stream. */
         assert(!hk_agx3_shader_accesses_images_for_cdm(
            &f.cmd, &inline_rq_ssbo, NULL));
         f.cmd.state.cs.cdm_stream_has_as_build = true;
         assert(hk_agx3_shader_accesses_images_for_cdm(
            &f.cmd, &inline_rq_ssbo, NULL));
         f.cmd.state.cs.cdm_stream_has_as_build = false;

         /* 1. Optimal-only image writer sets cdm_stream_optimal_images_only. */
         hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
         emit_native_launch(&f);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
         assert(f.cs.stats.flushes == 0);

         /* 2. Memory barrier OR layout-changing image barrier defers flush. */
         f.cmd.linear_img_deferred_ro_tex = false;
         const uint32_t *bar_tail = (uint32_t *)f.cs.current - 1;
         if (use_img_bar)
            record_dependency(&f, &uav_to_srv, 1);
         else
            record_memory_barrier(&f, comp, sw, comp, sr);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.pending_image_write_flush);
         assert(f.cmd.linear_img_deferred_ro_tex);
         assert(f.cs.alias_sites > 0);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cmd.state.cs.cdm_stream_optimal_images_only);

         /* 3. Pure-SSBO dispatch skips the flush. */
         const bool ssbo_needs_flush =
            (f.cs.pending_image_write_flush &&
             hk_agx3_shader_accesses_images_for_cdm(
                &f.cmd, &pure_ssbo_shader, NULL)) ||
            hk_agx3_shader_needs_ssbo_flush_for_cdm(
               &f.cmd, &pure_ssbo_shader, NULL);
         assert(!ssbo_needs_flush);
         hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false,
                                       false);
         emit_native_launch(&f);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_image_write_flush);
         assert(f.cs.pending_ssbo_image_flush);

         /* 4. Post-record linear image alias patches the recorded barrier. */
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
         hk_cmd_buffer_patch_alias_sites(&f.cmd);
         assert(*bar_tail == f.dev.host_alias.flush_word);
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);

         /* 5. Optimal read-only texture reader MUST materialize
          *    pending_image_write_flush even though
          *    hk_agx3_shader_needs_ssbo_flush_for_cdm() is false. */
         const bool ro_tex_needs_flush =
            (f.cs.pending_image_write_flush &&
             hk_agx3_shader_accesses_images_for_cdm(
                &f.cmd, &ro_tex_shader, NULL)) ||
            hk_agx3_shader_needs_ssbo_flush_for_cdm(
               &f.cmd, &ro_tex_shader, NULL);
         assert(ro_tex_needs_flush);
         hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, ro_tex_needs_flush, false,
                                       false, false);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_image_write_flush);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         assert(!f.cmd.state.cs.cdm_stream_optimal_images_only);
         alias_copy_fixture_fini(&f);
      }

      /* 6. Stream close flushes an unconsumed pending_image_write_flush. */
      struct fixture f;
      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      record_dependency(&f, &uav_to_srv, 1);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_image_write_flush);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_ssbo_image_flush);
      alias_copy_fixture_fini(&f);

      /* 7. Negative guards: texel-buffer write downgrades optimal-only (and a
       *    subsequent optimal-only write cannot promote it back), UNDEFINED /
       *    PREINITIALIZED transitions flush, and live linear aliases flush. */
      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, true, false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(!f.cmd.state.cs.cdm_stream_optimal_images_only);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      assert(!f.cmd.state.cs.cdm_stream_optimal_images_only);
      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_image_write_flush);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      VkImageMemoryBarrier2 preinit_bar = uav_to_srv;
      preinit_bar.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
      record_dependency(&f, &preinit_bar, 1);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_image_write_flush);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_image_write_flush);
      alias_copy_fixture_fini(&f);

      /* 8. A compute shader reading a texel buffer SRV while writing an optimal
       *    image (reads_texel_buffers=true, writes_texel_buffers=false)
       *    preserves cdm_stream_optimal_images_only so a subsequent pure-SSBO
       *    dispatch stays deferred, whereas a texel-buffer writer
       *    (writes_texel_buffers=true) clears it and forces a flush. */
      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      hk_agx3_prepare_cdm_launch_ex(
         &f.cmd, &f.cs, false, true,
         hk_agx3_shader_writes_texel_buffers_for_cdm(&f.cmd,
                                                     &texel_srv_opt_writer),
         false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_image_write_flush);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, false);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_image_write_flush);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chip, gen, clusters, false);
      hk_agx3_prepare_cdm_launch_ex(
         &f.cmd, &f.cs, false, true,
         hk_agx3_shader_writes_texel_buffers_for_cdm(&f.cmd, &texel_writer),
         false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(!f.cmd.state.cs.cdm_stream_optimal_images_only);
      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 1 && !f.cs.pending_image_write_flush);
      alias_copy_fixture_fini(&f);
   }
}

/* Additional read-only first-scope cases: VDM-only accesses batched with
 * ALL_COMMANDS when !gfx_work, device-only MEMORY_WRITE in dst, and
 * SHADER_BINDING_TABLE_READ in src. */
static void
test_agx3_read_only_vdm_src_and_mem_write_dst(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 rt =
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
   const VkAccessFlags2 att_writes =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;
      struct fixture f;

      /* 1. ALL_COMMANDS (COLOR|DS_ATTACHMENT_WRITE) -> COMPUTE (SHADER_READ):
       *    weak when !gfx_work, flushes when HK_SYNC_GFX is present. */
      read_only_fixture_init(&f, chip, gen, clusters, false);
      record_memory_barrier(&f, all, att_writes, comp,
                            VK_ACCESS_2_SHADER_READ_BIT);
      assert(f.cs.stats.flushes == 0);
      alias_copy_fixture_fini(&f);

      read_only_fixture_init(&f, chip, gen, clusters, false);
      f.cs.sync.kind |= HK_SYNC_GFX;
      record_memory_barrier(&f, all, att_writes, comp,
                            VK_ACCESS_2_SHADER_READ_BIT);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      /* 2. Device-only MEMORY_WRITE in dst is WAR (weak), while HOST
       *    MEMORY_WRITE still flushes. Include SHADER_READ in dst so
       *    exec_only is false and barrier_scopes_read_only() is exercised. */
      read_only_fixture_init(&f, chip, gen, clusters, false);
      record_memory_barrier(&f, comp, VK_ACCESS_2_SHADER_READ_BIT, comp,
                            VK_ACCESS_2_SHADER_READ_BIT |
                               VK_ACCESS_2_MEMORY_WRITE_BIT);
      assert(f.cs.stats.flushes == 0);
      alias_copy_fixture_fini(&f);

      read_only_fixture_init(&f, chip, gen, clusters, false);
      record_memory_barrier(&f, comp, VK_ACCESS_2_SHADER_READ_BIT,
                            comp | VK_PIPELINE_STAGE_2_HOST_BIT,
                            VK_ACCESS_2_MEMORY_WRITE_BIT);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      /* 3. SHADER_BINDING_TABLE_READ in src is read-only (weak). */
      read_only_fixture_init(&f, chip, gen, clusters, false);
      record_memory_barrier(&f, rt,
                            VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR,
                            comp,
                            VK_ACCESS_2_SHADER_READ_BIT |
                               VK_ACCESS_2_SHADER_WRITE_BIT);
      assert(f.cs.stats.flushes == 0);
      alias_copy_fixture_fini(&f);
   }
}

/* M5 pre_gfx preamble launches emit weak tails and coalesce into ONE flush at
 * hk_cdm_end_stream_flush() (memory-scoped when COMPUTE_VISIBLE_COMPLETION is
 * active). */
static void
test_m5_preamble_end_stream_flush(void)
{
   static const enum agx_chip m5_chips[] = {
      AGX_CHIP_G17S,
      AGX_CHIP_G17C,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(m5_chips); ++i) {
      for (unsigned vis = 0; vis < 2; ++vis) {
         struct fixture f;
         fixture_init(&f, m5_chips[i], 17, 0);
         if (vis) {
            f.dev.dev.params.features |=
               DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION;
         } else {
            f.dev.dev.params.features &=
               ~DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION;
         }
         f.cs.current = f.stream + 64;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.strong_flush_end = NULL;
         f.cs.memory_flush_end = NULL;
         f.cs.stats.cmds = 4;
         f.cs.stats.flushes = 0;
         f.cs.pre_gfx_writes_preamble = true;

         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.weak_barrier_end == NULL);
         assert((f.cs.memory_flush_end == f.cs.current) == (vis != 0));
         fixture_fini(&f);
      }
   }
}

/* Explicit precompiled-helper barriers across AGX2 and M5:
 *  - AGX2 hk_dispatch_precomp() honors AGX_BARRIER_OVERLAP deferral and keeps
 *    pure-buffer helpers (xfer_global_store_recording) from poisoning
 *    cdm_stream_has_images.
 *  - M5 hk_dispatch_imm_writes() (non-query), hk_queue_write(), and
 *    hk_flush_oq_merges() avoid eager AGX_BARRIER_ALL strong tails, emit at
 *    most one publish flush per batch, and coalesce OQ availability stores. */
static void
test_explicit_query_and_agx2_overlap_barriers(void)
{
   /* 1. AGX2 hk_dispatch_precomp() overlap and image-poisoning isolation. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14G, 14, 0);
      f.dev.dev.shader_base = UINT64_C(0x10000000);
      static uint8_t main_buf[4096];
      static uint8_t usc_buf[4096];
      memset(main_buf, 0, sizeof(main_buf));
      memset(usc_buf, 0, sizeof(usc_buf));
      f.cmd.uploader.main.map = main_buf;
      f.cmd.uploader.main.capacity = sizeof(main_buf);
      f.cmd.uploader.main.base = UINT64_C(0x20000000);
      f.cmd.uploader.usc.map = usc_buf;
      f.cmd.uploader.usc.capacity = sizeof(usc_buf);
      f.cmd.uploader.usc.base = UINT64_C(0x10001000);

      struct agx_precompiled_shader prog = {0};
      prog.b.workgroup = (struct agx_workgroup){32, 1, 1};
      f.dev.bg_eot.precomp[LIBAGX_WRITE_U32] = &prog;

      uint64_t dummy[2] = {UINT64_C(0x30000000), 1};
      f.cmd.state.xfer_global_store_recording = true;
      hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_OVERLAP,
                          LIBAGX_WRITE_U32, dummy, sizeof(dummy));
      hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_OVERLAP,
                          LIBAGX_WRITE_U32, dummy, sizeof(dummy));
      f.cmd.state.xfer_global_store_recording = false;
      assert(!vk_command_buffer_has_error(&f.cmd.vk));
      assert(f.cs.stats.cmds == 2);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.cdm_flush_pending);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* A non-overlapping helper flushes the pending overlapped batch before
       * launching and flushes after itself. */
      f.cmd.state.xfer_global_store_recording = true;
      hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_NONE,
                          LIBAGX_WRITE_U32, dummy, sizeof(dummy));
      f.cmd.state.xfer_global_store_recording = false;
      assert(f.cs.stats.cmds == 3);
      assert(f.cs.stats.flushes == 2);
      assert(!f.cs.cdm_flush_pending);
      assert(f.cs.current == f.cs.strong_flush_end);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* Image-writing helpers (like hk_clear_image_planes()) still defer when
       * AGX_BARRIER_OVERLAP is requested and mark cdm_stream_has_images. */
      hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_OVERLAP,
                          LIBAGX_WRITE_U32, dummy, sizeof(dummy));
      assert(f.cs.stats.cmds == 4);
      assert(f.cs.stats.flushes == 2);
      assert(f.cs.cdm_flush_pending);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 3);
      assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
      fixture_fini(&f);
   }

   /* 2-4. M5 pure-buffer query helpers: weak tails, coalesced OQ publish,
    * zero strong-tail inflation, and zero cdm_stream_has_images poisoning. */
   {
      struct hk_physical_device pdev = {0};
      pdev.vk.properties.maxComputeSharedMemorySize = 32768;
      pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;

      struct agx_bo prog_bo = {0};
      struct agx_precompiled_shader prog = {0};
      prog.bo = &prog_bo;
      prog.ptr = UINT64_C(0x100000003c0);
      prog.info.main_size = 64;
      prog.info.nr_gprs = 8;
      prog.info.agx3_staging_known = true;
      prog.b.workgroup = (struct agx_workgroup){32, 1, 1};

      static uint8_t main_buf[4096];
      static uint8_t ioto_buf[4096];
      static uint8_t streams_buf[4 * HK_M5_CDM_ROOT_SIZE];
      struct agx_va ioto_va = {
         .addr = UINT64_C(0x10000090000),
         .size_B = sizeof(ioto_buf),
      };
      struct agx_bo ioto_bo = {0};
      ioto_bo.va = &ioto_va;
      ioto_bo.size = sizeof(ioto_buf);
      ioto_bo.flags = AGX_BO_HOST_PTR;
      ioto_bo._map = ioto_buf;

      /* 2. M5 hk_dispatch_imm_writes() for non-query writes (4B buffer update /
       *    buffer marker): keeps weak tail with zero eager flush. */
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 2, 0);
      f.dev.host_alias.dynamic = false;
      f.dev.vk.physical = &pdev.vk;
      prog_bo.dev = &f.dev.dev;
      ioto_bo.dev = &f.dev.dev;
      p_atomic_set(&prog_bo.refcnt, 64);
      f.dev.bg_eot.precomp[LIBAGX_WRITE_U32] = &prog;
      f.dev.bg_eot.precomp[LIBAGX_WRITE_U32S] = &prog;
      f.dev.bg_eot.precomp[LIBAGX_MERGE_OCCLUSION] = &prog;
      memset(main_buf, 0, sizeof(main_buf));
      memset(ioto_buf, 0, sizeof(ioto_buf));
      f.cmd.large_bos = UTIL_DYNARRAY_INIT;
      f.cmd.uploader.main.map = main_buf;
      f.cmd.uploader.main.capacity = sizeof(main_buf);
      f.cmd.uploader.main.base = UINT64_C(0x30000000);
      f.cmd.ioto.bo = &ioto_bo;
      f.cmd.ioto.map = ioto_buf;
      f.cmd.ioto.base = ioto_va.addr;
      f.cmd.ioto.capacity = sizeof(ioto_buf);

      const struct libagx_imm_write w0 = {
         .address = UINT64_C(0x40000000),
         .value = 0x12345678u,
         .kind = LIBAGX_IMM_WRITE_STORE,
      };
      f.cs.imm_writes = UTIL_DYNARRAY_INIT;
      util_dynarray_append(&f.cs.imm_writes, w0);
      f.cs.imm_writes_need_flush = false;
      hk_dispatch_imm_writes(&f.cmd, &f.cs);
      assert(!vk_command_buffer_has_error(&f.cmd.vk));
      assert(f.cs.stats.cmds == 1);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.anatomy_m5_strong_tails == 0);
      assert(f.cs.current == f.cs.weak_barrier_end);
      assert(*((uint32_t *)f.cs.current - 1) == WEAK_RECORD);
      assert(f.cs.has_unflushed_xfer_write);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      util_dynarray_fini(&f.cmd.large_bos);
      alias_copy_fixture_fini(&f);

      /* 3. M5 hk_queue_write(): 1 publish flush before the store, weak tail
       *    after it (no second flush, no strong tail, no image poisoning). */
      alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 2, 0);
      f.dev.host_alias.dynamic = false;
      f.dev.vk.physical = &pdev.vk;
      prog_bo.dev = &f.dev.dev;
      ioto_bo.dev = &f.dev.dev;
      p_atomic_set(&prog_bo.refcnt, 64);
      f.dev.bg_eot.precomp[LIBAGX_WRITE_U32] = &prog;
      memset(main_buf, 0, sizeof(main_buf));
      memset(ioto_buf, 0, sizeof(ioto_buf));
      f.cmd.large_bos = UTIL_DYNARRAY_INIT;
      f.cmd.uploader.main.map = main_buf;
      f.cmd.uploader.main.capacity = sizeof(main_buf);
      f.cmd.uploader.main.base = UINT64_C(0x30000000);
      f.cmd.ioto.bo = &ioto_bo;
      f.cmd.ioto.map = ioto_buf;
      f.cmd.ioto.base = ioto_va.addr;
      f.cmd.ioto.capacity = sizeof(ioto_buf);

      record_app_launch(&f, false);
      hk_queue_write(&f.cmd, UINT64_C(0x40000000), 1, false);
      assert(!vk_command_buffer_has_error(&f.cmd.vk));
      assert(f.cs.stats.cmds == 2);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.anatomy_m5_strong_tails == 0);
      assert(f.cs.current == f.cs.weak_barrier_end);
      assert(*((uint32_t *)f.cs.current - 1) == WEAK_RECORD);
      assert(f.cs.has_unflushed_xfer_write);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      util_dynarray_fini(&f.cmd.large_bos);
      alias_copy_fixture_fini(&f);

      /* 4. M5 hk_flush_oq_merges() with 4 availability writes: 1 merge launch,
       *    1 publish flush, 1 coalesced libagx_write_u32s launch (not 5 strong
       *    launches + 4 per-query publish flushes). */
      alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 2, 0);
      f.dev.host_alias.dynamic = false;
      f.dev.vk.physical = &pdev.vk;
      list_inithead(&f.cmd.control_streams);
      f.cmd.current_cs.cs = NULL;
      prog_bo.dev = &f.dev.dev;
      ioto_bo.dev = &f.dev.dev;
      p_atomic_set(&prog_bo.refcnt, 64);
      f.dev.bg_eot.precomp[LIBAGX_WRITE_U32] = &prog;
      f.dev.bg_eot.precomp[LIBAGX_WRITE_U32S] = &prog;
      f.dev.bg_eot.precomp[LIBAGX_MERGE_OCCLUSION] = &prog;
      struct agx_va oq_va = {.addr = UINT64_C(0x41000000), .size_B = 4096};
      struct agx_bo oq_bo = {.va = &oq_va};
      f.dev.occlusion_queries.bo = &oq_bo;
      memset(main_buf, 0, sizeof(main_buf));
      memset(ioto_buf, 0, sizeof(ioto_buf));
      memset(streams_buf, 0, sizeof(streams_buf));
      f.cmd.large_bos = UTIL_DYNARRAY_INIT;
      f.cmd.oq_merges = UTIL_DYNARRAY_INIT;
      f.cmd.oq_merged_available = UTIL_DYNARRAY_INIT;
      f.cmd.uploader.main.map = main_buf;
      f.cmd.uploader.main.capacity = sizeof(main_buf);
      f.cmd.uploader.main.base = UINT64_C(0x30000000);
      f.cmd.uploader.streams.map = streams_buf;
      f.cmd.uploader.streams.capacity = sizeof(streams_buf);
      f.cmd.uploader.streams.base = UINT64_C(0x20000000);
      f.cmd.ioto.bo = &ioto_bo;
      f.cmd.ioto.map = ioto_buf;
      f.cmd.ioto.base = ioto_va.addr;
      f.cmd.ioto.capacity = sizeof(ioto_buf);

      const uint32_t m0 = 0x00010000u, m1 = 0x00020001u;
      util_dynarray_append(&f.cmd.oq_merges, m0);
      util_dynarray_append(&f.cmd.oq_merges, m1);
      for (uint64_t q = 0; q < 4; ++q) {
         uint64_t addr = UINT64_C(0x42000000) + q * 4;
         util_dynarray_append(&f.cmd.oq_merged_available, addr);
      }

      hk_flush_oq_merges(&f.cmd);
      assert(!vk_command_buffer_has_error(&f.cmd.vk));
      struct hk_cs *oq_cs = f.cmd.current_cs.cs;
      assert(oq_cs != NULL);
      assert(oq_cs->stats.cmds == 2);
      assert(oq_cs->stats.flushes == 1);
      assert(oq_cs->anatomy_m5_strong_tails == 0);
      assert(oq_cs->current == oq_cs->weak_barrier_end);
      assert(*((uint32_t *)oq_cs->current - 1) == WEAK_RECORD);
      assert(oq_cs->has_unflushed_xfer_write);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      destroy_all_control_streams(&f.cmd);
      util_dynarray_fini(&f.cmd.oq_merges);
      util_dynarray_fini(&f.cmd.oq_merged_available);
      util_dynarray_fini(&f.cmd.large_bos);
      alias_copy_fixture_fini(&f);
   }
}

/* Catch-all MEMORY_READ barriers between pure-SSBO compute dispatches or
 * coherent global-store transfers defer strong CDM flushes via
 * pending_memory_read_flush on single-die agx_chip_cdm_pure_ssbo_weak() chips
 * while materializing the flush before descriptor-buffer, ray-tracing SBT,
 * image, indirect-arg, or stream-end consumers and flushing immediately on
 * explicit descriptor/preprocess/SBT/host/aliased/image-stream barriers. */
static void
test_agx3_memory_read_deferred_cdm_flush(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned clusters;
      bool expect_weak;
   } chips[] = {
      {AGX_CHIP_G15S, 15, 2, true},
      {AGX_CHIP_G16G, 16, 1, true},
      {AGX_CHIP_G17P, 16, 2, true},
      {AGX_CHIP_G17G, 17, 1, true},
      {AGX_CHIP_G17S, 17, 2, true},
      {AGX_CHIP_G17C, 17, 4, true},
      {AGX_CHIP_G17D, 17, 4, false},
   };
   const VkPipelineStageFlags2 catchall_src_stage =
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_COPY_BIT |
      VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkAccessFlags2 catchall_src_access =
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkPipelineStageFlags2 catchall_dst_stage =
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkAccessFlags2 catchall_dst_access =
      VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;

   struct fixture *f = calloc(1, sizeof(*f));
   assert(f);

   /* 1. Multi-dispatch chain separated by catch-all MEMORY_READ | MEMORY_WRITE
    *    barriers stays weak on single-die pure-SSBO chips and flushes once at
    *    stream close; dual-die G17D flushes at every barrier. */
   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      alias_copy_fixture_init(f, chips[ci].chip, chips[ci].gen,
                              chips[ci].clusters, 0);
      const unsigned dispatches = 7;

      for (unsigned i = 0; i < dispatches; ++i) {
         record_app_launch(f, false);
         f->cs.app_dispatch_end = f->cs.current;
         record_memory_barrier(f, catchall_src_stage, catchall_src_access,
                               catchall_dst_stage, catchall_dst_access);
         assert(f->cs.app_dispatch_end == NULL);
      }

      if (chips[ci].expect_weak) {
         assert(f->cs.stats.flushes == 0);
         assert(count_records(f, WEAK_RECORD) == dispatches);
         assert(f->cs.pending_ssbo_image_flush);
         assert(f->cs.pending_indirect_arg_flush);
         assert(f->cs.pending_memory_read_flush);
         assert(util_dynarray_num_elements(&f->cmd.alias_sites,
                                           struct hk_alias_site) == dispatches);
         hk_cdm_end_stream_flush(&f->cmd, &f->cs);
         assert(f->cs.stats.flushes == 1);
         assert(!f->cs.pending_ssbo_image_flush);
         assert(!f->cs.pending_indirect_arg_flush);
         assert(!f->cs.pending_memory_read_flush);
      } else {
         assert(f->cs.stats.flushes == dispatches);
         assert(!f->cs.pending_memory_read_flush);
      }
      alias_copy_fixture_fini(f);
   }

   /* 2. Bound descriptor buffer and ray-tracing SBT consumers materialize the
    *    deferred flush after a pure-SSBO MEMORY_READ barrier. */
   for (unsigned consumer = 0; consumer < 2; ++consumer) {
      alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
      record_app_launch(f, false);
      record_memory_barrier(f, catchall_src_stage, catchall_src_access,
                            catchall_dst_stage, catchall_dst_access);
      assert(f->cs.stats.flushes == 0);
      assert(f->cs.pending_memory_read_flush);

      /* Plain pure-SSBO launch stays weak. */
      record_app_launch(f, false);
      assert(f->cs.stats.flushes == 0);
      assert(f->cs.pending_memory_read_flush);

      if (consumer == 0)
         f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
      else
         f->cmd.state.cs.descriptors.root.cs.trace_rays_addr = 0x10000ull;

      record_app_launch(f, false);
      f->cmd.state.cs.descriptors.buffer_active = 0;
      f->cmd.state.cs.descriptors.root.cs.trace_rays_addr = 0;
      assert(f->cs.stats.flushes == 1);
      assert(!f->cs.pending_memory_read_flush);
      assert(!f->cs.pending_ssbo_image_flush);
      assert(!f->cs.pending_indirect_arg_flush);
      alias_copy_fixture_fini(f);
   }

   /* 3. Coherent global-store transfer loop with ALL_COMMANDS MEMORY_READ |
    *    MEMORY_WRITE -> pure-SSBO compute stays weak across repeated barriers
    *    without poisoning pending_xfer_chain, keeps meta copies weak even with
    *    a compute descriptor buffer bound, and flushes on descriptor-buffer or
    *    ray-tracing SBT launches. */
   for (unsigned consumer = 0; consumer < 2; ++consumer) {
      alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
      const VkPipelineStageFlags2 xfer_src_stage =
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
      const VkAccessFlags2 xfer_src_access =
         VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

      for (unsigned i = 0; i < 4; ++i) {
         record_copy(f, true, true);
         record_memory_barrier(f, xfer_src_stage, xfer_src_access,
                               catchall_dst_stage, catchall_dst_access);
         assert(f->cs.stats.flushes == 0);
         assert(f->cs.pending_xfer_visibility_flush);
         assert(f->cs.pending_xfer_requires_global_store);
         assert(f->cs.pending_memory_read_flush);
         assert(!f->cs.pending_xfer_chain);
         record_app_launch(f, false);
         assert(f->cs.stats.flushes == 0);
      }

      if (consumer == 0) {
         /* Meta global-store copy stays weak even while an app compute
          * descriptor buffer is bound; the subsequent app launch flushes. */
         f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
         record_copy(f, true, true);
         assert(f->cs.stats.flushes == 0);
         assert(f->cs.pending_memory_read_flush);
      } else {
         f->cmd.state.cs.descriptors.root.cs.trace_rays_addr = 0x10000ull;
      }

      record_app_launch(f, false);
      f->cmd.state.cs.descriptors.buffer_active = 0;
      f->cmd.state.cs.descriptors.root.cs.trace_rays_addr = 0;
      assert(f->cs.stats.flushes == 1);
      assert(!f->cs.pending_memory_read_flush);
      assert(!f->cs.pending_xfer_visibility_flush);
      assert(!f->cs.pending_xfer_requires_global_store);
      alias_copy_fixture_fini(f);
   }

   /* 4. Negative controls: explicit descriptor/preprocess-write/SBT/host
    *    barriers, live VA aliases, prior image writes (including buffer-only
    *    barriers), tiled image uploads, and FULLCDMBARRIER MUST flush
    *    immediately; read-only COMMAND_PREPROCESS_READ_BIT_EXT lowers to
    *    INDIRECT_COMMAND_READ_BIT (hk_dependency_lower_preprocess()). */
   {
      const VkAccessFlags2 reject_dst[] = {
         VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT,
         VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT |
            VK_ACCESS_2_MEMORY_WRITE_BIT,
         VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT,
         VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(reject_dst); ++i) {
         alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
         record_app_launch(f, false);
         record_memory_barrier(f, catchall_src_stage, catchall_src_access,
                               catchall_dst_stage, reject_dst[i]);
         assert(f->cs.stats.flushes == 1);
         assert(f->cs.strong_flush_end == f->cs.current);
         assert(!f->cs.pending_memory_read_flush);
         alias_copy_fixture_fini(f);

         alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
         record_copy(f, true, true);
         record_memory_barrier(
            f,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            catchall_dst_stage, reject_dst[i]);
         assert(f->cs.stats.flushes == 1);
         assert(f->cs.strong_flush_end == f->cs.current);
         assert(!f->cs.pending_memory_read_flush);
         assert(!f->cs.pending_xfer_visibility_flush);
         assert(!f->cs.pending_xfer_requires_global_store);
         alias_copy_fixture_fini(f);
      }

      /* Read-only COMMAND_PREPROCESS_READ_BIT_EXT lowers to
       * INDIRECT_COMMAND_READ_BIT and defers via pending_indirect_arg_flush. */
      alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
      record_app_launch(f, false);
      record_memory_barrier(f, catchall_src_stage, catchall_src_access,
                            catchall_dst_stage,
                            VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT);
      assert(f->cs.stats.flushes == 0);
      assert(f->cs.strong_flush_end == NULL);
      assert(f->cs.pending_ssbo_image_flush);
      assert(f->cs.pending_indirect_arg_flush);
      assert(!f->cs.pending_memory_read_flush);
      alias_copy_fixture_fini(f);

      /* Tiled image upload stays weak across transfer-only barriers, but a
       * non-transfer MEMORY_READ barrier flushes immediately. */
      alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
      record_copy(f, true, true);
      f->cs.has_unflushed_tiled_upload = true;
      record_memory_barrier(f, VK_PIPELINE_STAGE_2_COPY_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COPY_BIT, 0);
      assert(f->cs.stats.flushes == 0);
      assert(f->cs.has_unflushed_tiled_upload);
      assert(f->cs.pending_xfer_visibility_flush);
      assert(f->cs.pending_xfer_requires_global_store);
      record_memory_barrier(
         f, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
      assert(f->cs.stats.flushes == 1);
      assert(f->cs.strong_flush_end == f->cs.current);
      assert(!f->cs.has_unflushed_tiled_upload);
      assert(!f->cs.pending_memory_read_flush);
      assert(!f->cs.pending_xfer_visibility_flush);
      assert(!f->cs.pending_xfer_requires_global_store);
      alias_copy_fixture_fini(f);

      /* HOST stage with MEMORY_READ flushes immediately. */
      alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
      record_app_launch(f, false);
      record_memory_barrier(f, catchall_src_stage, catchall_src_access,
                            catchall_dst_stage | VK_PIPELINE_STAGE_2_HOST_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT);
      assert(f->cs.stats.flushes == 1);
      assert(!f->cs.pending_memory_read_flush);
      alias_copy_fixture_fini(f);

      /* Live VA alias flushes immediately with memory scope. */
      alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 1);
      record_app_launch(f, false);
      record_memory_barrier(f, catchall_src_stage, catchall_src_access,
                            catchall_dst_stage, catchall_dst_access);
      assert(f->cs.stats.flushes == 1);
      assert(f->cs.memory_flush_end == f->cs.current);
      assert(!f->cs.pending_memory_read_flush);
      alias_copy_fixture_fini(f);

      /* Prior image write + buffer-only MEMORY_READ barrier flushes
       * immediately (buffer_only_with_images must not defer MEMORY_READ). */
      alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
      record_app_launch(f, true);
      assert(f->cmd.state.cs.cdm_stream_has_images);
      const VkBufferMemoryBarrier2 buf_mem_read = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .size = VK_WHOLE_SIZE,
      };
      const VkDependencyInfo buf_mem_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &buf_mem_read,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &buf_mem_read_dep);
      assert(f->cs.stats.flushes == 1);
      assert(f->cs.strong_flush_end == f->cs.current);
      assert(!f->cs.pending_memory_read_flush);
      alias_copy_fixture_fini(f);

      /* FULLCDMBARRIER override flushes immediately. */
      alias_copy_fixture_init(f, AGX_CHIP_G17P, 16, 2, 0);
      f->dev.perftest |= HK_PERF_FULLCDMBARRIER;
      record_app_launch(f, false);
      record_memory_barrier(f, catchall_src_stage, catchall_src_access,
                            catchall_dst_stage, catchall_dst_access);
      assert(f->cs.stats.flushes == 1);
      assert(!f->cs.pending_memory_read_flush);
      alias_copy_fixture_fini(f);
   }

   free(f);
}

/* On G15 with COMPUTE_TI_SPILL_LAUNCH:
 * - A strong indirect-read barrier records pending_indirect_geom_word so a
 *   later Mode-1 launch after intervening direct dispatches upgrades that
 *   recorded 0x60001560 word in place to 0x600215fe instead of emitting a
 *   second flush; streams without Mode-1 launches keep 0x60001560.
 * - An intervening pure COMPUTE->COMPUTE SSBO barrier does not force a wide
 *   flush at cs->current on non-as_build streams, while an intervening weak
 *   indirect-read barrier or as_build stream still flushes at cs->current.
 * - hk_cdm_defer_att_barrier() stays unblocked when pending_indirect_geom_word
 *   is recorded, and rejects when pending_indirect_geom_word is NULL. */
static void
test_g15_indirect_geom_in_place_upgrade(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   const VkMemoryBarrier2 all_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   const VkDependencyInfo all_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &all_mb,
   };
   const VkMemoryBarrier2 cs_ssbo_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo cs_ssbo_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_ssbo_mb,
   };
   const VkMemoryBarrier2 cs_ind_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   const VkDependencyInfo cs_ind_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_ind_mb,
   };
   const VkMemoryBarrier2 att_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_mb,
   };

   /* 1. Strong barrier with images sets pending_indirect_geom_word = W1;
    *    intervening direct dispatch + Mode-1 launch patches W1 in place from
    *    0x60001560 to 0x600215fe without emitting a second flush. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) = 0x60000160u;
   hk_CmdPipelineBarrier2(cb, &all_dep);
   uint32_t *w1 = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   assert(f.cs.stats.flushes == 1);
   assert(*w1 == 0x60001560u);
   assert(f.cs.pending_indirect_geom_flush);
   assert(f.cs.pending_indirect_geom_word == w1);

   /* Simulate an intervening direct compute dispatch ending in weak 0x60000160. */
   f.cs.current = (uint8_t *)f.cs.current + 64;
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.app_dispatch_end = f.cs.current;
   uint32_t *w2 = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *w2 = 0x60000160u;
   f.cs.stats.cmds++;

   /* Pure COMPUTE->COMPUTE SSBO barrier does not block in-place upgrade of W1. */
   hk_CmdPipelineBarrier2(cb, &cs_ssbo_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.pending_ssbo_image_flush);
   assert(f.cs.pending_indirect_geom_word == w1);

   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.stats.flushes == 1);
   assert(*w1 == 0x600215feu);
   assert(*w2 == 0x60000160u);
   assert(!f.cs.pending_indirect_geom_flush);
   assert(f.cs.pending_indirect_geom_word == NULL);
   assert(f.cs.pending_ssbo_image_flush);

   /* 2. Immediate Mode-1 launch right after strong barrier (W1 == current - 4)
    *    upgrades W1 in place and advances memory_flush_end. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) = 0x60000160u;
   hk_CmdPipelineBarrier2(cb, &all_dep);
   w1 = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   assert(f.cs.pending_indirect_geom_word == w1);
   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.stats.flushes == 1);
   assert(*w1 == 0x600215feu);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(!f.cs.pending_indirect_geom_flush);
   assert(f.cs.pending_indirect_geom_word == NULL);

   /* 3. Intervening weak indirect-read barrier clears pending_indirect_geom_word
    *    so Mode-1 flushes at cs->current (covering the later dispatch). */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) = 0x60000160u;
   hk_CmdPipelineBarrier2(cb, &all_dep);
   w1 = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   assert(f.cs.pending_indirect_geom_word == w1);
   f.cs.current = (uint8_t *)f.cs.current + 64;
   f.cs.weak_barrier_end = f.cs.current;
   w2 = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *w2 = 0x60000160u;
   f.cs.stats.cmds++;
   hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
   assert(f.cs.pending_indirect_geom_flush);
   assert(f.cs.pending_indirect_geom_word == NULL);
   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.stats.flushes == 2);
   assert(*w1 == 0x60001560u);
   assert(*w2 == 0x600215feu);
   assert(!f.cs.pending_indirect_geom_flush);

   /* 4. Pure COMPUTE->COMPUTE SSBO barrier alone does not trigger 0x600215fe
    *    on non-as_build streams, while as_build stays conservative. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) = 0x60000160u;
   hk_CmdPipelineBarrier2(cb, &cs_ssbo_dep);
   assert(f.cs.pending_ssbo_image_flush && !f.cs.pending_indirect_geom_flush);
   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.stats.flushes == 0);
   assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
          0x60000160u);

   f.cs.as_build = true;
   hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
   assert(f.cs.stats.flushes == 1);
   assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
          0x600215feu);
   f.cs.as_build = false;

   /* 5. hk_cdm_defer_att_barrier() allows deferral when pending_indirect_geom_word
    *    is recorded (strong flush already in active chunk) and refuses when
    *    pending_indirect_geom_word is NULL. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   *(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) = 0x60000160u;
   hk_CmdPipelineBarrier2(cb, &all_dep);
   assert(f.cs.pending_indirect_geom_flush && f.cs.pending_indirect_geom_word);
   f.cs.sync.kind = HK_SYNC_GFX;
   f.cs.fs2cs_flushed = false;
   assert(hk_cdm_defer_att_barrier(&f.cmd, &f.cs, &att_dep));
   f.cs.pending_indirect_geom_word = NULL;
   assert(!hk_cdm_defer_att_barrier(&f.cmd, &f.cs, &att_dep));

   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

/* Once a strong visibility flush drains an FS2CS stream, cs->sync.kind keeps
 * HK_SYNC_GFX for cross-stream queue sync, while cs->fs2cs_flushed = true stops
 * treating subsequent pure-compute barriers and stream close as holding
 * unflushed FS2CS writes. A subsequent FS2CS dispatch clears fs2cs_flushed. */
static void
test_fs2cs_stream_flushed_unblocks_compute_and_end_stream(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };
   const VkMemoryBarrier2 cs_ssbo_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo cs_ssbo_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_ssbo_mb,
   };
   const VkMemoryBarrier2 att_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
   };
   const VkDependencyInfo att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_mb,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;
      fixture_init(&f, chips[i], chips[i] == AGX_CHIP_G15S ? 15 :
                                 chips[i] == AGX_CHIP_G17P ? 16 : 17, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* 1. Unflushed FS2CS stream blocks pure_ssbo_weak and flushes at close. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE;
      f.cmd.state.cs.cdm_stream_has_images = false;
      assert(hk_cs_has_unflushed_fs2cs(&f.dev, &f.cs));
      hk_CmdPipelineBarrier2(cb, &cs_ssbo_dep);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.fs2cs_flushed);
      assert(f.cs.sync.kind & HK_SYNC_GFX);
      assert(!hk_cs_has_unflushed_fs2cs(&f.dev, &f.cs));

      /* 2. After that strong flush, subsequent pure-SSBO compute work keeps
       *    weak barriers and skips redundant end-of-stream strong flush when
       *    no deferred flags remain. */
      f.cs.current = (uint8_t *)f.cs.current + 64;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.app_dispatch_end = f.cs.current;
      f.cs.stats.cmds++;
      f.cs.stats.flushes = 0;
      hk_CmdPipelineBarrier2(cb, &cs_ssbo_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);

      /* A graphics-only barrier after fs2cs_flushed emits zero flushes. */
      f.cs.pending_ssbo_image_flush = false;
      f.cs.pending_ssbo_barrier_end = NULL;
      hk_CmdPipelineBarrier2(cb, &att_dep);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.pending_att_flush);

      /* Closing the stream with no pending compute/FS2CS flags emits 0 flushes. */
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.strong_flush_end != f.cs.current);

      /* 3. Appending another FS2CS pass clears fs2cs_flushed so end-of-stream
       *    flushes again. */
      f.cs.current = (uint8_t *)f.cs.current + 64;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_fs2cs_note_reads(&f.cmd, &f.cs, NULL, NULL);
      assert(!f.cs.fs2cs_flushed);
      assert(hk_cs_has_unflushed_fs2cs(&f.dev, &f.cs));
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.fs2cs_flushed);

      /* 4. hk_cs_merge_cdm_until() propagates fs2cs_flushed safely. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.sync.kind = HK_SYNC_GFX;
      f.cs.fs2cs_flushed = true;
      struct hk_cs tail = f.cs;
      uint8_t tail_stream[AGX3_CDM_BARRIER_SIZE] = {0};
      tail.start = tail_stream;
      tail.current = tail_stream + sizeof(tail_stream);
      tail.end = tail.current;
      tail.weak_barrier_end = tail.current;
      tail.strong_flush_end = NULL;
      tail.sync.kind = HK_SYNC_GFX;
      tail.fs2cs_flushed = false;
      assert(hk_cs_merge_cdm_until(&f.cs, &tail, tail.current));
      assert(!f.cs.fs2cs_flushed);

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }
}

/* Verify FS2CS WAR weak ordering guardrails (dual-die G17D and FULLCDMBARRIER
 * still flush strongly) and hk_fs2cs_needs_ssbo_flush() precision. */
static void
test_fs2cs_war_weak_ordering_and_ssbo_flush_precision(void)
{
   static struct fs2cs_images t;
   fs2cs_images_init(&t);
   const struct hk_image *const w = &t.image[0], *const z = &t.image[1];

   struct hk_shader *reads = calloc(1, sizeof(*reads));
   struct hk_shader *fs2cs_opt = calloc(1, sizeof(*fs2cs_opt));
   assert(reads && fs2cs_opt);
   reads->info.reads_images = true;
   fs2cs_opt->info.stage = MESA_SHADER_COMPUTE;
   fs2cs_opt->info.writes_images = true;
   fs2cs_opt->info.reads_images = true;

   const VkMemoryBarrier2 att_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_mb,
   };

   /* 1. FULLCDMBARRIER still forces a strong flush on writes_read_image. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G15S, 15, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      f.dev.dev.params.num_clusters_total = 2;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x600215feu;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      struct hk_cs render = {.type = HK_CS_VDM};

      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.sync.kind = HK_SYNC_GFX;
      f.cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
      assert(fs2cs_pass(&f, &render, z, NULL, reads));
      assert(f.cs.fs2cs_reads.bloom == UINT64_MAX);
      hk_CmdPipelineBarrier2(cb, &att_dep);
      assert(f.cs.pending_att_flush);
      render.sync.dep[HK_SYNC_CDM].cut = &f.cs;

      /* Single-die AGX3 without FULLCDMBARRIER orders behind 0x60000160 with 0
       * strong flushes and records an alias patch site. */
      assert(!fs2cs_pass(&f, &render, w, NULL, NULL));
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_att_flush);
      assert(f.cmd.alias_sites.size > 0);

      /* FULLCDMBARRIER forces a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.sync.kind = HK_SYNC_GFX;
      f.cs.pending_att_flush = true;
      f.cs.fs2cs_reads.bloom = UINT64_MAX;
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      render.sync.dep[HK_SYNC_CDM].cut = &f.cs;
      assert(!fs2cs_pass(&f, &render, w, NULL, NULL));
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_att_flush);

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }

   /* 2. Dual-die G17D keeps a strong flush on writes_read_image. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G17D, 17, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      f.dev.dev.params.num_clusters_total = 2;
      struct hk_cs render = {.type = HK_CS_VDM};

      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.sync.kind = HK_SYNC_GFX;
      f.cs.pending_att_flush = true;
      f.cs.fs2cs_reads.bloom = UINT64_MAX;
      render.sync.dep[HK_SYNC_CDM].cut = &f.cs;
      assert(!fs2cs_pass(&f, &render, w, NULL, NULL));
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_att_flush);
      fixture_fini(&f);
   }

   /* 3. hk_fs2cs_needs_ssbo_flush() skips flushing for optimal-image FS2CS
    *    without linear aliases, and flushes on texel buffers, linear/aliased
    *    attachments, live linear aliases, or gfx descriptor buffers with
    *    pending_memory_read_flush. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G15S, 15, 0);
      f.dev.host_alias.dynamic = true;
      struct hk_image att_img = *w;
      struct hk_image_view att_iv = {
         .vk = {.image = &att_img.vk},
      };
      f.cmd.state.gfx.render.color_att_count = 1;
      f.cmd.state.gfx.render.color_att[0].iview = &att_iv;

      assert(!hk_fs2cs_needs_ssbo_flush(&f.cmd, &f.cs, fs2cs_opt, NULL));

      f.cs.pending_memory_read_flush = true;
      f.cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
      assert(hk_fs2cs_needs_ssbo_flush(&f.cmd, &f.cs, fs2cs_opt, NULL));
      f.cmd.state.gfx.descriptors.buffer_active = 0;
      f.cs.pending_memory_read_flush = false;

      att_img.vk.tiling = VK_IMAGE_TILING_LINEAR;
      assert(hk_fs2cs_needs_ssbo_flush(&f.cmd, &f.cs, fs2cs_opt, NULL));
      att_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;

      att_img.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      assert(hk_fs2cs_needs_ssbo_flush(&f.cmd, &f.cs, fs2cs_opt, NULL));
      att_img.vk.create_flags = 0;

      fs2cs_opt->info.reads_texel_buffers = true;
      assert(hk_fs2cs_needs_ssbo_flush(&f.cmd, &f.cs, fs2cs_opt, NULL));
      fs2cs_opt->info.reads_texel_buffers = false;

      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      assert(hk_fs2cs_needs_ssbo_flush(&f.cmd, &f.cs, fs2cs_opt, NULL));
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);

      fixture_fini(&f);
   }

   free(fs2cs_opt);
   free(reads);
}

/* Batched COPY/TRANSFER_WRITE barriers stay weak on a pure-SSBO compute CDM
 * stream with no active transfer writes (taking coherent-xfer deferral or
 * flushing whenever an unflushed transfer write or pending transfer visibility
 * flush is live), while standalone COPY/TRANSFER_WRITE barriers on a
 * compute-only stream keep weak ordering via the non-CDM source branch and
 * fail closed on active image transfers or unflushed_avail. */
static void
test_agx3_batched_xfer_write_and_pure_compute_xfer_barrier(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f.dev.dev.params.num_clusters_total = 2;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct hk_image img = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_IMAGE},
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      },
      .plane_count = 1,
      .planes = {{.addr = UINT64_C(0x10000000)}},
   };
   const VkMemoryBarrier2 cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkImageMemoryBarrier2 xfer_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&img),
   };
   const VkDependencyInfo batched_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_ib,
   };
   const VkDependencyInfo standalone_xfer_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_ib,
   };

   /* 1. Pure-compute stream with no unflushed transfer writes keeps weak on
    *    batched COPY/TRANSFER_WRITE + COMPUTE/SSBO barrier. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_COMPUTE;
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_CmdPipelineBarrier2(cb, &batched_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_ssbo_image_flush);

   /* 2. With has_unflushed_xfer_write armed, the batched barrier MUST NOT take
    *    pure_ssbo_weak: without images it takes coherent-xfer deferral
    *    (pending_xfer_visibility_flush), and with image writes or an already
    *    pending transfer visibility flush it flushes strongly. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_XFER;
   f.cs.has_unflushed_xfer_write = true;
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_CmdPipelineBarrier2(cb, &batched_dep);
   assert(f.cs.stats.flushes == 0);
   assert(!f.cs.pending_ssbo_image_flush);
   assert(f.cs.pending_xfer_visibility_flush);
   assert(f.cs.pending_xfer_requires_global_store);

   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_XFER;
   f.cs.has_unflushed_xfer_write = true;
   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_CmdPipelineBarrier2(cb, &batched_dep);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.has_unflushed_xfer_write);

   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_XFER;
   f.cs.pending_xfer_visibility_flush = true;
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_CmdPipelineBarrier2(cb, &batched_dep);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.pending_xfer_visibility_flush);

   /* 3. Standalone COPY/TRANSFER_WRITE barrier on a compute-only stream with
    *    no active transfer work (!xfer_active_in_cs) keeps weak ordering via
    *    the non-CDM source branch, while an active image transfer or
    *    unflushed_avail still flushes strongly. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_COMPUTE;
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_CmdPipelineBarrier2(cb, &standalone_xfer_dep);
   assert(f.cs.stats.flushes == 0);

   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_COMPUTE | HK_SYNC_XFER;
   f.cs.has_unflushed_xfer_write = true;
   f.cs.has_unflushed_xfer_image_write = true;
   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_CmdPipelineBarrier2(cb, &standalone_xfer_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_visibility_flush);
   assert(!f.cs.pending_xfer_requires_global_store);

   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_COMPUTE;
   f.cs.unflushed_avail = true;
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_CmdPipelineBarrier2(cb, &standalone_xfer_dep);
   assert(f.cs.stats.flushes == 1);

   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

/* Batched vkd3d-proton source scopes carrying COMMAND_PREPROCESS_BIT_EXT |
 * COMMAND_PREPROCESS_READ_BIT_EXT alongside MEMORY_WRITE_BIT and another
 * source stage lower preprocess -> DRAW_INDIRECT while preserving MEMORY_WRITE
 * and stay weak on single-die AGX3 chips (both pure-SSBO and optimal-image
 * deferral streams), while standalone preprocess + MEMORY_WRITE, explicit
 * COMMAND_PREPROCESS_WRITE_BIT_EXT, destination MEMORY_WRITE, dual-die G17D,
 * FULLCDMBARRIER, and live VA aliases still flush strongly. */
static void
test_agx3_batched_src_preprocess_with_memory_write(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 ind = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const VkPipelineStageFlags2 pre =
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
   const VkAccessFlags2 ind_r = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
   const VkAccessFlags2 pre_r = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;
   const VkAccessFlags2 pre_w = VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT;
   const VkAccessFlags2 mw = VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;

      /* 1. Pure-SSBO stream: batched src preprocess + MEMORY_WRITE stays weak. */
      struct fixture f;
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      record_app_launch(&f, false);
      record_memory_barrier(&f, all | ind | pre, mw | ind_r | pre_r | sw, comp,
                            sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      assert(!f.cs.app_dispatch_end);
      assert(!f.cs.overlap_precomp_end);

      /* 2. Optimal-image stream (defer_optimal_image_writes): stays weak too. */
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
      record_memory_barrier(&f, all | ind | pre, mw | ind_r | pre_r | sw, comp,
                            sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_ssbo_image_flush);
      alias_copy_fixture_fini(&f);
   }

   /* 3. Negative controls: standalone src COMMAND_PREPROCESS + MEMORY_WRITE,
    *    explicit COMMAND_PREPROCESS_WRITE, dst COMMAND_PREPROCESS_READ |
    *    MEMORY_WRITE, dual-die G17D, FULLCDMBARRIER, and live VA alias all
    *    flush strongly. */
   struct fixture f;
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   record_app_launch(&f, false);
   record_memory_barrier(&f, pre, mw | pre_r, comp, sr);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   record_app_launch(&f, false);
   record_memory_barrier(&f, all | pre, pre_w | pre_r | sw, comp, sr);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   record_app_launch(&f, false);
   record_memory_barrier(&f, comp, sw, all | ind | pre, mw | ind_r | pre_r);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   alias_copy_fixture_init(&f, AGX_CHIP_G17D, 17, 4, 0);
   record_app_launch(&f, false);
   record_memory_barrier(&f, all | ind | pre, mw | ind_r | pre_r | sw, comp,
                         sr);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
   record_app_launch(&f, false);
   record_memory_barrier(&f, all | ind | pre, mw | ind_r | pre_r | sw, comp,
                         sr);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 1);
   record_app_launch(&f, false);
   record_memory_barrier(&f, all | ind | pre, mw | ind_r | pre_r | sw, comp,
                         sr);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   alias_copy_fixture_fini(&f);
}

/* Optimal-image streams defer MEMORY_READ_BIT and batched closed-VDM /
 * closed-transfer image layout transitions (RTV->SRV, DSV->SRV, COPY_DEST->SRV)
 * across subsequent pure-SSBO and pure-SSBO ray-query dispatches; pure-SSBO
 * streams also defer batched non-compute image layout transitions and patch on
 * late linear-image aliasing. Fail-closed checks cover G17D, FULLCDMBARRIER,
 * fs2cs_stream, has_unflushed_xfer_write, texel-buffer writers, descriptor /
 * RT-SBT / texture / AS-build ray-query consumers, live linear aliases,
 * visibility-only layout transitions, and UNDEFINED / PREINITIALIZED. */
static void
test_agx3_optimal_image_memory_read_and_layout_transitions(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 color =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 mr = VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 mw = VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 cw = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 xw = VK_ACCESS_2_TRANSFER_WRITE_BIT;

   struct hk_image opt_img = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_IMAGE},
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      },
      .plane_count = 1,
      .planes = {{.addr = 0x2000000}},
   };
   const VkMemoryBarrier2 cs_mem_rw = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = all | comp,
      .srcAccessMask = sw | mw | mr,
      .dstStageMask = all | comp,
      .dstAccessMask = sr | mr | mw,
   };
   const VkImageMemoryBarrier2 rtv_to_srv = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = color,
      .srcAccessMask = cw,
      .dstStageMask = comp,
      .dstAccessMask = sr,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&opt_img),
   };
   const VkImageMemoryBarrier2 copy_to_srv = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = copy,
      .srcAccessMask = xw,
      .dstStageMask = comp,
      .dstAccessMask = sr,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&opt_img),
   };
   const VkImageMemoryBarrier2 batched_imgs[2] = {rtv_to_srv, copy_to_srv};
   const VkDependencyInfo batched_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_mem_rw,
      .imageMemoryBarrierCount = 2,
      .pImageMemoryBarriers = batched_imgs,
   };

   struct hk_shader rq_pure_ssbo = {
      .info = {.stage = MESA_SHADER_COMPUTE},
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader rq_with_tex = {
      .info = {
         .stage = MESA_SHADER_COMPUTE,
         .reads_images = true,
      },
      .b.info.uses_ray_traversal = true,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;

      /* 1. Optimal-image stream + catch-all MEMORY_READ + batched RTV->SRV and
       *    COPY_DEST->SRV layout transitions stays weak, arms all deferral
       *    obligations, skips pure-SSBO ray-query without AS build, patches on
       *    late linear alias, and flushes on AS-build ray-query, texture-reading
       *    ray-query, descriptor buffer, and RT-SBT consumers. */
      struct fixture f;
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      f.dev.host_alias.flush_word = memory_flush_record(&f);

      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      f.cmd.linear_img_deferred_ro_tex = false;
      const uint32_t *bar_tail = (uint32_t *)f.cs.current - 1;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_memory_read_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);

      /* Pure-SSBO ray-query without AS build does NOT access images and does
       * NOT flush pending_image_write_flush. */
      assert(!hk_agx3_shader_accesses_images_for_cdm(&f.cmd, &rq_pure_ssbo,
                                                    NULL));
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_pure_ssbo,
                                                      NULL));
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, false);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_memory_read_flush);

      /* With cdm_stream_has_as_build set, pure-SSBO ray-query MUST flush via
       * hk_agx3_shader_needs_ssbo_flush_for_cdm(). */
      f.cmd.state.cs.cdm_stream_has_as_build = true;
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_pure_ssbo,
                                                     NULL));
      f.cmd.state.cs.cdm_stream_has_as_build = false;

      /* Ray-query that also reads images MUST flush pending_image_write_flush. */
      assert(hk_agx3_shader_accesses_images_for_cdm(&f.cmd, &rq_with_tex,
                                                    NULL));

      /* Late linear-image alias patches the recorded weak barrier. */
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      hk_cmd_buffer_patch_alias_sites(&f.cmd);
      assert(*bar_tail == f.dev.host_alias.flush_word);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);

      /* Descriptor-buffer consumer materializes pending_memory_read_flush. */
      f.cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, false);
      f.cmd.state.cs.descriptors.buffer_active = 0;
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_memory_read_flush);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_ssbo_image_flush);
      alias_copy_fixture_fini(&f);

      /* 2. Pure-SSBO stream (!cdm_stream_has_images) with batched RTV->SRV and
       *    COPY_DEST->SRV layout transitions stays weak and arms late-alias
       *    patching. */
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      record_app_launch(&f, false);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      f.cmd.linear_img_deferred_ro_tex = false;
      bar_tail = (uint32_t *)f.cs.current - 1;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cs.pending_memory_read_flush);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      hk_cmd_buffer_patch_alias_sites(&f.cmd);
      assert(*bar_tail == f.dev.host_alias.flush_word);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      alias_copy_fixture_fini(&f);
   }

   /* 3. Negative controls on G17P and G17D. */
   struct fixture f;

   /* Dual-die G17D always flushes. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17D, 17, 4, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* FULLCDMBARRIER always flushes. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* Unflushed FS2CS stream blocks COLOR_ATTACHMENT_WRITE layout deferral. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   record_app_launch(&f, false);
   f.cs.sync.kind |= HK_SYNC_GFX;
   f.cs.fs2cs_flushed = false;
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* Active unflushed transfer write blocks batched COPY_DEST->SRV deferral. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   f.cs.has_unflushed_xfer_write = true;
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* Texel-buffer writer downgrades cdm_stream_optimal_images_only and flushes. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, true, false);
   emit_native_launch(&f);
   assert(!f.cmd.state.cs.cdm_stream_optimal_images_only);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* Live linear image/buffer alias flushes immediately. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
   record_app_launch(&f, false);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_dep);
   assert(f.cs.stats.flushes == 1);
   p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
   alias_copy_fixture_fini(&f);

   /* Pure-SSBO stream rejects compute-write image layout transition. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
   record_app_launch(&f, false);
   const VkImageMemoryBarrier2 cs_write_layout = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = comp,
      .dstAccessMask = sr,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&opt_img),
   };
   const VkDependencyInfo cs_write_layout_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_mem_rw,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &cs_write_layout,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                          &cs_write_layout_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);
}

/* Pure-SSBO compute -> COPY/CLEAR/ALL_TRANSFER barriers stay weak on single-die
 * AGX3 chips and allow subsequent xfer_global_store_recording COPY_UINT4 /
 * FILL_UINT4 and newly whitelisted DGC/RT/mesh/query/tess precomps to run
 * without forcing a strong CDM flush, while image-writing streams, BLIT/RESOLVE
 * destinations, unguarded COPY_UINT4/FILL_UINT4, uses_txf, dual-die G17D,
 * FULLCDMBARRIER, and VA aliases fail closed. */
static void
test_agx3_compute_to_xfer_weak_and_precomp_global_mem(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 clear = VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkPipelineStageFlags2 all_xfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 xr = VK_ACCESS_2_TRANSFER_READ_BIT;
   const VkAccessFlags2 xw = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const uint64_t dummy_args[4] = {0x40000000ull, 0x40001000ull, 32, 0};

   /* 1. COMPUTE -> COPY/CLEAR/ALL_TRANSFER barrier weak vs fail-closed. */
   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;
      const VkPipelineStageFlags2 ok_dsts[] = {copy, clear, all_xfer};

      for (unsigned d = 0; d < ARRAY_SIZE(ok_dsts); ++d) {
         struct fixture f;
         alias_copy_fixture_init(&f, chip, gen, clusters, 0);
         record_app_launch(&f, false);
         f.cs.app_dispatch_end = f.cs.current;
         f.cs.overlap_precomp_end = f.cs.current;
         record_memory_barrier(&f, comp, sw, ok_dsts[d],
                               d == 1 ? xw : xr);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.app_dispatch_end == NULL);
         assert(f.cs.overlap_precomp_end == NULL);
         alias_copy_fixture_fini(&f);
      }
   }

   /* Negative & optimal-image barrier controls: texel-buffer writers,
    * live linear-image buffer aliases, BLIT/RESOLVE dst, G17D, and
    * FULLCDMBARRIER all flush strongly, whereas optimal-only image writers
    * with no linear alias defer the PBE flush via pending_image_write_flush. */
   {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, true, false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(!f.cmd.state.cs.cdm_stream_optimal_images_only);
      record_memory_barrier(&f, comp, sw, copy, xr);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
      record_memory_barrier(&f, comp, sw, copy, xr);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
      record_memory_barrier(&f, comp, sw, copy, xr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);
      alias_copy_fixture_fini(&f);

      const VkPipelineStageFlags2 bad_dsts[] = {
         VK_PIPELINE_STAGE_2_BLIT_BIT,
         VK_PIPELINE_STAGE_2_RESOLVE_BIT,
      };
      for (unsigned d = 0; d < ARRAY_SIZE(bad_dsts); ++d) {
         alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
         record_app_launch(&f, false);
         record_memory_barrier(&f, comp, sw, bad_dsts[d], xr);
         assert(f.cs.stats.flushes == 1);
         alias_copy_fixture_fini(&f);
      }

      /* Dual-die G17D uses its memory-scoped ordering record path rather
       * than pure_ssbo_weak (so pending_ssbo_image_flush stays clear). */
      alias_copy_fixture_init(&f, AGX_CHIP_G17D, 17, 4, 0);
      record_app_launch(&f, false);
      record_memory_barrier(&f, comp, sw, copy, xr);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.pending_ssbo_image_flush);
      alias_copy_fixture_fini(&f);

      /* Active VA aliasing forces a strong flush. */
      alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 1);
      record_app_launch(&f, false);
      record_memory_barrier(&f, comp, sw, copy, xr);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      record_app_launch(&f, false);
      record_memory_barrier(&f, comp, sw, copy, xr);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);
   }

   /* 2. Precomp global-memory fast path: COPY_UINT4 / FILL_UINT4 under
    *    xfer_global_store_recording and newly whitelisted DGC/RT/mesh/query/
    *    tess kernels on G15S/G16G/G17P (g17p) and G17G/G17S/G17C/G17D (m5). */
   static const enum libagx_program new_pure_precomps[] = {
      LIBAGX_DGC_PATCH_ROOTS,
      LIBAGX_TRACE_RAYS_INDIRECT_SETUP,
      LIBAGX_MESH_CONSERVATIVE_PREP,
      LIBAGX_COUNT_EVENT_RESET,
      LIBAGX_TESS_SETUP_INDIRECT_BATCH,
   };
   const struct {
      enum agx_chip chip;
      uint32_t gen;
      bool is_m5;
   } precomp_chips[] = {
      {AGX_CHIP_G15S, 15, false},
      {AGX_CHIP_G16G, 16, false},
      {AGX_CHIP_G17P, 16, false},
      {AGX_CHIP_G17G, 17, true},
      {AGX_CHIP_G17S, 17, true},
      {AGX_CHIP_G17C, 17, true},
      {AGX_CHIP_G17D, 17, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(precomp_chips); ++i) {
      const enum agx_chip chip = precomp_chips[i].chip;
      const bool single_die = agx_chip_cdm_pure_ssbo_weak(chip);
      struct precomp_barrier_fixture pf;
      precomp_barrier_fixture_init(&pf, chip, precomp_chips[i].gen, 0);
      pf.base.dev.bg_eot.precomp[LIBAGX_FILL_UINT4] = &pf.prog;
      for (unsigned p = 0; p < ARRAY_SIZE(new_pure_precomps); ++p)
         pf.base.dev.bg_eot.precomp[new_pure_precomps[p]] = &pf.prog;

      /* COPY_UINT4 and FILL_UINT4 WITH xfer_global_store_recording skip flush
       * and preserve !cdm_stream_has_images on single-die chips. */
      const enum libagx_program xfer_precomps[] = {
         LIBAGX_COPY_UINT4,
         LIBAGX_FILL_UINT4,
      };
      for (unsigned p = 0; p < ARRAY_SIZE(xfer_precomps); ++p) {
         seed_weak_pending_ssbo(&pf.base);
         pf.base.cmd.state.xfer_global_store_recording = true;
         if (precomp_chips[i].is_m5)
            hk_dispatch_precomp_m5(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                                   xfer_precomps[p], dummy_args,
                                   sizeof(dummy_args));
         else
            hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                                     xfer_precomps[p], dummy_args,
                                     sizeof(dummy_args));
         pf.base.cmd.state.xfer_global_store_recording = false;
         assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
         assert(!pf.base.cmd.state.cs.cdm_stream_has_images);
         if (single_die) {
            assert(pf.base.cs.stats.flushes == 0);
            assert(pf.base.cs.pending_ssbo_image_flush);
         } else {
            assert(pf.base.cs.stats.flushes == 1);
         }

         /* Without xfer_global_store_recording, both flush and mark images. */
         seed_weak_pending_ssbo(&pf.base);
         if (precomp_chips[i].is_m5)
            hk_dispatch_precomp_m5(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                                   xfer_precomps[p], dummy_args,
                                   sizeof(dummy_args));
         else
            hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                                     xfer_precomps[p], dummy_args,
                                     sizeof(dummy_args));
         assert(pf.base.cs.stats.flushes == 1);
         assert(pf.base.cmd.state.cs.cdm_stream_has_images);

         /* uses_txf fails closed even when xfer_global_store_recording is set. */
         pf.base.dev.bg_eot.precomp[xfer_precomps[p]] = &pf.txf_prog;
         seed_weak_pending_ssbo(&pf.base);
         pf.base.cmd.state.xfer_global_store_recording = true;
         if (precomp_chips[i].is_m5)
            hk_dispatch_precomp_m5(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                                   xfer_precomps[p], dummy_args,
                                   sizeof(dummy_args));
         else
            hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                                     xfer_precomps[p], dummy_args,
                                     sizeof(dummy_args));
         pf.base.cmd.state.xfer_global_store_recording = false;
         pf.base.dev.bg_eot.precomp[xfer_precomps[p]] = &pf.prog;
         assert(pf.base.cs.stats.flushes == 1);
      }

      /* Newly whitelisted pure-global precomps skip flush on single-die chips
       * and flush on G17D. */
      for (unsigned p = 0; p < ARRAY_SIZE(new_pure_precomps); ++p) {
         seed_weak_pending_ssbo(&pf.base);
         if (precomp_chips[i].is_m5)
            hk_dispatch_precomp_m5(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                                   new_pure_precomps[p], dummy_args,
                                   sizeof(dummy_args));
         else
            hk_dispatch_precomp_g17p(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                                     new_pure_precomps[p], dummy_args,
                                     sizeof(dummy_args));
         assert(!vk_command_buffer_has_error(&pf.base.cmd.vk));
         assert(!pf.base.cmd.state.cs.cdm_stream_has_images);
         if (single_die) {
            assert(pf.base.cs.stats.flushes == 0);
            assert(pf.base.cs.pending_ssbo_image_flush);
         } else {
            assert(pf.base.cs.stats.flushes == 1);
         }
      }

      precomp_barrier_fixture_fini(&pf);
   }
}

/* FS2CS dispatches writing only optimal non-aliased color attachments (without
 * texel buffers) preserve cdm_stream_optimal_images_only so subsequent compute
 * barriers can defer PBE flushes across pure-SSBO dispatches, while linear or
 * aliased color attachments or reads_texel_buffers downgrade it. */
static void
test_fs2cs_preserves_optimal_images_only(void)
{
   const struct {
      enum agx_chip chip;
      uint32_t gen;
      bool is_m5;
   } chips[] = {
      {AGX_CHIP_G17P, 16, false},
      {AGX_CHIP_G17S, 17, true},
      {AGX_CHIP_G17C, 17, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct precomp_barrier_fixture pf;
      precomp_barrier_fixture_init(&pf, chips[i].chip, chips[i].gen, 0);

      struct hk_shader shader = {
         .info = {
            .stage = MESA_SHADER_COMPUTE,
            .writes_images = true,
            .agx3_root_uniform = 0,
         },
         .b.info = {
            .stage = MESA_SHADER_COMPUTE,
            .agx3_staging_known = true,
         },
         .only_linked = &pf.linked,
      };
      struct agx_ptr root_alloc =
         hk_pool_alloc(&pf.base.cmd, sizeof(struct hk_root_descriptor_table), 64);
      assert(root_alloc.cpu && root_alloc.gpu);
      struct hk_root_descriptor_table root_copy = {
         .root_desc_addr = root_alloc.gpu,
      };
      memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

      struct hk_image att_img = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_IMAGE},
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
      };
      struct hk_image_view att_iv = {
         .vk = {.image = &att_img.vk},
      };
      pf.base.cmd.state.gfx.render.color_att_count = 1;
      pf.base.cmd.state.gfx.render.color_att[0].iview = &att_iv;

      /* 1. Optimal non-aliased attachment preserves cdm_stream_optimal_images_only. */
      pf.base.cmd.state.cs.cdm_stream_has_images = false;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = false;
      bool ok = chips[i].is_m5
         ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                root_alloc.gpu, 2, 2, 8, NULL)
         : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                  root_alloc.gpu, 2, 2, 8, NULL);
      assert(ok);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);
      assert(pf.base.cmd.state.cs.cdm_stream_optimal_images_only);

      /* 2. Linear color attachment downgrades cdm_stream_optimal_images_only. */
      att_img.vk.tiling = VK_IMAGE_TILING_LINEAR;
      ok = chips[i].is_m5
         ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                root_alloc.gpu, 2, 2, 8, NULL)
         : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                  root_alloc.gpu, 2, 2, 8, NULL);
      assert(ok);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);
      assert(!pf.base.cmd.state.cs.cdm_stream_optimal_images_only);
      att_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;

      /* 3. VK_IMAGE_CREATE_ALIAS_BIT downgrades cdm_stream_optimal_images_only. */
      pf.base.cmd.state.cs.cdm_stream_has_images = false;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = false;
      att_img.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
      ok = chips[i].is_m5
         ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                root_alloc.gpu, 2, 2, 8, NULL)
         : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                  root_alloc.gpu, 2, 2, 8, NULL);
      assert(ok);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);
      assert(!pf.base.cmd.state.cs.cdm_stream_optimal_images_only);
      att_img.vk.create_flags = 0;

      /* 4. Read-only texel buffer SRV (reads_texel_buffers=true,
       *    writes_texel_buffers=false) preserves cdm_stream_optimal_images_only. */
      pf.base.cmd.state.cs.cdm_stream_has_images = false;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = false;
      shader.info.reads_texel_buffers = true;
      shader.info.writes_texel_buffers = false;
      ok = chips[i].is_m5
         ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                root_alloc.gpu, 2, 2, 8, NULL)
         : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                  root_alloc.gpu, 2, 2, 8, NULL);
      assert(ok);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);
      assert(pf.base.cmd.state.cs.cdm_stream_optimal_images_only);

      /* 5. writes_texel_buffers downgrades cdm_stream_optimal_images_only. */
      pf.base.cmd.state.cs.cdm_stream_has_images = false;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = false;
      shader.info.writes_texel_buffers = true;
      ok = chips[i].is_m5
         ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                root_alloc.gpu, 2, 2, 8, NULL)
         : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader, &root_copy,
                                  root_alloc.gpu, 2, 2, 8, NULL);
      assert(ok);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);
      assert(!pf.base.cmd.state.cs.cdm_stream_optimal_images_only);

      precomp_barrier_fixture_fini(&pf);
   }
}

static void
test_agx2_reads_only_and_deferred_vis_flushes(void)
{
   struct agx_shader_info pure = make_compute_shader_info(false);
   struct agx_shader_info img = make_compute_shader_info(true);

   /* 1. AGX2 reads-only WAR barrier (SHADER_READ -> SHADER_READ | SHADER_WRITE,
    *    such as D3D12 SRV -> UAV) downgrades to 0x170 even on an image stream,
    *    while preserving cdm_stream_has_images and any existing strong_flush_end. */
   {
      struct hk_image plain_img = {0};
      plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      plain_img.vk.usage =
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

      const VkImageMemoryBarrier2 srv_to_uav = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&plain_img),
      };
      const VkDependencyInfo srv_to_uav_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &srv_to_uav,
      };

      struct fixture f;
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      emit_launch(&f, &img);
      void *after_l1 = f.cs.current;
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(hk_dependency_needs_cdm_cache_flush(&f.cmd, &srv_to_uav_dep));
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &srv_to_uav_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      assert(f.cmd.state.cs.cdm_barrier_war_only);

      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      assert(f.cmd.state.cs.cdm_stream_has_images);

      /* An already-emitted 0x1ff strong flush (e.g. after precomp) is preserved
       * in place by preserve_strong rather than downgraded to 0x170. */
      uint32_t *precomp_flush = emit_precomp_launch(&f);
      assert(*precomp_flush == barrier_record(0x1ffu));
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &srv_to_uav_dep));
      emit_launch(&f, &pure);
      assert(*precomp_flush == barrier_record(0x1ffu));
      fixture_fini(&f);
   }

   /* 2. AGX2 COMPUTE -> strictly graphics-only visibility flush defers across
    *    independent compute dispatches, materializing full 0x1ff (or 0xfffff
    *    when sparse_used) at stream close, indirect/image consumer, or
    *    chaining barrier (COMPUTE/TRANSFER/HOST). */
   {
      const VkMemoryBarrier2 cs_to_fs_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo cs_to_fs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_to_fs_mb,
      };
      const VkMemoryBarrier2 fs_to_cs_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_NONE,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo fs_to_cs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &fs_to_cs_mb,
      };
      const VkMemoryBarrier2 fs_to_host_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_NONE,
         .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
         .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
      };
      const VkDependencyInfo fs_to_host_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &fs_to_host_mb,
      };
      const VkMemoryBarrier2 cs_to_all_gfx_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo cs_to_all_gfx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_to_all_gfx_mb,
      };

      /* (a) Independent pure-SSBO dispatches stay overlapped until close. */
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      emit_launch(&f, &pure);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &cs_to_fs_dep));
      assert(!f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cs.pending_gfx_visibility_flush);
      emit_launch(&f, &pure);
      assert(f.cs.stats.cmds == 2);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_gfx_visibility_flush);
      p_atomic_set(&f.dev.sparse_used, 1);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(f.cs.stats.flushes == 1);
      assert(*((uint32_t *)f.cs.current - 1) ==
             barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      fixture_fini(&f);

      /* (b) Image consumer materializes full 0x1ff before launching. */
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      emit_launch(&f, &pure);
      void *after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &cs_to_fs_dep));
      assert(f.cs.pending_gfx_visibility_flush);
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      assert(!f.cs.pending_gfx_visibility_flush);
      fixture_fini(&f);

      /* (c) Chaining FRAG -> COMPUTE materializes full 0x1ff before next CS. */
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      emit_launch(&f, &pure);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &cs_to_fs_dep));
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &fs_to_cs_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      assert(!f.cs.pending_gfx_visibility_flush);
      fixture_fini(&f);

      /* (d) Chaining FRAG -> HOST splits and closes the stream. */
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      emit_launch(&f, &pure);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &cs_to_fs_dep));
      assert(hk_cdm_record_pipeline_barrier(&f.cmd, &fs_to_host_dep));
      assert(f.cs.cdm_barrier_split);
      fixture_fini(&f);

      /* (e) ALL_GRAPHICS includes DRAW_INDIRECT and must NOT defer. */
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      emit_launch(&f, &pure);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &cs_to_all_gfx_dep));
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      fixture_fini(&f);
   }

   /* 3. AGX2 deferrable TRANSFER_WRITE -> non-TRANSFER upload visibility flush:
    *    consecutive uploads stay overlapped until a non-upload consumer,
    *    chaining barrier, or stream close (0x1ff / 0xfffff if sparse_used). */
   {
      const VkMemoryBarrier2 xfer_to_fs_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo xfer_to_fs_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &xfer_to_fs_mb,
      };
      const VkMemoryBarrier2 fs_to_xfer_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_NONE,
         .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      };
      const VkDependencyInfo fs_to_xfer_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &fs_to_xfer_mb,
      };
      const VkMemoryBarrier2 xfer_to_xfer_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      };
      const VkDependencyInfo xfer_to_xfer_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &xfer_to_xfer_mb,
      };

      /* (a) Upload -> XFER->FRAG -> Upload overlaps; non-upload CS flushes 0x1ff. */
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      f.cmd.state.xfer_upload_recording = true;
      f.cmd.sync.xfer_depth = 1;
      emit_launch(&f, &pure);
      assert(f.cs.has_unflushed_xfer_write);
      f.cmd.state.xfer_upload_recording = false;
      f.cmd.sync.xfer_depth = 0;

      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &xfer_to_fs_dep));
      assert(!f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cs.pending_xfer_visibility_flush);

      f.cmd.state.xfer_upload_recording = true;
      f.cmd.sync.xfer_depth = 1;
      emit_launch(&f, &pure);
      f.cmd.state.xfer_upload_recording = false;
      f.cmd.sync.xfer_depth = 0;
      assert(f.cs.stats.cmds == 2);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);

      void *before_cs = f.cs.current;
      emit_launch(&f, &pure);
      assert(*(uint32_t *)before_cs == barrier_record(0x1ffu));
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
      fixture_fini(&f);

      /* (b) Chaining FRAG -> XFER materializes full 0x1ff before next upload. */
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      f.cmd.state.xfer_upload_recording = true;
      f.cmd.sync.xfer_depth = 1;
      emit_launch(&f, &pure);
      f.cmd.state.xfer_upload_recording = false;
      f.cmd.sync.xfer_depth = 0;
      void *after_u1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &xfer_to_fs_dep));
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &fs_to_xfer_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      f.cmd.state.xfer_upload_recording = true;
      f.cmd.sync.xfer_depth = 1;
      emit_launch(&f, &pure);
      f.cmd.state.xfer_upload_recording = false;
      f.cmd.sync.xfer_depth = 0;
      assert(*(uint32_t *)after_u1 == barrier_record(0x1ffu));
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(f.cs.has_unflushed_xfer_write);
      fixture_fini(&f);

      /* (c) XFER -> XFER is NOT deferred and emits 0x1ff between uploads. */
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      f.cmd.state.xfer_upload_recording = true;
      f.cmd.sync.xfer_depth = 1;
      emit_launch(&f, &pure);
      f.cmd.state.xfer_upload_recording = false;
      f.cmd.sync.xfer_depth = 0;
      after_u1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &xfer_to_xfer_dep));
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      f.cmd.state.xfer_upload_recording = true;
      f.cmd.sync.xfer_depth = 1;
      emit_launch(&f, &pure);
      f.cmd.state.xfer_upload_recording = false;
      f.cmd.sync.xfer_depth = 0;
      assert(*(uint32_t *)after_u1 == barrier_record(0x1ffu));
      fixture_fini(&f);
   }
}

static void
test_agx2_copy_pending_and_hoist(void)
{
   struct fixture f;
   struct hk_physical_device pdev = {0};
   fixture_init(&f, AGX_CHIP_G13G, 13, 0);
   pdev.vk.properties.maxComputeWorkGroupCount[0] = 65535;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.dev.vk.physical = &pdev.vk;
   for (unsigned i = 0; i < ARRAY_SIZE(f.dev.meta.buffer_access.optimal_wg_size);
        ++i)
      f.dev.meta.buffer_access.optimal_wg_size[i] = 64;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   simple_mtx_init(&f.dev.image_va_binds_lock, mtx_plain);
   list_inithead(&f.cmd.control_streams);

   struct hk_device_memory mem = {0};
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   rb_tree_init(&mem.image_va_binds);

   struct hk_buffer src_buf = {0};
   src_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   src_buf.vk.size = 0x10000;
   src_buf.vk.device_address = UINT64_C(0x10000000);
   src_buf.storage_backing_handle = 1;
   src_buf.va_bind_tracked = true;
   src_buf.va_bind_mem = &mem;
   src_buf.va_bind_lo = src_buf.vk.device_address;
   src_buf.va_bind_hi = src_buf.vk.device_address + src_buf.vk.size;

   struct hk_buffer dst_buf = {0};
   dst_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   dst_buf.vk.size = 0x10000;
   dst_buf.vk.device_address = UINT64_C(0x20000000);
   dst_buf.storage_backing_handle = 2;
   dst_buf.va_bind_tracked = true;
   dst_buf.va_bind_mem = &mem;
   dst_buf.va_bind_lo = dst_buf.vk.device_address;
   dst_buf.va_bind_hi = dst_buf.vk.device_address + dst_buf.vk.size;

   /* Set up a pass-merge candidate VDM stream that read [0x30000000, 0x30001000). */
   struct hk_cs vdm_cs = {0};
   vdm_cs.type = HK_CS_VDM;
   vdm_cs.stats.cmds = 1;
   vdm_cs.pass_merge_buf_tracked_cmds = 1;
   vdm_cs.pass_merge_buf_read_count = 1;
   vdm_cs.pass_merge_buf_reads[0].lo = UINT64_C(0x30000000);
   vdm_cs.pass_merge_buf_reads[0].hi = UINT64_C(0x30001000);
   list_addtail(&vdm_cs.node, &f.cmd.control_streams);

   f.cmd.current_cs.cs = NULL;
   f.cmd.pass_merge.valid = true;
   f.cmd.pass_merge.cs = &vdm_cs;
   f.cmd.pass_merge.next_seq = f.cmd.sync.next_seq;
   f.cmd.pass_merge.sync_epoch = f.cmd.sync.epoch;

   /* 1. Disjoint small buffer copy on AGX2 queues into copy_pending with
    *    hoist_unsafe == false (admitted for pass-merge copy_hoist). */
   const VkBufferCopy2 reg0 = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
      .srcOffset = 0,
      .dstOffset = 0,
      .size = 256,
   };
   const VkCopyBufferInfo2 copy0 = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&src_buf),
      .dstBuffer = hk_buffer_to_handle(&dst_buf),
      .regionCount = 1,
      .pRegions = &reg0,
   };
   hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(&f.cmd), &copy0);
   assert(f.cmd.copy_pending.batch.count == 1);
   assert(!f.cmd.copy_pending.hoist_unsafe);
   assert(!f.cmd.copy_pending.crossed_barrier);

   /* 2. A COPY -> COPY barrier keeps the queued batch open and marks
    *    crossed_barrier, and a second disjoint small copy joins the batch. */
   const VkMemoryBarrier2 copy_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   const VkDependencyInfo copy_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &copy_mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &copy_dep);
   assert(f.cmd.copy_pending.batch.count == 1);
   assert(f.cmd.copy_pending.crossed_barrier);

   const VkBufferCopy2 reg1 = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
      .srcOffset = 1024,
      .dstOffset = 1024,
      .size = 256,
   };
   const VkCopyBufferInfo2 copy1 = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&src_buf),
      .dstBuffer = hk_buffer_to_handle(&dst_buf),
      .regionCount = 1,
      .pRegions = &reg1,
   };
   hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(&f.cmd), &copy1);
   assert(f.cmd.copy_pending.batch.count == 2);
   assert(!f.cmd.copy_pending.hoist_unsafe);
   assert(f.cmd.copy_pending.crossed_barrier);

   /* 3. Overlapping a tracked VDM buffer read fails closed (hoist_unsafe=true). */
   memset(&f.cmd.copy_pending, 0, sizeof(f.cmd.copy_pending));
   vdm_cs.pass_merge_buf_reads[0].lo = dst_buf.vk.device_address;
   vdm_cs.pass_merge_buf_reads[0].hi = dst_buf.vk.device_address + 512;
   hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(&f.cmd), &copy0);
   assert(f.cmd.copy_pending.batch.count == 1);
   assert(f.cmd.copy_pending.hoist_unsafe);

   /* 4. Untracked VDM draw (pass_merge_buf_reads_unsafe or tracked != cmds)
    *    fails closed (hoist_unsafe=true). */
   memset(&f.cmd.copy_pending, 0, sizeof(f.cmd.copy_pending));
   vdm_cs.pass_merge_buf_reads[0].lo = UINT64_C(0x30000000);
   vdm_cs.pass_merge_buf_reads[0].hi = UINT64_C(0x30001000);
   vdm_cs.pass_merge_buf_reads_unsafe = true;
   hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(&f.cmd), &copy0);
   assert(f.cmd.copy_pending.batch.count == 1);
   assert(f.cmd.copy_pending.hoist_unsafe);

   memset(&f.cmd.copy_pending, 0, sizeof(f.cmd.copy_pending));
   vdm_cs.pass_merge_buf_reads_unsafe = false;
   vdm_cs.pass_merge_buf_tracked_cmds = 0;
   hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(&f.cmd), &copy0);
   assert(f.cmd.copy_pending.batch.count == 1);
   assert(f.cmd.copy_pending.hoist_unsafe);

   /* 5. Verify the synthetic crossed_barrier dependency sets AGX2's
    *    cdm_barrier_pending + cdm_barrier_full_needed on an open CDM stream
    *    (cannot be deferred or downgraded to 0x170). */
   memset(&f.cmd.copy_pending, 0, sizeof(f.cmd.copy_pending));
   f.cmd.current_cs.cs = &f.cs;
   struct agx_shader_info pure = make_compute_shader_info(false);
   f.cmd.state.xfer_upload_recording = true;
   f.cmd.sync.xfer_depth = 1;
   emit_launch(&f, &pure);
   f.cmd.state.xfer_upload_recording = false;
   f.cmd.sync.xfer_depth = 0;
   void *after_copy = f.cs.current;

   const VkMemoryBarrier2 synth_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .dstAccessMask =
         VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
   };
   const VkDependencyInfo synth_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &synth_mb,
   };
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &synth_dep));
   assert(f.cmd.state.cs.cdm_barrier_pending);
   assert(f.cmd.state.cs.cdm_barrier_full_needed);
   assert(!f.cs.pending_xfer_visibility_flush);
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_copy == barrier_record(0x1ffu));

   free(f.cmd.copy_regions);
   f.cmd.copy_regions = NULL;
   simple_mtx_destroy(&mem.shader_reach.lock);
   simple_mtx_destroy(&f.dev.image_va_binds_lock);
   fixture_fini(&f);
}

/* Verify hk_copy_batch_fits() / hk_copy_batch_append_unchecked():
 * 1. Exact RAW (src-in-dst), WAW (dst-in-dst), and WAR (dst-in-src) conflict
 *    detection, including inside >256-region batches.
 * 2. Adjacent non-overlapping dst copies coalesce (left, right, bridge merge).
 * 3. >256 (up to HK_COPY_BATCH_REGIONS = 1024) disjoint non-self-overlapping
 *    copies pack into one batch without premature HK_COPY_BATCH_SCAN splits. */
static void
test_copy_batch_interval_conflicts_and_packing(void)
{
   struct fixture f;
   struct hk_physical_device pdev = {0};
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   pdev.vk.properties.maxComputeWorkGroupCount[0] = 65535;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.dev.vk.physical = &pdev.vk;
   for (unsigned i = 0; i < ARRAY_SIZE(f.dev.meta.buffer_access.optimal_wg_size);
        ++i)
      f.dev.meta.buffer_access.optimal_wg_size[i] = 64;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   simple_mtx_init(&f.dev.image_va_binds_lock, mtx_plain);
   list_inithead(&f.cmd.control_streams);

   struct hk_device_memory mem = {0};
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   rb_tree_init(&mem.image_va_binds);

   struct hk_buffer src_buf = {0};
   src_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   src_buf.vk.size = 1u << 22;
   src_buf.vk.device_address = UINT64_C(0x10000000);
   src_buf.storage_backing_handle = 1;
   src_buf.va_bind_tracked = true;
   src_buf.va_bind_mem = &mem;
   src_buf.va_bind_lo = src_buf.vk.device_address;
   src_buf.va_bind_hi = src_buf.vk.device_address + src_buf.vk.size;

   struct hk_buffer dst_buf = {0};
   dst_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   dst_buf.vk.size = 1u << 22;
   dst_buf.vk.device_address = UINT64_C(0x20000000);
   dst_buf.storage_backing_handle = 2;
   dst_buf.va_bind_tracked = true;
   dst_buf.va_bind_mem = &mem;
   dst_buf.va_bind_lo = dst_buf.vk.device_address;
   dst_buf.va_bind_hi = dst_buf.vk.device_address + dst_buf.vk.size;

   /* 1. Adjacent dst coalescing (right, left, and bridge merges) + WAW/RAW/WAR. */
   struct hk_copy_batch b = {0};
   const uint64_t src_base = src_buf.vk.device_address;
   const uint64_t dst_base = dst_buf.vk.device_address;
   /* Allocate region + interval backing table via one queued copy then reset. */
   const VkBufferCopy2 seed_reg = {.srcOffset = 0, .dstOffset = 0, .size = 64};
   const VkCopyBufferInfo2 seed_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&src_buf),
      .dstBuffer = hk_buffer_to_handle(&dst_buf),
      .regionCount = 1,
      .pRegions = &seed_reg,
   };
   hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(&f.cmd), &seed_info);
   assert(f.cmd.copy_regions != NULL);
   memset(&f.cmd.copy_pending, 0, sizeof(f.cmd.copy_pending));

   /* Insert [200, 300), [0, 100), [300, 400) -> 2 intervals [0,100), [200,400). */
   assert(hk_copy_batch_fits(&f.cmd, &b, src_base + 0, dst_base + 200, 100));
   hk_copy_batch_append_unchecked(&f.cmd, &b, src_base + 0, dst_base + 200, 100);
   assert(b.dst_interval_count == 1);

   assert(hk_copy_batch_fits(&f.cmd, &b, src_base + 100, dst_base + 0, 100));
   hk_copy_batch_append_unchecked(&f.cmd, &b, src_base + 100, dst_base + 0, 100);
   assert(b.dst_interval_count == 2);

   assert(hk_copy_batch_fits(&f.cmd, &b, src_base + 200, dst_base + 300, 100));
   hk_copy_batch_append_unchecked(&f.cmd, &b, src_base + 200, dst_base + 300, 100);
   assert(b.dst_interval_count == 2);

   /* Bridge-merge [100, 200) joins both into a single interval [0, 400). */
   assert(hk_copy_batch_fits(&f.cmd, &b, src_base + 300, dst_base + 100, 100));
   hk_copy_batch_append_unchecked(&f.cmd, &b, src_base + 300, dst_base + 100, 100);
   assert(b.count == 4 && b.dst_interval_count == 1);

   /* WAW: dst overlaps [0, 400) -> conflict. */
   assert(!hk_copy_batch_fits(&f.cmd, &b, src_base + 1000, dst_base + 399, 64));
   assert(!hk_copy_batch_fits(&f.cmd, &b, src_base + 1000, dst_base + 150, 16));
   /* RAW: src overlaps [0, 400) -> conflict. */
   assert(!hk_copy_batch_fits(&f.cmd, &b, dst_base + 250, dst_base + 800, 64));
   /* WAR: dst overlaps queued src [0, 400) -> conflict. */
   assert(!hk_copy_batch_fits(&f.cmd, &b, src_base + 1000, src_base + 250, 64));
   /* Disjoint from both src and dst -> fits. */
   assert(hk_copy_batch_fits(&f.cmd, &b, src_base + 1000, dst_base + 400, 64));

   /* 2. Pack >256 (512 non-contiguous out-of-order + 512 interleaved = 1024)
    *    into a single batch without premature HK_COPY_BATCH_SCAN splits, while
    *    still catching WAW/RAW against every single interval at count > 256. */
   b = (struct hk_copy_batch){0};
   /* Insert 512 disjoint 64 B regions spaced by 128 B in reversed order
    * (worst case for bounding box: dst_lo..dst_hi covers everything on iter 2). */
   for (unsigned i = 0; i < 512; ++i) {
      const uint64_t off = (uint64_t)(511u - i) * 128u;
      assert(hk_copy_batch_fits(&f.cmd, &b, src_base + off, dst_base + off, 64));
      hk_copy_batch_append_unchecked(&f.cmd, &b, src_base + off, dst_base + off, 64);
   }
   assert(b.count == 512 && b.dst_interval_count == 512);

   /* Verify WAW and RAW still reject overlapping slices at count = 512. */
   assert(!hk_copy_batch_fits(&f.cmd, &b, src_base + 0x100000, dst_base + 256 * 128u + 32, 64));
   assert(!hk_copy_batch_fits(&f.cmd, &b, dst_base + 17 * 128u + 16, dst_base + 0x100000, 32));
   /* Verify WAR against src bounding box fails closed safely at count > 256. */
   assert(!hk_copy_batch_fits(&f.cmd, &b, src_base + 0x100000, src_base + 64, 64));

   /* Fill the 512 interleaved 64 B gaps -> all 1024 pack into 1 batch and
    * coalesce down to 1 single interval! */
   for (unsigned i = 0; i < 512; ++i) {
      const uint64_t off = (uint64_t)i * 128u + 64u;
      assert(hk_copy_batch_fits(&f.cmd, &b, src_base + off, dst_base + off, 64));
      hk_copy_batch_append_unchecked(&f.cmd, &b, src_base + off, dst_base + off, 64);
   }
   assert(b.count == HK_COPY_BATCH_REGIONS && b.dst_interval_count == 1);
   /* At capacity (1024), a 1025th copy must not fit. */
   assert(!hk_copy_batch_fits(&f.cmd, &b, src_base + 0x200000, dst_base + 0x200000, 64));

   /* 3. End-to-end hk_CmdCopyBuffer2 queues 300 disjoint copies in one batch. */
   memset(&f.cmd.copy_pending, 0, sizeof(f.cmd.copy_pending));
   for (unsigned i = 0; i < 300; ++i) {
      const uint64_t off = (uint64_t)(299u - i) * 128u;
      const VkBufferCopy2 reg = {.srcOffset = off, .dstOffset = off, .size = 64};
      const VkCopyBufferInfo2 ci = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = hk_buffer_to_handle(&src_buf),
         .dstBuffer = hk_buffer_to_handle(&dst_buf),
         .regionCount = 1,
         .pRegions = &reg,
      };
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(&f.cmd), &ci);
   }
   assert(f.cmd.copy_pending.batch.count == 300);
   assert(f.cmd.copy_pending.batch.dst_interval_count == 300);

   free(f.cmd.copy_regions);
   f.cmd.copy_regions = NULL;
   simple_mtx_destroy(&mem.shader_reach.lock);
   simple_mtx_destroy(&f.dev.image_va_binds_lock);
   fixture_fini(&f);
}

/* AGX2 (M1/M2): non-sparse VA-aliasing resources (capture-and-replay buffers,
 * imported fd/dma-buf memory, aliasing host imports) tracked in
 * dev->va_alias_resources must upgrade AGX2 CDM barriers to the full word
 * (0xfffff) and patch pre-recorded sparse_sites at submit without making
 * sparse_used sticky. When va_alias_resources drops back to 0 (0 -> 1 -> 0
 * contrasting workload), new streams must return to fast 0x170/0x1ff barriers. */
static void
test_agx2_va_alias_cdm_barrier_upgrade(void)
{
   static const struct {
      enum agx_chip chip;
      uint32_t gen;
   } chips[] = {
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G13X, 13},
      {AGX_CHIP_G14G, 14},
      {AGX_CHIP_G14X, 14},
   };
   struct agx_shader_info pure = make_compute_shader_info(false);
   struct agx_shader_info img = make_compute_shader_info(true);
   VkMemoryBarrier2 mb_ssbo;
   VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb_ssbo);

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;

      /* 1. Positive: live va_alias_resources (sparse_used == 0) emits 0xfffff
       *    for pure SSBO barriers and stream-end flushes, records no patch
       *    sites, and prevents trailing-barrier narrowing to 0x170. */
      fixture_init(&f, chips[i].chip, chips[i].gen, 0);
      p_atomic_set(&f.dev.va_alias_resources, 1);
      assert(p_atomic_read(&f.dev.sparse_used) == 0);
      emit_launch(&f, &pure);
      void *after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      emit_launch(&f, &pure);
      uint32_t *mid_w = (uint32_t *)after_l1;
      assert(*mid_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      assert(!sparse_site_recorded(&f.cmd, mid_w));
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      uint32_t *tail_w = (uint32_t *)f.cs.current - 1;
      assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      assert(!sparse_site_recorded(&f.cmd, tail_w));
      assert(f.cmd.sparse_sites.size == 0);

      /* Directly trigger hk_cdm_narrow_trailing_barrier() with
       * strong_flush_end == current (bypassing hk_cdm_record_pipeline_barrier's
       * strong_flush_end early full-needed shortcut) in three cases:
       *  (a) va_alias_resources == 1 with 0xfffff tail -> stays 0xfffff;
       *  (b) va_alias_resources == 0 with already-0xfffff tail (no sparse_site)
       *      -> refuses to downgrade 0xfffff to 0x170;
       *  (c) va_alias_resources == 0 with 0x1ff tail (has sparse_site)
       *      -> narrows to 0x170; while va_alias_resources == 1 keeps 0x1ff. */
      assert(f.cs.strong_flush_end == f.cs.current);
      f.cmd.state.cs.cdm_barrier_pending = true;
      f.cmd.state.cs.cdm_barrier_full_needed = false;
      f.cmd.state.cs.cdm_barrier_war_only = false;
      emit_launch(&f, &pure);
      assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      uint32_t *full_tail = (uint32_t *)f.cs.current - 1;
      assert(*full_tail == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      assert(!sparse_site_recorded(&f.cmd, full_tail));
      p_atomic_set(&f.dev.va_alias_resources, 0);
      f.cmd.state.cs.cdm_barrier_pending = true;
      f.cmd.state.cs.cdm_barrier_full_needed = false;
      f.cmd.state.cs.cdm_barrier_war_only = false;
      emit_launch(&f, &pure);
      assert(*full_tail == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      fixture_fini(&f);

      /* (c) 0x1ff tail with sparse_site: va_alias_resources == 1 prevents
       *     narrowing; va_alias_resources == 0 narrows to 0x170. */
      fixture_init(&f, chips[i].chip, chips[i].gen, 0);
      emit_launch(&f, &pure);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      uint32_t *strong_tail = (uint32_t *)f.cs.current - 1;
      assert(*strong_tail == barrier_record(0x1ffu));
      assert(sparse_site_recorded(&f.cmd, strong_tail));
      p_atomic_set(&f.dev.va_alias_resources, 1);
      f.cmd.state.cs.cdm_barrier_pending = true;
      f.cmd.state.cs.cdm_barrier_full_needed = false;
      f.cmd.state.cs.cdm_barrier_war_only = false;
      emit_launch(&f, &pure);
      assert(*strong_tail == barrier_record(0x1ffu));
      fixture_fini(&f);

      fixture_init(&f, chips[i].chip, chips[i].gen, 0);
      emit_launch(&f, &pure);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      strong_tail = (uint32_t *)f.cs.current - 1;
      assert(*strong_tail == barrier_record(0x1ffu));
      assert(sparse_site_recorded(&f.cmd, strong_tail));
      f.cmd.state.cs.cdm_barrier_pending = true;
      f.cmd.state.cs.cdm_barrier_full_needed = false;
      f.cmd.state.cs.cdm_barrier_war_only = false;
      emit_launch(&f, &pure);
      assert(*strong_tail == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      fixture_fini(&f);

      /* 2. Positive: pre-recorded CB (va_alias_resources == 0) upgrades its
       *    0x170 and 0x1ff sparse_sites when va_alias_resources becomes 1,
       *    sets sparse_patched, and does not re-bump pack_gen on repeat. */
      fixture_init(&f, chips[i].chip, chips[i].gen, 0);
      emit_launch(&f, &pure);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      emit_launch(&f, &pure);
      mid_w = (uint32_t *)after_l1;
      assert(*mid_w == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      assert(sparse_site_recorded(&f.cmd, mid_w));
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      tail_w = (uint32_t *)f.cs.current - 1;
      assert(*tail_w == barrier_record(0x1ffu));
      assert(sparse_site_recorded(&f.cmd, tail_w));
      p_atomic_set(&f.cmd.pack_gen, 7);
      f.dev.next_pack_gen = 10;

      p_atomic_set(&f.dev.va_alias_resources, 1);
      assert(hk_agx2_cdm_alias_active(&f.dev));
      struct vk_command_buffer *cmds[] = {&f.cmd.vk};
      hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
      assert(*mid_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
      assert(p_atomic_read(&f.cmd.sparse_patched) == 1);
      const uint64_t patched_gen = p_atomic_read(&f.cmd.pack_gen);
      assert(patched_gen == 11);

      /* Repeated submission must be a no-op (no pack_gen churn). */
      hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
      assert(p_atomic_read(&f.cmd.pack_gen) == patched_gen);
      fixture_fini(&f);

      /* 3. Contrasting negative control (0 -> 1 -> 0 oscillation): destroying
       *    transient VA-aliasing resources leaves sparse_used == 0 and lets
       *    new streams immediately return to fast 0x170 / 0x1ff barriers. */
      fixture_init(&f, chips[i].chip, chips[i].gen, 0);
      p_atomic_set(&f.dev.va_alias_resources, 1);
      assert(hk_agx2_cdm_alias_active(&f.dev));
      p_atomic_set(&f.dev.va_alias_resources, 0);
      assert(!hk_agx2_cdm_alias_active(&f.dev));
      assert(p_atomic_read(&f.dev.sparse_used) == 0);

      emit_launch(&f, &pure);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      emit_launch(&f, &pure);
      mid_w = (uint32_t *)after_l1;
      assert(*mid_w == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      assert(sparse_site_recorded(&f.cmd, mid_w));
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      tail_w = (uint32_t *)f.cs.current - 1;
      assert(*tail_w == barrier_record(0x1ffu));
      assert(sparse_site_recorded(&f.cmd, tail_w));
      fixture_fini(&f);

      /* 4. Repeated 0 -> 1 -> 0 oscillation stress across 32 cycles:
       *    record, patch, and emit in BOTH phases; aliased phases emit/patch
       *    0xfffff, non-aliased phases emit 0x170/0x1ff, sparse_used stays 0. */
      fixture_init(&f, chips[i].chip, chips[i].gen, 0);
      f.dev.may_alias_memory = true;
      for (unsigned cycle = 0; cycle < 32; ++cycle) {
         /* Phase 0: non-aliased emits 0x170 / 0x1ff with sparse_sites. */
         p_atomic_set(&f.dev.va_alias_resources, 0);
         p_atomic_set(&f.cmd.sparse_patched, 0);
         emit_launch(&f, &pure);
         after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
         emit_launch(&f, &pure);
         mid_w = (uint32_t *)after_l1;
         assert(*mid_w == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         tail_w = (uint32_t *)f.cs.current - 1;
         assert(*tail_w == barrier_record(0x1ffu));
         assert(f.cmd.sparse_sites.size > 0);

         /* Phase 1: alias becomes live -> pre-recorded sites patch to 0xfffff,
          * and a newly recorded stream emits 0xfffff directly with 0 sites. */
         p_atomic_set(&f.dev.va_alias_resources, 1);
         assert(hk_agx2_cdm_alias_active(&f.dev));
         struct vk_command_buffer *osc_cmds[] = {&f.cmd.vk};
         hk_submit_patch_sparse_sites(&f.dev, osc_cmds, 1);
         assert(*mid_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(p_atomic_read(&f.cmd.sparse_patched) == 1);

         f.cs.current = f.cs.start;
         f.cs.strong_flush_end = NULL;
         f.cs.stats.cmds = 0;
         f.cs.sparse_sites = 0;
         util_dynarray_clear(&f.cmd.sparse_sites);
         p_atomic_set(&f.cmd.sparse_patched, 0);

         emit_launch(&f, &pure);
         after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
         emit_launch(&f, &pure);
         mid_w = (uint32_t *)after_l1;
         assert(*mid_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         tail_w = (uint32_t *)f.cs.current - 1;
         assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(f.cmd.sparse_sites.size == 0);

         /* Back to Phase 0: sparse_used must still be 0. */
         p_atomic_set(&f.dev.va_alias_resources, 0);
         assert(!hk_agx2_cdm_alias_active(&f.dev));
         assert(p_atomic_read(&f.dev.sparse_used) == 0);
         f.cs.current = f.cs.start;
         f.cs.strong_flush_end = NULL;
         f.cs.stats.cmds = 0;
         f.cs.sparse_sites = 0;
         util_dynarray_clear(&f.cmd.sparse_sites);
      }
      fixture_fini(&f);

      /* 5. Reads-only WAR downgrade and deferred gfx/xfer visibility flushes
       *    must also emit 0xfffff when va_alias_resources != 0 and patch from
       *    0x170/0x1ff to 0xfffff on late alias creation. */
      {
         struct hk_image plain_img = {0};
         plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
         plain_img.vk.usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

         const VkImageMemoryBarrier2 srv_to_uav = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&plain_img),
         };
         const VkDependencyInfo srv_to_uav_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &srv_to_uav,
         };
         const VkMemoryBarrier2 cs_to_frag = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
         };
         const VkDependencyInfo cs_to_frag_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &cs_to_frag,
         };
         const VkMemoryBarrier2 xfer_to_frag = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         };
         const VkDependencyInfo xfer_to_frag_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &xfer_to_frag,
         };

         fixture_init(&f, chips[i].chip, chips[i].gen, 0);
         p_atomic_set(&f.dev.va_alias_resources, 1);
         emit_launch(&f, &img);
         after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &srv_to_uav_dep));
         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l1 ==
                barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &cs_to_frag_dep));
         assert(f.cs.pending_gfx_visibility_flush);
         hk_cdm_flush_deferred_gfx_vis(&f.cmd, &f.cs);
         tail_w = (uint32_t *)f.cs.current - 1;
         assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(f.cmd.sparse_sites.size == 0);
         fixture_fini(&f);

         /* Deferred xfer visibility flush with live va_alias_resources == 1
          * emits 0xfffff before the next non-upload dispatch. */
         fixture_init(&f, chips[i].chip, chips[i].gen, 0);
         p_atomic_set(&f.dev.va_alias_resources, 1);
         f.cmd.state.xfer_upload_recording = true;
         f.cmd.sync.xfer_depth = 1;
         emit_launch(&f, &pure);
         f.cmd.state.xfer_upload_recording = false;
         f.cmd.sync.xfer_depth = 0;
         after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &xfer_to_frag_dep));
         assert(f.cs.pending_xfer_visibility_flush);
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 ==
                barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(f.cmd.sparse_sites.size == 0);
         fixture_fini(&f);

         /* Late alias creation upgrades pre-recorded reads-only 0x170,
          * deferred gfx-vis 0x1ff, and deferred xfer-vis 0x1ff to 0xfffff. */
         fixture_init(&f, chips[i].chip, chips[i].gen, 0);
         emit_launch(&f, &img);
         after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &srv_to_uav_dep));
         emit_launch(&f, &img);
         mid_w = (uint32_t *)after_l1;
         assert(*mid_w == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(sparse_site_recorded(&f.cmd, mid_w));
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &cs_to_frag_dep));
         hk_cdm_flush_deferred_gfx_vis(&f.cmd, &f.cs);
         tail_w = (uint32_t *)f.cs.current - 1;
         assert(*tail_w == barrier_record(0x1ffu));
         assert(sparse_site_recorded(&f.cmd, tail_w));

         f.cmd.state.xfer_upload_recording = true;
         f.cmd.sync.xfer_depth = 1;
         emit_launch(&f, &pure);
         f.cmd.state.xfer_upload_recording = false;
         f.cmd.sync.xfer_depth = 0;
         void *after_u = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &xfer_to_frag_dep));
         assert(f.cs.pending_xfer_visibility_flush);
         emit_launch(&f, &pure);
         uint32_t *xfer_w = (uint32_t *)after_u;
         assert(*xfer_w == barrier_record(0x1ffu));
         assert(sparse_site_recorded(&f.cmd, xfer_w));

         p_atomic_set(&f.dev.va_alias_resources, 1);
         struct vk_command_buffer *late_cmds[] = {&f.cmd.vk};
         hk_submit_patch_sparse_sites(&f.dev, late_cmds, 1);
         assert(*mid_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(*xfer_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         fixture_fini(&f);
      }
   }
}

static void
test_agx3_buffer_only_with_images_and_all_gfx_weak(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 agfx = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   const VkPipelineStageFlags2 color =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkPipelineStageFlags2 depth =
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 cond =
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 mr = VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 cw = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 dw = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 xw = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const VkAccessFlags2 xr = VK_ACCESS_2_TRANSFER_READ_BIT;
   const VkAccessFlags2 ind = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
   const VkAccessFlags2 cond_r = VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;

   struct hk_buffer buf = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_BUFFER},
         .device_address = 0x10000000ull,
         .size = 0x10000ull,
      },
   };
   struct hk_image opt_img = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_IMAGE},
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      },
      .plane_count = 1,
      .planes = {{.addr = 0x20000000ull}},
   };

   const VkBufferMemoryBarrier2 bmb_batched = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = sw,
      .dstStageMask = comp | agfx | copy | cond,
      .dstAccessMask = sr | mr | xr | ind | cond_r,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = hk_buffer_to_handle(&buf),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   const VkImageMemoryBarrier2 non_cdm_imgs[3] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = color,
         .srcAccessMask = cw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&opt_img),
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = depth,
         .srcAccessMask = dw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&opt_img),
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = copy,
         .srcAccessMask = xw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&opt_img),
      },
   };
   const VkDependencyInfo batched_buf_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bmb_batched,
      .imageMemoryBarrierCount = ARRAY_SIZE(non_cdm_imgs),
      .pImageMemoryBarriers = non_cdm_imgs,
   };

   const VkBufferMemoryBarrier2 bmb_all_gfx = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = sw,
      .dstStageMask = agfx,
      .dstAccessMask = sr | ind,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = hk_buffer_to_handle(&buf),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo all_gfx_buf_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bmb_all_gfx,
   };

   const VkBufferMemoryBarrier2 bmb_copy = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = sw,
      .dstStageMask = copy,
      .dstAccessMask = xr,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = hk_buffer_to_handle(&buf),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo copy_buf_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bmb_copy,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;

      /* 1. Image-writing stream + buffer barrier batched with RTV/DSV/closed-
       *    COPY image layout transitions takes buffer_only_with_images:
       *    0 flushes, !pending_image_write_flush, arms indirect/memory_read
       *    and late linear-alias patching. */
      struct fixture f;
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
      f.cmd.linear_img_deferred_ro_tex = false;
      const uint32_t *bar_tail = (uint32_t *)f.cs.current - 1;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_buf_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cs.pending_indirect_arg_flush);
      assert(f.cs.pending_memory_read_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      hk_cmd_buffer_patch_alias_sites(&f.cmd);
      assert(*bar_tail == f.dev.host_alias.flush_word);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      alias_copy_fixture_fini(&f);

      /* 2. Image-writing stream + buffer-only COMPUTE->ALL_GRAPHICS stays weak
       *    (weak_buf_extra_dst |= HK_SYNC_GFX_INDIRECT) and flushes at close. */
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &all_gfx_buf_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cs.pending_indirect_arg_flush);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      /* 3. Image-writing stream + buffer-only COMPUTE->COPY stays weak
       *    (weak_buf_extra_dst |= HK_SYNC_XFER) with !pending_image_write_flush. */
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &copy_buf_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      assert(!f.cs.pending_image_write_flush);
      alias_copy_fixture_fini(&f);
   }

   /* Negative controls on G17P and G17D. */
   struct fixture f;

   /* (a) Batched compute-write image barrier takes defer_optimal_image_writes
    *     (sets pending_image_write_flush), NOT buffer_only_with_images. */
   VkImageMemoryBarrier2 cs_img = non_cdm_imgs[0];
   cs_img.srcStageMask = comp;
   cs_img.srcAccessMask = sw;
   cs_img.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   cs_img.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   VkDependencyInfo cs_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bmb_batched,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &cs_img,
   };
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 17, 1, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &cs_img_dep);
   assert(f.cs.pending_image_write_flush || f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* (b) UNDEFINED layout transition fails closed and flushes. */
   VkImageMemoryBarrier2 undef_img = non_cdm_imgs[0];
   undef_img.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bmb_batched,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_img,
   };
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 17, 1, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &undef_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* (c) Split visibility (srcAccess==0, dstAccess!=0) does not take
    *     buffer_only_with_images (flushes or sets pending_image_write_flush). */
   VkImageMemoryBarrier2 split_vis = non_cdm_imgs[0];
   split_vis.srcAccessMask = 0;
   split_vis.dstAccessMask = sr;
   VkDependencyInfo split_vis_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &bmb_batched,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &split_vis,
   };
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 17, 1, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &split_vis_dep);
   assert(f.cs.stats.flushes == 1 || f.cs.pending_image_write_flush);
   alias_copy_fixture_fini(&f);

   /* (d) Active xfer write in stream + COPY/TRANSFER_WRITE image barrier flushes. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 17, 1, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   f.cs.has_unflushed_xfer_write = true;
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_buf_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* (e) Live linear image alias flushes immediately. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 17, 1, 0);
   p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_buf_dep);
   assert(f.cs.stats.flushes == 1);
   p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
   alias_copy_fixture_fini(&f);

   /* (f) Global VkMemoryBarrier2 COMPUTE->ALL_GRAPHICS flushes immediately. */
   const VkMemoryBarrier2 mb_all_gfx = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = sw,
      .dstStageMask = agfx,
      .dstAccessMask = sr | ind,
   };
   const VkDependencyInfo all_gfx_mem_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_all_gfx,
   };
   alias_copy_fixture_init(&f, AGX_CHIP_G17P, 17, 1, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &all_gfx_mem_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);

   /* (g) G17D (dual-die) flushes immediately. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17D, 17, 8, 0);
   hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
   emit_native_launch(&f);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &batched_buf_dep);
   assert(f.cs.stats.flushes == 1);
   alias_copy_fixture_fini(&f);
}

/* Scoped lazy RO-shadow isolation:
 * - Merging a CDM stream whose successor sets reads_ro_shadow emits a
 *   memory-scoped flush between them on G17S when the producer wrote a
 *   potential RO-shadow buffer (may_write_ro_shadow_buf) or sparse transfer
 *   dest (has_unflushed_sparse_xfer_dst), skips it when the producer did
 *   neither, and refuses the merge on G18G.
 * - hk_cdm_note_alias_site_flags(HK_ALIAS_SITE_RO_SHADOW) tags selective sites
 *   that hk_submit_patch_ro_shadow_sites() upgrades without touching ordinary
 *   mid-stream compute barrier sites.
 * - hk_render_stores_barrier() tracks ro_shadow_writable_live and
 *   opt_img_alias_live independently and scopes by HK_RENDER_STORES_BUF / IMG. */
static void
test_ro_shadow_merge_and_selective_sites(void)
{
   struct fixture f;
   uint8_t buf_a[0x1000], buf_b[0x1000];

   /* 1a. G17S merge: unrelated producer (!may_write_ro_shadow_buf &&
    *     !has_unflushed_sparse_xfer_dst) before reads_ro_shadow merges WITHOUT
    *     forcing FLUSH_MEMORY when alias_live == 0 and dep_on_last == false. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
   list_inithead(&f.cmd.control_streams);
   struct hk_cs *s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   struct hk_cs *s2 = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   const uint32_t mem_word = memory_flush_record(&f);
   s1->strong_flush_end = s1->current;
   s1->memory_flush_end = NULL;
   s2->reads_ro_shadow = true;
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 1);
   struct hk_cs *merged =
      list_first_entry(&f.cmd.control_streams, struct hk_cs, node);
   assert(merged->reads_ro_shadow);
   assert(agx3_cmdstream_load_le32((uint8_t *)merged->start + 64 -
                                   AGX3_CDM_BARRIER_SIZE) != mem_word);
   destroy_all_control_streams(&f.cmd);
   alias_copy_fixture_fini(&f);

   /* 1b. G17S merge: producer with may_write_ro_shadow_buf == true before
    *     cs->reads_ro_shadow forces memory-scoped flush between last and cs
    *     even when alias_live == 0 and dep_on_last == false. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
   list_inithead(&f.cmd.control_streams);
   s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   s2 = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   s1->strong_flush_end = s1->current;
   s1->memory_flush_end = NULL;
   s1->may_write_ro_shadow_buf = true;
   s2->reads_ro_shadow = true;
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 1);
   merged = list_first_entry(&f.cmd.control_streams, struct hk_cs, node);
   assert(merged->reads_ro_shadow);
   assert(!merged->may_write_ro_shadow_buf);
   assert(agx3_cmdstream_load_le32((uint8_t *)merged->start + 64 -
                                   AGX3_CDM_BARRIER_SIZE) == mem_word);
   destroy_all_control_streams(&f.cmd);
   alias_copy_fixture_fini(&f);

   /* 1c. G17S merge: producer with has_unflushed_sparse_xfer_dst == true
    *     before cs->reads_ro_shadow also forces memory-scoped flush. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
   list_inithead(&f.cmd.control_streams);
   s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   s2 = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   s1->strong_flush_end = s1->current;
   s1->memory_flush_end = NULL;
   s1->has_unflushed_sparse_xfer_dst = true;
   s2->reads_ro_shadow = true;
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 1);
   merged = list_first_entry(&f.cmd.control_streams, struct hk_cs, node);
   assert(merged->reads_ro_shadow);
   assert(!merged->has_unflushed_sparse_xfer_dst);
   assert(agx3_cmdstream_load_le32((uint8_t *)merged->start + 64 -
                                   AGX3_CDM_BARRIER_SIZE) == mem_word);
   destroy_all_control_streams(&f.cmd);
   alias_copy_fixture_fini(&f);

   /* 2. G18G merge: cs->reads_ro_shadow blocks inline merge so the producer
    *    stream closes separately with its own stream-end flush. */
   alias_copy_fixture_init(&f, AGX_CHIP_G18G, 18, 2, 0);
   list_inithead(&f.cmd.control_streams);
   alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   struct hk_cs *g18_s2 = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   g18_s2->reads_ro_shadow = true;
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   alias_copy_fixture_fini(&f);

   /* 3. Selective patching via hk_cdm_note_alias_site_flags() and
    *    hk_submit_patch_ro_shadow_sites(): only HK_ALIAS_SITE_RO_SHADOW sites
    *    are upgraded when ro_shadow_writable_live > 0; ordinary mid-stream
    *    sites stay weak until alias_live > 0. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
   emit_native_launch(&f);
   uint32_t *mid_word = (uint32_t *)f.cs.current - 1;
   hk_cdm_note_alias_site(&f.cmd, &f.cs);
   emit_native_launch(&f);
   uint32_t *ro_word = (uint32_t *)f.cs.current - 1;
   hk_cdm_note_alias_site_flags(&f.cmd, &f.cs, HK_ALIAS_SITE_RO_SHADOW);
   assert(f.cmd.has_ro_shadow_sites);
   assert(f.cs.alias_sites == 2);
   /* Re-tagging the top word with HK_ALIAS_SITE_RO_SHADOW deduplicates. */
   hk_cdm_note_alias_site_flags(&f.cmd, &f.cs, HK_ALIAS_SITE_RO_SHADOW);
   assert(f.cs.alias_sites == 2);

   struct vk_command_buffer *cmds[] = {&f.cmd.vk};
   hk_submit_patch_ro_shadow_sites(&f.dev, cmds, 1);
   assert(*ro_word == f.dev.host_alias.flush_word);
   assert(*mid_word == WEAK_RECORD);
   assert(p_atomic_read(&f.cmd.ro_shadow_patched) == 1);
   assert(p_atomic_read(&f.cmd.alias_patched) == 0);

   /* Later device-wide alias escalation still upgrades the mid-stream site. */
   hk_submit_patch_alias_sites(&f.dev, cmds, 1);
   assert(*mid_word == f.dev.host_alias.flush_word);
   assert(p_atomic_read(&f.cmd.alias_patched) == 1);

   /* 4. hk_render_stores_barrier() tracks ro_shadow_writable_live and
    *    opt_img_alias_live by write class, ignores sparse_ro_img_alias_live
    *    and transfer-only ro_shadow_live, and fails closed when no class
    *    bits are set. */
   const VkMemoryBarrier2 rs_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   const VkDependencyInfo rs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &rs_bar,
   };
   f.cmd.sync.in_pass = true;
   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING;
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores == HK_RENDER_STORES_PENDING);

   /* Transfer-only ro_shadow_live and sparse_ro_img_alias_live alone do NOT
    * trigger render-store aliasing flushes. */
   p_atomic_set(&f.dev.ro_shadow_live, 1);
   p_atomic_set(&f.dev.sparse_ro_img_alias_live, 1);
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores == HK_RENDER_STORES_PENDING);
   p_atomic_set(&f.dev.ro_shadow_live, 0);
   p_atomic_set(&f.dev.sparse_ro_img_alias_live, 0);

   /* Untagged HK_RENDER_STORES_PENDING fails closed on ro_shadow_writable_live. */
   p_atomic_set(&f.dev.ro_shadow_writable_live, 1);
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores ==
          (HK_RENDER_STORES_PENDING | HK_RENDER_STORES_AVAILABLE));

   /* Image-only render stores do NOT flush for ro_shadow_writable_live. */
   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING | HK_RENDER_STORES_IMG;
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores ==
          (HK_RENDER_STORES_PENDING | HK_RENDER_STORES_IMG));

   /* Buffer render stores DO flush for ro_shadow_writable_live. */
   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING | HK_RENDER_STORES_BUF;
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores ==
          (HK_RENDER_STORES_PENDING | HK_RENDER_STORES_BUF |
           HK_RENDER_STORES_AVAILABLE));

   /* Buffer-only render stores do NOT flush for opt_img_alias_live, while
    * image render stores DO. */
   p_atomic_set(&f.dev.ro_shadow_writable_live, 0);
   p_atomic_set(&f.dev.opt_img_alias_live, 1);
   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING | HK_RENDER_STORES_BUF;
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores ==
          (HK_RENDER_STORES_PENDING | HK_RENDER_STORES_BUF));

   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING | HK_RENDER_STORES_IMG;
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores ==
          (HK_RENDER_STORES_PENDING | HK_RENDER_STORES_IMG |
           HK_RENDER_STORES_AVAILABLE));

   p_atomic_set(&f.dev.opt_img_alias_live, 0);
   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING;
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores == HK_RENDER_STORES_PENDING);
   alias_copy_fixture_fini(&f);
}

/* Transfer writes targeting read-only sampled sparse images
 * (hk_image_is_sparse_ro_only()) must emit a memory-scoped visibility flush
 * even when dev->alias_live == 0 so aliased tiles read the freshly written
 * bytes, while leaving ordinary non-sparse transfers and #4772 deferrals
 * unaffected. */
static void
test_sparse_ro_xfer_write_memory_flush(void)
{
   struct fixture f;

   /* 1. M5/G17S with alias_live == 0 and sparse_ro_img_alias_live == 1:
    *    hk_cmd_finish_sparse_ro_xfer_write() upgrades the open CDM transfer
    *    stream to FLUSH_MEMORY (0x6000157c) and restores sparse_ro_xfer_write. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
   p_atomic_set(&f.dev.sparse_ro_img_alias_live, 1);
   assert(p_atomic_read(&f.dev.ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&f.dev.alias_live) == 0);
   assert(!hk_cdm_alias_scope(&f.dev));

   f.cmd.state.sparse_ro_xfer_write = true;
   emit_native_launch(&f);
   const uint32_t mem_word = memory_flush_record(&f);
   assert(f.cs.memory_flush_end != f.cs.current);

   hk_cmd_finish_sparse_ro_xfer_write(&f.cmd, false);
   assert(!f.cmd.state.sparse_ro_xfer_write);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(agx3_cmdstream_load_le32((uint8_t *)f.cs.current -
                                   AGX3_CDM_BARRIER_SIZE) == mem_word);

   /* Nested restore preserves prev_state == true. */
   f.cmd.state.sparse_ro_xfer_write = true;
   emit_native_launch(&f);
   hk_cmd_finish_sparse_ro_xfer_write(&f.cmd, true);
   assert(f.cmd.state.sparse_ro_xfer_write);
   assert(f.cs.memory_flush_end == f.cs.current);

   /* Mid-transfer CDM stream close (hk_cdm_end_stream_flush) while
    * sparse_ro_xfer_write is active must also emit FLUSH_MEMORY even when
    * alias_live == 0 so earlier rotated streams are not left device-scoped. */
   emit_native_launch(&f);
   assert(f.cs.memory_flush_end != f.cs.current);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(agx3_cmdstream_load_le32((uint8_t *)f.cs.current -
                                   AGX3_CDM_BARRIER_SIZE) == mem_word);
   f.cmd.state.sparse_ro_xfer_write = false;
   alias_copy_fixture_fini(&f);

   /* 1b. G18G open stream whose transfer dispatch already emitted FLUSH_MEMORY
    *     inline with overlap_precomp_end / app_dispatch_end armed: finishing
    *     the sparse RO transfer write must clear both elision markers so a
    *     following overlapping launch cannot rewind and strip FLUSH_MEMORY. */
   alias_copy_fixture_init(&f, AGX_CHIP_G18G, 18, 4, 0);
   p_atomic_set(&f.dev.sparse_ro_img_alias_live, 1);
   assert(p_atomic_read(&f.dev.ro_shadow_writable_live) == 0);
   assert(p_atomic_read(&f.dev.alias_live) == 0);
   f.cmd.state.sparse_ro_xfer_write = true;
   emit_native_launch(&f);
   hk_cdm_visibility_flush(&f.dev, &f.cs, true);
   assert(f.cs.memory_flush_end == f.cs.current);
   f.cs.overlap_precomp_end = f.cs.current;
   f.cs.app_dispatch_end = f.cs.current;
   hk_cmd_finish_sparse_ro_xfer_write(&f.cmd, false);
   assert(!f.cmd.state.sparse_ro_xfer_write);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(f.cs.overlap_precomp_end == NULL);
   assert(f.cs.app_dispatch_end == NULL);
   alias_copy_fixture_fini(&f);

   /* 2. G16G (agx_chip_cdm_flush_reaches_render_stores == true):
    *    (a) CDM transfer upgrades the open stream to wide-visibility
    *        0x600215fe even with alias_live == 0.
    *    (b) VDM meta transfer (last stream == HK_CS_VDM) triggers
    *        hk_flush_render_stores(). */
   alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 4, 0);
   assert(agx_chip_cdm_flush_reaches_render_stores(f.dev.dev.chip));
   emit_native_launch(&f);
   f.cmd.state.sparse_ro_xfer_write = true;
   hk_cmd_finish_sparse_ro_xfer_write(&f.cmd, false);
   assert(!f.cmd.state.sparse_ro_xfer_write);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(agx3_cmdstream_load_le32((uint8_t *)f.cs.current -
                                   AGX3_CDM_BARRIER_SIZE) ==
          memory_flush_record(&f));

   /* Append a trailing VDM stream with pending render_stores; keep f.cs open
    * as the CDM target so hk_flush_render_stores() flushes in place without
    * needing kernel BO allocation. */
   struct hk_cs vdm = {
      .cmd = &f.cmd,
      .type = HK_CS_VDM,
      .stats = {.cmds = 1},
   };
   list_addtail(&vdm.node, &f.cmd.control_streams);
   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING;
   f.cmd.pass_merge.valid = true;
   f.cmd.state.sparse_ro_xfer_write = true;
   hk_cmd_finish_sparse_ro_xfer_write(&f.cmd, false);
   assert(!f.cmd.state.sparse_ro_xfer_write);
   assert(f.cmd.state.render_stores == 0);
   assert(!f.cmd.pass_merge.valid);
   assert(f.cmd.render_pack.tail_why &&
          strcmp(f.cmd.render_pack.tail_why, "render store flush") == 0);
   list_del(&vdm.node);
   alias_copy_fixture_fini(&f);
}

/* Interleaved optimal-image compute + pure-buffer coherent global-store
 * transfers stay deferred on single-die AGX3 (G15S/G16G/G17P/G17S) while
 * failing closed on every image/texel/alias/meta/dual-die/stream-close hazard;
 * BY_REGION_BIT keeps tiled_upload_pending open; and hk_cdm_ensure_flush_space
 * preserves in-place upgrades at chunk boundaries across AGX3/G18G and AGX2. */
static void
test_agx3_optimal_image_interleaved_buffer_xfer_and_flush_space(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 xfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkPipelineStageFlags2 att =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 ssr = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   const VkAccessFlags2 xr = VK_ACCESS_2_TRANSFER_READ_BIT;
   const VkAccessFlags2 xw = VK_ACCESS_2_TRANSFER_WRITE_BIT;

   struct hk_shader pure_ssbo_shader = {0};
   pure_ssbo_shader.info.stage = MESA_SHADER_COMPUTE;

   struct hk_shader ro_tex_shader = {0};
   ro_tex_shader.info.stage = MESA_SHADER_COMPUTE;
   ro_tex_shader.info.reads_images = true;

   struct hk_image opt_img = {0};
   opt_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   opt_img.vk.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;

   /* A. Happy path across G15S, G16G, G17P, G17S:
    *    optimal-image CS -> COMPUTE->COPY (BY_REGION + GENERAL->SRV) ->
    *    pure-buffer meta copy -> TRANSFER->COMPUTE (BY_REGION + ATT->SRV) ->
    *    pure-SSBO CS -> COMPUTE->COMPUTE -> late alias patch -> image-read CS. */
   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      const enum agx_chip chip = alias_copy_chips[c].chip;
      const unsigned gen = alias_copy_chips[c].gen;
      const unsigned clusters = alias_copy_chips[c].clusters;
      struct fixture f;
      alias_copy_fixture_init(&f, chip, gen, clusters, 0);
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* 1. Optimal-only image writer. */
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
      uint32_t *w1 = (uint32_t *)f.cs.current - 1;

      /* 2. COMPUTE -> COPY barrier batched with GENERAL -> SRV & BY_REGION. */
      const VkMemoryBarrier2 c2x_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sw,
         .dstStageMask = copy,
         .dstAccessMask = xr,
      };
      const VkImageMemoryBarrier2 c2x_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sw,
         .dstStageMask = comp,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&opt_img),
      };
      const VkDependencyInfo c2x_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &c2x_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &c2x_ib,
      };
      hk_CmdPipelineBarrier2(cb, &c2x_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);

      /* 3. Pure-buffer global-store meta copy (in_meta + xfer_depth=1 +
       *    img_bloom_known + img_bloom==0) preserves deferred image flush. */
      f.cmd.in_meta = true;
      f.cmd.state.xfer_global_store_recording = true;
      hk_sync_xfer_begin_dst_bloom(&f.cmd, 0x10000, 0x20000, false, 0);
      assert(!hk_agx3_shader_accesses_images_for_cdm(&f.cmd, &pure_ssbo_shader,
                                                    NULL));
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_ssbo_shader,
                                                      NULL));
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, true);
      emit_native_launch(&f);
      hk_sync_xfer_end(&f.cmd);
      f.cmd.state.xfer_global_store_recording = false;
      f.cmd.in_meta = false;
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.has_unflushed_xfer_write);
      assert(!f.cs.has_unflushed_xfer_image_write);
      assert(f.cs.pending_image_write_flush);
      uint32_t *w2 = (uint32_t *)f.cs.current - 1;

      /* 4. Coherent transfer barrier (TRANSFER -> COMPUTE) batched with
       *    COLOR_ATTACHMENT_OPTIMAL -> SRV & BY_REGION stays deferred. */
      const VkMemoryBarrier2 x2c_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = xfer,
         .srcAccessMask = xw,
         .dstStageMask = comp,
         .dstAccessMask = ssr,
      };
      const VkImageMemoryBarrier2 x2c_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = att,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = comp,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&opt_img),
      };
      const VkDependencyInfo x2c_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &x2c_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &x2c_ib,
      };
      f.cmd.linear_img_deferred_ro_tex = false;
      hk_CmdPipelineBarrier2(cb, &x2c_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(f.cs.pending_image_write_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);

      /* 5. Pure-SSBO compute dispatch skips BOTH pending flushes. */
      assert(hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs,
                                                  &pure_ssbo_shader, NULL));
      assert(!hk_agx3_shader_accesses_images_for_cdm(&f.cmd, &pure_ssbo_shader,
                                                    NULL));
      f.cmd.linear_img_deferred_ro_tex = false;
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, false);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_image_write_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);

      /* 6. Follow-on COMPUTE -> COMPUTE barrier skips xfer_blocks_weak. */
      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_image_write_flush);

      /* 7. Image-reading compute dispatch flushes EVERYTHING in one barrier. */
      assert(hk_agx3_shader_accesses_images_for_cdm(&f.cmd, &ro_tex_shader,
                                                    NULL));
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, true, false, false, false);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.pending_xfer_requires_global_store);
      assert(!f.cs.has_unflushed_xfer_write);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(!f.cmd.state.cs.cdm_stream_optimal_images_only);

      /* Late linear-image alias creation patches the recorded weak sites. */
      hk_cmd_buffer_patch_alias_sites(&f.cmd);
      assert(*w1 == f.dev.host_alias.flush_word);
      assert(*w2 == f.dev.host_alias.flush_word);
      alias_copy_fixture_fini(&f);
   }

   /* B. Every hazard boundary MUST fail closed with a strong flush. */
   /* B1. Non-transfer meta (xfer_depth==0), image-targeting meta (img_bloom!=0),
    *     and unknown img_bloom (!img_bloom_known) all flush pending_image_write. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      record_memory_barrier(&f, comp, sw, copy, xr);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_image_write_flush);

      f.cmd.in_meta = true;
      f.cmd.state.xfer_global_store_recording = true;
      if (mode == 1) {
         hk_sync_xfer_begin_dst_bloom(&f.cmd, 0x10000, 0x20000, false, 1);
      } else if (mode == 2) {
         f.cmd.sync.xfer_depth = 1;
         f.cmd.sync.xfer_dst.img_bloom_known = false;
      }
      assert(hk_agx3_shader_accesses_images_for_cdm(&f.cmd, &pure_ssbo_shader,
                                                   NULL));
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, false);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_image_write_flush);
      if (mode == 1)
         hk_sync_xfer_end(&f.cmd);
      else if (mode == 2)
         f.cmd.sync.xfer_depth = 0;
      f.cmd.state.xfer_global_store_recording = false;
      f.cmd.in_meta = false;
      alias_copy_fixture_fini(&f);
   }

   /* B2. Pure-global precomp (LIBAGX_COPY_UINT) flushes when xfer_targets_image
    *     is true (e.g. sparse/raw-addr buffer or image transfer). */
   {
      const uint64_t dummy_args[4] = {0x40000000ull, 0x40001000ull, 32, 0};
      struct precomp_barrier_fixture pf;
      precomp_barrier_fixture_init(&pf, AGX_CHIP_G17S, 17, 0);
      pf.base.dev.bg_eot.precomp[LIBAGX_COPY_UINT] = &pf.prog;
      seed_weak_pending_ssbo(&pf.base);
      pf.base.cs.pending_image_write_flush = true;
      pf.base.cmd.state.cs.cdm_stream_has_images = true;
      pf.base.cmd.state.cs.cdm_stream_optimal_images_only = true;
      hk_sync_xfer_begin_dst_bloom(&pf.base.cmd, 0x10000, 0x20000, true,
                                   UINT64_MAX);
      hk_dispatch_precomp_m5(&pf.base.cmd, agx_1d(1), AGX_BARRIER_NONE,
                             LIBAGX_COPY_UINT, dummy_args, sizeof(dummy_args));
      hk_sync_xfer_end(&pf.base.cmd);
      assert(pf.base.cs.stats.flushes == 1);
      assert(!pf.base.cs.pending_image_write_flush);
      precomp_barrier_fixture_fini(&pf);
   }

   /* B3. Image-write transfer (has_unflushed_xfer_image_write), tiled upload
    *     (has_unflushed_tiled_upload), live linear-image alias, and VA alias
    *     all force strong flush on TRANSFER -> COMPUTE in an optimal-image stream. */
   for (unsigned hazard = 0; hazard < 4; ++hazard) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, hazard == 3 ? 1 : 0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      f.cs.has_unflushed_xfer_write = true;
      if (hazard == 0)
         f.cs.has_unflushed_xfer_image_write = true;
      else if (hazard == 1)
         f.cs.has_unflushed_tiled_upload = true;
      else if (hazard == 2)
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);

      const VkMemoryBarrier2 x2c_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = xfer,
         .srcAccessMask = xw,
         .dstStageMask = comp,
         .dstAccessMask = ssr,
      };
      const VkDependencyInfo x2c_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &x2c_mb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &x2c_dep);
      /* Transfer-image/tiled hazards defer only to non-compute or flush before
       * pure-SSBO dispatch; either way pure-SSBO dispatch MUST flush. */
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, false);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);
   }

   /* B4. Coherent-xfer barrier with TRANSFER_DST_OPTIMAL, UNDEFINED, or
    *     COPY/TRANSFER_WRITE image barrier is rejected by the coherent-xfer
    *     path in an optimal-image stream (flushing immediately, or for pure
    *     COPY->COMPUTE deferrable_xfer_visibility, refusing
    *     pending_xfer_requires_global_store and flushing on the next pure-SSBO
    *     compute launch). */
   for (unsigned bad = 0; bad < 4; ++bad) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G17P, 16, 2, 0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      f.cs.has_unflushed_xfer_write = true;

      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = xfer,
         .srcAccessMask = xw,
         .dstStageMask = comp,
         .dstAccessMask = ssr,
      };
      VkImageMemoryBarrier2 ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = bad == 3 ? copy : (bad == 2 ? (copy | comp) : comp),
         .srcAccessMask = bad == 3 ? xw : (bad == 2 ? (xw | sw) : sw),
         .dstStageMask = comp,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = bad == 0 ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                    : bad == 1 ? VK_IMAGE_LAYOUT_UNDEFINED
                               : VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&opt_img),
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
      if (bad == 3) {
         assert(!f.cs.pending_xfer_requires_global_store);
         assert(f.cs.pending_xfer_visibility_flush);
         hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false,
                                       false);
         assert(f.cs.stats.flushes == 1);
      } else {
         assert(f.cs.stats.flushes == 1);
      }
      alias_copy_fixture_fini(&f);
   }

   /* B5. MEMORY_READ + descriptor-buffer / RT SBT launch flushes, and stream
    *     close flushes deferred pending_image_write_flush + pending_xfer. */
   for (unsigned consumer = 0; consumer < 3; ++consumer) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
      hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, true, false, false);
      emit_native_launch(&f);
      f.cs.has_unflushed_xfer_write = true;

      const VkMemoryBarrier2 mr_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = xfer,
         .srcAccessMask = xw,
         .dstStageMask = comp,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
      };
      const VkDependencyInfo mr_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mr_mb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &mr_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_memory_read_flush);
      assert(f.cs.pending_image_write_flush);

      if (consumer == 0) {
         f.cmd.state.cs.descriptors.buffer_active = 1;
         hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, false);
      } else if (consumer == 1) {
         f.cmd.state.cs.descriptors.root.cs.trace_rays_addr = 0x10000;
         hk_agx3_prepare_cdm_launch_ex(&f.cmd, &f.cs, false, false, false, false);
      } else {
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      }
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.pending_memory_read_flush);
      alias_copy_fixture_fini(&f);
   }

   /* C. VK_DEPENDENCY_BY_REGION_BIT keeps tiled_upload_pending open across
    *    G17P, G17S, and G18G while VIEW_LOCAL_BIT drains it. */
   {
      const struct {
         enum agx_chip chip;
         unsigned gen;
      } tu_chips[] = {
         {AGX_CHIP_G17P, 16},
         {AGX_CHIP_G17S, 17},
         {AGX_CHIP_G18G, 18},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(tu_chips); ++i) {
         struct fixture f;
         fixture_init(&f, tu_chips[i].chip, tu_chips[i].gen, 0);
         f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
         f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
         list_inithead(&f.cmd.control_streams);
         list_addtail(&f.cs.node, &f.cmd.control_streams);
         f.cs.current = f.stream + 64;
         f.cs.stats.cmds = 1;
         f.cs.strong_flush_end = f.cs.current;

         f.cmd.tiled_upload_pending.count = 1;
         f.cmd.tiled_upload_pending.groups = 4;
         f.cmd.tiled_upload_pending.block_B = 16;
         f.cmd.tiled_upload_pending.single_address_ok = true;

         const VkImageMemoryBarrier2 undef_ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            .srcAccessMask = 0,
            .dstStageMask = copy,
            .dstAccessMask = xw,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&opt_img),
         };
         VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &undef_ib,
         };
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
         assert(f.cmd.tiled_upload_pending.count == 1);

         dep.dependencyFlags = VK_DEPENDENCY_VIEW_LOCAL_BIT;
         assert(!hk_tiled_upload_pending_barrier_keeps(&f.cmd, &dep));
         dep.dependencyFlags = VK_DEPENDENCY_DEVICE_GROUP_BIT;
         assert(!hk_tiled_upload_pending_barrier_keeps(&f.cmd, &dep));
         f.cmd.tiled_upload_pending.count = 0;
      }
   }

   /* D. hk_cdm_ensure_flush_space() skips chunk rollover when upgrading or
    *    eliding a trailing barrier in place at the exact chunk boundary across
    *    G15S, G16G, G17P, G17S, G18G, and AGX2. */
   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      struct fixture f;
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      emit_native_launch(&f);
      /* Position cs.end only 4 bytes past cs.current (far below the 0x800
       * rollover slack of hk_ensure_cs_has_space). */
      f.cs.end = (uint32_t *)((uint8_t *)f.cs.current + AGX3_CDM_BARRIER_SIZE);
      void *before = f.cs.current;
      uint32_t *word =
         (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
      assert(*word == WEAK_RECORD);

      hk_cdm_ensure_flush_space(&f.cmd, &f.cs);
      assert(!f.cs.stream_linked);
      assert(f.cs.current == before);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(!f.cs.stream_linked);
      assert(f.cs.current == before);
      assert(f.cs.strong_flush_end == before);
      assert(*word != WEAK_RECORD);
      alias_copy_fixture_fini(&f);
   }

   /* D2. G18G memory-scope upgrade in hk_g18_prepare_cdm_launch() at chunk
    *     boundary upgrades 0x60001560 -> 0x6000157c in place without rollover. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G18G, 18, 0);
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      p_atomic_set(&f.dev.alias_live, 1);
      f.cs.current = f.stream + 64;
      f.cs.end = (uint32_t *)((uint8_t *)f.cs.current + AGX3_CDM_BARRIER_SIZE);
      f.cs.stats.cmds = 1;
      f.cs.strong_flush_end = f.cs.current;
      f.cs.memory_flush_end = NULL;
      f.cs.pending_att_flush = true;
      uint32_t *word =
         (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
      *word = 0x60001560u;
      void *before = f.cs.current;

      hk_g18_prepare_cdm_launch(&f.cmd, &f.cs);
      assert(!f.cs.stream_linked);
      assert(f.cs.current == before);
      assert(f.cs.strong_flush_end == before);
      assert(f.cs.memory_flush_end == before);
      assert(!f.cs.pending_att_flush);
      assert(*word == 0x6000157cu);
   }

   /* D3. AGX2 hk_cdm_flush_deferred_att() emits barrier without recording an
    *     alias site, and both emit and fast-path strong flush clear all pending
    *     flags without chunk rollover at strong_flush_end. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      f.dev.host_alias.dynamic = true;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.cs.current = f.stream + 64;
      f.cs.stats.cmds = 1;
      f.cs.pending_att_flush = true;
      f.cs.pending_image_write_flush = true;
      f.cs.pending_indirect_arg_flush = true;
      f.cs.pending_memory_read_flush = true;
      f.cs.unflushed_cut = true;
      f.cs.unflushed_avail = true;

      hk_cdm_flush_deferred_att(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.alias_sites == 0);
      assert(!f.cs.pending_att_flush);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_indirect_arg_flush);
      assert(!f.cs.pending_memory_read_flush);
      assert(!f.cs.unflushed_cut);
      assert(!f.cs.unflushed_avail);

      /* Fast-path at strong_flush_end at chunk boundary clears pending flags
       * without rolling over or emitting a duplicate barrier. */
      f.cs.end = (uint32_t *)((uint8_t *)f.cs.current + AGX_CDM_BARRIER_LENGTH);
      void *before = f.cs.current;
      f.cs.pending_att_flush = true;
      f.cs.pending_image_write_flush = true;
      f.cs.pending_indirect_arg_flush = true;
      f.cs.pending_memory_read_flush = true;
      f.cs.unflushed_cut = true;
      f.cs.unflushed_avail = true;
      hk_cdm_ensure_flush_space(&f.cmd, &f.cs);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(!f.cs.stream_linked);
      assert(f.cs.current == before);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_att_flush);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_indirect_arg_flush);
      assert(!f.cs.pending_memory_read_flush);
      assert(!f.cs.unflushed_cut);
      assert(!f.cs.unflushed_avail);
      util_dynarray_fini(&f.cmd.alias_sites);
   }
}

/* Part A: 128B-quantized subrange linear-image / buffer memory-alias tracking.
 * Disjoint buffer + linear image bindings on the same VkDeviceMemory keep
 * live_linear_image_buffer_aliases == 0 and weak deferral active, while
 * overlapping or same-128B-cacheline ranges, multi-plane overlaps, rebinds,
 * and unbounded/sparse fallbacks flip live_linear_image_buffer_aliases to 1
 * and patch recorded weak barriers. */
static void
test_agx3_linear_image_buffer_subrange_alias(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G16G, 16, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f.dev.dev.params.num_clusters_total = 2;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0x6000157cu;
   list_inithead(&f.dev.host_alias.cmd_buffers);
   simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
   u_rwlock_init(&f.dev.host_alias.patch_lock);
   simple_mtx_init(&f.dev.linear_alias_lock, mtx_plain);

   struct hk_device_memory mem = {0};
   hk_device_memory_init_linear_alias(&mem);

   struct hk_image lin_img = {0};
   lin_img.plane_count = 1;
   lin_img.planes[0].mem = &mem;
   lin_img.planes[0].bo_offset_B = 4096;
   lin_img.planes[0].layout.size_B = 4096;

   struct hk_buffer buf_before = {0}, buf_after = {0}, buf_same_line = {0};
   struct hk_buffer buf_overlap = {0}, buf_unbounded = {0};
   hk_device_memory_note_linear_image_create(&f.dev, &lin_img, false);
   hk_device_memory_note_linear_image_bind(&f.dev, &mem, &lin_img, 0);
   hk_device_memory_note_buffer_bind_range(&f.dev, &mem, &buf_before, 0, 4096);
   hk_device_memory_note_buffer_bind_range(&f.dev, &mem, &buf_after, 8192,
                                           4096);
   assert(p_atomic_read(&mem.bound_linear_shader_images) == 1);
   assert(p_atomic_read(&mem.bound_buffers) == 2);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   struct hk_device_memory mem_cl = {0};
   hk_device_memory_init_linear_alias(&mem_cl);
   struct hk_image cl_img = {0};
   cl_img.plane_count = 1;
   cl_img.planes[0].mem = &mem_cl;
   cl_img.planes[0].bo_offset_B = 128;
   cl_img.planes[0].layout.size_B = 64;
   hk_device_memory_note_linear_image_create(&f.dev, &cl_img, false);
   hk_device_memory_note_linear_image_bind(&f.dev, &mem_cl, &cl_img, 0);

   struct hk_buffer cl_adj = {0};
   hk_device_memory_note_buffer_bind_range(&f.dev, &mem_cl, &cl_adj, 256, 64);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   hk_device_memory_note_buffer_bind_range(&f.dev, &mem_cl, &buf_same_line,
                                           192, 64);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_same_line);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);
   hk_device_memory_note_buffer_destroy(&f.dev, &cl_adj);
   hk_device_memory_note_linear_image_destroy(&f.dev, &cl_img);
   hk_device_memory_note_free_linear_alias(&f.dev, &mem_cl);

   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   f.cmd.linear_img_deferred_ro_tex = true;
   uint32_t *weak_word =
      (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *weak_word = 0x60000160u;
   const VkMemoryBarrier2 cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo cs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &cs_dep);
   assert(f.cs.stats.flushes == 0 && *weak_word == 0x60000160u);
   list_addtail(&f.cmd.alias_link, &f.dev.host_alias.cmd_buffers);
   p_atomic_set(&f.cmd.alias_registered, 1);

   hk_device_memory_note_buffer_bind_range(&f.dev, &mem, &buf_overlap, 6000,
                                           1000);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   assert(*weak_word == 0x6000157cu);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_overlap);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);
   assert(p_atomic_read(&mem.bound_buffers) == 2);

   hk_device_memory_note_buffer_bind(&f.dev, &mem, &buf_unbounded);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_unbounded);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   struct hk_image mp_img = {0};
   mp_img.plane_count = 2;
   mp_img.planes[0].mem = &mem;
   mp_img.planes[0].bo_offset_B = 16384;
   mp_img.planes[0].layout.size_B = 4096;
   mp_img.planes[1].mem = &mem;
   mp_img.planes[1].bo_offset_B = 20480;
   mp_img.planes[1].layout.size_B = 2048;
   hk_device_memory_note_linear_image_create(&f.dev, &mp_img, false);
   hk_device_memory_note_linear_image_bind(&f.dev, &mem, &mp_img, 0);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);
   struct hk_buffer buf_p1 = {0};
   hk_device_memory_note_buffer_bind_range(&f.dev, &mem, &buf_p1, 21000, 256);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 1);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_p1);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   hk_device_memory_note_linear_image_destroy(&f.dev, &mp_img);
   hk_device_memory_note_linear_image_destroy(&f.dev, &lin_img);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_before);
   hk_device_memory_note_buffer_destroy(&f.dev, &buf_after);
   hk_device_memory_note_free_linear_alias(&f.dev, &mem);
   assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

   util_dynarray_fini(&f.cmd.alias_sites);
   simple_mtx_destroy(&f.dev.linear_alias_lock);
   u_rwlock_destroy(&f.dev.host_alias.patch_lock);
   simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
   fixture_fini(&f);
}

/* Parts B & C: CONDITIONAL_RENDERING barriers, clean visibility-only image
 * layout transitions (srcAccess=0, dstAccess!=0), and clean non-aliasing
 * UNDEFINED -> GENERAL image barriers stay weak on single-die AGX3 chips and
 * arm late-alias patching, while dirty/aliasing/linear/unflushed_avail/
 * image-xfer/live-alias cases fail closed. */
static void
test_agx3_clean_vis_layout_undef_and_cond_render(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 cond =
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
   const VkPipelineStageFlags2 early_z =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 cond_r =
      VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;
   const VkAccessFlags2 ds_rw =
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

   uint64_t va_a = UINT64_C(0x41000000);
   uint64_t va_b = UINT64_C(0x42000000);
   while (hk_sync_image_bloom(va_b) & hk_sync_image_bloom(va_a))
      va_b += UINT64_C(0x10000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);

   struct hk_image img_a = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_a}},
   };
   struct hk_image img_b = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };
   struct hk_image img_alias = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .create_flags = VK_IMAGE_CREATE_ALIAS_BIT,
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };
   struct hk_image img_va_alias = img_b;
   img_va_alias.has_va_alias = 1;
   struct hk_image img_linear = img_b;
   img_linear.vk.tiling = VK_IMAGE_TILING_LINEAR;

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      struct fixture f;
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      record_app_launch(&f, false);
      record_memory_barrier(&f, comp | cond, sw | cond_r, comp | cond,
                            sr | cond_r);
      assert(f.cs.stats.flushes == 0);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      record_memory_barrier(&f, VK_PIPELINE_STAGE_2_COPY_BIT | cond,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT | cond_r,
                            comp | cond, sr | cond_r);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      alias_copy_fixture_fini(&f);
   }

   const VkMemoryBarrier2 cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = sw,
      .dstStageMask = comp,
      .dstAccessMask = sr,
   };
   const VkImageMemoryBarrier2 vis_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = comp,
      .srcAccessMask = 0,
      .dstStageMask = early_z,
      .dstAccessMask = ds_rw,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo vis_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &vis_ib,
   };
   const VkImageMemoryBarrier2 undef_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = all,
      .srcAccessMask = 0,
      .dstStageMask = comp,
      .dstAccessMask = sr | sw,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      struct fixture f;
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      record_app_launch(&f, false);
      f.cmd.linear_img_deferred_ro_tex = false;
      const uint32_t *bar_tail = (uint32_t *)f.cs.current - 1;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &vis_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cmd.linear_img_deferred_ro_tex);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      hk_cmd_buffer_patch_alias_sites(&f.cmd);
      assert(*bar_tail == f.dev.host_alias.flush_word);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      f.cmd.linear_img_deferred_ro_tex = false;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &undef_dep);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);
      alias_copy_fixture_fini(&f);
   }

   struct hk_image *bad_imgs[] = {&img_a, &img_alias, &img_va_alias,
                                  &img_linear};
   for (unsigned i = 0; i < ARRAY_SIZE(bad_imgs); ++i) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 2, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      VkImageMemoryBarrier2 bad_undef = undef_ib;
      bad_undef.image = hk_image_to_handle(bad_imgs[i]);
      const VkDependencyInfo bad_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bad_undef,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &bad_dep);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);
   }

   for (unsigned neg = 0; neg < 3; ++neg) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 2, 0);
      record_app_launch(&f, false);
      if (neg == 0)
         f.cs.unflushed_avail = true;
      else if (neg == 1) {
         f.cs.has_unflushed_xfer_write = true;
         f.cs.has_unflushed_xfer_image_write = true;
      } else {
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      }
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &vis_dep);
      assert(f.cs.stats.flushes == 1);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      alias_copy_fixture_fini(&f);
   }
}

/* Part D: pure-buffer global-store transfers (CopyBuffer/FillBuffer) coexist
 * with optimal-image compute dispatches in both orderings when
 * live_linear_image_buffer_aliases == 0, while image transfers, tiled uploads,
 * non-global transfers, ALIAS_BIT/unknown image blooms, texel-buffer writes,
 * and live linear aliases fail closed. */
static void
test_agx3_pure_buffer_xfer_optimal_image_coexistence(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 xw = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const VkAccessFlags2 xr = VK_ACCESS_2_TRANSFER_READ_BIT;

   uint64_t va_a = UINT64_C(0x51000000);
   uint64_t va_b = UINT64_C(0x52000000);
   while (hk_sync_image_bloom(va_b) & hk_sync_image_bloom(va_a))
      va_b += UINT64_C(0x10000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   const uint64_t bloom_b = hk_sync_image_bloom(va_b);

   struct hk_shader img_writer = {
      .info = {.stage = MESA_SHADER_COMPUTE, .writes_images = true},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      struct fixture f;
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      assert(f.cs.has_unflushed_xfer_write);
      assert(f.cs.has_unflushed_xfer_buffer_only);
      assert(!f.cs.has_unflushed_xfer_image_write);

      record_memory_barrier(&f, copy, xw, comp, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs, &img_writer,
                                                  NULL));

      f.cmd.linear_img_deferred_ro_tex = false;
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 0);
      assert(f.cmd.linear_img_deferred_ro_tex);
      assert(f.cmd.state.cs.cdm_dirty_img_bloom == bloom_a);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.has_unflushed_xfer_buffer_only);

      record_memory_barrier(&f, comp | copy, sw | xw, comp, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_img_flush_bloom == bloom_a);

      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_b, bloom_b);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 0);
      assert(f.cmd.state.cs.cdm_dirty_img_bloom == (bloom_a | bloom_b));

      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, bloom_a, 0);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_buffer_only);
      assert(f.cmd.state.cs.cdm_dirty_img_bloom == 0);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      const VkBufferMemoryBarrier2 buf_bar = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sw,
         .dstStageMask = copy,
         .dstAccessMask = xr,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      };
      const VkDependencyInfo buf_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &buf_bar,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &buf_dep);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cs.pending_ssbo_image_flush);
      alias_copy_fixture_fini(&f);
   }

   for (unsigned neg = 0; neg < 5; ++neg) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 2, 0);
      if (neg == 0) {
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = bloom_a;
         record_copy(&f, true, true);
         assert(!f.cs.has_unflushed_xfer_buffer_only);
         record_memory_barrier(&f, copy, xw, comp, sr);
         assert(!hk_agx3_shader_is_pure_ssbo_for_xfer(&f.cmd, &f.cs,
                                                      &img_writer, NULL));
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, bloom_b, bloom_b);
         assert(f.cs.stats.flushes == 1);
      } else if (neg == 1) {
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = 0;
         record_copy(&f, true, true);
         f.cs.has_unflushed_tiled_upload = true;
         f.cs.has_unflushed_xfer_buffer_only = false;
         record_memory_barrier(&f, copy, xw, comp, sr);
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, bloom_b, bloom_b);
         assert(f.cs.stats.flushes == 1);
      } else if (neg == 2) {
         /* A UINT64_MAX bindless optimal-image writer still flushes when an
          * earlier published optimal-image write is pending. */
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, bloom_a, bloom_a);
         emit_native_launch(&f);
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = 0;
         record_copy(&f, true, true);
         record_memory_barrier(&f, copy | comp, xw | sw, comp, sr);
         assert(f.cs.pending_image_write_flush);
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, UINT64_MAX, UINT64_MAX);
         assert(f.cs.stats.flushes == 1);
      } else if (neg == 3) {
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = 0;
         record_copy(&f, true, true);
         record_memory_barrier(&f, copy, xw, comp, sr);
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, true,
                                          false, bloom_b, bloom_b);
         assert(f.cs.stats.flushes == 1);
      } else {
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = 0;
         record_copy(&f, true, true);
         record_memory_barrier(&f, copy, xw, comp, sr);
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, bloom_b, bloom_b);
         assert(f.cs.stats.flushes == 1);
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      }
      alias_copy_fixture_fini(&f);
   }
}

/* Part E: per-image CDM dirty/pending bloom tracking. Disjoint optimal image
 * compute passes keep 0 flushes across VkMemoryBarrier2 and pure
 * VkImageMemoryBarrier2; RAW, WAW, meta, UAB, descriptor-buffer, texel-buffer,
 * unsafe/ALIAS_BIT, unflushed_avail, zero-bloom, and stream-end all fail
 * closed and materialize the strong flush. */
static void
test_agx3_per_image_cdm_bloom_deferral(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;

   uint64_t va_a = UINT64_C(0x61000000);
   uint64_t va_b = UINT64_C(0x62000000);
   uint64_t va_c = UINT64_C(0x63000000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   while (hk_sync_image_bloom(va_b) & bloom_a)
      va_b += UINT64_C(0x10000);
   const uint64_t bloom_b = hk_sync_image_bloom(va_b);
   while (hk_sync_image_bloom(va_c) & (bloom_a | bloom_b))
      va_c += UINT64_C(0x10000);
   const uint64_t bloom_c = hk_sync_image_bloom(va_c);

   struct hk_image img_c = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_c}},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      struct fixture f;
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);

      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      assert(f.cmd.state.cs.cdm_dirty_img_bloom == bloom_a);

      const VkImageMemoryBarrier2 ib_c = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_c),
      };
      const VkDependencyInfo dep_c = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_c,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_c);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cs.pending_img_flush_bloom == 0);

      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_img_flush_bloom == bloom_a);

      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_c | bloom_b, bloom_b);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_img_flush_bloom == bloom_a);
      assert(f.cmd.state.cs.cdm_dirty_img_bloom == (bloom_a | bloom_b));

      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, bloom_a, 0);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cs.pending_img_flush_bloom == 0);
      assert(f.cmd.state.cs.cdm_dirty_img_bloom == 0);

      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 1);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 2);

      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.pending_image_write_flush);
      f.cmd.in_meta = true;
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, bloom_c, 0);
      f.cmd.in_meta = false;
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 3);

      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_b, bloom_b);
      emit_native_launch(&f);
      f.cs.stats.cmds++;
      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 3 && f.cs.pending_image_write_flush);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 4);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cs.pending_img_flush_bloom == 0);
      assert(f.cmd.state.cs.cdm_dirty_img_bloom == 0);
      alias_copy_fixture_fini(&f);
   }

   {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 2, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      f.cs.unflushed_avail = true;
      const VkImageMemoryBarrier2 ib_c = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_c),
      };
      const VkDependencyInfo dep_c = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_c,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_c);
      assert(f.cs.pending_image_write_flush);
      assert(f.cs.pending_img_flush_bloom == UINT64_MAX);
      alias_copy_fixture_fini(&f);
   }

   {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 2, 0);
      struct hk_shader s = {.info = {.stage = MESA_SHADER_COMPUTE,
                                     .reads_images = true,
                                     .writes_images = true}};
      struct hk_descriptor_set_layout layout = {0};
      struct hk_descriptor_set set0 = {
         .layout = &layout,
         .cs_img_bloom = bloom_c,
         .cs_storage_img_bloom = 0,
      };
      struct hk_push_descriptor_set push1 = {
         .cs_img_bloom = bloom_b,
         .cs_storage_img_bloom = bloom_b,
      };
      f.cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      f.cmd.state.cs.descriptors.sets[0] = &set0;
      f.cmd.state.cs.descriptors.push_active = BITFIELD_BIT(1);
      f.cmd.state.cs.descriptors.push[1] = &push1;

      uint64_t ab = 0, wb = 0;
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(ab == (bloom_c | bloom_b) && wb == bloom_b);

      layout.has_uab_cs_images = true;
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(ab == UINT64_MAX && wb == UINT64_MAX);
      layout.has_uab_cs_images = false;

      f.cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(ab == UINT64_MAX && wb == UINT64_MAX);
      f.cmd.state.cs.descriptors.buffer_active = 0;

      s.info.reads_texel_buffers = true;
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(ab == UINT64_MAX && wb == UINT64_MAX);
      s.info.reads_texel_buffers = false;

      push1.cs_storage_img_unsafe = true;
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(wb == UINT64_MAX && ab == UINT64_MAX);
      push1.cs_storage_img_unsafe = false;

      push1.cs_storage_img_bloom = 0;
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(wb == UINT64_MAX && ab == UINT64_MAX);

      alias_copy_fixture_fini(&f);
   }
}

/* Part F: non-CDM-producer catch-all barriers (EARLY_Z|LATE_Z|COLOR_ATT|
 * TRANSFER + COLOR_RW|DS_RW|TRANSFER_W|MEMORY_WRITE -> COMPUTE|FS|VS|TRANSFER)
 * keep weak ordering on single-die AGX3 compute-only streams when no transfer,
 * graphics, or FS2CS work is active in the stream, and fail closed on every
 * transfer/graphics/FS2CS/chaining/dirty-image/alias/non-optimal hazard. */
static void
test_agx3_non_cdm_src_only_and_batched_att_xfer_mem_write(void)
{
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 att_xfer =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkPipelineStageFlags2 dst_mix =
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkAccessFlags2 att_xfer_mw =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 dst_mix_acc =
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

   uint64_t va_a = UINT64_C(0x71000000);
   uint64_t va_b = UINT64_C(0x72000000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   while (hk_sync_image_bloom(va_b) & bloom_a)
      va_b += UINT64_C(0x10000);

   struct hk_image img_a = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_a}},
   };
   struct hk_image img_b = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };
   struct hk_image img_alias = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .create_flags = VK_IMAGE_CREATE_ALIAS_BIT,
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };

   const VkMemoryBarrier2 non_cdm_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = att_xfer,
      .srcAccessMask = att_xfer_mw,
      .dstStageMask = dst_mix,
      .dstAccessMask = dst_mix_acc,
   };
   const VkImageMemoryBarrier2 non_cdm_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = att_xfer,
      .srcAccessMask = att_xfer_mw,
      .dstStageMask = dst_mix,
      .dstAccessMask = dst_mix_acc,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo non_cdm_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &non_cdm_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &non_cdm_ib,
   };

   /* 1. Across all single-die AGX3 chips: standalone 0x1700 barrier stays weak
    *    on both pure-SSBO and optimal-image streams (when img_b is clean),
    *    arms linear_img_deferred_ro_tex + late alias patching, and propagates
    *    pending_memory_read_flush / pending_indirect_arg_flush if deferred
    *    SSBO/image flushes exist. */
   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      struct fixture f;
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      f.cs.app_dispatch_end = f.cs.current;
      f.cs.pending_ssbo_image_flush = true;
      f.cmd.linear_img_deferred_ro_tex = false;
      const uint32_t *bar_tail = (uint32_t *)f.cs.current - 1;

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &non_cdm_dep);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.app_dispatch_end);
      assert(f.cs.pending_memory_read_flush);
      assert(f.cmd.linear_img_deferred_ro_tex);

      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      hk_cmd_buffer_patch_alias_sites(&f.cmd);
      assert(*bar_tail == f.dev.host_alias.flush_word);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      alias_copy_fixture_fini(&f);

      /* Clean UNDEFINED -> GENERAL transition on disjoint img_b also stays weak. */
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      VkImageMemoryBarrier2 undef_ib = non_cdm_ib;
      undef_ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      undef_ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      const VkDependencyInfo undef_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &non_cdm_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &undef_ib,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &undef_dep);
      assert(f.cs.stats.flushes == 0);
      alias_copy_fixture_fini(&f);

      /* Buffer-only barrier batched with 0x1700 image barrier (buffer_only_with_images). */
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      const VkBufferMemoryBarrier2 bmb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = comp,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      };
      const VkDependencyInfo bmb_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bmb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &non_cdm_ib,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &bmb_dep);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.pending_image_write_flush);
      alias_copy_fixture_fini(&f);
   }

   /* 2. Fail-closed hazards: dirty target img_a, ALIAS_BIT image, active
    *    transfer, gfx_open, unflushed_avail, pending_gfx_visibility_flush,
    *    chains_fetch, alias_scope, non-optimal image stream, and live linear
    *    alias all flush immediately. */
   for (unsigned neg = 0; neg < 10; ++neg) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 2, neg == 7 ? 1 : 0);
      if (neg == 8) {
         record_app_launch(&f, true);
      } else {
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, bloom_a, bloom_a);
         emit_native_launch(&f);
      }

      VkImageMemoryBarrier2 ib = non_cdm_ib;
      if (neg == 0)
         ib.image = hk_image_to_handle(&img_a);
      else if (neg == 1)
         ib.image = hk_image_to_handle(&img_alias);
      else if (neg == 2)
         f.cs.has_unflushed_xfer_write = true;
      else if (neg == 3)
         f.cmd.current_cs.gfx = &f.cs;
      else if (neg == 4)
         f.cs.unflushed_avail = true;
      else if (neg == 5)
         f.cs.pending_gfx_visibility_flush = true;
      else if (neg == 6)
         f.cs.pending_gfx_chain = HK_SYNC_GFX_STAGE_FRAGMENT;
      else if (neg == 9)
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);

      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &non_cdm_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
      if (neg == 3)
         f.cmd.current_cs.gfx = NULL;
      if (neg == 9)
         p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);
   }
}

/* FS2CS dispatches scope cdm_dirty_img_bloom to their actual optimal
 * non-aliased color attachment(s) across G17P, M5, G18G, and AGX2, while
 * failing closed to UINT64_MAX on any meta/alias/sparse/linear/external/zero-VA
 * or texel-buffer hazard, and keeping access_bloom = UINT64_MAX so pre-existing
 * pending image flushes still materialize before FS2CS reads graphics
 * descriptors. */
static void
test_fs2cs_color_att_write_bloom_scoping(void)
{
   uint64_t va_a = UINT64_C(0x81000000);
   uint64_t va_b = UINT64_C(0x82000000);
   uint64_t va_c = UINT64_C(0x83000000);
   uint64_t va_p1 = UINT64_C(0x84000000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   while (hk_sync_image_bloom(va_b) & bloom_a)
      va_b += UINT64_C(0x10000);
   const uint64_t bloom_b = hk_sync_image_bloom(va_b);
   while (hk_sync_image_bloom(va_c) & (bloom_a | bloom_b))
      va_c += UINT64_C(0x10000);
   const uint64_t bloom_c = hk_sync_image_bloom(va_c);
   while (hk_sync_image_bloom(va_p1) & (bloom_a | bloom_b | bloom_c))
      va_p1 += UINT64_C(0x10000);
   const uint64_t bloom_p1 = hk_sync_image_bloom(va_p1);

   /* 1. Direct helper tests (exact scoping + every fail-closed hazard). */
   {
      struct hk_cmd_buffer cmd = {0};
      struct hk_image img_a = {
         .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
                .tiling = VK_IMAGE_TILING_OPTIMAL},
         .plane_count = 1,
         .planes = {{.addr = va_a}},
      };
      struct hk_image img_b = {
         .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
                .tiling = VK_IMAGE_TILING_OPTIMAL},
         .plane_count = 1,
         .planes = {{.addr = va_b}},
      };
      struct hk_image_view iv_a = {.vk = {.image = &img_a.vk}};
      struct hk_image_view iv_b = {.vk = {.image = &img_b.vk}};

      assert(hk_fs2cs_color_att_write_bloom(NULL) == UINT64_MAX);
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);

      cmd.state.gfx.render.color_att_count = 1;
      cmd.state.gfx.render.color_att[0].iview = &iv_a;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == bloom_a);

      /* Multi-RT with a NULL slot unions active attachments cleanly. */
      cmd.state.gfx.render.color_att_count = 3;
      cmd.state.gfx.render.color_att[1].iview = NULL;
      cmd.state.gfx.render.color_att[2].iview = &iv_b;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == (bloom_a | bloom_b));

      /* Multi-plane image unions all planes. */
      cmd.state.gfx.render.color_att_count = 1;
      img_a.plane_count = 2;
      img_a.planes[1].addr = va_p1;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == (bloom_a | bloom_p1));
      img_a.planes[1].addr = 0;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.plane_count = 1;

      /* Every fail-closed guard returns UINT64_MAX. */
      cmd.in_meta = true;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      cmd.in_meta = false;

      cmd.state.gfx.render.color_att_count =
         ARRAY_SIZE(cmd.state.gfx.render.color_att) + 1;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);

      cmd.state.gfx.render.color_att_count = 1;
      cmd.state.gfx.render.color_att[0].iview = NULL;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      cmd.state.gfx.render.color_att[0].iview = &iv_a;

      iv_a.vk.image = NULL;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      iv_a.vk.image = &img_a.vk;

      const VkImageCreateFlags unsafe_flags[] = {
         VK_IMAGE_CREATE_ALIAS_BIT,
         VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
         VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT,
      };
      for (unsigned k = 0; k < ARRAY_SIZE(unsafe_flags); ++k) {
         img_a.vk.create_flags = unsafe_flags[k];
         assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      }
      img_a.vk.create_flags = 0;

      img_a.vk.external_handle_types = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.vk.external_handle_types = 0;

      img_a.vk.tiling = VK_IMAGE_TILING_LINEAR;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;

      img_a.swapchain_memory = true;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.swapchain_memory = false;

      img_a.ax03 = true;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.ax03 = false;

      img_a.alias_fd = true;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.alias_fd = false;

      img_a.plane_count = 0;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.plane_count = ARRAY_SIZE(img_a.planes) + 1;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.plane_count = 1;

      __atomic_store_n(&img_a.has_va_alias, 1, __ATOMIC_SEQ_CST);
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      __atomic_store_n(&img_a.has_va_alias, 0, __ATOMIC_SEQ_CST);

      img_a.planes[0].addr = 0;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == UINT64_MAX);
      img_a.planes[0].addr = va_a;
      assert(hk_fs2cs_color_att_write_bloom(&cmd) == bloom_a);
   }

   /* 2. End-to-end FS2CS dispatch across G17P, M5, G18G, and AGX2. */
   const struct {
      enum agx_chip chip;
      uint32_t gen;
      bool is_m5;
      bool is_agx2;
      bool defer_bloom_flush;
   } chips[] = {
      {AGX_CHIP_G17P, 16, false, false, true},
      {AGX_CHIP_G17S, 17, true, false, true},
      {AGX_CHIP_G18G, 18, true, false, false},
      {AGX_CHIP_G14G, 14, false, true, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct precomp_barrier_fixture pf;
      precomp_barrier_fixture_init(&pf, chips[i].chip, chips[i].gen, 0);
      list_addtail(&pf.base.cs.node, &pf.base.cmd.control_streams);
      pf.base.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      pf.base.dev.dev.params.num_dies = 1;
      pf.base.dev.host_alias.dynamic = true;
      pf.base.dev.host_alias.flush_word = 0x6000157cu;
      if (chips[i].chip == AGX_CHIP_G18G) {
         pf.ioto_va.addr = UINT64_C(0x100090000);
         pf.base.cmd.ioto.base = pf.ioto_va.addr;
      }
      if (chips[i].is_agx2) {
         pf.base.cmd.uploader.usc.base = UINT64_C(0x102000000);
         memset(pf.linked.usc.data, 0, 16);
         pf.linked.usc.size = 16;
      }

      struct hk_shader shader = {
         .info = {
            .stage = MESA_SHADER_COMPUTE,
            .writes_images = true,
            .agx3_root_uniform = 0,
         },
         .b.info = {
            .stage = MESA_SHADER_COMPUTE,
            .agx3_staging_known = true,
         },
         .only_linked = &pf.linked,
      };
      struct agx_ptr root_alloc =
         hk_pool_alloc(&pf.base.cmd, sizeof(struct hk_root_descriptor_table), 64);
      assert(root_alloc.cpu && root_alloc.gpu);
      struct hk_root_descriptor_table root_copy = {
         .root_desc_addr = root_alloc.gpu,
      };
      memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

      struct hk_image att_img = {
         .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
                .tiling = VK_IMAGE_TILING_OPTIMAL},
         .plane_count = 1,
         .planes = {{.addr = va_a}},
      };
      struct hk_image img_c = {
         .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
                .tiling = VK_IMAGE_TILING_OPTIMAL},
         .plane_count = 1,
         .planes = {{.addr = va_c}},
      };
      struct hk_image_view att_iv = {.vk = {.image = &att_img.vk}};
      pf.base.cmd.state.gfx.render.color_att_count = 1;
      pf.base.cmd.state.gfx.render.color_att[0].iview = &att_iv;

      /* (a) Optimal non-aliased RT scopes cdm_dirty_img_bloom == bloom_a. */
      bool ok = chips[i].is_agx2
         ? hk_fs2cs_dispatch_agx2(&pf.base.cmd, &pf.base.cs, &shader,
                                  root_alloc.gpu, 2, 2, 8, NULL)
         : (chips[i].is_m5
               ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader,
                                      &root_copy, root_alloc.gpu, 2, 2, 8, NULL)
               : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader,
                                        &root_copy, root_alloc.gpu, 2, 2, 8,
                                        NULL));
      assert(ok);
      assert(pf.base.cmd.state.cs.cdm_stream_has_images);
      assert(pf.base.cmd.state.cs.cdm_stream_optimal_images_only);
      assert(pf.base.cmd.state.cs.cdm_dirty_img_bloom == bloom_a);

      /* (b) On G17P & M5, FS2CS dirty bloom participates in #4784 deferral:
       * disjoint image barrier & compute pass stay deferred, RAW on bloom_a
       * flushes, and a pre-existing pending flush still runs before FS2CS. */
      if (chips[i].defer_bloom_flush) {
         const VkPipelineStageFlags2 comp =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
         const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
         const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;

         const VkImageMemoryBarrier2 ib_c = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = comp,
            .srcAccessMask = sw,
            .dstStageMask = comp,
            .dstAccessMask = sr,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&img_c),
         };
         const VkDependencyInfo dep_c = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib_c,
         };
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&pf.base.cmd), &dep_c);
         assert(pf.base.cs.stats.flushes == 0);
         assert(!pf.base.cs.pending_image_write_flush);
         assert(pf.base.cs.pending_img_flush_bloom == 0);

         record_memory_barrier(&pf.base, comp, sw, comp, sr);
         assert(pf.base.cs.stats.flushes == 0);
         assert(pf.base.cs.pending_image_write_flush);
         assert(pf.base.cs.pending_img_flush_bloom == bloom_a);

         /* Disjoint compute dispatch stays deferred. */
         hk_agx3_prepare_cdm_launch_bloom(&pf.base.cmd, &pf.base.cs, false,
                                          true, false, false, bloom_c, bloom_c);
         emit_native_launch(&pf.base);
         assert(pf.base.cs.stats.flushes == 0);
         assert(pf.base.cmd.state.cs.cdm_dirty_img_bloom ==
                (bloom_a | bloom_c));

         /* RAW compute dispatch reading bloom_a flushes immediately. */
         hk_agx3_prepare_cdm_launch_bloom(&pf.base.cmd, &pf.base.cs, false,
                                          false, false, false, bloom_a, 0);
         emit_native_launch(&pf.base);
         assert(pf.base.cs.stats.flushes == 1);
         assert(!pf.base.cs.pending_image_write_flush);
         assert(pf.base.cmd.state.cs.cdm_dirty_img_bloom == 0);

         /* Pre-existing armed pending_image_write_flush for disjoint bloom_c
          * MUST flush before FS2CS runs (access_bloom == UINT64_MAX because
          * FS2CS reads graphics descriptors). */
         hk_agx3_prepare_cdm_launch_bloom(&pf.base.cmd, &pf.base.cs, false,
                                          true, false, false, bloom_c, bloom_c);
         emit_native_launch(&pf.base);
         record_memory_barrier(&pf.base, comp, sw, comp, sr);
         assert(pf.base.cs.stats.flushes == 1);
         assert(pf.base.cs.pending_image_write_flush);
         assert(pf.base.cs.pending_img_flush_bloom == bloom_c);

         ok = chips[i].is_m5
            ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader,
                                   &root_copy, root_alloc.gpu, 2, 2, 8, NULL)
            : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader,
                                     &root_copy, root_alloc.gpu, 2, 2, 8, NULL);
         assert(ok);
         assert(pf.base.cs.stats.flushes == 2);
         assert(!pf.base.cs.pending_image_write_flush);
         assert(pf.base.cmd.state.cs.cdm_dirty_img_bloom == bloom_a);
      }

      /* (c) Negative fail-closed hazards widen cdm_dirty_img_bloom to
       * UINT64_MAX across every chip path. */
      for (unsigned neg = 0; neg < 5; ++neg) {
         pf.base.cmd.state.cs.cdm_stream_has_images = false;
         pf.base.cmd.state.cs.cdm_stream_optimal_images_only = false;
         pf.base.cmd.state.cs.cdm_dirty_img_bloom = 0;
         pf.base.cs.g18_dispatch_sealed = false;
         pf.base.cs.stats.cmds = 0;
         pf.base.cs.current = pf.base.stream;
         pf.base.cs.strong_flush_end = NULL;
         pf.base.cs.weak_barrier_end = NULL;
         pf.base.cs.app_dispatch_end = NULL;

         if (neg == 0)
            shader.info.writes_texel_buffers = true;
         else if (neg == 1)
            att_img.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
         else if (neg == 2)
            __atomic_store_n(&att_img.has_va_alias, 1, __ATOMIC_SEQ_CST);
         else if (neg == 3)
            att_img.planes[0].addr = 0;
         else
            att_img.vk.tiling = VK_IMAGE_TILING_LINEAR;

         ok = chips[i].is_agx2
            ? hk_fs2cs_dispatch_agx2(&pf.base.cmd, &pf.base.cs, &shader,
                                     root_alloc.gpu, 2, 2, 8, NULL)
            : (chips[i].is_m5
                  ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader,
                                         &root_copy, root_alloc.gpu, 2, 2, 8,
                                         NULL)
                  : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader,
                                           &root_copy, root_alloc.gpu, 2, 2, 8,
                                           NULL));
         assert(ok);
         assert(pf.base.cmd.state.cs.cdm_dirty_img_bloom == UINT64_MAX);

         shader.info.writes_texel_buffers = false;
         att_img.vk.create_flags = 0;
         __atomic_store_n(&att_img.has_va_alias, 0, __ATOMIC_SEQ_CST);
         att_img.planes[0].addr = va_a;
         att_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      }

      util_dynarray_fini(&pf.base.cmd.alias_sites);
      precomp_barrier_fixture_fini(&pf);
   }
}

static uint32_t
strong_flush_record(const struct fixture *f)
{
   uint8_t packed[AGX3_CDM_BARRIER_SIZE];
   uint32_t word;
   static_assert(sizeof(packed) == sizeof(word), "one-word CDM barrier");
   assert(hk_cdm_pack_visibility_flush(&f->dev, false, packed));
   memcpy(&word, packed, sizeof(word));
   assert(word != WEAK_RECORD);
   return word;
}

static uint32_t
tail_word(const struct fixture *f)
{
   return *((const uint32_t *)f->cs.current - 1);
}

static void
test_opt_img_alias_scoping_and_selective_sites(void)
{
   struct fixture f;

   /* 1. Under alias_live == 0 && opt_img_alias_live == 1 on G17S/G17P/G16G:
    *    - Pure-SSBO compute stream keeps weak 0x60000160 across memory
    *      barriers, does NOT emit FLUSH_MEMORY at stream close, and does NOT
    *      set has_opt_img_alias_sites.
    *    - Non-sparse optimal image write (concrete bloom != UINT64_MAX) does
    *      NOT set pending_opt_img_alias_flush.
    *    - Sparse optimal image write (bloom == UINT64_MAX) sets
    *      pending_opt_img_alias_flush: defer_optimal_image_writes keeps weak
    *      0x60000160 across a pure-SSBO dispatch (without tagging the weak
    *      barrier HK_ALIAS_SITE_OPT_IMG), then materializes FLUSH_MEMORY
    *      before the first image-accessing dispatch or at stream close!
    *    - A non-sparse VkImageMemoryBarrier2 after a sparse optimal image
    *      write emits plain strong flush while preserving
    *      pending_opt_img_alias_flush, so a subsequent VkMemoryBarrier2 (even
    *      through pure_ssbo_weak) or stream close STILL materializes
    *      FLUSH_MEMORY! */
   const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned rev;
      unsigned var;
   } chips[] = {
      {AGX_CHIP_G17S, 17, 4, 0},
      {AGX_CHIP_G17P, 17, 2, 0},
      {AGX_CHIP_G16G, 16, 0, 0},
   };

   const VkMemoryBarrier2 ssbo_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo ssbo_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &ssbo_mb,
   };

   const VkMemoryBarrier2 img_read_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo img_read_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &img_read_mb,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      /* 1a. Pure-SSBO stream under opt_img_alias_live == 1 stays weak and
       *     never emits FLUSH_MEMORY at stream close. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 1);
      const uint32_t mem_word = memory_flush_record(&f);
      const uint32_t plain_word = strong_flush_record(&f);

      emit_native_launch(&f);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &ssbo_dep);
      assert(tail_word(&f) == WEAK_RECORD);
      assert(!f.cs.pending_opt_img_alias_flush);
      assert(!f.cmd.has_opt_img_alias_sites);

      emit_native_launch(&f);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(tail_word(&f) != mem_word);
      assert(!f.cmd.has_opt_img_alias_sites);
      alias_copy_fixture_fini(&f);

      /* 1b. Non-sparse optimal image write (concrete bloom) does NOT trigger
       *     pending_opt_img_alias_flush or FLUSH_MEMORY. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 1);
      emit_native_launch(&f);
      hk_cdm_note_image_write_bloom(&f.cmd, &f.cs, false, UINT64_C(1) << 7);
      assert(!f.cs.pending_opt_img_alias_flush);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(tail_word(&f) != mem_word);
      alias_copy_fixture_fini(&f);

      /* 1c. Sparse optimal image write (bloom == UINT64_MAX) keeps weak across
       *     a pure-SSBO dispatch via defer_optimal_image_writes, then emits
       *     FLUSH_MEMORY before an image-accessing dispatch! */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 1);
      emit_native_launch(&f);
      hk_cdm_note_image_write_bloom(&f.cmd, &f.cs, false, UINT64_MAX);
      assert(f.cs.pending_opt_img_alias_flush);

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &img_read_dep);
      uint32_t *weak_slot = (uint32_t *)f.cs.current - 1;
      assert(*weak_slot == WEAK_RECORD);
      assert(f.cs.pending_image_write_flush);
      assert(!f.cmd.has_opt_img_alias_sites);

      /* Pure-SSBO dispatch skips the flush and leaves the barrier weak. */
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, 0, 0);
      assert(*weak_slot == WEAK_RECORD);
      assert(f.cs.pending_opt_img_alias_flush);
      emit_native_launch(&f);

      /* Image-accessing dispatch materializes FLUSH_MEMORY and clears
       * pending_opt_img_alias_flush! */
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, UINT64_MAX, 0);
      assert(tail_word(&f) == mem_word);
      assert(!f.cs.pending_opt_img_alias_flush);
      assert(*weak_slot == WEAK_RECORD);
      alias_copy_fixture_fini(&f);

      /* 1d. Non-sparse VkImageMemoryBarrier2 after a sparse optimal image
       *     write emits plain strong flush while preserving
       *     pending_opt_img_alias_flush, so a subsequent VkMemoryBarrier2
       *     followed by image read or stream close still emits FLUSH_MEMORY. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 1);
      struct hk_image non_sparse = {0};
      non_sparse.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      non_sparse.vk.base.device = &f.dev.vk;
      non_sparse.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      non_sparse.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      non_sparse.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      non_sparse.vk.mip_levels = 1;
      non_sparse.vk.array_layers = 1;
      non_sparse.planes[0].addr = UINT64_C(0x123400000);
      non_sparse.plane_count = 1;

      emit_native_launch(&f);
      /* writes_texel_buffers=true disables defer_optimal_image_writes so the
       * non-sparse VkImageMemoryBarrier2 below takes the plain strong-flush
       * path (0x60001560), clearing cdm_stream_has_images while preserving
       * pending_opt_img_alias_flush for the follow-up VkMemoryBarrier2. */
      hk_cdm_note_image_write_bloom(&f.cmd, &f.cs, true, UINT64_MAX);
      assert(f.cs.pending_opt_img_alias_flush);

      const VkImageMemoryBarrier2 non_sparse_imb = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .image = hk_image_to_handle(&non_sparse),
         .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                              .levelCount = 1,
                              .layerCount = 1},
      };
      const VkDependencyInfo non_sparse_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &non_sparse_imb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &non_sparse_dep);
      assert(tail_word(&f) == plain_word);
      assert(f.cs.pending_opt_img_alias_flush);

      /* Follow with a pure_ssbo_weak VkMemoryBarrier2 (no dispatch in between)
       * and then an image-reading dispatch: MUST upgrade to FLUSH_MEMORY! */
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &img_read_dep);
      assert(f.cs.pending_image_write_flush);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, UINT64_MAX, 0);
      assert(tail_word(&f) == mem_word);
      assert(!f.cs.pending_opt_img_alias_flush);
      alias_copy_fixture_fini(&f);

      /* 1e. Image transfer write sets pending_opt_img_alias_flush (stream end
       *     emits FLUSH_MEMORY), while pure-buffer transfer does not. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 1);
      emit_native_launch(&f);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      hk_cs_note_xfer_write_flags(&f.cmd, &f.cs);
      assert(!f.cs.pending_opt_img_alias_flush);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(tail_word(&f) != mem_word);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 1);
      emit_native_launch(&f);
      f.cmd.sync.xfer_dst.img_bloom_known = false;
      f.cmd.sync.xfer_dst.img_bloom = UINT64_MAX;
      hk_cs_note_xfer_write_flags(&f.cmd, &f.cs);
      assert(f.cs.pending_opt_img_alias_flush);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(tail_word(&f) == mem_word);
      alias_copy_fixture_fini(&f);

      /* 1f. Deferred sparse image flush (pending_image_write_flush) absorbed
       *     by a later non-sparse VkImageMemoryBarrier2 under
       *     opt_img_alias_live == 1 must still emit FLUSH_MEMORY. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 1);
      emit_native_launch(&f);
      hk_cdm_note_image_write_bloom(&f.cmd, &f.cs, false, UINT64_MAX);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &img_read_dep);
      assert(tail_word(&f) == WEAK_RECORD);
      assert(f.cs.pending_image_write_flush);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, 0, 0);
      emit_native_launch(&f);
      /* Force a non-sparse IMB onto the strong-flush path
       * (DESCRIPTOR_BUFFER_READ disables pure_ssbo_weak while COMPUTE_SHADER
       * disables deferred_gfx_vis), which clears pending_image_write_flush and
       * must therefore upgrade to FLUSH_MEMORY. */
      VkImageMemoryBarrier2 non_sparse_strong_imb = non_sparse_imb;
      non_sparse_strong_imb.dstStageMask =
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      non_sparse_strong_imb.dstAccessMask =
         VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
         VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
      const VkDependencyInfo non_sparse_strong_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &non_sparse_strong_imb,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                             &non_sparse_strong_dep);
      assert(tail_word(&f) == mem_word);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_opt_img_alias_flush);
      alias_copy_fixture_fini(&f);

      /* Same sequence under opt_img_alias_live == 0: emits plain strong flush
       * tagged HK_ALIAS_SITE_OPT_IMG so late patching upgrades it. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 0);
      emit_native_launch(&f);
      hk_cdm_note_image_write_bloom(&f.cmd, &f.cs, false, UINT64_MAX);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &img_read_dep);
      assert(f.cs.pending_image_write_flush);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, 0, 0);
      emit_native_launch(&f);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                             &non_sparse_strong_dep);
      uint32_t *non_sparse_abs_slot = (uint32_t *)f.cs.current - 1;
      assert(*non_sparse_abs_slot == plain_word);
      assert(!f.cs.pending_image_write_flush);
      assert(!f.cs.pending_opt_img_alias_flush);
      assert(f.cmd.has_opt_img_alias_sites);
      struct vk_command_buffer *patch_cmds_abs[] = {&f.cmd.vk};
      hk_submit_patch_opt_img_alias_sites(&f.dev, patch_cmds_abs, 1);
      assert(*non_sparse_abs_slot == f.dev.host_alias.flush_word);
      alias_copy_fixture_fini(&f);

      /* 1g. Under opt_img_alias_live == 0:
       *     - A covering strong flush that records HK_ALIAS_SITE_OPT_IMG
       *       clears pending_opt_img_alias_flush so a later pure_ssbo_weak
       *       VkMemoryBarrier2 neither arms pending_image_write_flush nor
       *       causes a spurious strong flush before a subsequent image read.
       *     - A non-sparse VkImageMemoryBarrier2 preserves
       *       pending_opt_img_alias_flush so a follow-up VkMemoryBarrier2
       *       upgrades the barrier to HK_ALIAS_SITE_OPT_IMG for late patching
       *       without arming pending_image_write_flush. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 0);
      emit_native_launch(&f);
      hk_cdm_note_image_write_bloom(&f.cmd, &f.cs, false, UINT64_MAX);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &img_read_dep);
      assert(f.cs.pending_image_write_flush);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, UINT64_MAX, 0);
      uint32_t *flush1_slot = (uint32_t *)f.cs.current - 1;
      assert(*flush1_slot == plain_word);
      assert(f.cmd.has_opt_img_alias_sites);
      assert(!f.cs.pending_opt_img_alias_flush);
      emit_native_launch(&f);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &img_read_dep);
      uint32_t *weak2_slot = (uint32_t *)f.cs.current - 1;
      assert(*weak2_slot == WEAK_RECORD);
      assert(!f.cs.pending_image_write_flush);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                       false, UINT64_MAX, 0);
      assert(*weak2_slot == WEAK_RECORD);
      struct vk_command_buffer *patch_cmds1[] = {&f.cmd.vk};
      hk_submit_patch_opt_img_alias_sites(&f.dev, patch_cmds1, 1);
      assert(*flush1_slot == f.dev.host_alias.flush_word);
      assert(*weak2_slot == WEAK_RECORD);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen, chips[c].rev,
                              chips[c].var);
      p_atomic_set(&f.dev.opt_img_alias_live, 0);
      emit_native_launch(&f);
      hk_cdm_note_image_write_bloom(&f.cmd, &f.cs, true, UINT64_MAX);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &non_sparse_dep);
      uint32_t *non_sparse_slot = (uint32_t *)f.cs.current - 1;
      assert(*non_sparse_slot == plain_word);
      assert(!f.cmd.has_opt_img_alias_sites);
      assert(f.cs.pending_opt_img_alias_flush);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &img_read_dep);
      assert(!f.cs.pending_image_write_flush);
      assert(f.cmd.has_opt_img_alias_sites);
      assert(!f.cs.pending_opt_img_alias_flush);
      struct vk_command_buffer *patch_cmds2[] = {&f.cmd.vk};
      hk_submit_patch_opt_img_alias_sites(&f.dev, patch_cmds2, 1);
      assert(*non_sparse_slot == f.dev.host_alias.flush_word);
      alias_copy_fixture_fini(&f);
   }

   /* 2. Selective late patching via HK_ALIAS_SITE_OPT_IMG and
    *    hk_submit_patch_opt_img_alias_sites() + hk_render_stores_barrier(). */
   alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
   emit_native_launch(&f);
   uint32_t *mid_word = (uint32_t *)f.cs.current - 1;
   hk_cdm_note_alias_site(&f.cmd, &f.cs);
   emit_native_launch(&f);
   uint32_t *opt_word = (uint32_t *)f.cs.current - 1;
   hk_cdm_note_alias_site_flags(&f.cmd, &f.cs, HK_ALIAS_SITE_OPT_IMG);
   assert(f.cmd.has_opt_img_alias_sites);
   assert(f.cs.alias_sites == 2);
   /* Re-tagging the top word deduplicates. */
   hk_cdm_note_alias_site_flags(&f.cmd, &f.cs, HK_ALIAS_SITE_OPT_IMG);
   assert(f.cs.alias_sites == 2);

   struct vk_command_buffer *cmds[] = {&f.cmd.vk};
   hk_submit_patch_opt_img_alias_sites(&f.dev, cmds, 1);
   assert(*opt_word == f.dev.host_alias.flush_word);
   assert(*mid_word == WEAK_RECORD);
   assert(p_atomic_read(&f.cmd.opt_img_alias_patched) == 1);
   assert(p_atomic_read(&f.cmd.alias_patched) == 0);

   /* Device-wide alias escalation still upgrades mid_word afterwards. */
   hk_submit_patch_alias_sites(&f.dev, cmds, 1);
   assert(*mid_word == f.dev.host_alias.flush_word);
   assert(p_atomic_read(&f.cmd.alias_patched) == 1);

   /* hk_render_stores_barrier() tracks opt_img_alias_live independently. */
   const VkMemoryBarrier2 rs_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   const VkDependencyInfo rs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &rs_bar,
   };
   f.cmd.sync.in_pass = true;
   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING;
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores == HK_RENDER_STORES_PENDING);

   p_atomic_set(&f.dev.opt_img_alias_live, 1);
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores ==
          (HK_RENDER_STORES_PENDING | HK_RENDER_STORES_AVAILABLE));
   p_atomic_set(&f.dev.opt_img_alias_live, 0);
   f.cmd.state.render_stores = HK_RENDER_STORES_PENDING;
   hk_render_stores_barrier(&f.cmd, &rs_dep);
   assert(f.cmd.state.render_stores == HK_RENDER_STORES_PENDING);
   alias_copy_fixture_fini(&f);
}

/* Verify pre_gfx_needs_end_flush lifecycle across G15/G16/G17P/M5 (including
 * G15 indirect-groups wide-vis upgrade and cs merge propagation), AGX2
 * HK_PRE_GFX_OVERLAP_DGC_PREP + compute pending_dgc_prep_flush materialization
 * before app dispatches, and query_copy_end invalidation on flush/merge. */
static void
test_pre_gfx_weak_end_flush_and_agx2_dgc(void)
{
   /* 1. hk_cmd_pre_gfx_overlap_class() maps dgc_prep_recording to
    *    HK_PRE_GFX_OVERLAP_DGC_PREP without overriding VDM or explicit classes. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      assert(hk_cmd_pre_gfx_overlap_class(&f.cmd) == HK_PRE_GFX_OVERLAP_NONE);
      f.cmd.state.dgc_prep_recording = true;
      assert(hk_cmd_pre_gfx_overlap_class(&f.cmd) ==
             HK_PRE_GFX_OVERLAP_DGC_PREP);
      f.cmd.state.indirect_vdm_recording = true;
      assert(hk_cmd_pre_gfx_overlap_class(&f.cmd) == HK_PRE_GFX_OVERLAP_VDM);
      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_CONDITIONAL;
      assert(hk_cmd_pre_gfx_overlap_class(&f.cmd) ==
             HK_PRE_GFX_OVERLAP_CONDITIONAL);
      fixture_fini(&f);
   }

   /* 2. pre_gfx_needs_end_flush upgrades a single trailing weak barrier at
    *    pre_gfx stream close with wide-vis/memory scope on G15 and
    *    visible-completion chips (M5), and plain device scope on G16G/G17P. */
   const struct {
      enum agx_chip chip;
      unsigned arch;
   } agx3_chips[] = {
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3_chips); ++i) {
      for (unsigned vc = 0; vc < 2; ++vc) {
         const enum agx_chip chip = agx3_chips[i].chip;
         struct fixture f;
         fixture_init(&f, chip, agx3_chips[i].arch, 0);
         if (vc)
            f.dev.dev.params.features |=
               DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION;

         uint8_t strong_dev[AGX3_CDM_BARRIER_SIZE];
         uint8_t strong_mem[AGX3_CDM_BARRIER_SIZE];
         assert(hk_cdm_pack_visibility_flush(&f.dev, false, strong_dev));
         assert(hk_cdm_pack_visibility_flush(&f.dev, true, strong_mem));
         const bool expect_mem =
            hk_cdm_visible_completion(&f.dev) ||
            agx_chip_indirect_geometry_flush(chip);

         f.cs.current = f.stream + 64;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.query_copy_end = f.cs.current;
         f.cs.strong_flush_end = NULL;
         f.cs.memory_flush_end = NULL;
         f.cs.stats.cmds = 2;
         f.cs.stats.flushes = 0;
         f.cs.pre_gfx_needs_end_flush = true;

         /* Pure-query-reset classifier must reject streams with pending
          * weak pre_gfx writes. */
         f.cs.query_access = true;
         f.cs.stats.query_reset_dispatches = 2;
         f.cs.stats.query_reset_queries = 4;
         assert(!hk_cs_is_pure_query_reset(&f.cs));
         f.cs.query_access = false;

         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(!f.cs.pre_gfx_needs_end_flush);
         assert(f.cs.query_copy_end == NULL);
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.weak_barrier_end == NULL);
         assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);
         assert(memcmp((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE,
                       expect_mem ? strong_mem : strong_dev,
                       AGX3_CDM_BARRIER_SIZE) == 0);

         /* G15 indirect-groups flush must also upgrade pending weak pre_gfx
          * outputs to wide visibility (0x600215fe) before an indirect launch. */
         if (agx_chip_indirect_geometry_flush(chip)) {
            f.cs.current = f.stream + 128;
            f.cs.weak_barrier_end = f.cs.current;
            f.cs.strong_flush_end = NULL;
            f.cs.memory_flush_end = NULL;
            f.cs.stats.cmds = 3;
            f.cs.stats.flushes = 0;
            f.cs.pre_gfx_needs_end_flush = true;

            /* A plain device-scoped flush on G15 must NOT clear
             * pre_gfx_needs_end_flush prematurely. */
            hk_cdm_visibility_flush(&f.dev, &f.cs, false);
            assert(f.cs.pre_gfx_needs_end_flush);
            assert(f.cs.memory_flush_end == NULL);

            hk_g17p_ensure_indirect_groups_flush(&f.cmd, &f.cs, false);
            assert(!f.cs.pre_gfx_needs_end_flush);
            assert(f.cs.memory_flush_end == f.cs.current);
            assert(memcmp((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE,
                          strong_mem, AGX3_CDM_BARRIER_SIZE) == 0);
         }

         /* Merging cs b into a must propagate pre_gfx_needs_end_flush and
          * clear query_copy_end. */
         uint8_t stream_b[256] = {0};
         struct hk_cs cs_b = {
            .cmd = &f.cmd,
            .type = HK_CS_CDM,
            .start = stream_b,
            .current = stream_b + 32,
            .end = stream_b + sizeof(stream_b),
            .weak_barrier_end = stream_b + 32,
            .pre_gfx_needs_end_flush = true,
            .stats = {.cmds = 1},
         };
         f.cs.current = f.stream + 192;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.strong_flush_end = NULL;
         f.cs.memory_flush_end = NULL;
         f.cs.query_copy_end = f.cs.current;
         f.cs.pre_gfx_needs_end_flush = false;
         assert(hk_cs_merge_cdm(&f.cs, &cs_b));
         assert(f.cs.pre_gfx_needs_end_flush);
         assert(f.cs.query_copy_end == NULL);

         fixture_fini(&f);
      }
   }

   /* 3. AGX2 compute DGC prep deferral + mandatory flush before non-DGC app
    *    compute launch (mutation guard against dropping flush_dgc_prep). */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      struct agx_cdm_launch_word_0_packed launch = {0};

      /* Two back-to-back DGC prep launches defer their flush on AGX2. */
      f.cmd.state.dgc_prep_recording = true;
      hk_dispatch_with_usc_launch(&f.dev, &f.cs, launch, 0x1000, agx_1d(64),
                                  agx_workgroup(64, 1, 1), true);
      f.cs.pending_dgc_prep_flush = true;
      assert(f.cs.cdm_flush_pending);
      assert(f.cs.stats.flushes == 0);

      hk_dispatch_with_usc_launch(&f.dev, &f.cs, launch, 0x1000, agx_1d(64),
                                  agx_workgroup(64, 1, 1), true);
      assert(f.cs.cdm_flush_pending);
      assert(f.cs.pending_dgc_prep_flush);
      assert(f.cs.stats.flushes == 0);

      /* Transitioning to a non-DGC app compute launch MUST materialize a full
       * 0x1ff cache flush (not narrowed 0x170) before the consumer launches. */
      f.cmd.state.dgc_prep_recording = false;
      void *before_app = f.cs.current;
      hk_dispatch_with_usc_launch(&f.dev, &f.cs, launch, 0x2000, agx_1d(64),
                                  agx_workgroup(64, 1, 1), true);
      uint32_t *flush_word = (uint32_t *)before_app;
      assert(*flush_word == barrier_record(0x1ffu));
      assert(!f.cs.pending_dgc_prep_flush);
      assert(f.cs.stats.flushes == 1);

      /* AGX2 pre_gfx DGC prep launch defers when dgc_prep_recording is active. */
      struct hk_cs pre = {
         .cmd = &f.cmd,
         .type = HK_CS_CDM,
         .start = alt_chunk,
         .current = alt_chunk,
         .end = alt_chunk + sizeof(alt_chunk),
      };
      f.cmd.current_cs.pre_gfx = &pre;
      f.cmd.state.dgc_prep_recording = true;
      hk_dispatch_with_usc_launch(&f.dev, &pre, launch, 0x3000, agx_1d(64),
                                  agx_workgroup(64, 1, 1), true);
      assert(pre.cdm_flush_pending);
      assert(pre.stats.flushes == 0);
      f.cmd.state.dgc_prep_recording = false;
      hk_cdm_end_stream_flush(&f.cmd, &pre);
      assert(pre.stats.flushes == 1);
      assert(*((uint32_t *)pre.current - 1) == barrier_record(0x1ffu));

      fixture_fini(&f);
   }
}

static void
test_agx3_pure_buffer_xfer_bindless_indirect_and_clean_barriers(void)
{
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 ind = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const VkAccessFlags2 xw = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const VkAccessFlags2 xr = VK_ACCESS_2_TRANSFER_READ_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 mr = VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 ir = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;

   uint64_t va_a = UINT64_C(0x91000000);
   uint64_t va_b = UINT64_C(0x92000000);
   uint64_t va_c = UINT64_C(0x93000000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   while (hk_sync_image_bloom(va_b) & bloom_a)
      va_b += UINT64_C(0x10000);
   const uint64_t bloom_b = hk_sync_image_bloom(va_b);
   while (hk_sync_image_bloom(va_c) & (bloom_a | bloom_b))
      va_c += UINT64_C(0x10000);

   struct hk_image img_a = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_a}},
   };
   struct hk_image img_b = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };
   struct hk_image img_c = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_c}},
   };
   struct hk_image img_alias = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .create_flags = VK_IMAGE_CREATE_ALIAS_BIT,
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(alias_copy_chips); ++c) {
      struct fixture f;

      /* 1. Pure-buffer copy + COPY->COMPUTE (SHADER_READ or MEMORY_READ) +
       *    bindless/UAB/descriptor-buffer optimal-image writer (UINT64_MAX)
       *    stays weak when no prior image writes or linear aliases exist,
       *    and still flushes on descriptor-buffer reads or prior image writes. */
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      record_memory_barrier(&f, copy, xw, comp, mr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(f.cs.pending_memory_read_flush);

      f.cmd.linear_img_deferred_ro_tex = false;
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       UINT64_MAX, UINT64_MAX);
      emit_native_launch(&f);
      assert(f.cs.stats.flushes == 0);
      assert(f.cmd.linear_img_deferred_ro_tex);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cmd.state.cs.cdm_stream_optimal_images_only);
      assert(f.cmd.state.cs.cdm_dirty_img_bloom == UINT64_MAX);
      assert(f.cs.pending_opt_img_alias_flush);

      /* Descriptor-buffer active still materializes pending_memory_read_flush. */
      f.cmd.state.cs.descriptors.buffer_active = 1;
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       UINT64_MAX, UINT64_MAX);
      assert(f.cs.stats.flushes == 1);
      f.cmd.state.cs.descriptors.buffer_active = 0;
      alias_copy_fixture_fini(&f);

      /* 2. Unpublished pure-buffer transfer + pure COMPUTE -> COMPUTE barrier
       *    skips xfer_blocks_weak, preserves transfer tracking, and arms late
       *    linear-image alias patching. */
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      emit_native_launch(&f);
      assert(f.cs.has_unflushed_xfer_write);
      assert(f.cs.has_unflushed_xfer_buffer_only);
      assert(!f.cs.pending_xfer_visibility_flush);
      f.cmd.linear_img_deferred_ro_tex = false;
      const uint32_t *weak_tail = (uint32_t *)f.cs.current - 1;
      record_memory_barrier(&f, comp, sw, comp, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.has_unflushed_xfer_write);
      assert(f.cs.has_unflushed_xfer_buffer_only);
      assert(f.cmd.linear_img_deferred_ro_tex);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 1);
      hk_cmd_buffer_patch_alias_sites(&f.cmd);
      assert(*weak_tail == f.dev.host_alias.flush_word);
      p_atomic_set(&f.dev.live_linear_image_buffer_aliases, 0);
      alias_copy_fixture_fini(&f);

      /* 3. Pure-buffer global-store transfer + COPY -> DRAW_INDIRECT stays
       *    weak for INDIRECT_GLOBAL on agx_chip_cdm_indirect_arg_weak() chips
       *    and fails closed on every hazard. */
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      record_memory_barrier(&f, copy, xw, ind, ir);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(hk_agx3_indirect_xfer_can_stay_weak(
                &f.dev, &f.cmd, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL) ==
             (agx_chip_cdm_indirect_arg_weak(f.dev.dev.chip) &&
              !agx_chip_indirect_geometry_flush(f.dev.dev.chip)));
      assert(!hk_agx3_indirect_xfer_can_stay_weak(
         &f.dev, &f.cmd, &f.cs, UINT64_C(0x1000), AGX_CDM_MODE_INDIRECT_GLOBAL));
      assert(!hk_agx3_indirect_xfer_can_stay_weak(
         &f.dev, &f.cmd, &f.cs, 0, AGX_CDM_MODE_INDIRECT_LOCAL));
      f.cs.pending_xfer_chain = true;
      assert(!hk_agx3_indirect_xfer_can_stay_weak(
         &f.dev, &f.cmd, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
      f.cs.pending_xfer_chain = false;
      f.cs.has_unflushed_sparse_xfer_dst = true;
      assert(!hk_agx3_indirect_xfer_can_stay_weak(
         &f.dev, &f.cmd, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
      f.cs.has_unflushed_sparse_xfer_dst = false;
      f.cs.has_unflushed_xfer_image_write = true;
      assert(!hk_agx3_indirect_xfer_can_stay_weak(
         &f.dev, &f.cmd, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
      f.cs.has_unflushed_xfer_image_write = false;
      f.cs.as_build = true;
      assert(!hk_agx3_indirect_xfer_can_stay_weak(
         &f.dev, &f.cmd, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
      f.cs.as_build = false;
      p_atomic_set(&f.dev.alias_live, 1);
      assert(!hk_agx3_indirect_xfer_can_stay_weak(
         &f.dev, &f.cmd, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
      p_atomic_set(&f.dev.alias_live, 0);
      alias_copy_fixture_fini(&f);

      /* 4. Pure-buffer copy + clean TRANSFER_SRC_OPTIMAL / UNDEFINED->TRANSFER_DST
       *    image transitions stay deferred, even on an optimal-image stream. */
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      const VkImageMemoryBarrier2 clean_ibs[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = copy,
            .srcAccessMask = 0,
            .dstStageMask = copy,
            .dstAccessMask = xr,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&img_b),
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = copy,
            .srcAccessMask = 0,
            .dstStageMask = copy,
            .dstAccessMask = xw,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&img_c),
         },
      };
      const VkDependencyInfo clean_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = clean_ibs,
      };
      f.cmd.linear_img_deferred_ro_tex = false;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &clean_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(f.cmd.linear_img_deferred_ro_tex);
      alias_copy_fixture_fini(&f);

      /* 5. Standalone TRANSFER -> COMPUTE barrier on a compute-only stream
       *    (!xfer_active_in_cs) and COPY -> COPY while copy_pending stays open
       *    without emitted transfers keep weak ordering. */
      alias_copy_fixture_init(&f, alias_copy_chips[c].chip,
                              alias_copy_chips[c].gen,
                              alias_copy_chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      const VkImageMemoryBarrier2 xfer_clean_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = copy,
         .srcAccessMask = xw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_b),
      };
      const VkDependencyInfo xfer_clean_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &xfer_clean_ib,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &xfer_clean_dep);
      assert(f.cs.stats.flushes == 0);

      /* Unemitted copy_pending kept open across COPY -> COPY also stays weak. */
      f.cmd.copy_pending.batch.count = 1;
      f.cmd.copy_pending.crossed_barrier = false;
      record_memory_barrier(&f, copy, xw, copy, xr);
      assert(f.cmd.copy_pending.batch.count == 1);
      assert(f.cmd.copy_pending.crossed_barrier);
      assert(f.cs.stats.flushes == 0);
      f.cmd.copy_pending.batch.count = 0;
      f.cmd.copy_pending.crossed_barrier = false;
      alias_copy_fixture_fini(&f);
   }

   /* Negative fail-closed checks on G16G + G15 indirect check. */
   {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G15G, 15, 2, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      record_memory_barrier(&f, copy, xw, ind, ir);
      assert(!hk_agx3_indirect_xfer_can_stay_weak(
         &f.dev, &f.cmd, &f.cs, 0, AGX_CDM_MODE_INDIRECT_GLOBAL));
      alias_copy_fixture_fini(&f);
   }

   for (unsigned neg = 0; neg < 6; ++neg) {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 2, 0);
      if (neg < 3) {
         /* Unpublished image/sparse/pending-non-global transfer still blocks
          * COMPUTE -> COMPUTE weak ordering. */
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = neg == 0 ? bloom_a : 0;
         record_copy(&f, true, true);
         if (neg == 1)
            f.cs.has_unflushed_sparse_xfer_dst = true;
         else if (neg == 2)
            f.cs.pending_xfer_visibility_flush = true;
         emit_native_launch(&f);
         record_memory_barrier(&f, comp, sw, comp, sr);
         assert(f.cs.stats.flushes == 1);
      } else {
         /* Dirty image, ALIAS_BIT image, or image transfer fails closed on
          * TRANSFER_SRC_OPTIMAL coherent-xfer barrier. */
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, bloom_a, bloom_a);
         emit_native_launch(&f);
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = neg == 5 ? bloom_b : 0;
         record_copy(&f, true, true);
         const VkImageMemoryBarrier2 ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = copy,
            .srcAccessMask = 0,
            .dstStageMask = copy,
            .dstAccessMask = xr,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(neg == 3 ? &img_a
                                        : neg == 4 ? &img_alias
                                                   : &img_c),
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib,
         };
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
         assert(f.cs.stats.flushes == 1);
      }
      alias_copy_fixture_fini(&f);
   }
}

/* Per-stream & per-launch RO-shadow buffer write scoping:
 * - Unrelated compute launches (read-only, optimal-image-only, descriptor-only
 *   non-sparse SSBO, non-buffer-writing libagx helpers) leave
 *   cs->may_write_ro_shadow_buf == false so CmdSetEvent2 (all dynamic AGX3
 *   chips) and G18G EndCommandBuffer do NOT emit FLUSH_MEMORY or tag
 *   HK_ALIAS_SITE_RO_SHADOW even when dev->ro_shadow_writable_live > 0.
 * - Actual producer hazards (BDA/physical writes, sparse-residency writable
 *   descriptor or push sets, UAB sets, descriptor buffers, AS build, ray
 *   traversal, buffer-writing libagx helpers) set may_write_ro_shadow_buf ==
 *   true so CmdSetEvent2 and G18G EndCommandBuffer emit FLUSH_MEMORY (when
 *   ro_shadow_writable_live > 0) or record+patch HK_ALIAS_SITE_RO_SHADOW
 *   (when ro_shadow_writable_live transitions 0 -> 1 later), while keeping
 *   untagged full alias_live patch sites intact.
 * - hk_cs_merge_cdm_until() preserves may_write_ro_shadow_buf across inline
 *   and linked merges until cleared by a memory-scoped flush. */
static void
test_ro_shadow_per_stream_scoping_and_soundness(void)
{
   struct fixture f;

   /* 1. hk_compute_launch_may_write_ro_shadow_buf() precision + fail-closed. */
   alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
   struct hk_shader s = {0};
   struct hk_api_shader api = {0};
   struct hk_descriptor_set set0 = {0};
   struct hk_push_descriptor_set push0 = {0};

   /* 1a. Read-only shader never writes an RO-shadow buffer, even with BDA,
    *     UAB, descriptor buffers, or sparse sets bound. */
   s.info.stage = MESA_SHADER_COMPUTE;
   s.info.writes_external_memory = false;
   api.cover_no_physical_writes = false;
   f.cmd.state.cs.descriptors.buffer_active = 1;
   f.cmd.state.cs.descriptors.uab_sets_mask = 1;
   f.cmd.state.cs.descriptors.bound_sets_mask = 1;
   f.cmd.state.cs.descriptors.sets[0] = &set0;
   set0.has_sparse_residency_writable_buf = true;
   assert(!hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));

   /* 1b. Optimal-image-only shader never writes a buffer, even with BDA,
    *     UAB, descriptor buffers, or sparse sets bound. */
   s.info.writes_external_memory = true;
   s.info.writes_optimal_images_only = true;
   assert(!hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));

   /* 1c. Descriptor-only non-sparse SSBO shader stays false when no sparse
    *     writable buffer, UAB, descriptor buffer, AS build, or RT is active. */
   s.info.writes_optimal_images_only = false;
   api.cover_no_physical_writes = true;
   f.cmd.state.cs.descriptors.buffer_active = 0;
   f.cmd.state.cs.descriptors.uab_sets_mask = 0;
   set0.has_sparse_residency_writable_buf = false;
   f.cmd.state.cs.descriptors.push_active = 1;
   f.cmd.state.cs.descriptors.push[0] = &push0;
   push0.has_sparse_residency_writable_buf = false;
   assert(!hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));

   /* 1d. BDA / physical write (!cover_no_physical_writes or NULL api) fails closed. */
   api.cover_no_physical_writes = false;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, NULL));
   api.cover_no_physical_writes = true;

   /* 1e. Bound descriptor set with sparse-residency writable buffer -> true. */
   set0.has_sparse_residency_writable_buf = true;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   set0.has_sparse_residency_writable_buf = false;

   /* 1f. Push descriptor set with sparse-residency writable buffer -> true. */
   push0.has_sparse_residency_writable_buf = true;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   push0.has_sparse_residency_writable_buf = false;

   /* 1g. UAB set bound -> fail closed (true). */
   f.cmd.state.cs.descriptors.uab_sets_mask = 1;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   f.cmd.state.cs.descriptors.uab_sets_mask = 0;

   /* 1h. Descriptor buffer bound -> fail closed (true). */
   f.cmd.state.cs.descriptors.buffer_active = 1;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   f.cmd.state.cs.descriptors.buffer_active = 0;

   /* 1i. AS build recording or ray traversal -> fail closed (true). */
   f.cmd.state.as_build_recording = true;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   f.cmd.state.as_build_recording = false;
   s.b.info.uses_ray_traversal = true;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   s.b.info.uses_ray_traversal = false;

   /* 1j. Non-compute internal graphics stages fail closed on memory/XFB writes. */
   s.info.stage = MESA_SHADER_VERTEX;
   s.info.writes_external_memory = false;
   f.cmd.state.gfx.xfb_enabled = false;
   assert(!hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   f.cmd.state.gfx.xfb_enabled = true;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   f.cmd.state.gfx.xfb_enabled = false;
   s.info.writes_external_memory = true;
   assert(hk_compute_launch_may_write_ro_shadow_buf(&f.cmd, &s, &api));
   s.info.stage = MESA_SHADER_COMPUTE;

   /* 1k. hk_libagx_may_write_ro_shadow_buf() allowlist + fail-closed default. */
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_RESET_QUERY_0));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_BUILD_INDIRECT_VDM));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_G18_NOOP));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_DGC_SELECT_ACTIONS));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_BUILD_DGC_VDM_BATCH));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_FAST_CLEAR_0));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_COPY_IMAGE_0));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_AGX3_DECOMPRESS_0));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_COPY_TIMESTAMPS));
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_COPY_XFB_COUNTERS));
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_AGX3_AS_COPY));
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd,
                                            LIBAGX_TRACE_RAYS_SELECT_LAUNCH));
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_GEN1_AS_COPY));
   /* Unknown / future helpers must fail closed to true. */
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_HELPER));
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_NUM_PROGRAMS));
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, (enum libagx_program)9999));
   /* Self-flushing transfer/query-copy/write helpers return false only on
    * soft-fault chips (agx_sparse_unmapped_alias), failing closed otherwise. */
   f.dev.dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_COPY_UINT4));
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_COPY_QUERY_0));
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_WRITE_U32S));
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_SOFT_FAULTS;
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_COPY_UINT4));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_COPY_QUERY_0));
   assert(!hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_WRITE_U32S));
   f.cmd.state.as_build_recording = true;
   assert(hk_libagx_may_write_ro_shadow_buf(&f.cmd, LIBAGX_BUILD_INDIRECT_VDM));
   f.cmd.state.as_build_recording = false;
   alias_copy_fixture_fini(&f);

   /* 2. hk_CmdSetEvent2 across ALL dynamic AGX3 chips (M5, G17P, G16G, G18G):
    *    - With ro_shadow_writable_live == 1: non-buffer-writing streams skip
    *      FLUSH_MEMORY and omit HK_ALIAS_SITE_RO_SHADOW (while preserving an
    *      untagged alias_live patch site); buffer-writing streams emit
    *      FLUSH_MEMORY and clear may_write_ro_shadow_buf.
    *    - With ro_shadow_writable_live == 0: buffer-writing streams tag
    *      HK_ALIAS_SITE_RO_SHADOW (upgraded by hk_submit_patch_ro_shadow_sites);
    *      non-buffer-writing streams leave has_ro_shadow_sites == false so
    *      hk_submit_patch_ro_shadow_sites leaves them weak, while full
    *      hk_submit_patch_alias_sites still upgrades them. */
   const struct {
      enum agx_chip chip;
      unsigned gen;
   } chips[] = {
      {AGX_CHIP_G17S, 17},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G18G, 18},
   };
   const VkMemoryBarrier2 ev_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo ev_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &ev_bar,
   };
   static uint8_t ev_stream_buf[0x8000];
   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      /* 2a. ro_shadow_writable_live == 1, may_write_ro_shadow_buf == false */
      alias_copy_fixture_init(&f, chips[ci].chip, chips[ci].gen, 4, 0);
      p_atomic_set(&f.dev.ro_shadow_writable_live, 1);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      struct hk_event ev = {.addr = 0x100000};
      vk_object_base_init(&f.dev.vk, &ev.base, VK_OBJECT_TYPE_EVENT);
      f.cmd.uploader.streams.map = ev_stream_buf;
      f.cmd.uploader.streams.base = UINT64_C(0x200000);
      f.cmd.uploader.streams.capacity = sizeof(ev_stream_buf);
      emit_native_launch(&f);
      uint32_t *ev_word = (uint32_t *)f.cs.current - 1;
      assert(!f.cs.may_write_ro_shadow_buf);
      f.cmd.vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(&f.cmd),
                      hk_event_to_handle(&ev), &ev_dep);
      f.cmd.vk.record_result = VK_SUCCESS;
      assert(f.cs.memory_flush_end != f.cs.current);
      assert(!f.cmd.has_ro_shadow_sites);
      assert(f.cs.alias_sites == 1);
      struct vk_command_buffer *ev_cmds[] = {&f.cmd.vk};
      hk_submit_patch_ro_shadow_sites(&f.dev, ev_cmds, 1);
      assert(*ev_word != f.dev.host_alias.flush_word);
      /* Full alias_live escalation still patches the site. */
      hk_submit_patch_alias_sites(&f.dev, ev_cmds, 1);
      assert(*ev_word == f.dev.host_alias.flush_word);
      list_del(&f.cs.node);
      destroy_all_control_streams(&f.cmd);
      alias_copy_fixture_fini(&f);

      /* 2b. ro_shadow_writable_live == 1, may_write_ro_shadow_buf == true */
      alias_copy_fixture_init(&f, chips[ci].chip, chips[ci].gen, 4, 0);
      p_atomic_set(&f.dev.ro_shadow_writable_live, 1);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      vk_object_base_init(&f.dev.vk, &ev.base, VK_OBJECT_TYPE_EVENT);
      f.cmd.uploader.streams.map = ev_stream_buf;
      f.cmd.uploader.streams.base = UINT64_C(0x200000);
      f.cmd.uploader.streams.capacity = sizeof(ev_stream_buf);
      emit_native_launch(&f);
      f.cs.may_write_ro_shadow_buf = true;
      f.cmd.vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(&f.cmd),
                      hk_event_to_handle(&ev), &ev_dep);
      f.cmd.vk.record_result = VK_SUCCESS;
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(!f.cs.may_write_ro_shadow_buf);
      assert(agx3_cmdstream_load_le32((uint8_t *)f.cs.current -
                                      AGX3_CDM_BARRIER_SIZE) ==
             f.dev.host_alias.flush_word);
      list_del(&f.cs.node);
      destroy_all_control_streams(&f.cmd);
      alias_copy_fixture_fini(&f);

      /* 2c. ro_shadow_writable_live == 0, may_write_ro_shadow_buf == true ->
       *     records HK_ALIAS_SITE_RO_SHADOW and patches when
       *     hk_submit_patch_ro_shadow_sites() runs. */
      alias_copy_fixture_init(&f, chips[ci].chip, chips[ci].gen, 4, 0);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      vk_object_base_init(&f.dev.vk, &ev.base, VK_OBJECT_TYPE_EVENT);
      f.cmd.uploader.streams.map = ev_stream_buf;
      f.cmd.uploader.streams.base = UINT64_C(0x200000);
      f.cmd.uploader.streams.capacity = sizeof(ev_stream_buf);
      emit_native_launch(&f);
      ev_word = (uint32_t *)f.cs.current - 1;
      f.cs.may_write_ro_shadow_buf = true;
      f.cmd.vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
      hk_CmdSetEvent2(hk_cmd_buffer_to_handle(&f.cmd),
                      hk_event_to_handle(&ev), &ev_dep);
      f.cmd.vk.record_result = VK_SUCCESS;
      assert(f.cs.memory_flush_end != f.cs.current);
      assert(f.cmd.has_ro_shadow_sites);
      ev_cmds[0] = &f.cmd.vk;
      hk_submit_patch_ro_shadow_sites(&f.dev, ev_cmds, 1);
      assert(*ev_word == f.dev.host_alias.flush_word);
      list_del(&f.cs.node);
      destroy_all_control_streams(&f.cmd);
      alias_copy_fixture_fini(&f);
   }

   /* 3. hk_EndCommandBuffer on G18G:
    *    - With ro_shadow_writable_live == 1 and may_write_ro_shadow_buf ==
    *      false: stream ends WITHOUT FLUSH_MEMORY and WITHOUT
    *      HK_ALIAS_SITE_RO_SHADOW!
    *    - With ro_shadow_writable_live == 1 and may_write_ro_shadow_buf ==
    *      true: stream ends WITH FLUSH_MEMORY!
    *    - With ro_shadow_writable_live == 0 and may_write_ro_shadow_buf ==
    *      true: records HK_ALIAS_SITE_RO_SHADOW and late-patches to
    *      FLUSH_MEMORY! */
   for (unsigned mode = 0; mode < 3; ++mode) {
      alias_copy_fixture_init(&f, AGX_CHIP_G18G, 18, 4, 0);
      f.dev.host_alias.flush_word = memory_flush_record(&f);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      u_rwlock_init(&f.dev.host_alias.patch_lock);
      list_inithead(&f.dev.host_alias.cmd_buffers);
      list_inithead(&f.cmd.alias_link);
      list_inithead(&f.cmd.uploader.main.bos);
      list_inithead(&f.cmd.uploader.usc.bos);
      list_inithead(&f.cmd.uploader.root.bos);
      list_inithead(&f.cmd.vdm_allocations);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
      p_atomic_set(&f.dev.ro_shadow_writable_live, mode == 2 ? 0 : 1);

      emit_native_launch(&f);
      f.cs.strong_flush_end = f.cs.current;
      f.cs.memory_flush_end = NULL;
      uint32_t *tail_word = (uint32_t *)f.cs.current - 1;
      f.cs.may_write_ro_shadow_buf = (mode != 0);

      assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&f.cmd)) ==
             VK_SUCCESS);
      if (mode == 0) {
         assert(!f.cs.ends_with_memory_flush);
         assert(*tail_word != f.dev.host_alias.flush_word);
         assert(!f.cmd.has_ro_shadow_sites);
         assert(f.cmd.alias_sites.size > 0);
         struct vk_command_buffer *g18_cmds[] = {&f.cmd.vk};
         hk_submit_patch_ro_shadow_sites(&f.dev, g18_cmds, 1);
         assert(*tail_word != f.dev.host_alias.flush_word);
         hk_cmd_buffer_patch_alias_sites(&f.cmd);
         assert(*tail_word == f.dev.host_alias.flush_word);
      } else if (mode == 1) {
         assert(f.cs.ends_with_memory_flush);
         assert(*tail_word == f.dev.host_alias.flush_word);
      } else {
         assert(!f.cs.ends_with_memory_flush);
         assert(*tail_word != f.dev.host_alias.flush_word);
         assert(f.cmd.has_ro_shadow_sites);
         struct vk_command_buffer *g18_cmds[] = {&f.cmd.vk};
         hk_submit_patch_ro_shadow_sites(&f.dev, g18_cmds, 1);
         assert(*tail_word == f.dev.host_alias.flush_word);
      }
      if (p_atomic_read(&f.cmd.alias_registered)) {
         list_del(&f.cmd.alias_link);
         p_atomic_set(&f.cmd.alias_registered, 0);
      }
      list_del(&f.cs.node);
      u_rwlock_destroy(&f.dev.host_alias.patch_lock);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      alias_copy_fixture_fini(&f);
   }

   /* 4. hk_cs_merge_cdm_until() preserves may_write_ro_shadow_buf across
    *    merged streams unless the merged tail ends in a memory flush. */
   {
      uint8_t buf_a[0x1000], buf_b[0x1000];
      alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
      list_inithead(&f.cmd.control_streams);
      struct hk_cs *a = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
      struct hk_cs *b = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
      a->may_write_ro_shadow_buf = true;
      b->may_write_ro_shadow_buf = false;
      b->memory_flush_end = NULL;
      hk_cs_merge_cdm_until(a, b, b->current);
      assert(a->may_write_ro_shadow_buf);
      destroy_all_control_streams(&f.cmd);
      alias_copy_fixture_fini(&f);

      alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
      list_inithead(&f.cmd.control_streams);
      a = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
      b = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
      a->may_write_ro_shadow_buf = true;
      b->may_write_ro_shadow_buf = false;
      b->memory_flush_end = b->current;
      hk_cs_merge_cdm_until(a, b, b->current);
      assert(!a->may_write_ro_shadow_buf);
      destroy_all_control_streams(&f.cmd);
      alias_copy_fixture_fini(&f);
   }

   /* 5. hk_flush_pending_indirect() preserves per-entry may_write_ro_shadow_buf
    *    across pre-batch memory-scoped flushes (G15 indirect-geometry flush in
    *    hk_flush_pending_indirect(), and intervening memory-scoped flushes on
    *    G16G/G17P while a batch is queued) without over-marking read-only
    *    queued indirect launches. */
   {
      const struct {
         enum agx_chip chip;
         unsigned gen;
      } g15_chips[] = {
         {AGX_CHIP_G15G, 15},
         {AGX_CHIP_G15S, 15},
         {AGX_CHIP_G15C, 15},
      };
      for (unsigned ci = 0; ci < ARRAY_SIZE(g15_chips); ++ci) {
         struct agx3_cdm_direct_template_sources sources;
         assert(agx3_cdm_direct_template_sources_compute(true, false, false,
                                                         &sources));
         struct agx3_compute_program main_prog, helper_prog;
         struct agx3_g17p_native_compute_program_desc desc = {
            .chip = g15_chips[ci].chip,
            .program_va = UINT64_C(0x100000b0000),
            .shader_va = UINT64_C(0x10000000100),
            .launch_sources = sources,
         };
         assert(agx3_g17p_native_compute_program_bind(&desc, &main_prog));
         assert(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                         &desc.launch_sources));
         desc.program_va = UINT64_C(0x100000c0000);
         assert(agx3_g17p_native_compute_program_bind(&desc, &helper_prog));

         /* 5a & 5b: writable queued indirect launch -> CmdSetEvent2 records
          * HK_ALIAS_SITE_RO_SHADOW (live==0) or emits FLUSH_MEMORY (live==1). */
         for (unsigned live = 0; live < 2; ++live) {
            alias_copy_fixture_init(&f, g15_chips[ci].chip, g15_chips[ci].gen,
                                    4, 0);
            f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
            p_atomic_set(&f.dev.ro_shadow_writable_live, live);
            f.dev.host_alias.flush_word = memory_flush_record(&f);
            struct hk_event ev = {.addr = 0x100000};
            vk_object_base_init(&f.dev.vk, &ev.base, VK_OBJECT_TYPE_EVENT);
            f.cmd.uploader.streams.map = ev_stream_buf;
            f.cmd.uploader.streams.base = UINT64_C(0x200000);
            f.cmd.uploader.streams.capacity = sizeof(ev_stream_buf);

            assert(hk_g17p_append_indirect_helper(&f.cmd, &f.cs, &helper_prog));
            uint8_t *after_helper = f.cs.current;
            struct hk_g17p_pending_indirect *entry = hk_g17p_queue_indirect(
               &f.cs, &main_prog, UINT64_C(0x100001014c0), true);
            entry->may_write_ro_shadow_buf = true;
            f.cs.may_write_ro_shadow_buf = true;
            f.cs.stats.cmds = 1;

            /* Flush with VK_SUCCESS so the G15 pre-batch flush and mode-2
             * indirect launch actually emit, then verify may_write_ro_shadow_buf
             * is restored before hk_CmdSetEvent2() consumes it. */
            hk_flush_pending_indirect(&f.cmd, &f.cs);
            assert(!f.cs.pending_indirect.size);
            assert((uint8_t *)f.cs.current > after_helper);
            assert(*((uint32_t *)after_helper - 1) ==
                   f.dev.host_alias.flush_word);
            assert(f.cs.may_write_ro_shadow_buf);

            f.cmd.vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
            hk_CmdSetEvent2(hk_cmd_buffer_to_handle(&f.cmd),
                            hk_event_to_handle(&ev), &ev_dep);
            f.cmd.vk.record_result = VK_SUCCESS;
            uint32_t *ev_word = (uint32_t *)f.cs.current - 1;
            if (live) {
               assert(f.cs.memory_flush_end == f.cs.current);
               assert(!f.cs.may_write_ro_shadow_buf);
               assert(*ev_word == f.dev.host_alias.flush_word);
            } else {
               assert(f.cs.may_write_ro_shadow_buf);
               assert(f.cs.memory_flush_end != f.cs.current);
               assert(f.cmd.has_ro_shadow_sites);
               struct vk_command_buffer *ev_cmds[] = {&f.cmd.vk};
               hk_submit_patch_ro_shadow_sites(&f.dev, ev_cmds, 1);
               assert(*ev_word == f.dev.host_alias.flush_word);
            }
            util_dynarray_fini(&f.cs.pending_indirect);
            list_del(&f.cs.node);
            destroy_all_control_streams(&f.cmd);
            alias_copy_fixture_fini(&f);
         }

         /* 5c: non-RO-shadow-writing queued indirect launch on G15 stays clean
          * after the pre-batch flush clears prior may_write_ro_shadow_buf. */
         alias_copy_fixture_init(&f, g15_chips[ci].chip, g15_chips[ci].gen, 4,
                                 0);
         f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
         p_atomic_set(&f.dev.ro_shadow_writable_live, 1);
         f.dev.host_alias.flush_word = memory_flush_record(&f);
         struct hk_event ev = {.addr = 0x100000};
         vk_object_base_init(&f.dev.vk, &ev.base, VK_OBJECT_TYPE_EVENT);
         f.cmd.uploader.streams.map = ev_stream_buf;
         f.cmd.uploader.streams.base = UINT64_C(0x200000);
         f.cmd.uploader.streams.capacity = sizeof(ev_stream_buf);

         assert(hk_g17p_append_indirect_helper(&f.cmd, &f.cs, &helper_prog));
         uint8_t *after_helper = f.cs.current;
         struct hk_g17p_pending_indirect *ro_entry = hk_g17p_queue_indirect(
            &f.cs, &main_prog, UINT64_C(0x100001014c0), true);
         assert(!ro_entry->may_write_ro_shadow_buf);
         f.cs.may_write_ro_shadow_buf = true;
         f.cs.stats.cmds = 1;

         hk_flush_pending_indirect(&f.cmd, &f.cs);
         assert(!f.cs.pending_indirect.size);
         assert((uint8_t *)f.cs.current > after_helper);
         assert(*((uint32_t *)after_helper - 1) == f.dev.host_alias.flush_word);
         assert(!f.cs.may_write_ro_shadow_buf);

         f.cmd.vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
         hk_CmdSetEvent2(hk_cmd_buffer_to_handle(&f.cmd),
                         hk_event_to_handle(&ev), &ev_dep);
         f.cmd.vk.record_result = VK_SUCCESS;
         assert(!f.cs.may_write_ro_shadow_buf);
         assert(f.cs.memory_flush_end != f.cs.current);
         assert(!f.cmd.has_ro_shadow_sites);
         util_dynarray_fini(&f.cs.pending_indirect);
         list_del(&f.cs.node);
         destroy_all_control_streams(&f.cmd);
         alias_copy_fixture_fini(&f);
      }

      /* 5d: G16G/G17P intervening memory-scoped flush while queued, plus
       * as_build_recording fail-closed propagation in hk_g17p_queue_indirect. */
      const struct {
         enum agx_chip chip;
         unsigned gen;
      } non_g15_chips[] = {
         {AGX_CHIP_G16G, 16},
         {AGX_CHIP_G17P, 17},
      };
      for (unsigned ci = 0; ci < ARRAY_SIZE(non_g15_chips); ++ci) {
         struct agx3_cdm_direct_template_sources sources;
         assert(agx3_cdm_direct_template_sources_compute(true, false, false,
                                                         &sources));
         struct agx3_compute_program main_prog;
         struct agx3_g17p_native_compute_program_desc desc = {
            .chip = non_g15_chips[ci].chip,
            .program_va = UINT64_C(0x100000b0000),
            .shader_va = UINT64_C(0x10000000100),
            .launch_sources = sources,
         };
         assert(agx3_g17p_native_compute_program_bind(&desc, &main_prog));

         for (unsigned as_mode = 0; as_mode < 2; ++as_mode) {
            alias_copy_fixture_init(&f, non_g15_chips[ci].chip,
                                    non_g15_chips[ci].gen, 4, 0);
            f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
            emit_native_launch(&f);
            f.cmd.state.as_build_recording = (as_mode == 1);
            struct hk_g17p_pending_indirect *entry = hk_g17p_queue_indirect(
               &f.cs, &main_prog, UINT64_C(0x100001014c0), true);
            if (as_mode == 1)
               assert(entry->may_write_ro_shadow_buf);
            else
               entry->may_write_ro_shadow_buf = true;
            f.cmd.state.as_build_recording = false;
            f.cs.may_write_ro_shadow_buf = true;

            /* Intervening memory-scoped flush clears the stream flag before
             * the queued indirect launches are emitted. */
            hk_cdm_visibility_flush(&f.dev, &f.cs, true);
            assert(!f.cs.may_write_ro_shadow_buf);

            hk_flush_pending_indirect(&f.cmd, &f.cs);
            assert(!f.cs.pending_indirect.size);
            assert(f.cs.may_write_ro_shadow_buf);
            util_dynarray_fini(&f.cs.pending_indirect);
            list_del(&f.cs.node);
            destroy_all_control_streams(&f.cmd);
            alias_copy_fixture_fini(&f);
         }
      }
   }
}

static void
test_uab_set_isolation_and_coherent_xfer_barriers(void)
{
   struct hk_image img_a = {0}, img_b = {0}, img_c = {0};
   img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img_a.plane_count = 1;
   img_a.planes[0].addr = 0x210000000ULL;
   const uint64_t bloom_a = hk_sync_image_bloom(img_a.planes[0].addr);
   img_b = img_a;
   img_b.planes[0].addr = 0x220000000ULL;
   while (hk_sync_image_bloom(img_b.planes[0].addr) & bloom_a)
      img_b.planes[0].addr += 0x10000ULL;
   const uint64_t bloom_b = hk_sync_image_bloom(img_b.planes[0].addr);
   img_c = img_a;
   img_c.planes[0].addr = 0x230000000ULL;
   while (hk_sync_image_bloom(img_c.planes[0].addr) & (bloom_a | bloom_b))
      img_c.planes[0].addr += 0x10000ULL;
   const uint64_t bloom_c = hk_sync_image_bloom(img_c.planes[0].addr);
   assert(bloom_a != 0 && bloom_b != 0 && bloom_c != 0);
   assert((bloom_a & bloom_b) == 0 && (bloom_a & bloom_c) == 0 &&
          (bloom_b & bloom_c) == 0);

   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 fs = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkPipelineStageFlags2 pre =
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
   const VkPipelineStageFlags2 catt =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 vtx =
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 ssamp = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
   const VkAccessFlags2 sstor = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   const VkAccessFlags2 caw = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 xr = VK_ACCESS_2_TRANSFER_READ_BIT;
   const VkAccessFlags2 xw = VK_ACCESS_2_TRANSFER_WRITE_BIT;

   /* 1. Per-shader img_read_sets_mask / img_write_sets_mask isolates an
    *    unrelated bound UAB Set 0 from static Set 1 image blooms, and separates
    *    UAB read sets from static write sets. */
   {
      struct fixture f;
      alias_copy_fixture_init(&f, AGX_CHIP_G17S, 17, 4, 0);
      struct hk_descriptor_set_layout uab_layout = {
         .has_uab_cs_images = true,
      };
      struct hk_descriptor_set_layout static_layout = {
         .has_uab_cs_images = false,
      };
      struct hk_descriptor_set set0_uab = {
         .layout = &uab_layout,
         .cs_img_bloom = bloom_a,
         .cs_storage_img_bloom = bloom_a,
      };
      struct hk_descriptor_set set1_static = {
         .layout = &static_layout,
         .cs_img_bloom = bloom_b,
         .cs_storage_img_bloom = bloom_b,
      };
      f.cmd.state.cs.descriptors.bound_sets_mask =
         BITFIELD_BIT(0) | BITFIELD_BIT(1);
      f.cmd.state.cs.descriptors.sets[0] = &set0_uab;
      f.cmd.state.cs.descriptors.sets[1] = &set1_static;

      struct hk_shader s = {
         .info.stage = MESA_SHADER_COMPUTE,
         .info.img_read_sets_mask = BITFIELD_BIT(1),
         .info.img_write_sets_mask = BITFIELD_BIT(1),
      };
      uint64_t ab = 0, wb = 0;
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(ab == bloom_b && wb == bloom_b);

      /* Reads UAB Set 0 + writes static Set 1 -> ab fails closed, wb exact. */
      s.info.img_read_sets_mask = BITFIELD_BIT(0) | BITFIELD_BIT(1);
      s.info.img_write_sets_mask = BITFIELD_BIT(1);
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(ab == UINT64_MAX && wb == bloom_b);

      /* Negative: writes UAB Set 0 or unknown mask (0) -> wb fails closed. */
      s.info.img_write_sets_mask = BITFIELD_BIT(0);
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(ab == UINT64_MAX && wb == UINT64_MAX);

      s.info.img_read_sets_mask = 0;
      s.info.img_write_sets_mask = 0;
      hk_cs_compute_image_blooms(&f.cmd, &s, NULL, true, true, &ab, &wb);
      assert(ab == UINT64_MAX && wb == UINT64_MAX);
      alias_copy_fixture_fini(&f);
   }

   static const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G17S, 17, 4},
      {AGX_CHIP_G16G, 16, 2},
      {AGX_CHIP_G15S, 15, 2},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fixture f;

      /* 2. has_mem_bar narrowing: VkBufferMemoryBarrier2 + disjoint optimal
       *    image barrier does NOT poison pending_img_flush_bloom with dirty A
       *    (both pure_ssbo_weak and coherent_xfer), while VkMemoryBarrier2
       *    still arms pending_img_flush_bloom with dirty A. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      const VkBufferMemoryBarrier2 bb_comp = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      };
      const VkImageMemoryBarrier2 ib_disjoint = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_b),
      };
      const VkDependencyInfo dep_buf_disjoint = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_comp,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_disjoint,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                             &dep_buf_disjoint);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.pending_image_write_flush &&
             f.cs.pending_img_flush_bloom == 0);
      alias_copy_fixture_fini(&f);

      /* Coherent buffer xfer on a stream with dirty optimal image A: pure
       * VkBufferMemoryBarrier2 leaves A unpoisoned in pending_img_flush_bloom,
       * while VkMemoryBarrier2 arms pending_img_flush_bloom |= A. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      const VkBufferMemoryBarrier2 bb_xfer = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = copy,
         .srcAccessMask = xw,
         .dstStageMask = comp,
         .dstAccessMask = sr,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      };
      const VkDependencyInfo dep_xfer_buf = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb_xfer,
      };
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_xfer_buf);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush &&
             f.cs.pending_xfer_requires_global_store);
      assert(!f.cs.pending_image_write_flush &&
             f.cs.pending_img_flush_bloom == 0);

      /* Negative: VkMemoryBarrier2 DOES arm pending_img_flush_bloom |= A. */
      record_memory_barrier(&f, copy, xw, comp, sr);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_image_write_flush &&
             (f.cs.pending_img_flush_bloom & bloom_a) == bloom_a);
      alias_copy_fixture_fini(&f);

      /* 3. Visibility-only compute/gfx barrier (663c420b) on coherent pure
       *    buffer transfer stream stays deferred (via pure_ssbo_weak when
       *    srcStage excludes transfer, or via HK_COHERENT_XFER_ALLOW_VIS_ONLY
       *    when transfer is in srcStage or a prior deferrable xfer visibility
       *    barrier is pending), and fails closed on unflushed_avail, image
       *    xfer, sparse xfer, and VA aliasing. */
      const VkMemoryBarrier2 mb_vis = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = fs | comp | pre,
         .srcAccessMask = 0,
         .dstStageMask = fs | comp | pre,
         .dstAccessMask = sr | sw | ssamp | sstor,
      };
      const VkDependencyInfo dep_vis = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_vis,
      };
      const VkMemoryBarrier2 mb_vis_xfer = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = copy | fs | comp | pre,
         .srcAccessMask = 0,
         .dstStageMask = fs | comp | pre,
         .dstAccessMask = sr | sw | ssamp | sstor,
      };
      const VkDependencyInfo dep_vis_xfer = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_vis_xfer,
      };

      /* 3a: without transfer srcStage -> stays weak via pure_ssbo_weak. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_vis);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      alias_copy_fixture_fini(&f);

      /* 3b: with pending_xfer_visibility_flush (non-global-store) -> enters
       * coherent_xfer via HK_COHERENT_XFER_ALLOW_VIS_ONLY. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      f.cs.pending_xfer_visibility_flush = true;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_vis);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush &&
             f.cs.pending_xfer_requires_global_store);
      alias_copy_fixture_fini(&f);

      /* 3c: with transfer srcStage -> enters coherent_xfer via
       * HK_COHERENT_XFER_ALLOW_VIS_ONLY. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_vis_xfer);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush &&
             f.cs.pending_xfer_requires_global_store);
      alias_copy_fixture_fini(&f);

      for (unsigned neg = 0; neg < 4; ++neg) {
         alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                                 chips[c].clusters, 0);
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = neg == 1 ? bloom_a : 0;
         record_copy(&f, true, true);
         if (neg == 0)
            f.cs.unflushed_avail = true;
         else if (neg == 2)
            f.cs.has_unflushed_sparse_xfer_dst = true;
         else if (neg == 3)
            p_atomic_set(&f.dev.alias_live, 1);
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                                &dep_vis_xfer);
         assert(f.cs.stats.flushes == 1);
         p_atomic_set(&f.dev.alias_live, 0);
         alias_copy_fixture_fini(&f);
      }

      /* 4. Graphics-only producer barrier (e87335a1) on coherent pure-buffer
       *    transfer stream (before and after pending_xfer_visibility_flush)
       *    keeps weak ordering via non_cdm_src_only; dirty image and image
       *    transfer are rejected by non_cdm_src_only and flush when combined
       *    with a transfer source stage. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false, false,
                                       bloom_a, bloom_a);
      emit_native_launch(&f);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = 0;
      record_copy(&f, true, true);
      const VkImageMemoryBarrier2 ib_gfx_clean = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = fs | catt,
         .srcAccessMask = caw,
         .dstStageMask = fs | comp | pre,
         .dstAccessMask = sr | sw,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&img_b),
      };
      const VkDependencyInfo dep_gfx_clean = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ib_gfx_clean,
      };
      f.cs.app_dispatch_end = f.cs.current;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_gfx_clean);
      assert(f.cs.stats.flushes == 0 && f.cs.app_dispatch_end == NULL &&
             f.cmd.alias_sites.size > 0);
      record_memory_barrier(&f, copy, xw, comp, sr);
      assert(f.cs.stats.flushes == 0 && f.cs.pending_xfer_visibility_flush &&
             f.cs.pending_xfer_requires_global_store);
      f.cs.app_dispatch_end = f.cs.current;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_gfx_clean);
      assert(f.cs.stats.flushes == 0 && f.cs.app_dispatch_end == NULL);
      alias_copy_fixture_fini(&f);

      for (unsigned neg = 0; neg < 2; ++neg) {
         alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                                 chips[c].clusters, 0);
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, bloom_a, bloom_a);
         emit_native_launch(&f);
         f.cmd.sync.xfer_dst.img_bloom_known = true;
         f.cmd.sync.xfer_dst.img_bloom = neg == 1 ? bloom_c : 0;
         record_copy(&f, true, true);
         VkImageMemoryBarrier2 ib_bad = ib_gfx_clean;
         if (neg == 0)
            ib_bad.image = hk_image_to_handle(&img_a);
         const VkDependencyInfo dep_bad = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib_bad,
         };
         f.cs.app_dispatch_end = f.cs.current;
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_bad);
         /* non_cdm_src_only rejects dirty img_a and image xfer: */
         assert(f.cs.app_dispatch_end == f.cs.current &&
                f.cmd.alias_sites.size == 0);
         /* With transfer in srcStage/srcAccess/dstStage, both flush strongly: */
         ib_bad.srcStageMask |= copy;
         ib_bad.srcAccessMask |= xw;
         ib_bad.dstStageMask |= copy;
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_bad);
         assert(f.cs.stats.flushes == 1);
         alias_copy_fixture_fini(&f);
      }

      /* 5. Per-stream xfer_forgets_to_gfx (4019bdbb / 4ed57ada). */
      const VkMemoryBarrier2 mb_4019 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = pre | vtx | copy | comp | fs,
         .srcAccessMask = xw | sw,
         .dstStageMask = pre | vtx | copy | comp | fs,
         .dstAccessMask = sr | sw | xr | xw | ssamp | sstor,
      };
      const VkDependencyInfo dep_4019 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb_4019,
      };

      /* 5a: retired other stream in sync.xfer_any does not poison f.cs. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      struct hk_cs retired_cs = {
         .type = HK_CS_CDM,
         .sync.seq = 1,
      };
      f.cs.sync.seq = 2;
      f.cmd.sync.xfer_any = &retired_cs;
      f.cmd.sync.xfer_latest_cs = &retired_cs;
      emit_native_launch(&f);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_4019);
      assert(f.cs.stats.flushes == 0);
      alias_copy_fixture_fini(&f);

      /* 5b: current stream flushed its earlier transfer via strong flush, then
       *     ran a pure-SSBO compute dispatch -> 4019bdbb stays weak. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = bloom_a;
      record_copy(&f, true, false);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(f.cs.stats.flushes == 1 && !f.cs.has_unflushed_xfer_write &&
             f.cs.xfer_writes_flushed);
      emit_native_launch(&f);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_4019);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);

      /* 5c: Negative — unflushed xfer in f.cs fails closed. */
      alias_copy_fixture_init(&f, chips[c].chip, chips[c].gen,
                              chips[c].clusters, 0);
      f.cmd.sync.xfer_dst.img_bloom_known = true;
      f.cmd.sync.xfer_dst.img_bloom = bloom_a;
      record_copy(&f, true, false);
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep_4019);
      assert(f.cs.stats.flushes == 1);
      alias_copy_fixture_fini(&f);
   }
}

static int
mock_wsi_test_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                      uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

static void
test_wsi_linear_swapchain_alias_tracking(void)
{
   /* Verify that WSI-private linear swapchain images never poison device-wide
    * linear-image/buffer alias counters (had_linear_shader_image and
    * live_linear_image_buffer_aliases), while non-WSI external images,
    * VK_NULL_HANDLE swapchain create info, and sparse images fail closed, and
    * compute writes to linear WSI swapchain images still flush properly for
    * fragment and compute consumers. */
   struct hk_instance inst = {0};
   struct hk_physical_device pdev = {0};
   struct hk_device dev = {0};
   struct agx_va zero_va = {.addr = UINT64_C(0x10000000)};
   struct agx_va fill_va = {.addr = UINT64_C(0x20000000)};
   struct agx_bo zero_bo = {.va = &zero_va, .size = AIL_PAGESIZE};
   struct agx_bo fill_bo = {.va = &fill_va, .size = AIL_PAGESIZE};

   inst.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.vk.instance = &inst.vk;
   pdev.wsi_device.CreateImage = hk_CreateImage;

   dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = AGX_CHIP_G16G;
   dev.dev.params.gpu_generation = 16;
   dev.dev.params.num_clusters_total = 2;
   dev.dev.ops.bo_bind = mock_wsi_test_bo_bind;
   dev.dev.zero_bo = &zero_bo;
   dev.sparse_fill = &fill_bo;
   dev.dev.sparse_ro_offset = UINT64_C(0x1000000000);
   simple_mtx_init(&dev.dev.vma_lock, mtx_plain);
   util_vma_heap_init(&dev.dev.main_heap, UINT64_C(0x100000000),
                      UINT64_C(0x10000000));
   simple_mtx_init(&dev.linear_alias_lock, mtx_plain);
   simple_mtx_init(&dev.image_va_binds_lock, mtx_plain);
   simple_mtx_init(&dev.sparse_alias.lock, mtx_plain);
   simple_mtx_init(&dev.host_alias.cmd_lock, mtx_plain);
   simple_mtx_init(&dev.g17p_storage_decomp.lock, mtx_plain);
   list_inithead(&dev.host_alias.cmd_buffers);
   u_rwlock_init(&dev.host_alias.patch_lock);
   u_rwlock_init(&dev.descriptor_buffers.lock);
   list_inithead(&dev.descriptor_buffers.list);

   const VkDevice vk_dev = hk_device_to_handle(&dev);
   const uint64_t linear_mod = DRM_FORMAT_MOD_LINEAR;

   struct agx_va wsi_bo_va = {.addr = UINT64_C(0x300000000)};
   struct agx_bo wsi_bo = {
      .va = &wsi_bo_va,
      .size = 16u * 1024u * 1024u,
      .flags = AGX_BO_SHAREABLE,
   };
   struct hk_device_memory wsi_mem = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_DEVICE_MEMORY},
         .size = wsi_bo.size,
         .export_handle_types = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      },
      .bo = &wsi_bo,
   };
   hk_device_memory_init_linear_alias(&wsi_mem);

   /* (a) Linear WSI_IMAGE_CREATE_INFO_MESA swapchain image with STORAGE_BIT
    *     (and a second variant with TRANSFER_SRC_BIT promoted to SAMPLED_BIT),
    *     DRM_FORMAT_MOD_LINEAR, and DMA_BUF_BIT_EXT: neither create nor bind
    *     to exportable WSI memory nor destroy may touch linear alias state. */
   const VkImageUsageFlags wsi_usages[] = {
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
         VK_IMAGE_USAGE_STORAGE_BIT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
         VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(wsi_usages); ++i) {
      const struct wsi_image_create_info wsi_ci = {
         .sType = VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA,
      };
      const VkImageDrmFormatModifierListCreateInfoEXT mod_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .pNext = &wsi_ci,
         .drmFormatModifierCount = 1,
         .pDrmFormatModifiers = &linear_mod,
      };
      const VkExternalMemoryImageCreateInfo ext_ci = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .pNext = &mod_ci,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      const VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &ext_ci,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B8G8R8A8_UNORM,
         .extent = {128, 128, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = wsi_usages[i],
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage vk_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(vk_dev, &ci, NULL, &vk_img) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(vk_img);
      assert(img->swapchain_memory);
      assert(img->planes[0].layout.tiling == AIL_TILING_LINEAR);
      assert(hk_image_is_wsi_private_swapchain(img, &ci));
      assert(!img->is_linear_shader_image);
      assert(p_atomic_read(&dev.had_linear_shader_image) == 0);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);

      const VkBindImageMemoryInfo bi = {
         .sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
         .image = vk_img,
         .memory = hk_device_memory_to_handle(&wsi_mem),
         .memoryOffset = 0,
      };
      assert(hk_BindImageMemory2(vk_dev, 1, &bi) == VK_SUCCESS);
      assert(p_atomic_read(&wsi_mem.bound_linear_shader_images) == 0);
      assert(p_atomic_read(&dev.had_linear_shader_image) == 0);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);

      hk_DestroyImage(vk_dev, vk_img, NULL);
      assert(p_atomic_read(&dev.had_linear_shader_image) == 0);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);
   }

   /* (b) Linear VkImageSwapchainCreateInfoKHR with non-null swapchain:
    *     end-to-end via hk_CreateImage -> wsi_common_create_swapchain_image
    *     and direct predicate checks (including external_handle_types != 0
    *     failing closed). */
   {
      struct wsi_image_create_info chain_wsi_ci = {
         .sType = VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA,
      };
      VkImageDrmFormatModifierListCreateInfoEXT chain_mod_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .pNext = &chain_wsi_ci,
         .drmFormatModifierCount = 1,
         .pDrmFormatModifiers = &linear_mod,
      };
      VkExternalMemoryImageCreateInfo chain_ext_ci = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .pNext = &chain_mod_ci,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      struct wsi_swapchain mock_chain = {
         .base = {.type = VK_OBJECT_TYPE_SWAPCHAIN_KHR},
         .wsi = &pdev.wsi_device,
         .device = vk_dev,
         .alloc = *vk_default_allocator(),
         .image_info = {
            .usage2 = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR,
               .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_STORAGE_BIT,
            },
            .create = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
               .pNext = &chain_ext_ci,
               .imageType = VK_IMAGE_TYPE_2D,
               .format = VK_FORMAT_B8G8R8A8_UNORM,
               .extent = {128, 128, 1},
               .mipLevels = 1,
               .arrayLayers = 1,
               .samples = VK_SAMPLE_COUNT_1_BIT,
               .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
               .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_STORAGE_BIT,
               .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
               .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            },
         },
      };
      const VkSwapchainKHR vk_chain = wsi_swapchain_to_handle(&mock_chain);
      const VkImageSwapchainCreateInfoKHR swp_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR,
         .swapchain = vk_chain,
      };
      const VkImageCreateInfo app_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &swp_ci,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B8G8R8A8_UNORM,
         .extent = {128, 128, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage vk_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(vk_dev, &app_ci, NULL, &vk_img) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(vk_img);
      assert(img->swapchain_memory);
      assert(img->planes[0].layout.tiling == AIL_TILING_LINEAR);
      assert(!img->is_linear_shader_image);
      assert(p_atomic_read(&dev.had_linear_shader_image) == 0);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);
      hk_DestroyImage(vk_dev, vk_img, NULL);

      /* Direct predicate check for IMAGE_SWAPCHAIN_CREATE_INFO_KHR with
       * non-null swapchain: allowed iff external_handle_types == 0 and
       * non-sparse. */
      struct hk_image direct_img = {0};
      assert(hk_image_is_wsi_private_swapchain(&direct_img, &app_ci));
      direct_img.vk.external_handle_types =
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      assert(!hk_image_is_wsi_private_swapchain(&direct_img, &app_ci));
      direct_img.vk.external_handle_types = 0;
      direct_img.vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      assert(!hk_image_is_wsi_private_swapchain(&direct_img, &app_ci));
   }

   /* (c) Adversarial: VkImageSwapchainCreateInfoKHR with
    *     swapchain == VK_NULL_HANDLE behaves as if omitted — NOT swapchain
    *     memory, must be tracked as a linear shader image, and overlapping
    *     buffer bind must flip live_linear_image_buffer_aliases to 1. */
   {
      struct agx_va plain_va = {.addr = UINT64_C(0x400000000)};
      struct agx_bo plain_bo = {.va = &plain_va, .size = 16u * 1024u * 1024u};
      struct hk_device_memory plain_mem = {
         .vk = {
            .base = {.type = VK_OBJECT_TYPE_DEVICE_MEMORY},
            .size = plain_bo.size,
         },
         .bo = &plain_bo,
      };
      hk_device_memory_init_linear_alias(&plain_mem);

      const VkImageSwapchainCreateInfoKHR null_swp_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR,
         .swapchain = VK_NULL_HANDLE,
      };
      const VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &null_swp_ci,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B8G8R8A8_UNORM,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage vk_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(vk_dev, &ci, NULL, &vk_img) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(vk_img);
      assert(!img->swapchain_memory);
      assert(!hk_image_is_wsi_private_swapchain(img, &ci));
      assert(img->is_linear_shader_image);
      assert(p_atomic_read(&dev.had_linear_shader_image) == 1);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);

      const VkBindImageMemoryInfo bi = {
         .sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
         .image = vk_img,
         .memory = hk_device_memory_to_handle(&plain_mem),
         .memoryOffset = 0,
      };
      assert(hk_BindImageMemory2(vk_dev, 1, &bi) == VK_SUCCESS);
      struct hk_buffer alias_buf = {0};
      hk_device_memory_note_buffer_bind_range(&dev, &plain_mem, &alias_buf, 0,
                                              4096);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 1);

      hk_device_memory_note_buffer_destroy(&dev, &alias_buf);
      hk_DestroyImage(vk_dev, vk_img, NULL);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);
      p_atomic_set(&dev.had_linear_shader_image, 0);
   }

   /* (d) Adversarial: Normal app-created external linear STORAGE_BIT image
    *     (DMA_BUF_BIT_EXT, no WSI) must remain conservatively tracked. */
   {
      const VkImageDrmFormatModifierListCreateInfoEXT mod_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .drmFormatModifierCount = 1,
         .pDrmFormatModifiers = &linear_mod,
      };
      const VkExternalMemoryImageCreateInfo ext_ci = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .pNext = &mod_ci,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      const VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &ext_ci,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B8G8R8A8_UNORM,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage vk_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(vk_dev, &ci, NULL, &vk_img) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(vk_img);
      assert(!img->swapchain_memory);
      assert(!hk_image_is_wsi_private_swapchain(img, &ci));
      assert(img->is_linear_shader_image);
      assert(p_atomic_read(&dev.had_linear_shader_image) == 1);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 1);

      hk_DestroyImage(vk_dev, vk_img, NULL);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);
      p_atomic_set(&dev.had_linear_shader_image, 0);
   }

   /* (e) Adversarial: Sparse linear STORAGE_BIT image (both without WSI and
    *     even with WSI_IMAGE_CREATE_INFO_MESA attached) must fail closed and
    *     increment live_linear_image_buffer_aliases. */
   for (unsigned with_wsi = 0; with_wsi < 2; ++with_wsi) {
      const struct wsi_image_create_info wsi_ci = {
         .sType = VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA,
      };
      const VkImageCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = with_wsi ? &wsi_ci : NULL,
         .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B8G8R8A8_UNORM,
         .extent = {64, 64, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage vk_img = VK_NULL_HANDLE;
      assert(hk_CreateImage(vk_dev, &ci, NULL, &vk_img) == VK_SUCCESS);
      struct hk_image *img = hk_image_from_handle(vk_img);
      assert(!hk_image_is_wsi_private_swapchain(img, &ci));
      assert(img->is_linear_shader_image);
      assert(p_atomic_read(&dev.had_linear_shader_image) == 1);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 1);

      hk_DestroyImage(vk_dev, vk_img, NULL);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);
      p_atomic_set(&dev.had_linear_shader_image, 0);
   }

   /* (f) Compute write to a linear WSI swapchain image while
    *     had_linear_shader_image == 0 && live_linear_image_buffer_aliases == 0:
    *     both FS2CS and direct compute STORAGE_IMAGE writes still flush
    *     properly for subsequent fragment and compute readers. */
   {
      const struct wsi_image_create_info wsi_ci = {
         .sType = VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA,
      };
      const VkImageDrmFormatModifierListCreateInfoEXT mod_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .pNext = &wsi_ci,
         .drmFormatModifierCount = 1,
         .pDrmFormatModifiers = &linear_mod,
      };
      const VkExternalMemoryImageCreateInfo ext_ci = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .pNext = &mod_ci,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      const VkImageCreateInfo swp_ci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &ext_ci,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B8G8R8A8_UNORM,
         .extent = {128, 128, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkImage vk_swp = VK_NULL_HANDLE;
      assert(hk_CreateImage(vk_dev, &swp_ci, NULL, &vk_swp) == VK_SUCCESS);
      const VkBindImageMemoryInfo bi = {
         .sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
         .image = vk_swp,
         .memory = hk_device_memory_to_handle(&wsi_mem),
         .memoryOffset = 0,
      };
      assert(hk_BindImageMemory2(vk_dev, 1, &bi) == VK_SUCCESS);
      struct hk_image *swp_img = hk_image_from_handle(vk_swp);
      assert(swp_img->swapchain_memory);
      assert(swp_img->planes[0].layout.tiling == AIL_TILING_LINEAR);
      assert(p_atomic_read(&dev.had_linear_shader_image) == 0);
      assert(p_atomic_read(&dev.live_linear_image_buffer_aliases) == 0);

      /* f1. FS2CS write to linear WSI swapchain color attachment clears
       *     cdm_stream_optimal_images_only and flushes on COMPUTE -> FRAGMENT
       *     VkImageMemoryBarrier2. */
      const struct {
         enum agx_chip chip;
         uint32_t gen;
         bool is_m5;
      } fs2cs_chips[] = {
         {AGX_CHIP_G16G, 16, false},
         {AGX_CHIP_G17S, 17, true},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(fs2cs_chips); ++i) {
         struct precomp_barrier_fixture pf;
         precomp_barrier_fixture_init(&pf, fs2cs_chips[i].chip,
                                      fs2cs_chips[i].gen, 0);
         assert(p_atomic_read(&pf.base.dev.had_linear_shader_image) == 0);
         assert(p_atomic_read(&pf.base.dev.live_linear_image_buffer_aliases) ==
                0);

         struct hk_shader shader = {
            .info = {
               .stage = MESA_SHADER_COMPUTE,
               .writes_images = true,
               .agx3_root_uniform = 0,
            },
            .b.info = {
               .stage = MESA_SHADER_COMPUTE,
               .agx3_staging_known = true,
            },
            .only_linked = &pf.linked,
         };
         struct agx_ptr root_alloc = hk_pool_alloc(
            &pf.base.cmd, sizeof(struct hk_root_descriptor_table), 64);
         assert(root_alloc.cpu && root_alloc.gpu);
         struct hk_root_descriptor_table root_copy = {
            .root_desc_addr = root_alloc.gpu,
         };
         memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

         struct hk_image_view att_iv = {
            .vk = {.image = &swp_img->vk},
         };
         pf.base.cmd.state.gfx.render.color_att_count = 1;
         pf.base.cmd.state.gfx.render.color_att[0].iview = &att_iv;
         pf.base.cmd.state.cs.cdm_stream_has_images = false;
         pf.base.cmd.state.cs.cdm_stream_optimal_images_only = false;

         bool ok = fs2cs_chips[i].is_m5
            ? hk_fs2cs_dispatch_m5(&pf.base.cmd, &pf.base.cs, &shader,
                                   &root_copy, root_alloc.gpu, 2, 2, 8, NULL)
            : hk_fs2cs_dispatch_g17p(&pf.base.cmd, &pf.base.cs, &shader,
                                     &root_copy, root_alloc.gpu, 2, 2, 8, NULL);
         assert(ok);
         assert(pf.base.cmd.state.cs.cdm_stream_has_images);
         assert(!pf.base.cmd.state.cs.cdm_stream_optimal_images_only);
         pf.base.cs.sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE;

         const VkImageMemoryBarrier2 ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = vk_swp,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib,
         };
         const unsigned flushes_before = pf.base.cs.stats.flushes;
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&pf.base.cmd), &dep);
         assert(pf.base.cs.stats.flushes == flushes_before + 1);
         assert(!pf.base.cs.pending_image_write_flush);

         precomp_barrier_fixture_fini(&pf);
      }

      /* f2. Direct compute STORAGE_IMAGE write to linear WSI swapchain image
       *     (marked cs_unsafe/cs_storage_unsafe in descriptor set) flushes
       *     both on COMPUTE -> FRAGMENT and on COMPUTE -> COMPUTE reader. */
      for (unsigned to_frag = 0; to_frag < 2; ++to_frag) {
         struct fixture f;
         alias_copy_fixture_init(&f, AGX_CHIP_G16G, 16, 2, 0);
         assert(p_atomic_read(&f.dev.had_linear_shader_image) == 0);
         assert(p_atomic_read(&f.dev.live_linear_image_buffer_aliases) == 0);

         struct hk_shader writer = {
            .info = {.stage = MESA_SHADER_COMPUTE, .writes_images = true},
         };
         struct hk_shader reader = {
            .info = {.stage = MESA_SHADER_COMPUTE, .reads_images = true},
         };
         struct hk_descriptor_set_layout layout = {0};
         struct hk_descriptor_set set0 = {
            .layout = &layout,
            .cs_img_unsafe = true,
            .cs_storage_img_unsafe = true,
         };
         f.cmd.state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
         f.cmd.state.cs.descriptors.sets[0] = &set0;

         uint64_t ab = 0, wb = 0;
         hk_cs_compute_image_blooms(&f.cmd, &writer, NULL, true, true, &ab,
                                    &wb);
         assert(wb == UINT64_MAX);
         hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, true, false,
                                          false, ab, wb);
         emit_native_launch(&f);
         assert(f.cmd.state.cs.cdm_dirty_img_bloom == UINT64_MAX);

         const VkImageMemoryBarrier2 ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = to_frag ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                                    : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = vk_swp,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib,
         };
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);

         if (to_frag) {
            assert(f.cs.pending_gfx_visibility_flush);
            assert(!f.cs.pending_gfx_vis_images_only);
            hk_cdm_end_stream_flush(&f.cmd, &f.cs);
            assert(f.cs.stats.flushes == 1);
            assert(!f.cs.pending_gfx_visibility_flush);
            assert(f.cs.strong_flush_end == f.cs.current);
         } else {
            assert(f.cs.pending_image_write_flush);
            assert(f.cs.pending_img_flush_bloom == UINT64_MAX);
            hk_cs_compute_image_blooms(&f.cmd, &reader, NULL, false, true, &ab,
                                       &wb);
            assert(ab == UINT64_MAX);
            hk_agx3_prepare_cdm_launch_bloom(&f.cmd, &f.cs, false, false, false,
                                             false, ab, wb);
            emit_native_launch(&f);
            assert(f.cs.stats.flushes == 1);
            assert(!f.cs.pending_image_write_flush);
         }

         alias_copy_fixture_fini(&f);
      }

      hk_DestroyImage(vk_dev, vk_swp, NULL);
   }

   util_vma_heap_finish(&dev.dev.main_heap);
   simple_mtx_destroy(&dev.dev.vma_lock);
   simple_mtx_destroy(&dev.linear_alias_lock);
   simple_mtx_destroy(&dev.image_va_binds_lock);
   simple_mtx_destroy(&dev.sparse_alias.lock);
   simple_mtx_destroy(&dev.host_alias.cmd_lock);
   simple_mtx_destroy(&dev.g17p_storage_decomp.lock);
   u_rwlock_destroy(&dev.host_alias.patch_lock);
   u_rwlock_destroy(&dev.descriptor_buffers.lock);
}

/* G18G vkCmdPipelineBarrier2() host-availability flush handling (mesa#3860):
 * - Open unsealed compute stream + COMPUTE -> HOST_READ upgrades the stream's
 *   trailing strong flush in place to memory scope (0x6000157c) and closes the
 *   stream without scheduling an extra standalone host-flush command.
 * - Sealed compute stream (e.g. indirect dispatch or batch limit) is never
 *   modified past its stream terminator; the flush is deferred to
 *   cmd->sync.host_flush_kinds.
 * - Transfer -> HOST_READ (single-die overlap split) and render -> HOST_READ
 *   defer the flush to cmd->sync.host_flush_kinds.
 * - GPU-only compute barriers stay open with the plain strong flush untouched
 *   and zero host-flush overhead.
 * - AGX2 chips that do not need a separate host flush leave host_flush_kinds 0.
 */
static void
test_g18g_pipeline_barrier_host_flush(void)
{
   const VkMemoryBarrier2 cs_to_host_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo cs_to_host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &cs_to_host_mb,
   };
   const VkMemoryBarrier2 xfer_to_host_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo xfer_to_host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &xfer_to_host_mb,
   };
   const VkMemoryBarrier2 render_to_host_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo render_to_host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &render_to_host_mb,
   };
   VkMemoryBarrier2 cs_to_cs_mb;
   const VkDependencyInfo cs_to_cs_dep = make_ssbo_dep(&cs_to_cs_mb);

   uint8_t strong_dev[AGX3_CDM_BARRIER_SIZE];
   uint8_t strong_mem[AGX3_CDM_BARRIER_SIZE];
   uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];

   /* 1. Unsealed open G18G compute stream + COMPUTE -> HOST_READ: upgrades
    *    trailing barrier in place to memory scope, no deferred command. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G18G, 18, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      list_inithead(&f.dev.host_alias.cmd_buffers);

      assert(hk_cdm_pack_visibility_flush(&f.dev, false, strong_dev));
      assert(hk_cdm_pack_visibility_flush(&f.dev, true, strong_mem));
      assert(memcmp(strong_dev, strong_mem, sizeof(strong_dev)) != 0);

      list_addtail(&f.cs.node, &f.cmd.control_streams);
      hk_sync_stream_created(&f.cmd, &f.cs, &f.cmd.current_cs.cs, true);
      f.cs.stats.cmds = 1;
      memcpy(f.stream + 64, strong_dev, sizeof(strong_dev));
      f.cs.current = f.stream + 64 + sizeof(strong_dev);
      f.cs.strong_flush_end = f.cs.current;
      f.cs.memory_flush_end = NULL;

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      hk_CmdPipelineBarrier2(cb, &cs_to_host_dep);

      assert(memcmp(f.stream + 64, strong_mem, sizeof(strong_mem)) == 0);
      assert((uint8_t *)f.cs.current == f.stream + 64 + sizeof(strong_mem));
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(f.cs.has_host_flush);
      assert(f.cs.cdm_barrier_split);
      assert(f.cmd.current_cs.cs == NULL);
      assert(f.cmd.sync.host_flush_kinds == 0);

      util_dynarray_fini(&f.cmd.alias_sites);
      util_dynarray_fini(&f.cmd.sync_pass_records);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 2. Sealed G18G compute stream + COMPUTE -> HOST_READ: stream bytes and
    *    terminator remain untouched; flush is deferred to host_flush_kinds. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G18G, 18, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      list_inithead(&f.dev.host_alias.cmd_buffers);

      assert(agx3_cdm_stream_terminate_pack(AGX_CHIP_G18G, terminate));

      list_addtail(&f.cs.node, &f.cmd.control_streams);
      hk_sync_stream_created(&f.cmd, &f.cs, &f.cmd.current_cs.cs, true);
      f.cs.stats.cmds = 1;
      memcpy(f.stream + 64, strong_dev, sizeof(strong_dev));
      memcpy(f.stream + 64 + sizeof(strong_dev), terminate, sizeof(terminate));
      f.cs.strong_flush_end = f.stream + 64 + sizeof(strong_dev);
      f.cs.current = f.stream + 64 + sizeof(strong_dev) + sizeof(terminate);
      f.cs.memory_flush_end = NULL;
      f.cs.g18_dispatch_sealed = true;

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      hk_CmdPipelineBarrier2(cb, &cs_to_host_dep);

      assert(memcmp(f.stream + 64, strong_dev, sizeof(strong_dev)) == 0);
      assert(memcmp(f.stream + 64 + sizeof(strong_dev), terminate,
                    sizeof(terminate)) == 0);
      assert((uint8_t *)f.cs.current ==
             f.stream + 64 + sizeof(strong_dev) + sizeof(terminate));
      assert(!f.cs.has_host_flush);
      assert(f.cmd.current_cs.cs == NULL);
      assert(f.cmd.sync.host_flush_kinds == HK_SYNC_COMPUTE);

      util_dynarray_fini(&f.cmd.alias_sites);
      util_dynarray_fini(&f.cmd.sync_pass_records);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 3. Transfer (e.g. vkCmdFillBuffer) + ALL_TRANSFER -> HOST_READ on G18G:
    *    defers to host_flush_kinds (matching single-die G17P / M5). */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G18G, 18, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      list_inithead(&f.dev.host_alias.cmd_buffers);

      list_addtail(&f.cs.node, &f.cmd.control_streams);
      hk_sync_stream_created(&f.cmd, &f.cs, &f.cmd.current_cs.cs, true);
      f.cs.stats.cmds = 1;
      memcpy(f.stream + 64, strong_dev, sizeof(strong_dev));
      f.cs.current = f.stream + 64 + sizeof(strong_dev);
      f.cs.strong_flush_end = f.cs.current;
      f.cs.memory_flush_end = NULL;

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      hk_CmdPipelineBarrier2(cb, &xfer_to_host_dep);

      assert(memcmp(f.stream + 64, strong_dev, sizeof(strong_dev)) == 0);
      assert(!f.cs.has_host_flush);
      assert(f.cmd.current_cs.cs == NULL);
      assert(f.cs.cdm_barrier_split);
      assert(f.cmd.sync.host_flush_kinds == HK_SYNC_XFER);

      util_dynarray_fini(&f.cmd.alias_sites);
      util_dynarray_fini(&f.cmd.sync_pass_records);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 4. Render + COLOR_ATTACHMENT_OUTPUT -> HOST_READ on G18G: defers
    *    HK_SYNC_GFX without creating a compute stream in-band. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G18G, 18, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      list_inithead(&f.dev.host_alias.cmd_buffers);
      f.cmd.current_cs.cs = NULL;

      struct hk_cs vdm = {
         .cmd = &f.cmd,
         .type = HK_CS_VDM,
      };
      struct hk_cs *vdm_slot = &vdm;
      list_addtail(&vdm.node, &f.cmd.control_streams);
      hk_sync_stream_created(&f.cmd, &vdm, &vdm_slot, false);

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      hk_CmdPipelineBarrier2(cb, &render_to_host_dep);

      assert(f.cmd.current_cs.cs == NULL);
      assert(list_length(&f.cmd.control_streams) == 1);
      assert(f.cmd.sync.host_flush_kinds == HK_SYNC_GFX);

      util_dynarray_fini(&f.cmd.alias_sites);
      util_dynarray_fini(&f.cmd.sync_pass_records);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 5. GPU-only barrier on G18G: stays open with plain strong flush untouched
    *    and zero host-flush state set. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G18G, 18, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      list_inithead(&f.dev.host_alias.cmd_buffers);

      list_addtail(&f.cs.node, &f.cmd.control_streams);
      hk_sync_stream_created(&f.cmd, &f.cs, &f.cmd.current_cs.cs, true);
      f.cs.stats.cmds = 1;
      memcpy(f.stream + 64, strong_dev, sizeof(strong_dev));
      f.cs.current = f.stream + 64 + sizeof(strong_dev);
      f.cs.strong_flush_end = f.cs.current;
      f.cs.memory_flush_end = NULL;

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      hk_CmdPipelineBarrier2(cb, &cs_to_cs_dep);

      assert(f.cmd.current_cs.cs == &f.cs);
      assert(memcmp(f.stream + 64, strong_dev, sizeof(strong_dev)) == 0);
      assert(f.cs.memory_flush_end == NULL);
      assert(!f.cs.has_host_flush);
      assert(!f.cmd.state.host_dep);
      assert(f.cmd.sync.host_flush_kinds == 0);

      util_dynarray_fini(&f.cmd.alias_sites);
      util_dynarray_fini(&f.cmd.sync_pass_records);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 6. AGX2 control (G13G): COMPUTE -> HOST_READ does not request a separate
    *    host flush. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G13G, 13, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      list_inithead(&f.dev.host_alias.cmd_buffers);

      list_addtail(&f.cs.node, &f.cmd.control_streams);
      hk_sync_stream_created(&f.cmd, &f.cs, &f.cmd.current_cs.cs, true);
      f.cs.stats.cmds = 1;
      f.cs.current = f.stream + 64;

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      hk_CmdPipelineBarrier2(cb, &cs_to_host_dep);

      assert(!hk_cdm_host_flush_needed(&f.dev));
      assert(f.cmd.current_cs.cs == NULL);
      assert(f.cmd.sync.host_flush_kinds == 0);

      util_dynarray_fini(&f.cmd.alias_sites);
      util_dynarray_fini(&f.cmd.sync_pass_records);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

/* Dual-die M5 (G17D) safe zero-write and stream-close CDM barrier fast-paths:
 * 1. reads_only / no_cache_flush keeps 0x60000170 pinned on pure execution and
 *    read-only/WAR barriers, while failing closed on RAW image writes,
 *    chains_cdm, chains_fetch, unflushed_avail, sparse_xfer_dst, host access,
 *    dirty UNDEFINED image transitions, fs2cs_stream writes, and rt_batch > 1.
 * 2. link_weak_end retains 0x60000170 on G17D compute -> compute/transfer
 *    barriers when rt_batch_count == 1, and flushes 0x6000157c when
 *    rt_batch_count > 1 (link_weak_end == NULL) or on image/fetch/host hazards.
 * 3. Compute -> strictly graphics-only defers 0x6000157c to stream close
 *    (hk_cdm_end_stream_flush()) while keeping app_dispatch_end intact, and
 *    materializes 0x6000157c on any chaining, indirect, host, or pass boundary.
 * 4. Non-CDM src only (prior closed VDM/transfer -> compute/graphics) keeps
 *    0x60000170 pinned even with host_alias.dynamic == false, may_alias_memory
 *    == true, and UAB/descriptor_buffer enabled, while failing closed on dirty
 *    images, active transfers, unflushed_avail, pending_gfx_visibility_flush,
 *    fs2cs_stream, gfx_open, and sparse_xfer_dst. */
static void
test_g17d_safe_zero_write_and_stream_close_fast_paths(void)
{
   const uint32_t g17d_weak = 0x60000170u;
   const uint32_t g17d_strong = 0x6000157cu;
   const VkPipelineStageFlags2 comp = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   const VkPipelineStageFlags2 rt =
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
   const VkPipelineStageFlags2 frag = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   const VkPipelineStageFlags2 color =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkPipelineStageFlags2 xfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   const VkPipelineStageFlags2 copy = VK_PIPELINE_STAGE_2_COPY_BIT;
   const VkPipelineStageFlags2 all_gfx = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   const VkPipelineStageFlags2 ind = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const VkPipelineStageFlags2 host = VK_PIPELINE_STAGE_2_HOST_BIT;
   const VkAccessFlags2 sr = VK_ACCESS_2_SHADER_READ_BIT;
   const VkAccessFlags2 sw = VK_ACCESS_2_SHADER_WRITE_BIT;
   const VkAccessFlags2 ssr = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   const VkAccessFlags2 ssw = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   const VkAccessFlags2 caw = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 tw = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const VkAccessFlags2 tr = VK_ACCESS_2_TRANSFER_READ_BIT;

   uint64_t va_a = UINT64_C(0x91000000);
   uint64_t va_b = UINT64_C(0x92000000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   while (hk_sync_image_bloom(va_b) & bloom_a)
      va_b += UINT64_C(0x10000);

   struct hk_image img_a = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_a}},
   };
   struct hk_image img_b = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };
   struct hk_image img_alias = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL,
             .create_flags = VK_IMAGE_CREATE_ALIAS_BIT},
      .plane_count = 1,
      .planes = {{.addr = va_b}},
   };

#define G17D_INIT(f)                                                           \
   do {                                                                        \
      alias_copy_fixture_init(&(f), AGX_CHIP_G17D, 17, 8, 0);                  \
      (f).dev.host_alias.dynamic = false;                                      \
      (f).dev.may_alias_memory = true;                                         \
      (f).dev.vk.enabled_features                                              \
         .descriptorBindingSampledImageUpdateAfterBind = true;                 \
      (f).dev.vk.enabled_features                                              \
         .descriptorBindingStorageImageUpdateAfterBind = true;                 \
      (f).dev.vk.enabled_extensions.EXT_descriptor_buffer = true;              \
      assert(agx_cdm_ordering_memory_scope(&(f).dev.dev));                     \
      assert(hk_cmd_alias_scope(&(f).cmd));                                    \
      assert(!hk_cmd_no_linear_image_alias(&(f).dev));                         \
   } while (0)

#define G17D_LAUNCH(f, writes_img, opt_bloom)                                  \
   do {                                                                        \
      if (writes_img) {                                                        \
         hk_agx3_prepare_cdm_launch_bloom(&(f).cmd, &(f).cs, false, true,      \
                                          false, false, (opt_bloom),           \
                                          (opt_bloom));                        \
      } else {                                                                 \
         hk_agx3_prepare_cdm_dispatch_ex(&(f).cmd, &(f).cs, false, false);     \
      }                                                                        \
      uint32_t *_w = (f).cs.current;                                           \
      _w[0] = 0;                                                               \
      _w[1] = g17d_weak;                                                       \
      (f).cs.current = _w + 2;                                                 \
      (f).cs.weak_barrier_end = (f).cs.current;                                \
      (f).cs.app_dispatch_end = (f).cs.current;                                \
      (f).cs.overlap_precomp_end = (f).cs.current;                             \
      (f).cs.stats.cmds++;                                                     \
   } while (0)

   /* 1. reads_only / no_cache_flush positive & negative checks on G17D. */
   {
      struct fixture f;
      /* 1a. Pure execution-only (srcAccess == 0, dstAccess == 0) keeps
       *     0x60000170 pinned and clears overlap markers. */
      G17D_INIT(f);
      G17D_LAUNCH(f, true, bloom_a);
      const uint32_t *tail = (uint32_t *)f.cs.current - 1;
      record_memory_barrier(&f, comp, 0, comp, 0);
      assert(f.cs.stats.flushes == 0 && *tail == g17d_weak);
      assert(!f.cs.app_dispatch_end && !f.cs.overlap_precomp_end);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1 && *tail == g17d_strong);
      alias_copy_fixture_fini(&f);

      /* 1b. Read-only / WAR (SHADER_READ -> COLOR_ATTACHMENT_WRITE and image
       *     SHADER_READ -> SHADER_WRITE) keep 0x60000170 pinned. */
      G17D_INIT(f);
      G17D_LAUNCH(f, true, bloom_a);
      tail = (uint32_t *)f.cs.current - 1;
      const VkImageMemoryBarrier2 war_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sr,
         .dstStageMask = color,
         .dstAccessMask = caw,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .image = hk_image_to_handle(&img_a),
      };
      const VkImageMemoryBarrier2 comp_war_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = comp,
         .srcAccessMask = sr,
         .dstStageMask = comp,
         .dstAccessMask = sr | sw,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&img_a),
      };
      record_dependency(&f, &war_ib, 1);
      assert(f.cs.stats.flushes == 0 && *tail == g17d_weak);
      assert(!f.cs.app_dispatch_end && !f.cs.overlap_precomp_end);
      assert(!f.cs.unflushed_avail);
      record_dependency(&f, &comp_war_ib, 1);
      assert(f.cs.stats.flushes == 0 && *tail == g17d_weak);
      alias_copy_fixture_fini(&f);

      /* 1c. Negative hazards on reads_only / no_cache_flush:
       *     0: RAW image write, 1: chains_cdm, 2: chains_fetch,
       *     3: unflushed_avail, 4: has_unflushed_sparse_xfer_dst,
       *     5: host_access, 6: fs2cs_stream with COLOR_ATTACHMENT_WRITE,
       *     7: dirty UNDEFINED image on exec_only, 8: FULLCDMBARRIER. */
      for (unsigned neg = 0; neg < 9; ++neg) {
         G17D_INIT(f);
         G17D_LAUNCH(f, true, bloom_a);
         tail = (uint32_t *)f.cs.current - 1;
         if (neg == 0) {
            const VkImageMemoryBarrier2 raw_ib = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = comp,
               .srcAccessMask = sw,
               .dstStageMask = comp,
               .dstAccessMask = sr,
               .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
               .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               .image = hk_image_to_handle(&img_a),
            };
            record_dependency(&f, &raw_ib, 1);
         } else if (neg == 1) {
            f.cs.pending_gfx_visibility_flush = true;
            f.cs.pending_gfx_chain = HK_SYNC_GFX_STAGE_FRAGMENT;
            record_memory_barrier(&f, frag, 0, comp, 0);
         } else if (neg == 2) {
            f.cs.pending_gfx_visibility_flush = true;
            f.cs.pending_gfx_chain = HK_SYNC_GFX_STAGE_FRAGMENT;
            record_memory_barrier(&f, frag, 0, comp,
                                  VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT);
         } else if (neg == 3) {
            f.cs.unflushed_avail = true;
            record_dependency(&f, &comp_war_ib, 1);
         } else if (neg == 4) {
            f.cs.has_unflushed_sparse_xfer_dst = true;
            record_memory_barrier(&f, comp, 0, comp, 0);
         } else if (neg == 5) {
            record_memory_barrier(&f, comp, sr, comp | host,
                                  sr | VK_ACCESS_2_HOST_READ_BIT);
         } else if (neg == 6) {
            f.cs.sync.kind |= HK_SYNC_GFX;
            f.cs.fs2cs_flushed = false;
            record_memory_barrier(&f, comp | color, sr | caw, comp, sr | sw);
         } else if (neg == 7) {
            const VkImageMemoryBarrier2 dirty_undef = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = comp,
               .srcAccessMask = 0,
               .dstStageMask = comp,
               .dstAccessMask = sw,
               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
               .image = hk_image_to_handle(&img_a),
            };
            record_dependency(&f, &dirty_undef, 1);
         } else {
            f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
            record_memory_barrier(&f, comp, 0, comp, 0);
         }
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.memory_flush_end == f.cs.current);
         assert(*tail == g17d_strong);
         alias_copy_fixture_fini(&f);
      }
   }

   /* 2. link_weak_end on G17D compute -> compute/transfer retention. */
   {
      struct fixture f;
      /* 2a. Single-kick trace (rt_batch_count == 1 -> link_weak_end == current)
       *     keeps 0 flushes on compute -> compute and compute -> transfer
       *     without image barriers. */
      G17D_INIT(f);
      uint32_t *w = f.cs.current;
      w[0] = g17d_strong;
      w[1] = 0x60000960u;
      w[2] = 0x20010000u;
      w[3] = 0x00000000u;
      f.cs.current = w + 4;
      f.cs.stats.cmds = 1;
      f.cs.link_weak_end = f.cs.current;
      f.cs.rt_batch_count = 1;
      f.cs.app_dispatch_end = f.cs.current;
      f.cs.overlap_precomp_end = f.cs.current;
      record_memory_barrier(&f, rt, ssw, comp, ssr);
      assert(f.cs.stats.flushes == 0);
      assert(!f.cs.app_dispatch_end && !f.cs.overlap_precomp_end);
      record_memory_barrier(&f, comp, ssw, copy, tr);
      assert(f.cs.stats.flushes == 0);
      /* Stream close still emits 0x6000157c after the link. */
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(((const uint32_t *)f.cs.current)[-1] == g17d_strong);
      alias_copy_fixture_fini(&f);

      /* 2b. Batched multi-trace (rt_batch_count > 1 -> link_weak_end == NULL)
       *     MUST emit an explicit 0x6000157c after the links. */
      G17D_INIT(f);
      w = f.cs.current;
      w[0] = g17d_strong;
      w[1] = 0x60000960u;
      w[2] = 0x20010000u;
      w[3] = 0x00000000u;
      w[4] = 0x20010000u;
      w[5] = 0x00000040u;
      f.cs.current = w + 6;
      f.cs.stats.cmds = 2;
      f.cs.link_weak_end = NULL;
      f.cs.rt_batch_count = 2;
      record_memory_barrier(&f, rt, ssw, comp, ssr);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(((const uint32_t *)f.cs.current)[-1] == g17d_strong);
      alias_copy_fixture_fini(&f);

      /* 2c. link_weak_end still flushes 0x6000157c on image barriers and
       *     descriptor-buffer / MEMORY_READ fetches. */
      for (unsigned neg = 0; neg < 2; ++neg) {
         G17D_INIT(f);
         w = f.cs.current;
         w[0] = g17d_strong;
         w[1] = 0x60000960u;
         w[2] = 0x20010000u;
         w[3] = 0x00000000u;
         f.cs.current = w + 4;
         f.cs.stats.cmds = 1;
         f.cs.link_weak_end = f.cs.current;
         f.cs.rt_batch_count = 1;
         if (neg == 0) {
            const VkImageMemoryBarrier2 ib = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = rt,
               .srcAccessMask = sw,
               .dstStageMask = comp,
               .dstAccessMask = sr,
               .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
               .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               .image = hk_image_to_handle(&img_a),
            };
            record_dependency(&f, &ib, 1);
         } else {
            record_memory_barrier(&f, rt, ssw, comp,
                                  VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT);
         }
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.memory_flush_end == f.cs.current);
         assert(((const uint32_t *)f.cs.current)[-1] == g17d_strong);
         alias_copy_fixture_fini(&f);
      }

      /* 2d. Streams with pending PBE image writes (cdm_stream_has_images ==
       *     true) MUST emit 0x6000157c on a global VkMemoryBarrier2
       *     (imageMemoryBarrierCount == 0) for both link_weak_end (image-
       *     writing single-kick vkCmdTraceRaysKHR) and weak_barrier_end
       *     (image-writing compute dispatch) on G17D. */
      {
         G17D_INIT(f);
         w = f.cs.current;
         w[0] = g17d_strong;
         w[1] = 0x60000960u;
         w[2] = 0x20010000u;
         w[3] = 0x00000000u;
         f.cs.current = w + 4;
         f.cs.stats.cmds = 1;
         f.cs.link_weak_end = f.cs.current;
         f.cs.rt_batch_count = 1;
         hk_cdm_note_image_write(&f.cmd, &f.cs, true);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         record_memory_barrier(&f, rt, sw, comp, sr);
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.memory_flush_end == f.cs.current);
         assert(((const uint32_t *)f.cs.current)[-1] == g17d_strong);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         alias_copy_fixture_fini(&f);

         G17D_INIT(f);
         G17D_LAUNCH(f, true, bloom_a);
         const uint32_t *tail = (uint32_t *)f.cs.current - 1;
         assert(f.cmd.state.cs.cdm_stream_has_images);
         record_memory_barrier(&f, comp, sw, comp, sr);
         assert(f.cs.stats.flushes == 1);
         assert(f.cs.memory_flush_end == f.cs.current);
         assert(*tail == g17d_strong);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         assert(!f.cmd.state.cs.cdm_stream_xfer_images_only);
         alias_copy_fixture_fini(&f);

         /* 2e. Pre-upload compute/RT PBE write followed by an unbarriered
          *     upload + COPY->FRAG deferral MUST still emit 0x6000157c on a
          *     global COMP/RT -> COPY memory barrier (cdm_stream_xfer_images_only
          *     is false). */
         for (unsigned is_rt = 0; is_rt < 2; ++is_rt) {
            G17D_INIT(f);
            if (is_rt) {
               w = f.cs.current;
               w[0] = g17d_strong;
               w[1] = 0x60000960u;
               w[2] = 0x20010000u;
               w[3] = 0x00000000u;
               f.cs.current = w + 4;
               f.cs.stats.cmds = 1;
               f.cs.link_weak_end = f.cs.current;
               f.cs.rt_batch_count = 1;
               hk_cdm_note_image_write(&f.cmd, &f.cs, true);
            } else {
               G17D_LAUNCH(f, true, bloom_a);
            }
            assert(f.cmd.state.cs.cdm_stream_has_images);
            assert(!f.cmd.state.cs.cdm_stream_xfer_images_only);

            /* Unbarriered upload into the same open CDM stream. */
            f.cmd.state.xfer_upload_recording = true;
            hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
            f.cmd.state.xfer_upload_recording = false;
            w = f.cs.current;
            w[0] = 0;
            w[1] = g17d_weak;
            f.cs.current = w + 2;
            f.cs.weak_barrier_end = f.cs.current;
            f.cs.link_weak_end = NULL;
            f.cs.stats.cmds++;
            hk_sync_note_xfer_write(&f.cmd, &f.cs);
            assert(f.cmd.state.cs.cdm_stream_has_images);
            assert(!f.cmd.state.cs.cdm_stream_xfer_images_only);

            /* COPY -> FRAG defers transfer flush without flushing compute/RT. */
            record_memory_barrier(&f, copy, tw, frag, sr);
            assert(f.cs.stats.flushes == 0);
            assert(f.cs.pending_xfer_visibility_flush);

            /* Global COMP/RT -> COPY MUST flush 0x6000157c. */
            tail = (uint32_t *)f.cs.current - 1;
            record_memory_barrier(&f, is_rt ? rt : comp, sw, copy,
                                  tr | tw);
            assert(f.cs.stats.flushes == 1);
            assert(f.cs.memory_flush_end == f.cs.current);
            assert(*tail == g17d_strong);
            assert(!f.cmd.state.cs.cdm_stream_has_images);
            alias_copy_fixture_fini(&f);
         }
      }
   }

   /* 3. Compute -> strictly graphics-only deferral to stream close on G17D. */
   {
      struct fixture f;
      G17D_INIT(f);
      G17D_LAUNCH(f, true, bloom_a);
      void *saved_app_end = f.cs.app_dispatch_end;
      const uint32_t *tail = (uint32_t *)f.cs.current - 1;
      record_memory_barrier(&f, comp, sw, frag, sr);
      assert(f.cs.stats.flushes == 0 && *tail == g17d_weak);
      assert(f.cs.pending_gfx_visibility_flush);
      assert(f.cs.pending_gfx_visibility_alias);
      assert(f.cs.pending_gfx_chain == HK_SYNC_GFX_STAGE_FRAGMENT);
      assert(f.cs.app_dispatch_end == saved_app_end);
      /* Chaining back to compute materializes 0x6000157c immediately. */
      record_memory_barrier(&f, frag, 0, comp, sr);
      assert(f.cs.stats.flushes == 1 && *tail == g17d_strong);
      assert(!f.cs.pending_gfx_visibility_flush);
      assert(f.cs.memory_flush_end == f.cs.current);
      alias_copy_fixture_fini(&f);

      /* Indirect / ALL_GRAPHICS / host / sparse xfer dst flush immediately. */
      for (unsigned neg = 0; neg < 4; ++neg) {
         G17D_INIT(f);
         G17D_LAUNCH(f, true, bloom_a);
         tail = (uint32_t *)f.cs.current - 1;
         if (neg == 0) {
            record_memory_barrier(&f, comp, sw, ind,
                                  VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
         } else if (neg == 1) {
            record_memory_barrier(&f, comp, sw, all_gfx, sr);
         } else if (neg == 2) {
            record_memory_barrier(&f, comp, sw, frag | host,
                                  sr | VK_ACCESS_2_HOST_READ_BIT);
         } else {
            f.cs.has_unflushed_sparse_xfer_dst = true;
            record_memory_barrier(&f, comp, sw, frag, sr);
         }
         assert(f.cs.stats.flushes == 1 && !f.cs.pending_gfx_visibility_flush);
         assert(*tail == g17d_strong);
         alias_copy_fixture_fini(&f);
      }
   }

   /* 4. Non-CDM src only on G17D (with dynamic alias off, may_alias_memory on,
    *    UAB + EXT_descriptor_buffer enabled). */
   {
      const VkMemoryBarrier2 non_cdm_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = color | xfer,
         .srcAccessMask = caw | tw,
         .dstStageMask = comp | frag,
         .dstAccessMask = sr,
      };
      const VkImageMemoryBarrier2 clean_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = color | xfer,
         .srcAccessMask = caw | tw,
         .dstStageMask = comp | frag,
         .dstAccessMask = sr,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .image = hk_image_to_handle(&img_b),
      };
      const VkDependencyInfo clean_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &non_cdm_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &clean_ib,
      };

      struct fixture f;
      G17D_INIT(f);
      G17D_LAUNCH(f, true, bloom_a);
      const uint32_t *tail = (uint32_t *)f.cs.current - 1;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &clean_dep);
      assert(f.cs.stats.flushes == 0 && *tail == g17d_weak);
      assert(!f.cs.app_dispatch_end && !f.cs.overlap_precomp_end);
      assert(!f.cs.unflushed_avail);
      /* Stream close still flushes img_a with 0x6000157c. */
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1 && *tail == g17d_strong);
      alias_copy_fixture_fini(&f);

      /* Negative hazards on Non-CDM src only on G17D:
       * 0: dirty img_a, 1: ALIAS_BIT image, 2: has_unflushed_xfer_write,
       * 3: has_unflushed_sparse_xfer_dst, 4: unflushed_avail,
       * 5: pending_gfx_visibility_flush, 6: fs2cs_stream, 7: gfx_open,
       * 8: COMPUTE in srcStageMask, 9: FULLCDMBARRIER. */
      for (unsigned neg = 0; neg < 10; ++neg) {
         G17D_INIT(f);
         G17D_LAUNCH(f, true, bloom_a);
         tail = (uint32_t *)f.cs.current - 1;
         VkMemoryBarrier2 mb = non_cdm_mb;
         VkImageMemoryBarrier2 ib = clean_ib;
         if (neg == 0)
            ib.image = hk_image_to_handle(&img_a);
         else if (neg == 1)
            ib.image = hk_image_to_handle(&img_alias);
         else if (neg == 2)
            f.cs.has_unflushed_xfer_write = true;
         else if (neg == 3)
            f.cs.has_unflushed_sparse_xfer_dst = true;
         else if (neg == 4)
            f.cs.unflushed_avail = true;
         else if (neg == 5)
            f.cs.pending_gfx_visibility_flush = true;
         else if (neg == 6) {
            f.cs.sync.kind |= HK_SYNC_GFX;
            f.cs.fs2cs_flushed = false;
         } else if (neg == 7)
            f.cmd.current_cs.gfx = &f.cs;
         else if (neg == 8) {
            mb.srcStageMask |= comp;
            mb.srcAccessMask |= sw;
         } else {
            f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
         }
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &ib,
         };
         hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
         if (neg == 7)
            f.cmd.current_cs.gfx = NULL;
         assert(f.cs.stats.flushes == 1 && *tail == g17d_strong);
         assert(f.cs.memory_flush_end == f.cs.current);
         alias_copy_fixture_fini(&f);
      }
   }

#undef G17D_LAUNCH
#undef G17D_INIT
}

int
main(void)
{
   test_flush_capability_matches_stream();
   test_m5_indirect_refit_visibility();
   test_m5_indirect_arg_weak_barrier();
   test_g17p_flush_pending_indirect();
   test_g15s_flush_pending_indirect();
   test_pending_indirect_local();
   test_indirect_local_arg_flush();
   test_mixed_refit_arg_flush();
   test_pure_ssbo_narrows_between_launches(AGX_CHIP_G14X, 14);
   test_pure_ssbo_narrows_before_chunk_switch();
   test_conservative_cases_keep_default_word();
   test_full_word_and_overrides();
   test_stream_open_limits();
   test_g18g_merge_control_streams_preserves_barrier_splits();
   test_g18g_timestamp_query_copy_split();
   test_g18g_inpass_and_render_pack_barriers();
   test_g18g_app_dispatch_barrier_elision_guards();
   test_g18g_cdm_barrier_alias_scope_upgrade();
   test_g18g_merge_compute_resources_indirect_local();
   test_g18g_cdm_overlap_preservation();
   test_g17p_query_reset_skips_alias_site();
   test_precomp_and_dispatch_explicit_barriers();
   test_defer_flush_g13(AGX_CHIP_G13G);
   test_defer_flush_g13(AGX_CHIP_G13X);
   test_defer_flush_g13(AGX_CHIP_G14G);
   test_defer_flush_g13(AGX_CHIP_G14X);
   test_agx3_war_and_layout_barrier_flushes();
   test_agx3_defer_xfer_visibility_flush();
   test_agx3_xfer_chain_orders_uploads();
   test_agx3_xfer_chain_links();
   test_g17p_indirect_ssbo_weak_barrier();
   test_agx3b_native_indirect_groups_g15_barrier();
   test_cdm_stream_has_images_reset_after_full_flush();
   test_cdm_war_exec_only_narrowing();
   test_wave7_cdm_flush_narrowing();
   test_g17p_scoped_alias_fd();
   test_agx2_cdm_barrier_tracking_regressions();
   test_agx3_coherent_global_store_xfer_barrier();
   test_agx3_coherent_xfer_pure_ssbo_compute_deferral();
   test_agx3_xfer_batched_att_and_ro_tex_deferral();
   test_buffer_has_one_address();
   test_agx3_one_address_copy_stream_flushes();
   test_agx3_one_address_copy_consumers();
   test_agx3_one_address_copy_barrier_scope();
   test_agx3_one_address_copy_chains();
   test_agx3_deferred_xfer_flush_across_query_reset();
   test_agx3_deferred_att_flush_across_query_reset();
   test_agx3_deferred_barrier_behind_strong_tail();
   test_agx3_tiled_upload_pending_barrier_keep();
   test_as_build_pure_ssbo_weak_barrier();
   test_fs2cs_stream_war_and_disjoint_att_barriers();
   test_fs2cs_deferred_att_barrier();
   test_fs2cs_att_barrier_orders_reads();
   test_agx3_ray_traversal_ssbo_weak_barrier();
   test_agx3_ray_traversal_batched_as_build();
   test_agx3_rt_pipeline_ssbo_weak_barrier();
   test_agx3_indirect_vdm_deferred_flush();
   test_agx3_dgc_prep_deferred_flush();
   test_pre_gfx_overlap_classes();
   test_agx3_linear_image_buffer_alias_tracking();
   test_wsi_linear_swapchain_alias_tracking();
   test_agx3_optimal_image_and_buffer_only_barriers();
   test_agx3_read_only_first_scope();
   test_agx3_preprocess_reads_are_indirect();
   test_agx2_meta_overlap_and_global_store_coalescing();
   test_agx3_mip_chain_coherent_xfer_coalescing();
   test_agx3_defer_gfx_visibility_flush();
   test_agx3_defer_optimal_image_write_flush();
   test_agx3_read_only_vdm_src_and_mem_write_dst();
   test_m5_preamble_end_stream_flush();
   test_explicit_query_and_agx2_overlap_barriers();
   test_agx3_memory_read_deferred_cdm_flush();
   test_g15_indirect_geom_in_place_upgrade();
   test_fs2cs_stream_flushed_unblocks_compute_and_end_stream();
   test_fs2cs_war_weak_ordering_and_ssbo_flush_precision();
   test_agx3_batched_xfer_write_and_pure_compute_xfer_barrier();
   test_agx3_batched_src_preprocess_with_memory_write();
   test_agx3_optimal_image_memory_read_and_layout_transitions();
   test_agx3_compute_to_xfer_weak_and_precomp_global_mem();
   test_fs2cs_preserves_optimal_images_only();
   test_agx2_reads_only_and_deferred_vis_flushes();
   test_agx2_copy_pending_and_hoist();
   test_opt_img_alias_scoping_and_selective_sites();
   test_copy_batch_interval_conflicts_and_packing();
   test_agx3_buffer_only_with_images_and_all_gfx_weak();
   test_agx2_va_alias_cdm_barrier_upgrade();
   test_ro_shadow_merge_and_selective_sites();
   test_ro_shadow_per_stream_scoping_and_soundness();
   test_sparse_ro_xfer_write_memory_flush();
   test_agx3_optimal_image_interleaved_buffer_xfer_and_flush_space();
   test_agx3_linear_image_buffer_subrange_alias();
   test_agx3_clean_vis_layout_undef_and_cond_render();
   test_agx3_pure_buffer_xfer_optimal_image_coexistence();
   test_agx3_per_image_cdm_bloom_deferral();
   test_agx3_non_cdm_src_only_and_batched_att_xfer_mem_write();
   test_fs2cs_color_att_write_bloom_scoping();
   test_pre_gfx_weak_end_flush_and_agx2_dgc();
   test_agx3_pure_buffer_xfer_bindless_indirect_and_clean_barriers();
   test_uab_set_isolation_and_coherent_xfer_barriers();
   test_g18g_pipeline_barrier_host_flush();
   test_g17d_safe_zero_write_and_stream_close_fast_paths();
   printf("hk_cdm_barrier_stream: all checks passed\n");
   return 0;
}
