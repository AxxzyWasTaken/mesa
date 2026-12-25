/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Stage-scoped same-queue lowered semaphore waits (hk_sync_wait_dst_kinds,
 * hk_sync_apply_wait_tails, hk_sync_queue_stamp_tail) exercised through the
 * real hk_sync resolver on CPU-allocated streams; no GPU or DRM calls.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/bitscan.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_queue.h"

static unsigned tests, failures;

#define T(name, cond)                                                          \
   do {                                                                        \
      const bool ok_ = (cond);                                                 \
      tests++;                                                                 \
      failures += !ok_;                                                        \
      printf("%s %s\n", ok_ ? "PASS" : "FAIL", name);                          \
   } while (0)

void
hk_zclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi)
{
}

uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
}

void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (cs->query_reset_pending)
      abort();
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_dgc_patch_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_vdm_truncate_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_tess_batch_flush(struct hk_cmd_buffer *cmd)
{
   abort();
}

void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   abort();
}

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   abort();
}

void
hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                       uint64_t address, uint64_t size, uint32_t value)
{
   abort();
}

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                        uint32_t size, uint32_t alignment,
                        enum hk_cmd_bo_type type)
{
   abort();
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   abort();
}

static char *arena;
static size_t arena_used;
#define ARENA_SIZE (32u << 20)

static void *
test_alloc(size_t size)
{
   size = ALIGN_POT(size, 64);
   if (!arena)
      arena = malloc(ARENA_SIZE);
   if (!arena || size > ARENA_SIZE - arena_used) {
      fputs("Failed to allocate wait-stage test fixture\n", stderr);
      exit(EXIT_FAILURE);
   }
   void *ptr = arena + arena_used;
   arena_used += size;
   return memset(ptr, 0, size);
}

static void
reset_arena(void)
{
   arena_used = 0;
}

static struct hk_image images[2];

static void
init_images(void)
{
   uint64_t addr = 0x40000000, seen = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      do {
         addr += 0x10000;
      } while (hk_sync_image_bloom(addr) & seen);
      seen |= hk_sync_image_bloom(addr);
      images[i].vk.base.type = VK_OBJECT_TYPE_IMAGE;
      images[i].plane_count = 1;
      images[i].planes[0].addr = addr;
   }
}

static struct hk_device *
new_device(enum agx_chip chip)
{
   struct hk_device *dev = test_alloc(sizeof(*dev));
   dev->dev.chip = chip;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   dev->load_hazard_frag = true;
   return dev;
}

static struct hk_queue *
new_queue(void)
{
   struct hk_queue *q = test_alloc(sizeof(*q));
   q->sync.exact_prior = true;
   q->sync.direct_single_footprints = true;
   q->sync.precise_tile_evictions = true;
   return q;
}

static struct hk_cmd_buffer *
new_cmd(struct hk_device *dev)
{
   struct hk_cmd_buffer *cmd = test_alloc(sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   util_dynarray_init(&cmd->sync_pass_records, NULL);
   return cmd;
}

static struct hk_cs *
record_render(struct hk_cmd_buffer *cmd, const struct hk_image *target,
              const struct hk_image *vtx_read)
{
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_VDM;
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = hk_image_att_bloom_cmd(cmd, &target->vk);
   const uint64_t addr = target->planes[0].addr;
   hk_sync_pass_footprint_va(cmd, &target->vk, 0, 0, 1, 256, 128,
                             (VkRect2D){{0, 0}, {256, 128}}, false, false,
                             true, addr, addr + 0x10000);
   hk_sync_pass_footprints_done(cmd);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, false);
   if (vtx_read)
      hk_sync_vertex_images_bloom(cmd, cs, hk_image_att_bloom(&vtx_read->vk));
   hk_sync_end_rendering(cmd, false);
   return cs;
}

static struct hk_cs *
record_compute(struct hk_cmd_buffer *cmd, bool indirect)
{
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_CDM;
   cmd->sync.indirect = indirect;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, true);
   cmd->sync.indirect = false;
   return cs;
}

static struct hk_cs *
record_xfer(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_CDM;
   cmd->sync.kind_override = HK_SYNC_XFER;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, true);
   cmd->sync.kind_override = 0;
   return cs;
}

static void
record_mem_barrier(struct hk_cmd_buffer *cmd, VkPipelineStageFlags2 src,
                   VkPipelineStageFlags2 dst)
{
   const VkMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = dst,
      .dstAccessMask =
         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &b,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep, true);
}

static void
finish_cmd(struct hk_cmd_buffer *cmd)
{
   hk_sync_fold_att_barrier(cmd);
   hk_sync_fold_barrier_skip(cmd);
   hk_sync_fold_cdm_ro_img_barriers(cmd);
}

/* Apply a lowered same-queue wait with the given stage mask and ordinals
 * onto q (mirroring queue_submit_recordings_inner) and resolve cmds[]. */
static bool
submit_with_wait(struct hk_queue *q, struct hk_cmd_buffer *const *cmds,
                 unsigned count, VkPipelineStageFlags2 wait_stages,
                 uint64_t wait_vdm, uint64_t wait_cdm, uint64_t completed,
                 bool *tail_raised_out)
{
   uint64_t wait_floor[HK_SYNC_NUM_SQ] = {0};
   uint64_t wait_tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ] = {{0}};
   bool has_wait_tail = false;

   if (wait_vdm || wait_cdm) {
      const uint16_t dst_kinds = hk_sync_wait_dst_kinds(wait_stages);
      const bool full_floor = (dst_kinds & HK_SYNC_ALL) == HK_SYNC_ALL;
      if (dst_kinds)
         has_wait_tail = true;
      const uint64_t ord[HK_SYNC_NUM_SQ] = {wait_vdm, wait_cdm};
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (!ord[sq])
            continue;
         if (full_floor)
            wait_floor[sq] = ord[sq];
         u_foreach_bit(k, dst_kinds)
            wait_tail[k][sq] = ord[sq];
      }
   }

   q->drm.timeline_value++;
   const uint64_t stamp_before[HK_SYNC_NUM_SQ] = {
      has_wait_tail ? hk_sync_queue_stamp_tail(&q->sync, HK_SYNC_VDM) : 0,
      has_wait_tail ? hk_sync_queue_stamp_tail(&q->sync, HK_SYNC_CDM) : 0,
   };
   if (has_wait_tail)
      hk_sync_apply_wait_tails(&q->sync, wait_tail);
   memcpy(q->sync.wait_floor, wait_floor, sizeof(wait_floor));

   bool tail_raised = false;
   const bool ok = hk_sync_resolve_submit_ex(q, cmds, count, false, false,
                                             completed, NULL, &tail_raised);
   if (ok && has_wait_tail &&
       (hk_sync_queue_stamp_tail(&q->sync, HK_SYNC_VDM) >
           stamp_before[HK_SYNC_VDM] ||
        hk_sync_queue_stamp_tail(&q->sync, HK_SYNC_CDM) >
           stamp_before[HK_SYNC_CDM])) {
      tail_raised = true;
   }
   memset(q->sync.wait_floor, 0, sizeof(q->sync.wait_floor));
   if (tail_raised_out)
      *tail_raised_out = tail_raised;
   return ok;
}

static void
seed_producer(struct hk_device *dev, struct hk_queue *q,
              uint64_t *vdm_ord, uint64_t *cdm_ord)
{
   struct hk_cmd_buffer *cb = new_cmd(dev);
   record_render(cb, &images[0], NULL);
   record_compute(cb, false);
   finish_cmd(cb);
   T("seed producer submit succeeds",
     submit_with_wait(q, &cb, 1, 0, 0, 0, 0, NULL));
   *vdm_ord = q->sync.submitted[HK_SYNC_VDM];
   *cdm_ord = q->sync.submitted[HK_SYNC_CDM];
   util_dynarray_fini(&cb->sync_pass_records);
}

static void
test_wait_dst_kinds_mapping(void)
{
   const uint16_t full_all =
      hk_sync_full_kinds(HK_SYNC_ALL) | HK_SYNC_GFX_INDIRECT |
      HK_SYNC_CHAIN_CLASSES;

   T("stage mask 0 fails closed to all classes",
     hk_sync_wait_dst_kinds(0) == full_all);
   T("ALL_COMMANDS covers all classes",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) == full_all);
   T("TOP_OF_PIPE covers all classes",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) == full_all);
   T("unknown stage bit fails closed to all classes",
     hk_sync_wait_dst_kinds(1ULL << 60) == full_all);

   T("FRAGMENT_SHADER maps strictly to HK_SYNC_GFX_FRAG",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) ==
        HK_SYNC_GFX_FRAG);
   T("COLOR_ATTACHMENT_OUTPUT maps strictly to HK_SYNC_GFX_FRAG",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) ==
        HK_SYNC_GFX_FRAG);
   T("EARLY|LATE_FRAGMENT_TESTS map strictly to HK_SYNC_GFX_FRAG",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT) ==
        HK_SYNC_GFX_FRAG);

   T("COMPUTE_SHADER maps strictly to HK_SYNC_COMPUTE",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) ==
        HK_SYNC_COMPUTE);
   T("TRANSFER maps strictly to HK_SYNC_XFER",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_TRANSFER_BIT) == HK_SYNC_XFER);
   T("COPY|BLIT|CLEAR|RESOLVE map strictly to HK_SYNC_XFER",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_COPY_BIT |
                            VK_PIPELINE_STAGE_2_BLIT_BIT |
                            VK_PIPELINE_STAGE_2_CLEAR_BIT |
                            VK_PIPELINE_STAGE_2_RESOLVE_BIT) == HK_SYNC_XFER);

   const uint16_t vs = hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
   T("VERTEX_SHADER covers graphics + GEOM chain, excluding compute/xfer",
     (vs & hk_sync_full_kinds(HK_SYNC_GFX)) == hk_sync_full_kinds(HK_SYNC_GFX) &&
     (vs & HK_SYNC_CHAIN_GEOM) != 0 &&
     (vs & (HK_SYNC_COMPUTE | HK_SYNC_XFER | HK_SYNC_CHAIN_INPUT)) == 0);

   const uint16_t ag = hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
   T("ALL_GRAPHICS covers graphics, indirect compute, and chains, excluding direct compute/xfer",
     (ag & hk_sync_full_kinds(HK_SYNC_GFX)) == hk_sync_full_kinds(HK_SYNC_GFX) &&
     (ag & HK_SYNC_GFX_INDIRECT) != 0 &&
     (ag & HK_SYNC_CHAIN_CLASSES) == HK_SYNC_CHAIN_CLASSES &&
     (ag & (HK_SYNC_COMPUTE | HK_SYNC_XFER)) == 0);

   T("BOTTOM_OF_PIPE stalls no GPU stage class",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT) == 0);
   T("HOST stalls no GPU stage class",
     hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_HOST_BIT) == 0);
}

static void
test_fragment_wait_preserves_ta_cdm_xfer_overlap(enum agx_chip chip)
{
   reset_arena();
   struct hk_device *dev = new_device(chip);
   struct hk_queue *q = new_queue();
   uint64_t vdm0 = 0, cdm0 = 0;
   seed_producer(dev, q, &vdm0, &cdm0);

   struct hk_cmd_buffer *cb = new_cmd(dev);
   struct hk_cs *ren = record_render(cb, &images[1], NULL);
   struct hk_cs *comp = record_compute(cb, false);
   struct hk_cs *xfer = record_xfer(cb);
   finish_cmd(cb);

   bool tail_raised = false;
   T("FRAGMENT_SHADER wait submit resolves",
     submit_with_wait(q, &cb, 1, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                      vdm0, cdm0, 0, &tail_raised));
   T("FRAGMENT_SHADER wait splits TA off VDM and CDM priors",
     ren->sync.resolved.ta_split &&
     ren->sync.resolved.prior[HK_SYNC_VDM] == vdm0 &&
     ren->sync.resolved.prior[HK_SYNC_CDM] == cdm0 &&
     ren->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
     ren->sync.resolved.prior_ta[HK_SYNC_CDM] == 0);
   T("FRAGMENT_SHADER wait does not stall CDM compute",
     comp->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     comp->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
     comp->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
     comp->sync.resolved.prior[HK_SYNC_CDM] == 0);
   T("FRAGMENT_SHADER wait does not stall CDM transfer",
     xfer->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     xfer->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
     xfer->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
     xfer->sync.resolved.prior[HK_SYNC_CDM] == 0);
   T("FRAGMENT_SHADER wait does not raise stamp_tail", !tail_raised);

   util_dynarray_fini(&cb->sync_pass_records);
}

static void
test_compute_and_xfer_and_graphics_isolation(void)
{
   /* COMPUTE_SHADER wait stalls only compute, never renders or transfers. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();
      uint64_t vdm0 = 0, cdm0 = 0;
      seed_producer(dev, q, &vdm0, &cdm0);

      struct hk_cmd_buffer *cb = new_cmd(dev);
      struct hk_cs *ren = record_render(cb, &images[1], NULL);
      struct hk_cs *xfer = record_xfer(cb);
      struct hk_cs *comp = record_compute(cb, false);
      finish_cmd(cb);

      bool tail_raised = false;
      T("COMPUTE_SHADER wait resolves",
        submit_with_wait(q, &cb, 1, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         vdm0, cdm0, 0, &tail_raised));
      T("COMPUTE_SHADER wait leaves render unblocked in both TA and FRAG",
        ren->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
        ren->sync.resolved.prior[HK_SYNC_CDM] == 0 &&
        ren->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
        ren->sync.resolved.prior_ta[HK_SYNC_CDM] == 0);
      T("COMPUTE_SHADER wait leaves transfer unblocked",
        xfer->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
        xfer->sync.resolved.prior[HK_SYNC_CDM] == 0);
      T("COMPUTE_SHADER wait orders compute after producer VDM and CDM",
        comp->sync.resolved.prior[HK_SYNC_VDM] == vdm0 &&
        comp->sync.resolved.prior[HK_SYNC_CDM] == cdm0);
      T("COMPUTE_SHADER wait does not raise stamp_tail", !tail_raised);
      util_dynarray_fini(&cb->sync_pass_records);
   }

   /* TRANSFER wait stalls only transfer, never renders or compute. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();
      uint64_t vdm0 = 0, cdm0 = 0;
      seed_producer(dev, q, &vdm0, &cdm0);

      struct hk_cmd_buffer *cb = new_cmd(dev);
      struct hk_cs *ren = record_render(cb, &images[1], NULL);
      struct hk_cs *comp = record_compute(cb, false);
      struct hk_cs *xfer = record_xfer(cb);
      finish_cmd(cb);

      bool tail_raised = false;
      T("TRANSFER wait resolves",
        submit_with_wait(q, &cb, 1, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         vdm0, cdm0, 0, &tail_raised));
      T("TRANSFER wait leaves render unblocked",
        ren->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
        ren->sync.resolved.prior[HK_SYNC_CDM] == 0);
      T("TRANSFER wait leaves compute unblocked",
        comp->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
        comp->sync.resolved.prior[HK_SYNC_CDM] == 0);
      T("TRANSFER wait orders transfer after producer VDM and CDM",
        xfer->sync.resolved.prior[HK_SYNC_VDM] == vdm0 &&
        xfer->sync.resolved.prior[HK_SYNC_CDM] == cdm0);
      T("TRANSFER wait does not raise stamp_tail", !tail_raised);
      util_dynarray_fini(&cb->sync_pass_records);
   }

   /* ALL_GRAPHICS wait orders renders and indirect compute, not direct compute
    * or transfer. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();
      uint64_t vdm0 = 0, cdm0 = 0;
      seed_producer(dev, q, &vdm0, &cdm0);

      struct hk_cmd_buffer *cb = new_cmd(dev);
      struct hk_cs *ren = record_render(cb, &images[1], NULL);
      struct hk_cs *direct = record_compute(cb, false);
      struct hk_cs *indirect = record_compute(cb, true);
      struct hk_cs *xfer = record_xfer(cb);
      finish_cmd(cb);

      bool tail_raised = false;
      T("ALL_GRAPHICS wait resolves",
        submit_with_wait(q, &cb, 1, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                         vdm0, cdm0, 0, &tail_raised));
      T("ALL_GRAPHICS wait orders both TA and FRAG of render",
        ren->sync.resolved.prior[HK_SYNC_VDM] == vdm0 &&
        ren->sync.resolved.prior[HK_SYNC_CDM] == cdm0 &&
        ren->sync.resolved.prior_ta[HK_SYNC_VDM] == vdm0 &&
        ren->sync.resolved.prior_ta[HK_SYNC_CDM] == cdm0);
      T("ALL_GRAPHICS wait leaves direct compute unblocked",
        direct->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
        direct->sync.resolved.prior[HK_SYNC_CDM] == 0);
      T("ALL_GRAPHICS wait orders indirect compute via HK_SYNC_GFX_INDIRECT",
        indirect->sync.resolved.prior[HK_SYNC_VDM] == vdm0 &&
        indirect->sync.resolved.prior[HK_SYNC_CDM] == cdm0);
      T("ALL_GRAPHICS wait leaves transfer unblocked",
        xfer->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
        xfer->sync.resolved.prior[HK_SYNC_CDM] == 0);
      T("ALL_GRAPHICS wait does not raise stamp_tail", !tail_raised);
      util_dynarray_fini(&cb->sync_pass_records);
   }
}

static void
test_cross_submit_persistence_and_chains(void)
{
   /* Wait(FRAGMENT_SHADER) on a compute-only submit persists into the next
    * submit's render (splitting TA) and chains through FRAGMENT -> COMPUTE
    * while NOT chaining through VERTEX -> COMPUTE. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();
      uint64_t vdm0 = 0, cdm0 = 0;
      seed_producer(dev, q, &vdm0, &cdm0);

      /* Submit 2 waits on FRAGMENT_SHADER and runs only compute. */
      struct hk_cmd_buffer *cb2 = new_cmd(dev);
      struct hk_cs *comp2 = record_compute(cb2, false);
      finish_cmd(cb2);
      T("submit 2 with FRAGMENT wait resolves",
        submit_with_wait(q, &cb2, 1, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         vdm0, cdm0, 0, NULL));
      T("submit 2 compute runs without stalling on FRAGMENT wait",
        comp2->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
        comp2->sync.resolved.prior[HK_SYNC_CDM] == 0);

      /* Submit 3 runs a non-chaining VERTEX -> COMPUTE barrier and a render.
       * The barrier orders after the earlier VDM render's vertex stage directly,
       * but must NOT falsely chain the FRAGMENT wait's CDM ordinal. */
      struct hk_cmd_buffer *cb3 = new_cmd(dev);
      record_mem_barrier(cb3, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      struct hk_cs *comp3 = record_compute(cb3, false);
      struct hk_cs *ren3 = record_render(cb3, &images[1], NULL);
      finish_cmd(cb3);
      T("submit 3 resolves",
        submit_with_wait(q, &cb3, 1, 0, 0, 0, 0, NULL));
      T("VERTEX -> COMPUTE barrier does not falsely chain FRAGMENT wait CDM",
        comp3->sync.resolved.prior[HK_SYNC_CDM] == 0);
      T("persisted FRAGMENT wait orders submit 3 render FRAG while keeping TA split",
        ren3->sync.resolved.ta_split &&
        ren3->sync.resolved.prior[HK_SYNC_VDM] == vdm0 &&
        ren3->sync.resolved.prior[HK_SYNC_CDM] == cdm0 &&
        ren3->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
        ren3->sync.resolved.prior_ta[HK_SYNC_CDM] == 0);

      /* Submit 4 chains FRAGMENT -> COMPUTE and must inherit producer ordinals. */
      struct hk_cmd_buffer *cb4 = new_cmd(dev);
      record_mem_barrier(cb4, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      struct hk_cs *comp4 = record_compute(cb4, false);
      finish_cmd(cb4);
      T("submit 4 resolves",
        submit_with_wait(q, &cb4, 1, 0, 0, 0, 0, NULL));
      T("FRAGMENT -> COMPUTE barrier chains persisted FRAGMENT wait",
        comp4->sync.resolved.prior[HK_SYNC_VDM] >= vdm0 &&
        comp4->sync.resolved.prior[HK_SYNC_CDM] >= cdm0);

      util_dynarray_fini(&cb2->sync_pass_records);
      util_dynarray_fini(&cb3->sync_pass_records);
      util_dynarray_fini(&cb4->sync_pass_records);
   }

   /* CDM-only producer (no earlier graphics work at all): VERTEX -> COMPUTE
    * does not chain FRAGMENT wait, while FRAGMENT -> COMPUTE chains strictly
    * through persisted tail[HK_SYNC_GFX_FRAG][CDM]. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();

      struct hk_cmd_buffer *cb1 = new_cmd(dev);
      record_compute(cb1, false);
      finish_cmd(cb1);
      T("cdm-only producer resolves",
        submit_with_wait(q, &cb1, 1, 0, 0, 0, 0, NULL));
      const uint64_t cdm0 = q->sync.submitted[HK_SYNC_CDM];

      struct hk_cmd_buffer *cb2 = new_cmd(dev);
      record_mem_barrier(cb2, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      struct hk_cs *comp2 = record_compute(cb2, false);
      finish_cmd(cb2);
      T("FRAGMENT wait + VERTEX->COMPUTE does not chain CDM-only producer",
        submit_with_wait(q, &cb2, 1, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         0, cdm0, 0, NULL) &&
        comp2->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
        comp2->sync.resolved.prior[HK_SYNC_CDM] == 0);

      struct hk_cmd_buffer *cb3 = new_cmd(dev);
      record_mem_barrier(cb3, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      struct hk_cs *comp3 = record_compute(cb3, false);
      finish_cmd(cb3);
      T("persisted FRAGMENT wait + FRAGMENT->COMPUTE chains CDM-only producer",
        submit_with_wait(q, &cb3, 1, 0, 0, 0, 0, NULL) &&
        comp3->sync.resolved.prior[HK_SYNC_CDM] == cdm0);

      util_dynarray_fini(&cb1->sync_pass_records);
      util_dynarray_fini(&cb2->sync_pass_records);
      util_dynarray_fini(&cb3->sync_pass_records);
   }
}

static void
test_bloom_widening_retired_pruning_and_undo(void)
{
   /* Narrow tail_cdm_img_bloom at the SAME ordinal as a wait covering
    * HK_SYNC_GFX_IMG must widen to UINT64_MAX so a render sampling a
    * different image still orders its TA after the producer CDM. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();
      uint64_t vdm0 = 0, cdm0 = 0;
      seed_producer(dev, q, &vdm0, &cdm0);

      const unsigned img_k = util_logbase2(HK_SYNC_GFX_IMG);
      q->sync.tail[img_k][HK_SYNC_CDM] = cdm0;
      q->sync.tail_cdm_img_bloom = hk_image_att_bloom(&images[0].vk);

      uint64_t wt[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ] = {{0}};
      wt[img_k][HK_SYNC_CDM] = cdm0;
      hk_sync_apply_wait_tails(&q->sync, wt);

      struct hk_cmd_buffer *cb = new_cmd(dev);
      struct hk_cs *ren = record_render(cb, &images[1], &images[1]);
      finish_cmd(cb);

      q->drm.timeline_value++;
      T("equal-ordinal wait widens narrow tail_cdm_img_bloom for other images",
        q->sync.tail_cdm_img_bloom == UINT64_MAX &&
        hk_sync_resolve_submit_ex(q, &cb, 1, false, false, 0, NULL, NULL) &&
        ren->sync.resolved.prior_ta[HK_SYNC_CDM] == cdm0);
      util_dynarray_fini(&cb->sync_pass_records);
   }

   /* Retired ordinals are skipped by hk_sync_apply_wait_tails(). */
   {
      reset_arena();
      struct hk_queue *q = new_queue();
      q->sync.retired_ord[HK_SYNC_VDM] = 5;
      q->sync.retired_ord[HK_SYNC_CDM] = 8;

      uint64_t wt[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ] = {{0}};
      const unsigned frag_k = util_logbase2(HK_SYNC_GFX_FRAG);
      wt[frag_k][HK_SYNC_VDM] = 5;
      wt[frag_k][HK_SYNC_CDM] = 9;
      hk_sync_apply_wait_tails(&q->sync, wt);
      T("retired wait ordinal is not re-introduced into tail",
        q->sync.tail[frag_k][HK_SYNC_VDM] == 0 &&
        q->sync.tail[frag_k][HK_SYNC_CDM] == 9);
   }

   /* Refusal rollback via hk_sync_queue_undo_rollback() restores wait tails
    * and tail_cdm_img_bloom cleanly. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();
      uint64_t vdm0 = 0, cdm0 = 0;
      seed_producer(dev, q, &vdm0, &cdm0);

      const unsigned frag_k = util_logbase2(HK_SYNC_GFX_FRAG);
      const unsigned img_k = util_logbase2(HK_SYNC_GFX_IMG);
      q->sync.tail[img_k][HK_SYNC_CDM] = cdm0;
      const uint64_t orig_bloom = hk_image_att_bloom(&images[0].vk);
      q->sync.tail_cdm_img_bloom = orig_bloom;

      hk_sync_queue_undo_begin(&q->sync, &q->sync_undo);
      uint64_t wt[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ] = {{0}};
      wt[frag_k][HK_SYNC_VDM] = vdm0;
      wt[img_k][HK_SYNC_CDM] = cdm0;
      hk_sync_apply_wait_tails(&q->sync, wt);
      T("wait tails mutate under active undo log",
        q->sync.tail[frag_k][HK_SYNC_VDM] == vdm0 &&
        q->sync.tail_cdm_img_bloom == UINT64_MAX);
      hk_sync_queue_undo_rollback(&q->sync, &q->sync_undo);
      T("undo rollback restores wait tails and tail_cdm_img_bloom",
        q->sync.tail[frag_k][HK_SYNC_VDM] == 0 &&
        q->sync.tail_cdm_img_bloom == orig_bloom);
   }

   /* ALL_COMMANDS / stage_mask==0 raises stamp_tail (tail_raised) and orders
    * every stage class and host flush prefix. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();
      uint64_t vdm0 = 0, cdm0 = 0;
      seed_producer(dev, q, &vdm0, &cdm0);

      struct hk_cmd_buffer *cb = new_cmd(dev);
      struct hk_cs *ren = record_render(cb, &images[1], NULL);
      struct hk_cs *comp = record_compute(cb, false);
      struct hk_cs *xfer = record_xfer(cb);
      finish_cmd(cb);

      bool tail_raised = false;
      T("ALL_COMMANDS wait resolves and raises stamp_tail",
        submit_with_wait(q, &cb, 1, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         vdm0, cdm0, 0, &tail_raised) &&
        tail_raised &&
        hk_sync_queue_stamp_tail(&q->sync, HK_SYNC_VDM) == vdm0 &&
        hk_sync_queue_stamp_tail(&q->sync, HK_SYNC_CDM) == cdm0);
      T("ALL_COMMANDS wait orders render TA+FRAG, compute, and transfer",
        ren->sync.resolved.prior[HK_SYNC_VDM] == vdm0 &&
        ren->sync.resolved.prior_ta[HK_SYNC_VDM] == vdm0 &&
        comp->sync.resolved.prior[HK_SYNC_CDM] == cdm0 &&
        xfer->sync.resolved.prior[HK_SYNC_VDM] == vdm0);
      util_dynarray_fini(&cb->sync_pass_records);
   }

   /* Multi-wait union: VERTEX_SHADER at ordinal 1 + FRAGMENT_SHADER at
    * ordinal 2 splits TA=1, FRAG=2. */
   {
      reset_arena();
      struct hk_device *dev = new_device(AGX_CHIP_G17S);
      struct hk_queue *q = new_queue();
      uint64_t vdm1 = 0, cdm1 = 0, vdm2 = 0, cdm2 = 0;
      seed_producer(dev, q, &vdm1, &cdm1);
      seed_producer(dev, q, &vdm2, &cdm2);

      uint64_t wt[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ] = {{0}};
      const uint16_t vs_kinds =
         hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
      const uint16_t fs_kinds =
         hk_sync_wait_dst_kinds(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
      u_foreach_bit(k, vs_kinds)
         wt[k][HK_SYNC_VDM] = MAX2(wt[k][HK_SYNC_VDM], vdm1);
      u_foreach_bit(k, fs_kinds)
         wt[k][HK_SYNC_VDM] = MAX2(wt[k][HK_SYNC_VDM], vdm2);

      struct hk_cmd_buffer *cb = new_cmd(dev);
      struct hk_cs *ren = record_render(cb, &images[1], NULL);
      finish_cmd(cb);

      q->drm.timeline_value++;
      hk_sync_apply_wait_tails(&q->sync, wt);
      T("multi-wait union resolves",
        hk_sync_resolve_submit_ex(q, &cb, 1, false, false, 0, NULL, NULL));
      T("multi-wait VERTEX(ord 1) + FRAGMENT(ord 2) gives TA=1, FRAG=2",
        ren->sync.resolved.ta_split &&
        ren->sync.resolved.prior_ta[HK_SYNC_VDM] == vdm1 &&
        ren->sync.resolved.prior[HK_SYNC_VDM] == vdm2);
      util_dynarray_fini(&cb->sync_pass_records);
   }
}

int
main(void)
{
   init_images();
   test_wait_dst_kinds_mapping();
   test_fragment_wait_preserves_ta_cdm_xfer_overlap(AGX_CHIP_G14G);
   test_fragment_wait_preserves_ta_cdm_xfer_overlap(AGX_CHIP_G17P);
   test_fragment_wait_preserves_ta_cdm_xfer_overlap(AGX_CHIP_G17S);
   test_fragment_wait_preserves_ta_cdm_xfer_overlap(AGX_CHIP_G18G);
   test_compute_and_xfer_and_graphics_isolation();
   test_cross_submit_persistence_and_chains();
   test_bloom_widening_retired_pruning_and_undo();
   free(arena);
   printf("RESULT checks=%u failures=%u\n", tests, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
