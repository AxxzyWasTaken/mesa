/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only regression tests for consecutive cs + pre_gfx CDM stream fusion
 * across agx3b (G15S, G16G, G17P), agx3c (G17S), and agx3d (G18G) GPUs. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "vk_alloc.h"

VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format,
                            ...);

VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   (void)object;
   (void)file;
   (void)line;
   (void)format;
   return error;
}

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   uint8_t streams_buf[16 * 1024 * 64];
};

static struct fixture g_fixture;

static const enum agx_chip k_chips[] = {
   AGX_CHIP_G15S,
   AGX_CHIP_G16G,
   AGX_CHIP_G17P,
   AGX_CHIP_G17S,
   AGX_CHIP_G18G,
};

static uint32_t
chip_gen(enum agx_chip chip)
{
   switch (chip) {
   case AGX_CHIP_G15S:
      return 15;
   case AGX_CHIP_G16G:
      return 16;
   case AGX_CHIP_G17P:
   case AGX_CHIP_G17S:
      return 17;
   case AGX_CHIP_G18G:
      return 18;
   default:
      return 17;
   }
}

static void
fixture_init(struct fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint32_t gen = chip_gen(chip);
   f->pdev.dev.chip = chip;
   f->pdev.dev.params.gpu_generation = gen;
   f->pdev.dev.params.num_clusters_total = 2;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   f->dev.dev.chip = chip;
   f->dev.dev.params.gpu_generation = gen;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                                DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   u_rwlock_init(&f->dev.host_alias.patch_lock);

   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);

   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   list_inithead(&f->cmd.control_streams);
   f->cmd.sparse_sites = UTIL_DYNARRAY_INIT;
   f->cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f->cmd.large_bos = UTIL_DYNARRAY_INIT;
   f->cmd.uploader.streams.map = f->streams_buf;
   f->cmd.uploader.streams.capacity = sizeof(f->streams_buf);
   f->cmd.uploader.streams.base = UINT64_C(0x20000000);
}

static void
fixture_fini(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.large_bos);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
}

static struct hk_cs *
create_stream(struct fixture *f, struct hk_cs **slot, bool compute,
              uint8_t *buf, size_t cap, uint32_t cmds, uint8_t fill_byte,
              bool ends_strong)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(cs != NULL);
   cs->cmd = &f->cmd;
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   cs->start = buf;
   cs->end = buf + cap;
   cs->stats.cmds = cmds;
   cs->stats.calls = cmds;

   const size_t payload = 64;
   assert(cap >= payload + 64);
   memset(buf, fill_byte, payload);

   if (compute) {
      uint8_t bar[AGX3_CDM_BARRIER_SIZE] = {0};
      if (f->dev.dev.chip == AGX_CHIP_G18G) {
         /* G18G launches always end in an inline flags=5 strong flush. */
         assert(hk_cdm_pack_visibility_flush(&f->dev, false, bar));
         memcpy(buf + payload - AGX3_CDM_BARRIER_SIZE, bar, sizeof(bar));
         cs->current = buf + payload;
         cs->strong_flush_end = cs->current;
      } else if (ends_strong) {
         assert(hk_cdm_pack_visibility_flush(&f->dev, false, bar));
         memcpy(buf + payload - AGX3_CDM_BARRIER_SIZE, bar, sizeof(bar));
         cs->current = buf + payload;
         cs->strong_flush_end = cs->current;
      } else {
         const struct agx3_cdm_barrier_info weak = {
            .chip = f->dev.dev.chip,
            .flags = 0,
         };
         assert(agx3_cdm_barrier_pack(&weak, bar));
         memcpy(buf + payload - AGX3_CDM_BARRIER_SIZE, bar, sizeof(bar));
         cs->current = buf + payload;
         cs->weak_barrier_end = cs->current;
      }
   } else {
      cs->current = buf + payload;
   }

   if (compute && slot == &f->cmd.current_cs.pre_gfx && f->cmd.current_cs.gfx) {
      list_addtail(&cs->node, &f->cmd.current_cs.gfx->node);
   } else {
      list_addtail(&cs->node, &f->cmd.control_streams);
   }
   *slot = cs;
   hk_sync_stream_created(&f->cmd, cs, slot, compute);
   return cs;
}

static struct hk_queue
init_exact_queue(enum agx_chip chip)
{
   struct hk_queue q;
   memset(&q, 0, sizeof(q));
   q.sync.exact_prior = true;
   q.sync.stage_overlap = agx_chip_is_agx3_single_die(chip);
   return q;
}

/* 1. Positive case: cs (fill + cull dispatch) -> COMPUTE->DRAW_INDIRECT barrier
 *    -> BeginRendering -> pre_gfx (indirect VDM build) -> gfx fuses cs +
 *    pre_gfx into 1 CDM stream with an in-stream strong CDM visibility barrier
 *    and preserves the CDM -> GFX sync dependency across all agx3b/agx3c/agx3d
 *    GPUs. */
static void
test_positive_cs_pregfx_fusion_all_chips(void)
{
   static uint8_t buf_cs[0x1000], buf_pre[0x1000], buf_gfx[0x1000];

   for (unsigned i = 0; i < ARRAY_SIZE(k_chips); ++i) {
      const enum agx_chip chip = k_chips[i];

      /* 1a. cs ends in weak barrier (e.g. closed before barrier or pure-SSBO
       *     weak tail): fusion must upgrade the in-stream barrier to a strong
       *     visibility flush before appending pre_gfx. */
      {
         struct fixture *f = &g_fixture;
         fixture_init(f, chip);

         struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true,
                                          buf_cs, sizeof(buf_cs), 2, 0xaa,
                                          false /* weak tail */);
         hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
         f->cmd.current_cs.cs = NULL;

         hk_sync_begin_rendering(&f->cmd, false);
         f->cmd.state.gfx.render.color_att_count = 1;
         struct hk_cs *gfx = create_stream(f, &f->cmd.current_cs.gfx, false,
                                           buf_gfx, sizeof(buf_gfx), 1, 0xcc,
                                           true);
         f->cmd.state.indirect_vdm_recording = true;
         struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                           buf_pre, sizeof(buf_pre), 1, 0xbb,
                                           true);
         f->cmd.state.indirect_vdm_recording = false;
         pre->pre_gfx_writes_preamble = true;
         hk_sync_end_rendering(&f->cmd, false);
         f->cmd.current_cs.gfx = NULL;
         f->cmd.current_cs.pre_gfx = NULL;

         assert(list_length(&f->cmd.control_streams) == 3);
         assert(pre->sync.dep[HK_SYNC_CDM].cut == cs);
         assert(gfx->sync.dep[HK_SYNC_CDM].cut == pre);
         assert(gfx->sync.dep_ta[HK_SYNC_CDM].cut == pre);

         hk_cmd_buffer_merge_control_streams(&f->cmd);

         assert(list_length(&f->cmd.control_streams) == 2);
         struct hk_cs *first =
            list_first_entry(&f->cmd.control_streams, struct hk_cs, node);
         struct hk_cs *second =
            list_last_entry(&f->cmd.control_streams, struct hk_cs, node);
         assert(first == cs && second == gfx);
         assert(first->type == HK_CS_CDM && first->stats.cmds == 3);
         assert(first->pre_gfx_writes_preamble);
         assert(gfx->sync.dep[HK_SYNC_CDM].cut == first);
         assert(gfx->sync.dep_ta[HK_SYNC_CDM].cut == first);

         /* Verify exact in-stream strong CDM visibility barrier at cs/pre_gfx
          * boundary (offset 60..64) and pre_gfx payload right after (64..128). */
         uint8_t expected_bar[AGX3_CDM_BARRIER_SIZE];
         assert(hk_cdm_pack_visibility_flush(&f->dev, false, expected_bar));
         assert(memcmp(buf_cs + 64 - AGX3_CDM_BARRIER_SIZE, expected_bar,
                       sizeof(expected_bar)) == 0);
         assert(buf_cs[64] == 0xbb);
         assert((size_t)((uint8_t *)first->current - (uint8_t *)first->start) ==
                128);
         if (chip != AGX_CHIP_G18G)
            assert(first->stats.flushes == 1);

         struct hk_queue q = init_exact_queue(chip);
         struct hk_cmd_buffer *cbs[] = {&f->cmd};
         assert(hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, NULL));
         assert(first->sync.resolved.index == 1);
         assert(gfx->sync.resolved.barrier[HK_SYNC_CDM] == 1);
         assert(gfx->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);

         fixture_fini(f);
      }

      /* 1b. cs already ended in a strong visibility flush: fusion must not
       *     emit a duplicate barrier or extra bytes. */
      {
         struct fixture *f = &g_fixture;
         fixture_init(f, chip);

         struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true,
                                          buf_cs, sizeof(buf_cs), 2, 0xaa,
                                          true /* strong tail */);
         hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
         f->cmd.current_cs.cs = NULL;

         hk_sync_begin_rendering(&f->cmd, false);
         f->cmd.state.gfx.render.color_att_count = 1;
         struct hk_cs *gfx = create_stream(f, &f->cmd.current_cs.gfx, false,
                                           buf_gfx, sizeof(buf_gfx), 1, 0xcc,
                                           true);
         f->cmd.state.indirect_vdm_recording = true;
         create_stream(f, &f->cmd.current_cs.pre_gfx, true, buf_pre,
                       sizeof(buf_pre), 1, 0xbb, true);
         f->cmd.state.indirect_vdm_recording = false;
         hk_sync_end_rendering(&f->cmd, false);
         f->cmd.current_cs.gfx = NULL;
         f->cmd.current_cs.pre_gfx = NULL;

         hk_cmd_buffer_merge_control_streams(&f->cmd);
         assert(list_length(&f->cmd.control_streams) == 2);
         assert(cs->stats.cmds == 3 && cs->stats.flushes == 0);
         assert((size_t)((uint8_t *)cs->current - (uint8_t *)cs->start) == 128);
         assert(gfx->sync.dep[HK_SYNC_CDM].cut == cs);

         fixture_fini(f);
      }

      /* 1c. Fragment/image barrier between cs and gfx where indirect_vdm
       *     pre_gfx strips HK_SYNC_GFX_FRAG|IMG (so pre_gfx->dep[CDM].cut ==
       *     NULL while cmd->sync.req still references cs): fusion must still
       *     merge cs + pre_gfx because gfx already waits on pre_gfx. */
      {
         struct fixture *f = &g_fixture;
         fixture_init(f, chip);

         struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true,
                                          buf_cs, sizeof(buf_cs), 1, 0xaa, true);
         hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE,
                         HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
         f->cmd.current_cs.cs = NULL;

         hk_sync_begin_rendering(&f->cmd, false);
         f->cmd.state.gfx.render.color_att_count = 1;
         struct hk_cs *gfx = create_stream(f, &f->cmd.current_cs.gfx, false,
                                           buf_gfx, sizeof(buf_gfx), 1, 0xcc,
                                           true);
         f->cmd.state.indirect_vdm_recording = true;
         struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                           buf_pre, sizeof(buf_pre), 1, 0xbb,
                                           true);
         f->cmd.state.indirect_vdm_recording = false;
         assert(pre->sync.indirect_vdm_pre_gfx);
         assert(pre->sync.dep[HK_SYNC_CDM].cut == NULL);
         assert(pre->sync.pre_seq != 0);
         hk_sync_end_rendering(&f->cmd, false);
         f->cmd.current_cs.gfx = NULL;
         f->cmd.current_cs.pre_gfx = NULL;

         hk_cmd_buffer_merge_control_streams(&f->cmd);
         assert(list_length(&f->cmd.control_streams) == 2);
         assert(cs->stats.cmds == 2);
         assert(gfx->sync.dep[HK_SYNC_CDM].cut == cs);
         assert(gfx->sync.dep_ta[HK_SYNC_CDM].cut == cs);

         fixture_fini(f);
      }
   }
}

/* 2. Multi-pass sequence:
 *    cs1 -> pre_gfx1 -> gfx1 -> bar(COLOR_ATT -> COLOR_ATT) ->
 *    cs2 -> bar(COMPUTE -> DRAW_INDIRECT) -> pre_gfx2 -> gfx2
 *    Fuses (cs1+pre_gfx1) and (cs2+pre_gfx2) independently while preserving
 *    gfx1 -> gfx2 ordering and keeping cs2+pre_gfx2 free of gfx1 fragment wait. */
static void
test_multipass_cs_pregfx_fusion_all_chips(void)
{
   static uint8_t b_cs1[0x1000], b_pre1[0x1000], b_gfx1[0x1000];
   static uint8_t b_cs2[0x1000], b_pre2[0x1000], b_gfx2[0x1000];

   for (unsigned i = 0; i < ARRAY_SIZE(k_chips); ++i) {
      const enum agx_chip chip = k_chips[i];
      struct fixture *f = &g_fixture;
      fixture_init(f, chip);

      /* Pass 1 */
      struct hk_cs *cs1 = create_stream(f, &f->cmd.current_cs.cs, true, b_cs1,
                                        sizeof(b_cs1), 2, 0x11, false);
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;

      hk_sync_begin_rendering(&f->cmd, false);
      f->cmd.state.gfx.render.color_att_count = 1;
      struct hk_cs *gfx1 = create_stream(f, &f->cmd.current_cs.gfx, false,
                                         b_gfx1, sizeof(b_gfx1), 1, 0x22, true);
      f->cmd.state.indirect_vdm_recording = true;
      create_stream(f, &f->cmd.current_cs.pre_gfx, true, b_pre1, sizeof(b_pre1),
                    1, 0x33, true);
      f->cmd.state.indirect_vdm_recording = false;
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;

      /* Fragment-only barrier between pass 1 and pass 2 (e.g. COLOR_ATT -> COLOR_ATT). */
      hk_sync_barrier(&f->cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

      /* Pass 2: cs2 does not wait on gfx1; indirect_vdm pre_gfx2 also stays
       * off gfx1 fragment wait so cs2 + pre_gfx2 fuse cleanly. */
      struct hk_cs *cs2 = create_stream(f, &f->cmd.current_cs.cs, true, b_cs2,
                                        sizeof(b_cs2), 2, 0x44, false);
      assert(cs2->sync.dep[HK_SYNC_VDM].cut == NULL);
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;

      hk_sync_begin_rendering(&f->cmd, false);
      f->cmd.state.gfx.render.color_att_count = 1;
      struct hk_cs *gfx2 = create_stream(f, &f->cmd.current_cs.gfx, false,
                                         b_gfx2, sizeof(b_gfx2), 1, 0x55, true);
      f->cmd.state.indirect_vdm_recording = true;
      struct hk_cs *pre2 = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                         b_pre2, sizeof(b_pre2), 1, 0x66, true);
      f->cmd.state.indirect_vdm_recording = false;
      assert(pre2->sync.indirect_vdm_pre_gfx);
      assert(pre2->sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(pre2->sync.dep[HK_SYNC_CDM].cut == cs2);
      assert(gfx2->sync.dep[HK_SYNC_VDM].cut == gfx1);
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;

      assert(list_length(&f->cmd.control_streams) == 6);
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 4);

      struct hk_cs *out[4] = {NULL};
      unsigned n = 0;
      list_for_each_entry(struct hk_cs, it, &f->cmd.control_streams, node) {
         assert(n < 4);
         out[n++] = it;
      }
      assert(out[0] == cs1 && out[0]->type == HK_CS_CDM && out[0]->stats.cmds == 3);
      assert(out[1] == gfx1 && out[1]->type == HK_CS_VDM);
      assert(out[2] == cs2 && out[2]->type == HK_CS_CDM && out[2]->stats.cmds == 3);
      assert(out[3] == gfx2 && out[3]->type == HK_CS_VDM);

      struct hk_queue q = init_exact_queue(chip);
      struct hk_cmd_buffer *cbs[] = {&f->cmd};
      assert(hk_sync_resolve_submit(&q, cbs, 1, false, false, 0, NULL));
      assert(cs1->sync.resolved.index == 1);
      assert(gfx1->sync.resolved.index == 1);
      assert(gfx1->sync.resolved.barrier[HK_SYNC_CDM] == 1);
      assert(cs2->sync.resolved.index == 2);
      assert(cs2->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      assert(gfx2->sync.resolved.index == 2);
      assert(gfx2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      assert(gfx2->sync.resolved.barrier[HK_SYNC_CDM] == 2);
      assert(gfx2->sync.resolved.barrier_ta[HK_SYNC_CDM] == 2);

      fixture_fini(f);
   }
}

/* 3. Promoting indirect_vdm_pre_gfx when non-indirect pre_gfx work joins the
 *    same stream restores fragment/image VDM dependencies. */
static void
test_indirect_vdm_pre_gfx_promotion(void)
{
   static uint8_t b_gfx1[0x1000], b_gfx2[0x1000], b_pre2[0x1000];
   struct fixture *f = &g_fixture;
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_cs *gfx1 = create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx1,
                                      sizeof(b_gfx1), 1, 0x11, true);
   f->cmd.current_cs.gfx = NULL;
   hk_sync_barrier(&f->cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

   hk_sync_begin_rendering(&f->cmd, false);
   f->cmd.state.gfx.render.color_att_count = 1;
   create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx2, sizeof(b_gfx2), 1,
                 0x22, true);
   f->cmd.state.indirect_vdm_recording = true;
   struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                     b_pre2, sizeof(b_pre2), 1, 0x33, true);
   f->cmd.state.indirect_vdm_recording = false;
   assert(pre->sync.indirect_vdm_pre_gfx);
   assert(pre->sync.dep[HK_SYNC_VDM].cut == NULL);

   /* Non-indirect pre_gfx acquisition must promote and restore gfx1 VDM wait. */
   struct hk_cs *same =
      hk_cmd_buffer_get_cs_general(&f->cmd, &f->cmd.current_cs.pre_gfx, true);
   assert(same == pre);
   assert(!pre->sync.indirect_vdm_pre_gfx);
   assert(pre->sync.dep[HK_SYNC_VDM].cut == gfx1);

   hk_sync_end_rendering(&f->cmd, false);
   f->cmd.current_cs.gfx = NULL;
   f->cmd.current_cs.pre_gfx = NULL;
   fixture_fini(f);
}

/* 3b. Pure buffer-only VDM truncate and DGC root-patch helpers mark fresh
 *     pre_gfx streams indirect_vdm_pre_gfx and preserve it when joining an
 *     existing indirect_vdm_pre_gfx stream, allowing cs + pre_gfx fusion
 *     without inheriting prior fragment-only VDM waits. */
static void
test_vdm_truncate_and_dgc_patch_preserve_indirect_vdm_pre_gfx(void)
{
   static uint8_t b_gfx1[0x1000], b_cs[0x1000], b_gfx2[0x1000], b_pre2[0x1000];

   for (unsigned mode = 0; mode < 2; ++mode) {
      struct fixture *f = &g_fixture;
      fixture_init(f, AGX_CHIP_G16G);

      struct hk_cs *gfx1 = create_stream(f, &f->cmd.current_cs.gfx, false,
                                         b_gfx1, sizeof(b_gfx1), 1, 0x11, true);
      f->cmd.current_cs.gfx = NULL;
      hk_sync_barrier(&f->cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

      struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true, b_cs,
                                       sizeof(b_cs), 1, 0xaa, true);
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;

      hk_sync_begin_rendering(&f->cmd, false);
      f->cmd.state.gfx.render.color_att_count = 1;
      struct hk_cs *gfx2 = create_stream(f, &f->cmd.current_cs.gfx, false,
                                         b_gfx2, sizeof(b_gfx2), 1, 0x22, true);

      /* Fresh pre_gfx opened by vdm_truncate_recording (mode 0) or
       * dgc_patch_recording (mode 1) must be indirect_vdm_pre_gfx with no
       * fragment-only VDM wait on gfx1. */
      if (mode == 0)
         f->cmd.state.vdm_truncate_recording = true;
      else
         f->cmd.state.dgc_patch_recording = true;
      struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                        b_pre2, sizeof(b_pre2), 1, 0x33, true);
      assert(pre->sync.indirect_vdm_pre_gfx);
      assert(pre->sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(pre->sync.dep[HK_SYNC_CDM].cut == cs);

      /* Joining with the other VDM-patching helper or indirect_vdm_recording
       * must preserve indirect_vdm_pre_gfx without promoting. */
      f->cmd.state.vdm_truncate_recording = (mode == 1);
      f->cmd.state.dgc_patch_recording = (mode == 0);
      struct hk_cs *same =
         hk_cmd_buffer_get_cs_general(&f->cmd, &f->cmd.current_cs.pre_gfx, true);
      assert(same == pre);
      assert(pre->sync.indirect_vdm_pre_gfx);
      assert(pre->sync.dep[HK_SYNC_VDM].cut == NULL);

      f->cmd.state.vdm_truncate_recording = false;
      f->cmd.state.dgc_patch_recording = false;
      f->cmd.state.indirect_vdm_recording = true;
      same =
         hk_cmd_buffer_get_cs_general(&f->cmd, &f->cmd.current_cs.pre_gfx, true);
      f->cmd.state.indirect_vdm_recording = false;
      assert(same == pre);
      assert(pre->sync.indirect_vdm_pre_gfx);
      assert(pre->sync.dep[HK_SYNC_VDM].cut == NULL);

      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;

      /* cs + pre_gfx fuse cleanly while gfx2 keeps its VDM wait on gfx1. */
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 3);
      assert(cs->stats.cmds == 2);
      assert(gfx2->sync.dep[HK_SYNC_VDM].cut == gfx1);
      assert(gfx2->sync.dep[HK_SYNC_CDM].cut == cs);

      fixture_fini(f);
   }
}

/* 4. Negative guards: incompatible metadata, timestamps/events, intervening
 *    gfx, sealed G18G streams, and cross-render VDM waits MUST stay unmerged. */
static void
test_negative_guards(void)
{
   static uint8_t b_cs[0x1000], b_pre[0x1000], b_gfx[0x1000], b_gfx0[0x1000];

   /* 4a. Incompatible gen1_native_rq (compact vs candidate on G17P). */
   {
      struct fixture *f = &g_fixture;
      fixture_init(f, AGX_CHIP_G17P);
      struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true, b_cs,
                                       sizeof(b_cs), 1, 0xaa, true);
      cs->gen1_native_rq = true;
      cs->gen1_native_rq_compact = true;
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;
      hk_sync_begin_rendering(&f->cmd, false);
      create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx, sizeof(b_gfx), 1,
                    0xcc, true);
      struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                        b_pre, sizeof(b_pre), 1, 0xbb, true);
      pre->gen1_native_rq = true;
      pre->gen1_native_rq_compact = false;
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 3);
      fixture_fini(f);
   }

   /* 4b. g18_dispatch_sealed on cs or pre_gfx (G18G). */
   for (unsigned which = 0; which < 2; ++which) {
      struct fixture *f = &g_fixture;
      fixture_init(f, AGX_CHIP_G18G);
      struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true, b_cs,
                                       sizeof(b_cs), 1, 0xaa, true);
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;
      hk_sync_begin_rendering(&f->cmd, false);
      create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx, sizeof(b_gfx), 1,
                    0xcc, true);
      struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                        b_pre, sizeof(b_pre), 1, 0xbb, true);
      if (which == 0)
         cs->g18_dispatch_sealed = true;
      else
         pre->g18_dispatch_sealed = true;
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 3);
      fixture_fini(f);
   }

   /* 4c. Intervening gfx pass: cs1 -> gfx0 -> pre_gfx -> gfx stays 4 streams. */
   {
      struct fixture *f = &g_fixture;
      fixture_init(f, AGX_CHIP_G17S);
      create_stream(f, &f->cmd.current_cs.cs, true, b_cs, sizeof(b_cs), 1, 0xaa,
                    true);
      f->cmd.current_cs.cs = NULL;
      hk_sync_begin_rendering(&f->cmd, false);
      create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx0, sizeof(b_gfx0), 1,
                    0xdd, true);
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;

      hk_sync_begin_rendering(&f->cmd, false);
      create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx, sizeof(b_gfx), 1,
                    0xcc, true);
      create_stream(f, &f->cmd.current_cs.pre_gfx, true, b_pre, sizeof(b_pre),
                    1, 0xbb, true);
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 4);
      fixture_fini(f);
   }

   /* 4d. Timestamp end or event signal on cs blocks fusion. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      struct fixture *f = &g_fixture;
      fixture_init(f, AGX_CHIP_G16G);
      struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true, b_cs,
                                       sizeof(b_cs), 1, 0xaa, true);
      if (mode == 0)
         cs->timestamp.end.handle = 7;
      else
         cs->timestamp.end.event = true;
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;
      hk_sync_begin_rendering(&f->cmd, false);
      create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx, sizeof(b_gfx), 1,
                    0xcc, true);
      create_stream(f, &f->cmd.current_cs.pre_gfx, true, b_pre, sizeof(b_pre),
                    1, 0xbb, true);
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 3);
      fixture_fini(f);
   }

   /* 4e. Cross-render VDM wait raised on pre_gfx (non-indirect pre_gfx waits
    *     on earlier gfx0 while cs does not) MUST stay unmerged. */
   {
      struct fixture *f = &g_fixture;
      fixture_init(f, AGX_CHIP_G17S);
      struct hk_cs *gfx0 = create_stream(f, &f->cmd.current_cs.gfx, false,
                                         b_gfx0, sizeof(b_gfx0), 1, 0xdd, true);
      f->cmd.current_cs.gfx = NULL;
      hk_sync_barrier(&f->cmd, HK_SYNC_GFX, HK_SYNC_GFX);

      struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true, b_cs,
                                       sizeof(b_cs), 1, 0xaa, true);
      assert(cs->sync.dep[HK_SYNC_VDM].cut == NULL);
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;

      hk_sync_begin_rendering(&f->cmd, false);
      create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx, sizeof(b_gfx), 1,
                    0xcc, true);
      struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                        b_pre, sizeof(b_pre), 1, 0xbb, true);
      assert(pre->sync.dep[HK_SYNC_VDM].cut == gfx0);
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 4);
      fixture_fini(f);
   }

   /* 4f. Incompatible M5 RT SCS window (agx3c G17S) blocks fusion. */
   {
      struct fixture *f = &g_fixture;
      fixture_init(f, AGX_CHIP_G17S);
      f->dev.m5_rt.enabled = true;
      f->dev.m5_rt.layout.cliques = 12;
      struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true, b_cs,
                                       sizeof(b_cs), 1, 0xaa, true);
      cs->m5_native_rq = true;
      cs->m5_max_workgroup_threads = 256;
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;
      hk_sync_begin_rendering(&f->cmd, false);
      create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx, sizeof(b_gfx), 1,
                    0xcc, true);
      struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                        b_pre, sizeof(b_pre), 1, 0xbb, true);
      pre->m5_max_workgroup_threads = 1024;
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 3);
      fixture_fini(f);
   }

   /* 4g. cdm_barrier_split and mismatched heap_slot block fusion. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      struct fixture *f = &g_fixture;
      fixture_init(f, AGX_CHIP_G15S);
      struct hk_cs *cs = create_stream(f, &f->cmd.current_cs.cs, true, b_cs,
                                       sizeof(b_cs), 1, 0xaa, true);
      hk_sync_barrier(&f->cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX | HK_SYNC_COMPUTE);
      f->cmd.current_cs.cs = NULL;
      hk_sync_begin_rendering(&f->cmd, false);
      create_stream(f, &f->cmd.current_cs.gfx, false, b_gfx, sizeof(b_gfx), 1,
                    0xcc, true);
      struct hk_cs *pre = create_stream(f, &f->cmd.current_cs.pre_gfx, true,
                                        b_pre, sizeof(b_pre), 1, 0xbb, true);
      if (mode == 0) {
         cs->cdm_barrier_split = true;
      } else {
         cs->sync.heap_slot = 1;
         pre->sync.heap_slot = 2;
      }
      hk_sync_end_rendering(&f->cmd, false);
      f->cmd.current_cs.gfx = NULL;
      f->cmd.current_cs.pre_gfx = NULL;
      hk_cmd_buffer_merge_control_streams(&f->cmd);
      assert(list_length(&f->cmd.control_streams) == 3);
      fixture_fini(f);
   }
}

int
main(void)
{
   test_positive_cs_pregfx_fusion_all_chips();
   test_multipass_cs_pregfx_fusion_all_chips();
   test_indirect_vdm_pre_gfx_promotion();
   test_vdm_truncate_and_dgc_patch_preserve_indirect_vdm_pre_gfx();
   test_negative_guards();
   printf("test-hk-cs-pregfx-fuse: all tests passed\n");
   return 0;
}
