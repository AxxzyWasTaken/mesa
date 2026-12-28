/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * CPU-only unit tests for submit-time dead zero-draw clear VDM stripping:
 *  1. hk_sync_strip_dead_clear_vdms():
 *     - Leading VDM strip (vdm_map[1].index == 0) + pre_vdm unretired clamp
 *     - Middle & multi-VDM strip + transitive prior VDM/CDM dep propagation
 *     - ta_split / TA prefix collapse, m5_vertex_tps, recent_vdm_att zeroing
 *     - hk_sync_queue_undo_rollback() exact restore
 *     - Composition after hk_sync_strip_fused_copy_vdms() (sync->index == 0 skip)
 *  2. hk_queue_select_dead_clear_vdms():
 *     - Positive: single-RT color, multi-RT split across 2 consumers (FH6
 *       shape), cubemap face color + depth + stencil, post-consumer barrier in
 *       consumer CB, SPLIT_EMPTY_TILES fallback when prim_bound <= NO_OVERFLOW
 *     - Negative: pre-consumer barrier, STORE_OP_DONT_CARE, partial renderArea
 *       / area_x1 shrink, MSAA, intervening attachment touch, conditional
 *       render, timestamps/OQ/uts_cs/heap_slot, duplicate CB, uses_events,
 *       qcopy_had_untracked_host_xfer, wrote_unknown_gen, alias_gen bump,
 *       cover_draw, !clear_bindings_ready, non-att transfer use, intervening
 *       CDM compute_attachments overlap, missing SPLIT_EMPTY_TILES with high
 *       prim_bound, missing fragment_attachments, partially unconsumed multi-RT
 */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "aurora/genxml/agx_pack.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device_aurora.h"
#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_queue.h"
#include "hk_sync.h"
#include "util/u_math.h"

#define W 1920u
#define H 1080u

static void
init_dev(struct hk_device *dev, enum agx_chip chip, uint64_t features)
{
   memset(dev, 0, sizeof(*dev));
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->dev.chip = chip;
   dev->dev.params.features = features;
   dev->dev.params.max_attachments = 16;
   dev->image_va_alias_gen = 5;
}

static void
init_mem(struct hk_device_memory *mem, struct agx_bo *bo, struct agx_va *va,
         uint64_t addr, uint64_t size)
{
   memset(mem, 0, sizeof(*mem));
   memset(bo, 0, sizeof(*bo));
   memset(va, 0, sizeof(*va));
   va->addr = addr;
   va->size_B = size;
   bo->va = va;
   bo->size = size;
   mem->vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem->bo = bo;
   simple_mtx_init(&mem->shader_reach.lock, mtx_plain);
}

static void
init_color_image(struct hk_image *img, struct hk_image_view *view,
                 struct hk_device_memory *mem, uint64_t bo_off, uint32_t w,
                 uint32_t h, uint32_t layers, uint32_t mips, bool compressed)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));
   const uint64_t layer_stride = UINT64_C(0x1000000);
   const uint64_t mip1_off = mips > 1 ? UINT64_C(0xc00000) : 0;
   const uint64_t meta_off = compressed ? layers * layer_stride : 0;
   const uint64_t meta_stride = compressed ? UINT64_C(0x40000) : 0;
   const uint64_t meta_mip1 = (compressed && mips > 1) ? UINT64_C(0x30000) : 0;

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = VK_FORMAT_R32_UINT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.extent = (VkExtent3D){w, h, 1};
   img->vk.mip_levels = mips;
   img->vk.array_layers = layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   img->plane_count = 1;
   img->va_bind_tracked = true;
   img->has_va_alias = 0;
   img->planes[0].mem = mem;
   img->planes[0].addr = mem->bo->va->addr + bo_off;
   img->planes[0].bo_offset_B = bo_off;
   img->planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = layers,
      .levels = mips,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_R32_UINT,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = compressed,
      .layer_stride_B = layer_stride,
      .metadata_offset_B = meta_off,
      .compression_layer_stride_B = meta_stride,
      .level_offsets_B = {0, mips > 1 ? mip1_off : layer_stride, layer_stride},
      .level_offsets_compressed_B = {0, mips > 1 ? meta_mip1 : meta_stride,
                                     meta_stride},
      .size_B = compressed ? meta_off + layers * meta_stride
                           : layers * layer_stride,
   };

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.format = VK_FORMAT_R32_UINT;
   view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   view->vk.extent = (VkExtent3D){w, h, 1};
   view->vk.base_mip_level = 0;
   view->vk.level_count = 1;
   view->vk.base_array_layer = 0;
   view->vk.layer_count = 1;
}

static void
init_ds_image(struct hk_image *img, struct hk_image_view *view,
              struct hk_device_memory *mem, uint64_t bo_off, uint32_t w,
              uint32_t h, uint32_t layers, uint32_t mips, bool compressed)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));
   const uint64_t z_stride = UINT64_C(0x1000000);
   const uint64_t z_meta_off = compressed ? layers * z_stride : 0;
   const uint64_t z_meta_stride = compressed ? UINT64_C(0x40000) : 0;
   const uint64_t z_size =
      compressed ? z_meta_off + layers * z_meta_stride : layers * z_stride;

   const uint64_t s_off = bo_off + z_size;
   const uint64_t s_stride = UINT64_C(0x400000);
   const uint64_t s_meta_off = compressed ? layers * s_stride : 0;
   const uint64_t s_meta_stride = compressed ? UINT64_C(0x10000) : 0;
   const uint64_t s_size =
      compressed ? s_meta_off + layers * s_meta_stride : layers * s_stride;

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.extent = (VkExtent3D){w, h, 1};
   img->vk.mip_levels = mips;
   img->vk.array_layers = layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   img->plane_count = 2;
   img->va_bind_tracked = true;
   img->has_va_alias = 0;

   img->planes[0].mem = mem;
   img->planes[0].addr = mem->bo->va->addr + bo_off;
   img->planes[0].bo_offset_B = bo_off;
   img->planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = layers,
      .levels = mips,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = compressed,
      .layer_stride_B = z_stride,
      .metadata_offset_B = z_meta_off,
      .compression_layer_stride_B = z_meta_stride,
      .level_offsets_B = {0, mips > 1 ? UINT64_C(0xc00000) : z_stride,
                          z_stride},
      .level_offsets_compressed_B = {0,
                                     (compressed && mips > 1)
                                        ? UINT64_C(0x30000)
                                        : z_meta_stride,
                                     z_meta_stride},
      .size_B = z_size,
   };

   img->planes[1].mem = mem;
   img->planes[1].addr = mem->bo->va->addr + s_off;
   img->planes[1].bo_offset_B = s_off;
   img->planes[1].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = layers,
      .levels = mips,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_S8_UINT,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = compressed,
      .layer_stride_B = s_stride,
      .metadata_offset_B = s_meta_off,
      .compression_layer_stride_B = s_meta_stride,
      .level_offsets_B = {0, mips > 1 ? UINT64_C(0x300000) : s_stride,
                          s_stride},
      .level_offsets_compressed_B = {0,
                                     (compressed && mips > 1)
                                        ? UINT64_C(0xc000)
                                        : s_meta_stride,
                                     s_meta_stride},
      .size_B = s_size,
   };

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   view->vk.extent = (VkExtent3D){w, h, 1};
   view->vk.base_mip_level = 0;
   view->vk.level_count = 1;
   view->vk.base_array_layer = 0;
   view->vk.layer_count = 1;
}

static void
init_cmd(struct hk_cmd_buffer *cmd, struct hk_device *dev)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   hk_sync_reset(cmd);
   cmd->zclear.enabled = true;
}

static void
add_vdm_att(struct hk_cs *cs, uint64_t lo, uint64_t hi)
{
   if (hi <= lo)
      return;
   assert(cs->fragment_attachments.count < HK_DRM_MAX_FRAGMENT_ATTACHMENTS);
   cs->fragment_attachments.list[cs->fragment_attachments.count++] =
      (struct drm_asahi_attachment){
         .pointer = lo,
         .size = hi - lo,
         .flags = 0,
      };
}

static void
init_vdm_cs(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint32_t seq,
            uint16_t kind, uint32_t w, uint32_t h)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->sync.seq = seq;
   cs->sync.kind = kind;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->area_origin_zero = true;
   cs->area_x1 = w;
   cs->area_y1 = h;
   cs->cr.width = w;
   cs->cr.height = h;
   cs->cr.zls_width = w;
   cs->cr.zls_height = h;
   cs->cr.layers = 1;
   cs->cr.whole_attachments = true;
   cs->tib.nr_samples = 1;
   cs->fragment_attachments.complete = true;
   cs->att_only_expose_mark = cmd->cclear.att_only_expose_count;
   cs->att_only_expose_gen = cmd->cclear.att_only_expose_all_gen;
   cs->zclear_unknown_gen = cmd->zclear.wrote_unknown_gen;
   list_addtail(&cs->node, &cmd->control_streams);
   u_foreach_bit(k, kind)
      cmd->sync.last[k][HK_SYNC_VDM] = cs;
   cmd->sync.last_any[HK_SYNC_VDM] = cs;
}

static void
init_cdm_cs(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint32_t seq,
            uint16_t kind)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->sync.seq = seq;
   cs->sync.kind = kind;
   cs->compute_attachments.complete = true;
   cs->att_only_expose_mark = cmd->cclear.att_only_expose_count;
   cs->att_only_expose_gen = cmd->cclear.att_only_expose_all_gen;
   cs->zclear_unknown_gen = cmd->zclear.wrote_unknown_gen;
   list_addtail(&cs->node, &cmd->control_streams);
   u_foreach_bit(k, kind)
      cmd->sync.last[k][HK_SYNC_CDM] = cs;
   cmd->sync.last_any[HK_SYNC_CDM] = cs;
}

static void
init_queue(struct hk_queue *queue, struct hk_device *dev)
{
   memset(queue, 0, sizeof(*queue));
   queue->vk.base.device = &dev->vk;
   queue->sync.exact_prior = true;
   queue->sync.stage_overlap = true;
}

static void
test_sync_strip_leading_and_pre_vdm_clamp(void)
{
   struct hk_device dev;
   init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);

   struct hk_queue queue;
   init_queue(&queue, &dev);
   struct hk_sync_queue *q = &queue.sync;

   /* Submit 1: 1 VDM with HK_SYNC_GFX | HK_SYNC_GFX_MEM (ordinal 1), NOT yet
    * retired (completed=0 -> retired_ord[VDM]=0). */
   struct hk_cmd_buffer cb_pre;
   struct hk_cs cs_pre;
   init_cmd(&cb_pre, &dev);
   init_vdm_cs(&cb_pre, &cs_pre, 1, HK_SYNC_GFX | HK_SYNC_GFX_MEM, W, H);
   cs_pre.stats.cmds = 1;
   struct hk_cmd_buffer *sub1[1] = {&cb_pre};
   struct hk_sync_resolved res1[1] = {0};
   assert(
      hk_sync_resolve_submit_ex(&queue, sub1, 1, false, false, 0, res1, NULL));
   assert(q->submitted[HK_SYNC_VDM] == 1);
   const unsigned gfx_k = util_logbase2(HK_SYNC_GFX);
   const unsigned mem_k = util_logbase2(HK_SYNC_GFX_MEM);
   assert(q->last_absolute[gfx_k][HK_SYNC_VDM] == 1);
   assert(q->last_absolute[mem_k][HK_SYNC_VDM] == 1);

   /* Submit 2: VDM 0 (dead clear, HK_SYNC_GFX | HK_SYNC_GFX_MEM, depends on
    * prior VDM 1) + VDM 1 (consumer, HK_SYNC_GFX only, depends on VDM 0).
    * Stripping VDM 0 must:
    *  - propagate prior VDM 1 to VDM 1 (consumer)
    *  - clamp q->last_absolute[GFX_MEM][VDM] back to pre_vdm (ordinal 1, NOT 0!)
    *  - allow exact rollback via hk_sync_queue_undo_rollback(). */
   struct hk_cmd_buffer cb;
   struct hk_cs vdm0, vdm1;
   init_cmd(&cb, &dev);
   init_vdm_cs(&cb, &vdm0, 1, HK_SYNC_GFX | HK_SYNC_GFX_MEM, W, H);
   vdm0.sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
   vdm0.sync.dep_ta[HK_SYNC_VDM].prior = HK_SYNC_GFX;
   init_vdm_cs(&cb, &vdm1, 2, HK_SYNC_GFX, W, H);
   vdm1.stats.cmds = 2;
   vdm1.sync.dep[HK_SYNC_VDM].cut = &vdm0;
   vdm1.sync.dep_ta[HK_SYNC_VDM].cut = &vdm0;

   struct hk_sync_queue q_snapshot = *q;
   struct hk_sync_queue_undo undo = {0};
   hk_sync_queue_undo_begin(q, &undo);

   struct hk_sync_vdm_pre_state pre_vdm;
   hk_sync_capture_vdm_pre_state(q, &pre_vdm);
   const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
      q->submitted[HK_SYNC_VDM],
      q->submitted[HK_SYNC_CDM],
   };

   struct hk_cmd_buffer *sub2[1] = {&cb};
   struct hk_sync_resolved res2[2] = {0};
   assert(
      hk_sync_resolve_submit_ex(&queue, sub2, 1, false, false, 0, res2, NULL));
   assert(res2[0].index == 1 && res2[1].index == 2);
   assert(res2[0].prior[HK_SYNC_VDM] == 1 &&
          res2[0].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   assert(res2[1].barrier[HK_SYNC_VDM] == 1 && res2[1].prior[HK_SYNC_VDM] == 0);

   uint32_t sq_vdm = 2;
   const bool strip[2] = {true, false};
   struct hk_sync_vdm_remap vdm_map[3];
   const unsigned removed = hk_sync_strip_dead_clear_vdms(
      q, sub2, 1, prior_base, &sq_vdm, res2, 2, strip, vdm_map, &pre_vdm);
   assert(removed == 1);
   assert(sq_vdm == 1);
   assert(q->submitted[HK_SYNC_VDM] == 2);
   assert(res2[0].index == 0);
   assert(res2[1].index == 1);
   /* Consumer inherits VDM 0's prior-submit VDM ordinal 1! */
   assert(res2[1].prior[HK_SYNC_VDM] == 1);
   assert(res2[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   /* GFX updated to surviving VDM 1 (ordinal 2), GFX_MEM clamped to pre_vdm
    * ordinal 1 (NOT dropped to 0!). */
   assert(q->last_absolute[gfx_k][HK_SYNC_VDM] == 2);
   assert(q->last_absolute[mem_k][HK_SYNC_VDM] == 1);

   /* Rollback must restore q identically to before Submit 2. */
   hk_sync_queue_undo_rollback(q, &undo);
   assert(memcmp(q, &q_snapshot, sizeof(*q)) == 0);
}

static void
test_sync_strip_transitive_cdm_ta_split_and_fused_compose(void)
{
   struct hk_device dev;
   init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);

   struct hk_queue queue;
   init_queue(&queue, &dev);
   struct hk_sync_queue *q = &queue.sync;

   /* Submit:
    *  0: VDM 0 (unrelated render, index=1)
    *  1: CDM 0 (compute shader, index=1)
    *  2: VDM 1 (dead clear, index=2, depends on VDM 0 + CDM 0)
    *  3: VDM 2 (fused producer, index=3)
    *  4: VDM 3 (fused copy, index=4, depends on VDM 2) -> stripped first!
    *  5: VDM 4 (consumer of dead clear, index=5, ta_split waiting on VDM 1,
    *            NO direct CDM dep!)
    *  6: CDM 1 (compute after consumer, index=2, depends on VDM 1 directly) */
   struct hk_cmd_buffer cb;
   struct hk_cs v0, c0, v1, v2, v3, v4, c1;
   init_cmd(&cb, &dev);
   init_vdm_cs(&cb, &v0, 1, HK_SYNC_GFX, W, H);
   v0.stats.cmds = 1;

   init_cdm_cs(&cb, &c0, 2, HK_SYNC_COMPUTE);
   c0.stats.cmds = 1;

   init_vdm_cs(&cb, &v1, 3, HK_SYNC_GFX, W, H);
   v1.sync.dep[HK_SYNC_VDM].cut = &v0;
   v1.sync.dep[HK_SYNC_CDM].cut = &c0;
   v1.sync.dep_ta[HK_SYNC_VDM].cut = &v0;
   v1.sync.dep_ta[HK_SYNC_CDM].cut = &c0;

   init_vdm_cs(&cb, &v2, 4, HK_SYNC_GFX, W, H);
   v2.stats.cmds = 1;

   init_vdm_cs(&cb, &v3, 5, HK_SYNC_GFX, W, H);
   v3.stats.cmds = 1;
   v3.sync.dep[HK_SYNC_VDM].cut = &v2;
   v3.sync.dep_ta[HK_SYNC_VDM].cut = &v2;

   init_vdm_cs(&cb, &v4, 6, HK_SYNC_GFX, W, H);
   v4.stats.cmds = 3;
   v4.sync.dep[HK_SYNC_VDM].cut = &v1;
   v4.sync.dep_ta[HK_SYNC_VDM].cut = &v0;

   init_cdm_cs(&cb, &c1, 7, HK_SYNC_COMPUTE);
   c1.stats.cmds = 1;
   c1.sync.dep[HK_SYNC_VDM].cut = &v1;

   /* Seed recent_vdm_att to verify stripped VDM 1 (ordinal 2) gets zeroed. */
   q->recent_vdm_att_next = 1;
   q->recent_vdm_att_count = 1;
   q->recent_vdm_att[0] = (struct hk_sync_vdm_att){
      .ordinal = 2,
      .att_bloom = 0xdeadbeefULL,
   };

   struct hk_sync_vdm_pre_state pre_vdm;
   hk_sync_capture_vdm_pre_state(q, &pre_vdm);
   const uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};

   struct hk_cmd_buffer *sub[1] = {&cb};
   struct hk_sync_resolved res[7] = {0};
   assert(
      hk_sync_resolve_submit_ex(&queue, sub, 1, false, false, 0, res, NULL));
   assert(res[0].index == 1 && res[2].index == 2 && res[3].index == 3 &&
          res[4].index == 4 && res[5].index == 5);
   assert(res[5].ta_split);
   assert(res[5].barrier[HK_SYNC_VDM] == 2 && res[5].prior[HK_SYNC_VDM] == 0);
   assert(res[5].barrier_ta[HK_SYNC_VDM] == 1 &&
          res[5].prior_ta[HK_SYNC_VDM] == 0);
   assert(res[5].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
          res[5].prior[HK_SYNC_CDM] == 0);

   /* First strip fused copy VDM 3 (stream index 4). */
   uint32_t sq_vdm = 5;
   const bool fused_strip[7] = {false, false, false, false, true, false, false};
   uint32_t fused_map[6] = {0};
   const unsigned rm_fused = hk_sync_strip_fused_copy_vdms(
      q, sub, 1, prior_base, &sq_vdm, res, 7, fused_strip, fused_map);
   assert(rm_fused == 1 && sq_vdm == 4);
   assert(res[4].index == 0);
   assert(res[5].index == 4);

   /* Now strip dead clear VDM 1 (stream index 2) composing cleanly after
    * fused_copy (which left res[4].index == 0). */
   const bool dc_strip[7] = {false, false, true, false, false, false, false};
   struct hk_sync_vdm_remap dc_map[5];
   const unsigned rm_dc = hk_sync_strip_dead_clear_vdms(
      q, sub, 1, prior_base, &sq_vdm, res, 7, dc_strip, dc_map, &pre_vdm);
   assert(rm_dc == 1 && sq_vdm == 3);
   assert(q->submitted[HK_SYNC_VDM] == 3);
   assert(res[0].index == 1);
   assert(res[2].index == 0);
   assert(res[3].index == 2);
   assert(res[4].index == 0);
   assert(res[5].index == 3);

   /* Consumer v4's fragment half inherited transitive CDM 0 dep from stripped
    * v1 and remapped its VDM barrier from v1(2) -> v0(1), while its TA half
    * only waited on v0(1) and does NOT inherit v1's CDM 0 dep (ta_split stays
    * true on the CDM axis so TA still overlaps c0!). */
   assert(res[5].barrier[HK_SYNC_VDM] == 1 && res[5].prior[HK_SYNC_VDM] == 0);
   assert(res[5].barrier[HK_SYNC_CDM] == 1 && res[5].prior[HK_SYNC_CDM] == 0);
   assert(res[5].barrier_ta[HK_SYNC_VDM] == 1 &&
          res[5].prior_ta[HK_SYNC_VDM] == 0);
   assert(res[5].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
          res[5].prior_ta[HK_SYNC_CDM] == 0);
   assert(res[5].ta_split);

   /* CDM c1 depended on stripped v1 -> remapped to v0 (1) + inherited c0 (1). */
   assert(res[6].barrier[HK_SYNC_VDM] == 1 && res[6].prior[HK_SYNC_VDM] == 0);
   assert(res[6].barrier[HK_SYNC_CDM] == 1 && res[6].prior[HK_SYNC_CDM] == 0);

   /* recent_vdm_att entry for stripped VDM ordinal 2 was zeroed! */
   assert(q->recent_vdm_att[0].ordinal == 0 &&
          q->recent_vdm_att[0].att_bloom == 0);
}

static struct hk_dead_clear_info *
make_dead_clear_info(struct hk_dead_clear_info *storage,
                     const struct hk_cmd_buffer *cmd,
                     const struct hk_cs *cs,
                     const struct hk_dead_clear_plane *planes,
                     unsigned count)
{
   memset(storage, 0, sizeof(*storage));
   storage->plane_count = count;
   storage->att_only_expose_mark = cs->att_only_expose_mark;
   storage->att_only_expose_gen = cs->att_only_expose_gen;
   storage->zclear_unknown_gen = cs->zclear_unknown_gen;
   memcpy(storage->planes, planes, count * sizeof(planes[0]));
   (void)cmd;
   return storage;
}

static void
setup_consumer_cclear(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                      struct hk_cclear_pass *pass,
                      struct hk_bg_eot *programs, unsigned count,
                      struct hk_image_view *const *views,
                      const uint8_t *rts, uint32_t w, uint32_t h)
{
   VkRenderingAttachmentInfo atts[HK_MAX_RTS] = {0};
   uint8_t max_rt = 0;
   for (unsigned i = 0; i < count; ++i) {
      max_rt = MAX2(max_rt, rts[i] + 1);
      atts[rts[i]] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}},
      .layerCount = 1,
      .colorAttachmentCount = max_rt,
      .pColorAttachments = atts,
   };
   hk_cclear_begin_rendering(cmd, &ri);
   assert(cmd->cclear.pending_count == count);

   memset(pass, 0, sizeof(*pass));
   pass->base_usc = 0x1000;
   pass->count = count;
   for (unsigned i = 0; i < count; ++i) {
      pass->rt[i] = cmd->cclear.pending_rt[i];
      pass->layers[i] = cmd->cclear.pending[i];
      programs[i].usc = 0x2000 + i * 0x100;
   }
   if (count > 1)
      programs[count].usc = 0x3000;
   pass->programs = programs;
   pass->next = cmd->cclear.passes;
   cmd->cclear.passes = pass;
   cmd->cclear.pending_count = 0;

   cs->cr.bg.main.usc = 0x1000;
   cs->cclear = pass;
}

static void
test_select_multi_rt_split_consumers_and_post_barrier(void)
{
   /* Exact FH6 i=95 -> i=96 + i=100 shape:
    * CB0: coalesced clear VDM clearing RT0 + RT1 (both compressed).
    * CB1: consumer A renders RT0 (with post-consumer SHADER_READ_ONLY barrier
    *      on RT0 AFTER consumer A!) + unrelated compute dispatch.
    * CB2: consumer B renders RT1 (with post-consumer SHADER_READ_ONLY barrier
    *      on RT1 AFTER consumer B!). */
   struct hk_device dev;
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;

   /* Verify both legacy drm/asahi (!has_frag_atts, att_bloom fallback) and
    * drm/aurora (has_frag_atts, fragment_attachments spans) on M5 Pro G17S. */
   for (unsigned use_v2 = 0; use_v2 < 2; ++use_v2) {
      init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      struct agx_aurora_v2_state aurora_v2 = {
         .info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      };
      if (use_v2)
         dev.dev.aurora_v2 = &aurora_v2;
      init_mem(&mem, &bo, &va, UINT64_C(0x100000000), UINT64_C(0x10000000));

      struct hk_image img0, img1;
      struct hk_image_view view0, view1;
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, true);
      init_color_image(&img1, &view1, &mem, UINT64_C(0x2000000), W, H, 1, 1,
                       true);

      const VkClearColorValue c0 = {.uint32 = {1, 2, 3, 4}};
      const VkClearColorValue c1 = {.uint32 = {5, 6, 7, 8}};

      struct hk_cmd_buffer cb0, cb1, cb2;
      struct hk_cs prod_cs, consA_cs, comp_cs, consB_cs;
      struct hk_dead_clear_info dc_storage;
      struct hk_cclear_pass passA, passB;
      struct hk_bg_eot progsA[2], progsB[2];

      init_cmd(&cb0, &dev);
      init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, W, H);
      prod_cs.sync.att_bloom =
         hk_image_att_bloom(&img0.vk) | hk_image_att_bloom(&img1.vk);
      struct hk_dead_clear_plane planes[2];
      assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                            PIPE_FORMAT_R32_UINT, &c0,
                                            dev.image_va_alias_gen, true,
                                            &planes[0]));
      assert(hk_dead_clear_plane_init_color(&dev, &img1, 0,
                                            PIPE_FORMAT_R32_UINT, &c1,
                                            dev.image_va_alias_gen, true,
                                            &planes[1]));
      add_vdm_att(&prod_cs, planes[0].lo, planes[0].hi);
      add_vdm_att(&prod_cs, planes[0].meta_lo, planes[0].meta_hi);
      add_vdm_att(&prod_cs, planes[1].lo, planes[1].hi);
      add_vdm_att(&prod_cs, planes[1].meta_lo, planes[1].meta_hi);
      prod_cs.dead_clear =
         make_dead_clear_info(&dc_storage, &cb0, &prod_cs, planes, 2);
      cb0.cclear.dead_clears = prod_cs.dead_clear;

      hk_cclear_fills_begin(&cb0);
      hk_cclear_note_clear_layer_ex(&cb0, &img0, 0, PIPE_FORMAT_R32_UINT, &c0,
                                    false, true, false, dev.image_va_alias_gen,
                                    true);
      hk_cclear_note_clear_layer_ex(&cb0, &img1, 0, PIPE_FORMAT_R32_UINT, &c1,
                                    false, true, false, dev.image_va_alias_gen,
                                    true);
      hk_cclear_fills_end(&cb0);

      /* CB1: consumer A overwrites RT0, then transitions RT0 to SHADER_READ_ONLY
       * and runs an unrelated compute dispatch. */
      init_cmd(&cb1, &dev);
      init_vdm_cs(&cb1, &consA_cs, 1, HK_SYNC_GFX, W, H);
      consA_cs.stats.cmds = 10;
      consA_cs.eot_stored_mask = 1;
      consA_cs.eot_full_stored_mask = 1;
      consA_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      add_vdm_att(&consA_cs, planes[0].lo, planes[0].hi);
      add_vdm_att(&consA_cs, planes[0].meta_lo, planes[0].meta_hi);
      {
         struct hk_image_view *vs[1] = {&view0};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear(&cb1, &consA_cs, &passA, progsA, 1, vs, rts, W,
                               H);
      }
      {
         VkImageMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&img0),
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .levelCount = 1,
               .layerCount = 1,
            },
         };
         VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb1, &dep);
      }
      hk_zclear_write_shader(&cb1);
      init_cdm_cs(&cb1, &comp_cs, 2, HK_SYNC_COMPUTE);
      comp_cs.stats.cmds = 1;

      /* CB2: consumer B overwrites RT1, then transitions RT1 to SHADER_READ_ONLY. */
      init_cmd(&cb2, &dev);
      init_vdm_cs(&cb2, &consB_cs, 1, HK_SYNC_GFX, W, H);
      consB_cs.stats.cmds = 12;
      consB_cs.eot_stored_mask = 1;
      consB_cs.eot_full_stored_mask = 1;
      consB_cs.sync.att_bloom = hk_image_att_bloom(&img1.vk);
      add_vdm_att(&consB_cs, planes[1].lo, planes[1].hi);
      add_vdm_att(&consB_cs, planes[1].meta_lo, planes[1].meta_hi);
      {
         struct hk_image_view *vs[1] = {&view1};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear(&cb2, &consB_cs, &passB, progsB, 1, vs, rts, W,
                               H);
      }
      {
         VkImageMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&img1),
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .levelCount = 1,
               .layerCount = 1,
            },
         };
         VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb2, &dep);
      }

      struct vk_command_buffer *vk_cbs[3] = {&cb0.vk, &cb1.vk, &cb2.vk};
      hk_cclear_resolve(vk_cbs, 3, true);
      assert(passA.chosen != NULL && passB.chosen != NULL);

      struct vk_queue_submit sub = {
         .command_buffer_count = 3,
         .command_buffers = vk_cbs,
      };
      bool strip[4] = {0}, pet[4] = {0};
      unsigned n = hk_queue_select_dead_clear_vdms(
         &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 4, strip, pet);
      assert(n == 1);
      assert(strip[0] && !strip[1] && !strip[2] && !strip[3]);
      assert(!pet[0] && pet[1] && !pet[2] && pet[3]);

      /* Negative (n17): If CB2 is omitted (RT1 never consumed), neither producer
       * nor consumer A gets marked! */
      struct vk_queue_submit sub_partial = {
         .command_buffer_count = 2,
         .command_buffers = vk_cbs,
      };
      n = hk_queue_select_dead_clear_vdms(&dev, &sub_partial, NULL, true, 0,
                                          NULL, 0, NULL, NULL, 3, strip, pet);
      assert(n == 0);
      assert(!strip[0] && !pet[1]);
   }
}

static void
test_select_cubemap_color_depth_stencil(void)
{
   /* Cubemap face 2 (array_layers=6, mip_levels=2) clearing color + depth +
    * stencil in one VDM; consumer loads color via cclear, loads depth via
    * zclear, and directly clears stencil (s_load=0, s_store=1). */
   struct hk_device dev;
   init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;
   init_mem(&mem, &bo, &va, UINT64_C(0x200000000), UINT64_C(0x20000000));

   struct hk_image cimg, dsimg;
   struct hk_image_view cview, dsview;
   init_color_image(&cimg, &cview, &mem, 0, 512, 512, 6, 2, true);
   init_ds_image(&dsimg, &dsview, &mem, UINT64_C(0x8000000), 512, 512, 6, 2,
                 true);
   cview.vk.base_array_layer = 2;
   dsview.vk.base_array_layer = 2;

   const VkClearColorValue cv = {.uint32 = {42, 0, 0, 1}};
   const VkClearDepthStencilValue dsv = {.depth = 1.0f, .stencil = 0x7f};

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs prod_cs, cons_cs;
   struct hk_dead_clear_info dc_storage;
   struct hk_cclear_pass pass;
   struct hk_bg_eot progs[2];

   init_cmd(&cb0, &dev);
   init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, 512, 512);
   prod_cs.sync.att_bloom =
      hk_image_att_bloom(&cimg.vk) | hk_image_att_bloom(&dsimg.vk);
   struct hk_dead_clear_plane planes[3];
   assert(hk_dead_clear_plane_init_color(&dev, &cimg, 2, PIPE_FORMAT_R32_UINT,
                                         &cv, dev.image_va_alias_gen, true,
                                         &planes[0]));
   assert(hk_dead_clear_plane_init_zs(&dev, &dsimg, VK_IMAGE_ASPECT_DEPTH_BIT,
                                      2, &dsv, dev.image_va_alias_gen, true,
                                      &planes[1]));
   assert(hk_dead_clear_plane_init_zs(&dev, &dsimg, VK_IMAGE_ASPECT_STENCIL_BIT,
                                      2, &dsv, dev.image_va_alias_gen, true,
                                      &planes[2]));
   for (unsigned p = 0; p < 3; ++p) {
      add_vdm_att(&prod_cs, planes[p].lo, planes[p].hi);
      add_vdm_att(&prod_cs, planes[p].meta_lo, planes[p].meta_hi);
   }
   prod_cs.dead_clear =
      make_dead_clear_info(&dc_storage, &cb0, &prod_cs, planes, 3);
   cb0.cclear.dead_clears = prod_cs.dead_clear;

   hk_cclear_fills_begin(&cb0);
   hk_cclear_note_clear_layer_ex(&cb0, &cimg, 2, PIPE_FORMAT_R32_UINT, &cv,
                                 false, true, false, dev.image_va_alias_gen,
                                 true);
   hk_zclear_note_clear_aspect_ex(&cb0, &dsimg,
                                  VK_IMAGE_ASPECT_DEPTH_BIT |
                                     VK_IMAGE_ASPECT_STENCIL_BIT,
                                  2, 1, &dsv, false, true, false,
                                  dev.image_va_alias_gen, true);
   hk_cclear_fills_end(&cb0);

   init_cmd(&cb1, &dev);
   init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, 512, 512);
   cons_cs.stats.cmds = 5;
   cons_cs.eot_stored_mask = 1;
   cons_cs.eot_full_stored_mask = 1;
   cons_cs.sync.att_bloom =
      hk_image_att_bloom(&cimg.vk) | hk_image_att_bloom(&dsimg.vk);
   for (unsigned p = 0; p < 3; ++p) {
      add_vdm_att(&cons_cs, planes[p].lo, planes[p].hi);
      add_vdm_att(&cons_cs, planes[p].meta_lo, planes[p].meta_hi);
   }
   {
      struct hk_image_view *vs[1] = {&cview};
      const uint8_t rts[1] = {0};
      setup_consumer_cclear(&cb1, &cons_cs, &pass, progs, 1, vs, rts, 512, 512);
   }
   VkRenderingAttachmentInfo d_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&dsview),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo s_att = d_att;
   s_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   VkRenderingInfo ds_ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {512, 512}},
      .layerCount = 1,
      .pDepthAttachment = &d_att,
      .pStencilAttachment = &s_att,
   };
   hk_zclear_begin_rendering(&cb1, &ds_ri);
   cons_cs.zclear = cb1.zclear.pending;
   cb1.zclear.has_passes = true;
   cb1.zclear.pending = (struct hk_zclear_pass){0};
   cb1.zclear.pass_depth--;

   cons_cs.cr.depth.buffer = planes[1].lo;
   cons_cs.cr.depth.meta = planes[1].meta_lo;
   cons_cs.cr.stencil.buffer = planes[2].lo;
   cons_cs.cr.stencil.meta = planes[2].meta_lo;
   agx_pack(&cons_cs.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = true;
      cfg.z_store = true;
      cfg.s_load = false;
      cfg.s_store = true;
   }

   struct vk_command_buffer *vk_cbs[2] = {&cb0.vk, &cb1.vk};
   hk_cclear_resolve(vk_cbs, 2, true);
   hk_zclear_resolve(&dev, vk_cbs, 2, true);
   assert(pass.chosen != NULL);
   assert(hk_zclear_stream_starts_depth(&cons_cs));

   struct vk_queue_submit sub = {
      .command_buffer_count = 2,
      .command_buffers = vk_cbs,
   };
   bool strip[2] = {0}, pet[2] = {0};
   unsigned n = hk_queue_select_dead_clear_vdms(
      &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 2, strip, pet);
   assert(n == 1 && strip[0] && !strip[1] && !pet[0] && pet[1]);

   /* Without SPLIT_EMPTY_TILES: succeeds iff g17p_primitive_bound <=
    * HK_G17P_NO_OVERFLOW_PRIMITIVES. */
   dev.dev.params.features = 0;
   cons_cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES;
   n = hk_queue_select_dead_clear_vdms(&dev, &sub, NULL, true, 0, NULL, 0, NULL,
                                       NULL, 2, strip, pet);
   assert(n == 1 && strip[0] && pet[1]);

   cons_cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES + 1;
   n = hk_queue_select_dead_clear_vdms(&dev, &sub, NULL, true, 0, NULL, 0, NULL,
                                       NULL, 2, strip, pet);
   assert(n == 0);
}

static void
test_select_negative_hazards(void)
{
   struct hk_device dev;
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;
   struct hk_image img0;
   struct hk_image_view view0;
   const VkClearColorValue cv = {.uint32 = {11, 22, 33, 44}};

   for (unsigned mode = 0; mode < 19; ++mode) {
      init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      struct agx_aurora_v2_state aurora_v2 = {
         .info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      };
      if (mode != 16)
         dev.dev.aurora_v2 = &aurora_v2;
      init_mem(&mem, &bo, &va, UINT64_C(0x300000000), UINT64_C(0x10000000));
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, true);

      struct hk_cmd_buffer cb0, cb_mid, cb1;
      struct hk_cs prod_cs, mid_cs, cons_cs;
      struct hk_dead_clear_info dc_storage;
      struct hk_cclear_pass pass;
      struct hk_bg_eot progs[2];

      init_cmd(&cb0, &dev);
      init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, W, H);
      prod_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      struct hk_dead_clear_plane plane;
      assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                            PIPE_FORMAT_R32_UINT, &cv,
                                            dev.image_va_alias_gen, true,
                                            &plane));
      add_vdm_att(&prod_cs, plane.lo, plane.hi);
      add_vdm_att(&prod_cs, plane.meta_lo, plane.meta_hi);
      prod_cs.dead_clear =
         make_dead_clear_info(&dc_storage, &cb0, &prod_cs, &plane, 1);
      cb0.cclear.dead_clears = prod_cs.dead_clear;

      hk_cclear_fills_begin(&cb0);
      hk_cclear_note_clear_layer_ex(&cb0, &img0, 0, PIPE_FORMAT_R32_UINT, &cv,
                                    false, true, false, dev.image_va_alias_gen,
                                    true);
      hk_cclear_fills_end(&cb0);

      bool use_mid = false;
      init_cmd(&cb_mid, &dev);

      init_cmd(&cb1, &dev);
      if (mode == 1) {
         /* Pre-consumer SHADER_READ_ONLY barrier on RT0 before consumer. */
         VkImageMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&img0),
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .levelCount = 1,
               .layerCount = 1,
            },
         };
         VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb1, &dep);
      } else if (mode == 14) {
         /* Non-attachment transfer use (copy/blit/resolve) before consumer. */
         hk_cclear_note_image_non_att_use(&cb1, &img0);
      }

      init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, W, H);
      cons_cs.stats.cmds = 5;
      cons_cs.eot_stored_mask = 1;
      cons_cs.eot_full_stored_mask = 1;
      cons_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      add_vdm_att(&cons_cs, plane.lo, plane.hi);
      add_vdm_att(&cons_cs, plane.meta_lo, plane.meta_hi);
      {
         struct hk_image_view *vs[1] = {&view0};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear(&cb1, &cons_cs, &pass, progs, 1, vs, rts, W, H);
      }

      const struct hk_cs *uts_cs = NULL;
      bool bindings_ready = true;
      bool duplicate_cb = false;

      switch (mode) {
      case 0:
         /* Control: valid baseline MUST strip! */
         break;
      case 1:
         /* Pre-consumer barrier (already applied above). */
         break;
      case 2:
         /* Consumer has STORE_OP_DONT_CARE. */
         cons_cs.eot_full_stored_mask = 0;
         break;
      case 3:
         /* Consumer has partial renderArea via area_origin_zero = false. */
         cons_cs.area_origin_zero = false;
         break;
      case 4:
         /* Consumer has partial renderArea via area_x1 shrink. */
         cons_cs.area_x1 = W / 2;
         break;
      case 5:
         /* Consumer is MSAA. */
         cons_cs.tib.nr_samples = 4;
         break;
      case 6:
         /* Intervening VDM touches RT0 (e.g. read-only attachment load). */
         use_mid = true;
         init_vdm_cs(&cb_mid, &mid_cs, 1, HK_SYNC_GFX, W, H);
         mid_cs.stats.cmds = 1;
         mid_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
         add_vdm_att(&mid_cs, plane.lo, plane.hi);
         break;
      case 7:
         /* Consumer has conditional rendering. */
         cons_cs.has_conditional_render = true;
         break;
      case 8:
         /* Producer has end timestamp (ineligible). */
         prod_cs.timestamp.end.handle = 1;
         break;
      case 9:
         /* Producer is uts_cs. */
         uts_cs = &prod_cs;
         break;
      case 10:
         /* Unknown write recorded before consumer (zclear_unknown_gen bump
          * directly exercises selector cancellation even with pass.chosen). */
         cons_cs.zclear_unknown_gen = 1;
         break;
      case 11:
         /* image_va_alias_gen bumped before submit. */
         p_atomic_inc(&dev.image_va_alias_gen);
         break;
      case 12:
         /* Consumer has cover_draw override. */
         cons_cs.cover_draw.bg.usc = 0x9000;
         break;
      case 13:
         /* clear_bindings_ready == false. */
         bindings_ready = false;
         break;
      case 14:
         /* Non-att transfer use (already applied above). */
         break;
      case 15:
         /* Intervening CDM overlaps RT0 in compute_attachments. */
         use_mid = true;
         init_cdm_cs(&cb_mid, &mid_cs, 1, HK_SYNC_COMPUTE);
         mid_cs.compute_attachments.list[0] = (struct drm_asahi_attachment){
            .pointer = plane.lo,
            .size = plane.hi - plane.lo,
         };
         mid_cs.compute_attachments.count = 1;
         break;
      case 16:
         /* Legacy drm/asahi (!has_frag_atts) with unknown att_bloom (UINT64_MAX). */
         cons_cs.sync.att_bloom = UINT64_MAX;
         break;
      case 17:
         /* Duplicate CB pointer in submit. */
         duplicate_cb = true;
         break;
      case 18:
         /* drm/aurora (has_frag_atts) with incomplete fragment_attachments. */
         cons_cs.fragment_attachments.complete = false;
         break;
      }

      struct vk_command_buffer *vk_cbs[3];
      unsigned cb_count = 0;
      unsigned stream_count = 0;
      vk_cbs[cb_count++] = &cb0.vk;
      stream_count++;
      if (use_mid) {
         vk_cbs[cb_count++] = &cb_mid.vk;
         stream_count++;
      }
      vk_cbs[cb_count++] = &cb1.vk;
      stream_count++;
      if (duplicate_cb) {
         vk_cbs[cb_count++] = &cb1.vk;
         stream_count++;
      }

      hk_cclear_resolve(vk_cbs, cb_count, bindings_ready);
      struct vk_queue_submit sub = {
         .command_buffer_count = cb_count,
         .command_buffers = vk_cbs,
      };
      bool strip[4] = {0}, pet[4] = {0};
      const unsigned n = hk_queue_select_dead_clear_vdms(
         &dev, &sub, uts_cs, bindings_ready, 0, NULL, 0, NULL, NULL,
         stream_count, strip, pet);
      if (mode == 0) {
         assert(n == 1 && strip[0] && pet[1]);
      } else {
         assert(n == 0);
         for (unsigned s = 0; s < stream_count; ++s)
            assert(!strip[s] && !pet[s]);
      }
   }

   /* Also verify uses_events and qcopy_had_untracked_host_xfer cancel active
    * candidates across CBs. */
   for (unsigned flag = 0; flag < 2; ++flag) {
      init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      init_mem(&mem, &bo, &va, UINT64_C(0x300000000), UINT64_C(0x10000000));
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, true);

      struct hk_cmd_buffer cb0, cb_ev, cb1;
      struct hk_cs prod_cs, cons_cs;
      struct hk_dead_clear_info dc_storage;
      struct hk_cclear_pass pass;
      struct hk_bg_eot progs[2];

      init_cmd(&cb0, &dev);
      init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, W, H);
      prod_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      struct hk_dead_clear_plane plane;
      assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                            PIPE_FORMAT_R32_UINT, &cv,
                                            dev.image_va_alias_gen, true,
                                            &plane));
      add_vdm_att(&prod_cs, plane.lo, plane.hi);
      add_vdm_att(&prod_cs, plane.meta_lo, plane.meta_hi);
      prod_cs.dead_clear =
         make_dead_clear_info(&dc_storage, &cb0, &prod_cs, &plane, 1);
      cb0.cclear.dead_clears = prod_cs.dead_clear;

      hk_cclear_fills_begin(&cb0);
      hk_cclear_note_clear_layer_ex(&cb0, &img0, 0, PIPE_FORMAT_R32_UINT, &cv,
                                    false, true, false, dev.image_va_alias_gen,
                                    true);
      hk_cclear_fills_end(&cb0);

      init_cmd(&cb_ev, &dev);
      if (flag == 0)
         cb_ev.state.uses_events = true;
      else
         cb_ev.qcopy_had_untracked_host_xfer = true;

      init_cmd(&cb1, &dev);
      init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, W, H);
      cons_cs.stats.cmds = 5;
      cons_cs.eot_stored_mask = 1;
      cons_cs.eot_full_stored_mask = 1;
      cons_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      add_vdm_att(&cons_cs, plane.lo, plane.hi);
      add_vdm_att(&cons_cs, plane.meta_lo, plane.meta_hi);
      {
         struct hk_image_view *vs[1] = {&view0};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear(&cb1, &cons_cs, &pass, progs, 1, vs, rts, W, H);
      }

      struct vk_command_buffer *vk_cbs[3] = {&cb0.vk, &cb_ev.vk, &cb1.vk};
      hk_cclear_resolve(vk_cbs, 3, true);
      struct vk_queue_submit sub = {
         .command_buffer_count = 3,
         .command_buffers = vk_cbs,
      };
      bool strip[2] = {0}, pet[2] = {0};
      const unsigned n = hk_queue_select_dead_clear_vdms(
         &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 2, strip, pet);
      assert(n == 0 && !strip[0] && !pet[1]);
   }
}

static void
test_select_z16_rounding_and_subrect_z_elided(void)
{
   /* 1. Z16_UNORM dead-clear plane uses hk_pack_z16_unorm() (0.3f -> 0x4ccd,
    * matching hk_zclear_note_clear_aspect_ex() and hardware rasterization) so
    * zclear consumer matches and strips cleanly.
    * 2. A sub-rect depth-cover consumer whose z_load was elided relying on
    * !PROCESS_EMPTY_TILES (cs->subrect_z_elided) must NOT match as a full
    * overwrite, must NOT strip the earlier dead clear VDM, and must NOT get
    * PROCESS_EMPTY_TILES forced on it. */
   struct hk_device dev;
   init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;
   init_mem(&mem, &bo, &va, UINT64_C(0x400000000), UINT64_C(0x10000000));

   const uint32_t w = 512, h = 512;
   struct hk_image zimg = {0};
   struct hk_image_view zview = {0};
   zimg.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   zimg.vk.image_type = VK_IMAGE_TYPE_2D;
   zimg.vk.format = VK_FORMAT_D16_UNORM;
   zimg.vk.extent = (VkExtent3D){w, h, 1};
   zimg.vk.mip_levels = 1;
   zimg.vk.array_layers = 1;
   zimg.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   zimg.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   zimg.plane_count = 1;
   zimg.va_bind_tracked = true;
   zimg.has_va_alias = 0;
   zimg.planes[0].mem = &mem;
   zimg.planes[0].addr = mem.bo->va->addr;
   zimg.planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z16_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = true,
      .layer_stride_B = UINT64_C(0x100000),
      .metadata_offset_B = UINT64_C(0x100000),
      .compression_layer_stride_B = UINT64_C(0x10000),
      .size_B = UINT64_C(0x110000),
   };
   zview.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   zview.vk.image = &zimg.vk;
   zview.vk.format = VK_FORMAT_D16_UNORM;
   zview.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   zview.vk.extent = (VkExtent3D){w, h, 1};
   zview.vk.base_mip_level = 0;
   zview.vk.level_count = 1;
   zview.vk.base_array_layer = 0;
   zview.vk.layer_count = 1;

   const VkClearDepthStencilValue dsv = {.depth = 0.3f, .stencil = 0};
   struct hk_dead_clear_plane plane;
   assert(hk_dead_clear_plane_init_zs(&dev, &zimg, VK_IMAGE_ASPECT_DEPTH_BIT, 0,
                                      &dsv, dev.image_va_alias_gen, true,
                                      &plane));
   assert(plane.value.zs_word == 0x4ccdu);

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs prod_cs, cons_cs;
   struct hk_dead_clear_info dc_storage;

   init_cmd(&cb0, &dev);
   init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, w, h);
   prod_cs.sync.att_bloom = hk_image_att_bloom(&zimg.vk);
   add_vdm_att(&prod_cs, plane.lo, plane.hi);
   add_vdm_att(&prod_cs, plane.meta_lo, plane.meta_hi);
   prod_cs.dead_clear =
      make_dead_clear_info(&dc_storage, &cb0, &prod_cs, &plane, 1);
   cb0.cclear.dead_clears = prod_cs.dead_clear;

   hk_cclear_fills_begin(&cb0);
   hk_zclear_note_clear_aspect_ex(&cb0, &zimg, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &dsv, false, true, false,
                                  dev.image_va_alias_gen, true);
   hk_cclear_fills_end(&cb0);

   init_cmd(&cb1, &dev);
   init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, w, h);
   cons_cs.stats.cmds = 1;
   cons_cs.sync.att_bloom = hk_image_att_bloom(&zimg.vk);
   add_vdm_att(&cons_cs, plane.lo, plane.hi);
   add_vdm_att(&cons_cs, plane.meta_lo, plane.meta_hi);
   VkRenderingAttachmentInfo d_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zview),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ds_ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}},
      .layerCount = 1,
      .pDepthAttachment = &d_att,
   };
   hk_zclear_begin_rendering(&cb1, &ds_ri);
   cons_cs.zclear = cb1.zclear.pending;
   cb1.zclear.has_passes = true;
   cb1.zclear.pending = (struct hk_zclear_pass){0};
   cb1.zclear.pass_depth--;

   cons_cs.cr.depth.buffer = plane.lo;
   cons_cs.cr.depth.meta =
      zimg.planes[0].addr + zimg.planes[0].layout.metadata_offset_B;
   agx_pack(&cons_cs.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = true;
      cfg.z_store = true;
   }

   struct vk_command_buffer *vk_cbs[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve(&dev, vk_cbs, 2, true);
   assert(hk_zclear_stream_starts_depth(&cons_cs));
   assert(cons_cs.zclear.depth.value == 0x4ccdu);

   struct vk_queue_submit sub = {
      .command_buffer_count = 2,
      .command_buffers = vk_cbs,
   };
   bool strip[2] = {0}, pet[2] = {0};
   unsigned n = hk_queue_select_dead_clear_vdms(
      &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 2, strip, pet);
   assert(n == 1 && strip[0] && !strip[1] && !pet[0] && pet[1]);

   /* Now simulate sub-rect depth cover elision (z_load=false, z_store=true,
    * zclear.depth.use=NONE, subrect_z_elided=true): must NOT strip or set PET. */
   cons_cs.zclear.depth.use = HK_ZCLEAR_USE_NONE;
   cons_cs.subrect_z_elided = true;
   agx_pack(&cons_cs.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = false;
      cfg.z_store = true;
   }
   n = hk_queue_select_dead_clear_vdms(&dev, &sub, NULL, true, 0, NULL, 0, NULL,
                                       NULL, 2, strip, pet);
   assert(n == 0 && !strip[0] && !pet[1]);

   /* Without subrect_z_elided, z_load=false + z_store=true is a full overwrite
    * and strips cleanly. */
   cons_cs.subrect_z_elided = false;
   n = hk_queue_select_dead_clear_vdms(&dev, &sub, NULL, true, 0, NULL, 0, NULL,
                                       NULL, 2, strip, pet);
   assert(n == 1 && strip[0] && !strip[1] && !pet[0] && pet[1]);
}

int
main(void)
{
   test_sync_strip_leading_and_pre_vdm_clamp();
   test_sync_strip_transitive_cdm_ta_split_and_fused_compose();
   test_select_multi_rt_split_consumers_and_post_barrier();
   test_select_cubemap_color_depth_stencil();
   test_select_negative_hazards();
   test_select_z16_rounding_and_subrect_z_elided();
   printf("test-hk-dead-clear-vdm: PASS\n");
   return 0;
}
