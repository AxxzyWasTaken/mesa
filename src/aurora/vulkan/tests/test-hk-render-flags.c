/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify VDM render command flag emission in asahi_fill_vdm_command():
 * - DRM_ASAHI_RENDER_SHADER_WRITES is gated by DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES
 *   (not agx_chip_g17_m5) and covers both m5_shader_writes_memory and HK_SYNC_GFX_MEM.
 * - DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS requires a complete, untruncated
 *   fragment attachment set (fragment_attachments.complete && count <= max_attachments).
 * - DRM_ASAHI_RENDER_SPLIT_EMPTY_TILES requires
 *   DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES. It doesn't depend on
 *   DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES, but a render with layers that has the
 *   first gets the second as well.
 */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../hk_queue.c"

int
drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                uint32_t handle_count)
{
   return -1;
}

static struct hk_device dev;
static struct hk_cmd_buffer dummy_cmd;
static struct agx_bo dummy_oq_bo;
static struct agx_va dummy_oq_va;

static void
init_dev(enum agx_chip chip, uint64_t features, uint32_t max_attachments)
{
   memset(&dev, 0, sizeof(dev));
   memset(&dummy_cmd, 0, sizeof(dummy_cmd));
   memset(&dummy_oq_bo, 0, sizeof(dummy_oq_bo));
   memset(&dummy_oq_va, 0, sizeof(dummy_oq_va));
   dummy_oq_va.addr = 0x100000ULL;
   dummy_oq_bo.va = &dummy_oq_va;

   dev.dev.chip = chip;
   dev.dev.params.features = features;
   dev.dev.params.max_attachments = max_attachments;
   dev.occlusion_queries.bo = &dummy_oq_bo;
   dummy_cmd.vk.base.device = &dev.vk;
   list_inithead(&dummy_cmd.vdm_allocations);
   list_inithead(&dummy_cmd.uploader.main.bos);
}

static void
init_whole_render_cs(struct hk_cs *cs, uint32_t att_count, bool complete)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = &dummy_cmd;
   cs->type = HK_CS_VDM;
   cs->addr = AGX_G17P_VDM_USER_BASE + 0x200000ULL;
   cs->area_x1 = 64;
   cs->area_y1 = 64;
   cs->tib.nr_samples = 1;
   cs->tib.sample_size_B = 4;
   cs->tib.tile_size = 32 * 32;
   cs->cr.layers = 1;
   cs->cr.whole_attachments = true;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->m5_continued_pass = false;
   cs->sync.kind = HK_SYNC_GFX;
   cs->fragment_attachments.count = att_count;
   cs->fragment_attachments.complete = complete;
}

static void
test_chip_flags(enum agx_chip chip)
{
   const uint64_t both_feats = DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES |
                               DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS;
   struct hk_cs cs;
   struct drm_asahi_cmd_render cmd;

   /* 1. Shader writes feature present: m5_shader_writes_memory OR HK_SYNC_GFX_MEM
    *    must emit DRM_ASAHI_RENDER_SHADER_WRITES regardless of chip (HAL200 & HAL300). */
   init_dev(chip, both_feats, 16);

   init_whole_render_cs(&cs, 1, true);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_SHADER_WRITES));
   assert(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS);

   init_whole_render_cs(&cs, 1, true);
   cs.m5_shader_writes_memory = true;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(cmd.flags & DRM_ASAHI_RENDER_SHADER_WRITES);

   init_whole_render_cs(&cs, 1, true);
   cs.sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(cmd.flags & DRM_ASAHI_RENDER_SHADER_WRITES);

   /* 2. Feature absent: never emit DRM_ASAHI_RENDER_SHADER_WRITES. */
   init_dev(chip, DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS, 16);
   init_whole_render_cs(&cs, 1, true);
   cs.m5_shader_writes_memory = true;
   cs.sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_SHADER_WRITES));

   /* 3. DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS requires fragment_attachments.complete,
    *    count <= max_attachments, cr.whole_attachments, and an unsplit pass
    *    (g17p_pass_begins && g17p_pass_ends). Merged and cross-CB-packed
    *    whole-attachment unsplit passes (m5_continued_pass == true) emit it
    *    too, while partial-area or split continued passes fail closed. */
   init_dev(chip, both_feats, 16);

   /* Incomplete attachment set must clear WHOLE_ATTACHMENTS. */
   init_whole_render_cs(&cs, 1, false);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   /* Exact limit is accepted. */
   init_whole_render_cs(&cs, 16, true);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS);

   /* Exceeding max_attachments (truncated on submit) must clear WHOLE_ATTACHMENTS. */
   init_whole_render_cs(&cs, 17, true);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   /* Merged / cross-CB-packed whole-attachment unsplit pass emits WHOLE_ATTACHMENTS. */
   init_whole_render_cs(&cs, 2, true);
   cs.m5_continued_pass = true;
   cs.render_pack_members = 4;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS);

   /* Continued pass with DRS partial render area must fail closed. */
   init_whole_render_cs(&cs, 2, true);
   cs.m5_continued_pass = true;
   cs.cr.whole_attachments = false;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   /* Split continued pass (!g17p_pass_begins or !g17p_pass_ends) must fail closed. */
   init_whole_render_cs(&cs, 2, true);
   cs.m5_continued_pass = true;
   cs.g17p_pass_begins = false;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   init_whole_render_cs(&cs, 2, true);
   cs.m5_continued_pass = true;
   cs.g17p_pass_ends = false;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   /* Continued pass with incomplete or truncated attachments must fail closed. */
   init_whole_render_cs(&cs, 2, false);
   cs.m5_continued_pass = true;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   init_whole_render_cs(&cs, 17, true);
   cs.m5_continued_pass = true;
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   /* Single-subresource fast path stays disabled for continued/packed passes so
    * full merged attachment lists are always emitted whenever fragment
    * attachments are enabled for the device. */
   if (agx_uses_fragment_attachments(&dev.dev)) {
      init_whole_render_cs(&cs, 1, true);
      cs.stats.cmds = 1;
      cs.target_start = 0x900000ULL;
      cs.target_size = 0x10000ULL;
      cs.fragment_attachments.list[0] = (struct drm_asahi_attachment){
         .pointer = 0x400000ULL, .size = 0x20000ULL,
      };
      {
         struct util_dynarray payload = UTIL_DYNARRAY_INIT;
         asahi_append_fragment_attachments_ex(&dev, &payload, &cs, NULL);
         assert(payload.size ==
                sizeof(struct drm_asahi_cmd_header) + sizeof(struct drm_asahi_attachment));
         const struct drm_asahi_attachment *emitted =
            (const struct drm_asahi_attachment *)((const uint8_t *)payload.data +
                                                  sizeof(struct drm_asahi_cmd_header));
         assert(emitted->pointer == 0x900000ULL && emitted->size == 0x10000ULL);
         util_dynarray_fini(&payload);
      }
      cs.m5_continued_pass = true;
      {
         struct util_dynarray payload = UTIL_DYNARRAY_INIT;
         asahi_append_fragment_attachments_ex(&dev, &payload, &cs, NULL);
         assert(payload.size ==
                sizeof(struct drm_asahi_cmd_header) + sizeof(struct drm_asahi_attachment));
         const struct drm_asahi_attachment *emitted =
            (const struct drm_asahi_attachment *)((const uint8_t *)payload.data +
                                                  sizeof(struct drm_asahi_cmd_header));
         assert(emitted->pointer == 0x400000ULL && emitted->size == 0x20000ULL);
         util_dynarray_fini(&payload);
      }
   }

   /* max_attachments == 0 with non-zero attachments must clear WHOLE_ATTACHMENTS. */
   init_dev(chip, both_feats, 0);
   init_whole_render_cs(&cs, 1, true);
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   assert(!(cmd.flags & DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));

   /* 4. Empty tiles in general and in the first segment of a render that the
    *    hardware splits. A kernel without the feature would refuse the latter. */
   for (unsigned i = 0; i < 16; ++i) {
      const bool process = i & 2, layers = i & 8;
      const bool feature = i & 1, split = feature && (i & 4);
      init_dev(chip, feature ? DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES : 0, 16);
      init_whole_render_cs(&cs, 1, true);
      cs.cr.layers = layers ? 4 : 1;
      cs.cr.process_empty_tiles = process;
      cs.cr.split_empty_tiles = i & 4;
      assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
      assert(!!(cmd.flags & DRM_ASAHI_RENDER_SPLIT_EMPTY_TILES) == split);
      assert(!!(cmd.flags & DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES) ==
             (process || (split && layers)));
   }

   /* 5. Buffered cover depth-load elision clears z_load in the queued command
    *    without mutating cs->cr.zls_control or stencil control bits. */
   init_dev(chip, both_feats, 16);
   init_whole_render_cs(&cs, 1, true);
   cs.cr.depth.buffer = 0x100000;
   cs.cr.stencil.buffer = 0x200000;
   cs.cr.isp_bgobjdepth = 0x3f800000;
   agx_pack(&cs.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_format = AGX_ZLS_FORMAT_32F;
      cfg.z_load = true;
      cfg.z_store = true;
      cfg.s_load = true;
      cfg.s_store = true;
   }
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, false, &cmd));
   {
      agx_unpack(NULL, &cmd.zls_ctrl, ZLS_CONTROL, zls);
      assert(zls.z_load && zls.z_store && zls.s_load && zls.s_store);
   }
   assert(asahi_fill_vdm_command(&dev, &cs, &cs.cr.bg.main, true, &cmd));
   {
      agx_unpack(NULL, &cmd.zls_ctrl, ZLS_CONTROL, zls);
      assert(!zls.z_load && zls.z_store && zls.s_load && zls.s_store);
      assert(zls.z_format == AGX_ZLS_FORMAT_32F);
      /* Recorded command stream must remain unmodified for concurrent replay. */
      agx_unpack(NULL, &cs.cr.zls_control, ZLS_CONTROL, rec);
      assert(rec.z_load && rec.z_store && rec.s_load && rec.s_store);
   }
}

int
main(void)
{
   test_chip_flags(AGX_CHIP_G17P); /* HAL200 (M4 Max) */
   test_chip_flags(AGX_CHIP_G17S); /* HAL300 (M5) */
   test_chip_flags(AGX_CHIP_G18G); /* HAL300 (G18G) */
   puts("hk_render_flags: ok");
   return 0;
}
