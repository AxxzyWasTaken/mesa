/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG
#include <assert.h>

struct test_fixture {
   struct hk_device dev;
   struct agx_va mem_va;
   struct agx_bo mem_bo;
   struct hk_device_memory mem;
   struct hk_image img;
   struct hk_image_view views[4];
};

static void
init_fixture(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.dev.chip = AGX_CHIP_G17C;

   f->mem_va.addr = UINT64_C(0x100000000);
   f->mem_bo.va = &f->mem_va;
   f->mem_bo.size = UINT64_C(0x10000000); /* 256 MiB */
   f->mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   f->mem.bo = &f->mem_bo;
   simple_mtx_init(&f->mem.shader_reach.lock, mtx_plain);

   /* Compressed 4096x4096x4 Z16_UNORM shadow cascade array at BO offset 0:
    * 4 layers x 32 MiB texels = 128 MiB; metadata at +128 MiB, 4 x 512 KiB. */
   f->img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   f->img.vk.image_type = VK_IMAGE_TYPE_2D;
   f->img.vk.format = VK_FORMAT_D16_UNORM;
   f->img.vk.extent = (VkExtent3D){4096, 4096, 1};
   f->img.vk.mip_levels = 1;
   f->img.vk.array_layers = 4;
   f->img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   f->img.plane_count = 1;
   f->img.planes[0].mem = &f->mem;
   f->img.planes[0].addr = f->mem_va.addr;
   f->img.planes[0].bo_offset_B = 0;
   f->img.planes[0].layout = (struct ail_layout){
      .width_px = 4096,
      .height_px = 4096,
      .depth_px = 4,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z16_UNORM,
      .compressed = true,
      .layer_stride_B = UINT64_C(0x2000000),
      .metadata_offset_B = UINT64_C(0x8000000),
      .compression_layer_stride_B = UINT64_C(0x80000),
      .size_B = UINT64_C(0x8200000),
   };

   for (unsigned i = 0; i < 4; ++i) {
      f->views[i].vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
      f->views[i].vk.image = &f->img.vk;
      f->views[i].vk.format = VK_FORMAT_D16_UNORM;
      f->views[i].vk.base_mip_level = 0;
      f->views[i].vk.level_count = 1;
      f->views[i].vk.base_array_layer = i;
      f->views[i].vk.layer_count = 1;
   }
}

static void
init_cmd(struct hk_cmd_buffer *cmd, struct hk_device *dev, bool enabled)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   cmd->zclear.enabled = enabled;
}

static void
attach_vdm_pass(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                const struct test_fixture *f, unsigned layer)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->cr.depth.buffer =
      f->img.planes[0].addr + (uint64_t)layer * f->img.planes[0].layout.layer_stride_B;
   cs->cr.depth.meta =
      f->img.planes[0].addr + f->img.planes[0].layout.metadata_offset_B +
      (uint64_t)layer * f->img.planes[0].layout.compression_layer_stride_B;
   if (hk_zclear_pass_has_use(&cmd->zclear.pending)) {
      cs->zclear = cmd->zclear.pending;
      cmd->zclear.has_passes = true;
   }
   cmd->zclear.pending = (struct hk_zclear_pass){0};
   list_addtail(&cs->node, &cmd->control_streams);
}

static VkRenderingInfo
make_depth_rendering_info(VkRenderingAttachmentInfo *depth_att,
                          struct hk_image_view *view, uint32_t w, uint32_t h)
{
   *depth_att = (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .resolveMode = VK_RESOLVE_MODE_NONE,
   };
   return (VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}},
      .layerCount = 1,
      .pDepthAttachment = depth_att,
   };
}

static void
record_fast_clear(struct hk_cmd_buffer *cmd, const struct hk_image *img,
                  unsigned first, unsigned count, uint32_t word)
{
   hk_zclear_internal_begin(cmd);
   hk_zclear_write_layers(cmd, img, 0, first, count);
   hk_zclear_set(cmd, img, 0, first, count, word);
   hk_zclear_internal_end(cmd);
}

static void
test_cross_cb_cascades_and_shader_reach(void)
{
   struct test_fixture f;
   init_fixture(&f);

   /* Non-overlapping buffer on the same 256 MiB heap (like placed buffers at
    * +0x8200000 after the shadow array). */
   hk_device_memory_note_binding(&f.mem, UINT64_C(0x8200000),
                                 UINT64_C(0xa000000), false);

   struct hk_cmd_buffer cbs[5];
   struct hk_cs passes[4];
   struct vk_command_buffer *submit[5];
   for (unsigned i = 0; i < 5; ++i) {
      init_cmd(&cbs[i], &f.dev, true);
      submit[i] = &cbs[i].vk;
   }

   /* CB0 clears all 4 cascade layers to 1.0 (0xffff). */
   record_fast_clear(&cbs[0], &f.img, 0, 4, 0xffff);
   assert(cbs[0].zclear.layer_count == 4);

   /* CB1..CB4 each run an application compute shader (exposing the layers)
    * before rendering layer 0..3, with internal pre/post helper work. */
   for (unsigned i = 0; i < 4; ++i) {
      hk_zclear_write_shader(&cbs[i + 1]);
      VkRenderingAttachmentInfo z_att;
      VkRenderingInfo info =
         make_depth_rendering_info(&z_att, &f.views[i], 4096, 4096);
      hk_zclear_begin_rendering(&cbs[i + 1], &info);
      assert(cbs[i + 1].zclear.pending.depth.use == HK_ZCLEAR_USE_ENTRY);
      assert(cbs[i + 1].zclear.pending.depth.layer.exposed);
      attach_vdm_pass(&cbs[i + 1], &passes[i], &f, i);
      cbs[i + 1].zclear.pass_depth--;
   }

   hk_zclear_resolve_mode(&f.dev, submit, 5, true);
   for (unsigned i = 0; i < 4; ++i) {
      assert(passes[i].zclear.depth.start_from_value);
      assert(passes[i].zclear.depth.value == 0xffff);
      assert(hk_zclear_stream_starts(&passes[i]));
   }

   /* Now bind a buffer overlapping layer 2's metadata: layer 2 must fall back
    * to load while keeping layers 0, 1, 3 enabled. */
   const uint64_t l2_meta_off =
      f.img.planes[0].layout.metadata_offset_B +
      2 * f.img.planes[0].layout.compression_layer_stride_B;
   hk_device_memory_note_binding(&f.mem, l2_meta_off, l2_meta_off + 4096,
                                 false);

   hk_zclear_resolve_mode(&f.dev, submit, 5, true);
   assert(passes[0].zclear.depth.start_from_value);
   assert(passes[1].zclear.depth.start_from_value);
   assert(!passes[2].zclear.depth.start_from_value);
   assert(passes[3].zclear.depth.start_from_value);

   /* Disabling must clear any previous submission's start_from_value. */
   hk_zclear_resolve_mode(&f.dev, submit, 5, false);
   for (unsigned i = 0; i < 4; ++i)
      assert(!passes[i].zclear.depth.start_from_value);
}

static void
test_other_address_and_shared_memory_rejected(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb;
   struct hk_cs pass;
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);

   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb, &info);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_LOCAL);
   assert(!cb.zclear.pending.depth.layer.exposed);
   attach_vdm_pass(&cb, &pass, &f, 0);
   cb.zclear.pass_depth--;

   struct vk_command_buffer *submit[1] = {&cb.vk};
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(pass.zclear.depth.start_from_value);

   /* Any binding with a separate GPU VA (even non-storage, even unexposed)
    * must reject. */
   hk_device_memory_note_binding(&f.mem, 0, 0, true);
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(!pass.zclear.depth.start_from_value);

   /* Shared / exported / imported BOs must also reject. */
   init_fixture(&f);
   f.mem_bo.flags = AGX_BO_SHARED;
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(!pass.zclear.depth.start_from_value);
}

static void
test_second_pass_and_transfer_invalidation(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs p0, p1;
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);

   record_fast_clear(&cb0, &f.img, 0, 2, 0x1234);

   /* Transfer targeting layer 1's VA range drops layer 1, keeps layer 0. */
   const uint64_t l1_lo =
      f.img.planes[0].addr + f.img.planes[0].layout.layer_stride_B;
   hk_sync_xfer_begin_dst_bloom(&cb0, l1_lo, l1_lo + 4096, false, 0);
   hk_sync_xfer_end(&cb0);
   assert(cb0.zclear.layer_count == 1);

   /* First pass on layer 0 takes USE_ENTRY; second pass on layer 0 in the same
    * CB sees the first pass's attachment write and gets USE_NONE. */
   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info0 =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb1, &info0);
   assert(cb1.zclear.pending.depth.use == HK_ZCLEAR_USE_ENTRY);
   attach_vdm_pass(&cb1, &p0, &f, 0);
   cb1.zclear.pass_depth--;

   hk_zclear_begin_rendering(&cb1, &info0);
   assert(cb1.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);
   attach_vdm_pass(&cb1, &p1, &f, 0);
   cb1.zclear.pass_depth--;

   struct vk_command_buffer *submit[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve_mode(&f.dev, submit, 2, true);
   assert(p0.zclear.depth.start_from_value);
   assert(p0.zclear.depth.value == 0x1234);
   assert(!p1.zclear.depth.start_from_value);
}

static void
test_pre_gfx_and_stream_starts_guards(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb;
   struct hk_cs pass;
   init_cmd(&cb, &f.dev, true);

   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb, &info);
   attach_vdm_pass(&cb, &pass, &f, 0);
   cb.current_cs.gfx = &pass;

   /* Unknown pre_gfx write while pass is open must cancel pass->zclear. */
   hk_zclear_write_all(&cb, HK_ZCLEAR_STAT_ALL_PRE_GFX);
   assert(!hk_zclear_pass_has_use(&pass.zclear));
   cb.current_cs.gfx = NULL;
   cb.zclear.pass_depth--;

   struct vk_command_buffer *submit[1] = {&cb.vk};
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(!pass.zclear.depth.start_from_value);

   /* Verify hk_zclear_stream_starts() guards. */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   hk_zclear_begin_rendering(&cb, &info);
   attach_vdm_pass(&cb, &pass, &f, 0);
   cb.zclear.pass_depth--;
   hk_zclear_resolve_mode(&f.dev, submit, 1, true);
   assert(hk_zclear_stream_starts(&pass));

   /* In-CB continued pass (render_pack_members == 0) must stay rejected, while
    * a cross-CB render-packed stream (render_pack_members > 0) starts from
    * the first member's clear value. */
   pass.m5_continued_pass = true;
   pass.render_pack_members = 0;
   assert(!hk_zclear_stream_starts(&pass));
   pass.render_pack_members = 2;
   assert(hk_zclear_stream_starts(&pass));
   pass.m5_continued_pass = false;
   pass.render_pack_members = 0;

   pass.m5_shader_writes_memory = true;
   assert(!hk_zclear_stream_starts(&pass));
   pass.m5_shader_writes_memory = false;

   pass.g17p_pass_begins = false;
   assert(!hk_zclear_stream_starts(&pass));
   pass.g17p_pass_begins = true;

   pass.cr.depth.meta ^= 0x1000;
   assert(!hk_zclear_stream_starts(&pass));
}

static void
test_set_guards_events_duplicates_and_sparse(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs pass;
   init_cmd(&cb0, &f.dev, true);

   /* hk_zclear_set must ignore clears during open pass, conditional render,
    * deferred clear flush, meta, and brl transition. */
   cb0.zclear.pass_depth = 1;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.zclear.pass_depth = 0;

   cb0.state.conditional.active = true;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.state.conditional.active = false;

   cb0.state.deferred_clear_flushing = true;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.state.deferred_clear_flushing = false;

   cb0.in_meta = true;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.in_meta = false;

   cb0.sync.brl_transition_active = true;
   record_fast_clear(&cb0, &f.img, 0, 1, 0xffff);
   assert(cb0.zclear.layer_count == 0);
   cb0.sync.brl_transition_active = false;

   /* Re-clearing the same layer updates in-place without duplicating. */
   record_fast_clear(&cb0, &f.img, 0, 1, 0x1111);
   record_fast_clear(&cb0, &f.img, 0, 1, 0x2222);
   assert(cb0.zclear.layer_count == 1);
   assert(cb0.zclear.layers[0].value == 0x2222);

   init_cmd(&cb1, &f.dev, true);
   VkRenderingAttachmentInfo z_att;
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb1, &info);
   attach_vdm_pass(&cb1, &pass, &f, 0);
   cb1.zclear.pass_depth--;

   /* Duplicate CB in one submission must disable start_from_value. */
   struct vk_command_buffer *dup[3] = {&cb0.vk, &cb1.vk, &cb1.vk};
   hk_zclear_resolve_mode(&f.dev, dup, 3, true);
   assert(!pass.zclear.depth.start_from_value);

   /* Normal 2-CB submission works. */
   struct vk_command_buffer *ok[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve_mode(&f.dev, ok, 2, true);
   assert(pass.zclear.depth.start_from_value);
   assert(pass.zclear.depth.value == 0x2222);

   /* Events on CB1 disable start_from_value. */
   cb1.state.uses_events = true;
   hk_zclear_resolve_mode(&f.dev, ok, 2, true);
   assert(!pass.zclear.depth.start_from_value);
   cb1.state.uses_events = false;

   /* Only a second address for this allocation invalidates the clear.
    * An unresolved wait must also undo a previous submission's decision.
    */
   p_atomic_set(&f.dev.sparse_used, 1);
   hk_zclear_resolve_mode(&f.dev, ok, 2, true);
   assert(pass.zclear.depth.start_from_value);
   hk_zclear_resolve_mode(&f.dev, ok, 2, false);
   assert(!pass.zclear.depth.start_from_value);

   /* Large batch (> 16 CBs) duplicate detection via pointer set. Heap-allocate
    * extra[] because sizeof(struct hk_cmd_buffer) is ~400 KiB and 21 command
    * buffers on the stack would exceed the default 8 MiB stack limit. */
   struct hk_cmd_buffer *extra = calloc(18, sizeof(*extra));
   assert(extra != NULL);
   struct vk_command_buffer *large[20];
   large[0] = &cb0.vk;
   large[1] = &cb1.vk;
   for (unsigned i = 0; i < 18; ++i) {
      init_cmd(&extra[i], &f.dev, true);
      large[2 + i] = &extra[i].vk;
   }
   hk_zclear_resolve_mode(&f.dev, large, 20, true);
   assert(pass.zclear.depth.start_from_value);

   large[19] = &cb1.vk;
   hk_zclear_resolve_mode(&f.dev, large, 20, true);
   assert(!pass.zclear.depth.start_from_value);
   free(extra);

   hk_zclear_resolve_mode(&f.dev, ok, 2, true);
   assert(pass.zclear.depth.start_from_value);
   p_atomic_set(&f.mem.has_sparse_binding, true);
   hk_zclear_resolve_mode(&f.dev, ok, 2, true);
   assert(!pass.zclear.depth.start_from_value);

   /* Enabled on all AGX3 path chips (native AGX3, M5, and G18G); AGX2 stays disabled. */
   f.dev.dev.chip = AGX_CHIP_G15G;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G15S;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G16G;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17P;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G13G;
   assert(!hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17G;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17S;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17C;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G17D;
   assert(hk_zclear_device_enabled(&f.dev));
   f.dev.dev.chip = AGX_CHIP_G18G;
   assert(hk_zclear_device_enabled(&f.dev));

   /* Mid-recording deferred-clear flushes stay excluded from hk_zclear_set(),
    * while flushes at vkEndCommandBuffer() (deferred_clear_flushing_at_end)
    * record the layer for cross-CB passes in the same submission. */
   struct hk_cmd_buffer cb_defer;
   init_cmd(&cb_defer, &f.dev, true);
   cb_defer.state.deferred_clear_flushing = true;
   record_fast_clear(&cb_defer, &f.img, 0, 1, 0x3f800000u);
   assert(cb_defer.zclear.layer_count == 0);
   cb_defer.state.deferred_clear_flushing_at_end = true;
   record_fast_clear(&cb_defer, &f.img, 0, 1, 0x3f800000u);
   assert(cb_defer.zclear.layer_count == 1);
   assert(cb_defer.zclear.layers[0].value == 0x3f800000u);
}

static void
test_non_qualifying_render_passes_rejected(void)
{
   struct test_fixture f;
   init_fixture(&f);

   struct hk_cmd_buffer cb;
   VkRenderingAttachmentInfo z_att;

   /* Sparse images themselves are never clear-value candidates. */
   init_cmd(&cb, &f.dev, true);
   f.img.vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   assert(!cb.zclear.layer_count);
   VkRenderingInfo sparse =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb, &sparse);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);
   f.img.vk.create_flags = 0;

   /* Partial renderArea */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo partial =
      make_depth_rendering_info(&z_att, &f.views[0], 2048, 4096);
   hk_zclear_begin_rendering(&cb, &partial);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);

   /* Resuming pass stays rejected */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo resuming =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   resuming.flags = VK_RENDERING_RESUMING_BIT;
   hk_zclear_begin_rendering(&cb, &resuming);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);

   /* Multiview, layered, resolve, and format mismatch stay rejected */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo multiview =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   multiview.viewMask = 1;
   hk_zclear_begin_rendering(&cb, &multiview);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);

   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo layered =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   layered.layerCount = 2;
   hk_zclear_begin_rendering(&cb, &layered);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);

   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo resolved =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   z_att.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   hk_zclear_begin_rendering(&cb, &resolved);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);

   /* Suspending pass, secondary-contents pass, color+depth, and
    * storeOp DONT_CARE / NONE are now accepted. */
   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo suspending =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   suspending.flags = VK_RENDERING_SUSPENDING_BIT;
   hk_zclear_begin_rendering(&cb, &suspending);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_LOCAL);

   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo dont_care =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   z_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   hk_zclear_begin_rendering(&cb, &dont_care);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_LOCAL);

   init_cmd(&cb, &f.dev, true);
   record_fast_clear(&cb, &f.img, 0, 1, 0xffff);
   VkRenderingInfo store_none =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   z_att.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   hk_zclear_begin_rendering(&cb, &store_none);
   assert(cb.zclear.pending.depth.use == HK_ZCLEAR_USE_LOCAL);
}

static void
test_split_depth_stencil_and_uncompressed(void)
{
   struct test_fixture f;
   init_fixture(&f);

   /* Configure a 2-plane split D32_SFLOAT_S8_UINT G-buffer depth/stencil
    * attachment (plane 0: compressed Z32_FLOAT; plane 1: compressed S8_UINT)
    * alongside an uncompressed colour attachment. */
   struct hk_image ds = {0}, color = {0};
   struct hk_image_view ds_view = {0}, color_view = {0};

   ds.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   ds.vk.image_type = VK_IMAGE_TYPE_2D;
   ds.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   ds.vk.extent = (VkExtent3D){1920, 1080, 1};
   ds.vk.mip_levels = 1;
   ds.vk.array_layers = 1;
   ds.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   ds.plane_count = 2;
   ds.planes[0].mem = &f.mem;
   ds.planes[0].addr = f.mem_va.addr;
   ds.planes[0].bo_offset_B = 0;
   ds.planes[0].layout = (struct ail_layout){
      .width_px = 1920,
      .height_px = 1080,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .compressed = true,
      .size_B = UINT64_C(0x1000000),
      .metadata_offset_B = UINT64_C(0xf00000),
   };
   ds.planes[1].mem = &f.mem;
   ds.planes[1].addr = f.mem_va.addr + UINT64_C(0x1000000);
   ds.planes[1].bo_offset_B = UINT64_C(0x1000000);
   ds.planes[1].layout = (struct ail_layout){
      .width_px = 1920,
      .height_px = 1080,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_S8_UINT,
      .compressed = true,
      .size_B = UINT64_C(0x400000),
      .metadata_offset_B = UINT64_C(0x3c0000),
   };
   ds_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   ds_view.vk.image = &ds.vk;
   ds_view.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   ds_view.vk.base_mip_level = 0;
   ds_view.vk.level_count = 1;
   ds_view.vk.base_array_layer = 0;
   ds_view.vk.layer_count = 1;

   color.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   color.vk.image_type = VK_IMAGE_TYPE_2D;
   color.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   color.vk.extent = (VkExtent3D){1920, 1080, 1};
   color.vk.mip_levels = 1;
   color.vk.array_layers = 1;
   color.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   color.plane_count = 1;
   color.planes[0].mem = &f.mem;
   color.planes[0].addr = f.mem_va.addr + UINT64_C(0x2000000);
   color.planes[0].bo_offset_B = UINT64_C(0x2000000);
   color.planes[0].layout = (struct ail_layout){
      .width_px = 1920,
      .height_px = 1080,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .size_B = UINT64_C(0x1000000),
   };
   color_view.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   color_view.vk.image = &color.vk;
   color_view.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   color_view.vk.level_count = 1;
   color_view.vk.layer_count = 1;

   struct hk_cmd_buffer cb0, cb1, cb2;
   struct hk_cs p1, p2;
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   init_cmd(&cb2, &f.dev, true);

   /* CB0 clears both depth (0.5f) and stencil (0x3a) via kept clear VDM. */
   const VkClearDepthStencilValue clear_ds = {.depth = 0.5f, .stencil = 0x3a};
   hk_zclear_note_clear_aspect(&cb0, &ds,
                               VK_IMAGE_ASPECT_DEPTH_BIT |
                                  VK_IMAGE_ASPECT_STENCIL_BIT,
                               0, 1, &clear_ds, false);
   assert(cb0.zclear.layer_count == 2);

   /* CB1 renders a color+depth+stencil G-buffer pass loading both aspects. */
   VkRenderingAttachmentInfo c_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&color_view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo d_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&ds_view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo s_att = d_att;
   s_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   VkRenderingInfo gbuf = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {1920, 1080}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &c_att,
      .pDepthAttachment = &d_att,
      .pStencilAttachment = &s_att,
   };
   hk_zclear_begin_rendering(&cb1, &gbuf);
   assert(cb1.zclear.pending.depth.use == HK_ZCLEAR_USE_ENTRY);
   assert(cb1.zclear.pending.stencil.use == HK_ZCLEAR_USE_ENTRY);

   memset(&p1, 0, sizeof(p1));
   p1.cmd = &cb1;
   p1.type = HK_CS_VDM;
   p1.g17p_pass_begins = true;
   p1.g17p_pass_ends = true;
   p1.cr.depth.buffer = ds.planes[0].addr;
   p1.cr.depth.meta = ds.planes[0].addr + ds.planes[0].layout.metadata_offset_B;
   p1.cr.stencil.buffer = ds.planes[1].addr;
   p1.cr.stencil.meta =
      ds.planes[1].addr + ds.planes[1].layout.metadata_offset_B;
   p1.zclear = cb1.zclear.pending;
   cb1.zclear.has_passes = true;
   cb1.zclear.pending = (struct hk_zclear_pass){0};
   list_addtail(&p1.node, &cb1.control_streams);
   cb1.zclear.pass_depth--;

   struct vk_command_buffer *sub2[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve_mode(&f.dev, sub2, 2, true);
   assert(p1.zclear.depth.start_from_value &&
          p1.zclear.depth.value == fui(0.5f));
   assert(p1.zclear.stencil.start_from_value &&
          p1.zclear.stencil.value == 0x3a);
   assert(hk_zclear_stream_starts_depth(&p1));
   assert(hk_zclear_stream_starts_stencil(&p1));

   /* Compressed plane requires non-zero meta on stream. */
   p1.cr.stencil.meta = 0;
   assert(!hk_zclear_stream_starts_stencil(&p1));
   p1.cr.stencil.meta =
      ds.planes[1].addr + ds.planes[1].layout.metadata_offset_B;

   /* Per-aspect invalidation: a depth-only pass in CB1 leaves plane 1
    * (stencil) intact for CB2's stencil-only pass. */
   init_cmd(&cb1, &f.dev, true);
   init_cmd(&cb2, &f.dev, true);
   VkRenderingInfo depth_only = gbuf;
   depth_only.pStencilAttachment = NULL;
   hk_zclear_begin_rendering(&cb1, &depth_only);
   cb1.zclear.pass_depth--;

   VkRenderingInfo stencil_only = gbuf;
   stencil_only.pDepthAttachment = NULL;
   hk_zclear_begin_rendering(&cb2, &stencil_only);
   assert(cb2.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);
   assert(cb2.zclear.pending.stencil.use == HK_ZCLEAR_USE_ENTRY);
   memset(&p2, 0, sizeof(p2));
   p2.cmd = &cb2;
   p2.type = HK_CS_VDM;
   p2.g17p_pass_begins = true;
   p2.cr.stencil.buffer = ds.planes[1].addr;
   p2.cr.stencil.meta =
      ds.planes[1].addr + ds.planes[1].layout.metadata_offset_B;
   p2.zclear = cb2.zclear.pending;
   cb2.zclear.has_passes = true;
   cb2.zclear.pending = (struct hk_zclear_pass){0};
   list_addtail(&p2.node, &cb2.control_streams);
   cb2.zclear.pass_depth--;

   struct vk_command_buffer *sub3[3] = {&cb0.vk, &cb1.vk, &cb2.vk};
   hk_zclear_resolve_mode(&f.dev, sub3, 3, true);
   assert(!hk_zclear_stream_starts_depth(&p2));
   assert(hk_zclear_stream_starts_stencil(&p2));
   assert(p2.zclear.stencil.value == 0x3a);

   /* Uncompressed Z32_FLOAT + S8_UINT works when cr.*.meta == 0, and rejects
    * mismatched cr.*.meta != 0. */
   ds.planes[0].layout.compressed = false;
   ds.planes[0].layout.metadata_offset_B = 0;
   ds.planes[1].layout.compressed = false;
   ds.planes[1].layout.metadata_offset_B = 0;

   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   hk_zclear_note_clear_aspect(&cb0, &ds,
                               VK_IMAGE_ASPECT_DEPTH_BIT |
                                  VK_IMAGE_ASPECT_STENCIL_BIT,
                               0, 1, &clear_ds, true);
   /* Exposed clear with a shader-reachable overlapping binding must fail. */
   hk_device_memory_note_binding(&f.mem, 0, UINT64_C(0x1000000), false);
   hk_zclear_begin_rendering(&cb1, &gbuf);
   memset(&p1, 0, sizeof(p1));
   p1.cmd = &cb1;
   p1.type = HK_CS_VDM;
   p1.g17p_pass_begins = true;
   p1.cr.depth.buffer = ds.planes[0].addr;
   p1.cr.stencil.buffer = ds.planes[1].addr;
   p1.zclear = cb1.zclear.pending;
   cb1.zclear.has_passes = true;
   cb1.zclear.pending = (struct hk_zclear_pass){0};
   list_addtail(&p1.node, &cb1.control_streams);
   cb1.zclear.pass_depth--;

   hk_zclear_resolve_mode(&f.dev, sub2, 2, true);
   /* Plane 0 overlapped the shader-reachable binding -> rejected; plane 1 did
    * not -> accepted with meta == 0. */
   assert(!hk_zclear_stream_starts_depth(&p1));
   assert(hk_zclear_stream_starts_stencil(&p1));
   p1.cr.stencil.meta = 0x1000;
   assert(!hk_zclear_stream_starts_stencil(&p1));

   /* Guards on hk_zclear_note_clear_aspect(). */
   init_cmd(&cb0, &f.dev, true);
   cb0.state.conditional.active = true;
   hk_zclear_note_clear_aspect(&cb0, &ds, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                               &clear_ds, false);
   assert(cb0.zclear.layer_count == 0);
   cb0.state.conditional.active = false;

   cb0.in_meta = true;
   hk_zclear_note_clear_aspect(&cb0, &ds, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                               &clear_ds, false);
   assert(cb0.zclear.layer_count == 0);
   cb0.in_meta = false;

   cb0.zclear.pass_depth = 1;
   hk_zclear_note_clear_aspect(&cb0, &ds, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                               &clear_ds, false);
   assert(cb0.zclear.layer_count == 0);
   cb0.zclear.pass_depth = 0;
}

static void
test_cross_cb_layout_hidden_and_guards(void)
{
   struct test_fixture f;
   init_fixture(&f);
   f.dev.image_va_alias_gen = 11;
   f.img.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   f.img.planes[0].layout.tiling = AIL_TILING_TWIDDLED;
   f.img.planes[0].layout.level_offsets_B[0] = 0;
   f.img.planes[0].layout.level_offsets_B[1] =
      f.img.planes[0].layout.layer_stride_B;
   f.img.va_bind_tracked = true;
   f.img.has_va_alias = 0;

   /* Overlapping shader-reachable binding on f.mem so a non-hidden clear
    * fails after any compute shader, isolating layout_hidden behavior. */
   hk_device_memory_note_binding(&f.mem, 0, f.img.planes[0].layout.size_B,
                                 false);

   const VkClearDepthStencilValue clear_ds = {.depth = 0.25f, .stencil = 0};
   struct hk_cmd_buffer cb0, cb1, cb2;
   struct hk_cs p1;
   VkRenderingAttachmentInfo z_att;

   /* (a) Cross-CB layout_hidden: CB0 clears hidden, CB1 runs compute shader
    * with NO exposing barrier, CB1 renders layer 0 -> starts AND sets
    * hidden_intact so m5_shader_writes_memory is bypassed. */
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   hk_zclear_note_clear_aspect_ex(&cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &clear_ds, false, true, false,
                                  f.dev.image_va_alias_gen, true);
   hk_zclear_write_shader(&cb1);
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb1, &info);
   attach_vdm_pass(&cb1, &p1, &f, 0);
   cb1.zclear.pass_depth--;

   struct vk_command_buffer *sub2[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve(&f.dev, sub2, 2, true);
   assert(p1.zclear.depth.start_from_value && p1.zclear.depth.hidden_intact);
   assert(hk_zclear_stream_starts_depth(&p1));
   p1.m5_shader_writes_memory = true;
   assert(hk_zclear_stream_starts_depth(&p1));

   /* zclear_continued_ok permits continued pass while raw m5_continued_pass
    * rejects it. */
   p1.m5_continued_pass = true;
   p1.zclear_continued_ok = false;
   assert(!hk_zclear_stream_starts_depth(&p1));
   p1.zclear_continued_ok = true;
   assert(hk_zclear_stream_starts_depth(&p1));
   p1.m5_continued_pass = false;
   p1.zclear_continued_ok = false;

   /* Re-resolving after dev.image_va_alias_gen++ must reject cross-CB hidden. */
   p_atomic_inc(&f.dev.image_va_alias_gen);
   hk_zclear_resolve(&f.dev, sub2, 2, true);
   assert(!p1.zclear.depth.start_from_value && !p1.zclear.depth.hidden_intact);
   assert(!hk_zclear_stream_starts_depth(&p1));

   /* (b) Exposing barrier in CB1 (-> GENERAL) before shader -> rejected. */
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   hk_zclear_note_clear_aspect_ex(&cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &clear_ds, false, true, false,
                                  f.dev.image_va_alias_gen, true);
   {
      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&f.img),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .levelCount = 1,
            .layerCount = 4,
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
   hk_zclear_begin_rendering(&cb1, &info);
   attach_vdm_pass(&cb1, &p1, &f, 0);
   cb1.zclear.pass_depth--;
   hk_zclear_resolve(&f.dev, sub2, 2, true);
   assert(!p1.zclear.depth.start_from_value);
   assert(!hk_zclear_stream_starts_depth(&p1));

   /* (c) GENERAL attachment layout on CB1 -> rejected after shader. */
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   hk_zclear_note_clear_aspect_ex(&cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &clear_ds, false, true, false,
                                  f.dev.image_va_alias_gen, true);
   hk_zclear_write_shader(&cb1);
   VkRenderingInfo gen_info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   z_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   hk_zclear_begin_rendering(&cb1, &gen_info);
   attach_vdm_pass(&cb1, &p1, &f, 0);
   cb1.zclear.pass_depth--;
   hk_zclear_resolve(&f.dev, sub2, 2, true);
   assert(!p1.zclear.depth.start_from_value);

   /* (d) 3-CB chain: intermediate CB1 exposing barrier invalidates CB2. */
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   init_cmd(&cb2, &f.dev, true);
   hk_zclear_note_clear_aspect_ex(&cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &clear_ds, false, true, false,
                                  f.dev.image_va_alias_gen, true);
   {
      VkImageMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&f.img),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .levelCount = 1,
            .layerCount = 4,
         },
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb1, &dep);
   }
   hk_zclear_write_shader(&cb2);
   info = make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb2, &info);
   attach_vdm_pass(&cb2, &p1, &f, 0);
   cb2.zclear.pass_depth--;
   struct vk_command_buffer *sub3[3] = {&cb0.vk, &cb1.vk, &cb2.vk};
   hk_zclear_resolve(&f.dev, sub3, 3, true);
   assert(!p1.zclear.depth.start_from_value);

   /* (e) Non-hidden clear (layout_hidden=false, no shader) starts with
    * hidden_intact=false so m5_shader_writes_memory blocks starting. */
   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   hk_zclear_note_clear_aspect_ex(&cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &clear_ds, false, false, false, 0, false);
   info = make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb1, &info);
   attach_vdm_pass(&cb1, &p1, &f, 0);
   cb1.zclear.pass_depth--;
   hk_zclear_resolve(&f.dev, sub2, 2, true);
   assert(p1.zclear.depth.start_from_value && !p1.zclear.depth.hidden_intact);
   assert(hk_zclear_stream_starts_depth(&p1));
   p1.m5_shader_writes_memory = true;
   assert(!hk_zclear_stream_starts_depth(&p1));

   /* (f) mip_levels > 1 tracks mip-0 only and rejects mip-1 views. */
   f.img.vk.mip_levels = 2;
   f.img.planes[0].layout.levels = 2;
   f.img.planes[0].layout.level_offsets_B[0] = 0;
   f.img.planes[0].layout.level_offsets_B[1] = UINT64_C(0x1800000);
   f.img.planes[0].layout.level_offsets_B[2] =
      f.img.planes[0].layout.layer_stride_B;
   f.img.planes[0].layout.level_offsets_compressed_B[0] = 0;
   f.img.planes[0].layout.level_offsets_compressed_B[1] = UINT64_C(0x60000);
   f.img.planes[0].layout.level_offsets_compressed_B[2] =
      f.img.planes[0].layout.compression_layer_stride_B;

   init_cmd(&cb0, &f.dev, true);
   init_cmd(&cb1, &f.dev, true);
   hk_zclear_note_clear_aspect_ex(&cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &clear_ds, false, true, false,
                                  f.dev.image_va_alias_gen, true);
   info = make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   hk_zclear_begin_rendering(&cb1, &info);
   attach_vdm_pass(&cb1, &p1, &f, 0);
   cb1.zclear.pass_depth--;
   hk_zclear_resolve(&f.dev, sub2, 2, true);
   assert(hk_zclear_stream_starts_depth(&p1));

   struct hk_image_view mip1_view = f.views[0];
   mip1_view.vk.base_mip_level = 1;
   init_cmd(&cb1, &f.dev, true);
   VkRenderingInfo mip1_info =
      make_depth_rendering_info(&z_att, &mip1_view, 2048, 2048);
   hk_zclear_begin_rendering(&cb1, &mip1_info);
   assert(cb1.zclear.pending.depth.use == HK_ZCLEAR_USE_NONE);
   cb1.zclear.pass_depth--;
}

static void
test_general_sync_chains_and_inpass_barrier(void)
{
   const VkImageUsageFlags non_storage_usage =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkImageUsageFlags storage_usage =
      non_storage_usage | VK_IMAGE_USAGE_STORAGE_BIT;
   const VkClearDepthStencilValue clear_ds = {.depth = 0.75f, .stencil = 0};

   struct test_fixture f;
   struct hk_cmd_buffer cb0, cb1, cb2;
   struct hk_cs p1;
   VkRenderingAttachmentInfo z_att;

   /* 1. Non-storage GENERAL depth image hides storage writes across compute
    *    shaders; aliased image rejects it. */
   for (unsigned aliased = 0; aliased < 2; ++aliased) {
      init_fixture(&f);
      f.dev.image_va_alias_gen = 17;
      f.img.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
      f.img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      f.img.vk.usage = non_storage_usage;
      f.img.planes[0].layout.tiling = AIL_TILING_TWIDDLED;
      f.img.planes[0].layout.level_offsets_B[0] = 0;
      f.img.planes[0].layout.level_offsets_B[1] =
         f.img.planes[0].layout.layer_stride_B;
      f.img.va_bind_tracked = true;
      f.img.has_va_alias = aliased;
      hk_device_memory_note_binding(&f.mem, 0, f.img.planes[0].layout.size_B,
                                    false);

      init_cmd(&cb0, &f.dev, true);
      init_cmd(&cb1, &f.dev, true);
      const bool layout_hidden =
         hk_cclear_image_is_non_aliased(&f.img)
            ? hk_clear_usage_layout_hides_storage(non_storage_usage,
                                                  VK_IMAGE_LAYOUT_GENERAL)
            : hk_clear_layout_hides_storage(VK_IMAGE_LAYOUT_GENERAL);
      hk_zclear_note_clear_aspect_sync(&cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT,
                                       0, 1, &clear_ds, false, layout_hidden, 0,
                                       false, 0, false);
      hk_zclear_write_shader(&cb1);
      VkRenderingInfo info =
         make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
      z_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      hk_zclear_begin_rendering(&cb1, &info);
      attach_vdm_pass(&cb1, &p1, &f, 0);
      cb1.zclear.pass_depth--;

      struct vk_command_buffer *sub2[2] = {&cb0.vk, &cb1.vk};
      hk_zclear_resolve(&f.dev, sub2, 2, true);
      if (!aliased) {
         assert(p1.zclear.depth.start_from_value &&
                p1.zclear.depth.hidden_intact);
         assert(hk_zclear_stream_starts_depth(&p1));
      } else {
         assert(!p1.zclear.depth.start_from_value);
      }
   }

   /* 2. Storage-capable GENERAL depth image:
    *    positive without DS->SHADERS barrier, negative on direct and 2-hop
    *    transitive DS->TRANSFER->COMPUTE chains. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      init_fixture(&f);
      f.dev.image_va_alias_gen = 19;
      f.img.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
      f.img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      f.img.vk.usage = storage_usage;
      f.img.planes[0].layout.tiling = AIL_TILING_TWIDDLED;
      f.img.planes[0].layout.level_offsets_B[0] = 0;
      f.img.planes[0].layout.level_offsets_B[1] =
         f.img.planes[0].layout.layer_stride_B;
      f.img.va_bind_tracked = true;
      f.img.has_va_alias = 0;
      hk_device_memory_note_binding(&f.mem, 0, f.img.planes[0].layout.size_B,
                                    false);

      init_cmd(&cb0, &f.dev, true);
      init_cmd(&cb1, &f.dev, true);
      init_cmd(&cb2, &f.dev, true);
      hk_zclear_note_clear_aspect_sync(
         &cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, &clear_ds, false, false,
         HK_CSYNC_EARLY_Z | HK_CSYNC_LATE_Z, false, 0, false);

      if (mode == 1) {
         const VkMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb1, &dep);
      } else if (mode == 2) {
         const VkMemoryBarrier2 b1 = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         };
         const VkDependencyInfo d1 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &b1,
         };
         hk_cclear_note_barrier(&cb1, &d1);

         const VkMemoryBarrier2 b2 = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         };
         const VkDependencyInfo d2 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &b2,
         };
         hk_cclear_note_barrier(&cb2, &d2);
      }

      hk_zclear_write_shader(&cb2);
      VkRenderingInfo info =
         make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
      z_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      hk_zclear_begin_rendering(&cb2, &info);
      attach_vdm_pass(&cb2, &p1, &f, 0);
      cb2.zclear.pass_depth--;

      struct vk_command_buffer *sub3[3] = {&cb0.vk, &cb1.vk, &cb2.vk};
      hk_zclear_resolve(&f.dev, sub3, 3, true);
      if (mode == 0) {
         assert(p1.zclear.depth.start_from_value &&
                p1.zclear.depth.hidden_intact);
      } else {
         assert(!p1.zclear.depth.start_from_value);
      }
   }

   /* 3. In-pass shader barrier disables sync_hidden on the open pass so
    *    m5_shader_writes_memory blocks starting from the clear value. */
   init_fixture(&f);
   f.dev.image_va_alias_gen = 21;
   f.img.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   f.img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   f.img.vk.usage = storage_usage;
   f.img.planes[0].layout.tiling = AIL_TILING_TWIDDLED;
   f.img.planes[0].layout.level_offsets_B[0] = 0;
   f.img.planes[0].layout.level_offsets_B[1] =
      f.img.planes[0].layout.layer_stride_B;
   f.img.va_bind_tracked = true;
   f.img.has_va_alias = 0;
   hk_device_memory_note_binding(&f.mem, 0, f.img.planes[0].layout.size_B,
                                 false);

   init_cmd(&cb0, &f.dev, true);
   hk_zclear_note_clear_aspect_sync(&cb0, &f.img, VK_IMAGE_ASPECT_DEPTH_BIT, 0,
                                    1, &clear_ds, false, false,
                                    HK_CSYNC_EARLY_Z | HK_CSYNC_LATE_Z, false,
                                    0, false);
   VkRenderingInfo info =
      make_depth_rendering_info(&z_att, &f.views[0], 4096, 4096);
   z_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   hk_zclear_begin_rendering(&cb0, &info);
   attach_vdm_pass(&cb0, &p1, &f, 0);
   cb0.sync.in_pass = true;
   cb0.current_cs.gfx = &p1;
   {
      const VkMemoryBarrier2 bar = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &bar,
      };
      hk_cclear_note_barrier(&cb0, &dep);
   }
   cb0.sync.in_pass = false;
   cb0.current_cs.gfx = NULL;
   cb0.zclear.pass_depth--;

   struct vk_command_buffer *sub1[1] = {&cb0.vk};
   hk_zclear_resolve(&f.dev, sub1, 1, true);
   assert(p1.zclear.depth.start_from_value && !p1.zclear.depth.hidden_intact);
   p1.m5_shader_writes_memory = true;
   assert(!hk_zclear_stream_starts_depth(&p1));
}

int
main(void)
{
   test_cross_cb_cascades_and_shader_reach();
   test_other_address_and_shared_memory_rejected();
   test_second_pass_and_transfer_invalidation();
   test_pre_gfx_and_stream_starts_guards();
   test_set_guards_events_duplicates_and_sparse();
   test_non_qualifying_render_passes_rejected();
   test_split_depth_stencil_and_uncompressed();
   test_cross_cb_layout_hidden_and_guards();
   test_general_sync_chains_and_inpass_barrier();
   printf("test-hk-zclear: PASS\n");
   return 0;
}
