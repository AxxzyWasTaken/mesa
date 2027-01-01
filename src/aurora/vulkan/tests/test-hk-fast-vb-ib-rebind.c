/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for native AGX3 fast index-buffer and vertex-buffer rebinds
 * inside hk_agx3_try_fast_direct_draw_indexed() and
 * hk_agx3_push_bypass_ioto_prepare():
 *   1. Index-buffer rebinds (UINT16/UINT32 valid, OOB, misaligned, null/zero-
 *      page, >= 48-bit VA, index-type switch, pending transfer, non-native M5).
 *   2. Shared-cluster initial loader promotion to an independent bypass loader.
 *   3. Vertex-buffer rebinds (base+clamp, base-only, non-PoT stride, zero
 *      stride, short-buffer zero-page clamping) matching
 *      hk_agx3_try_push_only_vs_program() byte-for-byte.
 *   4. Simultaneous VB + IB + push-constant rebind in one draw.
 *   5. Vertex-pulling VS (attribs_read == 0) zero-upload no-op.
 *   6. Declines (FS / general-root VS HK_ROOT_READS_VERTEX_INPUT, legacy
 *      unaligned VB transition) and atomic rollback on main-uploader exhaustion.
 *   7. vkCmdDrawMulti[Indexed]EXT emits the stream of one vkCmdDraw[Indexed]
 *      per element.
 *   8. Cached draws count in the stream's primitive bound until it is above
 *      HK_G17P_NO_OVERFLOW_PRIMITIVES.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_helpers.h"
#include "aurora/lib/agx_vdm_hal200_direct_draw_core.h"
#include "aurora/lib/agx_vdm_index_list_core.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_ioto_patch.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_cmd_queue.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct vk_pipeline_layout pl;
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *vdm_buf;
   struct hk_cs cs;
   struct hk_api_shader *vs_api;
   struct hk_linked_shader linked_vs;
};

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->vdm_buf = calloc(1, 16384);
   CHECK(f->ioto_map && f->main_map && f->vdm_buf);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = shader_base;
   f->dev.dev.params.num_clusters_total = 1;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   vk_object_base_init(&f->dev.vk, &f->pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);

   f->arena_va = (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = ioto_cap, .refcnt = 1};
   f->shader_va = (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = ioto_cap,
   };
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = main_cap;
   f->cmd.uploader.main.offset = 0;

   f->cs.type = HK_CS_VDM;
   f->cs.start = f->vdm_buf;
   f->cs.current = f->vdm_buf;
   f->cs.end = f->vdm_buf + 16384;
   f->cs.chunk.cpu = f->vdm_buf;
   f->cs.chunk.gpu = 0x900000;
   f->cs.g17p_bind_tail.valid = true;
   f->cs.g17p_bind_tail.state_compact = 0x12340;
   f->cs.m5_ppp_emitted_valid = true;
   f->cs.g17p_primitive_bound = 16;
   f->cs.restart_index_set = true;
   f->cs.restart_index = 0xffffu;
   f->cmd.current_cs.gfx = &f->cs;

   f->vs_api = calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   CHECK(f->vs_api != NULL);
   f->vs_api->vk.stage = MESA_SHADER_VERTEX;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   hw_vs->compiled = true;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->info.set_count = 0;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->info.vs.attribs_read = BITFIELD_BIT(0) | BITFIELD_BIT(1);
   BITSET_SET_RANGE(hw_vs->info.vs.attrib_components_read, 0, 7);
   hw_vs->info.vs.use_prolog = true;
   /* ATTRIB_BASE (16B) + ATTRIB_CLAMP (8B) are synthesized from
    * attrib_components_read alongside this 20B push span — all inside
    * gfx->root on Draw 0 so launch->loader has plan.shared == true, exercising
    * automatic promotion to an independent bypass loader. */
   hw_vs->b.info.agx3_uniform_dma_count = 1;
   hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 28,
      .halfs = 10, /* 20 bytes (> 16B inline-imm cap) */
   };
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   f->linked_vs.b.bo = &f->shader_bo;
   f->linked_vs.b.entry_offset = 0x80;
   f->linked_vs.b.size = 256;
   f->linked_vs.b.nr_gprs = 16;
   f->linked_vs.b.g17p_compiler_d_valid = true;
   f->linked_vs.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   f->cmd.used_gfx = true;
   gfx->root = UINT64_C(0x800000);
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   gfx->shaders[MESA_SHADER_VERTEX] = f->vs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &f->linked_vs;

   /* Binding 0: stride 32 (PoT), attrs 0 (off 0, R32G32B32A32) & 1 (off 16). */
   struct vk_vertex_input_state *vi = f->cmd.vk.dynamic_graphics_state.vi;
   vi->bindings_valid = BITFIELD_BIT(0);
   vi->attributes_valid = BITFIELD_BIT(0) | BITFIELD_BIT(1);
   vi->attributes[0] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0};
   vi->attributes[1] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 16};
   f->cmd.vk.dynamic_graphics_state.vi_binding_strides[0] = 32;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_gfx_free_caches(&f->cmd.state.gfx);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_vs);
   util_dynarray_fini(&f->cmd.large_bos);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->vs_api);
   free(f->vdm_buf);
   free(f->main_map);
   free(f->ioto_map);
}

static void
arm_fast_for_test(struct test_fixture *f, enum agx_index_size index_size,
                  struct hk_addr_range ib, bool native_agx3)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   gfx->index.buffer = ib;
   gfx->index.size = index_size;
   f->cs.restart_index_set = true;
   f->cs.restart_index = agx_primitive_restart_index(index_size);

   fast->cs = &f->cs;
   fast->cs_chunk_gpu = f->cs.chunk.gpu;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = gfx->descriptors.non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = gfx->root;
   fast->sync_epoch = cmd->sync.epoch;
   fast->bind_tail_compact = f->cs.g17p_bind_tail.state_compact;
   const enum agx_chip chip = f->dev.dev.chip;
   const bool is_hal300 =
      !native_agx3 && agx_chip_hal300_path(chip) &&
      agx_vdm_index_list_direct_is_hal300_inline(
         agx_vdm_index_list_record_chip(chip));
   fast->draw_header_word =
      (is_hal300 ? UINT32_C(0x69f00000) : UINT32_C(0x61f00000)) |
      ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8) |
      ((uint32_t)index_size << 17);
   fast->index_buffer = ib;
   fast->index_size = index_size;
   fast->restart_index = f->cs.restart_index;
   fast->restart_enable = false;
   fast->emit_restart_record = false;
   fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
   fast->indexed = true;
   fast->is_native_agx3 = native_agx3;
   fast->is_hal300 = is_hal300;
   fast->vdm_raw_template = 0x10;
   fast->vb_attribs_read = hw_vs->info.vs.attribs_read;
   fast->vb_needs_unaligned_check = false;
   fast->vb_unaligned_slots = 0;

   unsigned n = 0;
   u_foreach_bit(a, fast->vb_attribs_read) {
      struct hk_agx3_vb_slot slot = {0};
      if (dyn->vi->attributes_valid & BITFIELD_BIT(a)) {
         const struct vk_vertex_attribute_state attr = dyn->vi->attributes[a];
         const enum pipe_format fmt = vk_format_to_pipe_format(attr.format);
         const uint16_t stride = dyn->vi_binding_strides[attr.binding];
         slot.offset = attr.offset;
         slot.subtracted_B = attr.offset + util_format_get_blocksize(fmt);
         slot.stride = stride;
         slot.binding = (uint8_t)attr.binding;
         slot.stride_shift = util_is_power_of_two_nonzero(stride)
                                ? (int8_t)util_logbase2(stride)
                                : -1;
         slot.valid = true;
      }
      fast->vb_slots[n++] = slot;
   }
   fast->vb_slot_count = (uint8_t)n;
   fast->valid = true;
}

static void
test_ib_rebinds(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   struct hk_addr_range ib0 = {.addr = UINT64_C(0x10000000), .range = 1024};
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib0, true);

   /* 1. Valid UINT16 IB rebind encodes new IB VA + dword bound directly. */
   struct hk_addr_range ib1 = {.addr = UINT64_C(0x20000002), .range = 64};
   gfx->index.buffer = ib1;
   uint8_t *before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 2, 7, 0));
   CHECK((uint8_t *)f.cs.current - before == 28);
   CHECK(fast->index_buffer.addr == ib1.addr &&
         fast->index_buffer.range == ib1.range);
   uint32_t w[7];
   memcpy(w, before, sizeof(w));
   const uint64_t expected_ib = ib1.addr + 2u * 2u;
   const uint64_t rem_B = ib1.range - 4u;
   const uint64_t expected_dwords = (rem_B + (expected_ib & 3) + 3) >> 2;
   CHECK(w[0] == (fast->draw_header_word | (uint32_t)((expected_ib >> 32) & 0xff)));
   CHECK(w[1] == (uint32_t)expected_ib);
   CHECK(w[2] == 6u && w[3] == 1u && w[4] == 7u);
   CHECK(w[5] == (uint32_t)(expected_dwords - 1));
   CHECK(w[6] == (uint32_t)((expected_ib >> 40) & 0xff));

   /* 2. OOB draw on new IB declines cleanly without advancing VDM cursor. */
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 40, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   /* 3. Misaligned UINT16 IB (odd address) declines. */
   gfx->index.buffer = (struct hk_addr_range){.addr = UINT64_C(0x20000001), .range = 64};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   /* 4. Zero / AGX_ZERO_PAGE_ADDRESS / >= 48-bit VA / wrapping range decline. */
   gfx->index.buffer = (struct hk_addr_range){.addr = 0, .range = 64};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->index.buffer =
      (struct hk_addr_range){.addr = AGX_ZERO_PAGE_ADDRESS, .range = 64};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->index.buffer =
      (struct hk_addr_range){.addr = (UINT64_C(1) << 48), .range = 64};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->index.buffer =
      (struct hk_addr_range){.addr = (UINT64_C(1) << 48) - 16, .range = 32};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   /* 5. Index type switch (U16 -> U32): misaligned 2B IB still declines,
    *    aligned 4B IB with restart disabled stays on fast path (emits 8B
    *    restart State Update + 28B draw), subsequent U32 draw omits restart
    *    record, and restart-enabled size switch declines. */
   gfx->index.buffer = ib1; /* 0x20000002: misaligned for U32 */
   gfx->index.size = AGX_INDEX_SIZE_U32;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   struct hk_addr_range ib32 = {.addr = UINT64_C(0x28000000), .range = 256};
   gfx->index.buffer = ib32;
   gfx->index.size = AGX_INDEX_SIZE_U32;
   vk_cmd_set_index_buffer_type(&cmd->vk, VK_INDEX_TYPE_UINT32);
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 2, 3, 0));
   CHECK((uint8_t *)f.cs.current - before == 36);
   CHECK(fast->index_size == AGX_INDEX_SIZE_U32);
   CHECK(fast->restart_index == UINT32_MAX);
   CHECK(f.cs.restart_index_set && f.cs.restart_index == UINT32_MAX);
   CHECK(!vk_dynamic_graphics_state_any_dirty(&cmd->vk.dynamic_graphics_state));
   uint32_t w9[9];
   memcpy(w9, before, sizeof(w9));
   CHECK(w9[0] == UINT32_C(0x40000001) && w9[1] == UINT32_MAX);
   CHECK(w9[2] == (fast->draw_header_word | (uint32_t)(((ib32.addr + 8u) >> 32) & 0xff)));
   CHECK(w9[3] == (uint32_t)(ib32.addr + 8u));
   CHECK(w9[4] == 6u && w9[5] == 1u && w9[6] == 3u);

   /* Subsequent U32 draw needs no restart State Update (28B). */
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 4, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == 28);

   /* Size switch back to U16 with primitive restart enabled declines cleanly. */
   cmd->vk.dynamic_graphics_state.ia.primitive_restart_enable = true;
   gfx->index.buffer = ib0;
   gfx->index.size = AGX_INDEX_SIZE_U16;
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);
   cmd->vk.dynamic_graphics_state.ia.primitive_restart_enable = false;

   /* Size switch back to U16 with restart disabled stays on fast path (36B). */
   vk_cmd_set_index_buffer_type(&cmd->vk, VK_INDEX_TYPE_UINT16);
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == 36);
   CHECK(fast->index_size == AGX_INDEX_SIZE_U16);
   CHECK(f.cs.restart_index == UINT16_MAX);

   /* 6. Valid UINT32 IB rebind (4-byte aligned succeeds, 2-byte aligned declines). */
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U32,
                     (struct hk_addr_range){.addr = UINT64_C(0x30000000), .range = 256},
                     true);
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x30000002), .range = 256};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x30000100), .range = 256};
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 4, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == 28);
   memcpy(w, before, sizeof(w));
   CHECK(w[1] == (uint32_t)(UINT64_C(0x30000100) + 16u));

   /* 7. Pending transfer declines IB rebind. */
   cmd->sync.xfer_write_count = 1;
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x30000200), .range = 256};
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);
   cmd->sync.xfer_write_count = 0;

   /* 8. M5 (G17S) IB rebind + U16->U32 index-type switch stay on fast path
    *    and match agx_vdm_draw() byte-for-byte; misaligned/restart-on decline. */
   f.pdev.dev.chip = AGX_CHIP_G17S;
   f.dev.dev.chip = AGX_CHIP_G17S;
   f.cs.m5_ppp_emitted_valid = true;
   struct hk_addr_range m5_ib = {.addr = UINT64_C(0x40000000), .range = 256};
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, m5_ib, false);

   struct hk_addr_range m5_ib2 = {.addr = UINT64_C(0x40000100), .range = 256};
   gfx->index.buffer = m5_ib2;
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 2, 4, 5, 0));
   uint32_t m5_ref[12] = {0};
   struct agx_draw m5_exp_draw = agx_draw_indexed(
      6, 2, 4, 5, 0, m5_ib2.addr, m5_ib2.range, AGX_INDEX_SIZE_U16, false);
   uint32_t *m5_ref_end = agx_vdm_draw(
      m5_ref, agx_vdm_index_list_record_chip(AGX_CHIP_G17S), m5_exp_draw,
      AGX_PRIMITIVE_TRIANGLES, UINT16_MAX);
   const size_t m5_exp_bytes = (size_t)((uint8_t *)m5_ref_end - (uint8_t *)m5_ref);
   CHECK((size_t)((uint8_t *)f.cs.current - before) == m5_exp_bytes);
   CHECK(memcmp(before, m5_ref, m5_exp_bytes) == 0);
   CHECK(fast->index_buffer.addr == m5_ib2.addr &&
         fast->index_buffer.range == m5_ib2.range);

   /* M5 U16 -> U32 index-type switch via vk_cmd_set_index_buffer_type(). */
   struct hk_addr_range m5_ib32 = {.addr = UINT64_C(0x40000400), .range = 512};
   gfx->index.buffer = m5_ib32;
   gfx->index.size = AGX_INDEX_SIZE_U32;
   vk_cmd_set_index_buffer_type(&cmd->vk, VK_INDEX_TYPE_UINT32);
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 9, 1, 2, -3, 0));
   CHECK(fast->index_size == AGX_INDEX_SIZE_U32);
   CHECK(!vk_dynamic_graphics_state_any_dirty(&cmd->vk.dynamic_graphics_state));
   struct agx_draw m5_exp_draw32 = agx_draw_indexed(
      9, 1, 2, -3, 0, m5_ib32.addr, m5_ib32.range, AGX_INDEX_SIZE_U32, false);
   uint32_t *m5_ref32_end = agx_vdm_draw(
      m5_ref, agx_vdm_index_list_record_chip(AGX_CHIP_G17S), m5_exp_draw32,
      AGX_PRIMITIVE_TRIANGLES, UINT32_MAX);
   const size_t m5_exp32_bytes =
      (size_t)((uint8_t *)m5_ref32_end - (uint8_t *)m5_ref);
   CHECK((size_t)((uint8_t *)f.cs.current - before) == m5_exp32_bytes);
   CHECK(memcmp(before, m5_ref, m5_exp32_bytes) == 0);

   /* M5 misaligned U32 IB declines cleanly. */
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x40000402), .range = 512};
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   /* 9. Identical hk_CmdBindIndexBuffer2KHR rebind is a no-op (does not bump
    *    dyn->generation or dirty IA_PRIMITIVE_RESTART_INDEX). */
   struct hk_buffer dummy_ib = {0};
   vk_object_base_init(&f.dev.vk, &dummy_ib.vk.base, VK_OBJECT_TYPE_BUFFER);
   dummy_ib.vk.size = 512;
   dummy_ib.vk.device_address = UINT64_C(0x50000000);
   hk_CmdBindIndexBuffer2KHR(hk_cmd_buffer_to_handle(cmd),
                             hk_buffer_to_handle(&dummy_ib), 0, 512,
                             VK_INDEX_TYPE_UINT16);
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
   const uint32_t gen_before = cmd->vk.dynamic_graphics_state.generation;
   hk_CmdBindIndexBuffer2KHR(hk_cmd_buffer_to_handle(cmd),
                             hk_buffer_to_handle(&dummy_ib), 0, 512,
                             VK_INDEX_TYPE_UINT16);
   CHECK(cmd->vk.dynamic_graphics_state.generation == gen_before);
   CHECK(!vk_dynamic_graphics_state_any_dirty(&cmd->vk.dynamic_graphics_state));
   /* Custom restart index must still be invalidated on same-buffer rebind. */
   cmd->vk.dynamic_graphics_state.ia.primitive_restart_index = 0x1234u;
   hk_CmdBindIndexBuffer2KHR(hk_cmd_buffer_to_handle(cmd),
                             hk_buffer_to_handle(&dummy_ib), 0, 512,
                             VK_INDEX_TYPE_UINT16);
   CHECK(cmd->vk.dynamic_graphics_state.ia.primitive_restart_index == UINT16_MAX);
   vk_object_base_finish(&dummy_ib.vk.base);

   fixture_fini(&f);
   printf("PASS test_ib_rebinds\n");
}

static void
test_vb_rebinds_and_rollback(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

   /* Seed initial VB0 and upload initial VS Ioto program (shared root loader). */
   const struct hk_addr_range vb0 = {.addr = UINT64_C(0x60000000), .range = 1024};
   gfx->vb[0] = vb0;
   desc->root.draw.attrib_base[0] = vb0.addr + 0;
   desc->root.draw.attrib_base[1] = vb0.addr + 16;
   desc->root.draw.attrib_clamps[0] =
      agx_calculate_vbo_clamp(vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT,
                              vb0.range, 32, 0, &desc->root.draw.attrib_base[0]);
   desc->root.draw.attrib_clamps[1] =
      agx_calculate_vbo_clamp(vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT,
                              vb0.range, 32, 16, &desc->root.draw.attrib_base[1]);

   const uint64_t p0 = hk_upload_usc_words(cmd, hw_vs, &f.linked_vs);
   CHECK(p0 != 0 && cmd->vk.record_result == VK_SUCCESS);
   const struct hk_ioto_gfx_loader *const initial_loader = gfx->g17p_ioto[0].loader;
   CHECK(initial_loader != NULL);

   /* Prepare bypass template: initial_loader already partitions attrib_base,
    * attrib_clamps, and push into separate lockstep base_groups from root, so
    * bypass preparation reuses initial_loader directly with zero promotion. */
   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
   CHECK(!fast->push_inline_imm);
   CHECK(fast->arm_loader == initial_loader);
   CHECK(fast->loader != NULL && fast->loader == initial_loader);
   CHECK(fast->vb_has_base_source && fast->vb_has_clamp_source);
   CHECK(fast->vb_base_bypass_ready && fast->vb_clamp_bypass_ready &&
         fast->push_bypass_ready);
   CHECK(fast->vb_base_size_B == 16 && fast->vb_clamp_size_B == 8);
   CHECK(fast->vb_base_reloc_count >= 1 && fast->vb_clamp_reloc_count >= 1);

   const struct hk_addr_range ib0 = {.addr = UINT64_C(0x10000000), .range = 1024};
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib0, true);

   /* 1. VB rebind (base + clamp change) matches hk_agx3_try_push_only_vs_program()
    * byte-for-byte. */
   const struct hk_addr_range vb1 = {.addr = UINT64_C(0x60010000), .range = 512};
   uint64_t exp_base1[2];
   uint32_t exp_clamp1[2];
   exp_clamp1[0] = agx_calculate_vbo_clamp(
      vb1.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb1.range, 32, 0, &exp_base1[0]);
   exp_clamp1[1] = agx_calculate_vbo_clamp(
      vb1.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb1.range, 32, 16, &exp_base1[1]);

   /* Reference Ioto bytes at the same uploader/arena offsets. */
   const uint32_t saved_main_off = cmd->uploader.main.offset;
   const uint32_t saved_ioto_cur = cmd->ioto.cursor;
   struct hk_descriptor_state saved_desc = *desc;
   struct hk_graphics_ioto_cache_entry saved_ioto = gfx->g17p_ioto[0];
   memcpy(desc->root.draw.attrib_base, exp_base1, sizeof(exp_base1));
   memcpy(desc->root.draw.attrib_clamps, exp_clamp1, sizeof(exp_clamp1));
   hk_root_mark_vb_dirty(desc, true, true);
   const uint64_t p_ref = hk_agx3_try_push_only_vs_program(cmd, hw_vs, &f.linked_vs);
   CHECK(p_ref != 0);
   uint8_t ref_ioto[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
   memcpy(ref_ioto, f.ioto_map + (p_ref - f.arena_va.addr), fast->ioto_length);

   /* Rewind and run the fast path via hk_cmd_bind_vertex_buffer + draw. */
   cmd->uploader.main.offset = saved_main_off;
   cmd->ioto.cursor = saved_ioto_cur;
   *desc = saved_desc;
   gfx->g17p_ioto[0] = saved_ioto;

   hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
   CHECK((gfx->dirty & HK_DIRTY_VB) != 0);
   uint8_t *vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   /* Emitted 28B VDM State Update + 28B HAL200 indexed draw. */
   CHECK((uint8_t *)f.cs.current - vdm_before == AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
   CHECK(gfx->root_vertex_buffer_generation == gfx->vertex_buffer_generation);
   CHECK(fast->vertex_buffer_generation == gfx->vertex_buffer_generation);
   CHECK(gfx->g17p_ioto[0].loader == fast->loader);
   CHECK(fast->arm_loader == fast->loader);
   CHECK(desc->root_change.dirty_mask ==
         (HK_ROOT_DIRTY_VB_BASE | HK_ROOT_DIRTY_VB_CLAMP));
   CHECK(desc->root_change.bypass_launched);
   CHECK(memcmp(desc->root.draw.attrib_base, exp_base1, sizeof(exp_base1)) == 0);
   CHECK(memcmp(desc->root.draw.attrib_clamps, exp_clamp1, sizeof(exp_clamp1)) == 0);
   const uint64_t p_fast = gfx->g17p_ioto[0].loader_program;
   CHECK(p_fast == p_ref);
   CHECK(memcmp(f.ioto_map + (p_fast - f.arena_va.addr), ref_ioto,
                fast->ioto_length) == 0);
   const uint64_t clamp1_va = gfx->g17p_ioto[0].loader_ranges[fast->vb_clamp_range].address;
   CHECK(clamp1_va != 0);

   /* 2. Base-only VB rebind (same range -> clamp unchanged!) skips vb_clamp upload
    * and preserves clamp1_va in cached->loader_ranges[]. */
   const struct hk_addr_range vb2 = {.addr = UINT64_C(0x60020000), .range = 512};
   const uint32_t off_before_base_only = cmd->uploader.main.offset;
   hk_cmd_bind_vertex_buffer(cmd, 0, vb2);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->uploader.main.offset - align(off_before_base_only, 8) == 16);
   CHECK(gfx->g17p_ioto[0].loader_ranges[fast->vb_clamp_range].address == clamp1_va);
   CHECK(desc->root.draw.attrib_base[0] == vb2.addr);
   CHECK(desc->root.draw.attrib_base[1] == vb2.addr + 16);
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);

   /* 3. Simultaneous VB + IB + Push Constant update in a single draw. */
   const struct hk_addr_range vb3 = {.addr = UINT64_C(0x60030000), .range = 256};
   const struct hk_addr_range ib2 = {.addr = UINT64_C(0x10002000), .range = 128};
   const uint32_t push_vals[5] = {0x11u, 0x22u, 0x33u, 0x44u, 0x55u};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb3);
   gfx->index.buffer = ib2;
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push_vals),
                       push_vals);
   const uint32_t off_before_combo = cmd->uploader.main.offset;
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 1, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before == AGX_VDM_STATE_UPDATE_LENGTH + 28);
   /* Single contiguous bump: 16B vb_base + 8B vb_clamp + 20B push = 44B. */
   CHECK(cmd->uploader.main.offset - align(off_before_combo, 8) == 44);
   CHECK(fast->index_buffer.addr == ib2.addr);
   CHECK(desc->root.draw.attrib_base[0] == vb3.addr);
   CHECK(desc->root_change.bypass_launched);
   uint32_t draw_w[7];
   memcpy(draw_w, vdm_before + AGX_VDM_STATE_UPDATE_LENGTH, sizeof(draw_w));
   CHECK(draw_w[1] == (uint32_t)(ib2.addr + 2u));

   /* 4. Non-PoT stride (12), zero stride (UINT32_MAX), and short buffer
    * (size_B < offset + blocksize -> AGX_ZERO_PAGE_ADDRESS, clamp 0). */
   fast->vb_slots[0].stride = 12;
   fast->vb_slots[0].stride_shift = -1;
   fast->vb_slots[1].stride = 0;
   fast->vb_slots[1].stride_shift = -1;
   const struct hk_addr_range vb_npot = {.addr = UINT64_C(0x60040000), .range = 100};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb_npot);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   uint64_t npot_base0, npot_base1;
   uint32_t npot_clamp0 = agx_calculate_vbo_clamp(
      vb_npot.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb_npot.range, 12, 0, &npot_base0);
   uint32_t npot_clamp1 = agx_calculate_vbo_clamp(
      vb_npot.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb_npot.range, 0, 16, &npot_base1);
   CHECK(desc->root.draw.attrib_base[0] == npot_base0 &&
         desc->root.draw.attrib_clamps[0] == npot_clamp0);
   CHECK(desc->root.draw.attrib_base[1] == npot_base1 &&
         desc->root.draw.attrib_clamps[1] == UINT32_MAX &&
         npot_clamp1 == UINT32_MAX);

   const struct hk_addr_range vb_short = {.addr = UINT64_C(0x60050000), .range = 20};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb_short);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   /* attr0 needs 16B -> valid; attr1 needs 16+16=32B > 20 -> zero page + clamp 0. */
   CHECK(desc->root.draw.attrib_base[0] == vb_short.addr);
   CHECK(desc->root.draw.attrib_base[1] == AGX_ZERO_PAGE_ADDRESS &&
         desc->root.draw.attrib_clamps[1] == 0);

   /* 5. FS reading HK_ROOT_READS_VERTEX_INPUT declines atomically. */
   const struct hk_addr_range vb4 = {.addr = UINT64_C(0x60060000), .range = 512};
   const uint64_t prev_base0 = desc->root.draw.attrib_base[0];
   const uint32_t prev_clamp0 = desc->root.draw.attrib_clamps[0];
   const uint8_t prev_dm = desc->root_change.dirty_mask;
   fast->fs_root_reads = HK_ROOT_READS_VERTEX_INPUT;
   hk_cmd_bind_vertex_buffer(cmd, 0, vb4);
   vdm_before = f.cs.current;
   const uint32_t ioto_before = cmd->ioto.cursor;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before && cmd->ioto.cursor == ioto_before);
   CHECK(desc->root.draw.attrib_base[0] == prev_base0 &&
         desc->root.draw.attrib_clamps[0] == prev_clamp0 &&
         desc->root_change.dirty_mask == prev_dm &&
         (gfx->dirty & HK_DIRTY_VB) != 0);
   fast->fs_root_reads = 0;

   /* 6. General-root VS reading HK_ROOT_READS_VERTEX_INPUT declines atomically. */
   fast->vs_has_general_root = true;
   fast->vs_root_reads = HK_ROOT_READS_VERTEX_INPUT;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before && cmd->ioto.cursor == ioto_before);
   fast->vs_has_general_root = false;
   fast->vs_root_reads = 0;

   /* 7. Legacy unaligned VB transition declines atomically. */
   fast->vb_needs_unaligned_check = true;
   fast->vb_unaligned_slots = 0;
   hk_cmd_bind_vertex_buffer(
      cmd, 0, (struct hk_addr_range){.addr = UINT64_C(0x60060001), .range = 512});
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before && cmd->ioto.cursor == ioto_before);
   fast->vb_needs_unaligned_check = false;

   /* 8. Exhausted uploader.main rolls back atomically without mutating root or
    * clearing HK_DIRTY_VB. */
   hk_cmd_bind_vertex_buffer(cmd, 0, vb4);
   const uint32_t orig_main_off = cmd->uploader.main.offset;
   cmd->uploader.main.offset = cmd->uploader.main.capacity;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before && cmd->ioto.cursor == ioto_before);
   CHECK(desc->root.draw.attrib_base[0] == prev_base0 &&
         desc->root.draw.attrib_clamps[0] == prev_clamp0 &&
         (gfx->dirty & HK_DIRTY_VB) != 0);
   cmd->uploader.main.offset = orig_main_off;

   /* 9. Vertex-pulling VS (vb_attribs_read == 0) clears HK_DIRTY_VB with zero
    * upload, zero Ioto, and zero VDM state update. */
   fast->vb_attribs_read = 0;
   fast->vb_slot_count = 0;
   const uint32_t main_before_vp = cmd->uploader.main.offset;
   const uint32_t ioto_before_vp = cmd->ioto.cursor;
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before == 28);
   CHECK(cmd->uploader.main.offset == main_before_vp);
   CHECK(cmd->ioto.cursor == ioto_before_vp);
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
   CHECK(fast->vertex_buffer_generation == gfx->vertex_buffer_generation);

   fixture_fini(&f);
   printf("PASS test_vb_rebinds_and_rollback\n");
}

static void
test_multi_draw(enum agx_chip chip, bool indexed, bool shared_offset,
                bool restart_record)
{
   /* VkMultiDrawInfoEXT is a prefix of VkMultiDrawIndexedInfoEXT. The padding
    * makes the stride differ from either; one element is empty. */
   static const struct {
      VkMultiDrawIndexedInfoEXT info;
      uint32_t pad;
   } el[] = {
      {{0, 9, 0}, ~0u},  {{6, 0, 9}, ~0u},     {{3, 6, -4}, ~0u},
      {{0, 3, 0}, ~0u},  {{12, 9, 1000}, ~0u}, {{509, 3, 7}, ~0u},
   };
   const int32_t offset = -11;
   const struct hk_addr_range ib = {.addr = UINT64_C(0x5110000002),
                                    .range = 1024};
   static struct test_fixture f[2];

   for (unsigned multi = 0; multi < 2; ++multi) {
      fixture_init(&f[multi]);
      f[multi].pdev.dev.chip = chip;
      f[multi].dev.dev.chip = chip;
      struct hk_cs *cs = &f[multi].cs;
      /* An empty stream could defer the draw to FS2CS. */
      cs->stats.cmds = 1;
      cs->g17p_primitive_bound = 0;
      arm_fast_for_test(&f[multi], AGX_INDEX_SIZE_U16, ib,
                        agx_chip_native_agx3(chip));

      struct hk_agx3_direct_draw_fast *fast =
         &f[multi].cmd.state.gfx.direct_draw_fast;
      fast->indexed = indexed;
      fast->emit_restart_record = restart_record;
      if (!indexed) {
         fast->draw_header_word =
            (fast->is_hal300
                ? UINT32_C(0x69c40000)
                : (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16)) |
            (AGX_PRIMITIVE_TRIANGLES << 8);
      }

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f[multi].cmd);
      if (multi && indexed) {
         hk_CmdDrawMultiIndexedEXT(cb, ARRAY_SIZE(el), &el[0].info, 2, 5,
                                   sizeof(el[0]),
                                   shared_offset ? &offset : NULL);
      } else if (multi) {
         hk_CmdDrawMultiEXT(cb, ARRAY_SIZE(el),
                            (const VkMultiDrawInfoEXT *)&el[0].info, 2, 5,
                            sizeof(el[0]));
      } else {
         for (unsigned i = 0; i < ARRAY_SIZE(el); ++i) {
            const VkMultiDrawIndexedInfoEXT d = el[i].info;
            if (indexed)
               hk_CmdDrawIndexed(cb, d.indexCount, 2, d.firstIndex,
                                 shared_offset ? offset : d.vertexOffset, 5);
            else
               hk_CmdDraw(cb, d.indexCount, 2, d.firstIndex, 5);
         }
      }

      CHECK(fast->valid && fast->arm_state == HK_AGX3_ARM_USED);
      CHECK(cs->stats.calls == ARRAY_SIZE(el) - 1);
      CHECK(cs->stats.cmds == ARRAY_SIZE(el));
   }

   const size_t size_B = (uint8_t *)f[0].cs.current - f[0].vdm_buf;
   CHECK(size_B > 0);
   CHECK((size_t)((uint8_t *)f[1].cs.current - f[1].vdm_buf) == size_B);
   CHECK(memcmp(f[0].vdm_buf, f[1].vdm_buf, size_B) == 0);
   CHECK(f[0].cs.g17p_primitive_bound == f[1].cs.g17p_primitive_bound);

   fixture_fini(&f[0]);
   fixture_fini(&f[1]);
}

/* A pass that starts with few primitives is not a small one when a cached draw
 * adds many. */
static void
test_primitive_bound(enum agx_chip chip, bool indexed)
{
   const uint32_t limit = HK_G17P_NO_OVERFLOW_PRIMITIVES;
   const struct {
      uint32_t before, count;
      bool small;
   } cases[] = {
      {0, 3, true},
      {4, 3000000, false},
      {10, 3000000, false},
      {10, limit - 10, true},
      {10, limit - 9, false},
      {limit, 1, false},
      {limit, 3000000, false},
   };
   const struct hk_addr_range ib = {.addr = UINT64_C(0x5110000000),
                                    .range = 16 * 1024 * 1024};

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct test_fixture f;
      fixture_init(&f);
      f.pdev.dev.chip = chip;
      f.dev.dev.chip = chip;
      /* One primitive per vertex. */
      f.cmd.vk.dynamic_graphics_state.ia.primitive_topology =
         VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      /* An empty stream could defer the draw to FS2CS. */
      f.cs.stats.cmds = 1;
      f.cs.g17p_primitive_bound = cases[i].before;
      arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib, agx_chip_native_agx3(chip));

      struct hk_agx3_direct_draw_fast *fast =
         &f.cmd.state.gfx.direct_draw_fast;
      fast->indexed = indexed;
      if (!indexed) {
         fast->draw_header_word =
            (fast->is_hal300
                ? UINT32_C(0x69c40000)
                : (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16)) |
            (AGX_PRIMITIVE_TRIANGLES << 8);
      }

      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      if (indexed)
         hk_CmdDrawIndexed(cb, cases[i].count, 1, 0, 0, 0);
      else
         hk_CmdDraw(cb, cases[i].count, 1, 0, 0);

      /* The cached path recorded it. */
      CHECK(fast->valid && fast->arm_state == HK_AGX3_ARM_USED);
      CHECK(f.cs.stats.calls == 1);
      CHECK(f.cs.g17p_primitive_bound ==
            (uint64_t)cases[i].before + cases[i].count);
      CHECK((f.cs.g17p_primitive_bound <= HK_G17P_NO_OVERFLOW_PRIMITIVES) ==
            cases[i].small);

      fixture_fini(&f);
   }
}

static void
test_fast_draw_def_buf_range_cache(void)
{
   /* Helper: attach a preceding CDM stream + deferred placed-buffer barrier
    * covering [barrier_lo, barrier_lo + barrier_sz) onto the fixture. */
   struct hk_buffer vb_buf = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_BUFFER},
         .device_address = UINT64_C(0x60000000),
         .size = 0x10000,
      },
   };
   struct hk_buffer ib_buf = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_BUFFER},
         .device_address = UINT64_C(0x10000000),
         .size = 0x10000,
      },
   };

   /* 1. Unchanged non-overlapping VB/IB on the fast direct draw path:
    * Draw 1 scans once and caches; Draw 2..N stay O(1) and skip re-entry;
    * rebinding VB to same buffer at larger size or different offset re-checks
    * and stalls TA. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

      struct hk_cs c0;
      memset(&c0, 0, sizeof(c0));
      c0.type = HK_CS_CDM;
      cmd->current_cs.gfx = NULL;
      cmd->current_cs.cs = &c0;
      list_addtail(&c0.node, &cmd->control_streams);
      hk_sync_stream_created(cmd, &c0, &cmd->current_cs.cs, true);
      cmd->current_cs.cs = NULL;

      const VkBufferMemoryBarrier2 bmb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                          VK_ACCESS_2_INDEX_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = hk_buffer_to_handle(&vb_buf),
         .offset = 0x1000,
         .size = 0x2000,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bmb,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);
      CHECK(cmd->sync.def_buf_barrier_count == 1 &&
            cmd->sync.def_buf_barrier_vb_mask == BITFIELD_BIT(0));

      list_addtail(&f.cs.node, &cmd->control_streams);
      cmd->current_cs.gfx = &f.cs;
      hk_sync_stream_created(cmd, &f.cs, &cmd->current_cs.gfx, false);

      /* Bind disjoint VB0 [0x60000000, +0x400) and IB0 [0x10000000, +0x400). */
      const struct hk_addr_range vb0 = {vb_buf.vk.device_address, 0x400};
      const struct hk_addr_range ib0 = {ib_buf.vk.device_address, 0x400};
      hk_cmd_bind_vertex_buffer(cmd, 0, vb0);
      gfx->descriptors.root.draw.attrib_base[0] = vb0.addr;
      gfx->descriptors.root.draw.attrib_base[1] = vb0.addr + 16;
      CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
      memset(fast, 0, sizeof(*fast));
      CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
      fast->hw_vs = hw_vs;
      arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib0, true);
      fast->hw_vs = hw_vs;
      gfx->dirty &= ~HK_DIRTY_VB;
      gfx->root_vertex_buffer_generation = gfx->vertex_buffer_generation;

      /* Draw 1 checks VB+IB, finds no overlap, and caches checked state. */
      CHECK(hk_sync_vtx_vb_ranges_need_check(cmd, &f.cs, true));
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.sync.dep_ta[HK_SYNC_CDM].cut == NULL);
      CHECK(f.cs.sync.vtx_vb_checked && f.cs.sync.vtx_ib_checked);
      CHECK(!hk_sync_vtx_vb_ranges_need_check(cmd, &f.cs, true));

      /* Draw 2 with unchanged bindings must NOT re-enter the range scan.
       * Probe by shifting the deferred range without bumping gen. */
      const uint64_t orig_lo = cmd->sync.def_buf_barriers[0].lo;
      const uint64_t orig_hi = cmd->sync.def_buf_barriers[0].hi;
      cmd->sync.def_buf_barriers[0].lo = vb0.addr;
      cmd->sync.def_buf_barriers[0].hi = vb0.addr + vb0.range;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.sync.dep_ta[HK_SYNC_CDM].cut == NULL);
      CHECK(f.cs.sync.vtx_vb_def_mask == 0);
      cmd->sync.def_buf_barriers[0].lo = orig_lo;
      cmd->sync.def_buf_barriers[0].hi = orig_hi;

      /* Rebind VB0 to SAME buffer: mode 0 = same offset + larger size;
       * mode 1 = different offset overlapping [0x60001000, 0x60003000). */
      const struct hk_addr_range vb_ov =
         mode == 0 ? (struct hk_addr_range){vb_buf.vk.device_address, 0x1800}
                   : (struct hk_addr_range){vb_buf.vk.device_address + 0x1800,
                                            0x400};
      hk_cmd_bind_vertex_buffer(cmd, 0, vb_ov);
      CHECK(hk_sync_vtx_vb_ranges_need_check(cmd, &f.cs, true));
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.sync.dep_ta[HK_SYNC_CDM].cut == &c0);
      CHECK(f.cs.sync.vtx_vb_def_mask == BITFIELD_BIT(0));
      CHECK(!hk_sync_vtx_vb_ranges_need_check(cmd, &f.cs, true));

      fixture_fini(&f);
   }

   /* 2. IB rebind via hk_CmdBindIndexBuffer2KHR to same buffer at different
    * offset or larger size re-checks on fast direct draw and stalls TA. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

      struct hk_cs c0;
      memset(&c0, 0, sizeof(c0));
      c0.type = HK_CS_CDM;
      cmd->current_cs.gfx = NULL;
      cmd->current_cs.cs = &c0;
      list_addtail(&c0.node, &cmd->control_streams);
      hk_sync_stream_created(cmd, &c0, &cmd->current_cs.cs, true);
      cmd->current_cs.cs = NULL;

      const VkBufferMemoryBarrier2 bmb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_INDEX_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = hk_buffer_to_handle(&ib_buf),
         .offset = 0x1000,
         .size = 0x2000,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bmb,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);

      list_addtail(&f.cs.node, &cmd->control_streams);
      cmd->current_cs.gfx = &f.cs;
      hk_sync_stream_created(cmd, &f.cs, &cmd->current_cs.gfx, false);

      const struct hk_addr_range vb0 = {vb_buf.vk.device_address, 0x400};
      const struct hk_addr_range ib0 = {ib_buf.vk.device_address, 0x400};
      hk_cmd_bind_vertex_buffer(cmd, 0, vb0);
      hk_CmdBindIndexBuffer2KHR(hk_cmd_buffer_to_handle(cmd),
                                hk_buffer_to_handle(&ib_buf), 0, 0x400,
                                VK_INDEX_TYPE_UINT16);
      vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
      arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib0, true);
      fast->hw_vs = hw_vs;
      gfx->dirty &= ~HK_DIRTY_VB;
      gfx->root_vertex_buffer_generation = gfx->vertex_buffer_generation;

      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.sync.dep_ta[HK_SYNC_CDM].cut == NULL);
      CHECK(!hk_sync_vtx_vb_ranges_need_check(cmd, &f.cs, true));

      hk_CmdBindIndexBuffer2KHR(hk_cmd_buffer_to_handle(cmd),
                                hk_buffer_to_handle(&ib_buf),
                                mode == 0 ? 0 : 0x1800,
                                mode == 0 ? 0x1800 : 0x400,
                                VK_INDEX_TYPE_UINT16);
      CHECK(hk_sync_vtx_vb_ranges_need_check(cmd, &f.cs, true));
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.sync.dep_ta[HK_SYNC_CDM].cut == &c0);
      CHECK(f.cs.sync.vtx_vb_def_mask == BITFIELD_BIT(0));

      fixture_fini(&f);
   }

   /* 3. Secondary-CB invalidation (hk_cmd_invalidate_graphics_state) resets
    * vertex_buffer_generation to 0 and MUST clear checked state on open,
    * pass-merge, and suspended streams so a post-secondary VB bind reaching
    * the same generation number cannot collide and skip checking. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;

      struct hk_cs c0, pm_cs, susp_cs;
      memset(&c0, 0, sizeof(c0));
      memset(&pm_cs, 0, sizeof(pm_cs));
      memset(&susp_cs, 0, sizeof(susp_cs));
      c0.type = HK_CS_CDM;
      cmd->current_cs.gfx = NULL;
      cmd->current_cs.cs = &c0;
      list_addtail(&c0.node, &cmd->control_streams);
      hk_sync_stream_created(cmd, &c0, &cmd->current_cs.cs, true);
      cmd->current_cs.cs = NULL;

      const VkBufferMemoryBarrier2 bmb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = hk_buffer_to_handle(&vb_buf),
         .offset = 0x1000,
         .size = 0x2000,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bmb,
      };
      hk_sync_pipeline_barrier_info(cmd, &dep, true);

      list_addtail(&f.cs.node, &cmd->control_streams);
      cmd->current_cs.gfx = &f.cs;
      hk_sync_stream_created(cmd, &f.cs, &cmd->current_cs.gfx, false);

      /* Pre-secondary: bind disjoint VB0 -> vertex_buffer_generation == 1. */
      hk_cmd_bind_vertex_buffer(
         cmd, 0, (struct hk_addr_range){vb_buf.vk.device_address, 0x400});
      CHECK(gfx->vertex_buffer_generation == 1);
      hk_note_pre_raster_images_ex(cmd, &f.cs, false);
      CHECK(f.cs.sync.dep_ta[HK_SYNC_CDM].cut == NULL);
      CHECK(f.cs.sync.vtx_vb_checked && f.cs.sync.vtx_vb_checked_gen == 1);

      pm_cs.sync.vtx_vb_checked = true;
      pm_cs.sync.vtx_ib_checked = true;
      pm_cs.sync.vtx_ind_checked = true;
      cmd->pass_merge.valid = true;
      cmd->pass_merge.cs = &pm_cs;
      susp_cs.sync.vtx_vb_checked = true;
      susp_cs.sync.vtx_ib_checked = true;
      susp_cs.sync.vtx_ind_checked = true;
      cmd->suspended_pass.valid = true;
      cmd->suspended_pass.cs = &susp_cs;

      hk_cmd_invalidate_graphics_state(cmd);
      CHECK(gfx->vertex_buffer_generation == 0);
      CHECK(!f.cs.sync.vtx_vb_checked && !f.cs.sync.vtx_ib_checked &&
            !f.cs.sync.vtx_ind_checked);
      CHECK(!pm_cs.sync.vtx_vb_checked && !pm_cs.sync.vtx_ib_checked &&
            !pm_cs.sync.vtx_ind_checked);
      CHECK(!susp_cs.sync.vtx_vb_checked && !susp_cs.sync.vtx_ib_checked &&
            !susp_cs.sync.vtx_ind_checked);

      /* Post-secondary: bind OVERLAPPING VB0 -> vertex_buffer_generation == 1
       * again! Must NOT collide with pre-secondary vtx_vb_checked_gen == 1. */
      gfx->shaders[MESA_SHADER_VERTEX] = f.vs_api;
      hk_cmd_bind_vertex_buffer(
         cmd, 0,
         (struct hk_addr_range){vb_buf.vk.device_address + 0x1800, 0x400});
      CHECK(gfx->vertex_buffer_generation == 1);
      CHECK(hk_sync_vtx_vb_ranges_need_check(cmd, &f.cs, false));
      hk_note_pre_raster_images_ex(cmd, &f.cs, false);
      CHECK(f.cs.sync.dep_ta[HK_SYNC_CDM].cut == &c0);

      fixture_fini(&f);
   }

   printf("PASS test_fast_draw_def_buf_range_cache\n");
}

static void
test_hal300_inline_draw_records(void)
{
   static const enum agx_chip hal300_chips[] = {AGX_CHIP_G17S, AGX_CHIP_G18G};
   static const enum agx_primitive topos[] = {
      AGX_PRIMITIVE_POINTS,
      AGX_PRIMITIVE_TRIANGLES,
      AGX_PRIMITIVE_TRIANGLE_STRIP,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(hal300_chips); ++c) {
      const enum agx_chip chip = hal300_chips[c];
      const enum agx_chip rec_chip = agx_vdm_index_list_record_chip(chip);
      CHECK(agx_chip_hal300_path(chip) &&
            agx_vdm_index_list_direct_is_hal300_inline(rec_chip));

      /* 1. Non-indexed 5-word HAL300 inline record matches agx_vdm_draw(). */
      for (unsigned t = 0; t < ARRAY_SIZE(topos); ++t) {
         struct test_fixture f;
         fixture_init(&f);
         f.pdev.dev.chip = chip;
         f.dev.dev.chip = chip;
         f.cs.stats.cmds = 1;
         arm_fast_for_test(
            &f, AGX_INDEX_SIZE_U16,
            (struct hk_addr_range){.addr = UINT64_C(0x40000000), .range = 256},
            false);
         struct hk_agx3_direct_draw_fast *fast =
            &f.cmd.state.gfx.direct_draw_fast;
         CHECK(fast->is_hal300 && !fast->is_native_agx3);
         fast->indexed = false;
         fast->topology = (uint8_t)topos[t];
         fast->draw_header_word =
            UINT32_C(0x69c40000) | ((uint32_t)topos[t] << 8);

         uint8_t *before = f.cs.current;
         hk_CmdDraw(hk_cmd_buffer_to_handle(&f.cmd), 18, 3, 7, 0);
         CHECK((uint8_t *)f.cs.current - before == 20);
         CHECK(f.cs.stats.calls == 1);

         uint32_t ref[8] = {0};
         const struct agx_draw exp_draw = {
            .b = agx_3d(18, 3, 1),
            .start = 7,
         };
         uint32_t *ref_end = agx_vdm_draw(ref, rec_chip, exp_draw, topos[t], 0);
         CHECK((size_t)((uint8_t *)ref_end - (uint8_t *)ref) == 20);
         CHECK(memcmp(before, ref, 20) == 0);
         fixture_fini(&f);
      }

      /* 2. Indexed 8-word HAL300 inline record across U8/U16/U32, >40-bit IB
       *    VA, U16->U32 switch, dynamic restart toggle, and negative declines. */
      struct test_fixture f;
      fixture_init(&f);
      f.pdev.dev.chip = chip;
      f.dev.dev.chip = chip;
      f.cs.stats.cmds = 1;
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

      /* High 48-bit IB VA exercises both ib[39:32] and ib[47:40] fields. */
      const struct hk_addr_range ib_hi = {
         .addr = UINT64_C(0x0000ab3456789a00),
         .range = 1024,
      };
      arm_fast_for_test(&f, AGX_INDEX_SIZE_U8, ib_hi, false);
      CHECK(fast->is_hal300);

      static const enum agx_index_size sizes[] = {
         AGX_INDEX_SIZE_U8,
         AGX_INDEX_SIZE_U16,
         AGX_INDEX_SIZE_U32,
      };
      for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
         gfx->index.buffer = ib_hi;
         gfx->index.size = sizes[s];
         if (s > 0) {
            vk_cmd_set_index_buffer_type(
               &cmd->vk, sizes[s] == AGX_INDEX_SIZE_U16 ? VK_INDEX_TYPE_UINT16
                                                        : VK_INDEX_TYPE_UINT32);
         }
         uint8_t *before = f.cs.current;
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 12, 2, 3, -5, 0));
         CHECK((uint8_t *)f.cs.current - before == 32);
         CHECK(fast->index_size == sizes[s]);

         uint32_t ref[12] = {0};
         const struct agx_draw exp_draw = agx_draw_indexed(
            12, 2, 3, -5, 0, ib_hi.addr, ib_hi.range, sizes[s], false);
         uint32_t *ref_end = agx_vdm_draw(ref, rec_chip, exp_draw,
                                          AGX_PRIMITIVE_TRIANGLES,
                                          agx_primitive_restart_index(sizes[s]));
         CHECK((size_t)((uint8_t *)ref_end - (uint8_t *)ref) == 32);
         CHECK(memcmp(before, ref, 32) == 0);
      }

      /* Dynamic primitive_restart_enable toggle updates HAL300 header bit 16. */
      f.cs.m5_ppp_emitted.front_face_ccw = true;
      f.cs.restart_index_set = true;
      f.cs.restart_index = UINT32_MAX;
      cmd->vk.dynamic_graphics_state.ia.primitive_restart_enable = true;
      cmd->vk.dynamic_graphics_state.ia.primitive_restart_index = UINT32_MAX;
      BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
                 MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
      cmd->vk.dynamic_graphics_state.generation++;
      uint8_t *before = f.cs.current;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 9, 1, 1, 4, 0));
      CHECK((uint8_t *)f.cs.current - before == 32);
      CHECK(fast->restart_enable);
      CHECK((fast->draw_header_word & (UINT32_C(1) << 16)) != 0);
      {
         uint32_t ref[12] = {0};
         const struct agx_draw exp_draw = agx_draw_indexed(
            9, 1, 1, 4, 0, ib_hi.addr, ib_hi.range, AGX_INDEX_SIZE_U32, true);
         uint32_t *ref_end = agx_vdm_draw(
            ref, rec_chip, exp_draw, AGX_PRIMITIVE_TRIANGLES, UINT32_MAX);
         CHECK((size_t)((uint8_t *)ref_end - (uint8_t *)ref) == 32);
         CHECK(memcmp(before, ref, 32) == 0);
      }

      /* Negative declines: OOB, misaligned U32, and >=48-bit IB VA. */
      before = f.cs.current;
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 300, 1, 0, 0, 0));
      gfx->index.buffer =
         (struct hk_addr_range){.addr = ib_hi.addr + 2, .range = 1024};
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 0, 0, 0));
      gfx->index.buffer =
         (struct hk_addr_range){.addr = UINT64_C(1) << 48, .range = 256};
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 0, 0, 0));
      CHECK(f.cs.current == before);

      fixture_fini(&f);
   }
   printf("PASS test_hal300_inline_draw_records\n");
}

static void
test_ioto_reloc_agx3d_fastpath(void)
{
   /* 1. AGX3D 48-bit HI_16 fast path: max 48-bit fits, bit 48 rejected. */
   const uint8_t mask_hi16 = HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_HI_16;
   const uint64_t va48 = UINT64_C(0x0000abcd12345678);
   CHECK(hk_ioto_patch_reloc_fits(mask_hi16, va48));
   CHECK(hk_ioto_patch_reloc_fits(mask_hi16, (UINT64_C(1) << 48) - 1));
   CHECK(!hk_ioto_patch_reloc_fits(mask_hi16, UINT64_C(1) << 48));

   uint8_t buf[32];
   memset(buf, 0xee, sizeof(buf));
   hk_ioto_patch_reloc_apply(buf, 4, mask_hi16, 12, 0, va48);
   uint32_t lo32;
   uint16_t hi16;
   memcpy(&lo32, buf + 4, sizeof(lo32));
   memcpy(&hi16, buf + 12, sizeof(hi16));
   CHECK(lo32 == UINT32_C(0x12345678));
   CHECK(hi16 == 0xabcdu);
   CHECK(buf[14] == 0xee && buf[15] == 0xee);

   /* 2. AGX3D unconstrained (64-bit) fast path: full 64-bit fits and patches. */
   const uint64_t va64 = UINT64_C(0x123456789abcdef0);
   CHECK(hk_ioto_patch_reloc_fits(HK_IOTO_RELOC_AGX3D, va64));
   memset(buf, 0, sizeof(buf));
   hk_ioto_patch_reloc_apply(buf, 0, HK_IOTO_RELOC_AGX3D, 8, 0, va64);
   uint32_t hi32;
   memcpy(&lo32, buf + 0, sizeof(lo32));
   memcpy(&hi32, buf + 8, sizeof(hi32));
   CHECK(lo32 == UINT32_C(0x9abcdef0) && hi32 == UINT32_C(0x12345678));

   /* 3. AGX3D LO_ZERO / LO_16 / HI_ZERO constraints. */
   CHECK(hk_ioto_patch_reloc_fits(
      HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_LO_ZERO,
      UINT64_C(0x123400000000)));
   CHECK(!hk_ioto_patch_reloc_fits(
      HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_LO_ZERO,
      UINT64_C(0x123400000004)));
   CHECK(hk_ioto_patch_reloc_fits(
      HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_LO_16,
      UINT64_C(0x12340000ffff)));
   CHECK(!hk_ioto_patch_reloc_fits(
      HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_LO_16,
      UINT64_C(0x123400010000)));
   CHECK(hk_ioto_patch_reloc_fits(
      HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_HI_ZERO,
      UINT64_C(0xffffffff)));
   CHECK(!hk_ioto_patch_reloc_fits(
      HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_HI_ZERO,
      UINT64_C(0x100000000)));

   /* 4. Legacy AGX3C short_mask boundaries (127 vs 128). */
   CHECK(hk_ioto_patch_reloc_fits(1, 127));
   CHECK(!hk_ioto_patch_reloc_fits(1, 128));
   CHECK(hk_ioto_patch_reloc_fits(2, UINT64_C(127) << 32));
   CHECK(!hk_ioto_patch_reloc_fits(2, UINT64_C(128) << 32));
   CHECK(hk_ioto_patch_reloc_fits(0, va64));

   printf("PASS test_ioto_reloc_agx3d_fastpath\n");
}

static void
test_single_kind_bypass_paths(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G18G};
   const struct hk_addr_range ib = {.addr = UINT64_C(0x40000000), .range = 256};

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool is_native = agx_chip_native_agx3(chip);
      const size_t draw_sz = is_native ? 28u : 32u;

      /* 1. push_inline_imm single-kind fast path + vdm_emitted_synced. */
      {
         struct test_fixture f;
         fixture_init(&f);
         f.pdev.dev.chip = chip;
         f.dev.dev.chip = chip;
         struct hk_cmd_buffer *cmd = &f.cmd;
         struct hk_graphics_state *gfx = &cmd->state.gfx;
         struct hk_descriptor_state *desc = &gfx->descriptors;
         struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
         struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

         hw_vs->info.vs.attribs_read = 0;
         BITSET_ZERO(hw_vs->info.vs.attrib_components_read);
         hw_vs->info.vs.use_prolog = false;
         hw_vs->b.info.agx3_uniform_dma_count = 1;
         hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
            .source = AGX3_UNIFORM_DMA_POINTER,
            .pointer = hw_vs->info.agx3_root_uniform,
            .offset_B = hk_root_descriptor_offset(push),
            .dest = 20,
            .halfs = 4, /* 8 bytes <= 16B inline-imm cap */
         };

         const uint32_t init_push[2] = {0x11111111u, 0x22222222u};
         memcpy(desc->root.push, init_push, sizeof(init_push));
         CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
         memset(fast, 0, sizeof(*fast));
         CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
         CHECK(fast->push_bypass_ready && fast->push_inline_imm &&
               fast->push_inline_count == 2);
         arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib, is_native);
         fast->hw_vs = hw_vs;
         fast->linked_vs = &f.linked_vs;
         fast->vdm_emitted_synced = false;

         const uint32_t p1[2] = {0xaaaa0001u, 0xbbbb0002u};
         memcpy(desc->root.push, p1, sizeof(p1));
         hk_root_mark_push_dirty(desc);
         uint8_t *before = f.cs.current;
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         CHECK((uint8_t *)f.cs.current - before ==
               AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
         CHECK(fast->vdm_emitted_synced);
         CHECK(memcmp(before, f.cs.agx3_vdm_vs_emitted,
                      AGX_VDM_STATE_UPDATE_LENGTH) == 0);
         CHECK(fast->inline_push_values[0] == p1[0] &&
               fast->inline_push_values[1] == p1[1]);

         /* Second push update exercises fast->vdm_emitted_synced == true. */
         const uint32_t p2[2] = {0xcccc0003u, 0xdddd0004u};
         memcpy(desc->root.push, p2, sizeof(p2));
         hk_root_mark_push_dirty(desc);
         before = f.cs.current;
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         CHECK((uint8_t *)f.cs.current - before ==
               AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
         CHECK(memcmp(before, f.cs.agx3_vdm_vs_emitted,
                      AGX_VDM_STATE_UPDATE_LENGTH) == 0);
         CHECK(fast->inline_push_values[0] == p2[0] &&
               fast->inline_push_values[1] == p2[1]);
         fixture_fini(&f);
      }

      /* 2. push_only (non-inline-imm) fast path + negative uploader exhaustion. */
      {
         struct test_fixture f;
         fixture_init(&f);
         f.pdev.dev.chip = chip;
         f.dev.dev.chip = chip;
         struct hk_cmd_buffer *cmd = &f.cmd;
         struct hk_graphics_state *gfx = &cmd->state.gfx;
         struct hk_descriptor_state *desc = &gfx->descriptors;
         struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
         struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

         hw_vs->info.vs.attribs_read = 0;
         BITSET_ZERO(hw_vs->info.vs.attrib_components_read);
         hw_vs->info.vs.use_prolog = false;
         /* Default 20B push span exceeds 16B inline-imm cap -> push_only. */
         CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
         memset(fast, 0, sizeof(*fast));
         CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
         CHECK(fast->push_bypass_ready && !fast->push_inline_imm &&
               fast->push_range_count > 0 && fast->indexed_range_count == 0);
         arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib, is_native);
         fast->hw_vs = hw_vs;
         fast->linked_vs = &f.linked_vs;

         const uint32_t p1[5] = {1, 2, 3, 4, 5};
         memcpy(desc->root.push, p1, sizeof(p1));
         hk_root_mark_push_dirty(desc);
         uint8_t *before = f.cs.current;
         const uint32_t ioto_before = cmd->ioto.cursor;
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         CHECK((uint8_t *)f.cs.current - before ==
               AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
         CHECK(cmd->ioto.cursor > ioto_before);
         CHECK(memcmp(before, f.cs.agx3_vdm_vs_emitted,
                      AGX_VDM_STATE_UPDATE_LENGTH) == 0);

         /* Negative: exhausted uploader.main declines cleanly without mutating
          * VDM or Ioto cursors. */
         const uint32_t p2[5] = {6, 7, 8, 9, 10};
         memcpy(desc->root.push, p2, sizeof(p2));
         hk_root_mark_push_dirty(desc);
         before = f.cs.current;
         const uint32_t ioto_before2 = cmd->ioto.cursor;
         const uint32_t orig_main_off = cmd->uploader.main.offset;
         cmd->uploader.main.offset = cmd->uploader.main.capacity;
         CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         CHECK(f.cs.current == before && cmd->ioto.cursor == ioto_before2);
         cmd->uploader.main.offset = orig_main_off;
         fixture_fini(&f);
      }

      /* 3. dynbuf_only fast path: changed, unchanged no-op, and negative
       *    unaligned / OOB decline. */
      {
         struct test_fixture f;
         fixture_init(&f);
         f.pdev.dev.chip = chip;
         f.dev.dev.chip = chip;
         struct hk_cmd_buffer *cmd = &f.cmd;
         struct hk_graphics_state *gfx = &cmd->state.gfx;
         struct hk_descriptor_state *desc = &gfx->descriptors;
         struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
         struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

         hw_vs->info.vs.attribs_read = 0;
         BITSET_ZERO(hw_vs->info.vs.attrib_components_read);
         hw_vs->info.vs.use_prolog = false;
         hw_vs->b.info.agx3_uniform_dma_count = 1;
         hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
            .source = AGX3_UNIFORM_DMA_BUFFER,
            .pointer = hw_vs->info.agx3_root_uniform,
            .descriptor_B = hk_root_descriptor_offset(dynamic_buffers[0]),
            .offset_B = 0,
            .dest = 24,
            .halfs = 16, /* 32 bytes */
         };
         desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
            .base_addr = UINT64_C(0x70000000),
            .size = 256,
         };
         desc->dynamic_buffer_end = 1;

         CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
         memset(fast, 0, sizeof(*fast));
         CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
         CHECK(fast->dynbuf_bypass_ready && !fast->push_inline_imm &&
               fast->dynbuf_range_count == 1);
         arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib, is_native);
         fast->hw_vs = hw_vs;
         fast->linked_vs = &f.linked_vs;

         /* Changed dynbuf address emits patched Ioto + VDM update + draw. */
         desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000100);
         hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
         uint8_t *before = f.cs.current;
         uint32_t ioto_before = cmd->ioto.cursor;
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         CHECK((uint8_t *)f.cs.current - before ==
               AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
         CHECK(cmd->ioto.cursor > ioto_before);
         CHECK(gfx->g17p_ioto[0].loader_ranges[fast->dynbuf_ranges[0].range]
                  .address == UINT64_C(0x70000100));

         /* Re-dirtying with identical address emits ONLY draw record (0 Ioto). */
         hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
         before = f.cs.current;
         ioto_before = cmd->ioto.cursor;
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         CHECK((uint8_t *)f.cs.current - before == draw_sz);
         CHECK(cmd->ioto.cursor == ioto_before);

         /* Negative: misaligned dynbuf address declines cleanly. */
         desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000102);
         hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
         before = f.cs.current;
         ioto_before = cmd->ioto.cursor;
         CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         CHECK(f.cs.current == before && cmd->ioto.cursor == ioto_before);

         /* Negative: undersized (OOB) dynbuf declines cleanly. */
         desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000200);
         desc->root.dynamic_buffers[0].size = 16; /* < 32B span */
         hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
         CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         CHECK(f.cs.current == before && cmd->ioto.cursor == ioto_before);

         fixture_fini(&f);
      }
   }
   printf("PASS test_single_kind_bypass_paths\n");
}

static void
test_vb_dynbuf_bypass_and_bind_entrypoints(void)
{
   /* 1. Direct hk_CmdBindVertexBuffers (fast single-binding + slow fallbacks)
    *    and hk_CmdBindIndexBuffer entrypoints. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      cmd->used_gfx = true;

      struct hk_buffer vb0 = {0};
      struct hk_buffer vb1 = {0};
      vk_object_base_init(&f.dev.vk, &vb0.vk.base, VK_OBJECT_TYPE_BUFFER);
      vk_object_base_init(&f.dev.vk, &vb1.vk.base, VK_OBJECT_TYPE_BUFFER);
      vb0.vk.size = 4096;
      vb0.vk.device_address = UINT64_C(0x61000000);
      vb1.vk.size = 2048;
      vb1.vk.device_address = UINT64_C(0x62000000);

      VkBuffer h0 = hk_buffer_to_handle(&vb0);
      VkDeviceSize off0 = 128;
      const uint64_t gen0 = gfx->vertex_buffer_generation;
      hk_CmdBindVertexBuffers(hk_cmd_buffer_to_handle(cmd), 0, 1, &h0, &off0);
      CHECK(gfx->vb[0].addr == UINT64_C(0x61000080));
      CHECK(gfx->vb[0].range == 4096 - 128);
      CHECK((gfx->bound_vb_mask & BITFIELD_BIT(0)) != 0);
      CHECK((gfx->dirty & HK_DIRTY_VB) != 0);
      CHECK(gfx->vertex_buffer_generation == gen0 + 1);

      /* Identical single-binding rebind is a no-op. */
      gfx->dirty &= ~HK_DIRTY_VB;
      hk_CmdBindVertexBuffers(hk_cmd_buffer_to_handle(cmd), 0, 1, &h0, &off0);
      CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
      CHECK(gfx->vertex_buffer_generation == gen0 + 1);

      /* Multi-binding fallback path. */
      VkBuffer bufs[2] = {h0, hk_buffer_to_handle(&vb1)};
      VkDeviceSize offs[2] = {256, 64};
      hk_CmdBindVertexBuffers(hk_cmd_buffer_to_handle(cmd), 0, 2, bufs, offs);
      CHECK(gfx->vb[0].addr == UINT64_C(0x61000100) &&
            gfx->vb[0].range == 4096 - 256);
      CHECK(gfx->vb[1].addr == UINT64_C(0x62000040) &&
            gfx->vb[1].range == 2048 - 64);
      CHECK((gfx->bound_vb_mask & (BITFIELD_BIT(0) | BITFIELD_BIT(1))) == 3u);

      /* Alias-fd buffer falls back cleanly and marks state.touches_alias_fd. */
      vb0.alias_fd = true;
      cmd->state.touches_alias_fd = false;
      off0 = 512;
      hk_CmdBindVertexBuffers(hk_cmd_buffer_to_handle(cmd), 0, 1, &h0, &off0);
      CHECK(cmd->state.touches_alias_fd);
      CHECK(gfx->vb[0].addr == UINT64_C(0x61000200));
      vb0.alias_fd = false;

      /* VK_NULL_HANDLE buffer binds zero page and clears bound_vb_mask bit. */
      VkBuffer null_h = VK_NULL_HANDLE;
      VkDeviceSize zero = 0;
      hk_CmdBindVertexBuffers(hk_cmd_buffer_to_handle(cmd), 1, 1, &null_h,
                              &zero);
      CHECK(gfx->vb[1].addr == AGX_ZERO_PAGE_ADDRESS && gfx->vb[1].range == 0);
      CHECK((gfx->bound_vb_mask & BITFIELD_BIT(1)) == 0);

      /* Direct hk_CmdBindIndexBuffer matches hk_CmdBindIndexBuffer2KHR. */
      hk_CmdBindIndexBuffer(hk_cmd_buffer_to_handle(cmd),
                            hk_buffer_to_handle(&vb1), 32,
                            VK_INDEX_TYPE_UINT32);
      CHECK(gfx->index.buffer.addr == UINT64_C(0x62000020));
      CHECK(gfx->index.buffer.range == 2048 - 32);
      CHECK(gfx->index.size == AGX_INDEX_SIZE_U32);

      vk_object_base_finish(&vb0.vk.base);
      vk_object_base_finish(&vb1.vk.base);
      fixture_fini(&f);
   }

   /* 2. Lean vb_dynbuf bypass helper on G17P (AGX3B) and G18G (AGX3D):
    *    combined VB + dynbuf, repeated VB + dynbuf (with sticky VB dirty bits),
    *    VB-only, unchanged VB no-op, and negative rollback cases. */
   static const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G18G};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool is_native = agx_chip_native_agx3(chip);
      const size_t draw_sz = is_native ? 28 : 32;
      const struct hk_addr_range ib = {
         .addr = UINT64_C(0x20000000),
         .range = 256,
      };

      struct test_fixture f;
      fixture_init(&f);
      f.pdev.dev.chip = chip;
      f.dev.dev.chip = chip;
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

      /* Add a dynamic UBO DMA span alongside the fixture's 2 VB attributes. */
      const unsigned dma_idx = hw_vs->b.info.agx3_uniform_dma_count;
      CHECK(dma_idx < ARRAY_SIZE(hw_vs->b.info.agx3_uniform_dma));
      hw_vs->b.info.agx3_uniform_dma[dma_idx] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .descriptor_B = hk_root_descriptor_offset(dynamic_buffers[0]),
         .offset_B = 0,
         .dest = 64,
         .halfs = 16,
      };
      hw_vs->b.info.agx3_uniform_dma_count = dma_idx + 1;
      desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
         .base_addr = UINT64_C(0x70000000),
         .size = 256,
      };
      desc->dynamic_buffer_end = 1;

      const struct hk_addr_range vb0 = {
         .addr = UINT64_C(0x60000000),
         .range = 1024,
      };
      gfx->vb[0] = vb0;
      desc->root.draw.attrib_base[0] = vb0.addr;
      desc->root.draw.attrib_base[1] = vb0.addr + 16;
      desc->root.draw.attrib_clamps[0] = agx_calculate_vbo_clamp(
         vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb0.range, 32, 0,
         &desc->root.draw.attrib_base[0]);
      desc->root.draw.attrib_clamps[1] = agx_calculate_vbo_clamp(
         vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb0.range, 32, 16,
         &desc->root.draw.attrib_base[1]);

      CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
      memset(fast, 0, sizeof(*fast));
      CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
      CHECK(fast->vb_base_bypass_ready && fast->vb_clamp_bypass_ready &&
            fast->dynbuf_bypass_ready && fast->vs_sync_template);
      arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib, is_native);
      fast->hw_vs = hw_vs;
      fast->linked_vs = &f.linked_vs;
      fast->vb_attribs_read = 0x3u;
      fast->vb_slot_count = 2;
      fast->vb_slots[0] = (struct hk_agx3_vb_slot){
         .offset = 0,
         .subtracted_B = 16,
         .stride = 32,
         .binding = 0,
         .stride_shift = 5,
         .valid = true,
      };
      fast->vb_slots[1] = (struct hk_agx3_vb_slot){
         .offset = 16,
         .subtracted_B = 32,
         .stride = 32,
         .binding = 0,
         .stride_shift = 5,
         .valid = true,
      };

      /* Draw 1: combined VB + dynbuf change. */
      hk_cmd_bind_vertex_buffer(
         cmd, 0,
         (struct hk_addr_range){.addr = UINT64_C(0x60000100), .range = 768});
      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000100);
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      uint8_t *before = f.cs.current;
      uint32_t ioto_before = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK((uint8_t *)f.cs.current - before ==
            AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
      CHECK(cmd->ioto.cursor > ioto_before);
      CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
      CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x60000100) &&
            desc->root.draw.attrib_base[1] == UINT64_C(0x60000110));
      CHECK(desc->root.draw.attrib_clamps[0] == ((768u - 16u) >> 5) &&
            desc->root.draw.attrib_clamps[1] == ((768u - 32u) >> 5));
      CHECK(gfx->g17p_ioto[0].loader_ranges[fast->dynbuf_ranges[0].range]
               .address == UINT64_C(0x70000100));
      CHECK((desc->root_change.dirty_mask &
             (HK_ROOT_DIRTY_DYNBUF | HK_ROOT_DIRTY_VB_BASE |
              HK_ROOT_DIRTY_VB_CLAMP)) ==
            (HK_ROOT_DIRTY_DYNBUF | HK_ROOT_DIRTY_VB_BASE |
             HK_ROOT_DIRTY_VB_CLAMP));
      CHECK(desc->root_change.bypass_launched);

      /* Draw 2: repeated VB + dynbuf change with sticky VB dirty bits in
       * dirty_mask (steady-state dynoff_vb loop). */
      hk_cmd_bind_vertex_buffer(
         cmd, 0,
         (struct hk_addr_range){.addr = UINT64_C(0x60000200), .range = 512});
      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000200);
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      before = f.cs.current;
      ioto_before = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK((uint8_t *)f.cs.current - before ==
            AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
      CHECK(cmd->ioto.cursor > ioto_before);
      CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x60000200) &&
            desc->root.draw.attrib_base[1] == UINT64_C(0x60000210));
      CHECK(desc->root.draw.attrib_clamps[0] == ((512u - 16u) >> 5) &&
            desc->root.draw.attrib_clamps[1] == ((512u - 32u) >> 5));
      CHECK(gfx->g17p_ioto[0].loader_ranges[fast->dynbuf_ranges[0].range]
               .address == UINT64_C(0x70000200));

      /* Draw 3: VB-only dirty (bypass_launched stays true for dynbuf). */
      hk_cmd_bind_vertex_buffer(
         cmd, 0,
         (struct hk_addr_range){.addr = UINT64_C(0x60000300), .range = 512});
      before = f.cs.current;
      ioto_before = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK((uint8_t *)f.cs.current - before ==
            AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
      CHECK(cmd->ioto.cursor > ioto_before);
      CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x60000300) &&
            desc->root.draw.attrib_clamps[0] == ((512u - 16u) >> 5));

      /* Draw 4: redundant HK_DIRTY_VB with unchanged base/clamp emits ONLY
       * the draw record (0 Ioto bytes) and clears HK_DIRTY_VB. */
      gfx->dirty |= HK_DIRTY_VB;
      gfx->vertex_buffer_generation++;
      before = f.cs.current;
      ioto_before = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK((uint8_t *)f.cs.current - before == draw_sz);
      CHECK(cmd->ioto.cursor == ioto_before);
      CHECK((gfx->dirty & HK_DIRTY_VB) == 0);

      /* Negative 1: exhausted uploader.main declines without mutating
       * desc->root.draw, HK_DIRTY_VB, VDM cursor, or Ioto cursor. */
      hk_cmd_bind_vertex_buffer(
         cmd, 0,
         (struct hk_addr_range){.addr = UINT64_C(0x60000400), .range = 256});
      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000300);
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      const uint32_t saved_main_off = cmd->uploader.main.offset;
      cmd->uploader.main.offset = cmd->uploader.main.capacity;
      before = f.cs.current;
      ioto_before = cmd->ioto.cursor;
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.current == before && cmd->ioto.cursor == ioto_before);
      CHECK((gfx->dirty & HK_DIRTY_VB) != 0);
      CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x60000300));
      cmd->uploader.main.offset = saved_main_off;

      /* Negative 2: misaligned dynbuf declines cleanly without mutating
       * desc->root.draw or VDM/Ioto state. */
      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000302);
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.current == before && cmd->ioto.cursor == ioto_before);
      CHECK((gfx->dirty & HK_DIRTY_VB) != 0);
      CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x60000300));

      fixture_fini(&f);
   }
   printf("PASS test_vb_dynbuf_bypass_and_bind_entrypoints\n");
}

static void
test_cmd_draw_tail_paths_and_template_sync(void)
{
   /* Verify hk_CmdDraw() tail-call fast paths (vb1_dynbuf, dynbuf_only,
    * push_only, steady no-bypass), copy-first template sync (vs_sync_template),
    * AGX3D fast vs AGX3B slow reloc patching, non-overlapping 28B VDM update,
    * and hk_agx3_fast_direct_draw_root_reads_ok() disjoint/overlapping FS
    * dynbuf checks on both G17P (AGX3B native) and G18G (AGX3D HAL300). */
   static const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G18G};
   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      const enum agx_chip chip = chips[ci];
      const bool is_native = agx_chip_native_agx3(chip);
      const size_t draw_sz = is_native ? 16 : 20;

      struct test_fixture f;
      fixture_init(&f);
      f.pdev.dev.chip = chip;
      f.dev.dev.chip = chip;
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

      /* 1 VB attribute (base only, no clamp source), 64B push, 1 dynbuf ->
       * hits vb1_dynbuf, dynbuf_only, and push_only with vs_sync_template=1. */
      hw_vs->info.vs.attribs_read = BITFIELD_BIT(0);
      BITSET_ZERO(hw_vs->info.vs.attrib_components_read);
      BITSET_SET_RANGE(hw_vs->info.vs.attrib_components_read, 0, 3);
      hw_vs->info.vs.use_prolog = false;
      hw_vs->b.info.agx3_uniform_halfs_valid = true;
      memset(hw_vs->b.info.agx3_uniform_halfs, 0,
             sizeof(hw_vs->b.info.agx3_uniform_halfs));
      const unsigned base_u = AGX_ABI_VUNI_VBO_BASE(0);
      for (unsigned u = base_u; u < base_u + 4u; ++u)
         hw_vs->b.info.agx3_uniform_halfs[u / 64u] |= BITFIELD64_BIT(u % 64u);
      hw_vs->b.info.agx3_uniform_dma_count = 2;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 40,
         .halfs = 32, /* 64B push: exceeds inline imm limit -> push_only path */
      };
      hw_vs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .descriptor_B = hk_root_descriptor_offset(dynamic_buffers[0]),
         .offset_B = 0,
         .dest = 24,
         .halfs = 16, /* 32B dynbuf */
      };

      const uint32_t init_push[4] = {10, 20, 30, 40};
      memcpy(desc->root.push, init_push, sizeof(init_push));
      desc->root.draw.attrib_base[0] = UINT64_C(0x60000000);
      desc->root.draw.attrib_clamps[0] = 31;
      desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
         .base_addr = UINT64_C(0x70000000),
         .size = 256,
      };
      desc->dynamic_buffer_end = 2;

      CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
      memset(fast, 0, sizeof(*fast));
      CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
      CHECK(fast->vb_has_base_source);
      CHECK(!fast->vb_has_clamp_source);
      CHECK(fast->vb_base_bypass_ready);
      CHECK(fast->dynbuf_bypass_ready);
      CHECK(fast->push_bypass_ready);
      CHECK(!fast->push_inline_imm);
      CHECK(fast->vs_sync_template);
      CHECK(fast->vb_base_size_B == 8);
      CHECK(fast->vb_base_reloc_count == 1);
      CHECK(fast->dynbuf_range_count == 1);
      CHECK(fast->dynbuf_reloc_count == 1);

      struct hk_addr_range dummy_ib = {.addr = 0, .range = 0};
      arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, dummy_ib, is_native);
      fast->indexed = false;
      fast->hw_vs = hw_vs;
      fast->linked_vs = &f.linked_vs;
      fast->vb_attribs_read = BITFIELD_BIT(0);
      fast->vb_needs_unaligned_check = false;
      fast->vb_slot_count = 1;
      fast->vb_slots[0] = (struct hk_agx3_vb_slot){
         .offset = 0,
         .subtracted_B = 16,
         .stride = 32,
         .binding = 0,
         .stride_shift = 5,
         .valid = true,
      };
      /* Disjoint FS dynbuf read (slot 1) vs dirty VS dynbuf (slot 0). */
      fast->fs_root_reads = 0;
      fast->fs_dynbuf_reads = BITFIELD64_BIT(1);
      fast->vs_has_general_root = false;
      fast->vdm_emitted_synced = false;
      /* Disable pass-merge buffer read scanning for mock pointers. */
      f.cs.pass_merge_buf_reads_unsafe = true;

      /* 1. vb1_dynbuf via hk_CmdDraw() tail call: updates VB + dynbuf, syncs
       *    fast->ioto_bytes to match emitted ioto_cpu bit-for-bit, and emits
       *    exact 28B VDM state update + non-indexed draw record. */
      hk_cmd_bind_vertex_buffer(
         cmd, 0,
         (struct hk_addr_range){.addr = UINT64_C(0x60000100), .range = 1024});
      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000100);
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      uint8_t *before = f.cs.current;
      uint32_t ioto_off = align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0);
      CHECK((uint8_t *)f.cs.current - before ==
            AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
      CHECK(cmd->ioto.cursor == ioto_off + fast->ioto_length);
      CHECK(memcmp(cmd->ioto.map + ioto_off, fast->ioto_bytes,
                   fast->ioto_length) == 0);
      CHECK(memcmp(before, f.cs.agx3_vdm_vs_emitted,
                   AGX_VDM_STATE_UPDATE_LENGTH) == 0);
      CHECK(fast->vdm_emitted_synced);
      CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x60000100));
      CHECK(desc->root.draw.attrib_clamps[0] == ((1024u - 16u) >> 5));
      CHECK(gfx->g17p_ioto[0].loader_ranges[fast->dynbuf_ranges[0].range]
               .address == UINT64_C(0x70000100));

      /* 2. dynbuf_only via hk_CmdDraw() tail call (!vb_dirty, clean VB bits):
       *    emitted Ioto must retain Draw 1's vb_base reloc and match synced
       *    fast->ioto_bytes bit-for-bit. */
      hk_root_mark_clean(desc);
      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000200);
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      before = f.cs.current;
      ioto_off = align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0);
      CHECK((uint8_t *)f.cs.current - before ==
            AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
      CHECK(cmd->ioto.cursor == ioto_off + fast->ioto_length);
      CHECK(memcmp(cmd->ioto.map + ioto_off, fast->ioto_bytes,
                   fast->ioto_length) == 0);
      CHECK(memcmp(before, f.cs.agx3_vdm_vs_emitted,
                   AGX_VDM_STATE_UPDATE_LENGTH) == 0);
      CHECK(gfx->g17p_ioto[0].loader_ranges[fast->dynbuf_ranges[0].range]
               .address == UINT64_C(0x70000200));

      /* 3. push_only via hk_CmdDraw() tail call: emitted Ioto must retain
       *    Draw 1's vb_base and Draw 2's dynbuf relocs and sync template. */
      hk_root_mark_clean(desc);
      const uint32_t next_push[4] = {100, 200, 300, 400};
      memcpy(desc->root.push, next_push, sizeof(next_push));
      hk_root_mark_push_dirty(desc);
      before = f.cs.current;
      ioto_off = align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0);
      CHECK((uint8_t *)f.cs.current - before ==
            AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
      CHECK(cmd->ioto.cursor == ioto_off + fast->ioto_length);
      CHECK(memcmp(cmd->ioto.map + ioto_off, fast->ioto_bytes,
                   fast->ioto_length) == 0);
      CHECK(memcmp(before, f.cs.agx3_vdm_vs_emitted,
                   AGX_VDM_STATE_UPDATE_LENGTH) == 0);

      /* 4. Steady-state !any_bypass via hk_CmdDraw(): emits ONLY draw_sz
       *    bytes (0 Ioto, 0 VDM state update). */
      before = f.cs.current;
      const uint32_t ioto_steady = cmd->ioto.cursor;
      hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0);
      CHECK((uint8_t *)f.cs.current - before == draw_sz);
      CHECK(cmd->ioto.cursor == ioto_steady);

      /* 5. Negative: overlapping FS dynbuf read (slot 0 dirty while
       *    fs_dynbuf_reads has BIT(0)) must decline the fast bypass instead
       *    of taking dynbuf_only_tail (verify via indexed fast-draw entry with
       *    FS bypass unavailable). */
      fast->indexed = true;
      fast->index_buffer = (struct hk_addr_range){
         .addr = UINT64_C(0x20000000),
         .range = 256,
      };
      gfx->index.buffer = fast->index_buffer;
      gfx->index.size = AGX_INDEX_SIZE_U16;
      fast->desc_rebind_ready = false;
      fast->fs_dynbuf_reads = BITFIELD64_BIT(0);
      hk_root_mark_clean(desc);
      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x70000300);
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      before = f.cs.current;
      const uint32_t ioto_neg = cmd->ioto.cursor;
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.current == before && cmd->ioto.cursor == ioto_neg);
      /* Disjoint FS dynbuf read (slot 1) succeeds via dynbuf_only! */
      fast->fs_dynbuf_reads = BITFIELD64_BIT(1);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(cmd->ioto.cursor > ioto_neg);

      fixture_fini(&f);
   }
   printf("PASS test_cmd_draw_tail_paths_and_template_sync\n");
}

static void
test_agx3d_mixed_inline_vb_and_push(void)
{
   struct test_fixture f;
   fixture_init(&f);
   f.dev.dev.chip = AGX_CHIP_G18G;
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

   hw_vs->info.vs.attribs_read = BITFIELD_BIT(0);
   BITSET_ZERO(hw_vs->info.vs.attrib_components_read);
   BITSET_SET_RANGE(hw_vs->info.vs.attrib_components_read, 0, 3);
   hw_vs->info.vs.use_prolog = false;
   hw_vs->b.info.agx3_uniform_halfs_valid = true;
   memset(hw_vs->b.info.agx3_uniform_halfs, 0,
          sizeof(hw_vs->b.info.agx3_uniform_halfs));
   const unsigned base_u = AGX_ABI_VUNI_VBO_BASE(0);
   for (unsigned u = base_u; u < base_u + 4u; ++u)
      hw_vs->b.info.agx3_uniform_halfs[u / 64u] |= BITFIELD64_BIT(u % 64u);
   hw_vs->b.info.agx3_uniform_dma_count = 2;
   hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 40,
      .halfs = 8, /* 16 B push (4 dwords) -> eligible for mixed inline LDIMM */
   };
   hw_vs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers[0]),
      .offset_B = 0,
      .dest = 24,
      .halfs = 16, /* 32 B dynbuf -> LDDEV */
   };

   desc->root.draw.attrib_base[0] = UINT64_C(0x5000100000);
   desc->root.draw.attrib_clamps[0] = 31;
   const uint32_t init_push[4] = {0x11111111u, 0x22222222u, 0x33333333u,
                                  0x44444444u};
   memcpy(desc->root.push, init_push, sizeof(init_push));
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x5000200000),
      .size = 256,
   };
   desc->dynamic_buffer_end = 2;

   CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
   const struct hk_ioto_gfx_loader *mem_loader = gfx->g17p_ioto[0].loader;
   CHECK(mem_loader != NULL);

   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
   CHECK(fast->loader_has_inline_imm);
   CHECK(fast->vb_base_inline_imm);
   CHECK(fast->push_mixed_inline_imm);
   CHECK(fast->push_inline_count == 4);
   CHECK(fast->vb_base_reloc_count == 1);

   struct hk_addr_range dummy_ib = {.addr = 0, .range = 0};
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, dummy_ib, false);
   fast->indexed = false;
   fast->hw_vs = hw_vs;
   fast->linked_vs = &f.linked_vs;
   fast->vb_attribs_read = BITFIELD_BIT(0);
   fast->vb_needs_unaligned_check = false;
   fast->vb_slot_count = 1;
   fast->vb_slots[0] = (struct hk_agx3_vb_slot){
      .offset = 0, .subtracted_B = 16, .stride = 32, .binding = 0,
      .stride_shift = 5, .valid = true,
   };
   fast->fs_root_reads = 0;
   fast->fs_dynbuf_reads = BITFIELD64_BIT(1);
   fast->vs_has_general_root = false;
   f.cs.pass_merge_buf_reads_unsafe = true;

   /* 1. vb_dynbuf draw: 0 bytes allocated in uploader.main, new VB VA patched
    *    directly into ioto_cpu, cached->loader cleared to NULL. */
   const uint32_t main_off0 = cmd->uploader.main.offset;
   hk_cmd_bind_vertex_buffer(
      cmd, 0,
      (struct hk_addr_range){.addr = UINT64_C(0x5012345678), .range = 1024});
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x5000210000);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   uint32_t ioto_off = align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
   hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0);
   CHECK(cmd->uploader.main.offset == main_off0);
   CHECK(gfx->g17p_ioto[0].loader == NULL);
   CHECK(fast->arm_loader == NULL);
   CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x5012345678));
   uint32_t patched_lo = 0;
   uint16_t patched_hi = 0;
   memcpy(&patched_lo, cmd->ioto.map + ioto_off + fast->vb_base_relocs[0].offset,
          sizeof(patched_lo));
   memcpy(&patched_hi,
          cmd->ioto.map + ioto_off + (uint16_t)fast->vb_base_relocs[0].dest[0],
          sizeof(patched_hi));
   CHECK(patched_lo == 0x12345678u && patched_hi == 0x0050u);

   /* 2. push_only draw: 0 bytes allocated in uploader.main, all 4 push dwords
    *    patched directly into ioto_cpu while retaining VB base from draw 1. */
   hk_root_mark_clean(desc);
   const uint32_t next_push[4] = {0xdeadbeefu, 0xcafebabeu, 0x01020304u,
                                  0x55aa55aau};
   memcpy(desc->root.push, next_push, sizeof(next_push));
   hk_root_mark_push_dirty(desc);
   ioto_off = align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
   hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0);
   CHECK(cmd->uploader.main.offset == main_off0);
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t got = 0;
      memcpy(&got, cmd->ioto.map + ioto_off + fast->push_inline_offset[i],
             sizeof(got));
      CHECK(got == next_push[i]);
   }
   memcpy(&patched_lo, cmd->ioto.map + ioto_off + fast->vb_base_relocs[0].offset,
          sizeof(patched_lo));
   CHECK(patched_lo == 0x12345678u);

   /* 3. Template re-sync after a simulated desc_rebind (cached->loader reset
    *    to mem_loader) re-bakes both non-inline dynbuf and inline VB/push. */
   gfx->g17p_ioto[0].loader = mem_loader;
   gfx->g17p_ioto[0].loader_ranges[fast->dynbuf_ranges[0].range].address =
      UINT64_C(0x5000220000);
   desc->root.draw.attrib_base[0] = UINT64_C(0x5099887766);
   hk_agx3_fast_sync_vs_template(cmd, fast);
   CHECK(fast->vb_base_bypass_ready && fast->push_bypass_ready);
   CHECK(fast->arm_loader == mem_loader);
   memcpy(&patched_lo, fast->ioto_bytes + fast->vb_base_relocs[0].offset,
          sizeof(patched_lo));
   CHECK(patched_lo == 0x99887766u);

   /* 4. Negative: >= 48-bit VB base VA declines cleanly via indexed fast-draw
    *    entry without advancing ioto cursor or mutating attrib_base[0]. */
   fast->indexed = true;
   fast->index_buffer = (struct hk_addr_range){
      .addr = UINT64_C(0x20000000), .range = 256};
   gfx->index.buffer = fast->index_buffer;
   gfx->index.size = AGX_INDEX_SIZE_U16;
   fast->desc_rebind_ready = false;
   hk_root_mark_clean(desc);
   hk_cmd_bind_vertex_buffer(
      cmd, 0,
      (struct hk_addr_range){.addr = UINT64_C(1) << 48, .range = 1024});
   const uint32_t ioto_before_neg = cmd->ioto.cursor;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->ioto.cursor == ioto_before_neg);
   CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x5099887766));

   fixture_fini(&f);
   printf("PASS test_agx3d_mixed_inline_vb_and_push\n");
}

static void
test_root_reads_classes_mask_and_push_constants_fast(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   /* 1. Positive-proof bits in fs_root_reads (e.g. HK_ROOT_PROVEN_NO_UVS_INDEX)
    *    must not defeat HK_ROOT_READS_CLASSES_MASK == 0 fast check. */
   CHECK((HK_ROOT_PROVEN_NO_UVS_INDEX & HK_ROOT_READS_CLASSES_MASK) == 0);
   CHECK((HK_ROOT_READS_ADDRESS & HK_ROOT_READS_CLASSES_MASK) != 0);
   CHECK((HK_ROOT_READS_VERTEX_INPUT & HK_ROOT_READS_CLASSES_MASK) != 0);
   CHECK((HK_ROOT_READS_DYNAMIC_BUFFERS & HK_ROOT_READS_CLASSES_MASK) != 0);
   CHECK((HK_ROOT_READS_PUSH & HK_ROOT_READS_CLASSES_MASK) != 0);

   /* 2. hk_CmdPushConstants steady-state graphics-only fast path (4/8/16 B),
    *    unchanged no-op, and slow fallbacks (compute, unaligned, 32 B). */
   cmd->used_gfx = true;
   cmd->used_cs = false;
   cmd->used_rt = false;
   hk_root_mark_clean(desc);
   desc->generation = 10;
   desc->root_value_gen = 10;
   desc->push_written_dwords = 0;

   const uint32_t v16[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(v16), v16);
   CHECK(desc->generation == 11 && desc->root_value_gen == 11);
   CHECK(desc->push_written_dwords == 0xfu);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_PUSH);
   CHECK(desc->root_change.push_dirty_dwords == 0xfu);
   CHECK(memcmp(desc->root.push, v16, sizeof(v16)) == 0);

   /* Identical re-push is a no-op (does not bump generations or dirty). */
   hk_root_mark_clean(desc);
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(v16), v16);
   CHECK(desc->generation == 11 && desc->root_value_gen == 11);
   CHECK(desc->root_change.dirty_mask == 0);

   /* 4-byte update at offset 4 marks only dword 1 dirty. */
   const uint32_t v4 = 0x55555555u;
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_FRAGMENT_BIT, 4, sizeof(v4), &v4);
   CHECK(desc->generation == 12);
   CHECK(desc->root_change.push_dirty_dwords == BITFIELD64_BIT(1));

   /* 8-byte update at offset 8 via PushConstants2KHR where only dword 3 changes. */
   hk_root_mark_clean(desc);
   const uint32_t v8[2] = {0x33333333u, 0x66666666u};
   const VkPushConstantsInfoKHR info8 = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .offset = 8,
      .size = sizeof(v8),
      .pValues = v8,
   };
   hk_CmdPushConstants2KHR(hk_cmd_buffer_to_handle(cmd), &info8);
   CHECK(desc->generation == 13);
   CHECK(desc->root_change.push_dirty_dwords == BITFIELD64_BIT(3));

   /* 32-byte gfx push fast path & compute-stage slow fallback. */
   const uint32_t v32[8] = {1, 2, 3, 4, 5, 6, 7, 8};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT, 32, sizeof(v32), v32);
   CHECK(desc->generation == 14);
   CHECK(memcmp(desc->root.push + 32, v32, sizeof(v32)) == 0);

   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(v4), &v4);
   CHECK(cmd->used_cs);
   CHECK(memcmp(cmd->state.cs.descriptors.root.push, &v4, sizeof(v4)) == 0);

   /* 3. Armed fast draw with fs_root_reads == HK_ROOT_PROVEN_NO_UVS_INDEX
    *    stays on fast path when push constants change. */
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, (struct hk_addr_range){0}, false);
   fast->fs_root_reads = HK_ROOT_PROVEN_NO_UVS_INDEX;
   fast->fs_dynbuf_reads = 0;
   fast->vs_has_general_root = false;
   CHECK(hk_root_reads_ignore_dirty(fast->fs_root_reads, fast->fs_dynbuf_reads,
                                    fast->fs_push_read_dwords, desc));

   fixture_fini(&f);
   printf("PASS test_root_reads_classes_mask_and_push_constants_fast\n");
}

static void
test_cmd_draw_indexed_tail_paths_and_bind_ib_fast(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   struct hk_buffer ib_buf = {0};
   ib_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   ib_buf.vk.size = 0x1000;
   ib_buf.vk.device_address = UINT64_C(0x5010000000);

   /* 1. hk_CmdBindIndexBuffer steady-state fast path: same indexType updates
    *    address/range without dirtying dynamic graphics state. */
   cmd->used_gfx = true;
   hk_CmdBindIndexBuffer(hk_cmd_buffer_to_handle(cmd),
                         hk_buffer_to_handle(&ib_buf), 0, VK_INDEX_TYPE_UINT16);
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
   const uint32_t dyn_gen0 = cmd->vk.dynamic_graphics_state.generation;
   CHECK(gfx->index.buffer.addr == ib_buf.vk.device_address);
   CHECK(gfx->index.buffer.range == 0x1000);
   CHECK(gfx->index.size == AGX_INDEX_SIZE_U16);

   hk_CmdBindIndexBuffer(hk_cmd_buffer_to_handle(cmd),
                         hk_buffer_to_handle(&ib_buf), 0x80,
                         VK_INDEX_TYPE_UINT16);
   CHECK(gfx->index.buffer.addr == ib_buf.vk.device_address + 0x80);
   CHECK(gfx->index.buffer.range == 0x1000 - 0x80);
   CHECK(gfx->index.size == AGX_INDEX_SIZE_U16);
   CHECK(cmd->vk.dynamic_graphics_state.generation == dyn_gen0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(&cmd->vk.dynamic_graphics_state));

   /* hk_CmdBindIndexBuffer2KHR fast path with explicit size. */
   hk_CmdBindIndexBuffer2KHR(hk_cmd_buffer_to_handle(cmd),
                             hk_buffer_to_handle(&ib_buf), 0x100, 0x200,
                             VK_INDEX_TYPE_UINT16);
   CHECK(gfx->index.buffer.addr == ib_buf.vk.device_address + 0x100);
   CHECK(gfx->index.buffer.range == 0x200);
   CHECK(cmd->vk.dynamic_graphics_state.generation == dyn_gen0);

   /* Slow fallback: indexType change updates primitive_restart_index. */
   hk_CmdBindIndexBuffer(hk_cmd_buffer_to_handle(cmd),
                         hk_buffer_to_handle(&ib_buf), 0, VK_INDEX_TYPE_UINT32);
   CHECK(gfx->index.size == AGX_INDEX_SIZE_U32);
   CHECK(cmd->vk.dynamic_graphics_state.ia.primitive_restart_index ==
         UINT32_MAX);

   /* Slow fallback: NULL buffer binds zero-page range 0. */
   hk_CmdBindIndexBuffer2KHR(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE, 0,
                             VK_WHOLE_SIZE, VK_INDEX_TYPE_UINT32);
   CHECK(gfx->index.buffer.addr == AGX_ZERO_PAGE_ADDRESS);
   CHECK(gfx->index.buffer.range == 0);

   /* 2. hk_CmdDrawIndexed steady-state + IB rebind + dynbuf_only + push_only
    *    fast leaf tails. */
   hk_CmdBindIndexBuffer(hk_cmd_buffer_to_handle(cmd),
                         hk_buffer_to_handle(&ib_buf), 0, VK_INDEX_TYPE_UINT16);
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, gfx->index.buffer, true);
   fast->is_hal300 = true;
   fast->is_native_agx3 = false;
   fast->is_agx3d = true;
   fast->cached_cmd_mem = true;
   f.cs.m5_ppp_emitted_valid = true;
   f.cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES + 1;
   f.cs.sync.has_fs = true;
   f.cs.pass_merge_buf_reads_unsafe = true;

   /* Steady-state indexed draw (no bypass): emits 32 B HAL300 record. */
   uint8_t *cur0 = f.cs.current;
   hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 12, 1, 4, 2, 0);
   CHECK((size_t)((uint8_t *)f.cs.current - cur0) == 32);
   CHECK(f.cs.stats.cmds == 1);
   uint32_t w[8];
   memcpy(w, cur0, sizeof(w));
   CHECK(w[1] == (uint32_t)(ib_buf.vk.device_address + 8));
   CHECK(w[2] == 12 && w[3] == 1 && w[4] == 2 && w[5] == 7u);

   /* Steady-state indexed draw after IB offset rebind updates fast->index_buffer
    * inline without falling back to slow path. */
   hk_CmdBindIndexBuffer(hk_cmd_buffer_to_handle(cmd),
                         hk_buffer_to_handle(&ib_buf), 0x40,
                         VK_INDEX_TYPE_UINT16);
   cur0 = f.cs.current;
   hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, -1, 0);
   CHECK((size_t)((uint8_t *)f.cs.current - cur0) == 32);
   CHECK(fast->index_buffer.addr == ib_buf.vk.device_address + 0x40);
   memcpy(w, cur0, sizeof(w));
   CHECK(w[1] == (uint32_t)(ib_buf.vk.device_address + 0x40));
   CHECK(w[2] == 6 && w[4] == (uint32_t)-1);

   /* Zero-count draw is a no-op. */
   cur0 = f.cs.current;
   hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 0, 1, 0, 0, 0);
   CHECK(f.cs.current == cur0);

   fixture_fini(&f);
   printf("PASS test_cmd_draw_indexed_tail_paths_and_bind_ib_fast\n");
}

static bool test_vb_defer_should_defer;
static unsigned test_vb_defer_calls;

static bool
test_vb_defer_cmd(struct vk_command_buffer *cmd_buffer, enum vk_cmd_type type)
{
   (void)cmd_buffer;
   (void)type;
   test_vb_defer_calls++;
   return test_vb_defer_should_defer;
}

static void
test_bind_vb2_fast_primary_dispatch_and_padded_ioto_leaf(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   f.dev.cmd_dispatch.CmdBindVertexBuffers = hk_CmdBindVertexBuffers;
   f.dev.cmd_dispatch.CmdBindVertexBuffers2 = hk_CmdBindVertexBuffers2;
   f.dev.cmd_dispatch.CmdBindIndexBuffer = hk_CmdBindIndexBuffer;
   f.dev.cmd_dispatch.CmdBindIndexBuffer2 = hk_CmdBindIndexBuffer2KHR;
   f.dev.cmd_dispatch.CmdPushConstants = hk_CmdPushConstants;
   f.dev.cmd_dispatch.CmdDraw = hk_CmdDraw;
   f.dev.cmd_dispatch.CmdDrawIndexed = hk_CmdDrawIndexed;
   f.dev.vk.command_dispatch_table = &f.dev.cmd_dispatch;
   f.pl.ref_cnt = 1;

   struct hk_buffer vb_buf = {0};
   vb_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   vb_buf.vk.size = 0x1000;
   vb_buf.vk.device_address = UINT64_C(0x5020000000);
   VkBuffer h_vb = hk_buffer_to_handle(&vb_buf);

   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->vk.defer_cmd = NULL;
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
   const uint32_t dyn_gen0 = cmd->vk.dynamic_graphics_state.generation;

   /* 1. hk_primary_CmdBindVertexBuffers2 steady-state fast path (pSizes == NULL,
    *    pStrides == NULL). */
   VkDeviceSize off = 0x40;
   const uint32_t vb_gen0 = gfx->vertex_buffer_generation;
   hk_primary_CmdBindVertexBuffers2(hk_cmd_buffer_to_handle(cmd), 0, 1, &h_vb,
                                    &off, NULL, NULL);
   CHECK(gfx->vb[0].addr == vb_buf.vk.device_address + 0x40);
   CHECK(gfx->vb[0].range == 0x1000 - 0x40);
   CHECK((gfx->dirty & HK_DIRTY_VB) != 0);
   CHECK(gfx->vertex_buffer_generation == vb_gen0 + 1);
   CHECK(cmd->vk.dynamic_graphics_state.generation == dyn_gen0);

   /* With explicit pSizes and with VK_WHOLE_SIZE. */
   VkDeviceSize sz = 0x200;
   off = 0x80;
   hk_primary_CmdBindVertexBuffers2(hk_cmd_buffer_to_handle(cmd), 0, 1, &h_vb,
                                    &off, &sz, NULL);
   CHECK(gfx->vb[0].addr == vb_buf.vk.device_address + 0x80);
   CHECK(gfx->vb[0].range == 0x200);
   CHECK(cmd->vk.dynamic_graphics_state.generation == dyn_gen0);

   sz = VK_WHOLE_SIZE;
   off = 0x100;
   hk_primary_CmdBindVertexBuffers2(hk_cmd_buffer_to_handle(cmd), 0, 1, &h_vb,
                                    &off, &sz, NULL);
   CHECK(gfx->vb[0].addr == vb_buf.vk.device_address + 0x100);
   CHECK(gfx->vb[0].range == 0x1000 - 0x100);
   CHECK(cmd->vk.dynamic_graphics_state.generation == dyn_gen0);

   /* Slow fallback: pStrides != NULL updates vi_binding_strides and dyn state. */
   VkDeviceSize stride = 48;
   hk_primary_CmdBindVertexBuffers2(hk_cmd_buffer_to_handle(cmd), 0, 1, &h_vb,
                                    &off, NULL, &stride);
   CHECK(cmd->vk.dynamic_graphics_state.vi_binding_strides[0] == 48);
   CHECK(cmd->vk.dynamic_graphics_state.generation != dyn_gen0);
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);

   /* 2. AGX3D dynbuf_only_tail + padded 64B Ioto copy & capacity boundary. */
   f.pdev.dev.chip = AGX_CHIP_G18G;
   f.dev.dev.chip = AGX_CHIP_G18G;
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16,
                     (struct hk_addr_range){.addr = UINT64_C(0x5010000000),
                                            .range = 0x1000},
                     false);
   fast->indexed = false;
   fast->is_hal300 = true;
   fast->is_agx3d = true;
   fast->cached_cmd_mem = true;
   fast->dynbuf_bypass_ready = true;
   fast->dynbuf_range_count = 1;
   fast->dynbuf_reloc_count = 1;
   fast->dynbuf_ranges[0] = (struct hk_agx3_dynbuf_range_sync){
      .offset = 0,
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
      .size_halfs = 32,
      .range = 0,
   };
   fast->dynbuf_relocs[0] = (struct hk_agx3_dynbuf_ioto_reloc){
      .offset = 16,
      .short_mask = HK_IOTO_RELOC_AGX3D | HK_IOTO_RELOC_AGX3D_HI_16,
      .dest = {24, 0},
      .delta = 0,
   };
   fast->ioto_length = 48; /* non-64B-multiple: copy_len = 64 */
   memset(fast->ioto_bytes, 0, sizeof(fast->ioto_bytes));
   for (unsigned i = 0; i < fast->ioto_length; ++i)
      fast->ioto_bytes[i] = (uint8_t)(0xa0 + i);
   fast->vs_sync_template = true;
   fast->fs_root_reads = HK_ROOT_PROVEN_NO_UVS_INDEX;
   fast->fs_dynbuf_reads = 0;
   fast->fs_push_read_dwords = 0;
   f.cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES + 1;
   f.cs.sync.has_fs = true;
   f.cs.pass_merge_buf_reads_unsafe = true;

   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x60000100),
      .size = 4096,
   };
   gfx->g17p_ioto[0].loader_ranges[0].address = UINT64_C(0x60000000);
   gfx->dirty &= ~HK_DIRTY_VB;
   hk_root_mark_clean(desc);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));

   uint8_t *vdm0 = f.cs.current;
   const uint32_t ioto_cur0 = cmd->ioto.cursor;
   hk_primary_CmdDraw(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0);
   CHECK((size_t)((uint8_t *)f.cs.current - vdm0) ==
         AGX_VDM_STATE_UPDATE_LENGTH + 20);
   CHECK(cmd->ioto.cursor == ioto_cur0 + 48);
   CHECK(cmd->ioto.program_bytes == 48);
   uint32_t patched_lo = 0;
   uint16_t patched_hi = 0;
   memcpy(&patched_lo, f.ioto_map + ioto_cur0 + 16, sizeof(patched_lo));
   memcpy(&patched_hi, f.ioto_map + ioto_cur0 + 24, sizeof(patched_hi));
   CHECK(patched_lo == 0x60000100u && patched_hi == 0x0000u);
   /* Padding bytes [48..63] copied as zero from fast->ioto_bytes. */
   for (unsigned i = 48; i < 64; ++i)
      CHECK(f.ioto_map[ioto_cur0 + i] == 0);

   /* 3. Primary defer_cmd and secondary CB enqueue paths for draw/bind/push. */
   vk_cmd_queue_init(&cmd->vk.cmd_queue);
   test_vb_defer_calls = 0;
   test_vb_defer_should_defer = true;
   cmd->vk.defer_cmd = test_vb_defer_cmd;
   vdm0 = f.cs.current;
   hk_primary_CmdDraw(hk_cmd_buffer_to_handle(cmd), 3, 1, 0, 0);
   CHECK(test_vb_defer_calls == 1);
   CHECK(f.cs.current == vdm0);
   CHECK(!list_is_empty(&cmd->vk.cmd_queue.cmds));

   vk_cmd_queue_reset(&cmd->vk.cmd_queue);
   cmd->vk.defer_cmd = NULL;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   hk_primary_CmdBindVertexBuffers(hk_cmd_buffer_to_handle(cmd), 0, 1, &h_vb,
                                   &off);
   hk_primary_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                               vk_pipeline_layout_to_handle(&f.pl),
                               VK_SHADER_STAGE_VERTEX_BIT, 0, 4,
                               &(uint32_t){0x12345678u});
   hk_primary_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 3, 1, 0, 0, 0);
   CHECK(f.cs.current == vdm0);
   CHECK(!list_is_empty(&cmd->vk.cmd_queue.cmds));

   vk_cmd_queue_finish(&cmd->vk.cmd_queue);
   memset(&cmd->vk.cmd_queue, 0, sizeof(cmd->vk.cmd_queue));
   fixture_fini(&f);
   printf("PASS test_bind_vb2_fast_primary_dispatch_and_padded_ioto_leaf\n");
}

static void
test_push_constants_fast_4_to_32b_equivalence(void)
{
   struct test_fixture f_fast, f_ref;
   fixture_init(&f_fast);
   fixture_init(&f_ref);
   struct hk_cmd_buffer *cmd_f = &f_fast.cmd;
   struct hk_cmd_buffer *cmd_r = &f_ref.cmd;
   struct hk_descriptor_state *desc_f = &cmd_f->state.gfx.descriptors;
   struct hk_descriptor_state *desc_r = &cmd_r->state.gfx.descriptors;

   static const uint32_t sizes[] = {4, 8, 12, 16, 20, 24, 28, 32};
   for (unsigned si = 0; si < ARRAY_SIZE(sizes); ++si) {
      const uint32_t sz = sizes[si];
      const uint32_t dw_count = sz >> 2;
      const uint32_t offsets[] = {0, 4, 12, HK_MAX_PUSH_SIZE - sz};

      for (unsigned oi = 0; oi < ARRAY_SIZE(offsets); ++oi) {
         const uint32_t off = offsets[oi];
         const uint32_t first_dw = off >> 2;
         const uint64_t range_mask =
            ((UINT64_C(1) << dw_count) - 1) << first_dw;

         memset(desc_f->root.push, 0x3cu, HK_MAX_PUSH_SIZE);
         memset(desc_r->root.push, 0x3cu, HK_MAX_PUSH_SIZE);
         desc_f->push_written_dwords = 0;
         desc_r->push_written_dwords = 0;
         desc_f->generation = 100;
         desc_r->generation = 100;
         desc_f->root_value_gen = 100;
         desc_r->root_value_gen = 100;
         hk_root_mark_clean(desc_f);
         hk_root_mark_clean(desc_r);

         uint32_t vals[8];
         for (unsigned d = 0; d < dw_count; ++d)
            vals[d] = 0x10000000u + (si << 16) + (oi << 8) + d + 1u;

         /* Fast path (gfx-only) vs slow reference (gfx+compute forces
          * hk_cmd_push_constants_slow -> hk_push_constants_raw). */
         cmd_f->used_gfx = true;
         cmd_r->used_gfx = true;
         hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                             VK_SHADER_STAGE_VERTEX_BIT, off, sz, vals);
         hk_CmdPushConstants(
            hk_cmd_buffer_to_handle(cmd_r), VK_NULL_HANDLE,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, off, sz,
            vals);
         CHECK(cmd_r->used_gfx);
         CHECK(memcmp(desc_f->root.push, desc_r->root.push, HK_MAX_PUSH_SIZE) ==
               0);
         CHECK(desc_f->push_written_dwords == range_mask);
         CHECK(desc_f->push_written_dwords == desc_r->push_written_dwords);
         CHECK(desc_f->root_change.dirty_mask == HK_ROOT_DIRTY_PUSH);
         CHECK(desc_f->root_change.dirty_mask == desc_r->root_change.dirty_mask);
         CHECK(desc_f->root_change.push_dirty_dwords == range_mask);
         CHECK(desc_f->root_change.push_dirty_dwords ==
               desc_r->root_change.push_dirty_dwords);
         CHECK(desc_f->generation == desc_r->generation);
         CHECK(desc_f->root_value_gen == desc_r->root_value_gen);

         /* Identical re-push: no-op on both fast and slow paths. */
         hk_root_mark_clean(desc_f);
         hk_root_mark_clean(desc_r);
         hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                             VK_SHADER_STAGE_VERTEX_BIT, off, sz, vals);
         hk_CmdPushConstants(
            hk_cmd_buffer_to_handle(cmd_r), VK_NULL_HANDLE,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, off, sz,
            vals);
         CHECK(desc_f->root_change.dirty_mask == 0);
         CHECK(desc_f->generation == 101 && desc_r->generation == 101);

         /* Single-dword change at each position in [0, dw_count) + oscillation
          * 0 -> 1 -> 0. */
         for (unsigned d = 0; d < dw_count; ++d) {
            hk_root_mark_clean(desc_f);
            hk_root_mark_clean(desc_r);
            const uint32_t orig = vals[d];
            vals[d] ^= 0x80000001u;
            hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                                VK_SHADER_STAGE_FRAGMENT_BIT, off, sz, vals);
            hk_CmdPushConstants(
               hk_cmd_buffer_to_handle(cmd_r), VK_NULL_HANDLE,
               VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, off,
               sz, vals);
            CHECK(memcmp(desc_f->root.push, desc_r->root.push,
                         HK_MAX_PUSH_SIZE) == 0);
            CHECK(desc_f->root_change.push_dirty_dwords ==
                  BITFIELD64_BIT(first_dw + d));
            CHECK(desc_f->root_change.push_dirty_dwords ==
                  desc_r->root_change.push_dirty_dwords);
            CHECK(desc_f->generation == desc_r->generation);

            /* Oscillate back to original value. */
            hk_root_mark_clean(desc_f);
            hk_root_mark_clean(desc_r);
            vals[d] = orig;
            hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                                VK_SHADER_STAGE_VERTEX_BIT, off, sz, vals);
            hk_CmdPushConstants(
               hk_cmd_buffer_to_handle(cmd_r), VK_NULL_HANDLE,
               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, off,
               sz, vals);
            CHECK(memcmp(desc_f->root.push, desc_r->root.push,
                         HK_MAX_PUSH_SIZE) == 0);
            CHECK(desc_f->root_change.push_dirty_dwords ==
                  BITFIELD64_BIT(first_dw + d));
            CHECK(desc_f->generation == desc_r->generation);
         }
      }
   }

   /* Fallback edge cases: size == 0, size > 32 (36/64), unaligned offset/size,
    * out-of-bounds offset/size, stageFlags == 0, mixed gfx+compute stages. */
   cmd_f->used_gfx = true;
   cmd_f->used_cs = false;
   hk_root_mark_clean(desc_f);
   const uint32_t gen0 = desc_f->generation;
   const uint32_t dummy = 0xabcdef01u;
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, 0, &dummy);
   CHECK(desc_f->generation == gen0 && desc_f->root_change.dirty_mask == 0);

   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE, 0, 0, 4,
                       &dummy);
   CHECK(desc_f->generation == gen0 && desc_f->root_change.dirty_mask == 0);

   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT, HK_MAX_PUSH_SIZE, 4, &dummy);
   CHECK(desc_f->generation == gen0 && desc_f->root_change.dirty_mask == 0);

   uint32_t v36[9];
   for (unsigned i = 0; i < 9; ++i)
      v36[i] = 0x77000000u + i;
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(v36), v36);
   CHECK(desc_f->generation == gen0 + 1);
   CHECK(memcmp(desc_f->root.push, v36, sizeof(v36)) == 0);

   uint8_t unaligned[6] = {0xa1, 0xb2, 0xc3, 0xd4, 0xe5, 0xf6};
   hk_root_mark_clean(desc_f);
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT, 2, sizeof(unaligned),
                       unaligned);
   CHECK(memcmp(desc_f->root.push + 2, unaligned, sizeof(unaligned)) == 0);
   CHECK(desc_f->root_change.dirty_mask == HK_ROOT_DIRTY_PUSH);

   /* Mixed gfx + compute stage updates both gfx and cs descriptors. */
   const uint32_t v20[5] = {10, 20, 30, 40, 50};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd_f), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
                       40, sizeof(v20), v20);
   CHECK(cmd_f->used_cs);
   CHECK(memcmp(desc_f->root.push + 40, v20, sizeof(v20)) == 0);
   CHECK(memcmp(cmd_f->state.cs.descriptors.root.push + 40, v20, sizeof(v20)) ==
         0);

   fixture_fini(&f_fast);
   fixture_fini(&f_ref);
   printf("PASS test_push_constants_fast_4_to_32b_equivalence\n");
}

static void
test_cmd_draw_indexed_vb_push_combined_leaf(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17P,
                                         AGX_CHIP_G17S, AGX_CHIP_G18G};
   unsigned tight_ioto_ran = 0;
   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct test_fixture f_leaf, f_ref;
      fixture_init(&f_leaf);
      fixture_init(&f_ref);
      f_leaf.pdev.dev.chip = chips[ci];
      f_leaf.dev.dev.chip = chips[ci];
      f_ref.pdev.dev.chip = chips[ci];
      f_ref.dev.dev.chip = chips[ci];

      struct hk_cmd_buffer *cmd = &f_leaf.cmd;
      struct hk_cmd_buffer *ref = &f_ref.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_graphics_state *rgfx = &ref->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_agx3_direct_draw_fast *rfast = &rgfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f_leaf.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *rhw_vs = &f_ref.vs_api->variants[HK_VS_VARIANT_HW];

      struct hk_addr_range ib = {
         .addr = UINT64_C(0x5010000000),
         .range = 0x1000,
      };
      struct hk_addr_range vb0 = {
         .addr = UINT64_C(0x5020000000),
         .range = 4096,
      };
      struct hk_addr_range vb1 = {
         .addr = UINT64_C(0x5030000000),
         .range = 2048,
      };

      /* Initial state: 2 VB slots (base 16B + clamp 8B) + 20B push span. */
      struct hk_cmd_buffer *cmds[2] = {cmd, ref};
      struct test_fixture *fs[2] = {&f_leaf, &f_ref};
      struct hk_shader *vss[2] = {hw_vs, rhw_vs};
      for (unsigned k = 0; k < 2; ++k) {
         struct hk_graphics_state *g = &cmds[k]->state.gfx;
         struct hk_descriptor_state *d = &g->descriptors;
         struct hk_agx3_direct_draw_fast *fa = &g->direct_draw_fast;
         cmds[k]->used_gfx = true;
         g->index.buffer = ib;
         g->index.size = AGX_INDEX_SIZE_U16;
         g->vb[0] = vb0;
         d->root.draw.attrib_base[0] = vb0.addr;
         d->root.draw.attrib_base[1] = vb0.addr + 16;
         d->root.draw.attrib_clamps[0] = 127;
         d->root.draw.attrib_clamps[1] = 127;
         const uint32_t init_p[5] = {1, 2, 3, 4, 5};
         memcpy(d->root.push, init_p, sizeof(init_p));

         CHECK(hk_upload_usc_words(cmds[k], vss[k], &fs[k]->linked_vs) != 0);
         memset(fa, 0, sizeof(*fa));
         CHECK(hk_agx3_push_bypass_ioto_prepare(cmds[k], vss[k],
                                                &fs[k]->linked_vs, fa));
         CHECK(fa->push_bypass_ready && fa->vb_base_bypass_ready &&
               fa->vb_clamp_bypass_ready);
         CHECK(!fa->push_inline_imm && !fa->push_mixed_inline_imm);
         CHECK(fa->push_size_B == 20 && fa->vb_has_base_source &&
               fa->vb_has_clamp_source);

         arm_fast_for_test(fs[k], AGX_INDEX_SIZE_U16, ib, true);
         fa->indexed = true;
         fa->is_native_agx3 = agx_chip_native_agx3(chips[ci]);
         fa->is_hal300 = !fa->is_native_agx3;
         fa->is_agx3d = agx_chip_is_agx3d(chips[ci]);
         fa->cached_cmd_mem = (k == 0);
         fa->hw_vs = vss[k];
         fa->linked_vs = &fs[k]->linked_vs;
         fa->vb_attribs_read = BITFIELD_BIT(0) | BITFIELD_BIT(1);
         fa->vb_needs_unaligned_check = false;
         fa->vb_slot_count = 2;
         fa->vb_slots[0] = (struct hk_agx3_vb_slot){
            .offset = 0, .subtracted_B = 16, .stride = 32, .binding = 0,
            .stride_shift = 5, .valid = true,
         };
         fa->vb_slots[1] = (struct hk_agx3_vb_slot){
            .offset = 16, .subtracted_B = 32, .stride = 32, .binding = 0,
            .stride_shift = 5, .valid = true,
         };
         fa->fs_root_reads = 0;
         fa->vs_has_general_root = false;
         fs[k]->cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES + 1;
         fs[k]->cs.sync.has_fs = true;
         fs[k]->cs.pass_merge_buf_reads_unsafe = true;
         vk_dynamic_graphics_state_clear_dirty(
            &cmds[k]->vk.dynamic_graphics_state);
         fa->dyn_generation = cmds[k]->vk.dynamic_graphics_state.generation;
         hk_root_mark_clean(d);
      }

      /* 1. Combined VB rebind + 20B push constant -> Branch 4 leaf vs
       *    reference hk_agx3_try_fast_direct_draw_indexed() (cached_cmd_mem=0). */
      const uint32_t push1[5] = {0x11110001u, 0x22220002u, 0x33330003u,
                                 0x44440004u, 0x55550005u};
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
      hk_cmd_bind_vertex_buffer(ref, 0, vb1);
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push1), push1);
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(ref), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push1), push1);

      const uint32_t ioto_off0 =
         align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      const uint32_t ref_ioto_off0 =
         align(ref->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      const uint32_t main_off0 = cmd->uploader.main.offset;
      const uint32_t ref_main_off0 = ref->uploader.main.offset;
      uint8_t *vdm0 = f_leaf.cs.current;
      uint8_t *rvdm0 = f_ref.cs.current;

      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 18, 1, 6, 4, 0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(ref, 18, 1, 6, 4, 0));

      const size_t draw_sz = fast->is_hal300 ? 32 : 28;
      CHECK((size_t)((uint8_t *)f_leaf.cs.current - vdm0) ==
            AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
      CHECK((size_t)((uint8_t *)f_leaf.cs.current - vdm0) ==
            (size_t)((uint8_t *)f_ref.cs.current - rvdm0));
      CHECK(memcmp(vdm0, rvdm0, AGX_VDM_STATE_UPDATE_LENGTH + draw_sz) == 0);
      CHECK(cmd->ioto.cursor == ioto_off0 + fast->ioto_length);
      CHECK(cmd->ioto.cursor == ref->ioto.cursor);
      CHECK(memcmp(cmd->ioto.map + ioto_off0, ref->ioto.map + ref_ioto_off0,
                   fast->ioto_length) == 0);
      CHECK(cmd->uploader.main.offset > main_off0);
      CHECK(cmd->uploader.main.offset == ref->uploader.main.offset);
      CHECK(memcmp(cmd->uploader.main.map + main_off0,
                   ref->uploader.main.map + ref_main_off0,
                   cmd->uploader.main.offset - main_off0) == 0);
      CHECK(desc->root.draw.attrib_base[0] == vb1.addr);
      CHECK(desc->root.draw.attrib_base[1] == vb1.addr + 16);
      CHECK(desc->root.draw.attrib_clamps[0] == (2048u - 16u) / 32u);
      CHECK(desc->root.draw.attrib_clamps[1] == (2048u - 32u) / 32u);
      CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
      CHECK(desc->root_change.bypass_launched);

      /* 2. Template-sync sequence: Draw 1 wrote VB1 + push1 (dirty
       *    mask has PUSH | VB_BASE | VB_CLAMP, bypass_launched == true). Now
       *    rebind ONLY VB1_same_range (same range so clamp is UNCHANGED, only
       *    vb_base_changed == true, bypass_launched stays true!). The leaf
       *    must patch ONLY vb_base and preserve BOTH push1 and unchanged clamp
       *    from fast->ioto_bytes. */
      struct hk_addr_range vb1_same_range = {
         .addr = UINT64_C(0x5034000000),
         .range = vb1.range,
      };
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1_same_range);
      hk_cmd_bind_vertex_buffer(ref, 0, vb1_same_range);
      CHECK(desc->root_change.bypass_launched);
      CHECK((desc->root_change.dirty_mask & HK_ROOT_DIRTY_PUSH) != 0);

      const uint32_t ioto_sync =
         align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      const uint32_t ref_ioto_sync =
         align(ref->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      const uint32_t main_sync = cmd->uploader.main.offset;
      vdm0 = f_leaf.cs.current;
      rvdm0 = f_ref.cs.current;
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 15, 1, 0, 0, 0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(ref, 15, 1, 0, 0, 0));
      CHECK((size_t)((uint8_t *)f_leaf.cs.current - vdm0) ==
            AGX_VDM_STATE_UPDATE_LENGTH + draw_sz);
      CHECK(memcmp(vdm0, rvdm0, AGX_VDM_STATE_UPDATE_LENGTH + draw_sz) == 0);
      CHECK(memcmp(cmd->ioto.map + ioto_sync, ref->ioto.map + ref_ioto_sync,
                   fast->ioto_length) == 0);
      CHECK(cmd->uploader.main.offset == ref->uploader.main.offset);
      CHECK(memcmp(cmd->uploader.main.map + main_sync,
                   ref->uploader.main.map + main_sync,
                   cmd->uploader.main.offset - main_sync) == 0);
      CHECK(desc->root.draw.attrib_base[0] == vb1_same_range.addr);
      CHECK(desc->root.draw.attrib_base[1] == vb1_same_range.addr + 16);
      CHECK(desc->root.draw.attrib_clamps[0] == (2048u - 16u) / 32u);
      CHECK((gfx->dirty & HK_DIRTY_VB) == 0);

      /* 3. Sticky dirty_mask == (PUSH | VB_BASE | VB_CLAMP) with vb_dirty == 0:
       *    subsequent 20B push-only draw still hits Branch 4 cleanly, retains
       *    vb1_same_range base & clamp, and matches reference byte-for-byte! */
      const uint32_t push2[5] = {0xaaaa0001u, 0xbbbb0002u, 0xcccc0003u,
                                 0xdddd0004u, 0xeeee0005u};
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push2), push2);
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(ref), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push2), push2);
      CHECK(desc->root_change.dirty_mask ==
            (HK_ROOT_DIRTY_PUSH | HK_ROOT_DIRTY_VB_BASE |
             HK_ROOT_DIRTY_VB_CLAMP));
      CHECK(!desc->root_change.bypass_launched);

      const uint32_t ioto_off1 =
         align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      const uint32_t main_off1 = cmd->uploader.main.offset;
      vdm0 = f_leaf.cs.current;
      rvdm0 = f_ref.cs.current;

      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 24, 1, 0, 0, 0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(ref, 24, 1, 0, 0, 0));
      CHECK(memcmp(vdm0, rvdm0, AGX_VDM_STATE_UPDATE_LENGTH + draw_sz) == 0);
      CHECK(memcmp(cmd->ioto.map + ioto_off1, ref->ioto.map + ioto_off1,
                   fast->ioto_length) == 0);
      CHECK(cmd->uploader.main.offset == ref->uploader.main.offset);
      CHECK(memcmp(cmd->uploader.main.map + main_off1,
                   ref->uploader.main.map + main_off1,
                   cmd->uploader.main.offset - main_off1) == 0);

      /* 4. Redundant VB rebind with identical address/range and no push change:
       *    clears HK_DIRTY_VB without emitting Ioto or VDM state update. */
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1_same_range);
      const uint32_t ioto_noop = cmd->ioto.cursor;
      const uint32_t main_noop = cmd->uploader.main.offset;
      vdm0 = f_leaf.cs.current;
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0, 0);
      CHECK((size_t)((uint8_t *)f_leaf.cs.current - vdm0) == draw_sz);
      CHECK(cmd->ioto.cursor == ioto_noop);
      CHECK(cmd->uploader.main.offset == main_noop);
      CHECK((gfx->dirty & HK_DIRTY_VB) == 0);

      /* 5. Direct leaf decline + clean fallback parity driven through
       *    hk_CmdDrawIndexed() and hk_CmdDrawMultiIndexedEXT():
       *    When ioto_length is non-64B-aligned and arena->capacity fits
       *    ioto_length but NOT align(ioto_length, 64), hk_agx3_fast_leaf_vb_push
       *    declines atomically without mutating up->offset / desc->root.draw /
       *    HK_DIRTY_VB, and fallback_tail completes identically to ref. */
      struct hk_addr_range vb_fb = {
         .addr = UINT64_C(0x5038000000),
         .range = 1536,
      };
      const uint32_t push_fb[5] = {0x10u, 0x20u, 0x30u, 0x40u, 0x50u};
      if ((fast->ioto_length & 63u) != 0) {
         tight_ioto_ran++;
         hk_cmd_bind_vertex_buffer(cmd, 0, vb_fb);
         hk_cmd_bind_vertex_buffer(ref, 0, vb_fb);
         hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                             VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push_fb),
                             push_fb);
         hk_CmdPushConstants(hk_cmd_buffer_to_handle(ref), VK_NULL_HANDLE,
                             VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push_fb),
                             push_fb);
         const uint32_t saved_ioto_cap = cmd->ioto.capacity;
         const uint32_t tight_off =
            align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
         cmd->ioto.capacity = tight_off + fast->ioto_length;
         vdm0 = f_leaf.cs.current;
         rvdm0 = f_ref.cs.current;
         hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 9, 1, 0, 0, 0);
         CHECK(hk_agx3_try_fast_direct_draw_indexed(ref, 9, 1, 0, 0, 0));
         cmd->ioto.capacity = saved_ioto_cap;
         CHECK(memcmp(vdm0, rvdm0, AGX_VDM_STATE_UPDATE_LENGTH + draw_sz) == 0);
         CHECK(cmd->ioto.cursor == ref->ioto.cursor);
         CHECK(memcmp(cmd->ioto.map + tight_off, ref->ioto.map + tight_off,
                      fast->ioto_length) == 0);
         CHECK(cmd->uploader.main.offset == ref->uploader.main.offset);
         CHECK(desc->root.draw.attrib_base[0] == vb_fb.addr);
         CHECK((gfx->dirty & HK_DIRTY_VB) == 0);

         /* Same leaf decline -> fallback via hk_CmdDrawMultiIndexedEXT(). */
         struct hk_addr_range vb_fb2 = {
            .addr = UINT64_C(0x503c000000),
            .range = 1024,
         };
         const uint32_t push_fb2[5] = {0x60u, 0x70u, 0x80u, 0x90u, 0xa0u};
         hk_cmd_bind_vertex_buffer(cmd, 0, vb_fb2);
         hk_cmd_bind_vertex_buffer(ref, 0, vb_fb2);
         hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                             VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push_fb2),
                             push_fb2);
         hk_CmdPushConstants(hk_cmd_buffer_to_handle(ref), VK_NULL_HANDLE,
                             VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push_fb2),
                             push_fb2);
         const uint32_t tight_off2 =
            align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
         cmd->ioto.capacity = tight_off2 + fast->ioto_length;
         const VkMultiDrawIndexedInfoEXT md_fb = {
            .firstIndex = 0, .indexCount = 6, .vertexOffset = 0};
         vdm0 = f_leaf.cs.current;
         rvdm0 = f_ref.cs.current;
         hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 1, &md_fb, 1,
                                   0, sizeof(md_fb), NULL);
         CHECK(hk_agx3_try_fast_direct_draw_indexed(ref, 6, 1, 0, 0, 0));
         cmd->ioto.capacity = saved_ioto_cap;
         CHECK(memcmp(vdm0, rvdm0, AGX_VDM_STATE_UPDATE_LENGTH + draw_sz) == 0);
         CHECK(cmd->ioto.cursor == ref->ioto.cursor);
         CHECK(memcmp(cmd->ioto.map + tight_off2, ref->ioto.map + tight_off2,
                      fast->ioto_length) == 0);
         CHECK(cmd->uploader.main.offset == ref->uploader.main.offset);
         CHECK(desc->root.draw.attrib_base[0] == vb_fb2.addr);
      }

      /* 6. Contrasting negative / rollback checks:
       *    (a) FS reads VERTEX_INPUT -> declines cleanly without mutating.
       *    (b) General-root VS reads VERTEX_INPUT -> declines cleanly.
       *    (c) Main uploader exhausted -> atomic rollback of up->offset,
       *        ioto.cursor, attrib_base/clamps, and HK_DIRTY_VB.
       *    (d) Ioto arena exhausted -> atomic rollback.
       *    (e) Non-fitting short_mask reloc -> atomic rollback. */
      const uint64_t prev_base0 = desc->root.draw.attrib_base[0];
      struct hk_addr_range vb2 = {
         .addr = UINT64_C(0x5040000000),
         .range = 1024,
      };
      const uint32_t push3[5] = {9, 8, 7, 6, 5};
      hk_cmd_bind_vertex_buffer(cmd, 0, vb2);
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push3), push3);

      const uint32_t saved_ioto = cmd->ioto.cursor;
      const uint32_t saved_main = cmd->uploader.main.offset;
      uint8_t *saved_vdm = f_leaf.cs.current;
      fast->desc_rebind_ready = false;

      fast->fs_root_reads = HK_ROOT_READS_VERTEX_INPUT;
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 0, 0, 0));
      CHECK(cmd->ioto.cursor == saved_ioto &&
            cmd->uploader.main.offset == saved_main &&
            f_leaf.cs.current == saved_vdm &&
            desc->root.draw.attrib_base[0] == prev_base0 &&
            (gfx->dirty & HK_DIRTY_VB) != 0);
      fast->fs_root_reads = 0;

      fast->vs_has_general_root = true;
      fast->vs_root_reads = HK_ROOT_READS_VERTEX_INPUT;
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 0, 0, 0));
      CHECK(cmd->ioto.cursor == saved_ioto &&
            cmd->uploader.main.offset == saved_main &&
            desc->root.draw.attrib_base[0] == prev_base0);
      fast->vs_has_general_root = false;
      fast->vs_root_reads = 0;

      /* Uploader exhaustion -> atomic rollback directly on the leaf. */
      const uint32_t saved_cap = cmd->uploader.main.capacity;
      cmd->uploader.main.capacity = cmd->uploader.main.offset + 8;
      uint8_t *leaf_out = f_leaf.cs.current;
      CHECK(!hk_agx3_fast_leaf_vb_push(cmd, &f_leaf.cs, fast, true, &leaf_out));
      CHECK(leaf_out == saved_vdm &&
            cmd->ioto.cursor == saved_ioto &&
            cmd->uploader.main.offset == saved_main &&
            desc->root.draw.attrib_base[0] == prev_base0 &&
            (gfx->dirty & HK_DIRTY_VB) != 0 &&
            !desc->root_change.bypass_launched);
      cmd->uploader.main.capacity = saved_cap;

      /* Ioto arena exhaustion -> atomic rollback directly on the leaf. */
      const uint32_t saved_arena_cap = cmd->ioto.capacity;
      cmd->ioto.capacity = cmd->ioto.cursor;
      leaf_out = f_leaf.cs.current;
      CHECK(!hk_agx3_fast_leaf_vb_push(cmd, &f_leaf.cs, fast, true, &leaf_out));
      CHECK(leaf_out == saved_vdm &&
            cmd->ioto.cursor == saved_ioto &&
            cmd->uploader.main.offset == saved_main &&
            desc->root.draw.attrib_base[0] == prev_base0 &&
            (gfx->dirty & HK_DIRTY_VB) != 0 &&
            !desc->root_change.bypass_launched);
      cmd->ioto.capacity = saved_arena_cap;

      /* Reloc overflow (>= 48-bit / short-hi >= 128) -> atomic rollback
       * directly on the leaf. */
      if (fast->push_reloc_count > 0) {
         const uint8_t saved_mask = fast->push_relocs[0].short_mask;
         const uint64_t saved_base = cmd->uploader.main.base;
         fast->push_relocs[0].short_mask = 2; /* short-hi: requires hi < 128 */
         cmd->uploader.main.base = UINT64_C(0x8000000000); /* hi == 128 */
         leaf_out = f_leaf.cs.current;
         CHECK(!hk_agx3_fast_leaf_vb_push(cmd, &f_leaf.cs, fast, true,
                                          &leaf_out));
         CHECK(leaf_out == saved_vdm &&
               cmd->ioto.cursor == saved_ioto &&
               cmd->uploader.main.offset == saved_main &&
               desc->root.draw.attrib_base[0] == prev_base0 &&
               (gfx->dirty & HK_DIRTY_VB) != 0 &&
               !desc->root_change.bypass_launched);
         fast->push_relocs[0].short_mask = saved_mask;
         cmd->uploader.main.base = saved_base;
      }

      /* Non-indexed hk_CmdDraw combined VB + 20B push parity check (reset
       * bypass_fail_streak raised by the negative checks above so cmd actually
       * executes hk_cmd_draw_fast_vb_push_tail while ref has cached_cmd_mem ==
       * false and takes hk_agx3_fast_direct_draw_bypass). */
      fast->bypass_fail_streak = 0;
      fast->bypass_fail_streak2 = 0;
      rfast->bypass_fail_streak = 0;
      rfast->bypass_fail_streak2 = 0;
      fast->indexed = false;
      rfast->indexed = false;
      hk_cmd_bind_vertex_buffer(ref, 0, vb2);
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(ref), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push3), push3);
      vdm0 = f_leaf.cs.current;
      rvdm0 = f_ref.cs.current;
      const uint32_t ioto_nonidx =
         align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      const uint32_t ref_ioto_nonidx =
         align(ref->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      hk_CmdDraw(hk_cmd_buffer_to_handle(cmd), 12, 1, 0, 0);
      hk_CmdDraw(hk_cmd_buffer_to_handle(ref), 12, 1, 0, 0);
      const size_t nonidx_sz = fast->is_hal300 ? 20 : 16;
      CHECK((size_t)((uint8_t *)f_leaf.cs.current - vdm0) ==
            AGX_VDM_STATE_UPDATE_LENGTH + nonidx_sz);
      CHECK(memcmp(vdm0, rvdm0, AGX_VDM_STATE_UPDATE_LENGTH + nonidx_sz) == 0);
      CHECK(cmd->ioto.cursor == ioto_nonidx + fast->ioto_length);
      CHECK(memcmp(cmd->ioto.map + ioto_nonidx,
                   ref->ioto.map + ref_ioto_nonidx, fast->ioto_length) == 0);
      CHECK(desc->root.draw.attrib_base[0] == vb2.addr);
      CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
      CHECK(fast->bypass_fail_streak == 0 && fast->bypass_fail_streak2 == 0);

      fixture_fini(&f_leaf);
      fixture_fini(&f_ref);
   }
   CHECK(tight_ioto_ran > 0);

   /* 5. AGX3D mixed-inline (vb_base_inline_imm + push_mixed_inline_imm):
    *    combined VB + 16B push on hk_CmdDrawIndexed allocates 0 bytes in
    *    uploader.main while patching both VB VA and push dwords inline. */
   {
      struct test_fixture f;
      fixture_init(&f);
      f.pdev.dev.chip = AGX_CHIP_G18G;
      f.dev.dev.chip = AGX_CHIP_G18G;
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

      hw_vs->info.vs.attribs_read = BITFIELD_BIT(0);
      BITSET_ZERO(hw_vs->info.vs.attrib_components_read);
      BITSET_SET_RANGE(hw_vs->info.vs.attrib_components_read, 0, 3);
      hw_vs->info.vs.use_prolog = false;
      hw_vs->b.info.agx3_uniform_halfs_valid = true;
      memset(hw_vs->b.info.agx3_uniform_halfs, 0,
             sizeof(hw_vs->b.info.agx3_uniform_halfs));
      const unsigned base_u = AGX_ABI_VUNI_VBO_BASE(0);
      for (unsigned u = base_u; u < base_u + 4u; ++u)
         hw_vs->b.info.agx3_uniform_halfs[u / 64u] |= BITFIELD64_BIT(u % 64u);
      hw_vs->b.info.agx3_uniform_dma_count = 2;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 40,
         .halfs = 8,
      };
      hw_vs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .descriptor_B = hk_root_descriptor_offset(dynamic_buffers[0]),
         .offset_B = 0,
         .dest = 24,
         .halfs = 16,
      };
      struct hk_addr_range ib = {.addr = UINT64_C(0x5010000000), .range = 4096};
      cmd->used_gfx = true;
      gfx->index.buffer = ib;
      gfx->index.size = AGX_INDEX_SIZE_U16;
      desc->root.draw.attrib_base[0] = UINT64_C(0x5000100000);
      desc->root.draw.attrib_clamps[0] = 31;
      desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
         .base_addr = UINT64_C(0x5000200000), .size = 256};
      desc->dynamic_buffer_end = 2;
      CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
      memset(fast, 0, sizeof(*fast));
      CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
      CHECK(fast->vb_base_inline_imm && fast->push_mixed_inline_imm);

      arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib, true);
      fast->indexed = true;
      fast->is_hal300 = true;
      fast->is_native_agx3 = false;
      fast->is_agx3d = true;
      fast->cached_cmd_mem = true;
      fast->hw_vs = hw_vs;
      fast->linked_vs = &f.linked_vs;
      fast->vb_attribs_read = BITFIELD_BIT(0);
      fast->vb_needs_unaligned_check = false;
      fast->vb_slot_count = 1;
      fast->vb_slots[0] = (struct hk_agx3_vb_slot){
         .offset = 0, .subtracted_B = 16, .stride = 32, .binding = 0,
         .stride_shift = 5, .valid = true};
      fast->fs_root_reads = 0;
      fast->vs_has_general_root = false;
      f.cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES + 1;
      f.cs.sync.has_fs = true;
      f.cs.pass_merge_buf_reads_unsafe = true;
      vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
      fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
      hk_root_mark_clean(desc);

      const uint32_t main_off0 = cmd->uploader.main.offset;
      hk_cmd_bind_vertex_buffer(
         cmd, 0,
         (struct hk_addr_range){.addr = UINT64_C(0x5076543210), .range = 1024});
      const uint32_t p16[4] = {0x12345678u, 0x9abcdef0u, 0x0fedcba9u,
                               0x87654321u};
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(p16), p16);
      const uint32_t ioto_off =
         align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0, 0);
      CHECK(cmd->uploader.main.offset == main_off0);
      CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x5076543210));
      uint32_t patched_lo = 0;
      uint16_t patched_hi = 0;
      memcpy(&patched_lo,
             cmd->ioto.map + ioto_off + fast->vb_base_relocs[0].offset,
             sizeof(patched_lo));
      memcpy(&patched_hi,
             cmd->ioto.map + ioto_off + (uint16_t)fast->vb_base_relocs[0].dest[0],
             sizeof(patched_hi));
      CHECK(patched_lo == 0x76543210u && patched_hi == 0x0050u);
      for (unsigned i = 0; i < 4; ++i) {
         uint32_t got = 0;
         memcpy(&got,
                cmd->ioto.map + ioto_off + fast->push_inline_offset[i],
                sizeof(got));
         CHECK(got == p16[i]);
      }

      /* Mixed-inline template-sync sequence:
       * Rebind ONLY VB with same range -> leaf patches ONLY inline VB VA while
       * preserving all 4 inline push dwords p16[] from fast->ioto_bytes; then
       * update ONLY push p16_2[] -> leaf preserves VB VA from template! */
      hk_cmd_bind_vertex_buffer(
         cmd, 0,
         (struct hk_addr_range){.addr = UINT64_C(0x5088776655), .range = 1024});
      CHECK(desc->root_change.bypass_launched);
      const uint32_t ioto_off2 =
         align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0, 0);
      CHECK(cmd->uploader.main.offset == main_off0);
      memcpy(&patched_lo,
             cmd->ioto.map + ioto_off2 + fast->vb_base_relocs[0].offset,
             sizeof(patched_lo));
      memcpy(&patched_hi,
             cmd->ioto.map + ioto_off2 +
                (uint16_t)fast->vb_base_relocs[0].dest[0],
             sizeof(patched_hi));
      CHECK(patched_lo == 0x88776655u && patched_hi == 0x0050u);
      for (unsigned i = 0; i < 4; ++i) {
         uint32_t got = 0;
         memcpy(&got,
                cmd->ioto.map + ioto_off2 + fast->push_inline_offset[i],
                sizeof(got));
         CHECK(got == p16[i]);
      }

      const uint32_t p16_2[4] = {0xaa11bb22u, 0xcc33dd44u, 0xee55ff66u,
                                 0x77889900u};
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(p16_2), p16_2);
      const uint32_t ioto_off3 =
         align(cmd->ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(cmd), 6, 1, 0, 0, 0);
      CHECK(cmd->uploader.main.offset == main_off0);
      memcpy(&patched_lo,
             cmd->ioto.map + ioto_off3 + fast->vb_base_relocs[0].offset,
             sizeof(patched_lo));
      memcpy(&patched_hi,
             cmd->ioto.map + ioto_off3 +
                (uint16_t)fast->vb_base_relocs[0].dest[0],
             sizeof(patched_hi));
      CHECK(patched_lo == 0x88776655u && patched_hi == 0x0050u);
      for (unsigned i = 0; i < 4; ++i) {
         uint32_t got = 0;
         memcpy(&got,
                cmd->ioto.map + ioto_off3 + fast->push_inline_offset[i],
                sizeof(got));
         CHECK(got == p16_2[i]);
      }

      fixture_fini(&f);
   }
   printf("PASS test_cmd_draw_indexed_vb_push_combined_leaf\n");
}

static void
test_cmd_draw_multi_indexed_elem0_fast_bypass(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17P,
                                         AGX_CHIP_G17S, AGX_CHIP_G18G};
   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct test_fixture f, f_ref;
      fixture_init(&f);
      fixture_init(&f_ref);
      f.pdev.dev.chip = chips[ci];
      f.dev.dev.chip = chips[ci];
      f_ref.pdev.dev.chip = chips[ci];
      f_ref.dev.dev.chip = chips[ci];

      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_cmd_buffer *ref = &f_ref.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

      struct hk_addr_range ib = {
         .addr = UINT64_C(0x5010000000),
         .range = 0x1000,
      };
      struct hk_addr_range vb0 = {
         .addr = UINT64_C(0x5020000000),
         .range = 4096,
      };
      struct hk_addr_range vb1 = {
         .addr = UINT64_C(0x5030000000),
         .range = 2048,
      };

      struct hk_cmd_buffer *cmds[2] = {cmd, ref};
      struct test_fixture *fs[2] = {&f, &f_ref};
      for (unsigned k = 0; k < 2; ++k) {
         struct hk_graphics_state *g = &cmds[k]->state.gfx;
         struct hk_descriptor_state *d = &g->descriptors;
         struct hk_agx3_direct_draw_fast *fa = &g->direct_draw_fast;
         struct hk_shader *vs = &fs[k]->vs_api->variants[HK_VS_VARIANT_HW];
         cmds[k]->used_gfx = true;
         g->index.buffer = ib;
         g->index.size = AGX_INDEX_SIZE_U16;
         g->vb[0] = vb0;
         d->root.draw.attrib_base[0] = vb0.addr;
         d->root.draw.attrib_base[1] = vb0.addr + 16;
         d->root.draw.attrib_clamps[0] = 127;
         d->root.draw.attrib_clamps[1] = 127;
         CHECK(hk_upload_usc_words(cmds[k], vs, &fs[k]->linked_vs) != 0);
         memset(fa, 0, sizeof(*fa));
         CHECK(hk_agx3_push_bypass_ioto_prepare(cmds[k], vs, &fs[k]->linked_vs,
                                                fa));
         arm_fast_for_test(fs[k], AGX_INDEX_SIZE_U16, ib, true);
         fa->indexed = true;
         fa->is_native_agx3 = agx_chip_native_agx3(chips[ci]);
         fa->is_hal300 = !fa->is_native_agx3;
         fa->is_agx3d = agx_chip_is_agx3d(chips[ci]);
         fa->cached_cmd_mem = true;
         fa->hw_vs = vs;
         fa->linked_vs = &fs[k]->linked_vs;
         fa->vb_attribs_read = BITFIELD_BIT(0) | BITFIELD_BIT(1);
         fa->vb_needs_unaligned_check = false;
         fa->vb_slot_count = 2;
         fa->vb_slots[0] = (struct hk_agx3_vb_slot){
            .offset = 0, .subtracted_B = 16, .stride = 32, .binding = 0,
            .stride_shift = 5, .valid = true,
         };
         fa->vb_slots[1] = (struct hk_agx3_vb_slot){
            .offset = 16, .subtracted_B = 32, .stride = 32, .binding = 0,
            .stride_shift = 5, .valid = true,
         };
         fa->fs_root_reads = 0;
         fa->vs_has_general_root = false;
         fs[k]->cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES + 1;
         fs[k]->cs.sync.has_fs = true;
         fs[k]->cs.pass_merge_buf_reads_unsafe = true;
         vk_dynamic_graphics_state_clear_dirty(
            &cmds[k]->vk.dynamic_graphics_state);
         fa->dyn_generation = cmds[k]->vk.dynamic_graphics_state.generation;
         hk_root_mark_clean(d);
      }

      const size_t draw_sz = fast->is_hal300 ? 32 : 28;

      /* 1. drawCount == 0 and instanceCount == 0 are strict no-ops (NULL safe). */
      uint8_t *vdm0 = f.cs.current;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 0, NULL, 1, 0,
                                sizeof(VkMultiDrawIndexedInfoEXT), NULL);
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 4, NULL, 0, 0,
                                sizeof(VkMultiDrawIndexedInfoEXT), NULL);
      CHECK(f.cs.current == vdm0);

      /* 2. drawCount == 1 clean elem-0 fast bypass with pVertexOffset == NULL
       *    and with explicit pVertexOffset override. */
      const VkMultiDrawIndexedInfoEXT one = {
         .firstIndex = 6, .indexCount = 12, .vertexOffset = 5};
      vdm0 = f.cs.current;
      uint8_t *rvdm0 = f_ref.cs.current;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 1, &one, 1, 0,
                                sizeof(one), NULL);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(ref), 12, 1, 6, 5, 0);
      CHECK((size_t)((uint8_t *)f.cs.current - vdm0) == draw_sz);
      CHECK(memcmp(vdm0, rvdm0, draw_sz) == 0);

      const int32_t voff_override = -7;
      vdm0 = f.cs.current;
      rvdm0 = f_ref.cs.current;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 1, &one, 1, 0,
                                sizeof(one), &voff_override);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(ref), 12, 1, 6, -7, 0);
      CHECK((size_t)((uint8_t *)f.cs.current - vdm0) == draw_sz);
      CHECK(memcmp(vdm0, rvdm0, draw_sz) == 0);

      /* 3. Multi-draw (drawCount == 4) with custom stride, elem 1 zero-count,
       *    and combined vb_dirty + 20B push before elem 0:
       *    emits 1 VDM state update + 3 draw records, matching reference
       *    sequence of individual hk_CmdDrawIndexed calls byte-for-byte. */
      struct padded_mdi {
         VkMultiDrawIndexedInfoEXT info;
         uint32_t pad[3];
      };
      const struct padded_mdi batch[4] = {
         {.info = {.firstIndex = 0, .indexCount = 6, .vertexOffset = 1}},
         {.info = {.firstIndex = 6, .indexCount = 0, .vertexOffset = 2}},
         {.info = {.firstIndex = 12, .indexCount = 18, .vertexOffset = -3}},
         {.info = {.firstIndex = 30, .indexCount = 12, .vertexOffset = 9}},
      };
      const uint32_t push20[5] = {0x101u, 0x202u, 0x303u, 0x404u, 0x505u};
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
      hk_cmd_bind_vertex_buffer(ref, 0, vb1);
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push20),
                          push20);
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(ref), VK_NULL_HANDLE,
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push20),
                          push20);

      vdm0 = f.cs.current;
      rvdm0 = f_ref.cs.current;
      const uint32_t ioto0 = cmd->ioto.cursor;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 4, &batch[0].info,
                                1, 0, sizeof(struct padded_mdi), NULL);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(ref), 6, 1, 0, 1, 0);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(ref), 18, 1, 12, -3, 0);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(ref), 12, 1, 30, 9, 0);

      const size_t expected_vdm = AGX_VDM_STATE_UPDATE_LENGTH + 3 * draw_sz;
      CHECK((size_t)((uint8_t *)f.cs.current - vdm0) == expected_vdm);
      CHECK((size_t)((uint8_t *)f_ref.cs.current - rvdm0) == expected_vdm);
      CHECK(memcmp(vdm0, rvdm0, expected_vdm) == 0);
      CHECK(cmd->ioto.cursor ==
            align(ioto0, HK_IOTO_PROGRAM_ALIGNMENT) + fast->ioto_length);
      CHECK(desc->root.draw.attrib_base[0] == vb1.addr);
      CHECK((gfx->dirty & HK_DIRTY_VB) == 0);

      /* 4. elem0.indexCount == 0 with non-zero elem1 falls cleanly into the
       *    loop and emits elem1 without mutating state on elem0. */
      const VkMultiDrawIndexedInfoEXT skip0[2] = {
         {.firstIndex = 0, .indexCount = 0, .vertexOffset = 0},
         {.firstIndex = 4, .indexCount = 6, .vertexOffset = 2},
      };
      vdm0 = f.cs.current;
      rvdm0 = f_ref.cs.current;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 2, skip0, 1, 0,
                                sizeof(skip0[0]), NULL);
      hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(ref), 6, 1, 4, 2, 0);
      CHECK((size_t)((uint8_t *)f.cs.current - vdm0) == draw_sz);
      CHECK(memcmp(vdm0, rvdm0, draw_sz) == 0);

      /* 5. All zero indexCounts emits nothing and does not flush FS2CS. */
      const VkMultiDrawIndexedInfoEXT all_zero[2] = {
         {.firstIndex = 0, .indexCount = 0, .vertexOffset = 0},
         {.firstIndex = 4, .indexCount = 0, .vertexOffset = 0},
      };
      vdm0 = f.cs.current;
      cmd->state.fs2cs.pending = true;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 2, all_zero, 1, 0,
                                sizeof(all_zero[0]), NULL);
      CHECK(f.cs.current == vdm0);
      CHECK(cmd->state.fs2cs.pending);
      cmd->state.fs2cs.pending = false;

      /* 6. Mid-array rest break & elem-0 fallback -> elem-1+ fast success
       *    under uses_base_param == true:
       *    Configure draw_params_ready = true (with 0 relocs so bypass writes
       *    draw_params without needing an extra shader span) and verify:
       *    (a) elems 0..1 match last_base_vertex (1) -> elem-0 fast leaf + rest,
       *        elem 2 changes vertexOffset to 5 -> breaks rest at i=2, loop
       *        handles i=2 via hk_agx3_try_fast_direct_draw_indexed, rest
       *        handles elem 3 (voff=5)!
       *    (b) elem 0 changes vertexOffset to 9 -> declines elem-0 fast leaf,
       *        loop handles elem 0 via hk_agx3_try_fast_direct_draw_indexed,
       *        rest handles elems 1..2 (voff=9)! */
      struct hk_agx3_direct_draw_fast *rfast = &ref->state.gfx.direct_draw_fast;
      fast->uses_base_param = true;
      fast->draw_params_ready = true;
      fast->draw_params_reloc_count = 0;
      fast->last_base_vertex = 1;
      fast->last_base_instance = 0;
      rfast->uses_base_param = true;
      rfast->draw_params_ready = true;
      rfast->draw_params_reloc_count = 0;
      rfast->last_base_vertex = 1;
      rfast->last_base_instance = 0;

      const VkMultiDrawIndexedInfoEXT mid_break[4] = {
         {.firstIndex = 0, .indexCount = 6, .vertexOffset = 1},
         {.firstIndex = 6, .indexCount = 6, .vertexOffset = 1},
         {.firstIndex = 12, .indexCount = 6, .vertexOffset = 5},
         {.firstIndex = 18, .indexCount = 6, .vertexOffset = 5},
      };
      vdm0 = f.cs.current;
      rvdm0 = f_ref.cs.current;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 4, mid_break, 1,
                                0, sizeof(mid_break[0]), NULL);
      for (unsigned k = 0; k < 4; ++k)
         hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(ref),
                           mid_break[k].indexCount, 1, mid_break[k].firstIndex,
                           mid_break[k].vertexOffset, 0);
      const size_t mid_len = (size_t)((uint8_t *)f.cs.current - vdm0);
      CHECK(mid_len == (size_t)((uint8_t *)f_ref.cs.current - rvdm0));
      CHECK(mid_len == AGX_VDM_STATE_UPDATE_LENGTH + 4 * draw_sz);
      CHECK(memcmp(vdm0, rvdm0, mid_len) == 0);
      CHECK(fast->last_base_vertex == 5);

      const VkMultiDrawIndexedInfoEXT elem0_fb[3] = {
         {.firstIndex = 0, .indexCount = 6, .vertexOffset = 9},
         {.firstIndex = 6, .indexCount = 6, .vertexOffset = 9},
         {.firstIndex = 12, .indexCount = 6, .vertexOffset = 9},
      };
      vdm0 = f.cs.current;
      rvdm0 = f_ref.cs.current;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 3, elem0_fb, 1, 0,
                                sizeof(elem0_fb[0]), NULL);
      for (unsigned k = 0; k < 3; ++k)
         hk_CmdDrawIndexed(hk_cmd_buffer_to_handle(ref),
                           elem0_fb[k].indexCount, 1, elem0_fb[k].firstIndex,
                           elem0_fb[k].vertexOffset, 0);
      const size_t fb_len = (size_t)((uint8_t *)f.cs.current - vdm0);
      CHECK(fb_len == (size_t)((uint8_t *)f_ref.cs.current - rvdm0));
      CHECK(fb_len == AGX_VDM_STATE_UPDATE_LENGTH + 3 * draw_sz);
      CHECK(memcmp(vdm0, rvdm0, fb_len) == 0);
      CHECK(fast->last_base_vertex == 9);
      fast->uses_base_param = false;
      fast->draw_params_ready = false;
      rfast->uses_base_param = false;
      rfast->draw_params_ready = false;

      /* 7. Non-empty elem 0 with fs2cs.pending == true:
       *    elem-0 fast bypass must decline so hk_fs2cs_flush_pending() runs
       *    and clears fs2cs.pending before emitting the multi-draw. */
      cmd->state.fs2cs.pending = true;
      cmd->state.fs2cs.indexed = true;
      cmd->state.fs2cs.count = 0;
      cmd->state.fs2cs.instance_count = 0;
      cmd->state.fs2cs.saved_dyn_gen = cmd->vk.dynamic_graphics_state.generation;
      vdm0 = f.cs.current;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 1, &one, 1, 0,
                                sizeof(one), NULL);
      CHECK(!cmd->state.fs2cs.pending);
      CHECK((size_t)((uint8_t *)f.cs.current - vdm0) == draw_sz);

      /* 8. Non-empty elem 0 with deferred FS2CS CDM cut:
       *    elem-0 fast bypass must decline so hk_fs2cs_end_deferred_cdm() runs
       *    in the loop and closes the deferred CDM stream on FS2CS chips. */
      if (hk_fs2cs_supported_chip(chips[ci])) {
         uint8_t cdm_buf[256] = {0};
         struct hk_cs cdm_cs = {0};
         cdm_cs.type = HK_CS_CDM;
         cdm_cs.cmd = cmd;
         cdm_cs.stats.cmds = 1;
         cdm_cs.start = cdm_buf;
         cdm_cs.current = cdm_buf;
         cdm_cs.end = cdm_buf + sizeof(cdm_buf);
         cdm_cs.chunk.cpu = cdm_buf;
         cdm_cs.chunk.gpu = 0x910000;
         cmd->current_cs.cs = &cdm_cs;
         f.cs.sync.dep[HK_SYNC_CDM].cut = &cdm_cs;
         vdm0 = f.cs.current;
         hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 1, &one, 1, 0,
                                   sizeof(one), NULL);
         CHECK(cmd->current_cs.cs == NULL);
         CHECK((size_t)((uint8_t *)f.cs.current - vdm0) == draw_sz);
         f.cs.sync.dep[HK_SYNC_CDM].cut = NULL;
      }

      /* 9. Direct primary dispatch wrapper: primary CB dispatches directly,
       *    primary with defer_cmd != NULL and secondary CB enqueue instead. */
      f.dev.cmd_dispatch.CmdDrawMultiIndexedEXT = hk_CmdDrawMultiIndexedEXT;
      f.dev.vk.command_dispatch_table = &f.dev.cmd_dispatch;

      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cmd->vk.defer_cmd = NULL;
      vdm0 = f.cs.current;
      hk_primary_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 1, &one,
                                        1, 0, sizeof(one), NULL);
      CHECK((size_t)((uint8_t *)f.cs.current - vdm0) == draw_sz);

      /* Primary with defer_cmd != NULL enqueues instead of emitting. */
      vk_cmd_queue_init(&cmd->vk.cmd_queue);
      test_vb_defer_calls = 0;
      test_vb_defer_should_defer = true;
      cmd->vk.defer_cmd = test_vb_defer_cmd;
      vdm0 = f.cs.current;
      hk_primary_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 1, &one,
                                        1, 0, sizeof(one), NULL);
      CHECK(test_vb_defer_calls == 1);
      CHECK(f.cs.current == vdm0);
      CHECK(!list_is_empty(&cmd->vk.cmd_queue.cmds));

      vk_cmd_queue_reset(&cmd->vk.cmd_queue);
      cmd->vk.defer_cmd = NULL;
      cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
      vdm0 = f.cs.current;
      hk_primary_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(cmd), 1, &one,
                                        1, 0, sizeof(one), NULL);
      CHECK(f.cs.current == vdm0);
      CHECK(!list_is_empty(&cmd->vk.cmd_queue.cmds));
      vk_cmd_queue_finish(&cmd->vk.cmd_queue);
      memset(&cmd->vk.cmd_queue, 0, sizeof(cmd->vk.cmd_queue));

      fixture_fini(&f);
      fixture_fini(&f_ref);
   }
   printf("PASS test_cmd_draw_multi_indexed_elem0_fast_bypass\n");
}

int
main(void)
{
   test_ib_rebinds();
   test_vb_rebinds_and_rollback();
   test_fast_draw_def_buf_range_cache();
   test_hal300_inline_draw_records();
   test_ioto_reloc_agx3d_fastpath();
   test_single_kind_bypass_paths();
   test_vb_dynbuf_bypass_and_bind_entrypoints();
   test_cmd_draw_tail_paths_and_template_sync();
   test_agx3d_mixed_inline_vb_and_push();
   test_root_reads_classes_mask_and_push_constants_fast();
   test_cmd_draw_indexed_tail_paths_and_bind_ib_fast();
   test_bind_vb2_fast_primary_dispatch_and_padded_ioto_leaf();
   test_push_constants_fast_4_to_32b_equivalence();
   test_cmd_draw_indexed_vb_push_combined_leaf();
   test_cmd_draw_multi_indexed_elem0_fast_bypass();

   static const enum agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16G,
                                         AGX_CHIP_G17P, AGX_CHIP_G17S,
                                         AGX_CHIP_G18G};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      test_multi_draw(chips[c], false, false, false);
      test_multi_draw(chips[c], true, false, false);
      test_multi_draw(chips[c], true, true, false);
      if (agx_chip_native_agx3(chips[c]))
         test_multi_draw(chips[c], true, false, true);
      test_primitive_bound(chips[c], false);
      test_primitive_bound(chips[c], true);
   }
   return 0;
}
