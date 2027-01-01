/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression and contrasting-workload tests for:
 * 1. Direct-draw fast-path arming backoff exemption for multi-draw calls
 *    (hk_CmdDrawMultiIndexedEXT / hk_CmdDrawMultiEXT with >= 3 non-empty
 *    elements) while preserving HK_AGX3_ARM_BACKOFF for single-draw thrashing,
 *    interleaved {multi-draw + single-draw} patterns, break-even 2-element
 *    multi-draws, and degenerate/unarmable multi-draws.
 * 2. Cheap re-emission of the cached HAL200 g17p_bind_tail inside
 *    hk_g17p_flush_dynamic_state_fast() after a 64 KiB VDM chunk rollover
 *    (hk_ensure_cs_has_space()) or VDM link invalidation, while deferring real
 *    viewport/scissor changes and stale/cs-bound prepared tails to the slow
 *    path and rebuilding updated cull/stencil state accurately across chunk
 *    boundaries.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_vdm_index_list_core.h"
#include "../hk_cmd_draw.c"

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
   struct hk_cs cs;
   struct hk_cs pre_cs;
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va root_va;
   struct agx_bo root_bo;
   struct agx_va vdm_up_va;
   struct agx_bo vdm_up_bo;
   struct hk_cmd_bo stream_bo;
   struct hk_cmd_bo streams_bo;
   struct hk_cmd_bo main_cmd_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *root_map;
   uint8_t *vdm_up_map;
   uint8_t *stream_mem;
   uint8_t *streams_mem;
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   struct hk_linked_shader linked_vs;
   struct hk_linked_shader linked_fs;
};

static void
fixture_init(struct test_fixture *f, size_t stream_size, size_t stream_used)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 256 * 1024;
   const size_t root_cap = 64 * 1024;
   const size_t vdm_up_cap = 64 * 1024;
   const size_t streams_cap = 256 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->root_map = calloc(1, root_cap);
   f->vdm_up_map = calloc(1, vdm_up_cap);
   f->stream_mem = calloc(1, stream_size);
   f->streams_mem = calloc(1, streams_cap);
   CHECK(f->ioto_map && f->main_map && f->root_map && f->vdm_up_map &&
         f->stream_mem && f->streams_mem);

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

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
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

   struct vk_dynamic_graphics_state *dyn = &f->cmd.vk.dynamic_graphics_state;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->ia.primitive_restart_enable = false;
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){
      .x = 0.0f,
      .y = 0.0f,
      .width = 64.0f,
      .height = 64.0f,
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
   };
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->rs.line.width = 1.0f;
   dyn->rs.depth_bias.enable = false;
   dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   dyn->ms.sample_mask = 0x1;
   dyn->cb.attachment_count = 1;
   dyn->cb.color_write_enables = 0x1;
   dyn->cb.attachments[0].write_mask = 0xf;
   dyn->generation = 1;

   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.streams.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.uploader.vdm.bos);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   f->arena_va =
      (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = ioto_cap, .refcnt = 1};
   f->shader_va =
      (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1};
   f->main_va = (struct agx_va){
      .addr = AGX_G17P_VDM_USER_BASE + 0x200000ULL, .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};
   f->root_va = (struct agx_va){.addr = UINT64_C(0x60000000), .size_B = root_cap};
   f->root_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->root_va, .size = root_cap, .refcnt = 1};
   f->vdm_up_va =
      (struct agx_va){.addr = UINT64_C(0x00800000), .size_B = vdm_up_cap};
   f->vdm_up_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->vdm_up_va, .size = vdm_up_cap, .refcnt = 1};

   f->stream_bo.map = f->stream_mem;
   f->stream_bo.addr = AGX_G17P_VDM_USER_BASE + 0x100000ULL;
   f->stream_bo.size = (uint32_t)stream_size;
   f->stream_bo.stream_only = true;
   list_addtail(&f->stream_bo.link, &f->cmd.uploader.main.bos);

   f->streams_bo.map = f->streams_mem;
   f->streams_bo.addr = AGX_G17P_VDM_USER_BASE + 0x300000ULL;
   f->streams_bo.size = (uint32_t)streams_cap;
   f->streams_bo.stream_only = true;
   list_addtail(&f->streams_bo.link, &f->cmd.uploader.streams.bos);

   f->main_cmd_bo.map = f->main_map;
   f->main_cmd_bo.addr = f->main_va.addr;
   f->main_cmd_bo.size = (uint32_t)main_cap;
   list_addtail(&f->main_cmd_bo.link, &f->cmd.uploader.main.bos);

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = ioto_cap,
   };
   f->cmd.uploader.streams.current_bo = &f->streams_bo;
   f->cmd.uploader.streams.map = f->streams_mem;
   f->cmd.uploader.streams.base = f->streams_bo.addr;
   f->cmd.uploader.streams.offset = 0;
   f->cmd.uploader.streams.capacity = f->streams_bo.size;

   f->cmd.uploader.main.current_bo = &f->main_cmd_bo;
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.offset = 0;
   f->cmd.uploader.main.capacity = main_cap;

   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = f->root_va.addr;
   f->cmd.uploader.root.offset = 0;
   f->cmd.uploader.root.capacity = root_cap;

   f->cmd.uploader.vdm.map = f->vdm_up_map;
   f->cmd.uploader.vdm.base = f->vdm_up_va.addr;
   f->cmd.uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
   f->cmd.uploader.vdm.offset = 0;
   f->cmd.uploader.vdm.capacity = vdm_up_cap;

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_VDM;
   f->cs.tib.sample_size_B = 8;
   f->cs.start = f->stream_mem;
   f->cs.current = f->stream_mem + stream_used;
   f->cs.end = f->stream_mem + stream_size;
   f->cs.chunk.cpu = f->stream_mem;
   f->cs.chunk.gpu = f->stream_bo.addr;
   f->cs.scissor = UTIL_DYNARRAY_INIT;
   f->cs.depth_bias = UTIL_DYNARRAY_INIT;
   f->cs.dbias_scissor_sites = UTIL_DYNARRAY_INIT;

   f->pre_cs.cmd = &f->cmd;
   f->pre_cs.type = HK_CS_CDM;
   f->cmd.current_cs.gfx = &f->cs;
   f->cmd.current_cs.pre_gfx = &f->pre_cs;

   f->vs_api = calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   f->fs_api = calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   CHECK(f->vs_api && f->fs_api);
   f->vs_api->vk.stage = MESA_SHADER_VERTEX;
   f->fs_api->vk.stage = MESA_SHADER_FRAGMENT;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   hw_vs->compiled = true;
   hw_vs->bo = &f->shader_bo;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->root_descriptor_size = hk_root_descriptor_offset(push);
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_uniform_halfs_valid = true;
   hw_vs->b.info.agx3_staging_known = true;
   hw_vs->info.vs.use_prolog = true;
   hw_vs->info.uvs.size = 4;
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   struct hk_shader *fs = &f->fs_api->variants[0];
   fs->compiled = true;
   fs->bo = &f->shader_bo;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
   fs->info.agx3_uses_root = false;
   fs->info.agx3_root_uniform = AGX_ABI_FUNI_ROOT;
   fs->root_descriptor_size = hk_root_descriptor_offset(push);
   fs->b.info.agx3_uniform_halfs_valid = true;
   fs->b.info.agx3_staging_known = true;
   fs->b.info.agx3_colour_link.entry_emitted = true;
   fs->b.info.agx3_colour_link.colour_classes = 1;

   f->linked_vs.b.bo = &f->shader_bo;
   f->linked_vs.b.entry_offset = 0x80;
   f->linked_vs.b.size = 256;
   f->linked_vs.b.nr_gprs = 16;
   f->linked_vs.b.g17p_compiler_d_valid = true;
   f->linked_vs.b.g17p_compiler_d = 16;

   f->linked_fs.b.bo = &f->shader_bo;
   f->linked_fs.b.entry_offset = 0x400;
   f->linked_fs.b.size = 256;
   f->linked_fs.b.nr_gprs = 16;
   f->linked_fs.b.g17p_compiler_d_valid = true;
   f->linked_fs.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   f->cmd.used_gfx = true;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.area = (VkRect2D){{0, 0}, {64, 64}};
   gfx->render.cr.width = 64;
   gfx->render.cr.height = 64;
   gfx->render.layer_count = 1;
   gfx->render.color_att_count = 1;
   gfx->render.active_color_mask = 0x1;
   gfx->render.color_att[0].vk_format = VK_FORMAT_R8G8B8A8_UNORM;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.first_draw_seen = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   gfx->shaders[MESA_SHADER_VERTEX] = f->vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = f->fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &f->linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &f->linked_fs;
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_vs.key.prolog.hw = true;
   gfx->fast_link_fs.valid = true;
   gfx->root = f->root_va.addr;
   gfx->descriptors.uploaded_root_size = sizeof(struct hk_root_descriptor_table);
   gfx->descriptors.generation = 1;
   gfx->descriptors.uploaded_root_generation = 1;
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x10000000), .range = 4096};
   gfx->index.size = AGX_INDEX_SIZE_U16;

   /* Build and publish an authentic initial HAL200 bind tail into chunk 0 so
    * prepared, g17p_bind_tail_memo, g17p_bind_tail_dyn, and cs->g17p_bind_tail
    * are all in a real post-first-draw state. */
   uint8_t *out = f->cs.current;
   bool tail_emitted = false;
   CHECK(hk_g17p_emit_native_bind_tail(&f->cmd, &f->cs, &out, false, false,
                                       &tail_emitted));
   CHECK(tail_emitted);
   f->cs.current = out;
   f->cs.g17p_primitive_bound = 16;
   f->cs.restart_index_set = true;
   f->cs.restart_index = 0xffffu;
   f->cs.agx3_active_context_selector_valid = true;
   f->cs.agx3_vdm_vs_emitted_valid = true;
   gfx->g17p_vdm_update_memo.valid = true;
   gfx->g17p_vdm_update_memo.encoded.length = AGX_VDM_STATE_UPDATE_LENGTH;
   CHECK(f->cs.g17p_bind_tail.valid);
   CHECK(gfx->g17p_bind_tail.valid);
   CHECK(gfx->g17p_bind_tail.fs_record_in_tail_valid);
   CHECK(gfx->g17p_bind_tail_memo.valid);
   CHECK(gfx->g17p_bind_tail_memo.viewport_valid);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_vs);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_fs);
   hk_gfx_free_caches(&f->cmd.state.gfx);
   util_dynarray_fini(&f->cs.scissor);
   util_dynarray_fini(&f->cs.depth_bias);
   util_dynarray_fini(&f->cs.dbias_scissor_sites);
   util_dynarray_fini(&f->cmd.large_bos);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->vs_api);
   free(f->fs_api);
   free(f->stream_mem);
   free(f->streams_mem);
   free(f->vdm_up_map);
   free(f->root_map);
   free(f->main_map);
   free(f->ioto_map);
}

/* Contrasting workload 1: single-draw pipeline thrashing (drawCount == 1) must
 * keep HK_AGX3_ARM_BACKOFF intact with zero extra arming attempts. */
static void
test_backoff_single_draw_thrash(void)
{
   struct hk_agx3_direct_draw_fast st = {0};
   CHECK(!hk_agx3_direct_draw_fast_in_backoff(&st));
   for (unsigned i = 0; i < HK_AGX3_ARM_WASTE_LIMIT; ++i) {
      CHECK(hk_agx3_direct_draw_fast_should_arm(&st, false));
      st.arm_state = HK_AGX3_ARM_UNUSED;
   }
   CHECK(hk_agx3_direct_draw_fast_in_backoff(&st));
   for (unsigned i = 1; i < HK_AGX3_ARM_BACKOFF; ++i)
      CHECK(!hk_agx3_direct_draw_fast_should_arm(&st, false));
   CHECK(hk_agx3_direct_draw_fast_should_arm(&st, false));

   struct test_fixture f;
   fixture_init(&f, 64 * 1024, 0);
   struct hk_agx3_direct_draw_fast *fast = &f.cmd.state.gfx.direct_draw_fast;
   const VkMultiDrawIndexedInfoEXT one = {
      .firstIndex = 0, .indexCount = 3, .vertexOffset = 0};

   for (unsigned i = 0; i < HK_AGX3_ARM_WASTE_LIMIT; ++i) {
      fast->valid = false;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one, 1, 0,
                                sizeof(one), NULL);
      CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
      CHECK(fast->valid);
      CHECK(fast->arm_state == HK_AGX3_ARM_UNUSED);
   }
   CHECK(hk_agx3_direct_draw_fast_in_backoff(fast));

   for (unsigned i = 1; i < HK_AGX3_ARM_BACKOFF; ++i) {
      fast->valid = false;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one, 1, 0,
                                sizeof(one), NULL);
      CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
      CHECK(!fast->valid);
      CHECK(fast->arm_backoff == i);
   }

   fast->valid = false;
   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one, 1, 0,
                             sizeof(one), NULL);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(fast->valid);
   CHECK(fast->arm_backoff == 0);

   fixture_fini(&f);
}

/* Contrasting workload 2: interleaved {multi-draw, 4 single draws} with state
 * invalidation before every call must NOT let forced multi-draw arms clear
 * wasted_arms and hand single draws 4 new wasted arms per cycle. */
static void
test_mixed_multidraw_and_single_draw_backoff(void)
{
   struct test_fixture f;
   fixture_init(&f, 64 * 1024, 0);
   struct hk_agx3_direct_draw_fast *fast = &f.cmd.state.gfx.direct_draw_fast;

   const VkMultiDrawIndexedInfoEXT one = {
      .firstIndex = 0, .indexCount = 3, .vertexOffset = 0};
   const VkMultiDrawIndexedInfoEXT multi[4] = {
      {.firstIndex = 0, .indexCount = 3, .vertexOffset = 0},
      {.firstIndex = 3, .indexCount = 6, .vertexOffset = 0},
      {.firstIndex = 9, .indexCount = 3, .vertexOffset = 0},
      {.firstIndex = 12, .indexCount = 6, .vertexOffset = 0},
   };

   /* Drive into backoff with 4 wasted single draws. */
   for (unsigned i = 0; i < HK_AGX3_ARM_WASTE_LIMIT; ++i) {
      fast->valid = false;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one, 1, 0,
                                sizeof(one), NULL);
      CHECK(fast->valid);
   }
   CHECK(hk_agx3_direct_draw_fast_in_backoff(fast));

   /* Run 4 cycles of {one 4-element multi-draw, 4 thrashing single draws} = 16
    * single draws total. Without arm_forced protection, all 16 single draws
    * would arm wastefully (4 per cycle); with arm_forced advancing arm_backoff
    * to HK_AGX3_ARM_BACKOFF - 1 after a used forced arm, at most 1 probe per
    * cycle (4 of 16) arms on single draws while every multi-draw arms and uses
    * its fast path. */
   unsigned single_arms = 0;
   unsigned multi_arms = 0;
   for (unsigned cycle = 0; cycle < 4; ++cycle) {
      fast->valid = false;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 4, multi, 1, 0,
                                sizeof(multi[0]), NULL);
      CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
      CHECK(fast->valid);
      CHECK(fast->arm_state == HK_AGX3_ARM_USED);
      multi_arms++;

      for (unsigned s = 0; s < 4; ++s) {
         fast->valid = false;
         hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one, 1,
                                   0, sizeof(one), NULL);
         CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
         if (fast->valid)
            single_arms++;
      }
   }
   CHECK(multi_arms == 4);
   CHECK(single_arms == 4);

   fixture_fini(&f);
}

/* Contrasting workload 2b: interleaved {state change, 3-element multi-draw,
 * state change, N healthy single draws with identical state} after entering
 * backoff from arm_backoff == 0. For run lengths N in {2, 4, 8} (which would
 * phase-lock the 1-in-8 probe onto the last draw of the run if a used forced
 * arm left arm_backoff untouched), setting arm_backoff = HK_AGX3_ARM_BACKOFF-1
 * places the probe on the first single draw of the run so the remaining N - 1
 * single draws execute on the fast path and exit backoff. */
static void
test_mixed_multidraw_and_healthy_single_draw_runs(void)
{
   const unsigned run_lengths[] = {2, 4, 8};
   const VkMultiDrawIndexedInfoEXT one = {
      .firstIndex = 0, .indexCount = 3, .vertexOffset = 0};
   const VkMultiDrawIndexedInfoEXT multi3[3] = {
      {.firstIndex = 0, .indexCount = 3, .vertexOffset = 0},
      {.firstIndex = 3, .indexCount = 6, .vertexOffset = 0},
      {.firstIndex = 9, .indexCount = 3, .vertexOffset = 0},
   };

   for (unsigned r = 0; r < ARRAY_SIZE(run_lengths); ++r) {
      const unsigned run_len = run_lengths[r];
      struct test_fixture f;
      fixture_init(&f, 64 * 1024, 0);
      struct hk_agx3_direct_draw_fast *fast =
         &f.cmd.state.gfx.direct_draw_fast;

      /* Drive into backoff with 4 thrashing single draws from arm_backoff=0. */
      for (unsigned i = 0; i < HK_AGX3_ARM_WASTE_LIMIT; ++i) {
         fast->valid = false;
         hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one, 1,
                                   0, sizeof(one), NULL);
         CHECK(fast->valid);
      }
      CHECK(hk_agx3_direct_draw_fast_in_backoff(fast));
      CHECK(fast->arm_backoff == 0);

      /* Cycle 0 exercises the forced-arm -> primed-probe recovery from
       * backoff; cycles 1..2 verify steady-state fast execution once backoff
       * has been cleared by the used unforced probe. */
      for (unsigned cycle = 0; cycle < 3; ++cycle) {
         fast->valid = false;
         hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 3, multi3,
                                   1, 0, sizeof(multi3[0]), NULL);
         CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
         CHECK(fast->valid);
         CHECK(fast->arm_state == HK_AGX3_ARM_USED);

         /* State change before the healthy single-draw run. */
         fast->valid = false;
         hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one, 1,
                                   0, sizeof(one), NULL);
         CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
         /* First single draw must probe/arm immediately. */
         CHECK(fast->valid);
         CHECK(!fast->arm_forced);
         CHECK(fast->arm_state == HK_AGX3_ARM_UNUSED);

         /* Remaining (run_len - 1) single draws with identical state must run
          * on the compact 28B fast path. */
         const uint8_t *before_fast = (const uint8_t *)f.cs.current;
         for (unsigned s = 1; s < run_len; ++s) {
            hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one,
                                      1, 0, sizeof(one), NULL);
            CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
         }
         CHECK((size_t)((const uint8_t *)f.cs.current - before_fast) ==
               (size_t)(run_len - 1u) * 28u);
         CHECK(fast->arm_state == HK_AGX3_ARM_USED);
      }

      /* Next slow draw observes the used unforced arm and clears backoff. */
      fast->valid = false;
      hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 1, &one, 1, 0,
                                sizeof(one), NULL);
      CHECK(fast->wasted_arms == 0);
      CHECK(!hk_agx3_direct_draw_fast_in_backoff(fast));

      fixture_fini(&f);
   }
}

/* Intended win 2 + cutoff boundaries (2 vs 3 non-empty elements), custom
 * stride, and non-NULL pVertexOffset. */
static void
test_multidraw_backoff_exemption_and_cutoff(void)
{
   struct test_fixture f;
   fixture_init(&f, 64 * 1024, 0);
   struct hk_agx3_direct_draw_fast *fast = &f.cmd.state.gfx.direct_draw_fast;

   /* Establish baseline bytes emitted by 1 slow draw vs 1 fast indexed draw. */
   const VkMultiDrawIndexedInfoEXT idx2[2] = {
      {.firstIndex = 0, .indexCount = 3, .vertexOffset = 0},
      {.firstIndex = 3, .indexCount = 6, .vertexOffset = 0},
   };
   const VkMultiDrawIndexedInfoEXT idx3[3] = {
      {.firstIndex = 0, .indexCount = 3, .vertexOffset = 0},
      {.firstIndex = 3, .indexCount = 6, .vertexOffset = 0},
      {.firstIndex = 9, .indexCount = 3, .vertexOffset = 0},
   };

   /* Cutoff below threshold: drawCount == 2 (break-even: 1 arm + 1 fast draw)
    * MUST obey backoff and NOT force-arm. */
   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT;
   fast->arm_backoff = 1;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;

   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 2, idx2, 1, 0,
                             sizeof(idx2[0]), NULL);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(!fast->valid);
   CHECK(fast->arm_backoff == 3);

   /* Cutoff at threshold: drawCount == 3 (1 arm + 2 fast draws) MUST bypass
    * backoff on element 0, keep arm_backoff undisturbed, and emit elements 1
    * and 2 on the compact fast path (strictly 2 * 28B = 56B after element 0). */
   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT;
   fast->arm_backoff = 2;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;
   const uint8_t *before3 = f.cs.current;
   const uint32_t calls3 = f.cs.stats.calls;

   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 3, idx3, 1, 0,
                             sizeof(idx3[0]), NULL);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(fast->valid);
   CHECK(fast->indexed);
   CHECK(fast->arm_state == HK_AGX3_ARM_USED);
   CHECK(fast->arm_forced);
   CHECK(fast->wasted_arms == HK_AGX3_ARM_WASTE_LIMIT);
   CHECK(fast->arm_backoff == 2);
   CHECK(f.cs.stats.calls == calls3 + 3);
   /* Element 0 emits restart + indexed draw (36B on already-valid tail) and
    * elements 1..2 emit 2 compact 28B fast draws (<= 36 + 56 = 92B total;
    * 3 slow draws without bind-tail would also differ, verify exact fast size
    * by issuing 2 more fast draws and confirming 28B/draw). */
   const uint8_t *after3 = (const uint8_t *)f.cs.current;
   CHECK(after3 > before3);
   CHECK((size_t)(after3 - before3) <= 92u);
   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 2, idx2, 1, 0,
                             sizeof(idx2[0]), NULL);
   const size_t two_fast_bytes =
      (size_t)((const uint8_t *)f.cs.current - after3);
   CHECK(two_fast_bytes == 2u * 28u);

   /* Exact threshold boundary: wasted_arms == LIMIT - 1 && arm_state == UNUSED,
    * with custom stride > sizeof(VkMultiDrawIndexedInfoEXT) and non-NULL
    * pVertexOffset. */
   struct padded_multi_idx {
      VkMultiDrawIndexedInfoEXT info;
      uint32_t pad[3];
   };
   const struct padded_multi_idx padded[4] = {
      {.info = {.firstIndex = 0, .indexCount = 3, .vertexOffset = 99}},
      {.info = {.firstIndex = 3, .indexCount = 6, .vertexOffset = 88}},
      {.info = {.firstIndex = 9, .indexCount = 3, .vertexOffset = 77}},
      {.info = {.firstIndex = 12, .indexCount = 6, .vertexOffset = 66}},
   };
   const int32_t shared_voff = 0;
   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT - 1;
   fast->arm_backoff = 1;
   fast->arm_state = HK_AGX3_ARM_UNUSED;
   fast->arm_forced = false;
   const uint32_t calls_pad = f.cs.stats.calls;

   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 4,
                             &padded[0].info, 1, 0, sizeof(padded[0]),
                             &shared_voff);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(fast->valid);
   CHECK(fast->arm_state == HK_AGX3_ARM_USED);
   CHECK(fast->arm_forced);
   CHECK(fast->wasted_arms == HK_AGX3_ARM_WASTE_LIMIT);
   CHECK(fast->arm_backoff == 1);
   CHECK(f.cs.stats.calls == calls_pad + 4);

   /* Non-indexed hk_CmdDrawMultiEXT while in backoff: 2 elements obeys backoff,
    * 3 elements force-arms and runs elements 1..2 on the fast path. */
   const VkMultiDrawInfoEXT vtx3[3] = {
      {.firstVertex = 0, .vertexCount = 3},
      {.firstVertex = 3, .vertexCount = 6},
      {.firstVertex = 9, .vertexCount = 3},
   };
   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT;
   fast->arm_backoff = 2;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;

   hk_CmdDrawMultiEXT(hk_cmd_buffer_to_handle(&f.cmd), 2, vtx3, 1, 0,
                      sizeof(vtx3[0]));
   CHECK(!fast->valid);
   CHECK(fast->arm_backoff == 4);

   fast->valid = false;
   fast->arm_backoff = 2;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;
   const uint32_t calls_vtx = f.cs.stats.calls;

   hk_CmdDrawMultiEXT(hk_cmd_buffer_to_handle(&f.cmd), 3, vtx3, 1, 0,
                      sizeof(vtx3[0]));
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(fast->valid);
   CHECK(!fast->indexed);
   CHECK(fast->arm_state == HK_AGX3_ARM_USED);
   CHECK(fast->arm_forced);
   CHECK(fast->arm_backoff == 2);
   CHECK(f.cs.stats.calls == calls_vtx + 3);

   fixture_fini(&f);
}

/* Contrasting workload 3: degenerate, unarmable, and post-arm-failing
 * multi-draws must NOT thrash arming or weaken backoff. */
static void
test_multidraw_adversarial_degenerate(void)
{
   struct test_fixture f;
   fixture_init(&f, 64 * 1024, 0);
   struct hk_agx3_direct_draw_fast *fast = &f.cmd.state.gfx.direct_draw_fast;

   /* (a) 8 elements where only 2 are non-empty (elements 0 and 3): below the
    * 3-non-empty-element threshold -> MUST NOT force-arm. */
   VkMultiDrawIndexedInfoEXT sparse2[8] = {0};
   sparse2[0] = (VkMultiDrawIndexedInfoEXT){.firstIndex = 0, .indexCount = 3};
   sparse2[3] = (VkMultiDrawIndexedInfoEXT){.firstIndex = 3, .indexCount = 3};
   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT;
   fast->arm_backoff = 1;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;

   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 8, sparse2, 1, 0,
                             sizeof(sparse2[0]), NULL);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(!fast->valid);
   CHECK(fast->arm_backoff == 3);

   /* (b) Leading empty element + 2 non-empty elements -> only 1 remaining
    * after first non-empty element -> MUST NOT force-arm. */
   VkMultiDrawIndexedInfoEXT leading_empty[3] = {
      {.firstIndex = 0, .indexCount = 0},
      {.firstIndex = 0, .indexCount = 3},
      {.firstIndex = 3, .indexCount = 3},
   };
   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT;
   fast->arm_backoff = 1;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;

   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), 3, leading_empty,
                             1, 0, sizeof(leading_empty[0]), NULL);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(!fast->valid);
   CHECK(fast->arm_backoff == 3);

   /* (c) Unarmable multi-draw (occlusion query active): allow at most one
    * force-arm probe on element 0 (leaving arm_backoff at 1); remaining 5
    * elements advance arm_backoff normally (1 -> 6). */
   VkMultiDrawIndexedInfoEXT unarmable[6];
   for (unsigned i = 0; i < ARRAY_SIZE(unarmable); ++i)
      unarmable[i] =
         (VkMultiDrawIndexedInfoEXT){.firstIndex = i * 3, .indexCount = 3};

   f.cmd.state.gfx.occlusion.mode = AGX_VISIBILITY_MODE_BOOLEAN;
   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT;
   fast->arm_backoff = 1;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;

   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd),
                             ARRAY_SIZE(unarmable), unarmable, 1, 0,
                             sizeof(unarmable[0]), NULL);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(!fast->valid);
   CHECK(fast->arm_backoff == 1 + (ARRAY_SIZE(unarmable) - 1));
   f.cmd.state.gfx.occlusion.mode = AGX_VISIBILITY_MODE_NONE;

   /* (d) Post-arm fast-path failure: element 0 arms cleanly (uses_base_param
    * with a vertex launch marked recheck_ranges so baked draw-params bypass is
    * refused, and desc_rebind_ready=false via agx3_gen1_fragment_rq), while
    * elements 1..5 vary vertexOffset so hk_agx3_try_fast_direct_draw_indexed()
    * declines them and falls back to hk_draw_indexed_ex(). Must allow at most
    * 1 forced arm on element 0 and keep backoff active for elements 1..5
    * (arm_backoff advances 1 -> 6, wasted_arms increments once for element 0's
    * unused forced arm). */
   f.linked_vs.b.uses_base_param = true;
   f.fs_api->variants[0].info.agx3_gen1_fragment_rq = true;
   /* Warm up the uses_base_param launch cache slot, then mark recheck_ranges
    * (partial DMA bounds) so hk_agx3_push_bypass_ioto_prepare() refuses the
    * baked vertex template. */
   hk_draw_indexed_ex(hk_cmd_buffer_to_handle(&f.cmd), 0, 3, 1, 0, 0, 0, false);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   for (unsigned s = 0; s < ARRAY_SIZE(f.cmd.state.gfx.g17p_launch[0]); ++s)
      f.cmd.state.gfx.g17p_launch[0][s].recheck_ranges = true;

   VkMultiDrawIndexedInfoEXT base_vtx_rest[6];
   for (unsigned i = 0; i < ARRAY_SIZE(base_vtx_rest); ++i)
      base_vtx_rest[i] = (VkMultiDrawIndexedInfoEXT){
         .firstIndex = i * 3, .indexCount = 3, .vertexOffset = (int32_t)i};

   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT;
   fast->arm_backoff = 1;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;

   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd),
                             ARRAY_SIZE(base_vtx_rest), base_vtx_rest, 1, 0,
                             sizeof(base_vtx_rest[0]), NULL);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(!fast->valid);
   CHECK(fast->last_base_vertex == 0);
   CHECK(fast->arm_state == HK_AGX3_ARM_NONE);
   CHECK(fast->arm_backoff == 1 + (ARRAY_SIZE(base_vtx_rest) - 1));
   CHECK(fast->wasted_arms == HK_AGX3_ARM_WASTE_LIMIT + 1);
   for (unsigned s = 0; s < ARRAY_SIZE(f.cmd.state.gfx.g17p_launch[0]); ++s)
      f.cmd.state.gfx.g17p_launch[0][s].recheck_ranges = false;
   f.fs_api->variants[0].info.agx3_gen1_fragment_rq = false;
   f.linked_vs.b.uses_base_param = false;

   fixture_fini(&f);
}

/* Intended win 1 + dynamic-state accuracy across 64 KiB VDM chunk rollovers
 * and robust-index/link invalidations. */
static void
test_vdm_rollover_fast_bind_tail_reemit(void)
{
   struct test_fixture f;
   fixture_init(&f, 4096, 4096 - 1024);

   struct hk_graphics_state *gfx = &f.cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &f.cmd.vk.dynamic_graphics_state;
   const struct agx_draw draw =
      agx_draw_indexed(3, 1, 0, 0, 0, gfx->index.buffer.addr,
                       gfx->index.buffer.range, 0, 0);

   uint8_t saved_tail[AGX_VDM_HAL200_BIND_TAIL_LENGTH];
   memcpy(saved_tail, gfx->g17p_bind_tail.tail.bytes, sizeof(saved_tail));
   const size_t orig_scissor_size = f.cs.scissor.size;
   const size_t orig_dbias_size = f.cs.depth_bias.size;
   uint8_t *chunk0 = f.cs.chunk.cpu;

   /* (a) Unchanged dynamic state across real VDM chunk rollover: must succeed
    * on the fast path, re-emit VDM VS + exact 68B bind tail into chunk 1, set
    * tail_emitted=true and cs->g17p_bind_tail.valid=true, with zero scissor or
    * depth_bias array growth. */
   hk_ensure_cs_has_space(&f.cmd, &f.cs, HK_GFX_DRAW_RESERVATION);
   CHECK(f.cs.chunk.cpu != chunk0);
   CHECK(!f.cs.g17p_bind_tail.valid);
   CHECK(!f.cs.agx3_vdm_vs_emitted_valid);

   uint8_t *chunk1 = f.cs.chunk.cpu;
   CHECK(f.cs.current == chunk1);
   bool tail_emitted = false;
   CHECK(hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                          &tail_emitted));
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(tail_emitted);
   CHECK(f.cs.g17p_bind_tail.valid);
   CHECK(f.cs.agx3_vdm_vs_emitted_valid);
   CHECK(f.cs.scissor.size == orig_scissor_size);
   CHECK(f.cs.depth_bias.size == orig_dbias_size);
   CHECK((size_t)((const uint8_t *)f.cs.current - chunk1) ==
         AGX_VDM_STATE_UPDATE_LENGTH + AGX_VDM_HAL200_BIND_TAIL_LENGTH);
   CHECK(memcmp(chunk1 + AGX_VDM_STATE_UPDATE_LENGTH, saved_tail,
                sizeof(saved_tail)) == 0);

   /* (a2) Robust-index-style invalidation (cs->g17p_bind_tail.valid cleared
    * while agx3_vdm_vs_emitted_valid remains true): fast path elides VDM VS
    * and republishes only the exact 68B bind tail. */
   f.cs.g17p_bind_tail.valid = false;
   uint8_t *before_robust = (uint8_t *)f.cs.current;
   tail_emitted = false;
   CHECK(hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                          &tail_emitted));
   CHECK(tail_emitted);
   CHECK(f.cs.g17p_bind_tail.valid);
   CHECK((size_t)((const uint8_t *)f.cs.current - before_robust) ==
         AGX_VDM_HAL200_BIND_TAIL_LENGTH);
   CHECK(memcmp(before_robust, saved_tail, sizeof(saved_tail)) == 0);
   CHECK(f.cs.scissor.size == orig_scissor_size);
   CHECK(f.cs.depth_bias.size == orig_dbias_size);

   /* (b) Redundant identical viewport/scissor dirty across rollover: still
    * succeeds on the fast path and clears dirty bits. */
   f.cs.current = f.cs.end - 512;
   hk_ensure_cs_has_space(&f.cmd, &f.cs, HK_GFX_DRAW_RESERVATION);
   CHECK(!f.cs.g17p_bind_tail.valid);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   dyn->generation++;
   uint8_t *chunk2 = f.cs.chunk.cpu;
   tail_emitted = false;
   CHECK(hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                          &tail_emitted));
   CHECK(tail_emitted);
   CHECK(f.cs.g17p_bind_tail.valid);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(f.cs.scissor.size == orig_scissor_size);
   CHECK(f.cs.depth_bias.size == orig_dbias_size);
   CHECK(memcmp(chunk2 + AGX_VDM_STATE_UPDATE_LENGTH, saved_tail,
                sizeof(saved_tail)) == 0);

   /* (c) Real viewport/scissor change across rollover MUST defer to slow path. */
   f.cs.current = f.cs.end - 512;
   hk_ensure_cs_has_space(&f.cmd, &f.cs, HK_GFX_DRAW_RESERVATION);
   CHECK(!f.cs.g17p_bind_tail.valid);
   uint8_t *chunk3 = f.cs.chunk.cpu;
   dyn->vp.viewports[0].width = 128.0f;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   tail_emitted = true;
   CHECK(!hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                           &tail_emitted));
   CHECK(f.cs.current == chunk3);
   CHECK(!f.cs.g17p_bind_tail.valid);

   dyn->vp.viewports[0].width = 64.0f;
   vk_dynamic_graphics_state_clear_dirty(dyn);
   dyn->vp.scissors[0].extent.width = 32;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   dyn->generation++;
   CHECK(!hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                           &tail_emitted));
   CHECK(f.cs.current == chunk3);
   CHECK(!f.cs.g17p_bind_tail.valid);

   dyn->vp.scissors[0].extent.width = 64;
   vk_dynamic_graphics_state_clear_dirty(dyn);

   /* (d) Stale prepared->tail and foreign-CS guards MUST defer to slow path. */
   gfx->g17p_bind_tail.fs_record_in_tail_valid = false;
   CHECK(!hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                           &tail_emitted));
   CHECK(f.cs.current == chunk3);
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;

   gfx->g17p_bind_tail_memo.viewport_valid = false;
   CHECK(!hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                           &tail_emitted));
   CHECK(f.cs.current == chunk3);
   gfx->g17p_bind_tail_memo.viewport_valid = true;

   gfx->g17p_bind_tail.lazy_twin_cs = &f.pre_cs;
   CHECK(!hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                           &tail_emitted));
   CHECK(f.cs.current == chunk3);
   gfx->g17p_bind_tail.lazy_twin_cs = NULL;

   gfx->g17p_bind_tail.superset_cs = &f.pre_cs;
   CHECK(!hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                           &tail_emitted));
   CHECK(f.cs.current == chunk3);
   gfx->g17p_bind_tail.superset_cs = NULL;

   /* (e) Brand-new CS (state_compact == 0) MUST defer to slow path. */
   const uint32_t saved_compact = f.cs.g17p_bind_tail.state_compact;
   f.cs.g17p_bind_tail.state_compact = 0;
   CHECK(!hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                           &tail_emitted));
   CHECK(f.cs.current == chunk3);
   f.cs.g17p_bind_tail.state_compact = saved_compact;

   /* (f) Dynamic cull-mode change across rollover MUST emit updated cull state
    * into the new chunk instead of republishing the old cull word. */
   const uint32_t old_cull_word = f.cs.g17p_bind_tail.cull_word;
   uint32_t expected_front_cull = 0;
   CHECK(agx_ppp_hal200_cull_mode_pack(
      f.dev.dev.chip, VK_CULL_MODE_FRONT_BIT, true,
      gfx->g17p_bind_tail_memo.cull_word, &expected_front_cull));
   CHECK(expected_front_cull != old_cull_word);

   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE);
   dyn->generation++;
   tail_emitted = false;
   CHECK(hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                          &tail_emitted));
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(tail_emitted);
   CHECK(f.cs.g17p_bind_tail.valid);
   CHECK(f.cs.g17p_bind_tail.cull_word == expected_front_cull);
   CHECK(gfx->g17p_bind_tail.cull_word == expected_front_cull);
   CHECK(gfx->g17p_bind_tail_dyn.cull_mode == VK_CULL_MODE_FRONT_BIT);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));

   /* (g) Stencil reference change across rollover MUST rebuild the bind tail
    * with the new stencil_ref instead of republishing the old tail. */
   f.cs.current = f.cs.end - 512;
   hk_ensure_cs_has_space(&f.cmd, &f.cs, HK_GFX_DRAW_RESERVATION);
   CHECK(!f.cs.g17p_bind_tail.valid);
   dyn->ds.stencil.front.reference = 0x5a;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);
   dyn->generation++;
   tail_emitted = false;
   CHECK(hk_g17p_flush_dynamic_state_fast(&f.cmd, &f.cs, 0, draw, true,
                                          &tail_emitted));
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(tail_emitted);
   CHECK(f.cs.g17p_bind_tail.valid);
   CHECK(f.cs.g17p_bind_tail.stencil_ref == hk_g17p_pack_stencil_ref(dyn));
   CHECK(gfx->g17p_bind_tail.stencil_ref == hk_g17p_pack_stencil_ref(dyn));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));

   fixture_fini(&f);
}

/* Combined end-to-end: hk_CmdDrawMultiIndexedEXT starts in backoff partway
 * before the end of chunk 0, force-arms element 0, emits elements 1..k on the
 * fast path in chunk 0, rolls over mid-call into chunk 1, re-emits the cached
 * bind tail + selector on the fast path, re-arms on chunk 1 despite still
 * being in backoff, and completes the remaining elements on the fast path. */
static void
test_multidraw_vdm_midcall_rollover_end_to_end(void)
{
   struct test_fixture f;
   /* Start with enough room in chunk 0 for element 0 (HK_GFX_DRAW_RESERVATION
    * + 0x800 VDM overread pad + 128B margin) so element 0 stays in chunk 0,
    * arms on chunk 0, emits ~295 fast draws in chunk 0, and rolls over mid-call
    * into chunk 1 with ~40 elements remaining. */
   const size_t chunk0_size = 16384;
   fixture_init(&f, chunk0_size,
                chunk0_size - (HK_GFX_DRAW_RESERVATION + 0x800 + 128));

   struct hk_graphics_state *gfx = &f.cmd.state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   uint8_t saved_tail[AGX_VDM_HAL200_BIND_TAIL_LENGTH];
   memcpy(saved_tail, gfx->g17p_bind_tail.tail.bytes, sizeof(saved_tail));
   const size_t orig_scissor_size = f.cs.scissor.size;
   const size_t orig_dbias_size = f.cs.depth_bias.size;
   uint8_t *old_chunk = f.cs.chunk.cpu;
   uint8_t *chunk0_start_cur = f.cs.current;

   fast->valid = false;
   fast->wasted_arms = HK_AGX3_ARM_WASTE_LIMIT;
   fast->arm_backoff = 3;
   fast->arm_state = HK_AGX3_ARM_NONE;
   fast->arm_forced = false;

   /* Enough elements to fill chunk 0's remaining fast-draw space (~295 draws)
    * and roll over into chunk 1 with >= 3 elements remaining. */
   VkMultiDrawIndexedInfoEXT elems[340];
   for (unsigned i = 0; i < ARRAY_SIZE(elems); ++i) {
      elems[i] = (VkMultiDrawIndexedInfoEXT){
         .firstIndex = (i % 16) * 3,
         .indexCount = 3,
         .vertexOffset = 0,
      };
   }

   hk_CmdDrawMultiIndexedEXT(hk_cmd_buffer_to_handle(&f.cmd), ARRAY_SIZE(elems),
                             elems, 1, 0, sizeof(elems[0]), NULL);
   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   /* Verify chunk 0 actually received draws before the link, AND rolled over
    * mid-call into chunk 1. */
   CHECK(f.cs.chunk.cpu != old_chunk);
   CHECK(f.cs.stream_linked);
   CHECK(f.cs.chunk_only_linked);
   CHECK(f.cs.g17p_bind_tail.valid);
   CHECK(f.cs.scissor.size == orig_scissor_size);
   CHECK(f.cs.depth_bias.size == orig_dbias_size);
   /* Chunk 0 must have received element 0 plus fast draws before rolling over
    * (non-zero bytes strictly past a single 16B stream link). */
   const size_t chunk0_rem = (size_t)((old_chunk + chunk0_size) - chunk0_start_cur);
   size_t chunk0_last_nz = 0;
   for (size_t off = 0; off < chunk0_rem; ++off) {
      if (chunk0_start_cur[off] != 0)
         chunk0_last_nz = off;
   }
   CHECK(chunk0_last_nz >= 4u * 28u);

   /* New chunk 1 must begin with VDM VS (28B) + exact 68B HAL200 bind tail +
    * 4B draw_state_offset selector. */
   const uint8_t *new_chunk = f.cs.chunk.cpu;
   CHECK(memcmp(new_chunk + AGX_VDM_STATE_UPDATE_LENGTH, saved_tail,
                sizeof(saved_tail)) == 0);
   uint32_t selector = 0;
   memcpy(&selector,
          new_chunk + AGX_VDM_STATE_UPDATE_LENGTH +
             AGX_VDM_HAL200_BIND_TAIL_LENGTH,
          sizeof(selector));
   CHECK(selector == f.cs.g17p_draw_state.offset);

   /* Mid-call rollover re-armed on chunk 1 despite backoff, and remaining
    * elements executed on the compact fast path on chunk 1. Because chunk 1's
    * forced arm followed chunk 0's used forced arm, arm_backoff was primed to
    * HK_AGX3_ARM_BACKOFF - 1 so a healthy post-call single-draw run probes on
    * its first draw. */
   CHECK(fast->valid);
   CHECK(fast->cs_chunk_gpu == f.cs.chunk.gpu);
   CHECK(fast->arm_state == HK_AGX3_ARM_USED);
   CHECK(fast->arm_forced);
   CHECK(fast->arm_backoff == HK_AGX3_ARM_BACKOFF - 1);
   CHECK(f.cs.stats.calls == ARRAY_SIZE(elems));

   fixture_fini(&f);
}

int
main(void)
{
   test_backoff_single_draw_thrash();
   test_mixed_multidraw_and_single_draw_backoff();
   test_mixed_multidraw_and_healthy_single_draw_runs();
   test_multidraw_backoff_exemption_and_cutoff();
   test_multidraw_adversarial_degenerate();
   test_vdm_rollover_fast_bind_tail_reemit();
   test_multidraw_vdm_midcall_rollover_end_to_end();
   printf("PASS: test-hk-agx3-multidraw-vdm-fast\n");
   return 0;
}
