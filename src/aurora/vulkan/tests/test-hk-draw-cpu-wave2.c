/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for Borealis per-draw CPU fast paths (Wave 2):
 *   1. Short-hi branchless Ioto patch fits/apply equivalence & boundary cases.
 *   2. Ioto MRU digest caching + self-invalidation & launch replay fast loops.
 *   3. Expanded 64/128-entry smooth-varyings, PPP record, varying-table, and
 *      M5 pack memo caches with O(1) bitmask reset and zero-copy pack hits.
 *   4. 16-entry VDM vertex-state encoding cache in hk_agx3_publish_vertex_state().
 *   5. HAL300 inline dynamic state admission & guards (cull, front face,
 *      stencil ref/masks, depth-bias enable, primitive restart, blend
 *      constants no-op/change, early-reject guard) in
 *      hk_agx3_try_fast_direct_draw_indexed().
 */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_helpers.h"
#include "aurora/lib/agx_ppp_hal300_graphics_core.h"
#include "aurora/lib/agx_uvs.h"
#include "aurora/lib/agx_vdm_state_core.h"
#include "aurora/lib/agx_vdm_state_update_core.h"
#include "hk_agx3_ioto_program_core.h"
#include "hk_ioto_patch.h"
#include "hk_cmd_buffer.h"
#include "hk_image_view.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"

static unsigned checks;

#define CHECK(cond)                                                            \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* ---- 1. Short-hi Ioto relocation fits/apply equivalence ---- */

static void
test_short_hi_patch_equivalence(void)
{
   struct hk_ioto_patch_reloc relocs[4] = {
      { .offset = 0,  .range = 0, .short_mask = 2, .dest = { 1, 2 }, .delta = 0 },
      { .offset = 16, .range = 1, .short_mask = 2, .dest = { 3, 4 }, .delta = 0x40 },
      { .offset = 32, .range = 2, .short_mask = 2, .dest = { 5, 6 }, .delta = 0x80 },
      { .offset = 48, .range = 3, .short_mask = 2, .dest = { 7, 8 }, .delta = 0 },
   };
   const uint8_t short_relocs[4] = { 0, 1, 2, 3 };
   const uint64_t orig_addrs[4] = {
      UINT64_C(0x1000000000),
      UINT64_C(0x1000001000),
      UINT64_C(0x2000000000),
      UINT64_C(0x2000000040),
   };
   /* Range 1 shares cluster with 0; range 3 shares cluster with 2. */
   const uint8_t leaders[4] = { 0, 0, 2, 2 };

   const struct {
      uint64_t addr[4];
      bool shared;
      bool expect_fit;
   } cases[] = {
      /* All fit (hi < 128), non-shared. */
      { { UINT64_C(0x0000001000), UINT64_C(0x7f00000000),
          UINT64_C(0x7fffffff00), UINT64_C(0x0000000000) },
        false, true },
      /* Exact boundary: hi = 127 fits (0x7fffffffc0 + 0x0 == 0x7fffffffc0). */
      { { UINT64_C(0x7fffffffc0), UINT64_C(0x7fffffff80),
          UINT64_C(0x7fffffff00), UINT64_C(0x7fffffffc0) },
        false, true },
      /* Carry across 39-bit boundary: 0x7fffffffc0 + 0x40 = 0x8000000000 (hi=128). */
      { { UINT64_C(0x1000000000), UINT64_C(0x7fffffffc0),
          UINT64_C(0x1000000000), UINT64_C(0x1000000000) },
        false, false },
      /* Direct hi = 128 on last reloc fails. */
      { { UINT64_C(0x1000000000), UINT64_C(0x1000000000),
          UINT64_C(0x1000000000), UINT64_C(0x8000000000) },
        false, false },
      /* Shared cluster matching deltas fits. */
      { { UINT64_C(0x1100000000), UINT64_C(0x1100001000),
          UINT64_C(0x2200000000), UINT64_C(0x2200000040) },
        true, true },
      /* Shared cluster mismatched delta on range 3 fails. */
      { { UINT64_C(0x1100000000), UINT64_C(0x1100001000),
          UINT64_C(0x2200000000), UINT64_C(0x2200000080) },
        true, false },
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      struct agx3_ioto_uniform_range ranges[4] = {0};
      for (unsigned i = 0; i < 4; ++i)
         ranges[i].address = cases[c].addr[i];

      const bool ref_fit = hk_ioto_patch_compact_fits(
         cases[c].shared, 4, orig_addrs, leaders, 4, short_relocs, relocs,
         ranges);
      const bool fast_all = hk_ioto_patch_compact_fits_all_short_hi(
         cases[c].shared, 4, orig_addrs, leaders, 4, relocs, ranges);
      const bool fast_short = hk_ioto_patch_compact_fits_short_hi(
         cases[c].shared, 4, orig_addrs, leaders, 4, short_relocs, relocs,
         ranges);
      CHECK(ref_fit == cases[c].expect_fit);
      CHECK(fast_all == ref_fit);
      CHECK(fast_short == ref_fit);

      if (ref_fit) {
         uint8_t ref_bytes[64], fast_bytes[64];
         memset(ref_bytes, 0xa5, sizeof(ref_bytes));
         memset(fast_bytes, 0xa5, sizeof(fast_bytes));
         hk_ioto_patch_relocs_apply(relocs, 4, ranges, ref_bytes);
         hk_ioto_patch_relocs_apply_short_hi(relocs, 4, ranges, fast_bytes);
         CHECK(memcmp(ref_bytes, fast_bytes, sizeof(ref_bytes)) == 0);
      }
   }

   /* Mixed short_hi_only (subset of relocs are short_mask == 2, others == 0). */
   struct hk_ioto_patch_reloc mixed_relocs[3] = {
      { .offset = 0,  .range = 0, .short_mask = 0, .dest = { 1, 2 }, .delta = 0 },
      { .offset = 16, .range = 1, .short_mask = 2, .dest = { 3, 4 }, .delta = 0 },
      { .offset = 32, .range = 2, .short_mask = 0, .dest = { 5, 6 }, .delta = 0 },
   };
   const uint8_t mixed_short[1] = { 1 };
   struct agx3_ioto_uniform_range mr[3] = {
      { .address = UINT64_C(0x9000000000) }, /* non-short: hi=144 allowed */
      { .address = UINT64_C(0x7f00000000) }, /* short_hi: hi=127 fits */
      { .address = UINT64_C(0xa000000000) },
   };
   CHECK(hk_ioto_patch_compact_fits(false, 3, NULL, NULL, 1, mixed_short,
                                    mixed_relocs, mr));
   CHECK(hk_ioto_patch_compact_fits_short_hi(
      false, 3, NULL, NULL, 1, mixed_short, mixed_relocs, mr));
   mr[1].address = UINT64_C(0x8000000000);
   CHECK(!hk_ioto_patch_compact_fits(false, 3, NULL, NULL, 1, mixed_short,
                                     mixed_relocs, mr));
   CHECK(!hk_ioto_patch_compact_fits_short_hi(
      false, 3, NULL, NULL, 1, mixed_short, mixed_relocs, mr));
}

/* ---- Shared minimal M5/G17P fixture ---- */

struct wave2_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *usc_map;
   uint8_t *root_map;
   uint8_t *vdm_buf;
};

static void
wave2_fixture_init(struct wave2_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t cap = 64 * 1024;

   f->ioto_map = calloc(1, cap);
   f->main_map = calloc(1, cap);
   f->usc_map = calloc(1, cap);
   f->root_map = calloc(1, cap);
   f->vdm_buf = calloc(1, 32768);
   CHECK(f->ioto_map && f->main_map && f->usc_map && f->root_map && f->vdm_buf);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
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
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   f->cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   list_inithead(&f->cmd.control_streams);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.streams.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.alias_link);
   util_dynarray_init(&f->cmd.sync_pass_records, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);
   util_dynarray_init(&f->cmd.alias_sites, NULL);
   util_dynarray_init(&f->cmd.oq_ends, NULL);
   util_dynarray_init(&f->cmd.meta_push_saves, NULL);
   util_dynarray_init(&f->cmd.large_bos, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_sites, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_refs, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_bos, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_border_uab_sets, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_minmax_uab_sets, NULL);
   util_dynarray_init(&f->cmd.cover_copies, NULL);
   util_dynarray_init(&f->cmd.event_cmds, NULL);
   util_dynarray_init(&f->cmd.oq_segments, NULL);
   util_dynarray_init(&f->cmd.oq_merges, NULL);
   util_dynarray_init(&f->cmd.oq_merged_available, NULL);
   util_dynarray_init(&f->cmd.render_pack_undef_alias_va, NULL);
   util_dynarray_init(&f->cmd.render_pack_undef_alias_images, NULL);

   f->arena_va = (struct agx_va){ .addr = shader_base + 0x20000, .size_B = cap };
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = cap, .refcnt = 1 };
   f->shader_va = (struct agx_va){ .addr = shader_base + 0x40000, .size_B = 4096 };
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1 };
   f->main_va = (struct agx_va){ .addr = UINT64_C(0x1000100000), .size_B = cap };
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = cap, .refcnt = 1 };

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = cap,
   };
   /* For HAL300, hk_pool_vdm_alloc() uses uploader.main; keep VA inside
    * AGX_M5_DRIVER_BASE window (0x1000000000+) so agx_m5_vdm_compact succeeds. */
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = cap;
   f->cmd.uploader.main.cpu_cached = true;

   f->cmd.uploader.usc.map = f->usc_map;
   f->cmd.uploader.usc.base = UINT64_C(0x1000200000);
   f->cmd.uploader.usc.capacity = cap;

   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = UINT64_C(0x1000300000);
   f->cmd.uploader.root.capacity = cap;
   f->cmd.uploader.root.cpu_cached = true;

   f->cs.type = HK_CS_VDM;
   f->cs.start = f->vdm_buf;
   f->cs.current = f->vdm_buf;
   f->cs.end = f->vdm_buf + 32768;
   f->cs.chunk.cpu = f->vdm_buf;
   f->cs.chunk.gpu = UINT64_C(0x1000400000);
   f->cs.g17p_primitive_bound = 16;
   f->cmd.current_cs.gfx = &f->cs;
   f->cmd.used_gfx = true;
}

static void
wave2_fixture_fini(struct wave2_fixture *f)
{
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.oq_ends);
   util_dynarray_fini(&f->cmd.meta_push_saves);
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cmd.lazy_twin_sites);
   util_dynarray_fini(&f->cmd.lazy_twin_refs);
   util_dynarray_fini(&f->cmd.lazy_twin_bos);
   util_dynarray_fini(&f->cmd.lazy_twin_border_uab_sets);
   util_dynarray_fini(&f->cmd.lazy_twin_minmax_uab_sets);
   util_dynarray_fini(&f->cmd.cover_copies);
   util_dynarray_fini(&f->cmd.event_cmds);
   util_dynarray_fini(&f->cmd.oq_segments);
   util_dynarray_fini(&f->cmd.oq_merges);
   util_dynarray_fini(&f->cmd.oq_merged_available);
   util_dynarray_fini(&f->cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&f->cmd.render_pack_undef_alias_images);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->ioto_map);
   free(f->main_map);
   free(f->usc_map);
   free(f->root_map);
   free(f->vdm_buf);
}

/* ---- 2. Ioto MRU digest caching + self-invalidation & launch replay ---- */

static void
test_ioto_mru_digest_and_replay(void)
{
   struct wave2_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   wave2_fixture_init(f, AGX_CHIP_G17S);

   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   CHECK(vs_api != NULL);
   vs_api->vk.stage = MESA_SHADER_VERTEX;

   struct hk_shader *vs = &vs_api->variants[HK_VS_VARIANT_HW];
   vs->compiled = true;
   vs->info.stage = MESA_SHADER_VERTEX;
   vs->b.info.stage = MESA_SHADER_VERTEX;
   vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;
   vs->info.agx3_uses_root = true;
   vs->info.agx3_root_uniform = 8;
   vs->b.info.agx3_root_uniform_usage_valid = true;
   vs->b.info.agx3_main_uses_root_uniform = true;
   vs->b.info.agx3_uniform_dma_count = 1;
   vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = vs->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 24,
      .halfs = 12,
   };

   struct hk_linked_shader linked = {0};
   linked.b.bo = &f->shader_bo;
   linked.b.entry_offset = 0x80;
   linked.b.size = 256;
   linked.b.nr_gprs = 16;
   linked.b.g17p_compiler_d_valid = true;
   linked.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &linked;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };

   /* Publish 3 distinct roots (all inside < 512 GiB -> all_short_hi path). */
   const uint64_t roots[3] = {
      UINT64_C(0x120000000),
      UINT64_C(0x120001000),
      UINT64_C(0x120002000),
   };
   uint64_t progs[3] = {0};
   for (unsigned i = 0; i < 3; ++i) {
      gfx->root = roots[i];
      progs[i] = hk_upload_usc_words(&f->cmd, vs, &linked);
      CHECK(progs[i] != 0);
   }
   CHECK(progs[0] != progs[1] && progs[1] != progs[2] && progs[0] != progs[2]);
   CHECK(gfx->g17p_ioto[0].history_count == 2);
   CHECK(gfx->g17p_ioto[0].mru_digest_program == progs[2]);

   /* Replaying roots[0] and roots[1] must hit history without allocating. */
   const uint32_t cursor_before = f->cmd.ioto.cursor;
   for (unsigned iter = 0; iter < 4; ++iter) {
      for (unsigned i = 0; i < 3; ++i) {
         gfx->root = roots[i];
         const uint64_t p = hk_upload_usc_words(&f->cmd, vs, &linked);
         CHECK(p == progs[i]);
      }
   }
   CHECK(f->cmd.ioto.cursor == cursor_before);

   /* External mutation of loader_program must self-invalidate mru_digest. */
   gfx->root = roots[2];
   CHECK(hk_upload_usc_words(&f->cmd, vs, &linked) == progs[2]);
   gfx->g17p_ioto[0].loader_program = UINT64_C(0x100003ff00);
   gfx->g17p_ioto[0].loader_ranges[0].address = UINT64_C(0x120009000);
   /* Demoting this mutated MRU must recompute its digest (not reuse old!). */
   gfx->root = UINT64_C(0x120003000);
   const uint64_t p3 = hk_upload_usc_words(&f->cmd, vs, &linked);
   CHECK(p3 != 0 && p3 != progs[2]);
   /* Returning to roots[2] must never falsely return 0x100003ff00. */
   gfx->root = roots[2];
   const uint64_t p2_again = hk_upload_usc_words(&f->cmd, vs, &linked);
   CHECK(p2_again != UINT64_C(0x100003ff00));

   /* Reset clears mru_digest_program and sets_slice dedup cache cleanly. */
   gfx->agx3_sets_slice_count = 3;
   gfx->agx3_sets_slice_next = 3;
   hk_reset_cmd_buffer_quiesced(&f->cmd, 0, true);
   CHECK(gfx->g17p_ioto[0].mru_digest_program == 0);
   CHECK(gfx->agx3_sets_slice_count == 0);
   CHECK(gfx->agx3_sets_slice_next == 0);

   free(vs_api);
   wave2_fixture_fini(f);
   free(f);
}

/* ---- 3. Expanded 64/128-entry caches + O(1) bitmask reset + zero-copy ---- */

static void
test_expanded_caches_and_o1_reset(void)
{
   struct wave2_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   wave2_fixture_init(f, AGX_CHIP_G17S);

   /* 3a. 128-entry PPP record cache spanning both 64-bit mask words. */
   CHECK(HK_PPP_RECORD_CACHE_SIZE == 128u);
   uint8_t recs[96][16];
   uint64_t gpus[96];
   bool saw_lo = false, saw_hi = false;
   for (unsigned i = 0; i < 96; ++i) {
      memset(recs[i], 0, sizeof(recs[i]));
      recs[i][0] = (uint8_t)(i + 1);
      recs[i][4] = (uint8_t)(i * 7 + 3);
      recs[i][8] = (uint8_t)(i * 13 + 5);
      gpus[i] = UINT64_C(0x100001000) + (uint64_t)i * 64u;
      const uint32_t slot = hk_ppp_record_cache_slot(recs[i], sizeof(recs[i]));
      if (slot < 64u)
         saw_lo = true;
      else
         saw_hi = true;
      hk_ppp_record_cache_insert(&f->cmd, recs[i], sizeof(recs[i]), gpus[i]);
   }
   CHECK(saw_lo && saw_hi);
   CHECK(f->cmd.ppp_record_cache_valid_mask[0] != 0);
   CHECK(f->cmd.ppp_record_cache_valid_mask[1] != 0);

   /* Direct bench-style clear of used_ppp_record_cache must invalidate. */
   f->cmd.used_ppp_record_cache = false;
   uint64_t out_gpu = 0;
   CHECK(!hk_ppp_record_cache_lookup(&f->cmd, recs[0], sizeof(recs[0]), &out_gpu));
   hk_ppp_record_cache_insert(&f->cmd, recs[0], sizeof(recs[0]), gpus[0]);
   CHECK(hk_ppp_record_cache_lookup(&f->cmd, recs[0], sizeof(recs[0]), &out_gpu));
   CHECK(out_gpu == gpus[0]);
   CHECK(util_bitcount64(f->cmd.ppp_record_cache_valid_mask[0]) +
            util_bitcount64(f->cmd.ppp_record_cache_valid_mask[1]) ==
         1);

   /* 3b. 64-entry M5 PPP pack memo: slots >= 32, zero-copy exact hit, and
    * non-mutating program-only repatch into scratch. */
   CHECK(HK_M5_PPP_PACK_MEMO_SIZE == 64u);
   struct agx_ppp_hal300_graphics_fields base_f = {
      .fragment_program = UINT64_C(0x1000010000),
      .rasterizer_discard = false,
      .cull_mode = VK_CULL_MODE_BACK_BIT,
      .front_face_ccw = true,
      .depth_active = true,
      .depth_compare = VK_COMPARE_OP_LESS,
      .depth_write = true,
      .stencil_active = true,
      .uvs_words = 4,
   };
   bool saw_pack_hi32 = false;
   for (unsigned ref = 0; ref < 48; ++ref) {
      struct agx_ppp_hal300_graphics_fields fld = base_f;
      fld.front_stencil_reference = ref;
      struct agx_ppp_hal300_graphics_core scratch;
      const struct agx_ppp_hal300_graphics_core *res =
         hk_m5_ppp_pack_memo_get_or_pack_ptr(&f->cmd, AGX_CHIP_G17S, &fld,
                                             &scratch);
      CHECK(res != NULL);
      /* Exact second call must return pointer into cmd->m5_ppp_pack_memo
       * (zero-copy, not &scratch). */
      struct agx_ppp_hal300_graphics_core scratch2;
      const struct agx_ppp_hal300_graphics_core *hit =
         hk_m5_ppp_pack_memo_get_or_pack_ptr(&f->cmd, AGX_CHIP_G17S, &fld,
                                             &scratch2);
      CHECK(hit != NULL && hit != &scratch2);
      if (f->cmd.m5_ppp_pack_memo_valid >> 32)
         saw_pack_hi32 = true;
   }
   CHECK(saw_pack_hi32);

   /* Program-only repatch returns &scratch and keeps cached entry intact. */
   struct agx_ppp_hal300_graphics_fields fld0 = base_f;
   fld0.front_stencil_reference = 47;
   struct agx_ppp_hal300_graphics_fields fld_repatch = fld0;
   fld_repatch.fragment_program = UINT64_C(0x1000020000);
   struct agx_ppp_hal300_graphics_core scratch_repatch, ref_repatch;
   const struct agx_ppp_hal300_graphics_core *rp =
      hk_m5_ppp_pack_memo_get_or_pack_ptr(&f->cmd, AGX_CHIP_G17S, &fld_repatch,
                                          &scratch_repatch);
   CHECK(rp == &scratch_repatch);
   CHECK(agx_ppp_hal300_graphics_core_pack(AGX_CHIP_G17S, &fld_repatch,
                                           &ref_repatch));
   CHECK(memcmp(rp->bytes, ref_repatch.bytes, sizeof(rp->bytes)) == 0);
   CHECK(hk_m5_ppp_pack_memo_lookup(&f->cmd, &fld0) != NULL);

   /* 3c. 64-entry varying table cache spanning slots >= 32 + O(1) reset. */
   CHECK(HK_VARYING_TABLE_CACHE_SIZE == 64u);
   uint32_t vwords[4];
   bool saw_vt_hi32 = false;
   for (unsigned i = 0; i < 48; ++i) {
      vwords[0] = 0x1000u + i;
      vwords[1] = 0x2000u + i * 3u;
      vwords[2] = 0x3000u + i * 5u;
      vwords[3] = 0x4000u + i * 7u;
      const uint64_t a1 =
         hk_cmd_upload_varying_table(&f->cmd, vwords, sizeof(vwords), 64);
      const uint64_t a2 =
         hk_cmd_upload_varying_table(&f->cmd, vwords, sizeof(vwords), 64);
      CHECK(a1 != 0 && a1 == a2);
      if (f->cmd.varying_table_cache_valid_mask >> 32)
         saw_vt_hi32 = true;
   }
   CHECK(saw_vt_hi32);

   /* 3d. 64-entry g17p_smooth_memo spanning slots >= 32 + O(1) reset. */
   CHECK(HK_G17P_SMOOTH_MEMO_SLOTS == 64u);
   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   CHECK(vs_api != NULL);
   vs_api->vk.stage = MESA_SHADER_VERTEX;
   struct hk_shader *vs = &vs_api->variants[HK_VS_VARIANT_HW];
   vs->compiled = true;
   vs->info.stage = MESA_SHADER_VERTEX;
   vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;
   vs->info.uvs.size = 8;
   vs->info.uvs.user_size = 4;
   vs->info.uvs.components[VARYING_SLOT_VAR0] = 4;

   struct hk_linked_shader *linked_arr = calloc(48, sizeof(*linked_arr));
   CHECK(linked_arr != NULL);
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   f->cmd.state.gfx.linked_varyings_vs = vs;
   f->cmd.state.gfx.linked_varyings.slots[VARYING_SLOT_VAR0] = 4;
   f->cmd.state.gfx.topology = AGX_PRIMITIVE_TRIANGLES;

   bool saw_smooth_hi32 = false;
   for (unsigned i = 0; i < 48; ++i) {
      linked_arr[i].b.cf.nr_bindings = 1;
      linked_arr[i].b.cf.nr_cf = 4;
      linked_arr[i].b.cf.bindings[0] = (struct agx_cf_binding){
         .slot = VARYING_SLOT_VAR0,
         .count = 4,
         .smooth = true,
         .perspective = false,
      };
      CHECK(hk_g17p_smooth_varyings_supported(&f->cmd, &linked_arr[i]));
      CHECK(hk_g17p_smooth_varyings_supported(&f->cmd, &linked_arr[i]));
      if (f->cmd.state.gfx.g17p_smooth_memo_valid_mask >> 32)
         saw_smooth_hi32 = true;
   }
   CHECK(saw_smooth_hi32);

   /* O(1) reset clears all valid bitmasks. */
   hk_reset_cmd_buffer_quiesced(&f->cmd, 0, true);
   CHECK(!f->cmd.used_ppp_record_cache);
   CHECK(f->cmd.ppp_record_cache_valid_mask[0] == 0);
   CHECK(f->cmd.ppp_record_cache_valid_mask[1] == 0);
   CHECK(!f->cmd.used_varying_table_cache);
   CHECK(f->cmd.varying_table_cache_valid_mask == 0);
   CHECK(f->cmd.state.gfx.g17p_smooth_memo_valid_mask == 0);

   free(linked_arr);
   free(vs_api);
   wave2_fixture_fini(f);
   free(f);
}

/* ---- 4. 16-entry VDM vertex-state cache in hk_agx3_publish_vertex_state ---- */

static void
test_vdm_update_16_entry_cache(void)
{
   struct wave2_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   wave2_fixture_init(f, AGX_CHIP_G17S);

   const unsigned n_vs = 16;
   struct hk_api_shader *vs_apis[16] = {0};
   struct hk_linked_shader linked_vs[16];
   memset(linked_vs, 0, sizeof(linked_vs));
   for (unsigned i = 0; i < n_vs; ++i) {
      vs_apis[i] = calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
      CHECK(vs_apis[i] != NULL);
      vs_apis[i]->vk.stage = MESA_SHADER_VERTEX;
      struct hk_shader *hw_vs = &vs_apis[i]->variants[HK_VS_VARIANT_HW];
      hw_vs->compiled = true;
      hw_vs->info.stage = MESA_SHADER_VERTEX;
      hw_vs->b.info.stage = MESA_SHADER_VERTEX;
      hw_vs->info.agx3_uses_root = true;
      hw_vs->info.agx3_root_uniform = 8;
      hw_vs->info.uvs.size = 4;
      hw_vs->b.info.agx3_root_uniform_usage_valid = true;
      hw_vs->b.info.agx3_main_uses_root_uniform = true;
      hw_vs->b.info.agx3_uniform_dma_count = 1;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 24,
         .halfs = 12,
      };
      hw_vs->agx3_vdm_state_update.source_layout =
         AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;
      hw_vs->agx3_vdm_state_update.template_info.raw_state_load_count_12 = 1;
      hw_vs->agx3_vdm_state_update.template_info.raw_state_load_count_18 =
         (uint16_t)(1 + (i & 3u));
      hw_vs->agx3_vdm_state_update.template_info.raw_vs_output_count_0 = 4;
      hw_vs->agx3_vdm_state_update.template_info.raw_vs_output_selector = 1;

      linked_vs[i].b.bo = &f->shader_bo;
      linked_vs[i].b.entry_offset = 0x80 + i * 0x80;
      linked_vs[i].b.size = 128;
      linked_vs[i].b.nr_gprs = 16;
      linked_vs[i].b.g17p_compiler_d_valid = true;
      linked_vs[i].b.g17p_compiler_d = 16;
   }

   struct hk_api_shader *fs_api =
      calloc(1, sizeof(*fs_api) + sizeof(fs_api->variants[0]));
   CHECK(fs_api != NULL);
   fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   struct hk_shader *fs = &fs_api->variants[0];
   fs->compiled = true;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;

   struct hk_linked_shader linked_fs = {0};
   linked_fs.b.bo = &f->shader_bo;
   linked_fs.b.entry_offset = 0x900;
   linked_fs.b.size = 128;
   linked_fs.b.nr_gprs = 16;
   linked_fs.b.g17p_compiler_d_valid = true;
   linked_fs.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs;
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_vs.key.prolog.hw = true;
   gfx->fast_link_fs.valid = true;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.first_draw_seen = true;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };

   struct agx_ppp_hal300_graphics_fields init_f = {
      .fragment_program = UINT64_C(0x1000010000),
      .cull_mode = VK_CULL_MODE_NONE,
      .front_face_ccw = true,
      .uvs_words = 4,
   };
   CHECK(agx_ppp_hal300_graphics_core_pack(AGX_CHIP_G17S, &init_f,
                                           &f->cs.m5_ppp_emitted_state));
   f->cs.m5_ppp_emitted = init_f;
   f->cs.m5_ppp_emitted_valid = true;
   f->cs.agx3_active_context_selector_valid = true;
   f->cs.agx3_raw_active_context_selector = 0x00000000;

   struct vk_dynamic_graphics_state *dyn = &f->cmd.vk.dynamic_graphics_state;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   vk_dynamic_graphics_state_clear_dirty(dyn);

   /* Drive hk_m5_flush_dynamic_state_fast() -> hk_agx3_publish_vertex_state()
    * across 16 VS shaders via hk_CmdDraw() (direct_draw_fast kept off). */
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f->cmd);
   struct agx_vdm_state_update first_encoded[16];
   for (unsigned i = 0; i < n_vs; ++i) {
      gfx->direct_draw_fast.valid = false;
      gfx->shaders[MESA_SHADER_VERTEX] = vs_apis[i];
      gfx->linked[MESA_SHADER_VERTEX] = &linked_vs[i];
      gfx->descriptors.root.push[0] = (uint8_t)(i + 1);
      hk_root_mark_dirty(&gfx->descriptors);
      hk_CmdDraw(cb, 3, 1, 0, 0);
      CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
      CHECK(gfx->g17p_vdm_update_memo.valid);
      CHECK(gfx->g17p_vdm_update_memo.key.hw_vs ==
            &vs_apis[i]->variants[HK_VS_VARIANT_HW]);
      first_encoded[i] = gfx->g17p_vdm_update_memo.encoded;
   }
   CHECK(util_bitcount(gfx->g17p_vdm_update_cache_valid_mask) >= 4);

   /* Pick a non-MRU shader currently resident in the 16-entry cache so the
    * switch deterministically misses the 1-entry memo and hits the cache. */
   unsigned hit_idx = n_vs;
   unsigned hit_slot = HK_G17P_VDM_UPDATE_CACHE_SLOTS;
   for (unsigned s = 0; s < HK_G17P_VDM_UPDATE_CACHE_SLOTS && hit_idx == n_vs;
        ++s) {
      if (!(gfx->g17p_vdm_update_cache_valid_mask & BITFIELD_BIT(s)))
         continue;
      for (unsigned i = 0; i < n_vs - 1; ++i) {
         if (gfx->g17p_vdm_update_cache[s].key.hw_vs ==
             &vs_apis[i]->variants[HK_VS_VARIANT_HW]) {
            hit_idx = i;
            hit_slot = s;
            break;
         }
      }
   }
   CHECK(hit_idx < n_vs - 1);
   CHECK(hit_slot < HK_G17P_VDM_UPDATE_CACHE_SLOTS);

   /* Switch back to hit_idx with a new root -> misses 1-entry memo (last VS),
    * hits 16-entry cache, refreshes memo key/encoded/pipeline_program without
    * re-encoding (leaving the cached slot's original pipeline pair intact). */
   gfx->direct_draw_fast.valid = false;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_apis[hit_idx];
   gfx->linked[MESA_SHADER_VERTEX] = &linked_vs[hit_idx];
   gfx->descriptors.root.push[0] = 0x99;
   hk_root_mark_dirty(&gfx->descriptors);
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(gfx->g17p_vdm_update_memo.valid);
   CHECK(gfx->g17p_vdm_update_memo.key.hw_vs ==
         &vs_apis[hit_idx]->variants[HK_VS_VARIANT_HW]);
   CHECK(gfx->g17p_vdm_update_memo.encoded.length ==
         first_encoded[hit_idx].length);
   /* Bytes outside pipeline pair [8..15] match initial encode verbatim, and
    * bytes [8..15] match the updated pipeline_program. */
   CHECK(memcmp(gfx->g17p_vdm_update_memo.encoded.bytes,
                first_encoded[hit_idx].bytes, 8) == 0);
   CHECK(memcmp(gfx->g17p_vdm_update_memo.encoded.bytes + 16,
                first_encoded[hit_idx].bytes + 16,
                first_encoded[hit_idx].length - 16) == 0);
   struct agx_vdm_state_vertex_pipeline_pair expected_pair;
   const uint32_t raw_tpl =
      vs_apis[hit_idx]->variants[HK_VS_VARIANT_HW]
         .agx3_vdm_state_update.template_info.raw_state_load_count_18 << 3;
   CHECK(agx_vdm_state_vertex_pipeline_pair_pack(
      AGX_CHIP_G17S, gfx->g17p_vdm_update_memo.pipeline_program, raw_tpl,
      &expected_pair));
   CHECK(memcmp(expected_pair.bytes, first_encoded[hit_idx].bytes + 8,
                sizeof(expected_pair.bytes)) != 0);
   CHECK(memcmp(gfx->g17p_vdm_update_memo.encoded.bytes + 8,
                expected_pair.bytes, sizeof(expected_pair.bytes)) == 0);
   CHECK(memcmp(gfx->g17p_vdm_update_cache[hit_slot].encoded.bytes + 8,
                first_encoded[hit_idx].bytes + 8,
                sizeof(expected_pair.bytes)) == 0);

   /* Invalidation & reset clear the 16-entry cache mask. */
   hk_cmd_invalidate_graphics_state(&f->cmd);
   CHECK(gfx->g17p_vdm_update_cache_valid_mask == 0);
   gfx->g17p_vdm_update_cache_valid_mask = 0xffffu;
   f->cmd.g17p_gfx_caches_used = true;
   hk_reset_cmd_buffer_quiesced(&f->cmd, 0, true);
   CHECK(gfx->g17p_vdm_update_cache_valid_mask == 0);

   for (unsigned i = 0; i < n_vs; ++i)
      free(vs_apis[i]);
   free(fs_api);
   wave2_fixture_fini(f);
   free(f);
}

/* ---- 5. HAL300 fast direct draw inline dynamic state admission & guards ---- */

static void
test_m5_fast_direct_draw_dyn_state(void)
{
   struct wave2_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   wave2_fixture_init(f, AGX_CHIP_G17S);

   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   struct hk_api_shader *fs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   CHECK(vs_api && fs_api);
   vs_api->vk.stage = MESA_SHADER_VERTEX;
   fs_api->vk.stage = MESA_SHADER_FRAGMENT;

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   hw_vs->compiled = true;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;

   struct hk_shader *fs = &fs_api->variants[0];
   fs->compiled = true;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;

   struct hk_linked_shader linked_vs = {0}, linked_fs = {0};
   linked_vs.b.bo = &f->shader_bo;
   linked_vs.b.entry_offset = 0x80;
   linked_vs.b.size = 256;
   linked_vs.b.nr_gprs = 16;
   linked_vs.b.g17p_compiler_d_valid = true;
   linked_vs.b.g17p_compiler_d = 16;

   linked_fs.b.bo = &f->shader_bo;
   linked_fs.b.entry_offset = 0x200;
   linked_fs.b.size = 256;
   linked_fs.b.nr_gprs = 16;
   linked_fs.b.g17p_compiler_d_valid = true;
   linked_fs.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs;
   gfx->root = f->cmd.uploader.root.base;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.first_draw_seen = true;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.active_depth = true;
   gfx->render.active_stencil = true;
   gfx->render.depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
   gfx->render.stencil_att.vk_format = VK_FORMAT_S8_UINT;
   struct hk_image_view dummy_stencil_iview = {0};
   gfx->render.stencil_att.iview = &dummy_stencil_iview;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };

   struct agx_ppp_hal300_graphics_fields init_f = {
      .fragment_program = UINT64_C(0x1000010000),
      .rasterizer_discard = false,
      .cull_mode = VK_CULL_MODE_BACK_BIT,
      .front_face_ccw = true,
      .depth_bias_enable = false,
      .depth_active = false,
      .stencil_active = true,
      .front_stencil_reference = 1,
      .back_stencil_reference = 2,
      .front_stencil = 0x11111111u,
      .back_stencil = 0x11111111u,
      .uvs_words = 4,
   };
   CHECK(agx_ppp_hal300_graphics_core_pack(AGX_CHIP_G17S, &init_f,
                                           &f->cs.m5_ppp_emitted_state));
   f->cs.m5_ppp_emitted = init_f;
   f->cs.m5_ppp_emitted_valid = true;

   struct vk_dynamic_graphics_state *dyn = &f->cmd.vk.dynamic_graphics_state;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->ia.primitive_restart_enable = false;
   dyn->ia.primitive_restart_index = 0xffffu;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.depth_bias.enable = false;
   dyn->rs.depth_bias.constant_factor = 2.0f;
   dyn->rs.depth_bias.slope_factor = 1.0f;
   dyn->ds.stencil.test_enable = true;
   dyn->ds.stencil.front = (struct vk_stencil_test_face_state){
      .op = {
         .fail = VK_STENCIL_OP_KEEP,
         .pass = VK_STENCIL_OP_REPLACE,
         .depth_fail = VK_STENCIL_OP_KEEP,
         .compare = VK_COMPARE_OP_ALWAYS,
      },
      .compare_mask = 0xff,
      .write_mask = 0xff,
      .reference = 1,
   };
   dyn->ds.stencil.back = dyn->ds.stencil.front;
   dyn->ds.stencil.back.reference = 2;
   dyn->generation = 1;
   vk_dynamic_graphics_state_clear_dirty(dyn);

   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   memset(fast, 0, sizeof(*fast));
   fast->valid = true;
   fast->is_native_agx3 = false;
   fast->indexed = true;
   fast->cs = &f->cs;
   fast->cs_chunk_gpu = f->cs.chunk.gpu;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = gfx->descriptors.non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = gfx->root;
   fast->sync_epoch = f->cmd.sync.epoch;
   fast->hw_vs = hw_vs;
   fast->linked_vs = &linked_vs;
   fast->fs = fs;
   fast->linked_fs = &linked_fs;
   fast->topology = AGX_PRIMITIVE_TRIANGLES;
   fast->index_size = AGX_INDEX_SIZE_U16;
   fast->restart_enable = false;
   fast->restart_index = 0xffffu;
   fast->index_buffer = (struct hk_addr_range){
      .addr = UINT64_C(0x140000000), .range = 4096 };
   gfx->index.buffer = fast->index_buffer;
   gfx->index.size = AGX_INDEX_SIZE_U16;

   /* 1. Toggle cull mode + front face -> stays on fast path and emits PPP. */
   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   dyn->rs.front_face = VK_FRONT_FACE_CLOCKWISE;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_FRONT_FACE);
   dyn->generation++;
   uint8_t *before = f->cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(fast->dyn_generation == dyn->generation);
   CHECK(f->cs.m5_ppp_emitted.cull_mode == VK_CULL_MODE_FRONT_BIT);
   CHECK(f->cs.m5_ppp_emitted.front_face_ccw == false);
   const ptrdiff_t changed_bytes = (uint8_t *)f->cs.current - before;
   CHECK(changed_bytes > 0);

   /* 2. Re-dirty cull mode with SAME value -> zero PPP bytes emitted. */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE);
   dyn->generation++;
   before = f->cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((uint8_t *)f->cs.current - before < changed_bytes);

   /* 3. Update stencil ref + compare/write mask -> stays on fast path. */
   dyn->ds.stencil.front.reference = 0x5a;
   dyn->ds.stencil.front.compare_mask = 0x7f;
   dyn->ds.stencil.front.write_mask = 0x0f;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
   dyn->generation++;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(f->cs.m5_ppp_emitted.front_stencil_reference == 0x5a);
   const uint32_t st_word_a = f->cs.m5_ppp_emitted.front_stencil;
   CHECK(st_word_a != init_f.front_stencil);

   /* Changing write_mask again changes front_stencil; restoring reverts it. */
   dyn->ds.stencil.front.write_mask = 0x33;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
   dyn->generation++;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(f->cs.m5_ppp_emitted.front_stencil != st_word_a);

   dyn->ds.stencil.front.write_mask = 0x0f;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
   dyn->generation++;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(f->cs.m5_ppp_emitted.front_stencil == st_word_a);

   /* 4. Depth bias enable ON -> updates depth_bias_enable & commits dbias_is_int. */
   CHECK(f->cs.cr.dbias_is_int == U_TRISTATE_UNSET);
   dyn->rs.depth_bias.enable = true;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE);
   dyn->generation++;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(f->cs.m5_ppp_emitted.depth_bias_enable == true);
   CHECK(f->cs.cr.dbias_is_int == U_TRISTATE_NO);

   /* Mismatched dbias_is_int (e.g. D16_UNORM requires YES while cs has NO)
    * must decline cleanly without mutating cs->current or dirty bits. */
   gfx->render.depth_att.vk_format = VK_FORMAT_D16_UNORM;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE);
   dyn->generation++;
   before = f->cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(f->cs.current == before);
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE));
   gfx->render.depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
   vk_dynamic_graphics_state_clear_dirty(dyn);
   fast->dyn_generation = dyn->generation;

   /* 5. Blend constants: no-op stays on fast path; changed value declines. */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS);
   dyn->generation++;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));

   dyn->cb.blend_constants[0] = 0.75f;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS);
   dyn->generation++;
   before = f->cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(f->cs.current == before);
   dyn->cb.blend_constants[0] = 0.0f;
   vk_dynamic_graphics_state_clear_dirty(dyn);
   fast->dyn_generation = dyn->generation;

   /* 6. Primitive restart enable ON:
    *   - declines when !cs->restart_index_set
    *   - declines when cs->restart_index != dyn->ia.primitive_restart_index
    *   - succeeds when cs->restart_index_set && matches! */
   f->cs.restart_index_set = false;
   dyn->ia.primitive_restart_enable = true;
   dyn->ia.primitive_restart_index = 0xffffu;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   dyn->generation++;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));

   f->cs.restart_index_set = true;
   f->cs.restart_index = 0x1234u;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));

   f->cs.restart_index = 0xffffu;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(fast->restart_enable == true);

   dyn->ia.primitive_restart_enable = false;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   dyn->generation++;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(fast->restart_enable == false);

   /* 7. Unsupported dynamic state (e.g. VP_VIEWPORTS) declines cleanly. */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   before = f->cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(f->cs.current == before);
   vk_dynamic_graphics_state_clear_dirty(dyn);
   fast->dyn_generation = dyn->generation;

   /* 8. DS_STENCIL_WRITE_MASK with early-reject-capable FS declines cleanly. */
   fs->b.info.writes_sample_mask = true;
   fs->b.info.depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
   dyn->generation++;
   before = f->cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(&f->cmd, 3, 1, 0, 0, 0));
   CHECK(f->cs.current == before);

   free(vs_api);
   free(fs_api);
   wave2_fixture_fini(f);
   free(f);
}

/* ---- 6. Compact 16B relocs, LDIMM bit-exactness, immutable rodata/heap
 *         reloc elision, partitioned long/short-hi patching & 8-entry LRU ---- */

static uint64_t
ref_ldimm_long_immediate(uint32_t immediate)
{
   return (uint64_t)((immediate & 0x7f) << 8) |
          (uint64_t)(((immediate >> 25) & 0x7f) << 9) << 16 |
          (uint64_t)((((immediate >> 7) & 0xf) << 1) |
                     (((immediate >> 11) & 3) << 10)) << 32 |
          (uint64_t)(((immediate >> 13) & 0xf) |
                     (((immediate >> 17) & 0xff) << 4)) << 48;
}

static void
test_compact_relocs_ldimm_and_rodata_elision(void)
{
   CHECK(sizeof(struct hk_ioto_patch_reloc) == 16);

   /* Exhaustive single-bit + corner cases + 65,536 PRNG samples for
    * agx_ioto_load_ldimm_long_immediate() bit-exactness. */
   const uint32_t corners[] = {
      0u, 1u, 0x7fu, 0x80u, 0x7ffu, 0x1fffu, 0x1ffffffu, 0xfe000000u,
      0x55555555u, 0xaaaaaaaau, 0xffffffffu,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(corners); ++i)
      CHECK(agx_ioto_load_ldimm_long_immediate(corners[i]) ==
            ref_ldimm_long_immediate(corners[i]));
   for (unsigned b = 0; b < 32; ++b) {
      const uint32_t bit = 1u << b;
      CHECK(agx_ioto_load_ldimm_long_immediate(bit) ==
            ref_ldimm_long_immediate(bit));
      CHECK(agx_ioto_load_ldimm_long_immediate(~bit) ==
            ref_ldimm_long_immediate(~bit));
   }
   uint32_t rng = 0x12345678u;
   for (unsigned i = 0; i < 65536; ++i) {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      CHECK(agx_ioto_load_ldimm_long_immediate(rng) ==
            ref_ldimm_long_immediate(rng));
   }

   /* hk_ioto_patch_relocs_apply_long() equivalence on 48-bit VAs >= 512 GiB. */
   struct hk_ioto_patch_reloc long_relocs[3] = {
      { .offset = 0,  .range = 0, .short_mask = 0,
        .dest = { agx_ioto_load_ldimm_long_dest(4),
                  agx_ioto_load_ldimm_long_dest(6) }, .delta = 0 },
      { .offset = 16, .range = 1, .short_mask = 0,
        .dest = { agx_ioto_load_ldimm_long_dest(12),
                  agx_ioto_load_ldimm_long_dest(14) }, .delta = 0x40 },
      { .offset = 32, .range = 2, .short_mask = 0,
        .dest = { agx_ioto_load_ldimm_long_dest(20),
                  agx_ioto_load_ldimm_long_dest(22) }, .delta = 0x100 },
   };
   struct agx3_ioto_uniform_range lr[3] = {
      { .address = UINT64_C(0x10000040000) },
      { .address = UINT64_C(0x8000012340) },
      { .address = UINT64_C(0x123456789000) },
   };
   uint8_t ref_buf[64], fast_buf[64];
   memset(ref_buf, 0x5a, sizeof(ref_buf));
   memset(fast_buf, 0x5a, sizeof(fast_buf));
   hk_ioto_patch_relocs_apply(long_relocs, 3, lr, ref_buf);
   hk_ioto_patch_relocs_apply_long(long_relocs, 3, lr, fast_buf);
   CHECK(memcmp(ref_buf, fast_buf, sizeof(ref_buf)) == 0);

   /* M5 (G17S) shader with promoted constants at AGX_M5_SHADER_BASE (hi=256 >= 128)
    * + indexed_heap_pointers + root range: immutable constant relocs are elided
    * while template bytes match a fresh compose bit-for-bit across 8 roots
    * (testing both partitioned_long_hi patching and 8-entry IOTO LRU history). */
   struct wave2_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   wave2_fixture_init(f, AGX_CHIP_G17S);

   const uint64_t m5_shader_base = UINT64_C(0x10000000000);
   f->dev.dev.shader_base = m5_shader_base;
   f->shader_va.addr = m5_shader_base + 0x40000;
   f->shader_va.size_B = 4096;
   f->arena_va.addr = m5_shader_base + 0x20000;
   f->cmd.ioto.base = f->arena_va.addr;
   f->dev.sampled_images.base_va = UINT64_C(0x1000500000);
   f->dev.samplers.table.bo = &f->main_bo;
   f->dev.rodata.indexed_heap_pointers = UINT64_C(0x1000600000);

   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   CHECK(vs_api != NULL);
   vs_api->vk.stage = MESA_SHADER_VERTEX;

   struct hk_shader *vs = &vs_api->variants[HK_VS_VARIANT_HW];
   vs->compiled = true;
   vs->bo = &f->shader_bo;
   vs->info.stage = MESA_SHADER_VERTEX;
   vs->b.info.stage = MESA_SHADER_VERTEX;
   vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;
   vs->info.agx3_indexed_sampler_valid = true;
   vs->info.agx3_uses_root = true;
   vs->info.agx3_root_uniform = 8;
   vs->b.info.agx3_root_uniform_usage_valid = true;
   vs->b.info.agx3_main_uses_root_uniform = true;
   vs->b.info.binary_size = 4096;
   vs->b.info.rodata.base_uniform = 32;
   vs->b.info.rodata.size_16 = 8;
   vs->b.info.rodata.offset = 0x200;

   struct hk_linked_shader linked = {0};
   linked.b.bo = &f->shader_bo;
   linked.b.entry_offset = 0x80;
   linked.b.size = 256;
   linked.b.nr_gprs = 16;
   linked.b.g17p_compiler_d_valid = true;
   linked.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &linked;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };

   uint64_t roots[9];
   uint64_t progs[9];
   for (unsigned i = 0; i < 8; ++i) {
      roots[i] = UINT64_C(0x1000300000) + (uint64_t)i * 0x400;
      gfx->root = roots[i];
      const uint32_t start_off = align(f->cmd.ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      progs[i] = hk_upload_usc_words(&f->cmd, vs, &linked);
      CHECK(progs[i] == f->arena_va.addr + start_off);
      const uint32_t emitted_len = f->cmd.ioto.cursor - start_off;

      /* Cross-check emitted bytes bit-for-bit against a fresh compilation. */
      struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
      size_t rcount = 0;
      CHECK(hk_g17p_graphics_uniform_ranges(&f->cmd, vs, &linked, roots[i],
                                            ranges, &rcount, NULL));
      CHECK(rcount == 3);
      struct hk_agx3_g17p_graphics_program_desc desc = {
         .usc_clusters = f->dev.dev.params.num_clusters_total,
         .program_va = progs[i],
         .shader_va = f->shader_va.addr + linked.b.entry_offset,
         .shader_binary_size = linked.b.size,
         .nr_gprs = linked.b.nr_gprs,
         .compiler_d = linked.b.g17p_compiler_d,
         .compiler_d_valid = true,
         .uniform_ranges = ranges,
         .uniform_range_count = rcount,
         .imageblock = {
            .tile_size_px = gfx->render.tilebuffer.tile_size,
            .sample_size_B = gfx->render.tilebuffer.sample_size_B,
            .nr_samples = gfx->render.tilebuffer.nr_samples,
         },
      };
      struct agx3_g17p_graphics_program_template *fresh = calloc(1, sizeof(*fresh));
      CHECK(fresh != NULL);
      CHECK(hk_agx3_g17p_graphics_program_template_generate(
         f->dev.dev.chip, &desc, fresh));
      CHECK(fresh->program.length == emitted_len);
      CHECK(memcmp(f->ioto_map + start_off, fresh->program.bytes,
                   emitted_len) == 0);
      free(fresh);
   }

   /* All 8 distinct roots fit in 1 MRU + 7 history -> 0 emits on replay! */
   CHECK(gfx->g17p_ioto[0].history_count == HK_IOTO_HISTORY_SLOTS);
   const uint32_t cursor_after_8 = f->cmd.ioto.cursor;
   for (unsigned iter = 0; iter < 3; ++iter) {
      for (unsigned i = 0; i < 8; ++i) {
         gfx->root = roots[i];
         CHECK(hk_upload_usc_words(&f->cmd, vs, &linked) == progs[i]);
      }
   }
   CHECK(f->cmd.ioto.cursor == cursor_after_8);

   /* 9th root evicts LRU (roots[0]), while roots[1..7] stay cached. */
   roots[8] = UINT64_C(0x1000300000) + 8u * 0x400;
   gfx->root = roots[8];
   progs[8] = hk_upload_usc_words(&f->cmd, vs, &linked);
   CHECK(progs[8] != 0 && f->cmd.ioto.cursor > cursor_after_8);
   const uint32_t cursor_after_9 = f->cmd.ioto.cursor;
   for (unsigned i = 1; i <= 8; ++i) {
      gfx->root = roots[i];
      CHECK(hk_upload_usc_words(&f->cmd, vs, &linked) == progs[i]);
   }
   CHECK(f->cmd.ioto.cursor == cursor_after_9);

   /* Also verify patching when a dynamic root itself uses a long-hi VA (>= 512 GiB)
    * alongside elided immutable rodata/indexed_heap_pointers ranges. */
   for (unsigned i = 0; i < 2; ++i) {
      const uint64_t hi_root = UINT64_C(0x10000300000) + (uint64_t)i * 0x400;
      gfx->root = hi_root;
      const uint32_t start_off = align(f->cmd.ioto.cursor, HK_IOTO_PROGRAM_ALIGNMENT);
      const uint64_t prog_hi = hk_upload_usc_words(&f->cmd, vs, &linked);
      CHECK(prog_hi == f->arena_va.addr + start_off);
      const uint32_t emitted_len = f->cmd.ioto.cursor - start_off;

      struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
      size_t rcount = 0;
      CHECK(hk_g17p_graphics_uniform_ranges(&f->cmd, vs, &linked, hi_root,
                                            ranges, &rcount, NULL));
      struct hk_agx3_g17p_graphics_program_desc desc = {
         .usc_clusters = f->dev.dev.params.num_clusters_total,
         .program_va = prog_hi,
         .shader_va = f->shader_va.addr + linked.b.entry_offset,
         .shader_binary_size = linked.b.size,
         .nr_gprs = linked.b.nr_gprs,
         .compiler_d = linked.b.g17p_compiler_d,
         .compiler_d_valid = true,
         .uniform_ranges = ranges,
         .uniform_range_count = rcount,
         .imageblock = {
            .tile_size_px = gfx->render.tilebuffer.tile_size,
            .sample_size_B = gfx->render.tilebuffer.sample_size_B,
            .nr_samples = gfx->render.tilebuffer.nr_samples,
         },
      };
      struct agx3_g17p_graphics_program_template *fresh = calloc(1, sizeof(*fresh));
      CHECK(fresh != NULL);
      CHECK(hk_agx3_g17p_graphics_program_template_generate(
         f->dev.dev.chip, &desc, fresh));
      CHECK(fresh->program.length == emitted_len);
      CHECK(memcmp(f->ioto_map + start_off, fresh->program.bytes,
                   emitted_len) == 0);
      free(fresh);
   }

   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked);
   free(vs_api);
   wave2_fixture_fini(f);
   free(f);
}

int
main(void)
{
   test_short_hi_patch_equivalence();
   test_ioto_mru_digest_and_replay();
   test_expanded_caches_and_o1_reset();
   test_vdm_update_16_entry_cache();
   test_m5_fast_direct_draw_dyn_state();
   test_compact_relocs_ldimm_and_rodata_elision();
   printf("hk_draw_cpu_wave2: PASS (%u checks)\n", checks);
   return 0;
}
