/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for native AGX3 fast graphics descriptor rebinds inside
 * hk_agx3_try_fast_direct_draw_indexed(), hk_agx3_arm_direct_draw_fast(),
 * and hk_agx3_fast_desc_rebind_programs():
 *   1. FS-only descriptor set rebind using a narrow 24-byte sets-only slice:
 *      zero full-root uploads, VS skipped completely (only FS PPP + draw
 *      emitted), desc_rebind_launched set while keeping hk_root_dirty() true
 *      for other pipelines, followed by a plain identical draw (28B only).
 *   2. VS+FS descriptor set rebind with zero full-root upload, followed by
 *      push-constant updates exercising root clean and lazy
 *      hk_agx3_fast_sync_vs_template() (verifying updated set 0 UBO survives
 *      subsequent push-only bypass draws).
 *   3. Preamble-using VS (has_preamble == true) arming direct_draw_fast and
 *      taking descriptor-buffer offset rebinds via shared 24-byte sets-only
 *      slice with automatic independent bypass-loader promotion.
 *   4. Simultaneous VB + IB + descriptor-set + push-constant rebind in one
 *      fast draw (uploading gfx->root once and clearing HK_DIRTY_VB).
 *   5. Fragment push constants: a copy of just the bytes that the shader
 *      reads, used again while they stay the same, and the stream state taken
 *      back when the vertex half of the draw runs out of upload space.
 *   6. Guardrails and declines: local_read_nir, combined samplers,
 *      gen1_fragment_rq, hoisted preamble, patch_draw_params +
 *      desc_rebind, invalid draw_params host copy, pending push descriptors,
 *      insufficient CS space, and bypass uploader-exhaustion non-fallback.
 *   7. Image-reading vertex shaders (hw_vs->info.reads_images): stay on fast
 *      desc_rebind (including preamble root-uniform VS push+VB region switches
 *      without FS PPP churn) and update pre-raster VS image sync state
 *      (vtx_img_bloom, vtx_img_unsafe, alias gen, push-descriptor reuse).
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_hal200_draw_state.h"
#include "aurora/lib/agx_helpers.h"
#include "aurora/lib/agx_ppp_hal200_graphics_core.h"
#include "aurora/lib/agx_ppp_hal300_graphics_core.h"
#include "aurora/lib/agx_vdm_barrier_core.h"
#include "aurora/lib/agx_vdm_ppp_state_core.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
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
   struct hk_descriptor_set_layout dsl0;
   struct hk_descriptor_set_layout dsl1;
   struct hk_descriptor_set *set0_a;
   struct hk_descriptor_set *set0_b;
   struct hk_descriptor_set *set1_a;
   struct hk_descriptor_set *set1_b;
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
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *root_map;
   uint8_t *vdm_up_map;
   uint8_t *vdm_buf;
   uint8_t set0_a_mem[64];
   uint8_t set0_b_mem[64];
   uint8_t set1_a_mem[64];
   uint8_t set1_b_mem[64];
   uint8_t shader_code[512];
   struct hk_cs cs;
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   struct hk_linked_shader linked_vs;
   struct hk_linked_shader linked_fs;
};

static struct hk_descriptor_set *
create_ubo_set(struct hk_device *dev, struct hk_descriptor_set_layout *layout,
               uint64_t set_addr, uint8_t *set_mem, uint64_t ubo_addr,
               uint32_t ubo_size)
{
   struct hk_descriptor_set *set =
      calloc(1, sizeof(*set) + 2 * sizeof(set->dynamic_buffers[0]));
   CHECK(set);
   vk_object_base_init(&dev->vk, &set->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set->layout = layout;
   set->addr = set_addr;
   set->mapped_ptr = set_mem;
   set->size = 64;
   struct hk_buffer_address ba = {
      .base_addr = ubo_addr,
      .size = ubo_size,
   };
   memcpy(set_mem, &ba, sizeof(ba));
   return set;
}

static void
fixture_init(struct test_fixture *f, bool vs_preamble_descbuf)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;
   const size_t root_cap = 64 * 1024;
   const size_t vdm_up_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->root_map = calloc(1, root_cap);
   f->vdm_up_map = calloc(1, vdm_up_cap);
   f->vdm_buf = calloc(1, 16384);
   CHECK(f->ioto_map && f->main_map && f->root_map && f->vdm_up_map &&
         f->vdm_buf);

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
   f->dev.dev.debug = AGX_DBG_PERF;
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
   list_inithead(&f->cmd.uploader.vdm.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   vk_object_base_init(&f->dev.vk, &f->pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   vk_object_base_init(&f->dev.vk, &f->dsl0.vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   vk_object_base_init(&f->dev.vk, &f->dsl1.vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   f->pl.set_count = 2;
   f->pl.set_layouts[0] = &f->dsl0.vk;
   f->pl.set_layouts[1] = &f->dsl1.vk;
   f->dsl0.max_buffer_size = 64;
   f->dsl1.max_buffer_size = 64;

   f->set0_a = create_ubo_set(&f->dev, &f->dsl0, UINT64_C(0x30001000),
                              f->set0_a_mem, UINT64_C(0x40001000), 64);
   f->set0_b = create_ubo_set(&f->dev, &f->dsl0, UINT64_C(0x30002000),
                              f->set0_b_mem, UINT64_C(0x40002000), 64);
   f->set1_a = create_ubo_set(&f->dev, &f->dsl1, UINT64_C(0x30011000),
                              f->set1_a_mem, UINT64_C(0x40011000), 64);
   f->set1_b = create_ubo_set(&f->dev, &f->dsl1, UINT64_C(0x30012000),
                              f->set1_b_mem, UINT64_C(0x40012000), 64);

   f->arena_va =
      (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = ioto_cap, .refcnt = 1};
   f->shader_va =
      (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};
   f->root_va = (struct agx_va){.addr = UINT64_C(0x60000000), .size_B = root_cap};
   f->root_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->root_va, .size = root_cap, .refcnt = 1};
   /* VDM draw-state pool must sit in the low 32-bit compact VA range. */
   f->vdm_up_va =
      (struct agx_va){.addr = UINT64_C(0x00800000), .size_B = vdm_up_cap};
   f->vdm_up_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->vdm_up_va, .size = vdm_up_cap, .refcnt = 1};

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
   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = f->root_va.addr;
   f->cmd.uploader.root.capacity = root_cap;
   f->cmd.uploader.root.offset = 0;
   f->cmd.uploader.vdm.map = f->vdm_up_map;
   f->cmd.uploader.vdm.base = f->vdm_up_va.addr;
   f->cmd.uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
   f->cmd.uploader.vdm.capacity = vdm_up_cap;
   f->cmd.uploader.vdm.offset = 0;

   f->cs.type = HK_CS_VDM;
   f->cs.start = f->vdm_buf;
   f->cs.current = f->vdm_buf;
   f->cs.end = f->vdm_buf + 16384;
   f->cs.chunk.cpu = f->vdm_buf;
   f->cs.chunk.gpu = 0x900000;
   f->cs.g17p_bind_tail.valid = true;
   f->cs.g17p_bind_tail.state_compact = 0x12340;
   f->cs.tib.sample_size_B = 8;
   f->cs.m5_ppp_emitted_valid = true;
   f->cs.g17p_primitive_bound = 16;
   f->cs.restart_index_set = true;
   f->cs.restart_index = 0xffffu;
   f->cmd.current_cs.gfx = &f->cs;

   f->vs_api = calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   f->fs_api = calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   CHECK(f->vs_api != NULL && f->fs_api != NULL);
   f->vs_api->vk.stage = MESA_SHADER_VERTEX;
   f->fs_api->vk.stage = MESA_SHADER_FRAGMENT;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   hw_vs->compiled = true;
   hw_vs->bo = &f->shader_bo;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->info.set_count = 2;
   hw_vs->root_descriptor_size = hk_root_descriptor_offset(push) + HK_MAX_PUSH_SIZE;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->b.info.agx3_preamble_uses_root_uniform = false;
   hw_vs->b.info.agx3_uniform_halfs_valid = true;
   hw_vs->b.info.agx3_staging_known = true;
   hw_vs->info.vs.attribs_read = BITFIELD_BIT(0);
   BITSET_SET_RANGE(hw_vs->info.vs.attrib_components_read, 0, 3);
   hw_vs->info.vs.use_prolog = true;
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   if (vs_preamble_descbuf) {
      /* Descriptor-buffer style VS with a native preamble reading set 0
       * (uniforms 12..15 = root_uniform + 4..+7) plus a 20B push span. */
      hw_vs->b.info.has_preamble = true;
      hw_vs->code_ptr = f->shader_code;
      hw_vs->code_size = sizeof(f->shader_code);
      hw_vs->b.info.preamble_offset = 0x100;
      hw_vs->b.info.preamble_size = 64;
      hw_vs->b.info.binary_size = sizeof(f->shader_code);
      hw_vs->b.info.nr_preamble_gprs = 8;
      hw_vs->b.info.agx3_preamble_staging_known = true;
      hw_vs->b.info.agx3_preamble_in_base_half = 12;
      hw_vs->b.info.agx3_preamble_in_size_halfs = 4;
      hw_vs->b.info.agx3_preamble_out_start_half = 32;
      hw_vs->b.info.agx3_preamble_out_size_halfs = 8;
      hw_vs->b.info.agx3_uniform_halfs[0] = BITFIELD64_RANGE(12, 4);
      hw_vs->b.info.agx3_uniform_dma_count = 1;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 40,
         .halfs = 10,
      };
   } else {
      /* Descriptor-set VS: set 0 UBO promoted directly via uniform DMA +
       * 20B push span; no general root range at all. */
      hw_vs->b.info.agx3_uniform_halfs[0] = 0;
      hw_vs->b.info.agx3_uniform_dma_count = 2;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = hw_vs->info.agx3_root_uniform + 4, /* set 0 */
         .descriptor_B = 0,
         .offset_B = 0,
         .dest = 32,
         .halfs = 8,
      };
      hw_vs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 40,
         .halfs = 10,
      };
   }

   /* FS reads only set 1 (uniforms 20..23 = AGX_ABI_FUNI_ROOT + 4 + 4*1)
    * through a sets-only offset-0 ROOT range (never reads root_desc_addr). */
   struct hk_shader *fs = &f->fs_api->variants[0];
   fs->compiled = true;
   fs->bo = &f->shader_bo;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;
   fs->info.agx3_uses_root = false;
   fs->info.agx3_root_uniform = AGX_ABI_FUNI_ROOT;
   fs->info.set_count = 2;
   fs->root_descriptor_size = 72;
   fs->b.info.agx3_uniform_halfs_valid = true;
   fs->b.info.agx3_staging_known = true;
   fs->b.info.agx3_uniform_halfs[0] =
      BITFIELD64_RANGE(AGX_ABI_FUNI_ROOT + 4 + 4 * 1, 4);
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

   gfx->g17p_vdm_update_memo.valid = true;
   gfx->g17p_vdm_update_memo.encoded.length = AGX_VDM_STATE_UPDATE_LENGTH;
   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.viewport_valid = true;
   gfx->g17p_bind_tail_memo.state_compact = f->cs.g17p_bind_tail.state_compact;
   gfx->g17p_bind_tail_memo.fs = fs;
   gfx->g17p_bind_tail_memo.hw_vs = hw_vs;

   struct vk_vertex_input_state *vi = f->cmd.vk.dynamic_graphics_state.vi;
   vi->bindings_valid = BITFIELD_BIT(0);
   vi->attributes_valid = BITFIELD_BIT(0);
   vi->attributes[0] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0};
   f->cmd.vk.dynamic_graphics_state.vi_binding_strides[0] = 16;

   const struct hk_addr_range vb0 = {.addr = UINT64_C(0x70000000), .range = 1024};
   gfx->vb[0] = vb0;
   gfx->descriptors.root.draw.attrib_base[0] = vb0.addr;
   gfx->descriptors.root.draw.attrib_clamps[0] =
      agx_calculate_vbo_clamp(vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT,
                              vb0.range, 16, 0,
                              &gfx->descriptors.root.draw.attrib_base[0]);
   gfx->index.buffer = (struct hk_addr_range){.addr = UINT64_C(0x10000000), .range = 1024};
   gfx->index.size = AGX_INDEX_SIZE_U16;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_vs);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_fs);
   hk_gfx_free_caches(&f->cmd.state.gfx);
   util_dynarray_fini(&f->cmd.large_bos);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->set0_a);
   free(f->set0_b);
   free(f->set1_a);
   free(f->set1_b);
   free(f->vs_api);
   free(f->fs_api);
   free(f->vdm_buf);
   free(f->vdm_up_map);
   free(f->root_map);
   free(f->main_map);
   free(f->ioto_map);
}

static void
bind_initial_and_arm(struct test_fixture *f, bool use_descbuf)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f->fs_api->variants[0];

   if (use_descbuf) {
      cmd->state.descriptor_buffers[0] = UINT64_C(0x31000000);
      uint32_t bidxs[2] = {0, 0};
      VkDeviceSize offs[2] = {0, 0x100};
      VkSetDescriptorBufferOffsetsInfoEXT oi = {
         .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .layout = vk_pipeline_layout_to_handle(&f->pl),
         .firstSet = 0,
         .setCount = 2,
         .pBufferIndices = bidxs,
         .pOffsets = offs,
      };
      hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   } else {
      VkDescriptorSet sets[2] = {
         hk_descriptor_set_to_handle(f->set0_a),
         hk_descriptor_set_to_handle(f->set1_a),
      };
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->pl), 0, 2, sets,
                               0, NULL);
   }

   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);

   const uint64_t vs_prog = hk_upload_usc_words(cmd, hw_vs, &f->linked_vs);
   const uint64_t fs_prog = hk_upload_usc_words(cmd, fs, &f->linked_fs);
   CHECK(vs_prog != 0 && fs_prog != 0);
   f->cs.g17p_bind_tail.fs_program = fs_prog;
   gfx->g17p_bind_tail_memo.fs_fields.stage_program = fs_prog;
   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = gfx->root;
   gfx->g17p_bind_tail.fragment_program = fs_prog;
   gfx->g17p_bind_tail.fragment_dma_set_index = -1;

   struct agx_draw draw = {
      .b = agx_3d(3, 1, 1),
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };
   hk_agx3_arm_direct_draw_fast(cmd, &f->cs, draw, false, false, false,
                                false);
}

static void
test_vertex_uniform_prefixes(void)
{
   struct test_fixture f;
   fixture_init(&f, true);
   struct hk_shader *vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   const uint64_t root = f.root_va.addr;
   size_t count = 0;

   /* Four attributes, with only the first and third bases read. The
    * preamble needs set 0 but the pipeline also declares set 1. */
   BITSET_SET_RANGE(vs->info.vs.attrib_components_read, 0, 15);
   vs->info.vs.use_prolog = false;
   vs->info.agx3_root_uniform = 36;
   vs->b.info.agx3_preamble_in_base_half = 40;
   vs->b.info.agx3_preamble_out_start_half = 48;
   vs->b.info.agx3_uniform_dma[0].pointer = 36;
   vs->b.info.agx3_uniform_dma[0].dest = 56;
   vs->b.info.agx3_uniform_halfs[0] =
      BITFIELD64_RANGE(0, 4) | BITFIELD64_RANGE(8, 4) | BITFIELD64_RANGE(40, 4);
   CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, vs, &f.linked_vs, root,
                                         ranges, &count, sources));
   CHECK(count == 3 && sources[0] == HK_IOTO_RANGE_SOURCE_ATTRIB_BASE);
   CHECK(ranges[0].size_halfs == 12);
   CHECK(sources[1] == HK_IOTO_RANGE_SOURCE_ROOT && ranges[1].size_halfs == 8);
   CHECK(sources[2] == HK_IOTO_RANGE_SOURCE_PUSH);

   /* Even half of the second clamp keeps both dwords at the original
    * location, after all four base slots. */
   vs->b.info.agx3_uniform_halfs[0] |= BITFIELD64_BIT(19);
   CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, vs, &f.linked_vs, root,
                                         ranges, &count, sources));
   CHECK(count == 4 && sources[1] == HK_IOTO_RANGE_SOURCE_ATTRIB_CLAMP);
   CHECK(ranges[1].start_halfs == 16 && ranges[1].size_halfs == 4);
   CHECK(ranges[1].address == root + hk_root_descriptor_offset(draw.attrib_clamps));

   /* A separate prolog keeps both tables. Unknown reads also keep every
    * descriptor-set pointer. */
   for (unsigned prolog = 0; prolog <= 1; ++prolog) {
      vs->info.vs.use_prolog = prolog;
      vs->b.info.agx3_uniform_halfs_valid = prolog;
      CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, vs, &f.linked_vs, root,
                                            ranges, &count, sources));
      CHECK(count == 4 && ranges[0].size_halfs == 16);
      CHECK(ranges[1].size_halfs == 8);
      CHECK(ranges[2].size_halfs == (prolog ? 8 : 12));
   }
   fixture_fini(&f);
}

static void
test_fs_live_set_trim_without_root_usage_valid(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   struct hk_shader *fs = &f.fs_api->variants[0];
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   const uint64_t root = f.root_va.addr;
   size_t count = 0;

   /* HAL200 native-preamble FS has agx3_uniform_halfs_valid without
    * agx3_root_uniform_usage_valid. Live set trimming must still drop dead set
    * slots so range emission matches hk_ioto_launch_record()'s set_mask. */
   CHECK(!fs->b.info.agx3_root_uniform_usage_valid);
   CHECK(fs->b.info.agx3_uniform_halfs_valid);
   CHECK(!fs->info.agx3_uses_root);
   CHECK(fs->info.set_count == 2);

   fs->b.info.agx3_uniform_halfs[0] = 0;
   CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, fs, &f.linked_fs, root,
                                         ranges, &count, sources));
   CHECK(count == 0);

   /* Reading only set 0 trims set 1 from the root range. */
   fs->b.info.agx3_uniform_halfs[0] =
      BITFIELD64_RANGE(AGX_ABI_FUNI_ROOT + 4, 4);
   CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, fs, &f.linked_fs, root,
                                         ranges, &count, sources));
   CHECK(count == 1 && sources[0] == HK_IOTO_RANGE_SOURCE_ROOT);
   CHECK(ranges[0].start_halfs == AGX_ABI_FUNI_ROOT);
   CHECK(ranges[0].size_halfs == 8);

   /* Unrecorded linked reads fail closed to the full declared set_count. */
   f.linked_fs.g17p_unrecorded_reads = true;
   CHECK(hk_g17p_graphics_uniform_ranges(&f.cmd, fs, &f.linked_fs, root,
                                         ranges, &count, sources));
   CHECK(count == 1 && sources[0] == HK_IOTO_RANGE_SOURCE_ROOT);
   CHECK(ranges[0].size_halfs == 12);
   f.linked_fs.g17p_unrecorded_reads = false;

   fixture_fini(&f);
   printf("PASS test_fs_live_set_trim_without_root_usage_valid\n");
}

static void
test_fs_only_sets_rebind_and_zero_root_upload(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   CHECK(fast->valid && fast->desc_rebind_ready);
   CHECK(fast->vs_template_pending);
   CHECK(desc->fast_sets_dirty == 0);

   const uint64_t root0 = gfx->root;
   const uint64_t vs_prog0 = fast->last_vs_program;
   const uint64_t fs_prog0 = f.cs.g17p_bind_tail.fs_program;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;

   /* 1. FS-only set 1 rebind: zero full-root upload, VS skipped completely,
    * only 24-byte sets slice + 12B FS PPP + 28B draw emitted. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_OTHER);
   CHECK(!desc->root_change.other_non_sets_dirty);
   CHECK(desc->fast_sets_dirty == BITFIELD_BIT(1));

   const uint32_t main_before = cmd->uploader.main.offset;
   uint8_t *vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(fast->last_vs_program == vs_prog0);
   CHECK(!fast->vs_template_stale);
   CHECK(f.cs.g17p_bind_tail.fs_program != fs_prog0);
   CHECK(cmd->uploader.main.offset - align(main_before, 8) == 24);
   uint64_t uploaded_sets[3];
   memcpy(uploaded_sets, f.main_map + align(main_before, 8),
          sizeof(uploaded_sets));
   CHECK(uploaded_sets[0] == root0);
   CHECK(uploaded_sets[1] == f.set0_a->addr);
   CHECK(uploaded_sets[2] == f.set1_b->addr);
   CHECK(hk_root_dirty(desc));
   CHECK(desc->root_change.desc_rebind_launched);
   CHECK(!gfx->g17p_bind_tail.valid);
   CHECK(desc->fast_sets_dirty == 0);
   CHECK(fast->vs_template_pending);

   /* 2. Plain identical draw immediately after skipped-root rebind takes the
    * 28-byte zero-upload path via desc_rebind_launched_clean. */
   vdm_before = f.cs.current;
   const uint32_t main_before_plain = cmd->uploader.main.offset;
   const uint32_t ioto_before_plain = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before == 28);
   CHECK(cmd->uploader.main.offset == main_before_plain);
   CHECK(cmd->ioto.cursor == ioto_before_plain);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(fast->vs_template_pending);

   /* 3. VS+FS rebind (set0_b + set1_a): still zero full-root upload, updates
    * both VS (set 0 UBO) and FS (24B slice), marks vs_template_stale lazily. */
   VkDescriptorSet pair[2] = {
      hk_descriptor_set_to_handle(f.set0_b),
      hk_descriptor_set_to_handle(f.set1_a),
   };
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 2, pair, 0,
                            NULL);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(fast->last_vs_program != vs_prog0);
   CHECK(fast->vs_template_stale);
   /* Confirm cached VS loader_ranges now references set0_b's UBO address. */
   bool saw_set0_b_ubo = false;
   for (unsigned i = 0; i < ARRAY_SIZE(gfx->g17p_ioto[0].loader_ranges); ++i) {
      if (gfx->g17p_ioto[0].loader_ranges[i].address == UINT64_C(0x40002000))
         saw_set0_b_ubo = true;
   }
   CHECK(saw_set0_b_ubo);

   /* 4. Push-constant update after skipped-root rebind uploads a fresh clean
    * gfx->root once; the following push-constant update takes bypass and makes
    * the template from the running program, keeping set0_b's UBO address. */
   const uint32_t pc1[5] = {1, 2, 3, 4, 5};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc1), pc1);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!hk_root_dirty(desc));
   CHECK(gfx->root != root0 && fast->root == gfx->root);
   CHECK(fast->vs_template_stale && fast->vs_template_pending);

   const uint32_t pc2[5] = {6, 7, 8, 9, 10};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), pc2);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!fast->vs_template_stale && !fast->vs_template_pending);
   CHECK(fast->push_bypass_ready && fast->vb_base_bypass_ready);
   CHECK(desc->root_change.bypass_launched);
   saw_set0_b_ubo = false;
   for (unsigned i = 0; i < ARRAY_SIZE(gfx->g17p_ioto[0].loader_ranges); ++i) {
      if (gfx->g17p_ioto[0].loader_ranges[i].address == UINT64_C(0x40002000))
         saw_set0_b_ubo = true;
   }
   CHECK(saw_set0_b_ubo);

   fixture_fini(&f);
   printf("PASS test_fs_only_sets_rebind_and_zero_root_upload\n");
}

static void
test_preamble_vs_descbuf_and_full_obj_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f, true);
   bind_initial_and_arm(&f, true);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   /* Preamble-using VS must now arm direct_draw_fast + desc_rebind_ready. */
   CHECK(fast->valid && fast->desc_rebind_ready);

   const uint64_t root0 = gfx->root;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;

   /* 1. Descriptor-buffer offset rebind: both VS and FS share one 24B
    * sets-only slice with zero full-root upload and promote VS to an
    * independent loader on first split. */
   uint32_t bidxs[2] = {0, 0};
   VkDeviceSize offs1[2] = {0x40, 0x140};
   VkSetDescriptorBufferOffsetsInfoEXT oi = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .firstSet = 0,
      .setCount = 2,
      .pBufferIndices = bidxs,
      .pOffsets = offs1,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   const uint32_t main_before = cmd->uploader.main.offset;
   uint8_t *vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(cmd->uploader.main.offset - align(main_before, 8) == 24);
   uint64_t uploaded_sets[3];
   memcpy(uploaded_sets, f.main_map + align(main_before, 8),
          sizeof(uploaded_sets));
   CHECK(uploaded_sets[0] == root0);
   CHECK(uploaded_sets[1] == UINT64_C(0x31000040));
   CHECK(uploaded_sets[2] == UINT64_C(0x31000140));
   CHECK(desc->root_change.desc_rebind_launched);

   /* 2. Simultaneous VB + IB + desc-buffer + push-constant rebind uploads
    * gfx->root once, clears HK_DIRTY_VB, updates IB, and cleans root_change. */
   const struct hk_addr_range vb1 = {.addr = UINT64_C(0x70010000), .range = 512};
   const struct hk_addr_range ib1 = {.addr = UINT64_C(0x10002000), .range = 256};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
   gfx->index.buffer = ib1;
   VkDeviceSize offs2[2] = {0x80, 0x180};
   oi.pOffsets = offs2;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   const uint32_t pc[5] = {11, 22, 33, 44, 55};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), pc);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 2, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!hk_root_dirty(desc));
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
   CHECK(desc->root.draw.attrib_base[0] == vb1.addr);
   CHECK(fast->index_buffer.addr == ib1.addr);
   CHECK(fast->root == gfx->root && gfx->root != root0);

   fixture_fini(&f);
   printf("PASS test_preamble_vs_descbuf_and_full_obj_rebind\n");
}

static const uint8_t *
decode_ppp_record(const struct test_fixture *f, const uint8_t *vdm_rec,
                  size_t *len_out)
{
   uint64_t ptr = 0;
   uint32_t words = 0;
   CHECK(agx_vdm_ppp_state_core_unpack(AGX_CHIP_G17P, vdm_rec,
                                       AGX_VDM_PPP_STATE_CORE_LENGTH, &ptr,
                                       &words));
   uint32_t base = (uint32_t)f->vdm_up_va.addr;
   if (hk_g17p_vdm_low_window_enabled(&f->dev.dev)) {
      uint32_t alias_base = 0;
      if (agx_g17p_vdm_alias_compact_inline(f->cmd.uploader.vdm.vdm_alias,
                                            &alias_base))
         base = alias_base;
   }
   CHECK(ptr >= base);
   const uint32_t off = (uint32_t)(ptr - base);
   const size_t len = (size_t)words * 4u;
   CHECK(off + len <= f->cmd.uploader.vdm.capacity);
   *len_out = len;
   return f->vdm_up_map + off;
}

static const uint32_t *
uploaded(const struct test_fixture *f, uint64_t va)
{
   if (va >= f->main_va.addr && va < f->main_va.addr + f->main_va.size_B)
      return (const uint32_t *)(f->main_map + (va - f->main_va.addr));
   CHECK(va >= f->root_va.addr && va < f->root_va.addr + f->root_va.size_B);
   return (const uint32_t *)(f->root_map + (va - f->root_va.addr));
}

/* What a stage's current program loads at uniform dest. */
static const uint32_t *
loaded(const struct test_fixture *f, unsigned stage, unsigned dest)
{
   const struct hk_graphics_ioto_cache_entry *c =
      &f->cmd.state.gfx.g17p_ioto[stage];
   for (unsigned i = 0; i < c->loader_range_count; ++i) {
      if (c->loader_ranges[i].start_halfs == dest)
         return uploaded(f, c->loader_ranges[i].address);
   }
   CHECK(!"uniform not loaded");
   return NULL;
}

/* Push constant 4 where the fragment program reads it, and the root bytes
 * below the push constants that it reads too. */
static const uint32_t *
fs_push_4(const struct test_fixture *f, bool by_address)
{
   if (!by_address)
      return loaded(f, 1, 40);

   const struct hk_root_descriptor_table *want =
      &f->cmd.state.gfx.descriptors.root;
   uint64_t header[3];
   memcpy(header, loaded(f, 1, AGX_ABI_FUNI_ROOT), sizeof(header));
   CHECK(header[1] == want->sets[0] && header[2] == want->sets[1]);
   const unsigned discard_B = hk_root_descriptor_offset(draw.no_epilog_discard);
   CHECK((header[0] & 7) == 0);
   CHECK((uint16_t)*uploaded(f, header[0] + discard_B) ==
         want->draw.no_epilog_discard);
   return uploaded(f, header[0] + hk_root_descriptor_offset(push) + 16);
}

static void
push_dwords(struct test_fixture *f, unsigned first, unsigned count,
            const uint32_t *values)
{
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(&f->cmd),
                       vk_pipeline_layout_to_handle(&f->pl),
                       VK_SHADER_STAGE_ALL_GRAPHICS, 4 * first, 4 * count,
                       values);
}

/* Bind set 0 again, to its second descriptors or back to the first. */
static void
rebind_set0(struct test_fixture *f, bool use_descbuf, bool second)
{
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f->cmd);
   const VkPipelineLayout layout = vk_pipeline_layout_to_handle(&f->pl);
   if (use_descbuf) {
      const uint32_t buffer = 0;
      const VkDeviceSize offset = second ? 0x40 : 0;
      const VkSetDescriptorBufferOffsetsInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .layout = layout,
         .firstSet = 0,
         .setCount = 1,
         .pBufferIndices = &buffer,
         .pOffsets = &offset,
      };
      hk_CmdSetDescriptorBufferOffsets2EXT(cb, &info);
   } else {
      const VkDescriptorSet set =
         hk_descriptor_set_to_handle(second ? f->set0_b : f->set0_a);
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);
   }
}

/* The vertex program that the stream runs loads what is bound now. */
static void
check_vs_program(const struct test_fixture *f, bool use_descbuf, bool second)
{
   const struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   const struct hk_root_descriptor_table *want = &gfx->descriptors.root;
   const struct hk_graphics_ioto_cache_entry *c = &gfx->g17p_ioto[0];

   CHECK(gfx->direct_draw_fast.last_vs_program == c->loader_program);
   CHECK(!memcmp(loaded(f, 0, 0), want->draw.attrib_base, sizeof(uint64_t)));
   CHECK(!memcmp(loaded(f, 0, 40), want->push, 20));
   if (use_descbuf) {
      uint64_t header[2];
      memcpy(header, loaded(f, 0, 8), sizeof(header));
      CHECK(header[1] == want->sets[0]);
      CHECK(header[1] == UINT64_C(0x31000000) + (second ? 0x40 : 0));
      return;
   }
   bool found = false;
   for (unsigned i = 0; i < c->loader_range_count; ++i) {
      if (c->loader_ranges[i].start_halfs == 32) {
         found = true;
         CHECK(c->loader_ranges[i].address ==
               (second ? UINT64_C(0x40002000) : UINT64_C(0x40001000)));
      }
   }
   CHECK(found);
}

/* The first draw that patches the vertex program makes its template, not the
 * draw that arms, and the stream is the same as with a template made then. */
static void
test_vs_template_made_by_first_patch(bool use_descbuf, bool rebind_first)
{
   enum { PLAIN, SET0, PUSH, VB };
   static const uint8_t patch_first_ops[] = {PLAIN, PUSH, PUSH, VB,
                                             SET0,  PLAIN, PUSH, PUSH};
   static const uint8_t rebind_first_ops[] = {PLAIN, SET0, PLAIN, PUSH, PUSH,
                                              VB,    SET0, PUSH,  PUSH};
   const uint8_t *ops = rebind_first ? rebind_first_ops : patch_first_ops;
   const unsigned op_count = rebind_first ? ARRAY_SIZE(rebind_first_ops)
                                          : ARRAY_SIZE(patch_first_ops);
   /* A rebind leaves the root behind, and the push constants after it upload
    * the root. The ones after those are patched in. */
   const unsigned first_patch = rebind_first ? 4 : 1;

   /* The second one makes the template when it arms. */
   struct test_fixture *f = calloc(2, sizeof(*f));
   CHECK(f);
   for (unsigned i = 0; i < 2; ++i) {
      fixture_init(&f[i], use_descbuf);
      bind_initial_and_arm(&f[i], use_descbuf);
   }
   struct hk_agx3_direct_draw_fast *fast =
      &f[0].cmd.state.gfx.direct_draw_fast;
   struct hk_agx3_direct_draw_fast *early =
      &f[1].cmd.state.gfx.direct_draw_fast;
   CHECK(fast->valid && fast->vs_template_pending);
   CHECK(early->valid && early->vs_template_pending);
   const bool made = hk_agx3_push_bypass_ioto_prepare(
      &f[1].cmd, early->hw_vs, early->linked_vs, early);
   CHECK(made || use_descbuf);
   early->vs_template_pending = false;

   bool second = false;
   for (unsigned op = 0; op < op_count; ++op) {
      if (ops[op] == SET0)
         second = !second;
      for (unsigned i = 0; i < 2; ++i) {
         switch (ops[op]) {
         case SET0:
            rebind_set0(&f[i], use_descbuf, second);
            break;
         case PUSH: {
            uint32_t values[5];
            for (unsigned v = 0; v < ARRAY_SIZE(values); ++v)
               values[v] = 100 * (op + 1) + v;
            push_dwords(&f[i], 0, ARRAY_SIZE(values), values);
            break;
         }
         case VB:
            hk_cmd_bind_vertex_buffer(
               &f[i].cmd, 0,
               (struct hk_addr_range){.addr = UINT64_C(0x70010000),
                                      .range = 512});
            break;
         default:
            break;
         }
         CHECK(hk_agx3_try_fast_direct_draw_indexed(&f[i].cmd, 3, 1, 0, 0, 0));
         check_vs_program(&f[i], use_descbuf, second);
      }
      CHECK(fast->vs_template_pending == (op < first_patch));

      /* A rebind of the descriptor buffer can move the shader to another
       * loader. The late template starts from it, the early one does not. */
      if (use_descbuf)
         continue;
      const size_t stream_B = (uint8_t *)f[0].cs.current - f[0].vdm_buf;
      CHECK((uint8_t *)f[1].cs.current - f[1].vdm_buf == stream_B);
      CHECK(!memcmp(f[0].vdm_buf, f[1].vdm_buf, stream_B));
      CHECK(f[0].cmd.ioto.cursor == f[1].cmd.ioto.cursor);
      CHECK(!memcmp(f[0].ioto_map, f[1].ioto_map, f[0].cmd.ioto.cursor));
      CHECK(f[0].cmd.uploader.main.offset == f[1].cmd.uploader.main.offset);
      CHECK(!memcmp(f[0].main_map, f[1].main_map,
                    f[0].cmd.uploader.main.offset));
      CHECK(f[0].cmd.uploader.root.offset == f[1].cmd.uploader.root.offset);
      CHECK(!memcmp(f[0].root_map, f[1].root_map,
                    f[0].cmd.uploader.root.offset));
      CHECK(f[0].cmd.uploader.vdm.offset == f[1].cmd.uploader.vdm.offset);
      CHECK(!memcmp(f[0].vdm_up_map, f[1].vdm_up_map,
                    f[0].cmd.uploader.vdm.offset));
   }

   for (unsigned i = 0; i < 2; ++i)
      fixture_fini(&f[i]);
   free(f);
   printf("PASS test_vs_template_made_by_first_patch(%d, %d)\n", use_descbuf,
          rebind_first);
}

/* by_address: the fragment shader reads the root through its address, as one
 * with a constant program does, instead of through uniform ranges. */
static void
test_fs_root_slice(bool by_address)
{
   struct test_fixture f;
   fixture_init(&f, false);

   /* The vertex shader reads push dwords 0 to 4, the fragment shader 4 to 6
    * and set 1. */
   struct hk_shader *fs = &f.fs_api->variants[0];
   const unsigned fs_push_B = hk_root_descriptor_offset(push) + 16;
   const unsigned discard_B = hk_root_descriptor_offset(draw.no_epilog_discard);
   fs->info.agx3_root_reads = HK_ROOT_READS_PUSH;
   fs->info.agx3_push_read_dwords = BITFIELD64_RANGE(4, 3);
   fs->root_descriptor_size =
      hk_root_descriptor_offset(push) + HK_MAX_PUSH_SIZE;
   if (by_address) {
      fs->info.agx3_uses_root = true;
      fs->info.agx3_root_spans = (struct hk_root_spans){
         .start_B = {discard_B, fs_push_B},
         .end_B = {discard_B + 2, fs_push_B + 12},
      };
   } else {
      fs->b.info.agx3_root_uniform_usage_valid = true;
      fs->b.info.agx3_uniform_dma_count = 1;
      fs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = fs->info.agx3_root_uniform,
         .offset_B = fs_push_B,
         .dest = 40,
         .halfs = 6,
      };
   }
   struct hk_shader *vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   vs->info.agx3_root_reads = HK_ROOT_READS_PUSH;
   vs->info.agx3_push_read_dwords = BITFIELD64_RANGE(0, 5);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   desc->root.draw.no_epilog_discard = 0xabcd;
   const uint32_t initial[7] = {10, 11, 12, 13, 14, 15, 16};
   push_dwords(&f, 0, 7, initial);
   bind_initial_and_arm(&f, false);
   CHECK(fast->valid && fast->desc_rebind_ready && fast->vs_template_pending);
   CHECK(fs_push_4(&f, by_address)[1] == 15);

   const uint64_t root0 = gfx->root;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;
   const uint64_t fs0 = f.cs.g17p_bind_tail.fs_program;

   /* Only the vertex shader reads dword 0. */
   push_dwords(&f, 0, 1, (const uint32_t[]){20});
   uint8_t *before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(f.cs.g17p_bind_tail.fs_program == fs0);
   CHECK(gfx->g17p_bind_tail.valid);
   CHECK(!gfx->fs_root_slice.launched);

   /* Without room for them the draw is declined, for the slow path to make
    * some: a descriptor rebind would leave the next draws without as well. */
   push_dwords(&f, 0, 1, (const uint32_t[]){21});
   uint32_t main_before = cmd->uploader.main.offset;
   cmd->uploader.main.offset = cmd->uploader.main.capacity;
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before && gfx->root == root0);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   cmd->uploader.main.offset = main_before;
   push_dwords(&f, 0, 1, (const uint32_t[]){20});
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));

   /* Only the fragment shader reads dword 5. It gets a copy of the bytes it
    * reads; the root is not uploaded. */
   push_dwords(&f, 5, 1, (const uint32_t[]){25});
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   const uint64_t fs1 = f.cs.g17p_bind_tail.fs_program;
   CHECK(fs1 != fs0 && fs1 == gfx->g17p_ioto[1].loader_program);
   size_t record_B;
   const uint8_t *record = decode_ppp_record(&f, before, &record_B);
   const uint32_t fs1_word = (uint32_t)(fs1 >> 6);
   CHECK(memmem(record, record_B, &fs1_word, sizeof(fs1_word)));
   const uint32_t *fs_push = fs_push_4(&f, by_address);
   CHECK(fs_push[0] == 14 && fs_push[1] == 25 && fs_push[2] == 16);
   CHECK((const uint8_t *)fs_push >= f.main_map &&
         (const uint8_t *)fs_push < f.main_map + f.main_va.size_B);
   CHECK(loaded(&f, 0, 40)[0] == 20);
   CHECK(gfx->root == root0 && hk_root_dirty(desc));
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->fs_root_slice.launched);
   const struct hk_root_spans *spans = &gfx->fs_root_slice.spans;
   unsigned fs_copy_B;
   if (by_address) {
      CHECK(gfx->fs_root_slice.header_B == 24);
      CHECK(spans->start_B[0] <= discard_B && spans->end_B[0] >= discard_B + 2);
      CHECK(spans->end_B[0] - spans->start_B[0] <= 16);
      CHECK(spans->start_B[1] <= fs_push_B &&
            spans->end_B[1] >= fs_push_B + 12);
      CHECK(spans->end_B[1] - spans->start_B[1] <= 32);
      fs_copy_B = 32 + spans->end_B[1] - spans->start_B[0];
   } else {
      CHECK(gfx->fs_root_slice.header_B == 0 && spans->end_B[0] == 0);
      CHECK(spans->start_B[1] == fs_push_B &&
            spans->end_B[1] == fs_push_B + 12);
      fs_copy_B = 12;
   }
   /* The next slow-path draw must not count on the record it prepared. */
   CHECK(!gfx->g17p_bind_tail.valid);
   CHECK(!gfx->g17p_bind_tail.fs_record_in_tail_valid);

   /* An unchanged draw is just the draw. */
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == 28);

   /* Dword 5 is still not in the root, so the fragment shader still needs the
    * copy when dword 0 changes, and the copy is still good. */
   push_dwords(&f, 0, 1, (const uint32_t[]){30});
   before = f.cs.current;
   main_before = align(cmd->uploader.main.offset, 4);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->uploader.main.offset - main_before == 20);
   CHECK(f.cs.g17p_bind_tail.fs_program == fs1);
   CHECK(fs_push_4(&f, by_address) == fs_push && fs_push[1] == 25);
   CHECK(loaded(&f, 0, 40)[0] == 30);

   /* Back to what the root holds. */
   push_dwords(&f, 0, 7, initial);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!memcmp(fs_push_4(&f, by_address), &initial[4], 12));
   CHECK(!memcmp(loaded(&f, 0, 40), initial, 20));
   CHECK(fs_push[1] == 25);

   /* Room for the fragment copy but not for the vertex one: the draw is
    * declined, and nothing it wrote counts. */
   const uint64_t fs2 = f.cs.g17p_bind_tail.fs_program;
   push_dwords(&f, 4, 2, (const uint32_t[]){44, 45});
   main_before = cmd->uploader.main.offset;
   cmd->uploader.main.offset =
      cmd->uploader.main.capacity - align(fs_copy_B, 16);
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);
   CHECK(f.cs.g17p_bind_tail.fs_program == fs2);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   cmd->uploader.main.offset = main_before;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.g17p_bind_tail.fs_program != fs2);
   CHECK(fs_push_4(&f, by_address)[0] == 44);
   CHECK(fs_push_4(&f, by_address)[1] == 45);
   CHECK(loaded(&f, 0, 40)[4] == 44);

   /* A set change with the push constants still ahead of the root uploads the
    * root, and both programs read that one. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   push_dwords(&f, 4, 1, (const uint32_t[]){50});
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!gfx->fs_root_slice.launched && !hk_root_dirty(desc));
   fs_push = fs_push_4(&f, by_address);
   CHECK((const uint8_t *)fs_push >= f.root_map &&
         (const uint8_t *)fs_push < f.root_map + f.root_va.size_B);
   CHECK(fs_push[0] == 50 && fs_push[1] == 45);

   /* The bytes of the last copy again, but not its sets (fs_push_4()). */
   push_dwords(&f, 4, 1, (const uint32_t[]){44});
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(gfx->fs_root_slice.launched);
   CHECK(fs_push_4(&f, by_address)[0] == 44);
   CHECK(fs_push_4(&f, by_address)[1] == 45);

   /* A launch that cannot use a copy uploads the root. */
   gfx->g17p_launch[1][hk_ioto_launch_slot_index(&f.linked_fs, vs)]
      .root_bypass_ok = false;
   push_dwords(&f, 5, 1, (const uint32_t[]){55});
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 2);
   CHECK(!gfx->fs_root_slice.launched);
   CHECK(fs_push_4(&f, by_address)[1] == 55);

   fixture_fini(&f);
   printf("PASS test_fs_root_slice(%d)\n", by_address);
}

/* Which fragment launches may read the root from a copy. */
static void
test_fs_root_slice_eligibility(void)
{
   const unsigned push_B = hk_root_descriptor_offset(push);
   static const struct {
      const char *name;
      bool ok, prolog, unknown;
      unsigned end_B;
   } cases[] = {
      {"known", true, .end_B = 64},
      {"most", true, .end_B = HK_FS_ROOT_COPY_MAX_B - 16},
      {"too much", false, .end_B = HK_FS_ROOT_COPY_MAX_B + 16},
      {"unknown", false, .unknown = true},
      {"prolog", false, .prolog = true, .end_B = 64},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct test_fixture f;
      fixture_init(&f, false);
      struct hk_shader *fs = &f.fs_api->variants[0];
      fs->info.agx3_uses_root = true;
      fs->info.agx3_root_reads = HK_ROOT_READS_PUSH;
      fs->info.agx3_push_read_dwords = UINT64_MAX;
      fs->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
      if (!cases[i].unknown) {
         fs->info.agx3_root_spans.start_B[1] = push_B;
         fs->info.agx3_root_spans.end_B[1] = push_B + cases[i].end_B;
      }
      f.linked_fs.g17p_prolog_uses_root = cases[i].prolog;
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      bind_initial_and_arm(&f, false);
      const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;
      push_dwords(&f, 8, 1, (const uint32_t[]){77});
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      uint64_t root;
      memcpy(&root, loaded(&f, 1, AGX_ABI_FUNI_ROOT), sizeof(root));
      CHECK(*uploaded(&f, root + push_B + 32) == 77);
      const bool copied = cmd->state.upload_stats.root_uploads == root_uploads0;
      if (copied != cases[i].ok || gfx->fs_root_slice.launched != copied) {
         fprintf(stderr, "%s: copied %d\n", cases[i].name, copied);
         CHECK(!"eligibility");
      }
      fixture_fini(&f);
   }
   printf("PASS test_fs_root_slice_eligibility\n");
}

/* A template made after the vertex shader moved to another loader fits that
 * one: push constants are patched in instead of uploading the root. */
static void
test_vs_template_after_loader_change(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   const struct hk_ioto_gfx_loader *const armed = gfx->g17p_ioto[0].loader;
   CHECK(fast->valid && fast->vs_template_pending && armed);

   /* A descriptor rebind that also loads draw parameters. */
   const VkDescriptorSet set1_b = hk_descriptor_set_to_handle(f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &set1_b,
                            0, NULL);
   fast->uses_base_param = true;
   gfx->g17p_draw_params_host_valid = true;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 5, 2));
   fast->uses_base_param = false;
   CHECK(gfx->g17p_ioto[0].loader && gfx->g17p_ioto[0].loader != armed);
   CHECK(!hk_root_dirty(desc) && fast->vs_template_pending);

   /* Without room for the push constants the draw is declined, for the slow
    * path to make some. */
   const uint32_t values[5] = {2, 3, 4, 5, 6};
   push_dwords(&f, 0, 5, values);
   const uint64_t root = gfx->root;
   const uint64_t root_uploads = cmd->state.upload_stats.root_uploads;
   const uint64_t vs_program = gfx->g17p_ioto[0].loader_program;
   const uint32_t main_offset = cmd->uploader.main.offset;
   uint8_t *const before = f.cs.current;
   cmd->uploader.main.offset = cmd->uploader.main.capacity;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!fast->vs_template_pending && fast->push_bypass_ready);
   CHECK(f.cs.current == before && gfx->root == root);
   CHECK(gfx->g17p_ioto[0].loader_program == vs_program);

   cmd->uploader.main.offset = main_offset;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(gfx->g17p_ioto[0].loader_program != vs_program);
   CHECK(!memcmp(loaded(&f, 0, 40), values, sizeof(values)));
   CHECK(gfx->root == root);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads);

   fixture_fini(&f);
   printf("PASS test_vs_template_after_loader_change\n");
}

static void
test_declines_and_guardrails(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f.fs_api->variants[0];

   struct agx_draw draw = {
      .b = agx_3d(3, 1, 1),
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };

   /* Arm keeps desc_rebind_ready on combined-sampler FS (declining
    * fs_template_pending and can_retain_desc_root), while declining
    * desc_rebind_ready on combined-sampler VS, gen1_fragment_rq, and
    * local_read_nir; image-reading VS stays armed. */
   fs->info.agx3_combined_sampler_valid = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(fast->valid && fast->desc_rebind_ready &&
         !fast->fs_template_pending && !fast->can_retain_desc_root);
   fs->info.agx3_combined_sampler_valid = false;

   hw_vs->info.agx3_combined_sampler_valid = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   hw_vs->info.agx3_combined_sampler_valid = false;

   hw_vs->info.reads_images = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(fast->valid && fast->desc_rebind_ready);
   hw_vs->info.reads_images = false;

   fs->info.agx3_gen1_fragment_rq = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   fs->info.agx3_gen1_fragment_rq = false;

   fs->local_read_nir = (void *)0x1;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   fs->local_read_nir = NULL;

   /* Hoist-requested / hoisted preamble declines arming direct_draw_fast. */
   gfx->g17p_hoist_preamble_requested = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(!fast->valid);
   gfx->g17p_hoist_preamble_requested = false;

   /* Host-evaluated fragment uniforms decline arming direct_draw_fast so push
    * constant updates always re-run the host evaluator before root upload. */
   gfx->linked[MESA_SHADER_FRAGMENT]->host_unif.n_out = 1;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(!fast->valid);
   gfx->linked[MESA_SHADER_FRAGMENT]->host_unif.n_out = 0;

   /* Re-arm cleanly. */
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(fast->valid && fast->desc_rebind_ready);

   /* New push constants make the vertex template, from a loader without draw
    * parameters. */
   push_dwords(&f, 0, 5, (const uint32_t[]){9, 8, 7, 6, 5});
   CHECK(fast->vs_template_pending);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!fast->vs_template_pending && fast->push_bypass_ready);

   /* Even if already armed, a host-evaluated FS declines fast direct-draw
    * replay cleanly. */
   gfx->linked[MESA_SHADER_FRAGMENT]->host_unif.n_out = 1;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->linked[MESA_SHADER_FRAGMENT]->host_unif.n_out = 0;

   /* Pending push descriptors decline desc rebind. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   desc->push_dirty = BITFIELD_BIT(0);
   uint8_t *vdm_before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   desc->push_dirty = 0;

   /* patch_draw_params alongside desc_rebind now succeeds on the fast path,
    * updating draw_params and last_base_vertex/instance cleanly. */
   fast->uses_base_param = true;
   fast->last_base_vertex = 0;
   fast->last_base_instance = 0;
   gfx->g17p_draw_params_host_valid = true;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 5, 2));
   CHECK((uint8_t *)f.cs.current > vdm_before);
   CHECK(fast->last_base_vertex == 5u && fast->last_base_instance == 2u);
   CHECK(gfx->g17p_draw_params_host_valid && gfx->draw_params != 0);
   CHECK(gfx->g17p_draw_params_value[0] == 5u &&
         gfx->g17p_draw_params_value[1] == 2u);

   /* uses_base_param with invalid host draw_params re-uploads cleanly on
    * desc_rebind (e.g. after inline_imm patched draw_params without uploading). */
   VkDescriptorSet s1a_tmp = hk_descriptor_set_to_handle(f.set1_a);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a_tmp,
                            0, NULL);
   gfx->g17p_draw_params_host_valid = false;
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 7, 3));
   CHECK((uint8_t *)f.cs.current > vdm_before);
   CHECK(fast->last_base_vertex == 7u && fast->last_base_instance == 3u);
   CHECK(gfx->g17p_draw_params_host_valid && gfx->draw_params != 0);
   CHECK(gfx->g17p_draw_params_value[0] == 7u &&
         gfx->g17p_draw_params_value[1] == 3u);
   fast->uses_base_param = false;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   vdm_before = f.cs.current;

   /* Insufficient CS space declines without advancing VDM cursor. */
   uint8_t *saved_end = f.cs.end;
   f.cs.end = f.cs.current + 32;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   f.cs.end = saved_end;

   /* The vertex launch recorded with draw parameters has another loader than
    * the template, so the bypass cannot take push constants: a descriptor
    * rebind does, and does not need room in uploader.main. */
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   const uint32_t pc[5] = {1, 2, 3, 4, 5};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), pc);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!hk_root_dirty(desc));

   const uint32_t pc2[5] = {2, 3, 4, 5, 6};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), pc2);
   const uint32_t saved_main_off = cmd->uploader.main.offset;
   const uint64_t root_uploads_before = cmd->state.upload_stats.root_uploads;
   vdm_before = f.cs.current;
   cmd->uploader.main.offset = cmd->uploader.main.capacity;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current != vdm_before);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads_before + 1);
   CHECK(!memcmp(loaded(&f, 0, 40), pc2, sizeof(pc2)));
   cmd->uploader.main.offset = saved_main_off;

   /* Allocated push descriptor flushes inline on fast draw without marking
    * other_non_sets_dirty, keeping desc_rebind active (including VS
    * AGX3_UNIFORM_DMA_BUFFER reads from pushed set 0). */
   struct hk_push_descriptor_set push_set = {0};
   push_set.size = 32;
   push_set.data_dirty = true;
   const struct hk_buffer_address push_cbv = {
      .base_addr = UINT64_C(0x8c000000),
      .size = 256,
   };
   memcpy(push_set.data, &push_cbv, sizeof(push_cbv));
   desc->push[0] = &push_set;
   desc->push_active = BITFIELD_BIT(0);
   desc->push_dirty = BITFIELD_BIT(0);
   const uint64_t prev_set0 = desc->root.sets[0];
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(desc->push_dirty == 0);
   CHECK(desc->root.sets[0] != 0 && desc->root.sets[0] != prev_set0);
   CHECK(!desc->root_change.other_non_sets_dirty);
   CHECK(desc->fast_sets_dirty == 0);
   desc->push[0] = NULL;

   /* Embedded immutable samplers use the layout's device-lifetime BO (zero
    * uploader traffic) and early-out when re-bound unchanged. */
   uint8_t emb_bytes[64] = {0};
   struct agx_va emb_va = {.addr = UINT64_C(0x9e000000), .size_B = 4096};
   struct agx_bo emb_bo = {.dev = &f.dev.dev, .va = &emb_va, .size = 4096, .refcnt = 1};
   f.dsl1.non_variable_descriptor_buffer_size = 64;
   f.dsl1.embedded_samplers = emb_bytes;
   f.dsl1.embedded_samplers_bo = &emb_bo;
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .set = 1,
   };
   const uint32_t main_before_emb = cmd->uploader.main.offset;
   const uint64_t gen_before_emb = desc->generation;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(desc->root.sets[1] == emb_va.addr);
   CHECK(desc->set_sizes[1] == 64);
   CHECK(cmd->uploader.main.offset == main_before_emb);
   CHECK(desc->generation == gen_before_emb + 1);
   CHECK(emb_bo.refcnt == 2);

   const uint64_t gen_after_first_emb = desc->generation;
   const uint64_t np_after_first_emb = desc->non_push_generation;
   const uint64_t nd_after_first_emb = desc->non_dynbuf_generation;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(desc->generation == gen_after_first_emb);
   CHECK(desc->non_push_generation == np_after_first_emb);
   CHECK(desc->non_dynbuf_generation == nd_after_first_emb);
   CHECK(cmd->uploader.main.offset == main_before_emb);
   f.dsl1.embedded_samplers = NULL;
   f.dsl1.embedded_samplers_bo = NULL;

   fixture_fini(&f);
   printf("PASS test_declines_and_guardrails\n");
}

/* Decode a standalone 8-byte VDM PPP_STATE_UPDATE record into its compact
 * GPU pointer and payload byte length, then locate its bytes in vdm_up_map. */
static void
test_fast_ppp_word_parity_and_dyn_desc_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f.fs_api->variants[0];

   /* Set up a complete render + dynamic state with stencil enabled and a
    * depth attachment so scissor_enable stays true when depth_bias toggles. */
   struct hk_image_view depth_iv = {0};
   gfx->render.cr.width = 128;
   gfx->render.cr.height = 128;
   gfx->render.area = (VkRect2D){{0, 0}, {128, 128}};
   gfx->render.layer_count = 1;
   gfx->render.tilebuffer.nr_samples = 1;
   gfx->render.depth_att.iview = &depth_iv;
   gfx->render.depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
   gfx->render.active_depth = true;
   gfx->render.stencil_att.iview = &depth_iv;
   gfx->render.stencil_att.vk_format = VK_FORMAT_S8_UINT;
   gfx->render.active_stencil = true;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_vs.key.prolog.hw = true;
   gfx->fast_link_fs.valid = true;

   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
   dyn->rs.line.width = 1.0f;
   dyn->rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_TRUE;
   dyn->rs.depth_bias.enable = false;
   dyn->rs.depth_bias.constant_factor = 0.0f;
   dyn->rs.depth_bias.slope_factor = 0.0f;
   dyn->rs.depth_bias.clamp = 0.0f;
   dyn->ms.rasterization_samples = 1;
   dyn->ds.stencil.test_enable = true;
   dyn->ds.stencil.front = (struct vk_stencil_test_face_state){
      .op = {.fail = VK_STENCIL_OP_KEEP, .pass = VK_STENCIL_OP_REPLACE,
             .depth_fail = VK_STENCIL_OP_KEEP, .compare = VK_COMPARE_OP_ALWAYS},
      .compare_mask = 0xff, .write_mask = 0xff, .reference = 0x11,
   };
   dyn->ds.stencil.back = (struct vk_stencil_test_face_state){
      .op = {.fail = VK_STENCIL_OP_KEEP, .pass = VK_STENCIL_OP_INVERT,
             .depth_fail = VK_STENCIL_OP_KEEP, .compare = VK_COMPARE_OP_EQUAL},
      .compare_mask = 0xaa, .write_mask = 0x55, .reference = 0x22,
   };
   desc->root.line_y_bias = 1.0f / (32.0f * 64.0f);
   desc->root.fs_depth_clamp[0] = 0.0f;
   desc->root.fs_depth_clamp[1] = 1.0f;
   bind_initial_and_arm(&f, false);

   /* Build ground-truth baseline HAL200 draw state via slow packer. */
   struct agx_hal200_draw_state ds_ref = {
      .fragment_program = f.cs.g17p_bind_tail.fs_program,
      .vertex_output_size = 4,
      .viewport_count = 1,
      .depth_clip = true,
      .scissor_enable = true,
      .depth_bias_enable = false,
      .viewports = {{
         .min_x = 0, .min_y = 0, .max_x = 64, .max_y = 64,
         .min_z_raw = 0, .max_z_raw = 0x3f800000u,
         .transform = {
            .translate_x = fui(32.0f), .scale_x = fui(32.0f),
            .translate_y = fui(32.0f), .scale_y = fui(32.0f),
            .translate_z = fui(0.0f), .scale_z = fui(1.0f),
         },
      }},
      .stencil_test = true,
      .stencil_front = {.enabled = true, .compare = VK_COMPARE_OP_ALWAYS,
                        .fail = VK_STENCIL_OP_KEEP,
                        .depth_fail = VK_STENCIL_OP_KEEP,
                        .pass = VK_STENCIL_OP_REPLACE,
                        .compare_mask = 0xff, .write_mask = 0xff,
                        .reference = 0x11},
      .stencil_back = {.enabled = true, .compare = VK_COMPARE_OP_EQUAL,
                       .fail = VK_STENCIL_OP_KEEP,
                       .depth_fail = VK_STENCIL_OP_KEEP,
                       .pass = VK_STENCIL_OP_INVERT,
                       .compare_mask = 0xaa, .write_mask = 0x55,
                       .reference = 0x22},
      .line_width = agx_pack_line_width(1.0f),
      .polygon_mode = VK_POLYGON_MODE_FILL,
      .object_type = AGX_OBJECT_TYPE_TRIANGLE,
      .cull_mode = VK_CULL_MODE_BACK_BIT,
      .front_face_ccw = true,
   };
   struct agx_hal200_draw_state_packed packed0 = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed0));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref, &packed0));

   util_dynarray_init(&f.cs.scissor, NULL);
   util_dynarray_init(&f.cs.depth_bias, NULL);
   memcpy(util_dynarray_grow_bytes(&f.cs.scissor, 1, AGX_SCISSOR_LENGTH),
          packed0.scissors, AGX_SCISSOR_LENGTH);
   memcpy(util_dynarray_grow_bytes(&f.cs.depth_bias, 1, AGX_DEPTH_BIAS_LENGTH),
          packed0.depth_bias, AGX_DEPTH_BIAS_LENGTH);
   f.cs.g17p_draw_state.offset = 0x1000;
   f.cs.g17p_draw_state.scissor_size = f.cs.scissor.size;
   f.cs.g17p_draw_state.depth_bias_size = f.cs.depth_bias.size;
   f.cs.g17p_draw_state.viewport_count = 1;

   const uint16_t init_ref = 0x2211u;
   const uint32_t init_masks =
      0xffu | (0xffu << 8) | (0x55u << 16) | (0xaau << 24);
   f.cs.g17p_bind_tail.valid = true;
   f.cs.g17p_bind_tail.state_compact = 0x12340;
   f.cs.g17p_bind_tail.cull_word = packed0.cull;
   f.cs.g17p_bind_tail.stencil_ref = init_ref;
   f.cs.g17p_bind_tail.stencil_masks = init_masks;
   f.cs.g17p_bind_tail.depth_bias_enable = false;
   f.cs.g17p_bind_tail.scissor_size = f.cs.scissor.size;
   f.cs.g17p_bind_tail.depth_bias_size = f.cs.depth_bias.size;
   f.cs.g17p_bind_tail.viewport_count = 1;

   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.viewport_valid = true;
   gfx->g17p_bind_tail_memo.state_compact = f.cs.g17p_bind_tail.state_compact;
   gfx->g17p_bind_tail_memo.fs = fs;
   gfx->g17p_bind_tail_memo.hw_vs = hw_vs;
   gfx->g17p_bind_tail_memo.fs_fields.stage_program =
      f.cs.g17p_bind_tail.fs_program;
   gfx->g17p_bind_tail_memo.cull_word = packed0.cull;
   gfx->g17p_bind_tail_memo.stencil_ref = init_ref;
   gfx->g17p_bind_tail_memo.stencil_masks = init_masks;
   gfx->g17p_bind_tail_memo.depth_bias_enable = false;
   gfx->g17p_bind_tail_memo.raster_fragment_control = packed0.raster_control;
   memcpy(gfx->g17p_bind_tail_memo.primary_face_words, packed0.primary_face,
          sizeof(packed0.primary_face));

   /* Capture dynamic state snapshot matching baseline. */
   gfx->g17p_bind_tail_dyn.viewport_count = 1;
   gfx->g17p_bind_tail_dyn.scissor_count = 1;
   gfx->g17p_bind_tail_dyn.viewports[0] = dyn->vp.viewports[0];
   gfx->g17p_bind_tail_dyn.scissors[0] = dyn->vp.scissors[0];
   gfx->g17p_bind_tail_dyn.cull_mode = dyn->rs.cull_mode;
   gfx->g17p_bind_tail_dyn.front_face = dyn->rs.front_face;
   gfx->g17p_bind_tail_dyn.polygon_mode = dyn->rs.polygon_mode;
   gfx->g17p_bind_tail_dyn.line_width_raw = fui(dyn->rs.line.width);
   gfx->g17p_bind_tail_dyn.depth_clip_enable = dyn->rs.depth_clip_enable;
   gfx->g17p_bind_tail_dyn.rasterization_samples = dyn->ms.rasterization_samples;
   gfx->g17p_bind_tail_dyn.stencil_test_enable = dyn->ds.stencil.test_enable;
   gfx->g17p_bind_tail_dyn.stencil_front = dyn->ds.stencil.front;
   gfx->g17p_bind_tail_dyn.stencil_back = dyn->ds.stencil.back;

   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = gfx->root;
   gfx->g17p_bind_tail.fragment_shader = fs;
   gfx->g17p_bind_tail.fragment_program = f.cs.g17p_bind_tail.fs_program;
   gfx->g17p_bind_tail.fragment_dma_set_index = -1;
   gfx->g17p_bind_tail.linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   gfx->g17p_bind_tail.linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   gfx->g17p_bind_tail.cull_word = packed0.cull;
   gfx->g17p_bind_tail.stencil_ref = init_ref;
   gfx->g17p_bind_tail.stencil_masks = init_masks;
   gfx->g17p_bind_tail.depth_bias_enable = false;
   gfx->g17p_bind_tail.render_samples = 1;
   gfx->g17p_bind_tail.viewport_count = 1;
   gfx->g17p_bind_tail.dynamic_generation = dyn->generation;
   gfx->g17p_bind_tail.descriptor_generation = desc->generation;
   gfx->g17p_bind_tail.non_dynbuf_descriptor_generation =
      desc->non_dynbuf_generation;
   gfx->g17p_bind_tail.vertex_buffer_generation = gfx->vertex_buffer_generation;

   /* Exercise hk_g17p_flush_dynamic_state_fast() via hk_CmdDraw() with
    * direct_draw_fast disarmed so hk_draw_impl() -> hk_flush_gfx_state() ->
    * hk_g17p_flush_dynamic_state_fast() runs directly. */
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   hk_agx3_direct_draw_fast_drop(gfx);

   /* 0. Fractional viewport update with a clamped negative start, for filled
    *    triangles: the scissor ends after the last pixel with its center in the
    *    viewport, which is 50 in X (50.5 < 50.7) and 39 in Y (40.5 > 40.2). */
   {
      dyn->vp.viewports[0] = (VkViewport){0.0f, -23.8f, 50.7f, 64.0f, 0.0f, 1.0f};
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
      dyn->generation++;
      uint8_t *vdm_frac = f.cs.current;
      hk_CmdDraw(cb, 3, 1, 0, 0);
      CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
      CHECK((size_t)((uint8_t *)f.cs.current - vdm_frac) ==
            2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
      struct agx_hal200_draw_state ds_frac = ds_ref;
      ds_frac.viewports[0].min_x = 0;
      ds_frac.viewports[0].max_x = 51;
      ds_frac.viewports[0].min_y = 0;
      ds_frac.viewports[0].max_y = 40;
      ds_frac.viewports[0].transform.translate_x = fui(0.0f + 0.5f * 50.7f);
      ds_frac.viewports[0].transform.scale_x = fui(50.7f * 0.5f);
      ds_frac.viewports[0].transform.translate_y = fui(-23.8f + 0.5f * 64.0f);
      ds_frac.viewports[0].transform.scale_y = fui(64.0f * 0.5f);
      struct agx_hal200_draw_state_packed packed_frac = {0};
      CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_frac,
                                                 &packed_frac));
      size_t frac_vp_len = 0;
      const uint8_t *frac_vp_rec = decode_ppp_record(&f, vdm_frac, &frac_vp_len);
      CHECK(frac_vp_len == packed_frac.viewport.length);
      CHECK(memcmp(frac_vp_rec, packed_frac.viewport.bytes, frac_vp_len) == 0);
      CHECK(memcmp((const uint8_t *)f.cs.scissor.data + f.cs.scissor.size -
                      AGX_SCISSOR_LENGTH,
                   packed_frac.scissors[0], AGX_SCISSOR_LENGTH) == 0);
      hk_agx3_direct_draw_fast_drop(gfx);
   }

   /* 1. Viewport update: must stay on fast path and match slow-path VIEWPORT
    *    payload and scissor record word-for-word. */
   dyn->vp.viewports[0] = (VkViewport){16.0f, 16.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   uint8_t *vdm0 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((size_t)((uint8_t *)f.cs.current - vdm0) ==
         2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   ds_ref.viewports[0].min_x = 16;
   ds_ref.viewports[0].min_y = 16;
   ds_ref.viewports[0].max_x = 64;
   ds_ref.viewports[0].max_y = 64;
   ds_ref.viewports[0].transform.translate_x = fui(48.0f);
   ds_ref.viewports[0].transform.translate_y = fui(48.0f);
   struct agx_hal200_draw_state_packed packed_vp = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed_vp));
   size_t vp_len = 0;
   const uint8_t *vp_rec = decode_ppp_record(&f, vdm0, &vp_len);
   CHECK(vp_len == packed_vp.viewport.length);
   CHECK(memcmp(vp_rec, packed_vp.viewport.bytes, vp_len) == 0);
   CHECK(memcmp((const uint8_t *)f.cs.scissor.data + f.cs.scissor.size -
                   AGX_SCISSOR_LENGTH,
                packed_vp.scissors[0], AGX_SCISSOR_LENGTH) == 0);

   /* 2. Redundant identical viewport+scissor re-set: 0 PPP bytes emitted! */
   hk_agx3_direct_draw_fast_drop(gfx);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   dyn->generation++;
   uint8_t *vdm1 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((size_t)((uint8_t *)f.cs.current - vdm1) == 16u);

   /* 3. Scissor-only update: matches slow-path VIEWPORT + scissor word-for-word. */
   hk_agx3_direct_draw_fast_drop(gfx);
   dyn->vp.scissors[0] = (VkRect2D){{24, 24}, {32, 32}};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   dyn->generation++;
   uint8_t *vdm2 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((size_t)((uint8_t *)f.cs.current - vdm2) ==
         2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   ds_ref.viewports[0].min_x = 24;
   ds_ref.viewports[0].min_y = 24;
   ds_ref.viewports[0].max_x = 56;
   ds_ref.viewports[0].max_y = 56;
   struct agx_hal200_draw_state_packed packed_sc = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed_sc));
   vp_rec = decode_ppp_record(&f, vdm2, &vp_len);
   CHECK(vp_len == packed_sc.viewport.length);
   CHECK(memcmp(vp_rec, packed_sc.viewport.bytes, vp_len) == 0);
   CHECK(memcmp((const uint8_t *)f.cs.scissor.data + f.cs.scissor.size -
                   AGX_SCISSOR_LENGTH,
                packed_sc.scissors[0], AGX_SCISSOR_LENGTH) == 0);

   /* 4. Depth-bias enable + factors update: emits selector PPP + PRIMARY_FACE
    *    (NO viewport PPP!) and matches slow-path PRIMARY_FACE + depth_bias
    *    record word-for-word. */
   hk_agx3_direct_draw_fast_drop(gfx);
   dyn->rs.depth_bias.enable = true;
   dyn->rs.depth_bias.constant_factor = 2.0f;
   dyn->rs.depth_bias.slope_factor = 1.5f;
   dyn->rs.depth_bias.clamp = 0.25f;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);
   dyn->generation++;
   uint8_t *vdm3 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(f.cs.g17p_bind_tail.depth_bias_enable);
   CHECK((size_t)((uint8_t *)f.cs.current - vdm3) ==
         2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   ds_ref.depth_bias_enable = true;
   ds_ref.depth_bias_raw = fui(2.0f);
   ds_ref.slope_scale_raw = fui(1.5f);
   ds_ref.depth_bias_clamp_raw = fui(0.25f);
   struct agx_hal200_draw_state_packed packed_db = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed_db));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref, &packed_db));
   CHECK(memcmp((const uint8_t *)f.cs.depth_bias.data + f.cs.depth_bias.size -
                   AGX_DEPTH_BIAS_LENGTH,
                packed_db.depth_bias[0], AGX_DEPTH_BIAS_LENGTH) == 0);
   size_t pf_len = 0;
   const uint8_t *pf_rec =
      decode_ppp_record(&f, vdm3 + AGX_VDM_PPP_STATE_CORE_LENGTH, &pf_len);
   CHECK(pf_len == AGX_PPP_HAL200_PRIMARY_FACE_LENGTH);
   CHECK(memcmp(pf_rec,
                packed_db.bind_group + AGX_HAL200_PRIMARY_FACE_OFFSET,
                pf_len) == 0);

   /* 5. Stencil compare_mask + write_mask update: emits 1 PRIMARY_FACE PPP
    *    record matching slow-path PRIMARY_FACE word-for-word. */
   hk_agx3_direct_draw_fast_drop(gfx);
   dyn->ds.stencil.front.compare_mask = 0x0fu;
   dyn->ds.stencil.front.write_mask = 0xf0u;
   dyn->ds.stencil.back.compare_mask = 0x33u;
   dyn->ds.stencil.back.write_mask = 0xccu;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
   dyn->generation++;
   uint8_t *vdm4 = f.cs.current;
   hk_CmdDraw(cb, 3, 1, 0, 0);
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK((size_t)((uint8_t *)f.cs.current - vdm4) ==
         1u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   ds_ref.stencil_front.compare_mask = 0x0fu;
   ds_ref.stencil_front.write_mask = 0xf0u;
   ds_ref.stencil_back.compare_mask = 0x33u;
   ds_ref.stencil_back.write_mask = 0xccu;
   struct agx_hal200_draw_state_packed packed_st = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref, &packed_st));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref, &packed_st));
   pf_rec = decode_ppp_record(&f, vdm4, &pf_len);
   CHECK(pf_len == AGX_PPP_HAL200_PRIMARY_FACE_LENGTH);
   CHECK(memcmp(pf_rec,
                packed_st.bind_group + AGX_HAL200_PRIMARY_FACE_OFFSET,
                pf_len) == 0);

   /* 6. Combined dyn_moved (stencil mask) + desc_rebind + patch_draw_params
    *    on the fast direct-draw path! */
   struct agx_draw arm_draw = {
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, arm_draw, false, false, false,
                                false);
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   CHECK(fast->valid && fast->desc_rebind_ready);
   fast->uses_base_param = true;
   fast->last_base_vertex = 0;
   fast->last_base_instance = 0;
   gfx->g17p_draw_params_host_valid = true;

   VkDescriptorSet s1b = hk_descriptor_set_to_handle(f.set1_b);
   hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   dyn->ds.stencil.front.reference = 0x7eu;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);
   dyn->generation++;
   uint8_t *vdm5 = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 9, 4));
   CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
   CHECK(fast->last_base_vertex == 9u && fast->last_base_instance == 4u);
   CHECK(f.cs.g17p_bind_tail.stencil_ref == 0x227eu);
   CHECK((uint8_t *)f.cs.current > vdm5);
   ds_ref.stencil_front.reference = 0x7eu;
   struct agx_hal200_draw_state_packed packed_comb = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref,
                                              &packed_comb));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref,
                                               &packed_comb));
   pf_rec = decode_ppp_record(&f, vdm5, &pf_len);
   CHECK(pf_len == AGX_PPP_HAL200_PRIMARY_FACE_LENGTH);
   CHECK(memcmp(pf_rec,
                packed_comb.bind_group + AGX_HAL200_PRIMARY_FACE_OFFSET,
                pf_len) == 0);

   /* 7. Regression test (Bug 1): republishes_base_param == true with
    *    MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE toggle (false -> true and
    *    true -> false) must emit PRIMARY_FACE.DEPTH_BIAS and update
    *    cs->g17p_bind_tail.depth_bias_enable. */
   {
      struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
      const bool orig_uses_base_param = linked_vs->b.uses_base_param;
      const bool orig_ctx_valid = f.cs.agx3_active_context_selector_valid;
      fs->b.info.depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
      gfx->g17p_bind_tail.root = gfx->root;
      gfx->g17p_bind_tail.descriptor_generation = desc->generation;
      gfx->g17p_bind_tail.non_dynbuf_descriptor_generation =
         desc->non_dynbuf_generation;
      gfx->g17p_bind_tail.vertex_buffer_generation =
         gfx->vertex_buffer_generation;
      linked_vs->b.uses_base_param = true;
      f.cs.agx3_active_context_selector_valid = true;

      for (int step = 0; step < 2; step++) {
         const bool enable = (step != 0);
         hk_agx3_direct_draw_fast_drop(gfx);
         dyn->rs.depth_bias.enable = enable;
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE);
         dyn->generation++;
         uint8_t *vdm_db = f.cs.current;
         hk_CmdDraw(cb, 3, 1, 0, 0);
         CHECK(!vk_dynamic_graphics_state_any_dirty(dyn));
         CHECK(f.cs.g17p_bind_tail.depth_bias_enable == enable);
         CHECK(gfx->g17p_bind_tail.depth_bias_enable == enable);

         ds_ref.depth_bias_enable = enable;
         struct agx_hal200_draw_state_packed packed_db = {0};
         CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds_ref,
                                                    &packed_db));
         CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds_ref,
                                                     &packed_db));
         bool found_pf = false;
         for (uint8_t *p = vdm_db;
              p + AGX_VDM_PPP_STATE_CORE_LENGTH <= (uint8_t *)f.cs.current;
              p += 4) {
            uint64_t ptr = 0;
            uint32_t words = 0;
            if (!agx_vdm_ppp_state_core_unpack(AGX_CHIP_G17P, p,
                                               AGX_VDM_PPP_STATE_CORE_LENGTH,
                                               &ptr, &words) ||
                (size_t)words * 4u != AGX_PPP_HAL200_PRIMARY_FACE_LENGTH)
               continue;
            size_t rec_len = 0;
            const uint8_t *rec = decode_ppp_record(&f, p, &rec_len);
            if (rec_len == AGX_PPP_HAL200_PRIMARY_FACE_LENGTH &&
                memcmp(rec,
                       packed_db.bind_group + AGX_HAL200_PRIMARY_FACE_OFFSET,
                       rec_len) == 0) {
               found_pf = true;
               break;
            }
         }
         CHECK(found_pf);
      }
      linked_vs->b.uses_base_param = orig_uses_base_param;
      f.cs.agx3_active_context_selector_valid = orig_ctx_valid;
   }

   /* 8. Regression test (Bug 2): rollback atomicity of
    *    gfx->g17p_bind_tail_memo.raster_fragment_control when a fallible step
    *    after hk_g17p_emit_viewport_ppp_update() fails. */
   {
      hk_agx3_arm_direct_draw_fast(cmd, &f.cs, arm_draw, false, false, false,
                                   false);
      CHECK(fast->valid && fast->desc_rebind_ready);
      const uint32_t saved_rc =
         gfx->g17p_bind_tail_memo.raster_fragment_control;
      /* A dirty vertex buffer that the descriptor rebind cannot translate
       * makes it decline after the PPP updates were emitted. */
      const uint32_t saved_vb_attribs = fast->vb_attribs_read;
      const uint8_t saved_vb_slots = fast->vb_slot_count;
      fast->vb_attribs_read = 1;
      fast->vb_slot_count = 0;
      gfx->dirty |= HK_DIRTY_VB;

      VkDescriptorSet s1a = hk_descriptor_set_to_handle(f.set1_a);
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a,
                               0, NULL);
      dyn->rs.depth_bias.enable = false;
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE);
      dyn->generation++;

      /* By then the PPP updates have also appended a scissor and a depth-bias
       * record, selected them and noted where they are selected. */
      const size_t saved_scissor = f.cs.scissor.size;
      const size_t saved_dbias = f.cs.depth_bias.size;
      const size_t saved_dbs_sites = f.cs.dbias_scissor_sites.size;
      const uint32_t saved_bt_scissor = f.cs.g17p_bind_tail.scissor_size;
      const uint32_t saved_bt_dbias = f.cs.g17p_bind_tail.depth_bias_size;
      const uint32_t saved_ds_offset = f.cs.g17p_draw_state.offset;
      const uint32_t saved_ds_scissor = f.cs.g17p_draw_state.scissor_size;
      const uint32_t saved_ds_dbias = f.cs.g17p_draw_state.depth_bias_size;

      uint8_t *vdm_rb = f.cs.current;
      CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 9, 4));
      CHECK(f.cs.current == vdm_rb);
      CHECK(f.cs.scissor.size == saved_scissor);
      CHECK(f.cs.depth_bias.size == saved_dbias);
      CHECK(f.cs.dbias_scissor_sites.size == saved_dbs_sites);
      CHECK(f.cs.g17p_bind_tail.scissor_size == saved_bt_scissor);
      CHECK(f.cs.g17p_bind_tail.depth_bias_size == saved_bt_dbias);
      CHECK(f.cs.g17p_draw_state.offset == saved_ds_offset);
      CHECK(f.cs.g17p_draw_state.scissor_size == saved_ds_scissor);
      CHECK(f.cs.g17p_draw_state.depth_bias_size == saved_ds_dbias);
      CHECK(f.cs.g17p_bind_tail.depth_bias_enable);
      CHECK(gfx->g17p_bind_tail_memo.raster_fragment_control == saved_rc);

      gfx->dirty &= ~HK_DIRTY_VB;
      fast->vb_attribs_read = saved_vb_attribs;
      fast->vb_slot_count = saved_vb_slots;
      dyn->rs.depth_bias.enable = true;
      vk_dynamic_graphics_state_clear_dirty(dyn);
   }

   /* 9. Early-reject FS + DS_STENCIL_WRITE_MASK must decline fast path cleanly
    *    without clearing dirty bits. */
   fs->b.info.writes_sample_mask = true;
   fs->b.info.depth_layout = FRAG_DEPTH_LAYOUT_UNCHANGED;
   dyn->ds.stencil.front.write_mask = 0x00u;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
   dyn->generation++;
   uint8_t *vdm6 = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 9, 4));
   CHECK(f.cs.current == vdm6);
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK));

   util_dynarray_fini(&f.cs.scissor);
   util_dynarray_fini(&f.cs.depth_bias);
   fixture_fini(&f);
   printf("PASS test_fast_ppp_word_parity_and_dyn_desc_rebind\n");
}

static void
test_descbuf_noop_does_not_split_m5_pass_merge(void)
{
   struct test_fixture f;
   fixture_init(&f, true);
   struct hk_cmd_buffer *cmd = &f.cmd;

   /* Simulate an open M5 ordered continuation requiring an attachment split on
    * graphics descriptor set changes without layout proof. */
   cmd->current_cs.gfx = &f.cs;
   f.cs.m5_ordered_needs_att_split = true;
   f.cs.m5_layout_proof = false;

   const uint32_t buf_idx = 0;
   VkDeviceSize off_a = 0x100;
   VkDeviceSize off_b = 0x200;
   VkSetDescriptorBufferOffsetsInfoEXT oi = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .firstSet = 0,
      .setCount = 1,
      .pBufferIndices = &buf_idx,
      .pOffsets = &off_a,
   };

   /* 1. Changing graphics descriptor-buffer offset MUST trigger split. */
   cmd->state.m5_ordered_split = false;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   CHECK(cmd->state.m5_ordered_split);

   /* 2. Rebinding identical descriptor-buffer offset (no-op) must NOT split. */
   cmd->state.m5_ordered_split = false;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   CHECK(!cmd->state.m5_ordered_split);

   /* 3. Changing to a different offset MUST trigger split. */
   oi.pOffsets = &off_b;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   CHECK(cmd->state.m5_ordered_split);

   /* 4. Compute-only descriptor-buffer offset change must NOT split gfx merge. */
   cmd->state.m5_ordered_split = false;
   VkSetDescriptorBufferOffsetsInfoEXT cs_oi = oi;
   cs_oi.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
   cs_oi.pOffsets = &off_a;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &cs_oi);
   CHECK(!cmd->state.m5_ordered_split);

   /* 5. Embedded immutable samplers: initial bind triggers split, identical
    *    rebind does NOT split, switching to a new BO triggers split. */
   uint8_t emb_bytes[64] = {0};
   struct agx_va emb_va1 = {.addr = UINT64_C(0x9e100000), .size_B = 4096};
   struct agx_bo emb_bo1 = {.dev = &f.dev.dev, .va = &emb_va1, .size = 4096, .refcnt = 1};
   struct agx_va emb_va2 = {.addr = UINT64_C(0x9e200000), .size_B = 4096};
   struct agx_bo emb_bo2 = {.dev = &f.dev.dev, .va = &emb_va2, .size = 4096, .refcnt = 1};
   f.dsl1.non_variable_descriptor_buffer_size = 64;
   f.dsl1.embedded_samplers = emb_bytes;
   f.dsl1.embedded_samplers_bo = &emb_bo1;

   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT emb_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_BUFFER_EMBEDDED_SAMPLERS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .set = 1,
   };

   cmd->state.m5_ordered_split = false;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(cmd->state.m5_ordered_split);

   cmd->state.m5_ordered_split = false;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(!cmd->state.m5_ordered_split);

   f.dsl1.embedded_samplers_bo = &emb_bo2;
   hk_CmdBindDescriptorBufferEmbeddedSamplers2EXT(hk_cmd_buffer_to_handle(cmd),
                                                  &emb_info);
   CHECK(cmd->state.m5_ordered_split);

   f.dsl1.embedded_samplers = NULL;
   f.dsl1.embedded_samplers_bo = NULL;
   fixture_fini(&f);
   printf("PASS test_descbuf_noop_does_not_split_m5_pass_merge\n");
}

static void
test_desc_rebind_tracks_read_img_bloom_and_deferred_frag_barrier(void)
{
   /* Verify that hk_agx3_fast_direct_draw_desc_rebind() updates
    * cs->sync.read_img_bloom and materializes deferred frag_img_barriers[]
    * across descriptor-set, descriptor-buffer, and inline push-descriptor
    * rebinds, restoring render-start USC invalidation and preserving WAR order
    * for a later render targeting the rebound image. */
   struct test_fixture f;
   fixture_init(&f, false);
   f.dev.load_hazard_frag = true;
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *fs = &f.fs_api->variants[0];
   fs->info.reads_images = true;

   const uint64_t va_a = UINT64_C(0x80000000);
   uint64_t va_b = UINT64_C(0x81000000);
   const uint64_t bloom_a = hk_sync_image_bloom(va_a);
   while (hk_sync_image_bloom(va_b) & bloom_a)
      va_b += 0x10000ull;
   const uint64_t bloom_b = hk_sync_image_bloom(va_b);
   uint64_t va_c = va_b + 0x1000000ull;
   while (hk_sync_image_bloom(va_c) & (bloom_a | bloom_b))
      va_c += 0x10000ull;
   const uint64_t bloom_c = hk_sync_image_bloom(va_c);
   uint64_t va_out = va_c + 0x1000000ull;
   while (hk_sync_image_bloom(va_out) & (bloom_a | bloom_b | bloom_c))
      va_out += 0x10000ull;
   const uint64_t bloom_out = hk_sync_image_bloom(va_out);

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
   struct hk_image img_out = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_out}},
   };
   const VkRect2D area = {{0, 0}, {64, 64}};

   /* 1. Render Pass A (r1) writes img_b and ends with an attachment -> fragment
    *    read barrier, which defers into cmd->sync.frag_img_barriers[]. */
   struct hk_cs r1 = {.type = HK_CS_VDM};
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_b.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_b,
                                   va_b + 0x10000ull, va_b, va_b + 0x10000ull,
                                   0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_b;
   list_addtail(&r1.node, &cmd->control_streams);
   struct hk_cs *r1_slot = &r1;
   hk_sync_stream_created(cmd, &r1, &r1_slot, false);
   hk_sync_end_rendering(cmd, false);

   const VkImageMemoryBarrier2 att_to_frag_b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo dep_b = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &att_to_frag_b,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep_b, true);
   CHECK(cmd->sync.frag_img_barrier_count == 1);
   CHECK(cmd->sync.frag_img_barrier_max_vdm == &r1);

   /* 2. Render Pass B (f.cs) renders to img_out. Draw 1 binds set1_a (TexA),
    *    which does not overlap img_b, leaving f.cs without a wait on r1 and
    *    with USC invalidation elided. */
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_out.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_out,
                                   va_out + 0x10000ull, va_out,
                                   va_out + 0x10000ull, 0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_out;
   list_addtail(&f.cs.node, &cmd->control_streams);
   hk_sync_stream_created(cmd, &f.cs, &cmd->current_cs.gfx, false);

   f.set1_a->gfx_img_bloom = bloom_a;
   f.set1_b->gfx_img_bloom = bloom_b;

   bind_initial_and_arm(&f, false);
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   CHECK(fast->valid && fast->desc_rebind_ready);
   hk_note_pre_raster_images_ex(cmd, &f.cs, true);
   CHECK(f.cs.sync.read_img_bloom == bloom_a);
   CHECK(f.cs.sync.dep[HK_SYNC_VDM].cut == NULL);
   uint32_t vdm_barrier_word = 0;
   f.cs.agx3_vdm_barrier_ptr = &vdm_barrier_word;
   f.cs.sync.usc_inval_elided = true;

   /* 3. Draw 2 rebinds set1_b (img_b) on the fast direct-draw path: must
    *    record bloom_b into read_img_bloom, materialize RAW wait on r1, and
    *    restore render-start USC invalidation. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((f.cs.sync.read_img_bloom & bloom_b) == bloom_b);
   CHECK(f.cs.sync.dep[HK_SYNC_VDM].cut == &r1);
   CHECK(!f.cs.sync.usc_inval_elided);
   CHECK((vdm_barrier_word & AGX_VDM_BARRIER_CORE_USC_INVAL) != 0);
   hk_sync_end_rendering(cmd, false);

   /* 4. Render Pass C (r3) transitions img_b back to COLOR_ATTACHMENT_OPTIMAL
    *    via a narrowed attachment-only barrier and writes img_b: WAR wait on
    *    Render Pass B (f.cs) must be preserved via f.cs.sync.read_img_bloom. */
   const VkImageMemoryBarrier2 frag_to_att_b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo dep_war_b = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &frag_to_att_b,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep_war_b, true);

   struct hk_cs r3 = {.type = HK_CS_VDM};
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_b.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_b,
                                   va_b + 0x10000ull, va_b, va_b + 0x10000ull,
                                   0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_b;
   list_addtail(&r3.node, &cmd->control_streams);
   struct hk_cs *r3_slot = &r3;
   hk_sync_stream_created(cmd, &r3, &r3_slot, false);
   CHECK(r3.sync.dep[HK_SYNC_VDM].cut == &f.cs);
   hk_sync_end_rendering(cmd, false);

   /* 5. Push-descriptor inline rebind and descriptor-buffer offset rebind on
    *    the fast direct-draw path: both must track read_img_bloom and
    *    materialize deferred frag_img_barriers[]. */
   uint64_t va_d = va_out + 0x1000000ull;
   while (hk_sync_image_bloom(va_d) & (bloom_a | bloom_b | bloom_c | bloom_out))
      va_d += 0x10000ull;
   const uint64_t bloom_d = hk_sync_image_bloom(va_d);
   uint64_t va_out2 = va_d + 0x1000000ull;
   while (hk_sync_image_bloom(va_out2) &
          (bloom_a | bloom_b | bloom_c | bloom_out | bloom_d))
      va_out2 += 0x10000ull;
   const uint64_t bloom_out2 = hk_sync_image_bloom(va_out2);

   struct hk_image img_d = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_d}},
   };
   struct hk_image img_out2 = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE},
             .tiling = VK_IMAGE_TILING_OPTIMAL},
      .plane_count = 1,
      .planes = {{.addr = va_out2}},
   };

   struct hk_cs r_c = {.type = HK_CS_VDM};
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_c.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_c,
                                   va_c + 0x10000ull, va_c, va_c + 0x10000ull,
                                   0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_c;
   list_addtail(&r_c.node, &cmd->control_streams);
   struct hk_cs *r_c_slot = &r_c;
   hk_sync_stream_created(cmd, &r_c, &r_c_slot, false);
   hk_sync_end_rendering(cmd, false);

   VkImageMemoryBarrier2 att_to_frag_c = att_to_frag_b;
   att_to_frag_c.image = hk_image_to_handle(&img_c);
   const VkDependencyInfo dep_c = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &att_to_frag_c,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep_c, true);

   struct hk_cs r_d = {.type = HK_CS_VDM};
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_d.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_d,
                                   va_d + 0x10000ull, va_d, va_d + 0x10000ull,
                                   0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_d;
   list_addtail(&r_d.node, &cmd->control_streams);
   struct hk_cs *r_d_slot = &r_d;
   hk_sync_stream_created(cmd, &r_d, &r_d_slot, false);
   hk_sync_end_rendering(cmd, false);

   VkImageMemoryBarrier2 att_to_frag_d = att_to_frag_b;
   att_to_frag_d.image = hk_image_to_handle(&img_d);
   const VkDependencyInfo dep_d = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &att_to_frag_d,
   };
   hk_sync_pipeline_barrier_info(cmd, &dep_d, true);

   struct hk_cs r4 = f.cs;
   memset(&r4.sync, 0, sizeof(r4.sync));
   r4.current = f.vdm_buf;
   r4.start = f.vdm_buf;
   r4.end = f.vdm_buf + 16384;
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint_va_spans(cmd, &img_out2.vk, 0, 0, 1, 64, 64, area,
                                   false, false, true, true, false, va_out2,
                                   va_out2 + 0x10000ull, va_out2,
                                   va_out2 + 0x10000ull, 0, 0);
   hk_sync_pass_footprints_done(cmd);
   gfx->render.att_bloom = bloom_out2;
   list_addtail(&r4.node, &cmd->control_streams);
   cmd->current_cs.gfx = &r4;
   hk_sync_stream_created(cmd, &r4, &cmd->current_cs.gfx, false);

   /* Re-arm fast draw on r4 with set1_a (TexA). */
   VkDescriptorSet s1a = hk_descriptor_set_to_handle(f.set1_a);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a, 0,
                            NULL);
   struct hk_descriptor_state *desc = &gfx->descriptors;
   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);
   struct agx_draw arm_draw = {
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };
   hk_agx3_arm_direct_draw_fast(cmd, &r4, arm_draw, false, false, false,
                                false);
   CHECK(fast->valid && fast->desc_rebind_ready);
   hk_note_pre_raster_images_ex(cmd, &r4, true);
   CHECK(r4.sync.read_img_bloom == bloom_a);
   CHECK(r4.sync.dep[HK_SYNC_VDM].cut == NULL);

   /* Inline push-descriptor rebind referencing img_c waits on r_c (not r_d). */
   struct hk_push_descriptor_set push1 = {
      .size = 64,
      .data_dirty = true,
      .gfx_img_bloom = bloom_c,
   };
   memset(push1.data, 0x5a, 64);
   desc->push[1] = &push1;
   desc->push_active |= BITFIELD_BIT(1);
   desc->push_dirty |= BITFIELD_BIT(1);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((r4.sync.read_img_bloom & bloom_c) == bloom_c);
   CHECK(r4.sync.dep[HK_SYNC_VDM].cut == &r_c);
   desc->push[1] = NULL;
   desc->push_active &= ~BITFIELD_BIT(1);

   /* Descriptor-buffer offset rebind fails closed to UINT64_MAX and waits on
    * the latest deferred barrier (r_d). */
   cmd->state.descriptor_buffers[0] = UINT64_C(0x31000000);
   const uint32_t db_idx = 0;
   const VkDeviceSize db_off = 0x200;
   const VkSetDescriptorBufferOffsetsInfoEXT db_oi = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .firstSet = 1,
      .setCount = 1,
      .pBufferIndices = &db_idx,
      .pOffsets = &db_off,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &db_oi);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(r4.sync.read_img_bloom == UINT64_MAX);
   CHECK(r4.sync.dep[HK_SYNC_VDM].cut == &r_d);
   hk_sync_end_rendering(cmd, false);

   fixture_fini(&f);
   printf("PASS test_desc_rebind_tracks_read_img_bloom_and_deferred_frag_barrier\n");
}

static void
test_vs_image_reads_desc_rebind_and_sync(void)
{
   /* 1. Sodium-shaped terrain draw: VS reads images and its preamble reads
    * push constants through root_desc_addr (root_bypass_ok stays true for
    * non-push categories, while push-constant updates conflict with VS root
    * reads), while FS reads only set 1. Push-constant + VB region switches
    * must stay on fast direct-draw via desc_rebind without re-emitting FS PPP
    * state. */
   {
      struct test_fixture f;
      fixture_init(&f, true);
      f.dev.dev.params.features |= DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

      hw_vs->info.reads_images = true;
      hw_vs->b.info.has_preamble = true;
      hw_vs->b.info.agx3_root_uniform_usage_valid = true;
      hw_vs->b.info.agx3_preamble_uses_root_uniform = true;
      hw_vs->info.agx3_root_reads = HK_ROOT_READS_PUSH;
      hw_vs->info.agx3_push_read_dwords = BITFIELD64_MASK(5);

      const uint64_t bloom_a = UINT64_C(1) << 5;
      const uint64_t bloom_b = UINT64_C(1) << 19;
      f.set0_a->vs_img_bloom = bloom_a;
      f.set0_b->vs_img_bloom = bloom_b;

      bind_initial_and_arm(&f, false);
      CHECK(fast->valid && fast->root_bypass_ok && fast->desc_rebind_ready);

      hk_note_pre_raster_images_ex(cmd, &f.cs, true);
      CHECK(f.cs.sync.vtx_images && !f.cs.sync.vtx_img_unsafe);
      CHECK((f.cs.sync.vtx_img_bloom & bloom_a) == bloom_a);
      CHECK((f.cs.sync.vtx_img_bloom & bloom_b) == 0);

      const uint64_t fs_prog0 = f.cs.g17p_bind_tail.fs_program;
      const uint64_t vs_prog0 = fast->last_vs_program;
      const uint64_t root0 = gfx->root;

      /* Chunk region switch: 20B push constants + new VB, same descriptor set. */
      const uint32_t pc[5] = {10, 20, 30, 40, 50};
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                          vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), pc);
      const struct hk_addr_range vb1 = {
         .addr = UINT64_C(0x71000000),
         .range = 4096,
      };
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1);

      uint8_t *vdm_before = f.cs.current;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      /* Only VS VDM update + 28B draw — zero FS PPP emission. */
      CHECK((uint8_t *)f.cs.current - vdm_before ==
            AGX_VDM_STATE_UPDATE_LENGTH + 28);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);
      CHECK(fast->last_vs_program != vs_prog0);
      CHECK(gfx->root != root0 && fast->root == gfx->root);
      CHECK(desc->root.draw.attrib_base[0] == UINT64_C(0x71000000));
      CHECK(!(gfx->dirty & HK_DIRTY_VB));

      /* Descriptor set rebind on set 0 must record set0_b's vs_img_bloom. */
      VkDescriptorSet s0b = hk_descriptor_set_to_handle(f.set0_b);
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0b,
                               0, NULL);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(!f.cs.sync.vtx_img_unsafe);
      CHECK((f.cs.sync.vtx_img_bloom & (bloom_a | bloom_b)) ==
            (bloom_a | bloom_b));

      /* Inline push-descriptor rebind, including byte-identical last_gpu_addr
       * reuse (root_changed == false), must still update vtx_img_bloom. */
      const uint64_t bloom_c = UINT64_C(1) << 33;
      const uint64_t bloom_d = UINT64_C(1) << 47;
      struct hk_push_descriptor_set push1 = {
         .size = 64,
         .data_dirty = true,
         .vs_img_bloom = bloom_c,
      };
      memset(push1.data, 0x3c, 64);
      desc->push[1] = &push1;
      desc->push_active |= BITFIELD_BIT(1);
      desc->push_dirty |= BITFIELD_BIT(1);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(!f.cs.sync.vtx_img_unsafe);
      CHECK((f.cs.sync.vtx_img_bloom & bloom_c) == bloom_c);

      /* Simulate push-descriptor cache hit (same last_gpu_addr, non_dynbuf
       * generation unchanged) with updated vs_img_bloom. */
      push1.last_gpu_addr = desc->root.sets[1];
      push1.last_size = 64;
      push1.data_dirty = false;
      push1.vs_img_bloom |= bloom_d;
      desc->push_dirty |= BITFIELD_BIT(1);
      const uint64_t gen_before = desc->non_dynbuf_generation;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(desc->non_dynbuf_generation == gen_before);
      CHECK((f.cs.sync.vtx_img_bloom & bloom_d) == bloom_d);

      desc->push[1] = NULL;
      desc->push_active &= ~BITFIELD_BIT(1);

      /* Rebinding a descriptor set with vs_img_unsafe escalates vtx_img_unsafe. */
      f.set0_a->vs_img_unsafe = true;
      VkDescriptorSet s0a = hk_descriptor_set_to_handle(f.set0_a);
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a,
                               0, NULL);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.sync.vtx_img_unsafe);

      fixture_fini(&f);
   }

   /* 2. Stale vs_img_alias_state and descriptor-buffer rebind fail closed to
    * vtx_img_unsafe on fast desc_rebind. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      struct test_fixture f;
      fixture_init(&f, mode == 1);
      f.dev.dev.params.features |= DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

      hw_vs->info.reads_images = true;
      f.set0_a->vs_img_bloom = UINT64_C(1) << 2;
      bind_initial_and_arm(&f, false);
      CHECK(fast->valid && fast->desc_rebind_ready);
      hk_note_pre_raster_images_ex(cmd, &f.cs, true);
      CHECK(!f.cs.sync.vtx_img_unsafe);

      if (mode == 0) {
         /* Stale alias generation on newly bound set0_b. */
         f.dev.image_va_alias_gen = 5;
         f.set0_b->vs_img_alias_state = 2; /* gen 1 != 5 */
         VkDescriptorSet s0b = hk_descriptor_set_to_handle(f.set0_b);
         hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                                  VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  vk_pipeline_layout_to_handle(&f.pl), 0, 1,
                                  &s0b, 0, NULL);
      } else {
         /* Descriptor buffer rebind sets desc->buffer_active != 0. */
         cmd->state.descriptor_buffers[0] = UINT64_C(0x31000000);
         const uint32_t db_idx = 0;
         const VkDeviceSize db_off = 0x100;
         const VkSetDescriptorBufferOffsetsInfoEXT db_oi = {
            .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
            .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
            .layout = vk_pipeline_layout_to_handle(&f.pl),
            .firstSet = 0,
            .setCount = 1,
            .pBufferIndices = &db_idx,
            .pOffsets = &db_off,
         };
         hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd),
                                              &db_oi);
      }

      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.sync.vtx_img_unsafe);
      fixture_fini(&f);
   }

   printf("PASS test_vs_image_reads_desc_rebind_and_sync\n");
}

static void
test_sets_slice_dedup_cache_and_header_bypass_loader(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   CHECK(fast->valid && fast->desc_rebind_ready);

   /* Verify root_sets_only FS launch stays on simple_sources fast loop! */
   bool found_fs_launch = false;
   for (unsigned s = 0; s < HK_IOTO_LAUNCH_SLOTS; ++s) {
      if ((gfx->g17p_launch_valid_mask[1] & BITFIELD64_BIT(s)) &&
          gfx->g17p_launch[1][s].root_sets_only) {
         CHECK(gfx->g17p_launch[1][s].simple_sources);
         found_fs_launch = true;
      }
   }
   CHECK(found_fs_launch);

   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;
   VkDescriptorSet s1a = hk_descriptor_set_to_handle(f.set1_a);
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(f.set1_b);

   /* 1st rebind to set1_b: populates slot 0 of agx3_sets_slice cache. */
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(gfx->agx3_sets_slice_count == 1);
   const uint64_t fs_prog_b = f.cs.g17p_bind_tail.fs_program;

   /* 2nd rebind back to set1_a: populates slot 1 of agx3_sets_slice cache. */
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a, 0,
                            NULL);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(gfx->agx3_sets_slice_count == 2);
   const uint64_t fs_prog_a = f.cs.g17p_bind_tail.fs_program;
   CHECK(fs_prog_a != fs_prog_b);

   /* Subsequent alternating rebinds (set1_b <-> set1_a) must hit BOTH the
    * sets_slice dedup cache (zero main uploader growth) AND the FS Ioto cache
    * (zero Ioto arena growth and identical FS program VAs)! */
   const uint32_t main_before = cmd->uploader.main.offset;
   const uint32_t ioto_before = cmd->ioto.cursor;
   for (unsigned iter = 0; iter < 4; ++iter) {
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b,
                               0, NULL);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog_b);

      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a,
                               0, NULL);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog_a);
   }
   CHECK(cmd->uploader.main.offset == main_before);
   CHECK(cmd->ioto.cursor == ioto_before);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->agx3_sets_slice_count == 2);

   /* Graphics state invalidation clears the sets_slice dedup cache cleanly. */
   hk_cmd_invalidate_graphics_state(cmd);
   CHECK(gfx->agx3_sets_slice_count == 0);
   CHECK(gfx->agx3_sets_slice_lru == 0);

   fixture_fini(&f);
   printf("PASS test_sets_slice_dedup_cache_and_header_bypass_loader\n");
}

static void
test_multi_material_sets_slice_and_fs_ioto_cache(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   CHECK(fast->valid && fast->desc_rebind_ready);

   /* 16 distinct set1 materials (2x larger than the old 8-entry sets_slice
    * ring and 8-slot Ioto MRU+history): cycling all 16 on 1 pipeline must
    * stay resident in BOTH the 16x2 sets_slice cache and the 16x4 FS Ioto
    * program cache with zero root uploads and near-zero/zero repeat growth. */
   enum { NUM_MATS = 16 };
   struct hk_descriptor_set *mats[NUM_MATS];
   uint64_t fs_progs[NUM_MATS];
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;

   for (unsigned i = 0; i < NUM_MATS; ++i) {
      mats[i] = calloc(1, sizeof(*mats[i]));
      CHECK(mats[i] != NULL);
      vk_object_base_init(&f.dev.vk, &mats[i]->base,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
      mats[i]->layout = f.set1_a->layout;
      mats[i]->addr = f.set1_a->addr + 0x1000ULL * (i + 2);
      mats[i]->mapped_ptr = f.set1_a_mem;
      mats[i]->size = 256;
      mats[i]->vs_img_alias_state = 0;

      VkDescriptorSet ds = hk_descriptor_set_to_handle(mats[i]);
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 1, 1, &ds,
                               0, NULL);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      fs_progs[i] = f.cs.g17p_bind_tail.fs_program;
      CHECK(fs_progs[i] != 0);
      for (unsigned j = 0; j < i; ++j)
         CHECK(fs_progs[i] != fs_progs[j]);
   }
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->agx3_sets_slice_count >= 12);

   const uint32_t main_after_warm = cmd->uploader.main.offset;
   const uint32_t ioto_after_warm = cmd->ioto.cursor;
   unsigned exact_hits = 0;
   for (unsigned iter = 0; iter < 3; ++iter) {
      for (unsigned i = 0; i < NUM_MATS; ++i) {
         VkDescriptorSet ds = hk_descriptor_set_to_handle(mats[i]);
         hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                                  VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  vk_pipeline_layout_to_handle(&f.pl), 1, 1,
                                  &ds, 0, NULL);
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         if (f.cs.g17p_bind_tail.fs_program == fs_progs[i])
            exact_hits++;
      }
   }
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   /* With the old 8-entry sets_slice ring + single-material Ioto prog cache,
    * cycling 16 materials got 0/48 hits and re-uploaded every draw. Now the
    * vast majority (or all 48/48) hit without allocating new slices/Ioto. */
   CHECK(exact_hits >= 36);
   if (exact_hits == 3 * NUM_MATS) {
      CHECK(cmd->uploader.main.offset == main_after_warm);
      CHECK(cmd->ioto.cursor == ioto_after_warm);
   }

   /* O(1) generation invalidation drops all 16 cached slices cleanly. */
   const uint32_t gen_before = gfx->agx3_sets_slice_gen;
   hk_cmd_invalidate_graphics_state(cmd);
   CHECK(gfx->agx3_sets_slice_count == 0);
   CHECK(gfx->agx3_sets_slice_gen != gen_before);

   for (unsigned i = 0; i < NUM_MATS; ++i)
      free(mats[i]);
   fixture_fini(&f);
   printf("PASS test_multi_material_sets_slice_and_fs_ioto_cache\n");
}

static void
test_ioto_base_groups_prevent_shape_blowout(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_shader *vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

   /* Configure a VS with:
    *   - root descriptor header
    *   - 2 push-constant DMA spans (same lockstep push group)
    *   - 2 UBO0 DMA spans (set 0 desc 0, same lockstep buffer group)
    *   - 2 UBO1 DMA spans (set 0 desc 16, distinct lockstep buffer group)
    *   - draw_params (singleton)
    * All initial addresses sit within < 32 KiB so ungrouped caching would
    * falsely cluster them and blow out at shapes >= 4 on independent drift. */
   const unsigned root_u = vs->info.agx3_root_uniform;
   vs->info.agx3_uses_root = true;
   vs->info.set_count = 1;
   vs->info.vs.attribs_read = 0;
   BITSET_ZERO(vs->info.vs.attrib_components_read);
   vs->b.info.agx3_uniform_halfs_valid = false;
   vs->b.info.agx3_uniform_dma_count = 6;
   vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = root_u,
      .dest = 64,
      .halfs = 2,
      .offset_B = hk_root_descriptor_offset(push),
   };
   vs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = root_u,
      .dest = 72,
      .halfs = 2,
      .offset_B = hk_root_descriptor_offset(push) + 32,
   };
   vs->b.info.agx3_uniform_dma[2] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = root_u + 4,
      .descriptor_B = 0,
      .dest = 80,
      .halfs = 2,
      .offset_B = 0,
   };
   vs->b.info.agx3_uniform_dma[3] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = root_u + 4,
      .descriptor_B = 0,
      .dest = 88,
      .halfs = 2,
      .offset_B = 64,
   };
   vs->b.info.agx3_uniform_dma[4] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = root_u + 4,
      .descriptor_B = 16,
      .dest = 96,
      .halfs = 2,
      .offset_B = 0,
   };
   vs->b.info.agx3_uniform_dma[5] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = root_u + 4,
      .descriptor_B = 16,
      .dest = 104,
      .halfs = 2,
      .offset_B = 64,
   };

   /* Populate two UBO descriptors in set0_a whose Draw-1 VAs sit within
    * 4 KiB of gfx->root and gfx->draw_params. */
   struct hk_buffer_address ba0 = {
      .base_addr = f.root_va.addr + 0x1000,
      .size = 256,
   };
   struct hk_buffer_address ba1 = {
      .base_addr = f.root_va.addr + 0x2000,
      .size = 256,
   };
   memcpy(f.set0_a_mem + 0, &ba0, sizeof(ba0));
   memcpy(f.set0_a_mem + 16, &ba1, sizeof(ba1));

   VkDescriptorSet s0a = hk_descriptor_set_to_handle(f.set0_a);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 0,
                            NULL);
   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   gfx->draw_params = f.root_va.addr + 0x0800;

   /* Direct unit check of hk_ioto_compute_base_groups(). */
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t groups[HK_IOTO_PATCH_MAX_RANGES];
   size_t rcount = 0;
   CHECK(hk_g17p_graphics_uniform_ranges(cmd, vs, &f.linked_vs, gfx->root,
                                         ranges, &rcount, sources));
   CHECK(hk_ioto_compute_base_groups(vs, sources, ranges, rcount, groups));
   int idx_root = -1, idx_p0 = -1, idx_p1 = -1;
   int idx_u0a = -1, idx_u0b = -1, idx_u1a = -1, idx_u1b = -1;
   for (size_t i = 0; i < rcount; ++i) {
      if (sources[i] == HK_IOTO_RANGE_SOURCE_ROOT)
         idx_root = (int)i;
      else if (ranges[i].start_halfs == 64)
         idx_p0 = (int)i;
      else if (ranges[i].start_halfs == 72)
         idx_p1 = (int)i;
      else if (ranges[i].start_halfs == 80)
         idx_u0a = (int)i;
      else if (ranges[i].start_halfs == 88)
         idx_u0b = (int)i;
      else if (ranges[i].start_halfs == 96)
         idx_u1a = (int)i;
      else if (ranges[i].start_halfs == 104)
         idx_u1b = (int)i;
   }
   CHECK(idx_root >= 0 && idx_p0 >= 0 && idx_p1 >= 0 && idx_u0a >= 0 &&
         idx_u0b >= 0 && idx_u1a >= 0 && idx_u1b >= 0);
   CHECK(groups[idx_p0] == groups[idx_p1] && groups[idx_p0] != groups[idx_root]);
   CHECK(groups[idx_u0a] == groups[idx_u0b] &&
         groups[idx_u1a] == groups[idx_u1b] &&
         groups[idx_u0a] != groups[idx_u1a] &&
         groups[idx_u0a] != groups[idx_root]);

   /* Draw 1 publishes primary loader: all 3 intra-group pairs (push, UBO0,
    * UBO1) share base registers while staying isolated across groups, and all
    * 4 base registers fit under dest_half < 32 so their initial high words use
    * compact short_hi LDIMMs. */
   const uint64_t p0 = hk_upload_usc_words(cmd, vs, &f.linked_vs);
   CHECK(p0 != 0);
   const struct hk_ioto_gfx_loader *loader0 = gfx->g17p_ioto[0].loader;
   CHECK(loader0 != NULL);

   /* Drift root, UBO0, UBO1, and draw_params independently across 6 draws:
    * every draw must reuse the EXACT SAME primary loader (zero new shapes,
    * zero shapes >= 4 blowout!). */
   for (unsigned d = 1; d <= 6; ++d) {
      ba0.base_addr = f.root_va.addr + 0x100000ULL * d;
      ba1.base_addr = f.root_va.addr + 0x500000ULL * d + 0x30000ULL;
      memcpy(f.set0_a_mem + 0, &ba0, sizeof(ba0));
      memcpy(f.set0_a_mem + 16, &ba1, sizeof(ba1));
      gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      gfx->draw_params = f.root_va.addr + 0x20000ULL * d;
      const uint64_t pd = hk_upload_usc_words(cmd, vs, &f.linked_vs);
      CHECK(pd != 0);
      CHECK(gfx->g17p_ioto[0].loader == loader0);
   }

   /* Now cross hi >= 128 on UBO0 and UBO1 across 6 draws: loader0 misses
    * short_hi, publishes a widened grouped loader, and reuses it across every
    * subsequent high-VA and low-VA draw. */
   const struct hk_ioto_gfx_loader *hi_loader = NULL;
   for (unsigned d = 1; d <= 6; ++d) {
      ba0.base_addr = ((uint64_t)(0x90 + d) << 32) | 0x4000ULL;
      ba1.base_addr = ((uint64_t)(0xa0 + d) << 32) | 0x8000ULL;
      memcpy(f.set0_a_mem + 0, &ba0, sizeof(ba0));
      memcpy(f.set0_a_mem + 16, &ba1, sizeof(ba1));
      gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      gfx->draw_params = ((uint64_t)(0xb0 + d) << 32) | 0x2000ULL;
      const uint64_t pd = hk_upload_usc_words(cmd, vs, &f.linked_vs);
      CHECK(pd != 0);
      if (d == 1)
         hi_loader = gfx->g17p_ioto[0].loader;
      else
         CHECK(gfx->g17p_ioto[0].loader == hi_loader);
   }
   CHECK(hi_loader != NULL && hi_loader != loader0);

   /* Returning to hi < 128 still fits the widened grouped hi_loader with zero
    * loader thrashing or cache churn. */
   ba0.base_addr = f.root_va.addr + 0x900000ULL;
   ba1.base_addr = f.root_va.addr + 0xa00000ULL;
   memcpy(f.set0_a_mem + 0, &ba0, sizeof(ba0));
   memcpy(f.set0_a_mem + 16, &ba1, sizeof(ba1));
   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   gfx->draw_params = f.root_va.addr + 0x0800ULL;
   CHECK(hk_upload_usc_words(cmd, vs, &f.linked_vs) != 0);
   CHECK(gfx->g17p_ioto[0].loader == hi_loader);

   fixture_fini(&f);
   printf("PASS test_ioto_base_groups_prevent_shape_blowout\n");
}

static void
test_bypass_dynbuf_sync_and_2slot_fail_mask(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

   /* Configure a VS with 1 push DMA span + 1 dynamic_buffers[0] DMA span so
    * pure-dynbuf updates followed by push draws run through
    * hk_agx3_fast_direct_draw_bypass() and keep fast->ioto_bytes in sync. */
   const unsigned root_u = vs->info.agx3_root_uniform;
   vs->info.agx3_uses_root = false;
   vs->info.set_count = 0;
   vs->info.vs.attribs_read = 0;
   BITSET_ZERO(vs->info.vs.attrib_components_read);
   vs->b.info.agx3_root_uniform_usage_valid = true;
   vs->b.info.agx3_main_uses_root_uniform = false;
   vs->b.info.agx3_uniform_halfs_valid = false;
   vs->b.info.agx3_uniform_dma_count = 2;
   vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = root_u,
      .dest = 16,
      .halfs = 10, /* 20B push -> non-inline, uses main upload */
      .offset_B = hk_root_descriptor_offset(push),
   };
   vs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = root_u,
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
      .dest = 32,
      .halfs = 8,
      .offset_B = 16,
   };

   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x40000000),
      .size = 65536,
   };
   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   hk_root_mark_clean(desc);
   CHECK(hk_upload_usc_words(cmd, vs, &f.linked_vs) != 0);

   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, vs, &f.linked_vs, fast));
   CHECK(fast->push_bypass_ready && fast->dynbuf_bypass_ready);
   CHECK(!fast->push_inline_imm);

   fast->cs = &f.cs;
   fast->cs_chunk_gpu = f.cs.chunk.gpu;
   fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = gfx->root;
   fast->sync_epoch = cmd->sync.epoch;
   fast->bind_tail_compact = f.cs.g17p_bind_tail.state_compact;
   fast->is_native_agx3 = true;
   fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
   fast->draw_header_word = ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
   fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
   fast->root_bypass_ok = true;
   fast->valid = true;
   f.cs.g17p_primitive_bound = 16;
   f.cs.m5_ppp_emitted_valid = true;
   cmd->current_cs.gfx = &f.cs;

   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);

   /* Pure dynamic-buffer updates patch fast->ioto_bytes inline with zero main
    * upload and update cached->loader_ranges[].address. */
   const uint32_t main_start = cmd->uploader.main.offset;
   for (unsigned i = 0; i < 4; ++i) {
      desc->root.dynamic_buffers[0].base_addr =
         UINT64_C(0x40000000) + (uint64_t)(i + 1) * 256u;
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      const uint32_t calls_before = f.cs.stats.calls;
      hk_CmdDraw(cb, 6, 1, 0, 0);
      CHECK(f.cs.stats.calls == calls_before + 1);
      CHECK(fast->valid && fast->last_vs_program != 0);
      CHECK(gfx->g17p_ioto[0]
               .loader_ranges[fast->dynbuf_ranges[0].range]
               .address ==
            UINT64_C(0x40000000) + (uint64_t)(i + 1) * 256u + 16u);
   }
   CHECK(cmd->uploader.main.offset == main_start);

   /* Follow-up push-only draw must see the latest dynamic buffer address baked
    * into fast->ioto_bytes and match hk_agx3_try_push_only_vs_program(). */
   const uint32_t push_vals[5] = {1u, 2u, 3u, 4u, 5u};
   memcpy(desc->root.push, push_vals, sizeof(push_vals));
   hk_root_mark_push_dirty_range(desc, 0, sizeof(push_vals));
   {
      const uint32_t saved_main = cmd->uploader.main.offset;
      const uint32_t saved_ioto = cmd->ioto.cursor;
      struct hk_graphics_ioto_cache_entry saved_cached = gfx->g17p_ioto[0];
      const uint64_t p_ref =
         hk_agx3_try_push_only_vs_program(cmd, vs, &f.linked_vs);
      CHECK(p_ref != 0);
      uint8_t ref_bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
      memcpy(ref_bytes, f.ioto_map + (p_ref - f.arena_va.addr),
             fast->ioto_length);

      cmd->uploader.main.offset = saved_main;
      cmd->ioto.cursor = saved_ioto;
      gfx->g17p_ioto[0] = saved_cached;
      hk_gfx_invalidate_ioto_prog_cache_stage(gfx, 0);

      hk_CmdDraw(cb, 6, 1, 0, 0);
      CHECK(fast->valid && fast->last_vs_program == p_ref);
      CHECK(memcmp(f.ioto_map + (p_ref - f.arena_va.addr), ref_bytes,
                   fast->ioto_length) == 0);
   }

   /* Verify 2-slot fail-mask retention in hk_agx3_fast_direct_draw_begin():
    * a succeeding draw with mask M1 (dynbuf) must NOT clear unrelated fail
    * slots, and when M1 matches slot 2 it clears ONLY slot 2. */
   fast->desc_rebind_ready = true;
   fast->bypass_fail_mask = HK_ROOT_DIRTY_VB_BASE;
   fast->bypass_fail_streak = 2;
   fast->bypass_fail_mask2 = HK_ROOT_DIRTY_PUSH;
   fast->bypass_fail_streak2 = 2;

   desc->root_change.dirty_mask = 0;
   desc->root_change.bypass_launched = false;
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x40000100);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(fast->valid);
   CHECK(fast->bypass_fail_streak == 2 &&
         fast->bypass_fail_mask == HK_ROOT_DIRTY_VB_BASE);
   CHECK(fast->bypass_fail_streak2 == 2 &&
         fast->bypass_fail_mask2 == HK_ROOT_DIRTY_PUSH);

   /* If slot 2's mask itself succeeds, ONLY slot 2 clears while slot 1 stays. */
   fast->bypass_fail_mask2 = HK_ROOT_DIRTY_DYNBUF;
   fast->bypass_fail_streak2 = 1;
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x40000200);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(fast->valid);
   CHECK(fast->bypass_fail_streak == 2 &&
         fast->bypass_fail_mask == HK_ROOT_DIRTY_VB_BASE);
   CHECK(fast->bypass_fail_streak2 == 0 && fast->bypass_fail_mask2 == 0);

   /* Verify synthetic arena exhaustion declines cleanly without setting a
    * command-buffer error when hk_ioto_arena_try_grow() cannot grow. */
   cmd->ioto.cursor = cmd->ioto.capacity;
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x40000300);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   CHECK(!hk_ioto_arena_try_grow(cmd, fast->ioto_length));
   CHECK(!vk_command_buffer_has_error(&cmd->vk));

   fixture_fini(&f);
   printf("PASS test_bypass_dynbuf_sync_and_2slot_fail_mask\n");
}

static void
test_fs_bypass_ioto_template_and_fresh_ppp(void)
{
   struct test_fixture f;
   fixture_init(&f, false);

   /* Configure FS reading BOTH a dynamic UBO (dynamic_buffers[0]) AND push
    * constants (dwords 4..6) plus static set 1 (from fixture_init), and VS
    * reading push dwords 0..4. */
   struct hk_shader *fs = &f.fs_api->variants[0];
   const unsigned fs_push_B = hk_root_descriptor_offset(push) + 16;
   fs->info.agx3_root_reads = HK_ROOT_READS_PUSH | HK_ROOT_READS_DYNAMIC_BUFFERS;
   fs->info.agx3_dynbuf_reads = BITFIELD64_BIT(0);
   fs->info.agx3_push_read_dwords = BITFIELD64_RANGE(4, 3);
   fs->root_descriptor_size =
      hk_root_descriptor_offset(push) + HK_MAX_PUSH_SIZE;
   fs->b.info.agx3_root_uniform_usage_valid = true;
   fs->b.info.agx3_uniform_dma_count = 2;
   fs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = fs->info.agx3_root_uniform,
      .offset_B = fs_push_B,
      .dest = 40,
      .halfs = 6,
   };
   fs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = fs->info.agx3_root_uniform,
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
      .offset_B = 16,
      .dest = 56,
      .halfs = 8,
   };

   struct hk_shader *vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   vs->info.agx3_root_reads = HK_ROOT_READS_PUSH;
   vs->info.agx3_push_read_dwords = BITFIELD64_RANGE(0, 5);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x40000000),
      .size = 65536,
   };
   const uint32_t initial[7] = {10, 11, 12, 13, 14, 15, 16};
   push_dwords(&f, 0, 7, initial);
   bind_initial_and_arm(&f, false);

   /* FS template preparation is strictly lazy until the first fs_reads_dirty
    * bypass draw. */
   CHECK(fast->valid && fast->desc_rebind_ready);
   CHECK(fast->fs_template_pending && !fast->fs_template_ready);

   const uint64_t root0 = gfx->root;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;

   /* 1. FS dynamic-buffer update lazily prepares the FS template, emits a
    * fresh FS program matching hk_agx3_try_root_bypass_fs_program() bit-for-bit,
    * and skips ppp_record_cache insertion for the unique fresh program. */
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x40000200);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   cmd->ppp_record_cache_valid_mask[0] = 0;
   cmd->ppp_record_cache_valid_mask[1] = 0;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!fast->fs_template_pending && fast->fs_template_ready);
   CHECK(fast->fs_dynbuf_range_count == 1 && fast->fs_push_range_count == 1);
   CHECK(gfx->root == root0 &&
         cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(cmd->ppp_record_cache_valid_mask[0] == 0 &&
         cmd->ppp_record_cache_valid_mask[1] == 0);
   const uint64_t fs_prog1 = f.cs.g17p_bind_tail.fs_program;
   CHECK(fs_prog1 == gfx->g17p_ioto[1].loader_program);
   {
      uint8_t fast_bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
      memcpy(fast_bytes, f.ioto_map + (fs_prog1 - f.arena_va.addr),
             fast->fs_ioto_length);
      struct hk_graphics_ioto_cache_entry saved_fs = gfx->g17p_ioto[1];
      const uint32_t saved_ioto = cmd->ioto.cursor;
      gfx->g17p_ioto[1].loader_program = 0;
      const uint64_t ref_prog =
         hk_agx3_try_root_bypass_fs_program(cmd, fs, &f.linked_fs, vs);
      CHECK(ref_prog != 0);
      CHECK(memcmp(fast_bytes, f.ioto_map + (ref_prog - f.arena_va.addr),
                   fast->fs_ioto_length) == 0);
      gfx->g17p_ioto[1] = saved_fs;
      cmd->ioto.cursor = saved_ioto;
   }

   /* 2. Subsequent FS push-constant update must preserve the updated dynbuf
    * address inside fast->fs_ioto_bytes (fs_sync_template) and upload the
    * push slice with bit-for-bit parity against the fallback path. */
   push_dwords(&f, 5, 1, (const uint32_t[]){99});
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   const uint64_t fs_prog2 = f.cs.g17p_bind_tail.fs_program;
   CHECK(fs_prog2 != fs_prog1);
   CHECK(gfx->g17p_ioto[1].loader_ranges[fast->fs_dynbuf_ranges[0].range].address ==
         UINT64_C(0x40000200) + 16u);
   CHECK(fs_push_4(&f, false)[1] == 99);
   {
      uint8_t fast_bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
      memcpy(fast_bytes, f.ioto_map + (fs_prog2 - f.arena_va.addr),
             fast->fs_ioto_length);
      struct hk_graphics_ioto_cache_entry saved_fs = gfx->g17p_ioto[1];
      const uint32_t saved_ioto = cmd->ioto.cursor;
      gfx->g17p_ioto[1].loader_program = 0;
      const uint64_t ref_prog =
         hk_agx3_try_root_bypass_fs_program(cmd, fs, &f.linked_fs, vs);
      CHECK(ref_prog != 0);
      CHECK(memcmp(fast_bytes, f.ioto_map + (ref_prog - f.arena_va.addr),
                   fast->fs_ioto_length) == 0);
      gfx->g17p_ioto[1] = saved_fs;
      cmd->ioto.cursor = saved_ioto;
   }

   /* 3. VS-only push update leaves FS push bytes and dynbuf unchanged: zero
    * new FS Ioto program and zero FS PPP record emitted. */
   push_dwords(&f, 0, 1, (const uint32_t[]){77});
   uint8_t *before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog2);

   /* 4. Descriptor set rebind marks fast->fs_template_stale, and the next FS
    * dynbuf bypass draw syncs the template with set1_b cleanly. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(fast->fs_template_stale);

   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x40000400);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!fast->fs_template_stale && fast->fs_template_ready);
   const uint64_t fs_prog3 = f.cs.g17p_bind_tail.fs_program;
   {
      uint8_t fast_bytes[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
      memcpy(fast_bytes, f.ioto_map + (fs_prog3 - f.arena_va.addr),
             fast->fs_ioto_length);
      struct hk_graphics_ioto_cache_entry saved_fs = gfx->g17p_ioto[1];
      const uint32_t saved_ioto = cmd->ioto.cursor;
      gfx->g17p_ioto[1].loader_program = 0;
      const uint64_t ref_prog =
         hk_agx3_try_root_bypass_fs_program(cmd, fs, &f.linked_fs, vs);
      CHECK(ref_prog != 0);
      CHECK(memcmp(fast_bytes, f.ioto_map + (ref_prog - f.arena_va.addr),
                   fast->fs_ioto_length) == 0);
      gfx->g17p_ioto[1] = saved_fs;
      cmd->ioto.cursor = saved_ioto;
   }

   fixture_fini(&f);
   printf("PASS test_fs_bypass_ioto_template_and_fresh_ppp\n");
}

static void
test_can_retain_desc_root_fastpath(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   VkDescriptorSet s0a = hk_descriptor_set_to_handle(f.set0_a);
   VkDescriptorSet s1a = hk_descriptor_set_to_handle(f.set1_a);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 0,
                            NULL);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a, 0,
                            NULL);

   hk_root_mark_clean(desc);
   gfx->shaders_dirty = 0;
   fast->valid = true;
   fast->can_retain_desc_root = true;
   fast->fs_api = f.fs_api;
   fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;

   /* 1. Positive: rebinding the same set with armed fast->can_retain_desc_root
    *    retains the root (no-op) even when set 1's update_seq was bumped. */
   f.set1_a->update_seq++;
   uint64_t prev_gen = desc->non_dynbuf_generation;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 0,
                            NULL);
   CHECK(!(desc->root_change.dirty_mask & HK_ROOT_DIRTY_OTHER));
   CHECK(desc->non_dynbuf_generation == prev_gen);

   /* 2. Negative: VS any_variant_combined_sampler flipping true bypasses the
    *    fast shortcut and marks HK_ROOT_DIRTY_OTHER when set 1 was modified. */
   p_atomic_set(&f.vs_api->any_variant_combined_sampler, true);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 0,
                            NULL);
   CHECK((desc->root_change.dirty_mask & HK_ROOT_DIRTY_OTHER) != 0);
   CHECK(desc->non_dynbuf_generation == prev_gen + 1);
   p_atomic_set(&f.vs_api->any_variant_combined_sampler, false);

   /* 3. Negative: FS any_variant_combined_sampler flipping true also bypasses
    *    the fast shortcut and marks HK_ROOT_DIRTY_OTHER on a modified set. */
   hk_root_mark_clean(desc);
   prev_gen = desc->non_dynbuf_generation;
   p_atomic_set(&f.fs_api->any_variant_combined_sampler, true);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 0,
                            NULL);
   CHECK((desc->root_change.dirty_mask & HK_ROOT_DIRTY_OTHER) != 0);
   CHECK(desc->non_dynbuf_generation == prev_gen + 1);
   p_atomic_set(&f.fs_api->any_variant_combined_sampler, false);

   /* 4. Negative: dyn_generation mismatch or shaders_dirty falls back to full
    *    check (and sees hw_fs combined_sampler_valid). */
   hk_root_mark_clean(desc);
   prev_gen = desc->non_dynbuf_generation;
   f.fs_api->variants[0].info.agx3_combined_sampler_valid = true;
   cmd->vk.dynamic_graphics_state.generation++;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 0,
                            NULL);
   CHECK((desc->root_change.dirty_mask & HK_ROOT_DIRTY_OTHER) != 0);
   CHECK(desc->non_dynbuf_generation == prev_gen + 1);

   hk_root_mark_clean(desc);
   prev_gen = desc->non_dynbuf_generation;
   fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
   gfx->shaders_dirty = BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 0,
                            NULL);
   CHECK((desc->root_change.dirty_mask & HK_ROOT_DIRTY_OTHER) != 0);
   CHECK(desc->non_dynbuf_generation == prev_gen + 1);
   (void)desc;

   fixture_fini(&f);
   printf("PASS test_can_retain_desc_root_fastpath\n");
}

static void
test_fast_single_set_dynbuf_bind(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   /* Give set 0 a single dynamic UBO so single-set dynamic-offset rebinds
    * hit hk_bind_gfx_dynbuf_only_fast(). */
   f.dsl0.vk.dynamic_descriptor_count = 1;
   f.pl.dynamic_descriptor_offset[0] = 0;
   f.pl.dynamic_descriptor_offset[1] = 1;
   f.set0_a->dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x71000000),
      .size = 256,
   };

   VkDescriptorSet s0a = hk_descriptor_set_to_handle(f.set0_a);
   VkDescriptorSet s1a = hk_descriptor_set_to_handle(f.set1_a);
   uint32_t dyn_off = 0;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 1,
                            &dyn_off);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1a, 0,
                            NULL);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x71000000));
   CHECK((desc->dynbuf_valid_mask & BITFIELD_BIT(0)) != 0);
   CHECK(desc->dynamic_buffer_end == 1);

   hk_root_mark_clean(desc);
   gfx->shaders_dirty = 0;
   fast->valid = true;
   fast->can_retain_desc_root = true;
   fast->fs_api = f.fs_api;
   fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
   cmd->current_cs.gfx = &f.cs;

   /* 1. Positive: steady-state single-set dynamic-offset change hits fast path,
    *    updates base_addr and dynbuf dirty mask without bumping
    *    non_dynbuf_generation. */
   const uint64_t binds0 = cmd->state.upload_stats.descriptor_binds;
   const uint64_t noops0 = cmd->state.upload_stats.descriptor_noops;
   const uint64_t gen0 = desc->generation;
   const uint64_t np_gen0 = desc->non_push_generation;
   const uint64_t nd_gen0 = desc->non_dynbuf_generation;
   dyn_off = 256;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 1,
                            &dyn_off);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x71000100));
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_DYNBUF);
   CHECK(desc->root_change.dynbuf_dirty_mask == BITFIELD64_BIT(0));
   CHECK(desc->generation == gen0 + 1);
   CHECK(desc->non_push_generation == np_gen0 + 1);
   CHECK(desc->non_dynbuf_generation == nd_gen0);
   CHECK(cmd->state.upload_stats.descriptor_binds == binds0 + 1);
   CHECK(cmd->state.upload_stats.descriptor_noops == noops0);

   /* 2. Positive no-op: identical dynamic offset counts descriptor_noops and
    *    leaves generations and dirty mask untouched. */
   hk_root_mark_clean(desc);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 1,
                            &dyn_off);
   CHECK(desc->root_change.dirty_mask == 0);
   CHECK(desc->generation == gen0 + 1);
   CHECK(desc->non_push_generation == np_gen0 + 1);
   CHECK(cmd->state.upload_stats.descriptor_binds == binds0 + 2);
   CHECK(cmd->state.upload_stats.descriptor_noops == noops0 + 1);

   /* 3. Negative: set update_seq change falls back to slow path, refreshes
    *    set_update_seq, and advances non_dynbuf_generation. */
   f.set0_a->update_seq++;
   dyn_off = 512;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 1,
                            &dyn_off);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x71000200));
   CHECK(desc->set_update_seq[0] == f.set0_a->update_seq);
   CHECK(desc->non_dynbuf_generation == nd_gen0 + 1);

   /* 4. Negative: set->has_alias_fd falls back to slow path and notes alias_fd. */
   hk_root_mark_clean(desc);
   __atomic_store_n(&f.set0_a->has_alias_fd, true, __ATOMIC_RELAXED);
   cmd->state.touches_alias_fd = false;
   dyn_off = 768;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 1,
                            &dyn_off);
   CHECK(cmd->state.touches_alias_fd);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x71000300));
   __atomic_store_n(&f.set0_a->has_alias_fd, false, __ATOMIC_RELAXED);

   /* 5. Negative: m5_ordered_needs_att_split without layout_proof falls back
    *    to slow path and runs hk_m5_pass_merge_note_sets_bind(). */
   f.cs.m5_ordered_needs_att_split = true;
   f.cs.m5_layout_proof = false;
   f.cs.m5_ordered_att_bloom = UINT64_MAX;
   cmd->state.m5_ordered_split = false;
   dyn_off = 1024;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 1,
                            &dyn_off);
   CHECK(cmd->state.m5_ordered_split);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x71000400));
   f.cs.m5_ordered_needs_att_split = false;

   /* 6. Negative: any_variant_combined_sampler flipping true falls back to
    *    slow path (marks HK_ROOT_DIRTY_OTHER and advances non_dynbuf_gen). */
   hk_root_mark_clean(desc);
   f.set1_a->update_seq++;
   const uint64_t nd_before = desc->non_dynbuf_generation;
   p_atomic_set(&f.vs_api->any_variant_combined_sampler, true);
   dyn_off = 1280;
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0a, 1,
                            &dyn_off);
   CHECK((desc->root_change.dirty_mask & HK_ROOT_DIRTY_OTHER) != 0);
   CHECK(desc->non_dynbuf_generation == nd_before + 1);
   p_atomic_set(&f.vs_api->any_variant_combined_sampler, false);

   /* 7. Positive: dyn_count == 2 fast path (DX11 VS+FS dynamic UBO pattern):
    *    slot-0-only change, both-slots change, no-op, zero-size slot ignores
    *    offset, and fs_api->any_variant_combined_sampler negative fallback. */
   {
      struct test_fixture f2;
      fixture_init(&f2, false);
      struct hk_cmd_buffer *cmd2 = &f2.cmd;
      struct hk_graphics_state *gfx2 = &cmd2->state.gfx;
      struct hk_descriptor_state *desc2 = &gfx2->descriptors;
      struct hk_agx3_direct_draw_fast *fast2 = &gfx2->direct_draw_fast;

      f2.dsl0.vk.dynamic_descriptor_count = 2;
      f2.pl.dynamic_descriptor_offset[0] = 0;
      f2.pl.dynamic_descriptor_offset[1] = 2;
      f2.set0_a->dynamic_buffers[0] = (struct hk_buffer_address){
         .base_addr = UINT64_C(0x72000000),
         .size = 256,
      };
      f2.set0_a->dynamic_buffers[1] = (struct hk_buffer_address){
         .base_addr = UINT64_C(0x73000000),
         .size = 512,
      };
      VkDescriptorSet s0 = hk_descriptor_set_to_handle(f2.set0_a);
      VkDescriptorSet s1 = hk_descriptor_set_to_handle(f2.set1_a);
      uint32_t offs[2] = {0, 64};
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd2),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f2.pl), 0, 1, &s0,
                               2, offs);
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd2),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f2.pl), 1, 1, &s1,
                               0, NULL);
      CHECK(desc2->dynamic_buffer_end == 2);
      CHECK(desc2->root.dynamic_buffers[0].base_addr == UINT64_C(0x72000000));
      CHECK(desc2->root.dynamic_buffers[1].base_addr == UINT64_C(0x73000040));

      hk_root_mark_clean(desc2);
      gfx2->shaders_dirty = 0;
      fast2->valid = true;
      fast2->can_retain_desc_root = true;
      fast2->fs_api = f2.fs_api;
      fast2->dyn_generation = cmd2->vk.dynamic_graphics_state.generation;
      cmd2->current_cs.gfx = &f2.cs;

      /* Slot 0 changes, slot 1 unchanged -> only BIT(0) dirty. */
      const uint64_t nd0 = desc2->non_dynbuf_generation;
      offs[0] = 128;
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd2),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f2.pl), 0, 1, &s0,
                               2, offs);
      CHECK(desc2->root.dynamic_buffers[0].base_addr == UINT64_C(0x72000080));
      CHECK(desc2->root.dynamic_buffers[1].base_addr == UINT64_C(0x73000040));
      CHECK(desc2->root_change.dynbuf_dirty_mask == BITFIELD64_BIT(0));
      CHECK(desc2->non_dynbuf_generation == nd0);

      /* Both slots change -> BIT(0) | BIT(1) dirty. */
      hk_root_mark_clean(desc2);
      offs[0] = 256;
      offs[1] = 192;
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd2),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f2.pl), 0, 1, &s0,
                               2, offs);
      CHECK(desc2->root.dynamic_buffers[0].base_addr == UINT64_C(0x72000100));
      CHECK(desc2->root.dynamic_buffers[1].base_addr == UINT64_C(0x730000c0));
      CHECK(desc2->root_change.dynbuf_dirty_mask ==
            (BITFIELD64_BIT(0) | BITFIELD64_BIT(1)));
      CHECK(desc2->non_dynbuf_generation == nd0);

      /* Zero-size slot 1 must ignore dynamic_offsets[1]. */
      hk_root_mark_clean(desc2);
      f2.set0_a->dynamic_buffers[1].size = 0;
      offs[1] = 320;
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd2),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f2.pl), 0, 1, &s0,
                               2, offs);
      CHECK(desc2->root.dynamic_buffers[1].base_addr == UINT64_C(0x73000000));
      CHECK(desc2->root_change.dynbuf_dirty_mask == BITFIELD64_BIT(1));
      f2.set0_a->dynamic_buffers[1].size = 512;

      /* Negative: fs_api->any_variant_combined_sampler triggers slow path. */
      hk_root_mark_clean(desc2);
      f2.set1_a->update_seq++;
      p_atomic_set(&f2.fs_api->any_variant_combined_sampler, true);
      offs[0] = 384;
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd2),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f2.pl), 0, 1, &s0,
                               2, offs);
      CHECK((desc2->root_change.dirty_mask & HK_ROOT_DIRTY_OTHER) != 0);
      CHECK(desc2->non_dynbuf_generation == nd0 + 1);
      p_atomic_set(&f2.fs_api->any_variant_combined_sampler, false);

      fixture_fini(&f2);
   }

   fixture_fini(&f);
   printf("PASS test_fast_single_set_dynbuf_bind\n");
}

static void
test_agx3d_fs_bypass_layout_and_fs_dirty_mask(void)
{
   struct test_fixture f;
   fixture_init(&f, false);

   /* Switch to AGX3D (G18G) with g17p_rt0_layout_supported = false, matching
    * hk_begin_rendering() which only populates g17p_rt0_layout_supported under
    * agx_chip_agx3bc_path(). Verify FS launch matching, FS bypass template
    * preparation, and per-FS dirty-mask clearing across subsequent VS-only
    * dynamic-buffer draws. */
   f.pdev.dev.chip = AGX_CHIP_G18G;
   f.dev.dev.chip = AGX_CHIP_G18G;
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   gfx->render.g17p_rt0_layout_supported = false;
   cmd->uploader.vdm.vdm_alias = 0;
   cmd->uploader.main.base = UINT64_C(0x1000500000);
   struct agx_ppp_hal300_graphics_fields init_ppp = {
      .fragment_program = UINT64_C(0x1000010000),
      .cull_mode = VK_CULL_MODE_NONE,
      .front_face_ccw = true,
      .uvs_words = 4,
   };
   CHECK(agx_ppp_hal300_graphics_core_pack(AGX_CHIP_G18G, &init_ppp,
                                           &f.cs.m5_ppp_emitted_state));
   f.cs.m5_ppp_emitted = init_ppp;
   f.cs.m5_ppp_emitted_valid = true;

   struct hk_shader *vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   vs->info.agx3_root_reads = HK_ROOT_PROVEN_NO_UVS_INDEX;
   vs->info.agx3_dynbuf_reads = BITFIELD64_BIT(0);
   vs->b.info.agx3_root_uniform_usage_valid = true;
   vs->b.info.agx3_main_uses_root_uniform = false;
   vs->b.info.agx3_uniform_dma_count = 1;
   vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = vs->info.agx3_root_uniform,
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
      .offset_B = 0,
      .dest = 40,
      .halfs = 16,
   };

   struct hk_shader *fs = &f.fs_api->variants[0];
   fs->info.agx3_root_reads = HK_ROOT_PROVEN_NO_UVS_INDEX;
   fs->info.agx3_dynbuf_reads = BITFIELD64_BIT(1);
   fs->info.agx3_push_read_dwords = 0;
   fs->root_descriptor_size =
      hk_root_descriptor_offset(push) + HK_MAX_PUSH_SIZE;
   fs->b.info.agx3_root_uniform_usage_valid = true;
   fs->b.info.agx3_main_uses_root_uniform = false;
   fs->b.info.agx3_uniform_dma_count = 1;
   fs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = fs->info.agx3_root_uniform,
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers) +
                      sizeof(struct hk_buffer_address),
      .offset_B = 0,
      .dest = 40,
      .halfs = 16,
   };

   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x40000000),
      .size = 65536,
   };
   desc->root.dynamic_buffers[1] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x41000000),
      .size = 65536,
   };
   desc->dynamic_buffer_end = 2;

   bind_initial_and_arm(&f, false);
   CHECK(fast->valid && fast->desc_rebind_ready);
   CHECK(fast->fs_template_pending && !fast->fs_template_ready);
   CHECK(desc->root_change.fs_dynbuf_dirty_mask == 0);

   const uint64_t root0 = gfx->root;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;
   f.cs.m5_ppp_emitted.fragment_program = f.cs.g17p_bind_tail.fs_program;
   const uint64_t fs_prog0 = f.cs.m5_ppp_emitted.fragment_program;

   /* 1. Mutating both VS slot 0 and FS slot 1 must hit AGX3D FS bypass
    *    (fs_template_ready == true, 0 root uploads), update FS program,
    *    retain BIT(1) in dynbuf_dirty_mask (gfx->root is still stale), and
    *    clear fs_dynbuf_dirty_mask so subsequent VS-only draws stay on leaf. */
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x40000100);
   desc->root.dynamic_buffers[1].base_addr = UINT64_C(0x41000100);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0) | BITFIELD64_BIT(1));
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!fast->fs_template_pending && fast->fs_template_ready);
   CHECK(gfx->root == root0 &&
         cmd->state.upload_stats.root_uploads == root_uploads0);
   const uint64_t fs_prog1 = f.cs.m5_ppp_emitted.fragment_program;
   CHECK(fs_prog1 != fs_prog0);
   CHECK((desc->root_change.dynbuf_dirty_mask &
          (BITFIELD64_BIT(0) | BITFIELD64_BIT(1))) ==
         (BITFIELD64_BIT(0) | BITFIELD64_BIT(1)));
   CHECK(desc->root_change.fs_dynbuf_dirty_mask == 0);

   /* 2. Subsequent VS-only slot 0 update sets only BIT(0) in
    *    fs_dynbuf_dirty_mask: FS ignores it while gfx->root still remembers
    *    BIT(1). */
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x40000200);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   CHECK(desc->root_change.fs_dynbuf_dirty_mask == BITFIELD64_BIT(0));
   CHECK(hk_root_fs_reads_ignore_dirty(fast->fs_root_reads,
                                       fast->fs_dynbuf_reads,
                                       fast->fs_push_read_dwords, desc));
   CHECK(!hk_root_reads_ignore_dirty(fast->fs_root_reads, fast->fs_dynbuf_reads,
                                     fast->fs_push_read_dwords, desc));
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.m5_ppp_emitted.fragment_program == fs_prog1);
   CHECK(gfx->root == root0 &&
         cmd->state.upload_stats.root_uploads == root_uploads0);

   /* 3. Moving FS slot 1 again sets BIT(1) in fs_dynbuf_dirty_mask and
    *    publishes a fresh FS program from the cached template with 0 root
    *    uploads. */
   desc->root.dynamic_buffers[1].base_addr = UINT64_C(0x41000200);
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(1));
   CHECK(!hk_root_fs_reads_ignore_dirty(fast->fs_root_reads,
                                        fast->fs_dynbuf_reads,
                                        fast->fs_push_read_dwords, desc));
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.m5_ppp_emitted.fragment_program != fs_prog1);
   CHECK(desc->root_change.fs_dynbuf_dirty_mask == 0);
   CHECK(gfx->root == root0 &&
         cmd->state.upload_stats.root_uploads == root_uploads0);

   fixture_fini(&f);
   printf("PASS test_agx3d_fs_bypass_layout_and_fs_dirty_mask\n");
}

static bool test_defer_cmd_should_defer;
static unsigned test_defer_cmd_calls;

static bool
test_defer_cmd_cb(struct vk_command_buffer *cmd_buffer, enum vk_cmd_type type)
{
   (void)cmd_buffer;
   (void)type;
   test_defer_cmd_calls++;
   return test_defer_cmd_should_defer;
}

static void
test_bind_descriptor_sets2_fast_and_primary_dispatch(void)
{
   struct test_fixture f;
   fixture_init(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   f.dev.cmd_dispatch.CmdBindDescriptorSets = hk_CmdBindDescriptorSets;
   f.dev.cmd_dispatch.CmdBindDescriptorSets2 = hk_CmdBindDescriptorSets2KHR;
   f.dev.vk.command_dispatch_table = &f.dev.cmd_dispatch;
   f.pl.ref_cnt = 1;

   f.dsl0.vk.dynamic_descriptor_count = 2;
   f.pl.dynamic_descriptor_offset[0] = 0;
   f.pl.dynamic_descriptor_offset[1] = 2;
   f.set0_a->dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x72000000),
      .size = 512,
   };
   f.set0_a->dynamic_buffers[1] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x73000000),
      .size = 512,
   };

   VkDescriptorSet s0 = hk_descriptor_set_to_handle(f.set0_a);
   uint32_t offs[2] = {0, 64};
   VkBindDescriptorSetsInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .firstSet = 0,
      .descriptorSetCount = 1,
      .pDescriptorSets = &s0,
      .dynamicOffsetCount = 2,
      .pDynamicOffsets = offs,
   };

   /* Initial bind establishes steady state. */
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->vk.defer_cmd = NULL;
   hk_primary_CmdBindDescriptorSets2KHR(hk_cmd_buffer_to_handle(cmd), &info);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x72000000));
   CHECK(desc->root.dynamic_buffers[1].base_addr == UINT64_C(0x73000040));

   hk_root_mark_clean(desc);
   gfx->shaders_dirty = 0;
   fast->valid = true;
   fast->can_retain_desc_root = true;
   fast->fs_api = f.fs_api;
   fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
   cmd->current_cs.gfx = &f.cs;

   /* 1. Primary hk_primary_CmdBindDescriptorSets2KHR steady-state fast path. */
   const uint64_t nd0 = desc->non_dynbuf_generation;
   offs[0] = 128;
   hk_primary_CmdBindDescriptorSets2KHR(hk_cmd_buffer_to_handle(cmd), &info);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x72000080));
   CHECK(desc->root.dynamic_buffers[1].base_addr == UINT64_C(0x73000040));
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_DYNBUF);
   CHECK(desc->root_change.dynbuf_dirty_mask == BITFIELD64_BIT(0));
   CHECK(desc->non_dynbuf_generation == nd0);

   /* 2. Slow fallback when stageFlags includes COMPUTE_BIT: also updates
    *    compute descriptor state. */
   offs[0] = 192;
   info.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT;
   hk_primary_CmdBindDescriptorSets2KHR(hk_cmd_buffer_to_handle(cmd), &info);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x720000c0));
   CHECK(cmd->state.cs.descriptors.root.dynamic_buffers[0].base_addr ==
         UINT64_C(0x720000c0));
   info.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;

   /* 3. Primary CB with defer_cmd returning false runs via dev->cmd_dispatch
    *    without recursion. */
   hk_root_mark_clean(desc);
   test_defer_cmd_calls = 0;
   test_defer_cmd_should_defer = false;
   cmd->vk.defer_cmd = test_defer_cmd_cb;
   offs[0] = 256;
   hk_primary_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    vk_pipeline_layout_to_handle(&f.pl), 0, 1,
                                    &s0, 2, offs);
   CHECK(test_defer_cmd_calls == 1);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x72000100));

   /* 4. Primary CB with defer_cmd returning true enqueues into cmd_queue
    *    instead of mutating live state. */
   vk_cmd_queue_init(&cmd->vk.cmd_queue);
   test_defer_cmd_calls = 0;
   test_defer_cmd_should_defer = true;
   offs[0] = 320;
   hk_primary_CmdBindDescriptorSets2KHR(hk_cmd_buffer_to_handle(cmd), &info);
   CHECK(test_defer_cmd_calls == 1);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x72000100));
   CHECK(!list_is_empty(&cmd->vk.cmd_queue.cmds));

   /* 5. Secondary CB enqueues into cmd_queue without calling defer_cmd or
    *    mutating live state. */
   vk_cmd_queue_reset(&cmd->vk.cmd_queue);
   cmd->vk.defer_cmd = NULL;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   offs[0] = 384;
   hk_primary_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    vk_pipeline_layout_to_handle(&f.pl), 0, 1,
                                    &s0, 2, offs);
   CHECK(desc->root.dynamic_buffers[0].base_addr == UINT64_C(0x72000100));
   CHECK(!list_is_empty(&cmd->vk.cmd_queue.cmds));

   vk_cmd_queue_finish(&cmd->vk.cmd_queue);
   memset(&cmd->vk.cmd_queue, 0, sizeof(cmd->vk.cmd_queue));
   fixture_fini(&f);
   printf("PASS test_bind_descriptor_sets2_fast_and_primary_dispatch\n");
}

static void
test_preamble_root_dirty_deps_and_per_category_vs_bypass(void)
{
   /* 0. Direct span-to-dirty-bit classification checks. */
   CHECK(hk_root_span_dirty_deps(0, 0) == 0);
   CHECK(hk_root_span_dirty_deps(0, 8) == HK_ROOT_DIRTY_OTHER);
   CHECK(hk_root_span_dirty_deps(hk_root_descriptor_offset(push),
                                 hk_root_descriptor_offset(push) + 20) ==
         HK_ROOT_DIRTY_PUSH);
   CHECK(hk_root_span_dirty_deps(hk_root_descriptor_offset(dynamic_buffers),
                                 hk_root_descriptor_offset(dynamic_buffers) +
                                    16) == HK_ROOT_DIRTY_DYNBUF);
   CHECK(hk_root_span_dirty_deps(
            hk_root_descriptor_offset(dynamic_buffer_sizes),
            hk_root_descriptor_offset(dynamic_buffer_sizes) + 8) ==
         HK_ROOT_DIRTY_DYNBUF);
   CHECK(hk_root_span_dirty_deps(hk_root_descriptor_offset(draw.attrib_base),
                                 hk_root_descriptor_offset(draw.attrib_base) +
                                    8) == HK_ROOT_DIRTY_VB_BASE);
   CHECK(hk_root_span_dirty_deps(hk_root_descriptor_offset(draw.attrib_clamps),
                                 hk_root_descriptor_offset(draw.attrib_clamps) +
                                    4) == HK_ROOT_DIRTY_VB_CLAMP);
   CHECK(hk_root_span_dirty_deps(hk_root_descriptor_offset(draw.blend_constant),
                                 hk_root_descriptor_offset(draw.blend_constant) +
                                    16) == HK_ROOT_DIRTY_BLEND_CONST);
   CHECK(hk_root_span_dirty_deps(hk_root_descriptor_offset(draw.attrib_strides),
                                 hk_root_descriptor_offset(draw.attrib_strides) +
                                    16) == HK_ROOT_DIRTY_OTHER);
   CHECK(hk_root_span_dirty_deps(0, hk_root_descriptor_offset(push) + 16) ==
         (HK_ROOT_DIRTY_OTHER | HK_ROOT_DIRTY_BLEND_CONST |
          HK_ROOT_DIRTY_VB_BASE | HK_ROOT_DIRTY_VB_CLAMP | HK_ROOT_DIRTY_PUSH));

   /* 1. VS preamble reads root_desc_addr for set-0 UBO only (agx3_root_reads ==
    * 0) with DMA push constants + VB; FS also has a preamble reading
    * root_desc_addr without push/VB/dynbuf (agx3_root_uniform_usage_valid ==
    * false, agx3_uses_root == true). Push + VB changes must take narrow VS
    * bypass with zero root upload and zero FS replay/PPP. */
   {
      struct test_fixture f;
      fixture_init(&f, true);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      hw_vs->b.info.has_preamble = true;
      hw_vs->b.info.agx3_root_uniform_usage_valid = true;
      hw_vs->b.info.agx3_preamble_uses_root_uniform = true;
      hw_vs->info.agx3_root_reads = 0;

      /* FS with preamble reading root_desc_addr (no push/VB/dynbuf). */
      fs->info.agx3_uses_root = true;
      fs->info.agx3_root_reads = 0;
      fs->b.info.agx3_root_uniform_usage_valid = false;

      bind_initial_and_arm(&f, false);
      const unsigned vs_slot =
         hk_ioto_launch_find_slot(gfx, 0, &f.linked_vs, NULL);
      const unsigned fs_slot =
         hk_ioto_launch_find_slot(gfx, 1, &f.linked_fs, hw_vs);
      const struct hk_ioto_launch *vs_launch = &gfx->g17p_launch[0][vs_slot];
      const struct hk_ioto_launch *fs_launch = &gfx->g17p_launch[1][fs_slot];

      CHECK(vs_launch->has_general_root && vs_launch->root_bypass_ok);
      CHECK(vs_launch->root_dirty_deps ==
            (HK_ROOT_DIRTY_OTHER | HK_ROOT_DIRTY_PUSH | HK_ROOT_DIRTY_VB_BASE |
             HK_ROOT_DIRTY_VB_CLAMP));
      CHECK(fs_launch->has_general_root);
      CHECK(fs_launch->root_dirty_deps ==
            (HK_ROOT_DIRTY_OTHER | HK_ROOT_DIRTY_BLEND_CONST));
      CHECK(fast->valid && fast->root_bypass_ok && fast->desc_rebind_ready);

      const uint64_t root0 = gfx->root;
      const uint64_t fs_prog0 = f.cs.g17p_bind_tail.fs_program;
      const uint64_t vs_prog0 = fast->last_vs_program;

      const uint32_t pc1[5] = {11, 22, 33, 44, 55};
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                          vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc1), pc1);
      const struct hk_addr_range vb1 = {
         .addr = UINT64_C(0x72000000),
         .range = 8192,
      };
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1);

      uint8_t *vdm_before = f.cs.current;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK((uint8_t *)f.cs.current - vdm_before ==
            AGX_VDM_STATE_UPDATE_LENGTH + 28);
      CHECK(gfx->root == root0);
      CHECK(desc->root_change.bypass_launched);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);
      CHECK(fast->last_vs_program != vs_prog0);
      CHECK(fast->push_bypass_ready && fast->vb_base_bypass_ready &&
            fast->vb_clamp_bypass_ready);
      CHECK(fast->bypass_fail_streak == 0 && fast->bypass_fail_streak2 == 0);

      fixture_fini(&f);
   }

   /* 2. Adversarial contrasting workload (0 -> 1 -> 0):
    * VS preamble reads push dwords 0..4 through root_desc_addr
    * (HK_ROOT_READS_PUSH, push_read_dwords = 0x1f), NOT VB; FS has a preamble
    * reading root_desc_addr (no push/VB/dynbuf).
    * - VB-only change: takes zero-root-upload VB bypass, zero FS replay.
    * - Read push dwords 0..4 change: declines bypass (no stale preamble data),
    *   uploads fresh root, replays VS, does NOT replay FS, and keeps
    *   bypass_fail_streak == 0.
    * - Alternating back to VB-only change: immediately takes zero-root-upload
    *   VB bypass again.
    * - Disjoint push dword 8 change: takes zero-root-upload bypass.
    * - Set-0 rebind (sets_only_other): BOTH general-root VS and FS must upload
    *   fresh root and replay (sets_only_other must NOT be masked when
    *   !root_sets_only). */
   {
      struct test_fixture f;
      fixture_init(&f, true);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      hw_vs->b.info.has_preamble = true;
      hw_vs->b.info.agx3_root_uniform_usage_valid = true;
      hw_vs->b.info.agx3_preamble_uses_root_uniform = true;
      hw_vs->info.agx3_root_reads = HK_ROOT_READS_PUSH;
      hw_vs->info.agx3_push_read_dwords = BITFIELD64_MASK(5);

      fs->info.agx3_uses_root = true;
      fs->info.agx3_root_reads = 0;
      fs->b.info.agx3_root_uniform_usage_valid = false;

      bind_initial_and_arm(&f, false);
      CHECK(fast->valid && fast->root_bypass_ok && fast->desc_rebind_ready);

      const uint64_t root0 = gfx->root;
      const uint64_t fs_prog0 = f.cs.g17p_bind_tail.fs_program;
      uint64_t vs_prog = fast->last_vs_program;

      /* (a) VB-only change -> narrow VB bypass, zero root upload, zero FS PPP. */
      const struct hk_addr_range vb1 = {
         .addr = UINT64_C(0x73000000),
         .range = 4096,
      };
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
      uint8_t *vdm_before = f.cs.current;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK((uint8_t *)f.cs.current - vdm_before ==
            AGX_VDM_STATE_UPDATE_LENGTH + 28);
      CHECK(gfx->root == root0);
      CHECK(desc->root_change.bypass_launched);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);
      CHECK(fast->last_vs_program != vs_prog);
      vs_prog = fast->last_vs_program;

      /* (b) Read push dwords 0..4 change -> must upload root & re-run VS
       * preamble, must NOT replay FS, must NOT pollute bypass_fail_streak. */
      const uint32_t pc_read[5] = {101, 102, 103, 104, 105};
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                          vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc_read),
                          pc_read);
      vdm_before = f.cs.current;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK((uint8_t *)f.cs.current - vdm_before ==
            AGX_VDM_STATE_UPDATE_LENGTH + 28);
      CHECK(gfx->root != root0 && fast->root == gfx->root);
      CHECK(!hk_root_dirty(desc));
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);
      CHECK(fast->last_vs_program != vs_prog);
      CHECK(fast->bypass_fail_streak == 0 && fast->bypass_fail_streak2 == 0);
      const uint64_t root1 = gfx->root;
      vs_prog = fast->last_vs_program;

      /* Verify the uploaded root actually carries the new push constants. */
      CHECK(memcmp((const uint8_t *)gfx->root_cpu +
                      hk_root_descriptor_offset(push),
                   pc_read, sizeof(pc_read)) == 0);

      /* (c) Alternate back to VB-only change -> narrow VB bypass again! */
      const struct hk_addr_range vb2 = {
         .addr = UINT64_C(0x74000000),
         .range = 6144,
      };
      hk_cmd_bind_vertex_buffer(cmd, 0, vb2);
      vdm_before = f.cs.current;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK((uint8_t *)f.cs.current - vdm_before ==
            AGX_VDM_STATE_UPDATE_LENGTH + 28);
      CHECK(gfx->root == root1);
      CHECK(desc->root_change.bypass_launched);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);
      CHECK(fast->last_vs_program != vs_prog);
      vs_prog = fast->last_vs_program;

      /* (d) Disjoint push dword 8 (outside VS read mask 0x1f) -> bypass ok. */
      const uint32_t pc_disjoint = 0xdeadbeefu;
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                          vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_FRAGMENT_BIT, 8 * sizeof(uint32_t),
                          sizeof(pc_disjoint), &pc_disjoint);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == root1);
      CHECK(desc->root_change.bypass_launched);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);

      /* (e) Set-0 rebind (sets_only_other) -> general-root VS and FS must BOTH
       * upload a fresh root and replay FS (no stale sets[] pointer). */
      VkDescriptorSet s0b = hk_descriptor_set_to_handle(f.set0_b);
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 0, 1, &s0b,
                               0, NULL);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root != root1 && fast->root == gfx->root);
      CHECK(!hk_root_dirty(desc));
      CHECK(f.cs.g17p_bind_tail.fs_program != fs_prog0);

      fixture_fini(&f);
   }

   /* 3. Fail-closed checks: HK_ROOT_READS_ADDRESS or g17p_prolog_uses_root /
    * g17p_unrecorded_reads keeps root_dirty_deps == 0xff and
    * root_bypass_ok == false. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      struct test_fixture f;
      fixture_init(&f, true);
      struct hk_graphics_state *gfx = &f.cmd.state.gfx;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      hw_vs->b.info.has_preamble = true;
      hw_vs->b.info.agx3_root_uniform_usage_valid = true;
      hw_vs->b.info.agx3_preamble_uses_root_uniform = true;
      if (mode == 0)
         hw_vs->info.agx3_root_reads = HK_ROOT_READS_ADDRESS;
      else
         f.linked_vs.g17p_unrecorded_reads = true;

      fs->info.agx3_uses_root = true;
      if (mode == 0)
         fs->info.agx3_root_reads = HK_ROOT_READS_ADDRESS;
      else
         f.linked_fs.g17p_prolog_uses_root = true;
      fs->b.info.agx3_root_uniform_usage_valid = false;

      bind_initial_and_arm(&f, false);
      const unsigned vs_slot =
         hk_ioto_launch_find_slot(gfx, 0, &f.linked_vs, NULL);
      const unsigned fs_slot =
         hk_ioto_launch_find_slot(gfx, 1, &f.linked_fs, hw_vs);
      CHECK(gfx->g17p_launch[0][vs_slot].root_dirty_deps == 0xff);
      CHECK(!gfx->g17p_launch[0][vs_slot].root_bypass_ok);
      CHECK(gfx->g17p_launch[1][fs_slot].root_dirty_deps == 0xff);
      CHECK(fast->valid && !fast->root_bypass_ok);

      fixture_fini(&f);
   }

   /* 4. Direct ROOT uniform-DMA spans over dynamic_buffers[] and
    * dynamic_buffer_sizes[] (without OTHER in root_dirty_deps) must still
    * upload root and replay on sets_only_other (hk_root_mark_sets_dirty()),
    * and hk_root_mark_dirty() (other_non_sets_dirty) must replay named-only
    * launches (PUSH-only). */
   for (unsigned test_case = 0; test_case < 3; ++test_case) {
      struct test_fixture f;
      fixture_init(&f, false);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      if (test_case == 0 || test_case == 1) {
         /* Direct ROOT DMA span wholly inside dynamic_buffers[] (case 0) or
          * dynamic_buffer_sizes[] (case 1) on FS (no uses_root_ptr). */
         const uint32_t off_B =
            test_case == 0 ? hk_root_descriptor_offset(dynamic_buffers)
                           : hk_root_descriptor_offset(dynamic_buffer_sizes);
         fs->info.agx3_uses_root = false;
         if (test_case == 0)
            fs->info.agx3_root_reads = HK_ROOT_READS_DYNAMIC_BUFFERS;
         else
            fs->info.agx3_dynbuf_reads = BITFIELD64_BIT(0);
         fs->b.info.agx3_root_uniform_usage_valid = true;
         fs->b.info.agx3_main_uses_root_uniform = false;
         fs->b.info.agx3_uniform_halfs_valid = true;
         fs->b.info.agx3_uniform_halfs[0] = 0;
         fs->b.info.agx3_uniform_dma_count = 1;
         fs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
            .source = AGX3_UNIFORM_DMA_POINTER,
            .pointer = AGX_ABI_FUNI_ROOT,
            .offset_B = off_B,
            .dest = 40,
            .halfs = 4,
         };
      } else {
         /* Case 2: PUSH-only FS launch (root_dirty_deps == HK_ROOT_DIRTY_PUSH)
          * followed by hk_root_mark_dirty() (other_non_sets_dirty == true). */
         fs->info.agx3_uses_root = false;
         fs->info.agx3_root_reads = HK_ROOT_READS_PUSH;
         fs->info.agx3_push_read_dwords = BITFIELD64_BIT(0);
         fs->b.info.agx3_root_uniform_usage_valid = true;
         fs->b.info.agx3_main_uses_root_uniform = false;
         fs->b.info.agx3_uniform_halfs_valid = true;
         fs->b.info.agx3_uniform_halfs[0] = 0;
         fs->b.info.agx3_uniform_dma_count = 1;
         fs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
            .source = AGX3_UNIFORM_DMA_POINTER,
            .pointer = AGX_ABI_FUNI_ROOT,
            .offset_B = hk_root_descriptor_offset(push),
            .dest = 40,
            .halfs = 4,
         };
      }

      bind_initial_and_arm(&f, false);
      const unsigned fs_slot =
         hk_ioto_launch_find_slot(gfx, 1, &f.linked_fs, hw_vs);
      const struct hk_ioto_launch *fs_launch = &gfx->g17p_launch[1][fs_slot];
      if (test_case < 2) {
         CHECK(fs_launch->root_dirty_deps == HK_ROOT_DIRTY_DYNBUF);
         CHECK(!fs_launch->root_sets_only && !fs_launch->reads_dynbuf);
      } else {
         CHECK(fs_launch->root_dirty_deps == HK_ROOT_DIRTY_PUSH);
      }

      const uint64_t root0 = gfx->root;
      const uint64_t fs_prog0 = f.cs.g17p_bind_tail.fs_program;

      if (test_case == 0) {
         desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x88000000);
         desc->root.dynamic_buffers[0].size = 256;
         hk_root_mark_sets_dirty(desc);
         desc->non_dynbuf_generation++;
      } else if (test_case == 1) {
         desc->root.dynamic_buffer_sizes[0] = 512;
         hk_root_mark_sets_dirty(desc);
         desc->non_dynbuf_generation++;
      } else {
         desc->root.push[0] ^= 0x55;
         hk_root_mark_dirty(desc);
         desc->non_dynbuf_generation++;
      }

      uint64_t vs_prog = 0;
      uint64_t fs_prog = 0;
      bool uploaded_root = false;
      CHECK(hk_agx3_fast_desc_rebind_programs(cmd, fast, false, false, false,
                                              fs_prog0, &vs_prog, &fs_prog,
                                              &uploaded_root));
      CHECK(uploaded_root && gfx->root != root0);
      CHECK(fs_prog != fs_prog0);

      fixture_fini(&f);
   }

   /* 5. Adversarial contrasting workload (F3 + F4):
    * General-root preamble VS reading VERTEX_INPUT (not PUSH), alternating
    * VB-only draws and push-only draws.
    * - First VB-only draw must short-circuit to desc_rebind without building
    *   the VS bypass template and without incrementing bypass_fail_streak.
    * - Next push-only draw must take zero-root-upload narrow push bypass with
    *   bypass_fail_streak == 0 and zero FS replay.
    * - lazy_vs_bypass.active must be cleared by a subsequent desc_rebind VS
    *   replay so it does not keep forcing replays on later root uploads. */
   {
      struct test_fixture f;
      fixture_init(&f, true);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      hw_vs->b.info.has_preamble = true;
      hw_vs->b.info.agx3_root_uniform_usage_valid = true;
      hw_vs->b.info.agx3_preamble_uses_root_uniform = true;
      hw_vs->info.agx3_root_reads = HK_ROOT_READS_VERTEX_INPUT;

      fs->info.agx3_uses_root = true;
      fs->info.agx3_root_reads = 0;
      fs->b.info.agx3_root_uniform_usage_valid = false;

      bind_initial_and_arm(&f, false);
      CHECK(fast->valid && fast->root_bypass_ok && fast->vs_template_pending);

      const uint64_t root0 = gfx->root;
      const uint64_t fs_prog0 = f.cs.g17p_bind_tail.fs_program;

      /* (a) VB-only draw: skips bypass straight to desc_rebind, template
       * stays unbuilt, bypass_fail_streak stays 0, FS not replayed. */
      const struct hk_addr_range vb1 = {
         .addr = UINT64_C(0x75000000),
         .range = 4096,
      };
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
      gfx->lazy_vs_bypass.active = true;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root != root0 && fast->root == gfx->root);
      CHECK(fast->vs_template_pending);
      CHECK(fast->bypass_fail_streak == 0 && fast->bypass_fail_streak2 == 0);
      CHECK(!gfx->lazy_vs_bypass.active);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);

      /* (b) Push-only draw right after: takes zero-root-upload narrow push
       * bypass with bypass_fail_streak == 0 and zero FS replay. */
      const uint64_t root1 = gfx->root;
      const uint32_t pc_only[5] = {7, 8, 9, 10, 11};
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                          vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc_only),
                          pc_only);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == root1);
      CHECK(desc->root_change.bypass_launched);
      CHECK(fast->bypass_fail_streak == 0 && fast->bypass_fail_streak2 == 0);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);

      fixture_fini(&f);
   }

   printf("PASS test_preamble_root_dirty_deps_and_per_category_vs_bypass\n");
}


static void
read_combined_sampler_published(const struct hk_cmd_buffer *cmd,
                                uint64_t *tex_va_out, uint64_t *samp_va_out,
                                uint64_t *pair_va_out)
{
   const struct hk_graphics_ioto_cache_entry *cached =
      &cmd->state.gfx.g17p_ioto[1];
   CHECK(cached->loader_range_count >= 1);
   const uint64_t pair_va = cached->loader_ranges[0].address;
   CHECK(pair_va >= cmd->uploader.main.base &&
         pair_va + 2 * sizeof(uint64_t) <=
            cmd->uploader.main.base + cmd->uploader.main.offset);
   uint64_t pair[2];
   memcpy(pair, cmd->uploader.main.map + (pair_va - cmd->uploader.main.base),
          sizeof(pair));
   *tex_va_out = pair[0];
   *samp_va_out = pair[1];
   if (pair_va_out)
      *pair_va_out = pair_va;
}

static void
fill_combined_push_desc(struct hk_push_descriptor_set *push, uint32_t tex_off,
                        uint32_t samp_off, uint64_t vs_ubo_addr,
                        uint8_t tex_tag, uint16_t sampler_idx)
{
   struct hk_buffer_address ba = {
      .base_addr = vs_ubo_addr,
      .size = 64,
   };
   memcpy(push->data, &ba, sizeof(ba));
   const uint32_t tex_len = sizeof(struct hk_sampled_image_descriptor);
   for (uint32_t i = 0; i < tex_len; ++i)
      push->data[tex_off + i] = (uint8_t)(tex_tag ^ (uint8_t)(i * 7u + 3u));
   memcpy(push->data + samp_off, &sampler_idx, sizeof(sampler_idx));
   push->size = tex_off + tex_len;
   push->data_dirty = true;
}

static void
check_published_texture_matches(const struct hk_cmd_buffer *cmd,
                                uint64_t tex_va, const uint8_t *expected,
                                uint32_t expected_B)
{
   CHECK((tex_va & (HK_G17P_TEXTURE_STATE_ALIGN - 1)) == 0);
   CHECK(tex_va >= cmd->uploader.main.base &&
         tex_va + expected_B <=
            cmd->uploader.main.base + cmd->uploader.main.offset);
   const uint8_t *published =
      cmd->uploader.main.map + (tex_va - cmd->uploader.main.base);
   CHECK(memcmp(published, expected, expected_B) == 0);
}

static void
run_combined_sampler_push_case(uint32_t tex_off)
{
   struct test_fixture f;
   fixture_init(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f.fs_api->variants[0];

   const uint32_t tex_len = sizeof(struct hk_sampled_image_descriptor);
   const uint32_t samp_off = tex_off + 40;
   const uint32_t samp_elem_B =
      agx_chip_sampler_heap_element_size(f.dev.dev.chip);

   f.dev.samplers.table.bo = &f.shader_bo;
   f.dev.samplers.table.alloc = 16;

   fs->info.agx3_combined_sampler_valid = true;
   fs->info.set_count = 0;
   fs->info.agx3_uses_root = false;
   fs->info.agx3_combined_sampler.texture_offset_B = tex_off;
   fs->info.agx3_combined_sampler.sampler_index_offset_B = samp_off;
   fs->b.info.agx3_root_uniform_usage_valid = true;
   fs->b.info.agx3_main_uses_root_uniform = false;
   fs->b.info.agx3_uniform_halfs[0] = 0;
   fs->b.info.agx3_uniform_dma_count = 0;

   struct hk_push_descriptor_set *push0 = calloc(1, sizeof(*push0));
   CHECK(push0 != NULL);
   fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x41000000),
                           0x11, 0);
   desc->push[0] = push0;
   desc->push_active = BITFIELD_BIT(0);
   desc->push_dirty = BITFIELD_BIT(0);
   hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);

   const uint64_t vs_prog0 = hk_upload_usc_words(cmd, hw_vs, &f.linked_vs);
   const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &f.linked_fs);
   CHECK(vs_prog0 != 0 && fs_prog0 != 0);
   f.cs.g17p_bind_tail.fs_program = fs_prog0;
   gfx->g17p_bind_tail_memo.fs_fields.stage_program = fs_prog0;
   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = gfx->root;
   gfx->g17p_bind_tail.fragment_program = fs_prog0;
   gfx->g17p_bind_tail.fragment_dma_set_index = -1;

   struct agx_draw draw = {
      .b = agx_3d(3, 1, 1),
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false, false);
   CHECK(fast->valid && fast->desc_rebind_ready &&
         !fast->fs_template_pending && !fast->can_retain_desc_root);
   const unsigned fs_slot =
      hk_ioto_launch_find_slot(gfx, 1, &f.linked_fs, hw_vs);
   CHECK(!hk_ioto_launch_slot_valid(gfx, 1, fs_slot));

   uint64_t tex_va0 = 0, samp_va0 = 0, pair_va0 = 0;
   read_combined_sampler_published(cmd, &tex_va0, &samp_va0, &pair_va0);
   check_published_texture_matches(cmd, tex_va0, push0->data + tex_off,
                                   tex_len);
   CHECK(samp_va0 == f.shader_va.addr + 0 * samp_elem_B);

   /* 1. Steady combined sampler + changing VS push UBO on every draw:
    *    hits fast path, zero full root uploads, zero FS program/PPP churn,
    *    and exact VS UBO address updates. */
   const uint64_t initial_root = gfx->root;
   const uint32_t initial_root_off = cmd->uploader.root.offset;
   for (unsigned i = 1; i <= 8; ++i) {
      const uint64_t ubo_va = UINT64_C(0x41000000) + i * UINT64_C(0x100);
      fill_combined_push_desc(push0, tex_off, samp_off, ubo_va, 0x11, 0);
      desc->push_dirty = BITFIELD_BIT(0);
      uint8_t *vdm_before = f.cs.current;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == initial_root);
      CHECK(cmd->uploader.root.offset == initial_root_off);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);
      CHECK((size_t)((uint8_t *)f.cs.current - vdm_before) ==
            AGX_VDM_STATE_UPDATE_LENGTH + 28u);
      CHECK(gfx->g17p_ioto[0].loader_ranges[2].address == ubo_va);
      uint64_t tex_va = 0, samp_va = 0, pair_va = 0;
      read_combined_sampler_published(cmd, &tex_va, &samp_va, &pair_va);
      CHECK(pair_va == pair_va0);
      CHECK(tex_va == tex_va0);
      CHECK(samp_va == samp_va0);
   }

   /* 2. Adversarial contrasting workload #1: alternating sampler view +
    *    sampler index + VS push UBO on EVERY draw. Must invalidate and switch
    *    FS program accurately every draw, and after warmup incur zero new
    *    pointer-pair uploads or FS Ioto program emissions (2-way cache hit). */
   uint64_t fs_prog_a = fs_prog0;
   uint64_t fs_prog_b = 0;
   uint64_t pair_va_a = pair_va0;
   uint64_t pair_va_b = 0;
   for (unsigned i = 0; i < 12; ++i) {
      const bool use_b = (i & 1u) == 0;
      const uint8_t tag = use_b ? 0x22 : 0x11;
      const uint16_t sidx = use_b ? 1 : 0;
      const uint64_t ubo_va = UINT64_C(0x42000000) + i * UINT64_C(0x100);
      fill_combined_push_desc(push0, tex_off, samp_off, ubo_va, tag, sidx);
      desc->push_dirty = BITFIELD_BIT(0);
      uint8_t *vdm_before = f.cs.current;
      const uint32_t ioto_before = cmd->ioto.programs;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == initial_root);
      CHECK(cmd->uploader.root.offset == initial_root_off);
      CHECK((size_t)((uint8_t *)f.cs.current - vdm_before) ==
            AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28u);
      CHECK(gfx->g17p_ioto[0].loader_ranges[2].address == ubo_va);

      uint64_t tex_va = 0, samp_va = 0, pair_va = 0;
      read_combined_sampler_published(cmd, &tex_va, &samp_va, &pair_va);
      check_published_texture_matches(cmd, tex_va, push0->data + tex_off,
                                      tex_len);
      CHECK(samp_va == f.shader_va.addr + sidx * samp_elem_B);

      if (i == 0) {
         fs_prog_b = f.cs.g17p_bind_tail.fs_program;
         pair_va_b = pair_va;
         CHECK(fs_prog_b != fs_prog_a && pair_va_b != pair_va_a);
      } else if (use_b) {
         CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog_b);
         CHECK(pair_va == pair_va_b);
         /* Only VS allocates a new Ioto program (new UBO VA); FS hits cache. */
         CHECK(cmd->ioto.programs == ioto_before + 1u);
      } else {
         CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog_a);
         CHECK(pair_va == pair_va_a);
         CHECK(cmd->ioto.programs == ioto_before + 1u);
      }
   }

   /* Set-1-only rebind with root-free combined-sampler FS skips FS upload. */
   {
      VkDescriptorSet ds1b = hk_descriptor_set_to_handle(f.set1_b);
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 1, 1,
                               &ds1b, 0, NULL);
      const uint32_t main_off_before = cmd->uploader.main.offset;
      const uint32_t ioto_before = cmd->ioto.programs;
      const uint64_t fs_before = f.cs.g17p_bind_tail.fs_program;
      uint8_t *vdm_before = f.cs.current;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == initial_root);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_before);
      CHECK(cmd->uploader.main.offset == main_off_before);
      CHECK(cmd->ioto.programs == ioto_before);
      CHECK((size_t)((uint8_t *)f.cs.current - vdm_before) == 28u);
   }

   /* Texture-only change (same sampler 0) and sampler-only change (same tex). */
   fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x43000000),
                           0x33, 0);
   desc->push_dirty = BITFIELD_BIT(0);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   const uint64_t fs_prog_c0 = f.cs.g17p_bind_tail.fs_program;
   CHECK(fs_prog_c0 != fs_prog_a && fs_prog_c0 != fs_prog_b);
   {
      uint64_t tex_va = 0, samp_va = 0;
      read_combined_sampler_published(cmd, &tex_va, &samp_va, NULL);
      check_published_texture_matches(cmd, tex_va, push0->data + tex_off,
                                      tex_len);
      CHECK(samp_va == f.shader_va.addr + 0 * samp_elem_B);
   }

   fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x43000100),
                           0x33, 2);
   desc->push_dirty = BITFIELD_BIT(0);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.g17p_bind_tail.fs_program != fs_prog_c0);
   {
      uint64_t tex_va = 0, samp_va = 0;
      read_combined_sampler_published(cmd, &tex_va, &samp_va, NULL);
      check_published_texture_matches(cmd, tex_va, push0->data + tex_off,
                                      tex_len);
      CHECK(samp_va == f.shader_va.addr + 2 * samp_elem_B);
   }

   /* 3. Adversarial contrasting workload #2: 40 unique streaming textures
    *    (> 32 cache slots, 100% miss + LRU eviction) + changing VS push UBO. */
   uint64_t prev_stream_fs = f.cs.g17p_bind_tail.fs_program;
   for (unsigned i = 0; i < 40; ++i) {
      f.cs.current = f.vdm_buf;
      const uint8_t tag = (uint8_t)(0x40u + i);
      const uint16_t sidx = (uint16_t)(i & 7u);
      const uint64_t ubo_va = UINT64_C(0x44000000) + i * UINT64_C(0x100);
      fill_combined_push_desc(push0, tex_off, samp_off, ubo_va, tag, sidx);
      desc->push_dirty = BITFIELD_BIT(0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == initial_root);
      CHECK(cmd->uploader.root.offset == initial_root_off);
      CHECK(f.cs.g17p_bind_tail.fs_program != prev_stream_fs);
      prev_stream_fs = f.cs.g17p_bind_tail.fs_program;
      uint64_t tex_va = 0, samp_va = 0;
      read_combined_sampler_published(cmd, &tex_va, &samp_va, NULL);
      check_published_texture_matches(cmd, tex_va, push0->data + tex_off,
                                      tex_len);
      CHECK(samp_va == f.shader_va.addr + sidx * samp_elem_B);
   }

   /* Explicit 2-way LRU verification: find 3 tags landing in the same cache
    * set, touch A -> B -> A (making B LRU), insert C -> B is evicted while A
    * remains a hit with its original pointer pair VA. */
   {
      uint8_t same_set_tags[3];
      unsigned found = 0;
      unsigned target_set = 0;
      for (unsigned t = 0x80u; t < 0xffu && found < 3; ++t) {
         fill_combined_push_desc(push0, tex_off, samp_off,
                                 UINT64_C(0x44800000) + t * 64u, (uint8_t)t, 0);
         desc->push_dirty = BITFIELD_BIT(0);
         hk_cmd_buffer_flush_push_descriptors(cmd, desc);
         gfx->g17p_combined_sampler_valid_mask = 0;
         gfx->g17p_combined_sampler_lru = 0;
         CHECK(hk_upload_usc_words(cmd, fs, &f.linked_fs) != 0);
         const uint32_t mask = gfx->g17p_combined_sampler_valid_mask;
         CHECK(util_bitcount(mask) == 1);
         const unsigned set_idx = (unsigned)(ffs(mask) - 1) / 2u;
         if (found == 0) {
            target_set = set_idx;
            same_set_tags[found++] = (uint8_t)t;
         } else if (set_idx == target_set) {
            same_set_tags[found++] = (uint8_t)t;
         }
      }
      CHECK(found == 3);
      gfx->g17p_combined_sampler_valid_mask = 0;
      gfx->g17p_combined_sampler_lru = 0;

      /* Insert A (way 0), B (way 1), touch A (B becomes LRU), insert C
       * (evicts B into way 1, keeping A in way 0). */
      uint64_t pair_a = 0, pair_b = 0, pair_c = 0, tmp_tex = 0, tmp_samp = 0;
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x44900000),
                              same_set_tags[0], 0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(hk_upload_usc_words(cmd, fs, &f.linked_fs) != 0);
      read_combined_sampler_published(cmd, &tmp_tex, &tmp_samp, &pair_a);

      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x44900100),
                              same_set_tags[1], 0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(hk_upload_usc_words(cmd, fs, &f.linked_fs) != 0);
      read_combined_sampler_published(cmd, &tmp_tex, &tmp_samp, &pair_b);
      CHECK(pair_b != pair_a);

      /* Touch A so B is LRU. */
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x44900200),
                              same_set_tags[0], 0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(hk_upload_usc_words(cmd, fs, &f.linked_fs) != 0);
      uint64_t pair_a2 = 0;
      read_combined_sampler_published(cmd, &tmp_tex, &tmp_samp, &pair_a2);
      CHECK(pair_a2 == pair_a);

      /* Insert C -> must evict B, NOT A. */
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x44900300),
                              same_set_tags[2], 0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(hk_upload_usc_words(cmd, fs, &f.linked_fs) != 0);
      read_combined_sampler_published(cmd, &tmp_tex, &tmp_samp, &pair_c);
      CHECK(pair_c != pair_a && pair_c != pair_b);

      /* Re-query A -> must still hit pair_a! Re-query B -> must miss pair_b! */
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x44900400),
                              same_set_tags[0], 0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(hk_upload_usc_words(cmd, fs, &f.linked_fs) != 0);
      uint64_t pair_a3 = 0;
      read_combined_sampler_published(cmd, &tmp_tex, &tmp_samp, &pair_a3);
      CHECK(pair_a3 == pair_a);

      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x44900500),
                              same_set_tags[1], 0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(hk_upload_usc_words(cmd, fs, &f.linked_fs) != 0);
      uint64_t pair_b2 = 0;
      read_combined_sampler_published(cmd, &tmp_tex, &tmp_samp, &pair_b2);
      CHECK(pair_b2 != pair_b);
   }

   /* 4. Out-of-range sampler index fails closed without advancing VDM stream. */
   f.cs.current = f.vdm_buf;
   fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x45000000),
                           0x99, 99);
   desc->push_dirty = BITFIELD_BIT(0);
   uint8_t *vdm_before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   CHECK(vk_command_buffer_has_error(&cmd->vk));

   /* State invalidation clears both combined-sampler cache mask and LRU. */
   hk_cmd_invalidate_graphics_state(cmd);
   CHECK(gfx->g17p_combined_sampler_valid_mask == 0);
   CHECK(gfx->g17p_combined_sampler_lru == 0);

   desc->push[0] = NULL;
   desc->push_active = 0;
   free(push0);
   fixture_fini(&f);
}

static void
test_combined_sampler_fast_desc_rebind_and_adversarial(void)
{
   /* Run both aligned (offset 64) and misaligned (offset 72) layouts. */
   run_combined_sampler_push_case(64);
   run_combined_sampler_push_case(sizeof(struct hk_sampled_image_descriptor));

   /* 5. Root-reading combined-sampler FS must still upload dirty root when
    *    push constants + set-0 push descriptors change together. */
   {
      struct test_fixture f;
      fixture_init(&f, false);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      const uint32_t tex_off = 64;
      const uint32_t samp_off = tex_off + 40;
      f.dev.samplers.table.bo = &f.shader_bo;
      f.dev.samplers.table.alloc = 16;

      fs->info.agx3_combined_sampler_valid = true;
      fs->info.set_count = 0;
      fs->info.agx3_uses_root = true;
      fs->info.agx3_root_reads = HK_ROOT_READS_PUSH;
      fs->info.agx3_push_read_dwords = BITFIELD_BIT(0);
      fs->info.agx3_combined_sampler.texture_offset_B = tex_off;
      fs->info.agx3_combined_sampler.sampler_index_offset_B = samp_off;
      fs->b.info.agx3_root_uniform_usage_valid = true;
      fs->b.info.agx3_main_uses_root_uniform = true;
      fs->b.info.agx3_uniform_halfs[0] =
         BITFIELD64_RANGE(AGX_ABI_FUNI_ROOT, 4);
      fs->b.info.agx3_uniform_dma_count = 0;

      struct hk_push_descriptor_set *push0 = calloc(1, sizeof(*push0));
      CHECK(push0 != NULL);
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x46000000),
                              0x55, 0);
      desc->push[0] = push0;
      desc->push_active = BITFIELD_BIT(0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

      gfx->root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gfx->root != 0);
      hk_root_mark_clean(desc);
      const uint64_t vs_prog0 = hk_upload_usc_words(cmd, hw_vs, &f.linked_vs);
      const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &f.linked_fs);
      CHECK(vs_prog0 != 0 && fs_prog0 != 0);
      f.cs.g17p_bind_tail.fs_program = fs_prog0;
      gfx->g17p_bind_tail_memo.fs_fields.stage_program = fs_prog0;
      gfx->g17p_bind_tail.valid = true;
      gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
      gfx->g17p_bind_tail.root = gfx->root;
      gfx->g17p_bind_tail.fragment_program = fs_prog0;
      gfx->g17p_bind_tail.fragment_dma_set_index = -1;

      struct agx_draw draw = {
         .b = agx_3d(3, 1, 1),
         .indexed = true,
         .index_size = AGX_INDEX_SIZE_U16,
         .index_buffer = gfx->index.buffer.addr,
         .index_buffer_range_B = gfx->index.buffer.range,
      };
      hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false,
                                   false);
      CHECK(fast->valid && fast->desc_rebind_ready &&
            !fast->fs_template_pending);

      const uint64_t old_root = gfx->root;
      const uint32_t old_root_off = cmd->uploader.root.offset;
      push_dwords(&f, 0, 1, (const uint32_t[]){0xdeadbeef});
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x46000100),
                              0x55, 0);
      desc->push_dirty = BITFIELD_BIT(0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root != old_root);
      CHECK(cmd->uploader.root.offset > old_root_off);
      CHECK(f.cs.g17p_bind_tail.fs_program != fs_prog0);

      desc->push[0] = NULL;
      desc->push_active = 0;
      free(push0);
      fixture_fini(&f);
   }

   /* 6. Static set 0 combined sampler: rebind (set0_a <-> set0_b) and in-place
    *    update_seq++ on the same handle both invalidate and update FS cleanly. */
   {
      struct test_fixture f;
      fixture_init(&f, false);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *fs = &f.fs_api->variants[0];

      const uint32_t tex_off = 16; /* misaligned -> forces copy */
      const uint32_t samp_off = 56;
      const uint32_t samp_elem_B =
         agx_chip_sampler_heap_element_size(f.dev.dev.chip);
      f.dev.samplers.table.bo = &f.shader_bo;
      f.dev.samplers.table.alloc = 16;

      /* Expand static set 0 buffers to fit UBO (0..16) + 72B sampled desc. */
      uint8_t s0a_buf[128] = {0};
      uint8_t s0b_buf[128] = {0};
      struct hk_buffer_address ba_a = {.base_addr = UINT64_C(0x47001000),
                                       .size = 64};
      struct hk_buffer_address ba_b = {.base_addr = UINT64_C(0x47002000),
                                       .size = 64};
      memcpy(s0a_buf, &ba_a, sizeof(ba_a));
      memcpy(s0b_buf, &ba_b, sizeof(ba_b));
      memset(s0a_buf + tex_off, 0xa1,
             sizeof(struct hk_sampled_image_descriptor));
      memset(s0b_buf + tex_off, 0xb2,
             sizeof(struct hk_sampled_image_descriptor));
      const uint16_t s0 = 0, s1 = 1;
      memcpy(s0a_buf + samp_off, &s0, sizeof(s0));
      memcpy(s0b_buf + samp_off, &s1, sizeof(s1));
      f.set0_a->mapped_ptr = s0a_buf;
      f.set0_a->size = sizeof(s0a_buf);
      f.set0_b->mapped_ptr = s0b_buf;
      f.set0_b->size = sizeof(s0b_buf);
      f.dsl0.native_sampler_indices = true;

      fs->info.agx3_combined_sampler_valid = true;
      fs->info.set_count = 0;
      fs->info.agx3_uses_root = false;
      fs->info.agx3_combined_sampler.texture_offset_B = tex_off;
      fs->info.agx3_combined_sampler.sampler_index_offset_B = samp_off;
      fs->b.info.agx3_root_uniform_usage_valid = true;
      fs->b.info.agx3_main_uses_root_uniform = false;
      fs->b.info.agx3_uniform_halfs[0] = 0;
      fs->b.info.agx3_uniform_dma_count = 0;

      bind_initial_and_arm(&f, false);
      CHECK(fast->valid && fast->desc_rebind_ready &&
            !fast->can_retain_desc_root);
      const uint64_t fs_prog_a = f.cs.g17p_bind_tail.fs_program;
      const uint64_t initial_root = gfx->root;

      VkDescriptorSet ds_b = hk_descriptor_set_to_handle(f.set0_b);
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 0, 1,
                               &ds_b, 0, NULL);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == initial_root);
      const uint64_t fs_prog_b = f.cs.g17p_bind_tail.fs_program;
      CHECK(fs_prog_b != fs_prog_a);
      {
         uint64_t tex_va = 0, samp_va = 0;
         read_combined_sampler_published(cmd, &tex_va, &samp_va, NULL);
         check_published_texture_matches(
            cmd, tex_va, s0b_buf + tex_off,
            sizeof(struct hk_sampled_image_descriptor));
         CHECK(samp_va == f.shader_va.addr + 1 * samp_elem_B);
      }

      /* Mutate set0_b in place, bump update_seq, rebind same handle. */
      memset(s0b_buf + tex_off, 0xc3,
             sizeof(struct hk_sampled_image_descriptor));
      const uint16_t s3 = 3;
      memcpy(s0b_buf + samp_off, &s3, sizeof(s3));
      f.set0_b->update_seq++;
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 0, 1,
                               &ds_b, 0, NULL);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == initial_root);
      CHECK(f.cs.g17p_bind_tail.fs_program != fs_prog_b);
      {
         uint64_t tex_va = 0, samp_va = 0;
         read_combined_sampler_published(cmd, &tex_va, &samp_va, NULL);
         check_published_texture_matches(
            cmd, tex_va, s0b_buf + tex_off,
            sizeof(struct hk_sampled_image_descriptor));
         CHECK(samp_va == f.shader_va.addr + 3 * samp_elem_B);
      }

      fixture_fini(&f);
   }

   /* 7. Static set 0 stride dispersion (128B and 256B strides, 8 materials):
    *    cycling all 8 materials on a second pass must hit the 2-way cache with
    *    zero new pointer-pair uploads and zero new FS Ioto programs. */
   for (unsigned stride_idx = 0; stride_idx < 2; ++stride_idx) {
      const uint64_t stride = stride_idx == 0 ? 128u : 256u;
      struct test_fixture f;
      fixture_init(&f, false);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      const uint32_t tex_off = 64;
      const uint32_t samp_off = 104;
      f.dev.samplers.table.bo = &f.shader_bo;
      f.dev.samplers.table.alloc = 16;
      f.dsl0.native_sampler_indices = true;

      fs->info.agx3_combined_sampler_valid = true;
      fs->info.set_count = 0;
      fs->info.agx3_uses_root = false;
      fs->info.agx3_combined_sampler.texture_offset_B = tex_off;
      fs->info.agx3_combined_sampler.sampler_index_offset_B = samp_off;
      fs->b.info.agx3_root_uniform_usage_valid = true;
      fs->b.info.agx3_main_uses_root_uniform = false;
      fs->b.info.agx3_uniform_halfs[0] = 0;
      fs->b.info.agx3_uniform_dma_count = 0;

      struct hk_descriptor_set *mats[8];
      uint8_t mat_mem[8][192];
      memset(mat_mem, 0, sizeof(mat_mem));
      for (unsigned m = 0; m < 8; ++m) {
         mats[m] = create_ubo_set(&f.dev, &f.dsl0,
                                  UINT64_C(0x32000000) + m * stride,
                                  mat_mem[m], UINT64_C(0x48000000) + m * 0x100,
                                  64);
         mats[m]->size = sizeof(mat_mem[m]);
         memset(mat_mem[m] + tex_off, (int)(0x30u + m),
                sizeof(struct hk_sampled_image_descriptor));
         /* All 8 materials share sampler 0 to stress VA-only set hashing. */
         const uint16_t s0 = 0;
         memcpy(mat_mem[m] + samp_off, &s0, sizeof(s0));
      }

      VkDescriptorSet ds0 = hk_descriptor_set_to_handle(mats[0]);
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f.pl), 0, 1, &ds0,
                               0, NULL);
      gfx->root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      hk_root_mark_clean(desc);
      CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
      const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &f.linked_fs);
      CHECK(fs_prog0 != 0);
      f.cs.g17p_bind_tail.fs_program = fs_prog0;
      gfx->g17p_bind_tail_memo.fs_fields.stage_program = fs_prog0;
      gfx->g17p_bind_tail.valid = true;
      gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
      gfx->g17p_bind_tail.root = gfx->root;
      gfx->g17p_bind_tail.fragment_program = fs_prog0;
      gfx->g17p_bind_tail.fragment_dma_set_index = -1;
      struct agx_draw draw = {
         .b = agx_3d(3, 1, 1),
         .indexed = true,
         .index_size = AGX_INDEX_SIZE_U16,
         .index_buffer = gfx->index.buffer.addr,
         .index_buffer_range_B = gfx->index.buffer.range,
      };
      hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false,
                                   false);
      CHECK(fast->valid && fast->desc_rebind_ready);

      /* Pass 1: warm all 8 strided static sets. */
      uint64_t pair_vas[8] = {0};
      uint64_t fs_progs[8] = {0};
      uint64_t tmp_t = 0, tmp_s = 0;
      read_combined_sampler_published(cmd, &tmp_t, &tmp_s, &pair_vas[0]);
      fs_progs[0] = fs_prog0;
      for (unsigned m = 1; m < 8; ++m) {
         f.cs.current = f.vdm_buf;
         VkDescriptorSet dsm = hk_descriptor_set_to_handle(mats[m]);
         hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                                  VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  vk_pipeline_layout_to_handle(&f.pl), 0, 1,
                                  &dsm, 0, NULL);
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         read_combined_sampler_published(cmd, &tmp_t, &tmp_s, &pair_vas[m]);
         fs_progs[m] = f.cs.g17p_bind_tail.fs_program;
      }

      /* Pass 2: cycling all 8 materials must hit the cache with zero new
       * pointer-pair uploads or Ioto program allocations. */
      const uint32_t main_after_p1 = cmd->uploader.main.offset;
      const uint32_t ioto_after_p1 = cmd->ioto.programs;
      for (unsigned m = 0; m < 8; ++m) {
         f.cs.current = f.vdm_buf;
         VkDescriptorSet dsm = hk_descriptor_set_to_handle(mats[m]);
         hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                                  VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  vk_pipeline_layout_to_handle(&f.pl), 0, 1,
                                  &dsm, 0, NULL);
         CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
         uint64_t pva = 0;
         read_combined_sampler_published(cmd, &tmp_t, &tmp_s, &pva);
         CHECK(pva == pair_vas[m]);
         CHECK(f.cs.g17p_bind_tail.fs_program == fs_progs[m]);
      }
      CHECK(cmd->uploader.main.offset == main_after_p1);
      CHECK(cmd->ioto.programs == ioto_after_p1);

      for (unsigned m = 0; m < 8; ++m)
         free(mats[m]);
      fixture_fini(&f);
   }

   /* 8. All remaining fs_combined_root_free exclusions must upload dirty root:
    *    preamble root reads, prolog root, unrecorded reads, uniform DMA,
    *    late-lazy twin, and live blend constants. */
   for (unsigned mode = 0; mode < 6; ++mode) {
      struct test_fixture f;
      fixture_init(&f, false);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      const uint32_t tex_off = 64;
      const uint32_t samp_off = 104;
      f.dev.samplers.table.bo = &f.shader_bo;
      f.dev.samplers.table.alloc = 16;

      fs->info.agx3_combined_sampler_valid = true;
      fs->info.set_count = 0;
      fs->info.agx3_uses_root = false;
      fs->info.agx3_combined_sampler.texture_offset_B = tex_off;
      fs->info.agx3_combined_sampler.sampler_index_offset_B = samp_off;
      fs->b.info.agx3_root_uniform_usage_valid = true;
      fs->b.info.agx3_main_uses_root_uniform = false;
      fs->b.info.agx3_uniform_halfs[0] = 0;
      fs->b.info.agx3_uniform_dma_count = 0;

      if (mode == 0) {
         /* Preamble reads root uniform. */
         fs->b.info.has_preamble = true;
         fs->code_ptr = f.shader_code;
         fs->code_size = sizeof(f.shader_code);
         fs->b.info.preamble_offset = 0x100;
         fs->b.info.preamble_size = 64;
         fs->b.info.binary_size = sizeof(f.shader_code);
         fs->b.info.nr_preamble_gprs = 8;
         fs->b.info.agx3_preamble_staging_known = true;
         fs->b.info.agx3_preamble_in_base_half = AGX_ABI_FUNI_ROOT;
         fs->b.info.agx3_preamble_in_size_halfs = 4;
         fs->b.info.agx3_preamble_out_start_half = 32;
         fs->b.info.agx3_preamble_out_size_halfs = 8;
         fs->b.info.agx3_preamble_uses_root_uniform = true;
      } else if (mode == 1) {
         /* Prolog reads root. */
         f.linked_fs.g17p_prolog_uses_root = true;
      } else if (mode == 2) {
         /* Unrecorded reads. */
         f.linked_fs.g17p_unrecorded_reads = true;
         fs->info.agx3_uses_root = true;
      } else if (mode == 3) {
         /* Uniform DMA reading push constants from root. */
         fs->b.info.agx3_uniform_dma_count = 1;
         fs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
            .source = AGX3_UNIFORM_DMA_POINTER,
            .pointer = fs->info.agx3_root_uniform,
            .offset_B = hk_root_descriptor_offset(push),
            .dest = 40,
            .halfs = 4,
         };
      } else if (mode == 4) {
         /* Late-lazy twin (min_lod_source). */
         f.fs_api->late_desc_lazy_twin = true;
         f.fs_api->min_lod_source = (void *)0x1;
      } else if (mode == 5) {
         /* Live blend constants active. */
         cmd->vk.dynamic_graphics_state.cb.attachment_count = 1;
         cmd->vk.dynamic_graphics_state.cb.attachments[0].blend_enable = true;
         cmd->vk.dynamic_graphics_state.cb.attachments[0]
            .src_color_blend_factor = VK_BLEND_FACTOR_CONSTANT_COLOR;
         f.linked_fs.g17p_blend_constant_base = 24;
      }

      struct hk_push_descriptor_set *push0 = calloc(1, sizeof(*push0));
      CHECK(push0 != NULL);
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x49000000),
                              0x61, 0);
      desc->push[0] = push0;
      desc->push_active = BITFIELD_BIT(0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

      gfx->root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gfx->root != 0);
      hk_root_mark_clean(desc);
      CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
      const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &f.linked_fs);
      CHECK(fs_prog0 != 0);
      f.cs.g17p_bind_tail.fs_program = fs_prog0;
      gfx->g17p_bind_tail_memo.fs_fields.stage_program = fs_prog0;
      gfx->g17p_bind_tail.valid = true;
      gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
      gfx->g17p_bind_tail.root = gfx->root;
      gfx->g17p_bind_tail.fragment_program = fs_prog0;
      gfx->g17p_bind_tail.fragment_dma_set_index = -1;

      struct agx_draw draw = {
         .b = agx_3d(3, 1, 1),
         .indexed = true,
         .index_size = AGX_INDEX_SIZE_U16,
         .index_buffer = gfx->index.buffer.addr,
         .index_buffer_range_B = gfx->index.buffer.range,
      };
      hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false,
                                   false);
      CHECK(fast->valid && fast->desc_rebind_ready);

      const uint64_t old_root = gfx->root;
      const uint32_t old_root_off = cmd->uploader.root.offset;
      push_dwords(&f, 0, 1, (const uint32_t[]){0xcafebabe});
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x49000100),
                              0x61, 0);
      desc->push_dirty = BITFIELD_BIT(0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root != old_root);
      CHECK(cmd->uploader.root.offset > old_root_off);

      desc->push[0] = NULL;
      desc->push_active = 0;
      free(push0);
      fixture_fini(&f);
   }

   /* 9. AGX3D / M5 (HAL300) combined-sampler FS both without preamble (reuses
    *    FS program / zero PPP churn on steady sampler) and with preamble
    *    (uses uncached hk_g18g_upload_graphics_program while staying on fast
    *    direct draw with zero full root uploads). */
   for (unsigned has_preamble = 0; has_preamble <= 1; ++has_preamble) {
      struct test_fixture f;
      fixture_init(&f, false);
      f.pdev.dev.chip = AGX_CHIP_G18G;
      f.dev.dev.chip = AGX_CHIP_G18G;
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      gfx->render.g17p_rt0_layout_supported = false;
      cmd->uploader.vdm.vdm_alias = 0;
      cmd->uploader.main.base = UINT64_C(0x1000500000);
      f.dev.samplers.table.bo = &f.shader_bo;
      f.dev.samplers.table.alloc = 16;

      const uint32_t tex_off = 64;
      const uint32_t samp_off = 104;
      fs->info.agx3_combined_sampler_valid = true;
      fs->info.set_count = 0;
      fs->info.agx3_uses_root = false;
      fs->info.agx3_combined_sampler.texture_offset_B = tex_off;
      fs->info.agx3_combined_sampler.sampler_index_offset_B = samp_off;
      fs->b.info.agx3_root_uniform_usage_valid = true;
      fs->b.info.agx3_main_uses_root_uniform = false;
      fs->b.info.agx3_uniform_halfs[0] = 0;
      fs->b.info.agx3_uniform_dma_count = 0;
      if (has_preamble) {
         fs->b.info.has_preamble = true;
         fs->code_ptr = f.shader_code;
         fs->code_size = sizeof(f.shader_code);
         fs->b.info.preamble_offset = 0x100;
         fs->b.info.preamble_size = 64;
         fs->b.info.binary_size = sizeof(f.shader_code);
         fs->b.info.nr_preamble_gprs = 8;
         fs->b.info.agx3_preamble_staging_known = true;
         fs->b.info.agx3_preamble_in_base_half = 0;
         fs->b.info.agx3_preamble_in_size_halfs = 0;
         fs->b.info.agx3_preamble_out_start_half = 32;
         fs->b.info.agx3_preamble_out_size_halfs = 4;
         fs->b.info.agx3_preamble_uses_root_uniform = false;
      }

      struct hk_push_descriptor_set *push0 = calloc(1, sizeof(*push0));
      CHECK(push0 != NULL);
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x4a000000),
                              0x71, 0);
      desc->push[0] = push0;
      desc->push_active = BITFIELD_BIT(0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

      gfx->root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gfx->root != 0);
      hk_root_mark_clean(desc);
      CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
      const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &f.linked_fs);
      CHECK(fs_prog0 != 0);

      struct agx_ppp_hal300_graphics_fields init_ppp = {
         .fragment_program = fs_prog0,
         .cull_mode = VK_CULL_MODE_NONE,
         .front_face_ccw = true,
         .uvs_words = 4,
      };
      CHECK(agx_ppp_hal300_graphics_core_pack(AGX_CHIP_G18G, &init_ppp,
                                              &f.cs.m5_ppp_emitted_state));
      f.cs.m5_ppp_emitted = init_ppp;
      f.cs.m5_ppp_emitted_valid = true;

      struct agx_draw draw = {
         .b = agx_3d(3, 1, 1),
         .indexed = true,
         .index_size = AGX_INDEX_SIZE_U16,
         .index_buffer = gfx->index.buffer.addr,
         .index_buffer_range_B = gfx->index.buffer.range,
      };
      hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false,
                                   false);
      CHECK(fast->valid && fast->desc_rebind_ready && !fast->is_native_agx3);

      const uint64_t initial_root = gfx->root;
      const uint32_t initial_root_off = cmd->uploader.root.offset;
      /* Steady sampler + changing VS push UBO: fast path, 0 root uploads. */
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x4a000100),
                              0x71, 0);
      desc->push_dirty = BITFIELD_BIT(0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == initial_root);
      CHECK(cmd->uploader.root.offset == initial_root_off);
      if (!has_preamble)
         CHECK(f.cs.m5_ppp_emitted.fragment_program == fs_prog0);
      else
         CHECK(f.cs.m5_ppp_emitted.fragment_program != 0);

      /* Changing texture + sampler updates m5_ppp_emitted.fragment_program. */
      const uint64_t prev_m5_fs = f.cs.m5_ppp_emitted.fragment_program;
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x4a000200),
                              0x72, 1);
      desc->push_dirty = BITFIELD_BIT(0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == initial_root);
      CHECK(cmd->uploader.root.offset == initial_root_off);
      CHECK(f.cs.m5_ppp_emitted.fragment_program != prev_m5_fs);

      desc->push[0] = NULL;
      desc->push_active = 0;
      free(push0);
      fixture_fini(&f);
   }

   /* 11. Combined #5328 + #5333 interaction:
    * Preamble VS with per-category root bypass (reads VERTEX_INPUT + push span,
    * root_bypass_ok == true) paired with a root-free combined-sampler FS:
    * (a) Push-only draw takes zero-root-upload narrow VS push bypass with
    *     fs_template_pending == false and zero FS republication.
    * (b) Subsequent set-0 push descriptor change flushes the pending VS push
    *     root update alongside combined-sampler FS publication.
    * (c) Clean-root set-0 push descriptor change updates combined-sampler FS
    *     with zero root uploads.
    * (d) VB-only draw with steady set 0 short-circuits VS preamble bypass to
    *     desc_rebind, uploads root, replays VS (clearing lazy_vs_bypass.active),
    *     and skips combined-sampler FS republication because set 0 is clean. */
   {
      struct test_fixture f;
      fixture_init(&f, true);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct hk_descriptor_state *desc = &gfx->descriptors;
      struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
      struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs = &f.fs_api->variants[0];

      const uint32_t tex_off = 64;
      const uint32_t samp_off = 104;
      f.dev.samplers.table.bo = &f.shader_bo;
      f.dev.samplers.table.alloc = 16;

      hw_vs->b.info.has_preamble = true;
      hw_vs->b.info.agx3_root_uniform_usage_valid = true;
      hw_vs->b.info.agx3_preamble_uses_root_uniform = true;
      hw_vs->info.agx3_root_reads = HK_ROOT_READS_VERTEX_INPUT;

      fs->info.agx3_combined_sampler_valid = true;
      fs->info.set_count = 0;
      fs->info.agx3_uses_root = false;
      fs->info.agx3_combined_sampler.texture_offset_B = tex_off;
      fs->info.agx3_combined_sampler.sampler_index_offset_B = samp_off;
      fs->b.info.agx3_root_uniform_usage_valid = true;
      fs->b.info.agx3_main_uses_root_uniform = false;
      fs->b.info.agx3_uniform_halfs[0] = 0;
      fs->b.info.agx3_uniform_dma_count = 0;

      struct hk_push_descriptor_set *push0 = calloc(1, sizeof(*push0));
      CHECK(push0 != NULL);
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x4b000000),
                              0x81, 0);
      desc->push[0] = push0;
      desc->push_active = BITFIELD_BIT(0);
      desc->push_dirty = BITFIELD_BIT(0);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

      gfx->root =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gfx->root != 0);
      hk_root_mark_clean(desc);
      CHECK(hk_upload_usc_words(cmd, hw_vs, &f.linked_vs) != 0);
      const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &f.linked_fs);
      CHECK(fs_prog0 != 0);

      f.cs.g17p_bind_tail.fs_program = fs_prog0;
      gfx->g17p_bind_tail_memo.valid = true;
      gfx->g17p_bind_tail_memo.state_compact =
         f.cs.g17p_bind_tail.state_compact;

      struct agx_draw draw = {
         .b = agx_3d(3, 1, 1),
         .indexed = true,
         .index_size = AGX_INDEX_SIZE_U16,
         .index_buffer = gfx->index.buffer.addr,
         .index_buffer_range_B = gfx->index.buffer.range,
      };
      hk_agx3_arm_direct_draw_fast(cmd, &f.cs, draw, false, false, false,
                                   false);
      CHECK(fast->valid && fast->desc_rebind_ready && fast->root_bypass_ok &&
            fast->vs_template_pending && !fast->fs_template_pending &&
            !fast->can_retain_desc_root);

      const uint64_t root0 = gfx->root;

      /* (a) Push-only draw takes #5328 narrow VS push bypass, 0 root upload,
       *     and leaves combined-sampler FS untouched. */
      const uint32_t pc_only[5] = {11, 22, 33, 44, 55};
      hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                          vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc_only),
                          pc_only);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root == root0);
      CHECK(desc->root_change.bypass_launched);
      CHECK(fast->bypass_fail_streak == 0 && fast->bypass_fail_streak2 == 0);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog0);

      /* (b) Set-0 push descriptor update while VS push root is still dirty
       *     uploads root for VS and publishes the new combined-sampler FS. */
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x4b000100),
                              0x82, 1);
      desc->push_dirty = BITFIELD_BIT(0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root != root0);
      const uint64_t root1 = gfx->root;
      const uint64_t fs_prog1 = f.cs.g17p_bind_tail.fs_program;
      CHECK(fs_prog1 != fs_prog0);

      /* (c) Steady texture + sampler with changing VS push UBO in set 0:
       *     preamble VS reads root_desc_addr so root uploads for VS, while
       *     combined-sampler FS hits the content-keyed 2-way cache and keeps
       *     the exact same FS program with zero FS PPP churn. */
      fill_combined_push_desc(push0, tex_off, samp_off, UINT64_C(0x4b000200),
                              0x82, 1);
      desc->push_dirty = BITFIELD_BIT(0);
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root != root1);
      const uint64_t root2 = gfx->root;
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog1);

      /* (d) VB-only draw with steady set 0 replays VS (clearing
       *     lazy_vs_bypass.active) and skips combined-sampler FS update. */
      const struct hk_addr_range vb1 = {
         .addr = UINT64_C(0x76000000),
         .range = 4096,
      };
      hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
      gfx->lazy_vs_bypass.active = true;
      CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
      CHECK(gfx->root != root2 && fast->root == gfx->root);
      CHECK(!gfx->lazy_vs_bypass.active);
      CHECK(fast->bypass_fail_streak == 0 && fast->bypass_fail_streak2 == 0);
      CHECK(f.cs.g17p_bind_tail.fs_program == fs_prog1);

      desc->push[0] = NULL;
      desc->push_active = 0;
      free(push0);
      fixture_fini(&f);
   }

   printf("PASS test_combined_sampler_fast_desc_rebind_and_adversarial\n");
}

int
main(void)
{
   test_vertex_uniform_prefixes();
   test_fs_live_set_trim_without_root_usage_valid();
   test_fs_only_sets_rebind_and_zero_root_upload();
   test_preamble_vs_descbuf_and_full_obj_rebind();
   for (unsigned i = 0; i < 4; ++i)
      test_vs_template_made_by_first_patch(i & 1, i & 2);
   test_vs_template_after_loader_change();
   test_fs_root_slice(false);
   test_fs_root_slice(true);
   test_fs_root_slice_eligibility();
   test_declines_and_guardrails();
   test_fast_ppp_word_parity_and_dyn_desc_rebind();
   test_descbuf_noop_does_not_split_m5_pass_merge();
   test_desc_rebind_tracks_read_img_bloom_and_deferred_frag_barrier();
   test_vs_image_reads_desc_rebind_and_sync();
   test_preamble_root_dirty_deps_and_per_category_vs_bypass();
   test_sets_slice_dedup_cache_and_header_bypass_loader();
   test_multi_material_sets_slice_and_fs_ioto_cache();
   test_ioto_base_groups_prevent_shape_blowout();
   test_bypass_dynbuf_sync_and_2slot_fail_mask();
   test_fs_bypass_ioto_template_and_fresh_ppp();
   test_can_retain_desc_root_fastpath();
   test_fast_single_set_dynbuf_bind();
   test_agx3d_fs_bypass_layout_and_fs_dirty_mask();
   test_bind_descriptor_sets2_fast_and_primary_dispatch();
   test_combined_sampler_fast_desc_rebind_and_adversarial();
   return 0;
}
