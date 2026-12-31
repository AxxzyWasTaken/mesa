/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for native AGX3 fast descriptor-set and descriptor-buffer rebinds
 * in hk_agx3_try_fast_direct_dispatch() and hk_g17p_build_compute_program():
 *   1. Slice-bypass compute shader (sets + push + set-DMA + indexed sampler
 *      heap): descriptor-buffer offset rebinds, push-only updates after a
 *      rebind, simultaneous rebind + push + grid change, NULL set zero-page
 *      patching, and misaligned-set decline — verified byte-for-byte against
 *      agx3_g17p_compute_program_generate().
 *   2. General-root compute shader (uses_root_uniform + set-DMA): descriptor
 *      and dynamic-offset rebinds upload compact compute root and patch both
 *      root and set relocations inline.
 *   3. Barriered dispatches reuse cmd->g17p_cs_cache across descriptor rebinds
 *      (promoting shared loaders to independent on first rebind).
 *   4. Safe declines (AGX3_UNIFORM_DMA_BUFFER, direct storage/txf texture ABI,
 *      push_dirty != 0), atomic rollback on Ioto arena exhaustion, and zero-
 *      range zero-upload no-op rebinds.
 *   5. A dispatch that launches nothing (a group count of zero, an empty
 *      shader, or a copy of a buffer to itself) leaves its base group and
 *      group count in the root: the next dispatch must not launch with them.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_helpers.h"
#include "aurora/compiler/agx3_compute_program.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_nir_lower_image_view_min_lod.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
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
   struct hk_descriptor_set_layout set_layouts[2];
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va sampler_va;
   struct agx_bo sampler_bo;
   struct hk_cmd_bo root_cmd_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va root_va;
   struct agx_bo root_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *root_map;
   uint8_t *cdm_buf;
   struct hk_cs cs;
   struct hk_api_shader *cs_api;
   struct hk_linked_shader linked;
};

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;
   const size_t root_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->root_map = calloc(1, root_cap);
   f->cdm_buf = calloc(1, 32 * 1024);
   CHECK(f->ioto_map && f->main_map && f->root_map && f->cdm_buf);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[0] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[1] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[2] = 1024;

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

   f->sampler_va = (struct agx_va){.addr = UINT64_C(0x70000000), .size_B = 4096};
   f->sampler_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->sampler_va, .size = 4096, .refcnt = 1};
   f->dev.sampled_images.base_va = UINT64_C(0x71000000);
   f->dev.samplers.table.bo = &f->sampler_bo;
   f->dev.rodata.indexed_heap_pointers = UINT64_C(0x72000000);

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
   f->pl.set_count = 2;
   for (unsigned i = 0; i < 2; ++i) {
      vk_object_base_init(&f->dev.vk, &f->set_layouts[i].vk.base,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
      f->set_layouts[i].max_buffer_size = 4096;
      f->pl.set_layouts[i] = &f->set_layouts[i].vk;
      f->pl.dynamic_descriptor_offset[i] = i * 2;
   }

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

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = ioto_cap,
   };
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = main_cap;
   f->cmd.uploader.main.offset = 64;

   f->root_cmd_bo = (struct hk_cmd_bo){
      .bo = &f->root_bo,
      .map = f->root_map,
      .addr = f->root_va.addr,
      .size = root_cap,
   };
   list_addtail(&f->root_cmd_bo.link, &f->cmd.uploader.root.bos);
   f->cmd.uploader.root.current_bo = &f->root_cmd_bo;
   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = f->root_va.addr;
   f->cmd.uploader.root.capacity = root_cap;
   f->cmd.uploader.root.offset = 64;
   f->cmd.uploader.root.cpu_cached = true;

   f->cs.type = HK_CS_CDM;
   f->cs.cmd = &f->cmd;
   f->cs.chunk.cpu = f->cdm_buf;
   f->cs.chunk.gpu = UINT64_C(0x58000000);
   f->cs.start = f->cdm_buf;
   f->cs.current = f->cdm_buf;
   f->cs.end = f->cdm_buf + 32 * 1024;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.used_cs = true;

   f->linked.b.bo = &f->shader_bo;
   f->linked.b.entry_offset = 0x80;
   f->linked.b.size = 256;
   f->linked.b.nr_gprs = 16;

   f->cs_api = calloc(1, sizeof(*f->cs_api) + sizeof(f->cs_api->variants[0]));
   CHECK(f->cs_api != NULL);
   f->cs_api->vk.stage = MESA_SHADER_COMPUTE;
   struct hk_shader *s = &f->cs_api->variants[0];
   s->compiled = true;
   s->only_linked = &f->linked;
   s->info.stage = MESA_SHADER_COMPUTE;
   s->b.info.stage = MESA_SHADER_COMPUTE;
   s->b.info.workgroup_size[0] = 64;
   s->b.info.workgroup_size[1] = 1;
   s->b.info.workgroup_size[2] = 1;
   s->b.info.stats.instrs = 16;
   s->b.info.nr_gprs = 16;
   s->b.info.agx3_staging_known = true;
   s->b.info.agx3_staging_halfs = 8;
   s->info.agx3_root_reads = HK_ROOT_PROVEN_CS_NO_GROUP_COUNT;
   f->cmd.state.cs.shader = f->cs_api;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_compute_cache_finish(&f->linked);
   list_del(&f->root_cmd_bo.link);
   util_dynarray_fini(&f->cmd.large_bos);
   free(f->cmd.retained_set);
   hk_g17p_cs_cache_free(&f->cmd);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->cs_api);
   free(f->ioto_map);
   free(f->main_map);
   free(f->root_map);
   free(f->cdm_buf);
}

static void
assert_ioto_matches_fresh(const struct test_fixture *f,
                          const struct agx3_ioto_uniform_range *ranges,
                          size_t range_count, uint64_t program_va,
                          const uint8_t *emitted, uint16_t emitted_len,
                          bool patchable)
{
   struct agx3_cdm_direct_template_sources launch_sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                  &launch_sources));
   const struct hk_shader *s = &f->cs_api->variants[0];
   uint8_t base_groups[HK_IOTO_PATCH_MAX_RANGES];
   const uint8_t *groups =
      (!patchable &&
       hk_ioto_compute_compute_base_groups(s, ranges, range_count, base_groups))
         ? base_groups
         : NULL;
   const struct agx3_g17p_compute_program_desc desc = {
      .program_va = program_va,
      .shader_va = f->linked.b.bo->va->addr + f->linked.b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = f->linked.b.size,
      .scratch_size = 0,
      .nr_gprs = f->linked.b.nr_gprs,
      .compiler_d_valid = true,
      .compiler_d = (uint32_t)s->b.info.agx3_staging_halfs * 2,
      .launch_sources = launch_sources,
      .ldshdr_f1 = AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
      .patchable = patchable,
      .base_groups = groups,
   };
   struct agx3_g17p_compute_program *fresh = calloc(1, sizeof(*fresh));
   CHECK(fresh != NULL);
   CHECK(agx3_g17p_compute_program_generate(AGX_CHIP_G17P, &desc, fresh));
   CHECK(fresh->length == emitted_len);
   CHECK(memcmp(fresh->bytes, emitted, emitted_len) == 0);
   free(fresh);
}

static void
set_desc_buffer_offset(struct test_fixture *f, uint32_t set, uint64_t base,
                       VkDeviceSize offset)
{
   f->cmd.state.descriptor_buffers[0] = base;
   const uint32_t buf_idx = 0;
   const VkSetDescriptorBufferOffsetsInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = vk_pipeline_layout_to_handle(&f->pl),
      .firstSet = set,
      .setCount = 1,
      .pBufferIndices = &buf_idx,
      .pOffsets = &offset,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(&f->cmd), &info);
}

static void
test_slice_bypass_set_and_push_rebinds(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   /* Slice-bypass shader with 2 descriptor sets, indexed sampler heap, 16 B
    * push DMA span, and 16 B set-0 DMA span. */
   s->info.agx3_uses_root = false;
   s->info.agx3_indexed_sampler_valid = true;
   s->info.agx3_root_uniform = 8;
   s->info.set_count = 2;
   s->root_descriptor_size = hk_root_descriptor_offset(push) + 32;
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = false;
   s->b.info.agx3_uniform_dma_count = 2;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = s->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 32,
      .halfs = 8,
   };
   s->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = s->info.agx3_root_uniform + 4, /* set 0 */
      .offset_B = 32,
      .dest = 48,
      .halfs = 8,
   };

   const uint64_t db_base = UINT64_C(0x80000000);
   set_desc_buffer_offset(&f, 0, db_base, 0x100);
   set_desc_buffer_offset(&f, 1, db_base, 0x200);
   const uint32_t pc0[4] = {1, 2, 3, 4};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), pc0);

   /* Arming dispatch through full native path. */
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
   CHECK(fast->valid);
   CHECK(fast->push_bypass_ready);
   CHECK(fast->sets_slice_bypass);
   CHECK(fast->desc_rebind_ready);
   CHECK(fast->sets_slice_size_B == 24); /* 8 * (1 + 2 sets) */
   CHECK(fast->root0_reloc_count > 0);
   CHECK(fast->ioto_reloc_count > 0);
   CHECK(fast->set_reloc_count > 0);
   const uint64_t arm_push_va = fast->last_push_va;
   CHECK(arm_push_va != 0);

   /* 1a. Descriptor-buffer offset rebind only: zero root upload, 24 B sets
    *     slice upload, zero push upload, exact byte-for-byte Ioto match. */
   set_desc_buffer_offset(&f, 0, db_base, 0x400);
   const uint32_t root_off_before = cmd->uploader.root.offset;
   const uint32_t main_off_before = cmd->uploader.main.offset;
   const uint32_t ioto_before = cmd->ioto.cursor;
   const uint8_t *cs_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
   CHECK((uint8_t *)f.cs.current - cs_before == 40);
   CHECK(cmd->uploader.root.offset == root_off_before);
   CHECK(cmd->uploader.main.offset - align(main_off_before, 8) == 24);
   CHECK(fast->last_push_va == arm_push_va);
   const uint64_t sets_va1 = fast->last_root_ptr;
   uint64_t uploaded_sets[3];
   memcpy(uploaded_sets, f.main_map + (sets_va1 - f.main_va.addr),
          sizeof(uploaded_sets));
   CHECK(uploaded_sets[0] == sets_va1);
   CHECK(uploaded_sets[1] == db_base + 0x400);
   CHECK(uploaded_sets[2] == db_base + 0x200);
   const uint32_t ioto_off1 =
      (ioto_before + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   CHECK(fast->program_va == f.arena_va.addr + ioto_off1);
   const struct agx3_ioto_uniform_range expect_r1[4] = {
      {.start_halfs = 8, .size_halfs = 12, .address = sets_va1},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32, .size_halfs = 8, .address = arm_push_va},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x400 + 32},
   };
   assert_ioto_matches_fresh(&f, expect_r1, 4, fast->program_va,
                             f.ioto_map + ioto_off1, fast->ioto_length, false);

   /* 1b. Push-only update AFTER descriptor rebind must preserve sets_va1 and
    *     the rebound set-0 DMA address while uploading only 16 B push slice. */
   const uint32_t pc1[4] = {10, 20, 30, 40};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
   const uint32_t main_off_1b = cmd->uploader.main.offset;
   const uint32_t ioto_1b = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
   CHECK(cmd->uploader.root.offset == root_off_before);
   CHECK(cmd->uploader.main.offset - align(main_off_1b, 4) == 16);
   CHECK(fast->last_root_ptr == sets_va1);
   CHECK(fast->last_push_va != arm_push_va);
   const uint32_t ioto_off_1b =
      (ioto_1b + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const struct agx3_ioto_uniform_range expect_r1b[4] = {
      {.start_halfs = 8, .size_halfs = 12, .address = sets_va1},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32, .size_halfs = 8, .address = fast->last_push_va},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x400 + 32},
   };
   assert_ioto_matches_fresh(&f, expect_r1b, 4, fast->program_va,
                             f.ioto_map + ioto_off_1b, fast->ioto_length,
                             false);

   /* 1c. Simultaneous descriptor rebind + push update + 2D grid change:
    *     single contiguous 40 B upload (24 B sets + 16 B push). */
   set_desc_buffer_offset(&f, 0, db_base, 0x800);
   set_desc_buffer_offset(&f, 1, db_base, 0x900);
   const uint32_t pc2[4] = {100, 200, 300, 400};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), pc2);
   const uint32_t main_off_1c = cmd->uploader.main.offset;
   const uint32_t ioto_1c = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 6, 3, 1));
   CHECK(cmd->uploader.root.offset == root_off_before);
   CHECK(cmd->uploader.main.offset - align(main_off_1c, 8) == 40);
   CHECK(fast->last_groups[0] == 6 && fast->last_groups[1] == 3);
   CHECK(fast->last_global[0] == 384 && fast->last_global[1] == 3);
   CHECK(fast->last_push_va == fast->last_root_ptr + 24);
   const uint32_t ioto_off_1c =
      (ioto_1c + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const struct agx3_ioto_uniform_range expect_r1c[4] = {
      {.start_halfs = 8, .size_halfs = 12, .address = fast->last_root_ptr},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32, .size_halfs = 8, .address = fast->last_push_va},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x800 + 32},
   };
   assert_ioto_matches_fresh(&f, expect_r1c, 4, fast->program_va,
                             f.ioto_map + ioto_off_1c, fast->ioto_length,
                             false);

   /* 1d. Unbound (NULL) set 0 patches set-DMA to AGX_ZERO_PAGE_ADDRESS. */
   desc->root.sets[0] = 0;
   desc->generation++;
   desc->non_push_generation++;
   const uint32_t ioto_1d = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 6, 3, 1));
   const uint32_t ioto_off_1d =
      (ioto_1d + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const struct agx3_ioto_uniform_range expect_r1d[4] = {
      {.start_halfs = 8, .size_halfs = 12, .address = fast->last_root_ptr},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32, .size_halfs = 8, .address = fast->last_push_va},
      {.start_halfs = 48, .size_halfs = 8, .address = AGX_ZERO_PAGE_ADDRESS},
   };
   assert_ioto_matches_fresh(&f, expect_r1d, 4, fast->program_va,
                             f.ioto_map + ioto_off_1d, fast->ioto_length,
                             false);

   /* 1e. Misaligned set address declines cleanly with zero mutation. */
   desc->root.sets[0] = UINT64_C(0x80000402);
   desc->generation++;
   desc->non_push_generation++;
   const uint8_t *cs_mis = f.cs.current;
   const uint32_t main_mis = cmd->uploader.main.offset;
   const uint32_t ioto_mis = cmd->ioto.cursor;
   CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 6, 3, 1));
   CHECK(f.cs.current == cs_mis && cmd->uploader.main.offset == main_mis &&
         cmd->ioto.cursor == ioto_mis);

   fixture_fini(&f);
   printf("PASS test_slice_bypass_set_and_push_rebinds\n");
}

static void
test_general_root_dynbuf_and_set_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   /* General-root shader (uses_root_uniform = true, e.g. dynamic buffers) with
    * 1 descriptor set + set-0 DMA span. */
   s->info.agx3_uses_root = true;
   s->info.agx3_root_uniform = 0;
   s->info.set_count = 1;
   s->root_descriptor_size = hk_root_descriptor_offset(dynamic_buffers) + 32;
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = true;
   s->b.info.agx3_uniform_dma_count = 1;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = 4, /* set 0 */
      .offset_B = 16,
      .dest = 24,
      .halfs = 8,
   };

   desc->root.sets[0] = UINT64_C(0x81000000);
   desc->dynamic_buffer_end = 1;
   desc->root.dynamic_buffers[0] =
      (struct hk_buffer_address){.base_addr = UINT64_C(0x90000000), .size = 256};

   hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
   struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
   CHECK(fast->valid);
   CHECK(!fast->push_bypass_ready && !fast->sets_slice_bypass);
   CHECK(fast->root_inline_ioto);
   CHECK(fast->desc_rebind_ready);
   CHECK(fast->ioto_reloc_count > 0 && fast->set_reloc_count > 0);

   /* Rebind set 0 + dynamic buffer address: inline root upload + patch. */
   desc->root.sets[0] = UINT64_C(0x82000000);
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x90001000);
   desc->generation++;
   desc->non_push_generation++;
   const uint32_t root_before = cmd->uploader.root.offset;
   const uint32_t ioto_before = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
   CHECK(cmd->uploader.root.offset > root_before);
   CHECK(fast->last_root_ptr == desc->uploaded_root.gpu);
   const uint32_t ioto_off =
      (ioto_before + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const struct agx3_ioto_uniform_range expect_r[2] = {
      {.start_halfs = 0, .size_halfs = 8, .address = fast->last_root_ptr},
      {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x82000000) + 16},
   };
   assert_ioto_matches_fresh(&f, expect_r, 2, fast->program_va,
                             f.ioto_map + ioto_off, fast->ioto_length, false);

   /* Verify short_mask overflow declines cleanly without mutating state when a
    * non-patchable loader encoded hi==0 as short LDIMM and set 0 moves >= 128<<32. */
   desc->root.sets[0] = UINT64_C(0x10082000000);
   desc->generation++;
   desc->non_push_generation++;
   const uint8_t *cs_hi = f.cs.current;
   const uint32_t ioto_hi = cmd->ioto.cursor;
   CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
   CHECK(f.cs.current == cs_hi && cmd->ioto.cursor == ioto_hi);

   /* Verify uploaded root carries the new dynamic buffer address. */
   struct hk_buffer_address uploaded_dyn;
   memcpy(&uploaded_dyn,
          (const uint8_t *)desc->uploaded_root.cpu +
             hk_root_descriptor_offset(dynamic_buffers),
          sizeof(uploaded_dyn));
   CHECK(uploaded_dyn.base_addr == UINT64_C(0x90001000));

   fixture_fini(&f);
   printf("PASS test_general_root_dynbuf_and_set_rebind\n");
}

static void
test_barriered_g17p_cs_cache_desc_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   s->info.agx3_uses_root = true;
   s->info.agx3_root_uniform = 0;
   s->info.set_count = 1;
   s->root_descriptor_size = hk_root_descriptor_offset(push);
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = true;
   s->b.info.agx3_uniform_dma_count = 1;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = 4, /* set 0 */
      .offset_B = 64,
      .dest = 24,
      .halfs = 8,
   };

   /* Start with set 0 close to root so initial loader may share bases. */
   desc->root.sets[0] = f.root_va.addr + 0x1000;
   hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
   CHECK(hk_g17p_cs_cache_mru(cmd)->valid);
   CHECK(hk_g17p_cs_cache_mru(cmd)->set_range_mask != 0);

   /* Break direct fast path (simulating a CDM barrier between dispatches) and
    * rebind set 0 to a distant address. */
   f.cs.weak_barrier_end = NULL;
   desc->root.sets[0] = UINT64_C(0x98000000);
   desc->generation++;
   desc->non_push_generation++;
   hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
   CHECK(hk_g17p_cs_cache_mru(cmd)->valid);
   CHECK(hk_g17p_cs_cache_mru(cmd)->non_push_generation == desc->non_push_generation);
   const void *promoted_loader = hk_g17p_cs_cache_mru(cmd)->loader;

   /* Subsequent barriered rebinds reuse the cached independent loader directly. */
   f.cs.weak_barrier_end = NULL;
   desc->root.sets[0] = UINT64_C(0x9a000000);
   desc->generation++;
   desc->non_push_generation++;
   hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
   CHECK(hk_g17p_cs_cache_mru(cmd)->valid);
   CHECK(hk_g17p_cs_cache_mru(cmd)->loader == promoted_loader);
   CHECK(hk_g17p_cs_cache_mru(cmd)->non_push_generation == desc->non_push_generation);
   const struct agx3_ioto_uniform_range expect_r[2] = {
      {.start_halfs = 0, .size_halfs = 8, .address = desc->uploaded_root.gpu},
      {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x9a000000) + 64},
   };
   assert_ioto_matches_fresh(&f, expect_r, 2,
                             hk_g17p_cs_cache_mru(cmd)->launch.program_va,
                             hk_g17p_cs_cache_mru(cmd)->program_bytes,
                             hk_g17p_cs_cache_mru(cmd)->program_length, false);

   fixture_fini(&f);
   printf("PASS test_barriered_g17p_cs_cache_desc_rebind\n");
}

static void
test_declines_rollback_and_zero_range(void)
{
   /* 4a. Full-coverage AGX3_UNIFORM_DMA_BUFFER uses g17p_cs_cache inline
    *     range patching (buffer_range_mask) while declining fast-inline
    *     desc_rebind; partial/OOB coverage falls back cleanly. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 0;
      s->root_descriptor_size = hk_root_descriptor_offset(dynamic_buffers) + 32;
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;
      s->b.info.agx3_uniform_dma_count = 1;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = 0,
         .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
         .offset_B = 0,
         .dest = 16,
         .halfs = 8,
      };
      desc->dynamic_buffer_end = 1;
      desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
         .base_addr = UINT64_C(0x88000000), .size = 256};

      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(!hk_g17p_cs_cache_mru(cmd)->has_non_fast_dma);
      CHECK(hk_g17p_cs_cache_mru(cmd)->buffer_range_mask != 0);
      CHECK(!cmd->g17p_cs_fast.desc_rebind_ready);
      const void *buf_loader = hk_g17p_cs_cache_mru(cmd)->loader;

      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x89000000);
      desc->generation++;
      desc->non_push_generation++;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));

      /* Dispatch through hk_g17p_build_compute_program: reuses cached loader
       * and patches buffer range inline on subsequent rebinds. */
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(hk_g17p_cs_cache_mru(cmd)->valid &&
            !hk_g17p_cs_cache_mru(cmd)->has_non_fast_dma);
      CHECK(hk_g17p_cs_cache_mru(cmd)->buffer_range_mask != 0);
      CHECK(hk_g17p_cs_cache_mru(cmd)->loader == buf_loader);
      CHECK(hk_g17p_cs_cache_mru(cmd)->ranges[1].address == UINT64_C(0x89000000));

      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x8a000000);
      desc->generation++;
      desc->non_push_generation++;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(hk_g17p_cs_cache_mru(cmd)->valid &&
            hk_g17p_cs_cache_mru(cmd)->loader == buf_loader);
      CHECK(hk_g17p_cs_cache_mru(cmd)->ranges[1].address == UINT64_C(0x8a000000));
      const struct agx3_ioto_uniform_range expect_buf[2] = {
         {.start_halfs = 0,
          .size_halfs = hk_g17p_cs_cache_mru(cmd)->ranges[0].size_halfs,
          .address = desc->uploaded_root.gpu},
         {.start_halfs = 16, .size_halfs = 8, .address = UINT64_C(0x8a000000)},
      };
      assert_ioto_matches_fresh(&f, expect_buf, 2,
                                hk_g17p_cs_cache_mru(cmd)->launch.program_va,
                                hk_g17p_cs_cache_mru(cmd)->program_bytes,
                                hk_g17p_cs_cache_mru(cmd)->program_length, false);

      /* Partial coverage (< 16 B) falls back cleanly to slow split path. */
      desc->root.dynamic_buffers[0].size = 8;
      desc->generation++;
      desc->non_push_generation++;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(hk_g17p_cs_cache_mru(cmd)->valid &&
            hk_g17p_cs_cache_mru(cmd)->has_non_fast_dma);
      CHECK(hk_g17p_cs_cache_mru(cmd)->buffer_range_mask == 0);
      fixture_fini(&f);
   }

   /* 4b. Unallocated push_dirty declines cleanly; allocated push_dirty flushes
    *     inline on fast path; Ioto exhaustion rolls back atomically. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;
      desc->root.sets[0] = UINT64_C(0x83000000);

      hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
      CHECK(cmd->g17p_cs_fast.sets_slice_bypass);
      CHECK(cmd->g17p_cs_fast.desc_rebind_ready);

      desc->root.sets[0] = UINT64_C(0x84000000);
      desc->generation++;
      desc->non_push_generation++;
      desc->push_dirty = 1;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      desc->push_dirty = 0;

      /* Exhaust Ioto arena -> atomic rollback. */
      const uint32_t saved_cursor = cmd->ioto.cursor;
      const uint32_t saved_main = cmd->uploader.main.offset;
      const uint8_t *saved_cs = f.cs.current;
      cmd->ioto.cursor = cmd->ioto.capacity;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      CHECK(f.cs.current == saved_cs && cmd->uploader.main.offset == saved_main);
      CHECK(cmd->g17p_cs_fast.non_push_generation != desc->non_push_generation);
      cmd->ioto.cursor = saved_cursor;

      /* With arena restored, succeeds with 16 B sets slice upload. */
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      CHECK(cmd->uploader.main.offset - align(saved_main, 8) == 16);

      /* Real allocated push descriptor flushes inline on the fast path. */
      struct hk_push_descriptor_set push_set = {0};
      push_set.size = 32;
      push_set.data_dirty = true;
      memset(push_set.data, 0x5a, 32);
      desc->push[0] = &push_set;
      desc->push_active = BITFIELD_BIT(0);
      desc->push_dirty = BITFIELD_BIT(0);
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      CHECK(desc->push_dirty == 0);
      CHECK(desc->root.sets[0] != 0 && desc->root.sets[0] != UINT64_C(0x84000000));
      CHECK(cmd->g17p_cs_fast.non_push_generation == desc->non_push_generation);
      desc->push[0] = NULL;
      fixture_fini(&f);
   }

   /* 4c. Zero-range compute shader: descriptor rebind takes fast path with
    *     zero uploader and zero Ioto bytes. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.set_count = 0;
      s->root_descriptor_size = 8;
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;

      hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_fast.desc_rebind_ready);

      desc->generation++;
      desc->non_push_generation++;
      const uint32_t main_before = cmd->uploader.main.offset;
      const uint32_t root_before = cmd->uploader.root.offset;
      const uint32_t ioto_before = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      CHECK(cmd->uploader.main.offset == main_before);
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      fixture_fini(&f);
   }

   /* 4d. Short-reloc and unaligned-set declines must reject before uploading
    *     roots or touching pool allocators on all three repatch paths. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      /* Case 1: root_inline_ioto with short_mask on ioto_relocs[0]. */
      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push) + 16;
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = true;
      desc->root.sets[0] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_fast.root_inline_ioto);
      CHECK(cmd->g17p_cs_fast.ioto_reloc_count > 0);

      cmd->g17p_cs_fast.ioto_relocs[0].short_mask = 1;
      desc->root.sets[0] = UINT64_C(0x84000000);
      desc->generation++;
      desc->non_push_generation++;
      const uint32_t root_before = cmd->uploader.root.offset;
      const uint64_t up_gen_before = desc->uploaded_root_generation;
      const uint32_t ioto_before = cmd->ioto.cursor;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(desc->uploaded_root_generation == up_gen_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      fixture_fini(&f);
   }
   {
      /* Case 2: combined sets_slice_bypass with short_mask when !up_fast. */
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;
      desc->root.sets[0] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_fast.sets_slice_bypass);
      CHECK(cmd->g17p_cs_fast.root0_reloc_count > 0);

      cmd->g17p_cs_fast.root0_relocs[0].short_mask = 1;
      cmd->uploader.main.offset = cmd->uploader.main.capacity;
      desc->root.sets[0] = UINT64_C(0x84000000);
      desc->generation++;
      desc->non_push_generation++;
      const uint32_t ioto_before = cmd->ioto.cursor;
      const uint32_t root_before = cmd->uploader.root.offset;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(cmd->uploader.main.offset == cmd->uploader.main.capacity);
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      fixture_fini(&f);
   }
   {
      /* Case 3: cached-range root_patch_ready with unaligned set address. */
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = true;
      s->b.info.agx3_uniform_dma_count = 1;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 4, /* set 0 */
         .offset_B = 16,
         .dest = 32,
         .halfs = 8,
      };
      desc->root.sets[0] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid && hk_g17p_cs_cache_mru(cmd)->valid);
      /* Force the cached-range root_patch_ready path. */
      cmd->g17p_cs_fast.root_inline_ioto = false;
      cmd->g17p_cs_fast.push_bypass_ready = false;
      cmd->g17p_cs_fast.sets_slice_bypass = false;
      cmd->g17p_cs_fast.set_reloc_count = 0;
      cmd->g17p_cs_fast.root_patch_ready = true;
      cmd->g17p_cs_fast.desc_rebind_ready = true;

      desc->root.sets[0] = UINT64_C(0x84000001); /* unaligned -> must decline */
      desc->generation++;
      desc->non_push_generation++;
      const uint32_t root_before = cmd->uploader.root.offset;
      const uint64_t up_gen_before = desc->uploaded_root_generation;
      const uint32_t ioto_before = cmd->ioto.cursor;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(desc->uploaded_root_generation == up_gen_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      fixture_fini(&f);
   }

   /* 4e. Aliased set-DMA ranges: binding the same descriptor memory to two
    *     slots must keep them coupled under a shared leader so rebinding only
    *     one slot cannot silently read the other slot's descriptors in either
    *     the fast rebind path or cached-loader reuse. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 2;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = true;
      s->b.info.agx3_uniform_dma_count = 2;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 4, /* set 0 */
         .offset_B = 16,
         .dest = 24,
         .halfs = 8,
      };
      s->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 8, /* set 1 */
         .offset_B = 16,
         .dest = 40,
         .halfs = 8,
      };

      /* Bind the exact same descriptor memory to both set 0 and set 1: with
       * per-set base_groups and relocation range_index tagging, set 0 and set 1
       * stay in distinct base groups and never alias even at identical Draw-1
       * addresses, so fast set rebinding is immediately armed and patches only
       * the rebound set. */
      desc->root.sets[0] = UINT64_C(0x83000000);
      desc->root.sets[1] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(hk_g17p_cs_cache_mru(cmd)->valid);
      const void *initial_loader = hk_g17p_cs_cache_mru(cmd)->loader;
      CHECK(initial_loader != NULL);
      CHECK(cmd->g17p_cs_fast.desc_rebind_ready);

      /* Rebind only set 1: fast path succeeds directly, keeping set 0 at
       * 0x83000010 and patching set 1 to 0x84000010 byte-identically. */
      desc->root.sets[1] = UINT64_C(0x84000000);
      desc->generation++;
      desc->non_push_generation++;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      const uint16_t root_halfs = hk_g17p_cs_cache_mru(cmd)->ranges[0].size_halfs;
      const uint32_t fast_off0 =
         (uint32_t)(cmd->g17p_cs_fast.program_va - f.arena_va.addr);
      const struct agx3_ioto_uniform_range expect_unaliased[3] = {
         {.start_halfs = 0, .size_halfs = root_halfs, .address = desc->uploaded_root.gpu},
         {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x83000000) + 16},
         {.start_halfs = 40, .size_halfs = 8, .address = UINT64_C(0x84000000) + 16},
      };
      assert_ioto_matches_fresh(&f, expect_unaliased, 3,
                                cmd->g17p_cs_fast.program_va,
                                f.ioto_map + fast_off0,
                                cmd->g17p_cs_fast.ioto_length, false);

      /* Rebinding set 1 again continues reusing the exact same loader. */
      desc->root.sets[1] = UINT64_C(0x85000000);
      desc->generation++;
      desc->non_push_generation++;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(hk_g17p_cs_cache_mru(cmd)->loader == initial_loader);
      const uint32_t fast_off =
         (uint32_t)(cmd->g17p_cs_fast.program_va - f.arena_va.addr);
      const struct agx3_ioto_uniform_range expect_rebound[3] = {
         {.start_halfs = 0, .size_halfs = root_halfs, .address = desc->uploaded_root.gpu},
         {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x83000000) + 16},
         {.start_halfs = 40, .size_halfs = 8, .address = UINT64_C(0x85000000) + 16},
      };
      assert_ioto_matches_fresh(&f, expect_rebound, 3,
                                cmd->g17p_cs_fast.program_va,
                                f.ioto_map + fast_off,
                                cmd->g17p_cs_fast.ioto_length, false);
      fixture_fini(&f);
   }

   /* 9. Scoped min_lod fast compute dispatch preservation: fast path stays
    * active when the shader's un-emulated min_lod candidate mask does not
    * intersect pdev->min_lod_emulation_mask (both for non-matching base
    * shaders and already-covering partial twins), and declines immediately
    * when a matching class bit appears. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_api_shader *api = cmd->state.cs.shader;
      const uint32_t bit_2d =
         HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);
      const uint32_t bit_cube =
         HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_CUBE, HK_MIN_LOD_TYPE_FLOAT);

      /* Prime fast direct dispatch state cleanly. */
      hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid);

      /* Simulate a shader with min_lod_source whose un-emulated candidate is
       * CUBE while device min_lod_emulation_mask only has 2D. */
      int dummy_source = 0;
      api->min_lod_source = (struct hk_border_source *)&dummy_source;
      api->min_lod_candidate_mask = bit_cube;
      api->min_lod_emulated_mask = 0;
      cmd->g17p_cs_fast.has_twin_sources = true;
      p_atomic_set(&f.pdev.min_lod_emulation_mask, bit_2d);
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));

      /* Partial twin covering 2D with un-emulated CUBE also stays fast while
       * only 2D is active. */
      api->min_lod_candidate_mask = bit_2d | bit_cube;
      api->min_lod_emulated_mask = bit_2d;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));

      /* Once CUBE appears, fast dispatch must decline to allow twin refresh. */
      p_atomic_set(&f.pdev.min_lod_emulation_mask, bit_2d | bit_cube);
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));

      api->min_lod_source = NULL;
      api->min_lod_candidate_mask = 0;
      api->min_lod_emulated_mask = 0;
      p_atomic_set(&f.pdev.min_lod_emulation_mask, 0);
      fixture_fini(&f);
   }

   printf("PASS test_declines_rollback_and_zero_range\n");
}

/* The ways to write the root for a dispatch that launches nothing. */
enum empty_dispatch {
   EMPTY_ZERO_BASE,     /* the same pipeline, a base group, no groups */
   EMPTY_ZERO_PIPELINE, /* another pipeline, no groups */
   EMPTY_SHADER,        /* another pipeline, whose shader is empty */
   EMPTY_SELF_COPY,     /* another pipeline, which copies a buffer to itself */
   EMPTY_DISPATCH_COUNT,
};

static bool
test_empty_dispatch_root(enum agx_chip chip, bool root_dma,
                         enum empty_dispatch empty, bool rebind_set)
{
   struct test_fixture f;
   fixture_init(&f);
   f.pdev.dev.chip = chip;
   f.dev.dev.chip = chip;
   /* G15 has the fast path only with this launch. */
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   /* A shader that reads its group count and base group, either through the
    * root pointer or with DMA from the root, next to push constants. */
   s->info.agx3_root_reads = 0;
   s->info.agx3_uses_root = !root_dma;
   s->info.agx3_root_uniform = 0;
   s->info.set_count = 1;
   s->root_descriptor_size = hk_root_descriptor_offset(push) + 32;
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = !root_dma;
   if (root_dma) {
      s->b.info.agx3_uniform_dma_count = 2;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = s->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 32,
         .halfs = 8,
      };
      s->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = s->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(cs.group_count_addr),
         .dest = 48,
         .halfs = 8,
      };
   }

   const size_t api_size = sizeof(*f.cs_api) + sizeof(f.cs_api->variants[0]);
   struct hk_api_shader *other = malloc(api_size);
   CHECK(other != NULL);
   memcpy(other, f.cs_api, api_size);
   if (empty == EMPTY_SHADER)
      other->variants[0].b.info.stats.instrs = 1;

   desc->root.sets[0] = UINT64_C(0x81000000);
   uint32_t push[4] = {512, 2, 3, 4};

   /* A shader that copies push[0] words from binding 0 to binding 1, which are
    * the same buffer. Only the driver finds that out, so it needs a vec4
    * alternate of the shader and the CPU side of the descriptor set. */
   const struct hk_storage_backing buffer = {
      .address = UINT64_C(0x90000000), .size = 4096, .handle = 1};
   struct hk_storage_backing backings[2] = {buffer, buffer};
   struct hk_descriptor_set set = {.addr = desc->root.sets[0],
                                   .storage_backings = backings};
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + 2 * sizeof(layout->binding[0]));
   CHECK(layout != NULL);
   if (empty == EMPTY_SELF_COPY) {
      other->identity_copy4 = s;
      other->identity_copy4_info = (struct hk_identity_copy4){
         .kind = HK_IDENTITY_COPY4_LINEAR_COPY,
         .src_count = 1,
         .src_binding = 0,
         .dst_binding = 1,
         .push_bytes = sizeof(push),
         .local = {64, 1, 1},
      };
      layout->binding_count = 2;
      for (unsigned i = 0; i < 2; ++i) {
         layout->binding[i] = (struct hk_descriptor_set_binding_layout){
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .stage_flags = VK_SHADER_STAGE_COMPUTE_BIT,
            .array_size = 1,
            .stride = sizeof(struct hk_storage_buffer_address),
         };
      }
      set.layout = layout;
      desc->sets[0] = &set;
   }

   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
   hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
   CHECK(cmd->g17p_cs_fast.valid);
   CHECK(!cmd->g17p_cs_fast.no_group_count);
   CHECK(cmd->g17p_cs_fast.desc_rebind_ready);
   CHECK(cmd->g17p_cs_fast.root_inline_ioto == !root_dma);
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));

   const uint8_t *current = f.cs.current;
   switch (empty) {
   case EMPTY_ZERO_BASE:
      hk_CmdDispatchBase(cb, 5, 0, 0, 0, 1, 1);
      break;
   case EMPTY_ZERO_PIPELINE:
      hk_cmd_bind_compute_shader(cmd, other);
      hk_CmdDispatchBase(cb, 0, 0, 0, 0, 1, 1);
      break;
   case EMPTY_SHADER:
      hk_cmd_bind_compute_shader(cmd, other);
      hk_CmdDispatchBase(cb, 5, 0, 0, 3, 1, 1);
      break;
   case EMPTY_SELF_COPY:
      hk_cmd_bind_compute_shader(cmd, other);
      hk_CmdDispatchBase(cb, 0, 0, 0, push[0] / 64, 1, 1);
      break;
   default:
      UNREACHABLE("invalid empty dispatch");
   }
   hk_cmd_bind_compute_shader(cmd, f.cs_api);
   CHECK(f.cs.current == current);

   /* Either change makes the next launch take a new root. */
   if (rebind_set) {
      desc->root.sets[0] = UINT64_C(0x82000000);
      desc->generation++;
      desc->non_push_generation++;
   } else {
      push[0] = 10;
      hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
   }
   hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK((uint8_t *)f.cs.current > current);

   /* The launch loads its uniforms from the root in fast->last_root_ptr. */
   const struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
   CHECK(fast->valid);
   uint32_t launch[11];
   memcpy(launch, (uint8_t *)f.cs.current - sizeof(launch), sizeof(launch));
   CHECK(launch[2] == (uint32_t)(fast->program_va >> 6));
   CHECK(launch[4] == 128 && launch[5] == 1 && launch[6] == 1);

   struct hk_root_descriptor_table root;
   memset(&root, 0xff, sizeof(root));
   memcpy(&root, f.root_map + (fast->last_root_ptr - f.root_va.addr),
          s->root_descriptor_size);
   uint32_t groups[3];
   memcpy(groups, f.main_map + (root.cs.group_count_addr - f.main_va.addr),
          sizeof(groups));
   const bool ok = !root.cs.base_group[0] && !root.cs.base_group[1] &&
                   !root.cs.base_group[2] && groups[0] == 2 &&
                   groups[1] == 1 && groups[2] == 1;
   if (!ok) {
      fprintf(stderr,
              "FAIL chip %u, root %s, empty dispatch %u, new %s: launched "
              "with base group %u,%u,%u and group count %u,%u,%u\n",
              chip, root_dma ? "DMA" : "pointer", empty,
              rebind_set ? "set" : "push constants", root.cs.base_group[0],
              root.cs.base_group[1], root.cs.base_group[2], groups[0],
              groups[1], groups[2]);
   }
   CHECK(root.sets[0] == desc->root.sets[0]);
   if (root_dma) {
      /* The launch can load the push constants from an upload of their own. */
      const uint8_t *launch_push =
         fast->last_push_va >= f.root_va.addr
            ? f.root_map + (fast->last_push_va - f.root_va.addr)
            : f.main_map + (fast->last_push_va - f.main_va.addr);
      CHECK(!memcmp(launch_push, push, sizeof(push)));
   } else {
      CHECK(!memcmp(root.push, push, sizeof(push)));
   }

   free(layout);
   free(other);
   fixture_fini(&f);
   return ok;
}

static void
test_empty_dispatch_roots(void)
{
   /* Every chip that has the fast path. */
   static const enum agx_chip chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G, AGX_CHIP_G17P,
   };
   unsigned failed = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned empty = 0; empty < EMPTY_DISPATCH_COUNT; ++empty) {
         for (unsigned i = 0; i < 4; ++i)
            failed += !test_empty_dispatch_root(chips[c], i & 1, empty, i & 2);
      }
   }
   CHECK(!failed);
   printf("PASS test_empty_dispatch_roots\n");
}

static void
test_g17p_cs_cache_history_safety(void)
{
   /* 5a. hk_agx3_fast_direct_dispatch_repatch_root() must never resurrect a
    *     stale or wrong-kind g17p_cs_history[] entry when g17p_cs_cache was
    *     invalidated, and must reject a mismatched kind/non_push_generation
    *     in g17p_cs_cache itself without mutating root/ioto/cs state. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = true;
      s->b.info.agx3_uniform_dma_count = 1;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 4, /* set 0 */
         .offset_B = 16,
         .dest = 32,
         .halfs = 8,
      };
      desc->root.sets[0] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid && hk_g17p_cs_cache_mru(cmd)->valid);

      /* Save an older cache snapshot (different set address + older generation)
       * in history slot 1, then advance to a new descriptor set. */
      struct hk_g17p_compute_launch_cache stale = *hk_g17p_cs_cache_mru(cmd);
      desc->root.sets[0] = UINT64_C(0x85000000);
      desc->generation++;
      desc->non_push_generation++;
      f.cs.weak_barrier_end = NULL;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid && hk_g17p_cs_cache_mru(cmd)->valid);
      CHECK(cmd->g17p_cs_fast.non_push_generation == desc->non_push_generation);

      /* Force the root_patch_ready path with MRU g17p_cs_cache invalidated while
       * the stale older-generation entry sits in history slot 1. A
       * push-only update (non_push_changed == false) must decline rather than
       * promoting stale (which still holds set 0 = 0x83000000). */
      cmd->g17p_cs_fast.root_inline_ioto = false;
      cmd->g17p_cs_fast.push_bypass_ready = false;
      cmd->g17p_cs_fast.sets_slice_bypass = false;
      cmd->g17p_cs_fast.set_reloc_count = 0;
      cmd->g17p_cs_fast.root_patch_ready = true;
      cmd->g17p_cs_fast.desc_rebind_ready = true;
      hk_g17p_cs_cache_ensure_order(cmd);
      cmd->g17p_cs_cache_extra =
         calloc(HK_G17P_CS_CACHE_SLOTS - 1u, sizeof(*cmd->g17p_cs_cache_extra));
      CHECK(cmd->g17p_cs_cache_extra != NULL);
      hk_g17p_cs_cache_mru(cmd)->valid = false;
      *hk_g17p_cs_cache_slot(cmd, cmd->g17p_cs_order[1]) = stale;
      desc->generation++; /* push-only change -> non_push_changed == false */

      const uint32_t root_before = cmd->uploader.root.offset;
      const uint32_t ioto_before = cmd->ioto.cursor;
      const uint8_t *cs_before = f.cs.current;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(!hk_g17p_cs_cache_mru(cmd)->valid);
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      CHECK(f.cs.current == cs_before);

      /* Also reject a mismatched non_push_generation or wrong kind directly in
       * MRU g17p_cs_cache. */
      *hk_g17p_cs_cache_mru(cmd) = stale;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      CHECK(f.cs.current == cs_before);

      hk_g17p_cs_cache_mru(cmd)->non_push_generation = cmd->g17p_cs_fast.non_push_generation;
      hk_g17p_cs_cache_mru(cmd)->kind = AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_INDIRECT_ADD3;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      CHECK(f.cs.current == cs_before);

      fixture_fini(&f);
   }

   /* 5b. Alternating shaders A -> B -> A promote A from g17p_cs_history[] in
    *     hk_g17p_build_compute_program(), repatching updated descriptor sets
    *     identically to a fresh IOTO build. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *sA = &f.cs_api->variants[0];

      sA->info.agx3_uses_root = true;
      sA->info.agx3_root_uniform = 0;
      sA->info.set_count = 1;
      sA->root_descriptor_size = hk_root_descriptor_offset(push);
      sA->b.info.agx3_root_uniform_usage_valid = true;
      sA->b.info.agx3_main_uses_root_uniform = true;
      sA->b.info.agx3_uniform_dma_count = 1;
      sA->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 4, /* set 0 */
         .offset_B = 64,
         .dest = 24,
         .halfs = 8,
      };

      /* Second shader B using the same fixture device/BO. */
      const size_t api_sz = sizeof(*f.cs_api) + sizeof(f.cs_api->variants[0]);
      struct hk_api_shader *apiB = calloc(1, api_sz);
      CHECK(apiB != NULL);
      memcpy(apiB, f.cs_api, api_sz);
      struct hk_linked_shader linkedB = f.linked;
      linkedB.g17p_compute_templates = NULL;
      struct hk_shader *sB = &apiB->variants[0];
      sB->only_linked = &linkedB;
      sB->b.info.agx3_uniform_dma_count = 0;

      /* Dispatch A with set 0 close to root, then rebind to a distant address
       * to promote an independent loader. */
      desc->root.sets[0] = f.root_va.addr + 0x1000;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      f.cs.weak_barrier_end = NULL;
      desc->root.sets[0] = UINT64_C(0x98000000);
      desc->generation++;
      desc->non_push_generation++;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      const void *loaderA = hk_g17p_cs_cache_mru(cmd)->loader;
      CHECK(hk_g17p_cs_cache_mru(cmd)->valid && hk_g17p_cs_cache_mru(cmd)->s == sA);
      /* Single-shader compute CB must not allocate extra history slots. */
      CHECK(cmd->g17p_cs_cache_extra == NULL);

      /* Dispatch B -> lazily allocates extra slots and demotes A into slot 1. */
      cmd->state.cs.shader = apiB;
      f.cs.weak_barrier_end = NULL;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_cache_extra != NULL);
      CHECK(hk_g17p_cs_cache_mru(cmd)->valid && hk_g17p_cs_cache_mru(cmd)->s == sB);
      CHECK(hk_g17p_cs_cache_slot(cmd, cmd->g17p_cs_order[1])->valid &&
            hk_g17p_cs_cache_slot(cmd, cmd->g17p_cs_order[1])->s == sA);

      /* Rebind set 0 and dispatch A again -> promotes A from history and
       * repatches set 0 to 0x9b000000 using the cached loader. */
      cmd->state.cs.shader = f.cs_api;
      desc->root.sets[0] = UINT64_C(0x9b000000);
      desc->generation++;
      desc->non_push_generation++;
      f.cs.weak_barrier_end = NULL;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(hk_g17p_cs_cache_mru(cmd)->valid && hk_g17p_cs_cache_mru(cmd)->s == sA);
      CHECK(hk_g17p_cs_cache_mru(cmd)->loader == loaderA);
      CHECK(hk_g17p_cs_cache_mru(cmd)->non_push_generation == desc->non_push_generation);
      const struct agx3_ioto_uniform_range expect_r[2] = {
         {.start_halfs = 0, .size_halfs = 8, .address = desc->uploaded_root.gpu},
         {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x9b000000) + 64},
      };
      assert_ioto_matches_fresh(&f, expect_r, 2,
                                hk_g17p_cs_cache_mru(cmd)->launch.program_va,
                                hk_g17p_cs_cache_mru(cmd)->program_bytes,
                                hk_g17p_cs_cache_mru(cmd)->program_length, false);

      /* 5c. Post-ExecuteCommands compute state invalidation: simulate a
       * secondary replay that populated both A (non_push_generation == 1, set X)
       * and B in g17p_cs_cache, followed by hk_cmd_invalidate_compute_state()
       * resetting non_push_generation to 0. A primary dispatch of A with set Y
       * (advancing non_push_generation back to 1) must NOT reuse stale set X. */
      cmd->used_cs = true;
      hk_cmd_invalidate_compute_state(cmd);
      CHECK(desc->non_push_generation == 0);
      CHECK(!hk_g17p_cs_cache_mru(cmd)->valid);
      for (unsigned pos = 0; pos < HK_G17P_CS_CACHE_SLOTS; ++pos)
         CHECK(!hk_g17p_cs_cache_slot(cmd, cmd->g17p_cs_order[pos])->valid);

      /* Re-populate A (set X, gen 1) then B, invalidate again, then bind A with
       * set Y (gen 1) and verify set Y is emitted byte-identically. */
      cmd->state.cs.shader = f.cs_api;
      desc->root.sets[0] = UINT64_C(0x98000000);
      desc->generation = 1;
      desc->non_push_generation = 1;
      f.cs.weak_barrier_end = NULL;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      cmd->state.cs.shader = apiB;
      f.cs.weak_barrier_end = NULL;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(hk_g17p_cs_cache_slot(cmd, cmd->g17p_cs_order[1])->valid &&
            hk_g17p_cs_cache_slot(cmd, cmd->g17p_cs_order[1])->s == sA &&
            hk_g17p_cs_cache_slot(cmd, cmd->g17p_cs_order[1])->non_push_generation == 1);

      hk_cmd_invalidate_compute_state(cmd);
      cmd->state.cs.shader = f.cs_api;
      desc->root.sets[0] = UINT64_C(0x9c000000);
      desc->generation = 1;
      desc->non_push_generation = 1;
      f.cs.weak_barrier_end = NULL;
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      const struct agx3_ioto_uniform_range expect_y[2] = {
         {.start_halfs = 0, .size_halfs = 8, .address = desc->uploaded_root.gpu},
         {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x9c000000) + 64},
      };
      assert_ioto_matches_fresh(&f, expect_y, 2,
                                hk_g17p_cs_cache_mru(cmd)->launch.program_va,
                                hk_g17p_cs_cache_mru(cmd)->program_bytes,
                                hk_g17p_cs_cache_mru(cmd)->program_length, false);

      hk_g17p_linked_compute_cache_finish(&linkedB);
      free(apiB);
      fixture_fini(&f);
   }

   printf("PASS test_g17p_cs_cache_history_safety\n");
}

int
main(void)
{
   test_slice_bypass_set_and_push_rebinds();
   test_general_root_dynbuf_and_set_rebind();
   test_barriered_g17p_cs_cache_desc_rebind();
   test_declines_rollback_and_zero_range();
   test_empty_dispatch_roots();
   test_g17p_cs_cache_history_safety();
   return 0;
}
