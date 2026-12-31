/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for hk_cmd_buffer_upload_root() / hk_cmd_buffer_upload_compute_root():
 *   1. Cold device-constant tail fields are skipped when root_size <=
 *      offsetof(printf_buffer_address) and populated when root_size exceeds it.
 *   2. Root reuse succeeds when desc->uploaded_root_size >= root_size (both
 *      graphics and compute), preserving desc->uploaded_root_size and
 *      cmd->state.gfx.root_size, maintaining AGX_DBG_VERIFY shadow parity, and
 *      allocating fresh when root_size grows past desc->uploaded_root_size.
 *   3. Trimmed tail upload copies only dynamic_buffer_sizes[0..dynamic_buffer_end)
 *      (leaving unused slots untouched), copies host_unif only when
 *      root_size > offsetof(host_unif), and reuses cleanly without reading
 *      uninitialized dynamic_buffer_sizes[] tail bytes.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct root_upload_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cmd_bo root_bo;
   struct agx_va sampler_va;
   struct agx_bo sampler_bo;
   struct agx_va sparse_va;
   struct agx_bo sparse_bo;
   struct agx_va atomic_va;
   struct agx_bo atomic_bo;
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   struct hk_shader cs_shader;
   uint8_t *root_mem;
};

static void
fixture_init(struct root_upload_fixture *f, uint8_t fill_byte)
{
   memset(f, 0, sizeof(*f));
   const size_t root_mem_size = 64 * 1024;
   f->root_mem = malloc(root_mem_size);
   f->vs_api = calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
   f->fs_api = calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
   CHECK(f->root_mem && f->vs_api && f->fs_api);
   memset(f->root_mem, fill_byte, root_mem_size);

   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.debug = AGX_DBG_PERF;
   f->dev.dev.printf_buffer_address = UINT64_C(0x1111222233330000);
   f->dev.dev.main_heap_base = UINT64_C(0x4444555500000000);
   f->dev.dev.main_heap_size = UINT64_C(0x0000000100000000);

   f->sampler_va.addr = UINT64_C(0x2222333344440000);
   f->sampler_bo.va = &f->sampler_va;
   f->dev.samplers.table.bo = &f->sampler_bo;

   f->sparse_va.addr = UINT64_C(0x3333444455550000);
   f->sparse_bo.va = &f->sparse_va;
   f->dev.physical_sparse_map = &f->sparse_bo;

   f->atomic_va.addr = UINT64_C(0x5555666677770000);
   f->atomic_bo.va = &f->atomic_va;
   f->dev.shared_atomic64_locks = &f->atomic_bo;

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;

   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.streams.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);

   f->root_bo.map = f->root_mem;
   f->root_bo.addr = UINT64_C(0x800000000);
   f->root_bo.size = (uint32_t)root_mem_size;
   list_addtail(&f->root_bo.link, &f->cmd.uploader.root.bos);

   f->cmd.uploader.root.current_bo = &f->root_bo;
   f->cmd.uploader.root.map = f->root_mem;
   f->cmd.uploader.root.base = f->root_bo.addr;
   f->cmd.uploader.root.offset = 0;
   f->cmd.uploader.root.capacity = f->root_bo.size;
   f->cmd.uploader.root.cpu_cached = true;

   f->vs_api->vk.stage = MESA_SHADER_VERTEX;
   f->vs_api->variants[HK_VS_VARIANT_HW].compiled = true;
   f->fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   f->fs_api->variants[0].compiled = true;
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = f->vs_api;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs_api;
}

static void
fixture_fini(struct root_upload_fixture *f)
{
   free(f->vs_api);
   free(f->fs_api);
   free(f->root_mem);
}

static void
set_gfx_root_size(struct root_upload_fixture *f, uint32_t size)
{
   f->vs_api->variants[HK_VS_VARIANT_HW].root_descriptor_size = size;
   f->fs_api->variants[0].root_descriptor_size = size;
}

static void
test_cold_tail_skip_and_head_dirty_range(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0xaa);

   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
   const uint64_t sentinel = UINT64_C(0xdeadbeefcafebabe);
   desc->root.printf_buffer_address = sentinel;
   desc->root.sampler_heap_address = sentinel;
   desc->root.physical_sparse_map = sentinel;
   desc->root.physical_sparse_base = sentinel;
   desc->root.physical_sparse_size = sentinel;
   desc->root.shared_atomic64_locks = sentinel;
   desc->dynamic_buffer_end = 2;
   desc->generation = 1;

   /* root_size <= offsetof(set_dynamic_buffer_start) <= offsetof(printf_buffer_address)
    * with a large unused dynamic_buffers[2..63] gap. */
   const uint32_t small_size =
      (uint32_t)hk_root_descriptor_offset(set_dynamic_buffer_start);
   const uint32_t expected_head_B =
      (uint32_t)(hk_root_descriptor_offset(dynamic_buffers) +
                 desc->dynamic_buffer_end *
                    sizeof(desc->root.dynamic_buffers[0]));
   CHECK(expected_head_B < small_size);
   set_gfx_root_size(&f, small_size);

   const uint64_t gpu1 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu1 != 0);
   /* Cold tail writes were skipped. */
   CHECK(desc->root.printf_buffer_address == sentinel);
   CHECK(desc->root.sampler_heap_address == sentinel);
   CHECK(desc->root.physical_sparse_map == sentinel);
   CHECK(desc->root.physical_sparse_base == sentinel);
   CHECK(desc->root.physical_sparse_size == sentinel);
   CHECK(desc->root.shared_atomic64_locks == sentinel);
   /* Unused dynamic_buffers[2..63] hole in the uploaded buffer was untouched. */
   const uint8_t *up1 = desc->uploaded_root.cpu;
   for (size_t i = expected_head_B; i < small_size; ++i)
      CHECK(up1[i] == 0xaa);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);
   CHECK(f.cmd.state.upload_stats.root_bytes == expected_head_B);

   /* Growing root_size past printf_buffer_address populates all 6 cold fields. */
   const uint32_t full_size = sizeof(struct hk_root_descriptor_table);
   set_gfx_root_size(&f, full_size);
   const uint64_t gpu2 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu2 != 0 && gpu2 != gpu1);
   CHECK(desc->root.printf_buffer_address == f.dev.dev.printf_buffer_address);
   CHECK(desc->root.sampler_heap_address == f.sampler_va.addr);
   CHECK(desc->root.physical_sparse_map == f.sparse_va.addr);
   CHECK(desc->root.physical_sparse_base == f.dev.dev.main_heap_base);
   CHECK(desc->root.physical_sparse_size == f.dev.dev.main_heap_size);
   CHECK(desc->root.shared_atomic64_locks == f.atomic_va.addr);
   CHECK(f.cmd.state.upload_stats.root_uploads == 2);

   fixture_fini(&f);
}

static void
test_relaxed_reuse_smaller_root_size(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0x55);
   f.dev.dev.debug |= AGX_DBG_VERIFY;

   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
   desc->root.sets[0] = UINT64_C(0x100000);
   desc->root.push[0] = 0x42;
   desc->dynamic_buffer_end = 1;
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x200000),
      .size = 256,
   };
   desc->root.dynamic_buffer_sizes[0] = 256;
   desc->generation = 7;

   const uint32_t large_size = sizeof(struct hk_root_descriptor_table);
   const uint32_t medium_size =
      (uint32_t)hk_root_descriptor_offset(set_dynamic_buffer_start);
   const uint32_t small_size = (uint32_t)hk_root_descriptor_offset(push) + 16u;

   set_gfx_root_size(&f, large_size);
   const uint64_t gpu1 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu1 != 0);
   CHECK(desc->uploaded_root_size == large_size);
   CHECK(f.cmd.state.gfx.root_size == large_size);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 0);

   /* Subsequent draw with smaller root_size reuses the larger uploaded root,
    * preserving desc->uploaded_root_size and cmd->state.gfx.root_size. */
   f.cmd.state.gfx.root_fragment_snapshot_cpu = NULL;
   set_gfx_root_size(&f, small_size);
   const uint64_t gpu2 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu2 == gpu1);
   CHECK(desc->uploaded_root_size == large_size);
   CHECK(f.cmd.state.gfx.root_size == large_size);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 1);
   /* AGX_DBG_VERIFY snapshot must match full uploaded_root_size. */
   struct hk_root_fragment_snapshot expected_snap;
   hk_root_fragment_snapshot_store(&expected_snap, desc->uploaded_root.cpu,
                                   large_size);
   CHECK(f.cmd.state.gfx.root_fragment_snapshot_cpu == desc->uploaded_root.cpu);
   CHECK(memcmp(&expected_snap, &f.cmd.state.gfx.root_fragment_snapshot,
                sizeof(expected_snap)) == 0);

   /* Returning to medium or large size still reuses the same root. */
   set_gfx_root_size(&f, medium_size);
   CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         gpu1);
   set_gfx_root_size(&f, large_size);
   CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         gpu1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 3);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);

   /* Compute path: upload a larger root with skip_draw_gap, then reuse with a
    * smaller root_size (including one falling in (cs_end_B, push_off_B]). */
   struct hk_descriptor_state *cs_desc = &f.cmd.state.cs.descriptors;
   cs_desc->root.sets[0] = UINT64_C(0x300000);
   cs_desc->root.cs.constant_data_addr = UINT64_C(0x400000);
   cs_desc->root.push[0] = 0x99;
   cs_desc->generation = 3;

   f.cs_shader.root_descriptor_size =
      (uint32_t)hk_root_descriptor_offset(push) + 32u;
   const uint64_t cs_gpu1 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(cs_gpu1 != 0);
   CHECK(cs_desc->uploaded_root_size == f.cs_shader.root_descriptor_size);

   /* Smaller compute root inside (cs_end_B, push_off_B] must still reuse safely
    * without reading the skipped union.draw gap. */
   const uint32_t cs_gap_size =
      (uint32_t)(hk_root_descriptor_offset(cs) + sizeof(cs_desc->root.cs) + 32u);
   CHECK(cs_gap_size <= hk_root_descriptor_offset(push));
   f.cs_shader.root_descriptor_size = cs_gap_size;
   const uint64_t cs_gpu2 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(cs_gpu2 == cs_gpu1);
   CHECK(cs_desc->uploaded_root_size ==
         hk_root_descriptor_offset(push) + 32u);

   /* Growing compute root_size past uploaded_root_size allocates a fresh root. */
   f.cs_shader.root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   const uint64_t cs_gpu3 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(cs_gpu3 != 0 && cs_gpu3 != cs_gpu1);
   CHECK(cs_desc->uploaded_root_size == sizeof(struct hk_root_descriptor_table));

   fixture_fini(&f);
}

static void
test_trimmed_dynamic_buffer_sizes_and_g16_host_unif(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0xaa);

   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
   desc->dynamic_buffer_end = 2;
   desc->generation = 11;
   desc->root.dynamic_buffer_sizes[0] = UINT64_C(0x11110000);
   desc->root.dynamic_buffer_sizes[1] = UINT64_C(0x22220000);
   desc->root.dynamic_buffer_sizes[2] = UINT64_C(0x33330000);
   desc->root.dynamic_buffer_sizes[63] = UINT64_C(0x44440000);
   desc->root.host_unif[0] = UINT32_C(0x12345678);

   const size_t dyn_sizes_off = hk_root_descriptor_offset(dynamic_buffer_sizes);
   const size_t g16_off = hk_root_descriptor_offset(host_unif);
   const size_t active_dyn_sizes_end =
      dyn_sizes_off + desc->dynamic_buffer_end * sizeof(uint64_t);

   /* Case 1: root_size == offsetof(host_unif): copies only
    * dynamic_buffer_sizes[0..1], skips [2..63], skips host_unif, and marks
    * dirty only up to active_dyn_sizes_end. */
   set_gfx_root_size(&f, (uint32_t)g16_off);
   const uint64_t gpu1 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu1 != 0);
   const struct hk_root_descriptor_table *up1 = desc->uploaded_root.cpu;
   CHECK(up1->dynamic_buffer_sizes[0] == UINT64_C(0x11110000));
   CHECK(up1->dynamic_buffer_sizes[1] == UINT64_C(0x22220000));
   const uint8_t *up1_bytes = (const uint8_t *)up1;
   for (size_t i = active_dyn_sizes_end; i < g16_off; ++i)
      CHECK(up1_bytes[i] == 0xaa);

   /* Re-uploading with identical state MUST reuse even though
    * dynamic_buffer_sizes[2..63] holds 0xaa sentinel bytes! */
   const uint64_t gpu1_reuse =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu1_reuse == gpu1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 1);

   /* Case 2: full root_size (> offsetof(host_unif)): copies
    * dynamic_buffer_sizes[0..1] AND host_unif, while STILL skipping
    * dynamic_buffer_sizes[2..63]! */
   const uint32_t full_size = sizeof(struct hk_root_descriptor_table);
   set_gfx_root_size(&f, full_size);
   const uint64_t gpu2 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu2 != 0 && gpu2 != gpu1);
   const struct hk_root_descriptor_table *up2 = desc->uploaded_root.cpu;
   const uint8_t *up2_bytes = (const uint8_t *)up2;
   CHECK(up2->dynamic_buffer_sizes[0] == UINT64_C(0x11110000));
   CHECK(up2->dynamic_buffer_sizes[1] == UINT64_C(0x22220000));
   for (size_t i = active_dyn_sizes_end; i < g16_off; ++i)
      CHECK(up2_bytes[i] == 0xaa);
   CHECK(up2->host_unif[0] == UINT32_C(0x12345678));

   /* Re-upload at full size reuses despite 0xaa in dynamic_buffer_sizes[2..63]. */
   CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         gpu2);
   /* Modifying host_unif[0] invalidates reuse and uploads fresh. */
   desc->root.host_unif[0] = UINT32_C(0x87654321);
   const uint64_t gpu3 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu3 != 0 && gpu3 != gpu2);
   CHECK(((const struct hk_root_descriptor_table *)desc->uploaded_root.cpu)
            ->host_unif[0] == UINT32_C(0x87654321));

   fixture_fini(&f);
}

static void
test_compute_full_root_skips_draw_gap(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0xaa);

   struct hk_descriptor_state *cs_desc = &f.cmd.state.cs.descriptors;
   const size_t full_size = sizeof(struct hk_root_descriptor_table);
   const size_t cs_end_B =
      hk_root_descriptor_offset(cs) + sizeof(cs_desc->root.cs);
   const size_t push_off_B = hk_root_descriptor_offset(push);
   const size_t tail_B = hk_root_descriptor_offset(set_dynamic_buffer_start);
   const size_t dyn_sizes_off_B =
      hk_root_descriptor_offset(dynamic_buffer_sizes);
   const size_t g16_off_B = hk_root_descriptor_offset(host_unif);
   CHECK(cs_end_B < push_off_B);
   CHECK(hk_root_descriptor_offset(draw.attrib_base) >= cs_end_B &&
         hk_root_descriptor_offset(draw.attrib_base) +
               sizeof(cs_desc->root.draw.attrib_base[0]) <=
            push_off_B);

   cs_desc->dynamic_buffer_end = 2;
   cs_desc->generation = 5;
   cs_desc->root.sets[0] = UINT64_C(0x10100000);
   cs_desc->root.cs.constant_data_addr = UINT64_C(0x20200000);
   cs_desc->root.cs.rt_stack_addr = UINT64_C(0x30300000);
   cs_desc->root.draw.attrib_base[0] = UINT64_C(0x40400000);
   cs_desc->root.push[0] = 0x5a;
   cs_desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x50500000),
      .size = 128,
   };
   cs_desc->root.dynamic_buffers[1] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x60600000),
      .size = 256,
   };
   cs_desc->root.set_dynamic_buffer_start[0] = 1;
   cs_desc->root.dynamic_buffer_sizes[0] = 128;
   cs_desc->root.dynamic_buffer_sizes[1] = 256;
   cs_desc->root.host_unif[0] = UINT32_C(0xabcdef01);

   const size_t head_B = hk_root_descriptor_offset(dynamic_buffers) +
                         cs_desc->dynamic_buffer_end *
                            sizeof(cs_desc->root.dynamic_buffers[0]);
   const size_t tail_head_end_B =
      dyn_sizes_off_B + cs_desc->dynamic_buffer_end *
                           sizeof(cs_desc->root.dynamic_buffer_sizes[0]);
   const size_t expected_bytes = cs_end_B + (head_B - push_off_B) +
                                 (tail_head_end_B - tail_B) +
                                 (full_size - g16_off_B);

   /* Positive: full-size compute root (> tail_B) skips [cs_end_B, push_off_B),
    * copies cs, push, active dynamic_buffers, and tail, and reports exact
    * root_bytes excluding the draw gap. */
   f.cs_shader.root_descriptor_size = (uint32_t)full_size;
   const uint64_t gpu1 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(gpu1 != 0);
   const struct hk_root_descriptor_table *up1 = cs_desc->uploaded_root.cpu;
   const uint8_t *up1_bytes = (const uint8_t *)up1;
   CHECK(up1->sets[0] == UINT64_C(0x10100000));
   CHECK(up1->cs.constant_data_addr == UINT64_C(0x20200000));
   CHECK(up1->cs.rt_stack_addr == UINT64_C(0x30300000));
   for (size_t i = cs_end_B; i < push_off_B; ++i)
      CHECK(up1_bytes[i] == 0xaa);
   CHECK(up1->push[0] == 0x5a);
   CHECK(up1->dynamic_buffers[0].base_addr == UINT64_C(0x50500000));
   CHECK(up1->dynamic_buffers[1].base_addr == UINT64_C(0x60600000));
   for (size_t i = head_B; i < tail_B; ++i)
      CHECK(up1_bytes[i] == 0xaa);
   CHECK(up1->set_dynamic_buffer_start[0] == 1);
   CHECK(up1->sampler_heap_address == f.sampler_va.addr);
   CHECK(up1->shared_atomic64_locks == f.atomic_va.addr);
   CHECK(up1->dynamic_buffer_sizes[0] == 128);
   CHECK(up1->dynamic_buffer_sizes[1] == 256);
   for (size_t i = tail_head_end_B; i < g16_off_B; ++i)
      CHECK(up1_bytes[i] == 0xaa);
   CHECK(up1->host_unif[0] == UINT32_C(0xabcdef01));
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);
   CHECK(f.cmd.state.upload_stats.root_bytes == expected_bytes);

   /* Mutating the graphics-only draw gap does not break full or narrower
    * compute root reuse. */
   cs_desc->root.draw.attrib_base[0] ^= UINT64_C(0xff00ff00);
   ((uint8_t *)cs_desc->uploaded_root.cpu)[cs_end_B] ^= 0xff;
   CHECK(hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader) == gpu1);
   f.cs_shader.root_descriptor_size = (uint32_t)(cs_end_B + 16u);
   CHECK(hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader) == gpu1);
   f.cs_shader.root_descriptor_size = (uint32_t)(tail_B + 16u);
   CHECK(hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader) == gpu1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 3);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);

   /* Negative 1: mutating any live compute region (cs, push, active dynamic
    * buffers, or tail) invalidates reuse and uploads fresh while still
    * skipping the draw gap. */
   f.cs_shader.root_descriptor_size = (uint32_t)full_size;
   cs_desc->root.cs.rt_stack_addr = UINT64_C(0x30301000);
   const uint64_t gpu2 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(gpu2 != 0 && gpu2 != gpu1);
   const uint8_t *up2_bytes = cs_desc->uploaded_root.cpu;
   for (size_t i = cs_end_B; i < push_off_B; ++i)
      CHECK(up2_bytes[i] == 0xaa);

   cs_desc->root.push[0] = 0xa5;
   const uint64_t gpu3 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(gpu3 != 0 && gpu3 != gpu2);

   cs_desc->root.dynamic_buffers[1].base_addr = UINT64_C(0x60601000);
   const uint64_t gpu4 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(gpu4 != 0 && gpu4 != gpu3);

   cs_desc->root.set_dynamic_buffer_start[0] = 2;
   const uint64_t gpu5 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(gpu5 != 0 && gpu5 != gpu4);

   cs_desc->root.dynamic_buffer_sizes[1] = 512;
   const uint64_t gpu6 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(gpu6 != 0 && gpu6 != gpu5);

   cs_desc->root.host_unif[0] = UINT32_C(0x10203040);
   const uint64_t gpu7 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(gpu7 != 0 && gpu7 != gpu6);

   /* Negative 2: graphics root upload must still copy and compare union.draw
    * fields in [cs_end_B, push_off_B). */
   struct hk_descriptor_state *gfx_desc = &f.cmd.state.gfx.descriptors;
   gfx_desc->generation = 9;
   gfx_desc->root.draw.attrib_base[0] = UINT64_C(0x9988776655440000);
   set_gfx_root_size(&f, (uint32_t)full_size);
   const uint64_t gfx_gpu1 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx_gpu1 != 0);
   CHECK(((const struct hk_root_descriptor_table *)gfx_desc->uploaded_root.cpu)
            ->draw.attrib_base[0] == UINT64_C(0x9988776655440000));

   gfx_desc->root.draw.attrib_base[0] = UINT64_C(0x1122334455660000);
   const uint64_t gfx_gpu2 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx_gpu2 != 0 && gfx_gpu2 != gfx_gpu1);
   CHECK(((const struct hk_root_descriptor_table *)gfx_desc->uploaded_root.cpu)
            ->draw.attrib_base[0] == UINT64_C(0x1122334455660000));

   fixture_fini(&f);
}

static void
test_root_upload_8_entry_lru_and_invalidation(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0x77);
   f.dev.dev.debug |= AGX_DBG_VERIFY;

   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
   const uint32_t push_size = (uint32_t)hk_root_descriptor_offset(push) + 32u;
   set_gfx_root_size(&f, push_size);
   desc->root.sets[0] = UINT64_C(0x100000);

   /* 1. Upload 8 distinct push-constant roots (simulating hk_push_constants_raw
    * advancing both generation and root_value_gen). */
   uint64_t gpus[9] = {0};
   for (unsigned i = 0; i < 8; ++i) {
      const uint32_t val = 0x1000u + i;
      memcpy(desc->root.push, &val, sizeof(val));
      desc->generation++;
      desc->root_value_gen++;
      gpus[i] =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpus[i] != 0);
      for (unsigned j = 0; j < i; ++j)
         CHECK(gpus[i] != gpus[j]);
   }
   CHECK(f.cmd.state.upload_stats.root_uploads == 8);
   CHECK(f.cmd.state.upload_stats.root_reuses == 0);
   CHECK(desc->root_history_count == HK_ROOT_UPLOAD_HISTORY_SLOTS);

   /* 2. Revisit all 8 roots twice in alternating order: every call hits the
    * 8-entry LRU with 0 new uploads, updates uploaded_root_generation, and
    * preserves AGX_DBG_VERIFY shadow parity. */
   for (unsigned iter = 0; iter < 2; ++iter) {
      for (unsigned i = 0; i < 8; ++i) {
         const uint32_t val = 0x1000u + i;
         memcpy(desc->root.push, &val, sizeof(val));
         desc->generation++;
         desc->root_value_gen++;
         f.cmd.state.gfx.root_fragment_snapshot_cpu = NULL;
         const uint64_t gpu =
            hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
         CHECK(gpu == gpus[i]);
         CHECK(desc->uploaded_root_generation == desc->generation);
         CHECK(f.cmd.state.gfx.root_fragment_snapshot_cpu ==
               desc->uploaded_root.cpu);
      }
   }
   CHECK(f.cmd.state.upload_stats.root_uploads == 8);
   CHECK(f.cmd.state.upload_stats.root_reuses == 16);

   /* 3. A 9th distinct push root evicts LRU (gpus[0]); gpus[1..7] remain. */
   {
      const uint32_t val = 0x1008u;
      memcpy(desc->root.push, &val, sizeof(val));
      desc->generation++;
      desc->root_value_gen++;
      gpus[8] =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpus[8] != 0);
      CHECK(f.cmd.state.upload_stats.root_uploads == 9);

      for (unsigned i = 1; i <= 8; ++i) {
         const uint32_t v = 0x1000u + i;
         memcpy(desc->root.push, &v, sizeof(v));
         desc->generation++;
         desc->root_value_gen++;
         CHECK(hk_cmd_buffer_upload_root(
                  &f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == gpus[i]);
      }
      CHECK(f.cmd.state.upload_stats.root_uploads == 9);
      /* Evicted gpus[0] re-uploads fresh. */
      const uint32_t v0 = 0x1000u;
      memcpy(desc->root.push, &v0, sizeof(v0));
      desc->generation++;
      desc->root_value_gen++;
      const uint64_t gpu0_new =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpu0_new != 0 && gpu0_new != gpus[0]);
      CHECK(f.cmd.state.upload_stats.root_uploads == 10);
   }

   /* 4. Mixed-size contraction reuse from root_history[]. */
   const uint32_t large_size = sizeof(struct hk_root_descriptor_table);
   set_gfx_root_size(&f, large_size);
   const uint32_t val_a = 0x2000u, val_b = 0x2001u;
   memcpy(desc->root.push, &val_a, sizeof(val_a));
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t gpu_large_a =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(desc->uploaded_root_size == large_size);

   set_gfx_root_size(&f, push_size);
   memcpy(desc->root.push, &val_b, sizeof(val_b));
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t gpu_small_b =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu_small_b != gpu_large_a && desc->uploaded_root_size == push_size);

   /* Small request matching large_a hits large_a in history and keeps large_size. */
   memcpy(desc->root.push, &val_a, sizeof(val_a));
   desc->generation++;
   desc->root_value_gen++;
   CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         gpu_large_a);
   CHECK(desc->uploaded_root_size == large_size);
   CHECK(f.cmd.state.gfx.root_size == large_size);

   /* 4b. Prefix-contraction reuse with dirty tail push constants MUST clamp
    * uploaded_root_size on BOTH MRU and history hits so a subsequent wider
    * pipeline sees hk_root_upload_needs_growth() and uploads updated tail bytes
    * instead of reading stale push constants. */
   {
      const uint32_t small_push_size =
         (uint32_t)hk_root_descriptor_offset(push) + 16u;
      const uint32_t wide_push_size =
         (uint32_t)hk_root_descriptor_offset(push) + 40u;

      /* MRU contraction with modified push[6] (byte 24) and push[8] (byte 32). */
      const uint32_t p0_mru = 0x3100u;
      const uint32_t p6_old = 0x0903u, p6_new = 0x0802u;
      const uint32_t p8_old = 0x0b03u, p8_new = 0x0a02u;
      set_gfx_root_size(&f, wide_push_size);
      memcpy(desc->root.push + 0, &p0_mru, sizeof(p0_mru));
      memcpy(desc->root.push + 24, &p6_old, sizeof(p6_old));
      memcpy(desc->root.push + 32, &p8_old, sizeof(p8_old));
      desc->generation++;
      desc->root_value_gen++;
      const uint64_t gpu_wide1 =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpu_wide1 != 0);
      CHECK(desc->uploaded_root_size == wide_push_size);

      /* Mutate push[6]/push[8] past small_push_size and draw with narrow root. */
      memcpy(desc->root.push + 24, &p6_new, sizeof(p6_new));
      memcpy(desc->root.push + 32, &p8_new, sizeof(p8_new));
      desc->generation++;
      desc->root_value_gen++;
      set_gfx_root_size(&f, small_push_size);
      const uint64_t gpu_narrow_reuse =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpu_narrow_reuse == gpu_wide1);
      CHECK(desc->uploaded_root_size == small_push_size);
      CHECK(f.cmd.state.gfx.root_size == small_push_size);
      CHECK(hk_root_upload_needs_growth(desc->uploaded_root_size,
                                        wide_push_size));
      struct hk_root_fragment_snapshot expected_clamped;
      hk_root_fragment_snapshot_store(&expected_clamped, desc->uploaded_root.cpu,
                                      small_push_size);
      CHECK(f.cmd.state.gfx.root_fragment_snapshot_cpu ==
            desc->uploaded_root.cpu);
      CHECK(memcmp(&expected_clamped, &f.cmd.state.gfx.root_fragment_snapshot,
                   sizeof(expected_clamped)) == 0);

      /* Growing back to wide_push_size MUST upload a fresh root with new push. */
      set_gfx_root_size(&f, wide_push_size);
      const uint64_t gpu_wide2 =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpu_wide2 != 0 && gpu_wide2 != gpu_wide1);
      CHECK(desc->uploaded_root_size == wide_push_size);
      const struct hk_root_descriptor_table *up_wide2 = desc->uploaded_root.cpu;
      uint32_t got_p6 = 0, got_p8 = 0;
      memcpy(&got_p6, up_wide2->push + 24, sizeof(got_p6));
      memcpy(&got_p8, up_wide2->push + 32, sizeof(got_p8));
      CHECK(got_p6 == p6_new && got_p8 == p8_new);

      /* History contraction with dirty tail push constants. */
      const uint32_t p0_hist_a = 0x3200u, p0_hist_b = 0x3201u;
      set_gfx_root_size(&f, wide_push_size);
      memcpy(desc->root.push + 0, &p0_hist_a, sizeof(p0_hist_a));
      memcpy(desc->root.push + 32, &p8_old, sizeof(p8_old));
      desc->generation++;
      desc->root_value_gen++;
      const uint64_t gpu_hist_a =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpu_hist_a != 0 && desc->uploaded_root_size == wide_push_size);

      /* Demote gpu_hist_a into root_history[] via a distinct small root. */
      set_gfx_root_size(&f, small_push_size);
      memcpy(desc->root.push + 0, &p0_hist_b, sizeof(p0_hist_b));
      desc->generation++;
      desc->root_value_gen++;
      const uint64_t gpu_hist_b =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpu_hist_b != 0 && gpu_hist_b != gpu_hist_a);

      /* Hit gpu_hist_a in root_history[] at small_push_size after mutating
       * push[8] past small_push_size: MUST reuse gpu_hist_a but clamp size. */
      memcpy(desc->root.push + 0, &p0_hist_a, sizeof(p0_hist_a));
      memcpy(desc->root.push + 32, &p8_new, sizeof(p8_new));
      desc->generation++;
      desc->root_value_gen++;
      const uint64_t gpu_hist_reuse =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpu_hist_reuse == gpu_hist_a);
      CHECK(desc->uploaded_root_size == small_push_size);
      CHECK(f.cmd.state.gfx.root_size == small_push_size);
      CHECK(hk_root_upload_needs_growth(desc->uploaded_root_size,
                                        wide_push_size));
      hk_root_fragment_snapshot_store(&expected_clamped, desc->uploaded_root.cpu,
                                      small_push_size);
      CHECK(f.cmd.state.gfx.root_fragment_snapshot_cpu ==
            desc->uploaded_root.cpu);
      CHECK(memcmp(&expected_clamped, &f.cmd.state.gfx.root_fragment_snapshot,
                   sizeof(expected_clamped)) == 0);

      /* Growing back to wide_push_size MUST upload a fresh root with p8_new
       * (and demote the clamped gpu_hist_a safely at small_push_size). */
      set_gfx_root_size(&f, wide_push_size);
      const uint64_t gpu_hist_wide_new =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gpu_hist_wide_new != 0 && gpu_hist_wide_new != gpu_hist_a);
      const struct hk_root_descriptor_table *up_hist_new =
         desc->uploaded_root.cpu;
      memcpy(&got_p8, up_hist_new->push + 32, sizeof(got_p8));
      CHECK(got_p8 == p8_new);

      /* Restore large_a as MRU before section 5 invalidation checks. */
      set_gfx_root_size(&f, push_size);
      memcpy(desc->root.push, &val_a, sizeof(val_a));
      desc->generation++;
      desc->root_value_gen++;
      CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) !=
            0);
   }

   /* 5. Invalidation: non_dynbuf_generation++, manual generation++ (without
    * root_value_gen++), and hk_descriptor_state_invalidate_uploaded_root() all
    * drop history immediately and force fresh uploads. */
   const uint64_t uploads_before_inval = f.cmd.state.upload_stats.root_uploads;
   desc->non_dynbuf_generation++;
   const uint64_t after_non_dynbuf =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(after_non_dynbuf != gpu_large_a);
   CHECK(f.cmd.state.upload_stats.root_uploads == uploads_before_inval + 1);
   CHECK(desc->root_history_count == 0);

   desc->generation++; /* manual generation bump without root_value_gen */
   const uint64_t after_manual_gen =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(after_manual_gen != after_non_dynbuf);
   CHECK(f.cmd.state.upload_stats.root_uploads == uploads_before_inval + 2);

   hk_descriptor_state_invalidate_uploaded_root(desc);
   CHECK(desc->root_history_count == 0 && desc->uploaded_root.gpu == 0);
   const uint64_t after_explicit_inval =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(after_explicit_inval != after_manual_gen);

   /* 6. Compute alternating push-constant roots also reuse from 8-entry LRU. */
   struct hk_descriptor_state *cs_desc = &f.cmd.state.cs.descriptors;
   f.cs_shader.root_descriptor_size = push_size;
   cs_desc->root.sets[0] = UINT64_C(0x300000);
   uint64_t cs_gpus[4] = {0};
   for (unsigned i = 0; i < 4; ++i) {
      const uint32_t v = 0x5000u + i;
      memcpy(cs_desc->root.push, &v, sizeof(v));
      cs_desc->generation++;
      cs_desc->root_value_gen++;
      cs_gpus[i] = hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
      CHECK(cs_gpus[i] != 0);
   }
   const uint64_t cs_uploads_before = f.cmd.state.upload_stats.root_uploads;
   for (unsigned i = 0; i < 4; ++i) {
      const uint32_t v = 0x5000u + i;
      memcpy(cs_desc->root.push, &v, sizeof(v));
      cs_desc->generation++;
      cs_desc->root_value_gen++;
      CHECK(hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader) ==
            cs_gpus[i]);
   }
   CHECK(f.cmd.state.upload_stats.root_uploads == cs_uploads_before);

   fixture_fini(&f);
}

static void
test_root_upload_streaming_backoff_and_cycle_recovery(void)
{
   /* Test streaming -> cyclic recovery for EVERY cycle length k in {2..8} and
    * phase offsets, plus 0->1->0 oscillation, lazy history hashing on 2-draw
    * set binds, MRU dirty-hint early-reject + unchanged-value re-push, and
    * miss_streak wraparound. */
   static const unsigned stream_lens[] = {72u, 73u, 74u, 200u, 201u, 202u};
   for (unsigned k = 2; k <= 8; ++k) {
      for (unsigned si = 0; si < ARRAY_SIZE(stream_lens); ++si) {
         const unsigned stream_len = stream_lens[si];
         struct root_upload_fixture f;
         fixture_init(&f, 0x33);
         const size_t big_size = 2 * 1024 * 1024;
         free(f.root_mem);
         f.root_mem = malloc(big_size);
         CHECK(f.root_mem != NULL);
         memset(f.root_mem, 0x33, big_size);
         f.root_bo.size = big_size;
         f.cmd.uploader.root.map = f.root_mem;
         f.cmd.uploader.root.capacity = big_size;

         struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
         const uint32_t push_size =
            (uint32_t)hk_root_descriptor_offset(push) + 32u;
         set_gfx_root_size(&f, push_size);
         desc->root.sets[0] = UINT64_C(0x100000);

         /* Phase 1: stream stream_len unique roots (deep into backoff). */
         for (unsigned i = 0; i < stream_len; ++i) {
            const uint32_t val = 0x80000000u + i;
            memcpy(desc->root.push, &val, sizeof(val));
            hk_root_mark_push_dirty_range(desc, 0, sizeof(val));
            desc->generation++;
            desc->root_value_gen++;
            const uint64_t gpu = hk_cmd_buffer_upload_root(
               &f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
            CHECK(gpu != 0);
            f.cmd.state.gfx.root = gpu;
            hk_root_mark_clean(desc);
         }
         CHECK(f.cmd.state.upload_stats.root_uploads == stream_len);
         CHECK(f.cmd.state.upload_stats.root_reuses == 0);
         CHECK(desc->root_history_miss_streak == stream_len - 1u);

         /* Phase 2: switch to a repeating k-root cycle. Within <= 400 draws
          * (at most 2 strides of 168), backoff MUST recover and hit 100%
          * steady-state reuse with 0 new uploads. */
         for (unsigned step = 0; step < 400; ++step) {
            const uint32_t val = 0x1000u + (step % k);
            memcpy(desc->root.push, &val, sizeof(val));
            hk_root_mark_push_dirty_range(desc, 0, sizeof(val));
            desc->generation++;
            desc->root_value_gen++;
            const uint64_t gpu = hk_cmd_buffer_upload_root(
               &f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
            CHECK(gpu != 0);
            f.cmd.state.gfx.root = gpu;
            hk_root_mark_clean(desc);
         }
         CHECK(desc->root_history_miss_streak == 0);

         /* Steady state: next 4*k draws must have 0 new uploads. */
         const uint64_t steady_uploads = f.cmd.state.upload_stats.root_uploads;
         const uint64_t steady_reuses = f.cmd.state.upload_stats.root_reuses;
         for (unsigned step = 0; step < 4 * k; ++step) {
            const uint32_t val = 0x1000u + (step % k);
            memcpy(desc->root.push, &val, sizeof(val));
            hk_root_mark_push_dirty_range(desc, 0, sizeof(val));
            desc->generation++;
            desc->root_value_gen++;
            CHECK(hk_cmd_buffer_upload_root(
                     &f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) != 0);
            hk_root_mark_clean(desc);
         }
         CHECK(f.cmd.state.upload_stats.root_uploads == steady_uploads);
         CHECK(f.cmd.state.upload_stats.root_reuses == steady_reuses + 4 * k);

         fixture_fini(&f);
      }
   }

   /* Lazy history hashing, 0->1->0 oscillation, MRU dirty-hint unchanged
    * re-push (PUSH / DYNBUF / BLEND_CONST), and miss_streak wraparound. */
   {
      struct root_upload_fixture f;
      fixture_init(&f, 0x55);
      struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
      const uint32_t size =
         (uint32_t)hk_root_descriptor_offset(dynamic_buffers) +
         2u * sizeof(desc->root.dynamic_buffers[0]);
      set_gfx_root_size(&f, size);
      desc->dynamic_buffer_end = 2;
      desc->root.sets[0] = UINT64_C(0x200000);

      /* Draw 0 + Draw 1 (2-draw set bind): demoted entry stays lazily unhashed
       * until a 3rd draw actually probes history. */
      const uint32_t v0 = 0xaaaa0000u, v1 = 0xaaaa0001u;
      memcpy(desc->root.push, &v0, sizeof(v0));
      hk_root_mark_dirty(desc);
      const uint64_t g0 =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(g0 != 0);
      f.cmd.state.gfx.root = g0;
      hk_root_mark_clean(desc);

      memcpy(desc->root.push, &v1, sizeof(v1));
      hk_root_mark_push_dirty_range(desc, 0, sizeof(v1));
      desc->generation++;
      desc->root_value_gen++;
      const uint64_t g1 =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(g1 != 0 && g1 != g0);
      CHECK(desc->root_history_count == 1);
      CHECK(!desc->root_history[desc->root_history_order[0]].hash_valid);
      f.cmd.state.gfx.root = g1;
      hk_root_mark_clean(desc);

      /* Unchanged-value re-push with dirty hint set MUST still hit MRU. */
      hk_root_mark_push_dirty_range(desc, 0, sizeof(v1));
      hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
      hk_root_mark_blend_const_dirty(desc);
      desc->generation++;
      desc->root_value_gen++;
      CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
            g1);
      hk_root_mark_clean(desc);

      /* Unchanged push[0] + changed push[15] with wide push dirty mask:
       * MRU dirty-hint probes dword 0 (equal) and full memcmp MUST still detect
       * dword 15 and upload a new root. */
      const uint32_t v15 = 0xfeedfaceu;
      memcpy(desc->root.push + 15u * sizeof(uint32_t), &v15, sizeof(v15));
      hk_root_mark_push_dirty_range(desc, 0, 16u * sizeof(uint32_t));
      desc->generation++;
      desc->root_value_gen++;
      const uint64_t g_p15 =
         hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(g_p15 != 0 && g_p15 != g1 && g_p15 != g0);
      hk_root_mark_clean(desc);
      const uint32_t zero = 0;
      memcpy(desc->root.push + 15u * sizeof(uint32_t), &zero, sizeof(zero));
      hk_root_mark_push_dirty_range(desc, 15u * sizeof(uint32_t), sizeof(zero));
      desc->generation++;
      desc->root_value_gen++;
      CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
            g1);
      hk_root_mark_clean(desc);

      /* 0 -> 1 -> 0 oscillation hits lazily-hashed g0 and populates hash_valid. */
      memcpy(desc->root.push, &v0, sizeof(v0));
      hk_root_mark_push_dirty_range(desc, 0, sizeof(v0));
      desc->generation++;
      desc->root_value_gen++;
      CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
            g0);
      CHECK(desc->uploaded_root_hash_valid);
      CHECK(desc->root_history_miss_streak == 0);
      hk_root_mark_clean(desc);

      /* miss_streak wraparound near 72 + 168 * 380 - 1 wraps cleanly to 72 and
       * still recovers on a k = 5 cycle immediately after wraparound. */
      desc->root_history_miss_streak = 72u + 168u * 380u - 2u;
      for (unsigned i = 0; i < 3; ++i) {
         const uint32_t v = 0xbbbb0000u + i;
         memcpy(desc->root.push, &v, sizeof(v));
         hk_root_mark_push_dirty_range(desc, 0, sizeof(v));
         desc->generation++;
         desc->root_value_gen++;
         CHECK(hk_cmd_buffer_upload_root(
                  &f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) != 0);
         hk_root_mark_clean(desc);
      }
      CHECK(desc->root_history_miss_streak == 73u);

      /* Increase buffer for 400-draw k=5 post-wraparound recovery check. */
      const size_t wrap_buf_size = 2 * 1024 * 1024;
      free(f.root_mem);
      f.root_mem = malloc(wrap_buf_size);
      CHECK(f.root_mem != NULL);
      memset(f.root_mem, 0x55, wrap_buf_size);
      f.root_bo.size = wrap_buf_size;
      f.cmd.uploader.root.map = f.root_mem;
      f.cmd.uploader.root.capacity = wrap_buf_size;
      f.cmd.uploader.root.offset = 0;
      hk_descriptor_state_invalidate_uploaded_root(desc);
      desc->root_history_miss_streak = 72u + 168u * 380u - 2u;
      for (unsigned step = 0; step < 400; ++step) {
         const uint32_t v = 0x2000u + (step % 5u);
         memcpy(desc->root.push, &v, sizeof(v));
         hk_root_mark_push_dirty_range(desc, 0, sizeof(v));
         desc->generation++;
         desc->root_value_gen++;
         CHECK(hk_cmd_buffer_upload_root(
                  &f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) != 0);
         hk_root_mark_clean(desc);
      }
      CHECK(desc->root_history_miss_streak == 0);
      const uint64_t wrap_steady = f.cmd.state.upload_stats.root_uploads;
      for (unsigned step = 0; step < 20; ++step) {
         const uint32_t v = 0x2000u + (step % 5u);
         memcpy(desc->root.push, &v, sizeof(v));
         hk_root_mark_push_dirty_range(desc, 0, sizeof(v));
         desc->generation++;
         desc->root_value_gen++;
         CHECK(hk_cmd_buffer_upload_root(
                  &f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) != 0);
         hk_root_mark_clean(desc);
      }
      CHECK(f.cmd.state.upload_stats.root_uploads == wrap_steady);

      fixture_fini(&f);
   }
}

static void
test_root_upload_fs_root_o1_proof_propagation(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0x99);
   f.dev.dev.debug |= AGX_DBG_VERIFY;

   struct hk_graphics_state *gfx = &f.cmd.state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   const uint32_t full_size = sizeof(struct hk_root_descriptor_table);
   set_gfx_root_size(&f, full_size);
   desc->dynamic_buffer_end = 4;
   desc->root.sets[0] = UINT64_C(0x100000);
   for (unsigned s = 0; s < 4; ++s) {
      desc->root.dynamic_buffers[s].base_addr = UINT64_C(0x400000) + s * 0x1000;
      desc->root.dynamic_buffers[s].size = 256;
      desc->root.dynamic_buffer_sizes[s] = 256;
   }
   uint32_t push0 = 0x11111111u, push1 = 0x22222222u;
   memcpy(desc->root.push + 0, &push0, sizeof(push0));
   memcpy(desc->root.push + 4, &push1, sizeof(push1));

   /* Initial upload establishes R0 as both gfx->root and gfx->fs_root. */
   hk_root_mark_dirty(desc);
   const uint64_t r0 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r0 != 0);
   gfx->root = r0;
   hk_root_mark_clean(desc);
   CHECK(hk_agx3_fragment_root_select(gfx, 0, 0, 0, full_size, true, false) ==
         r0);
   CHECK(gfx->fs_root == r0);

   /* 1. Vertex-only push dword 1 mutation propagates O(1) fs_root proof. */
   uint32_t push1_b = 0x33333333u;
   memcpy(desc->root.push + 4, &push1_b, sizeof(push1_b));
   hk_root_mark_push_dirty_range(desc, 4, 4);
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t r1 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r1 != 0 && r1 != r0);
   gfx->root = r1;
   hk_root_mark_clean(desc);
   CHECK(gfx->fs_root_checked_root == r1);
   CHECK(gfx->fs_root_checked_push_mask == ~BITFIELD64_BIT(1));
   CHECK(gfx->fs_root_checked_dynbuf_mask == BITFIELD64_MASK(4));

   /* FS reading push dword 0 and dynbuf slot 2 hits O(1) memo and keeps r0. */
   CHECK(hk_agx3_fragment_root_select(gfx, HK_ROOT_READS_PUSH,
                                      BITFIELD64_BIT(2), BITFIELD64_BIT(0),
                                      full_size, true, false) == r0);
   CHECK(gfx->fs_root == r0);

   /* 2. Chained dynbuf slot 0 mutation propagates transitively from r1 -> r2. */
   desc->root.dynamic_buffers[0].base_addr += 64;
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t r2 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r2 != 0 && r2 != r1 && r2 != r0);
   gfx->root = r2;
   hk_root_mark_clean(desc);
   CHECK(gfx->fs_root_checked_root == r2);
   CHECK(gfx->fs_root_checked_push_mask == ~BITFIELD64_BIT(1));
   CHECK(gfx->fs_root_checked_dynbuf_mask ==
         (BITFIELD64_MASK(4) & ~BITFIELD64_BIT(0)));

   /* 3. Chained VB base mutation preserves push and dynbuf clean masks. */
   desc->root.draw.attrib_base[0] = UINT64_C(0x77770000);
   hk_root_mark_vb_dirty(desc, true, false);
   const uint64_t r3 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r3 != 0 && r3 != r2);
   gfx->root = r3;
   hk_root_mark_clean(desc);
   CHECK(gfx->fs_root_checked_root == r3);
   CHECK(gfx->fs_root_checked_push_mask == ~BITFIELD64_BIT(1));
   CHECK(gfx->fs_root_checked_dynbuf_mask ==
         (BITFIELD64_MASK(4) & ~BITFIELD64_BIT(0)));

   /* 4. Revisit r1 via root_history hit: propagates O(1) proof on reuse too. */
   desc->root.dynamic_buffers[0].base_addr -= 64;
   desc->root.draw.attrib_base[0] = 0;
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   hk_root_mark_vb_dirty(desc, true, false);
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t r1_hit =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r1_hit == r1);
   gfx->root = r1_hit;
   hk_root_mark_clean(desc);
   CHECK(gfx->fs_root_checked_root == r1);
   CHECK(gfx->fs_root_checked_push_mask == ~BITFIELD64_BIT(1));
   CHECK(gfx->fs_root_checked_dynbuf_mask ==
         (BITFIELD64_MASK(4) & ~BITFIELD64_BIT(0)));

   /* FS reading dirty push dword 1 MUST adopt r1. */
   CHECK(hk_agx3_fragment_root_select(gfx, HK_ROOT_READS_PUSH, 0,
                                      BITFIELD64_BIT(1), full_size, true,
                                      false) == r1);
   CHECK(gfx->fs_root == r1);
   CHECK(gfx->fs_root_checked_root == 0);

   /* 5. Negative cases: MUST NOT falsely propagate proof. */
   /* 5a. Blend constant mutation clears proof. */
   desc->root.draw.blend_constant[0] = 0.5f;
   hk_root_mark_blend_const_dirty(desc);
   const uint64_t r_blend =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r_blend != 0 && r_blend != r1);
   gfx->root = r_blend;
   hk_root_mark_clean(desc);
   CHECK(gfx->fs_root_checked_root == 0);
   CHECK(hk_agx3_fragment_root_select(gfx, 0, 0, 0, full_size, true, false) ==
         r_blend);

   /* 5b. Unmarked direct mutation (dirty_mask == 0, e.g. conservative GS
    * stage 1) clears proof. */
   desc->root.draw.vertex_outputs = UINT64_C(0xabcdef);
   const uint64_t r_unmarked =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r_unmarked != 0 && r_unmarked != r_blend);
   gfx->root = r_unmarked;
   CHECK(gfx->fs_root_checked_root == 0);
   CHECK(hk_agx3_fragment_root_select(gfx, 0, 0, 0, full_size, true, false) ==
         r_unmarked);

   /* 5c. Device constant change clears proof even with PUSH-only dirty mask. */
   f.dev.dev.printf_buffer_address += 0x100;
   uint32_t push1_c = 0x44444444u;
   memcpy(desc->root.push + 4, &push1_c, sizeof(push1_c));
   hk_root_mark_push_dirty_range(desc, 4, 4);
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t r_dev =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r_dev != 0 && r_dev != r_unmarked);
   gfx->root = r_dev;
   hk_root_mark_clean(desc);
   CHECK(gfx->fs_root_checked_root == 0);
   CHECK(hk_agx3_fragment_root_select(gfx, 0, 0, 0, full_size, true, false) ==
         r_dev);

   /* 5d. Size change clears proof even with PUSH-only dirty mask. */
   const uint32_t smaller = (uint32_t)hk_root_descriptor_offset(push) + 32u;
   set_gfx_root_size(&f, smaller);
   uint32_t push1_d = 0x55555555u;
   memcpy(desc->root.push + 4, &push1_d, sizeof(push1_d));
   hk_root_mark_push_dirty_range(desc, 4, 4);
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t r_small =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r_small != 0 && r_small != r_dev);
   gfx->root = r_small;
   hk_root_mark_clean(desc);
   CHECK(gfx->fs_root_checked_root == 0);

   /* 5e. Wide -> narrow MRU size clamp -> same-size narrow push MUST NOT
    * propagate O(1) fs_root proof while gfx->fs_root_size != gfx->root_size
    * (would falsely vouch for truncated tail bytes past narrow_size). */
   set_gfx_root_size(&f, full_size);
   uint32_t push8_orig = 0x66666666u;
   memcpy(desc->root.push + 32, &push8_orig, sizeof(push8_orig));
   hk_root_mark_dirty(desc);
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t r_wide =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r_wide != 0);
   gfx->root = r_wide;
   hk_root_mark_clean(desc);
   CHECK(hk_agx3_fragment_root_select(gfx, HK_ROOT_READS_PUSH, 0,
                                      BITFIELD64_BIT(8), full_size, true,
                                      false) == r_wide);
   CHECK(gfx->fs_root == r_wide && gfx->fs_root_size == full_size);

   /* Narrow pipeline mutates tail bytes past smaller (dynamic_buffers[0])
    * while [0..smaller) stays identical -> MRU reuse clamps uploaded_root_size
    * and gfx->root_size to smaller while gfx->fs_root_size remains full_size. */
   set_gfx_root_size(&f, smaller);
   desc->root.dynamic_buffers[0].base_addr += 128;
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t r_clamped =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r_clamped == r_wide);
   CHECK(desc->uploaded_root_size == smaller && gfx->root_size == smaller);
   CHECK(gfx->fs_root == r_wide && gfx->fs_root_size == full_size);
   gfx->root = r_clamped;
   hk_root_mark_clean(desc);

   /* Next narrow draw mutates push[1] at same smaller size: MUST NOT propagate
    * proof against full_size fs_root (and MUST NOT trip AGX_DBG_VERIFY). */
   uint32_t push1_e = 0x77777777u;
   memcpy(desc->root.push + 4, &push1_e, sizeof(push1_e));
   hk_root_mark_push_dirty_range(desc, 4, 4);
   desc->generation++;
   desc->root_value_gen++;
   const uint64_t r_narrow_next =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(r_narrow_next != 0 && r_narrow_next != r_wide);
   gfx->root = r_narrow_next;
   hk_root_mark_clean(desc);
   CHECK(gfx->fs_root_checked_root == 0);
   CHECK(hk_agx3_fragment_root_select(gfx, 0, 0, 0, full_size, true, false) ==
         r_narrow_next);

   fixture_fini(&f);
}

int
main(void)
{
   test_cold_tail_skip_and_head_dirty_range();
   test_relaxed_reuse_smaller_root_size();
   test_trimmed_dynamic_buffer_sizes_and_g16_host_unif();
   test_compute_full_root_skips_draw_gap();
   test_root_upload_8_entry_lru_and_invalidation();
   test_root_upload_streaming_backoff_and_cycle_recovery();
   test_root_upload_fs_root_o1_proof_propagation();
   printf("hk root upload: PASS\n");
   return 0;
}
