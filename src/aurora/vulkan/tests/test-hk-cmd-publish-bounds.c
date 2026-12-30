/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify cached command-buffer upload publication bounds:
 * - Retired and burned main/USC/VDM BOs flush only their written bytes
 *   (used_size), never their full allocated capacity, and recycle cleanly.
 * - Per-BO stream_linked isolation lets unlinked stream_only BOs keep exact
 *   hk_cmd_bo_clean_unlinked_streams() bounds even when another BO holds a
 *   linked stream, while cross-BO jump targets remain conservatively flushed.
 * - Root BOs stay hot in CPU cache during recording for reuse comparisons,
 *   then clean and invalidate (dc civac) their exact written extents at
 *   publication behind the single completion fence.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_va_runtime_hole.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_event.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_pipeline_layout.h"

#define MAX_FLUSHES 64

struct flush_rec {
   const void *start;
   size_t size;
};

static struct flush_rec flushes[MAX_FLUSHES];
static struct flush_rec init_flushes[MAX_FLUSHES];
static unsigned flush_count;
static unsigned init_flush_count;
static unsigned fence_count;

void __wrap_util_flush_inval_range_no_fence(void *start, size_t size);
void
__wrap_util_flush_inval_range_no_fence(void *start, size_t size)
{
   if (flush_count < MAX_FLUSHES) {
      flushes[flush_count].start = start;
      flushes[flush_count].size = size;
   }
   flush_count++;
}

void __wrap_util_flush_inval_range(void *start, size_t size);
void
__wrap_util_flush_inval_range(void *start, size_t size)
{
   if (init_flush_count < MAX_FLUSHES) {
      init_flushes[init_flush_count].start = start;
      init_flushes[init_flush_count].size = size;
   }
   init_flush_count++;
}

void __wrap_util_post_flush_fence(void);
void
__wrap_util_post_flush_fence(void)
{
   fence_count++;
}

static void
reset_flushes(void)
{
   flush_count = 0;
   init_flush_count = 0;
   fence_count = 0;
   memset(flushes, 0, sizeof(flushes));
   memset(init_flushes, 0, sizeof(init_flushes));
}

static bool
find_init_flush(const void *start, size_t size)
{
   for (unsigned i = 0; i < init_flush_count && i < MAX_FLUSHES; ++i) {
      if (init_flushes[i].start == start && init_flushes[i].size == size)
         return true;
   }
   return false;
}

static bool
find_flush(const void *start, size_t size)
{
   for (unsigned i = 0; i < flush_count && i < MAX_FLUSHES; ++i) {
      if (flushes[i].start == start && flushes[i].size == size)
         return true;
   }
   return false;
}

/* Whether the recorded flushes together cover every byte of [base, base+len). */
static bool
flushes_cover(const void *base, size_t len)
{
   uintptr_t lo = (uintptr_t)base;
   const uintptr_t hi = lo + len;
   bool advanced = true;
   while (lo < hi && advanced) {
      advanced = false;
      for (unsigned i = 0; i < flush_count && i < MAX_FLUSHES; ++i) {
         const uintptr_t s = (uintptr_t)flushes[i].start;
         const uintptr_t e = s + flushes[i].size;
         if (s <= lo && lo < e) {
            lo = e;
            advanced = true;
         }
      }
   }
   return lo >= hi;
}

/* Mock agx_bo backend backed by host RAM (no DRM fd needed). */
struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
   void *storage;
};

static uint64_t next_fake_va = 0x8000100000ULL;
static unsigned bo_create_count;
static size_t bo_create_bytes;
static unsigned bo_live_count;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)label;
   bo_create_count++;
   bo_create_bytes += size;
   bo_live_count++;
   struct fake_bo *fb = calloc(1, sizeof(*fb));
   assert(fb);
   fb->storage = calloc(1, size);
   assert(fb->storage);
   fb->va.addr = next_fake_va;
   fb->va.size_B = size;
   next_fake_va += ALIGN_POT(size, 0x100000ULL);
   fb->bo.dev = dev;
   fb->bo.size = size;
   fb->bo.flags = flags;
   fb->bo.va = &fb->va;
   fb->bo._map = fb->storage;
   fb->bo._map_size = size;
   fb->bo.refcnt = 1;
   return &fb->bo;
}

void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   if (--bo->refcnt == 0) {
      assert(bo_live_count > 0);
      bo_live_count--;
      struct fake_bo *fb = (struct fake_bo *)bo;
      free(fb->storage);
      free(fb);
   }
}

int __wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                       size_t size_B, uint64_t offset_B, uint32_t flags);
int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                   size_t size_B, uint64_t offset_B, uint32_t flags)
{
   (void)dev;
   (void)bo;
   (void)addr;
   (void)size_B;
   (void)offset_B;
   (void)flags;
   return 0;
}

struct fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static void
fixture_init(struct fixture *f)
{
   memset(f, 0, sizeof(*f));
   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.vma_lock, mtx_plain);
   simple_mtx_init(&f->dev.vdm.lock, mtx_plain);
   util_vma_heap_init(&f->dev.dev.g17p_vdm_alias_heap, AGX_G17P_VDM_ALIAS_BASE,
                      0x1000000ULL);
   for (unsigned c = 0; c < HK_CMD_SLAB_COUNT; ++c) {
      list_inithead(&f->dev.vdm.slabs[c]);
      list_inithead(&f->dev.vdm.full[c]);
   }
   hk_cmd_pending_init(&f->dev);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_ioto_stream_spans);
   list_inithead(&f->pool.free_ioto_chunk_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);
}

static void
fixture_fini(struct fixture *f)
{
   hk_ioto_arena_finish(&f->cmd);
   util_dynarray_foreach(&f->cmd.large_bos, struct agx_bo *, bo)
      agx_bo_unreference(&f->dev.dev, *bo);
   util_dynarray_fini(&f->cmd.large_bos);
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_MAIN, &f->cmd.uploader.main.bos);
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_USC, &f->cmd.uploader.usc.bos);
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_ROOT, &f->cmd.uploader.root.bos);
   list_for_each_entry_safe(struct hk_vdm_allocation, a, &f->cmd.vdm_allocations,
                            link) {
      list_del(&a->link);
      hk_cmd_pool_free_vdm_span(&f->pool, a);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   /* Drain pool caches before tearing down slabs. */
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_for_each_entry_safe(struct hk_cmd_bo, bo, &f->pool.free_bos[t], link) {
         list_del(&bo->link);
         agx_bo_unreference(&f->dev.dev, bo->bo);
         vk_free(&f->dev.vk.alloc, bo);
      }
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b) {
         list_for_each_entry_safe(struct hk_cmd_bo, bo,
                                  &f->pool.free_spans[t][b], link) {
            list_del(&bo->link);
            hk_device_free_span(&f->dev, bo->span);
            vk_free(&f->dev.vk.alloc, bo);
         }
      }
   }
   list_for_each_entry_safe(struct hk_vdm_allocation, a,
                            &f->pool.free_ioto_spans, link) {
      list_del(&a->link);
      hk_device_free_span(&f->dev, a);
   }
   if (f->pool.free_ioto_stream_spans.next) {
      list_for_each_entry_safe(struct hk_vdm_allocation, a,
                               &f->pool.free_ioto_stream_spans, link) {
         list_del(&a->link);
         hk_device_free_span(&f->dev, a);
      }
   }
   if (f->pool.free_ioto_chunk_spans.next) {
      list_for_each_entry_safe(struct hk_vdm_allocation, a,
                               &f->pool.free_ioto_chunk_spans, link) {
         list_del(&a->link);
         hk_device_free_span(&f->dev, a);
      }
   }
   list_for_each_entry_safe(struct hk_vdm_allocation, a,
                            &f->pool.free_vdm_spans, link) {
      list_del(&a->link);
      hk_device_free_span(&f->dev, a);
   }
   hk_device_finish_vdm_slabs(&f->dev);
   util_vma_heap_finish(&f->dev.dev.g17p_vdm_alias_heap);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.vdm.lock);
   simple_mtx_destroy(&f->dev.dev.vma_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
}

/* 1. Retired BOs, burned BOs, and current BOs flush exact written bytes;
 *    recycling clears used_size / dirty / stream flags. */
static void
test_retired_and_burned_bo_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   /* First allocation > HK_CMD_SPAN_SIZE (16 KiB) takes a full 128 KiB BO. */
   struct agx_ptr p1 = hk_pool_alloc(&f.cmd, 20000, 16);
   assert(p1.cpu);
   struct hk_cmd_bo *bo1 = f.cmd.uploader.main.current_bo;
   assert(bo1 && bo1->size == HK_CMD_BO_SIZE);

   /* Large allocation (112 KiB): remaining in bo1 is ~108 KiB > (128 KiB - 112 KiB = 16 KiB),
    * so bo2 is burned for this single upload while bo1 stays current. */
   const uint32_t burned_size = 112 * 1024;
   struct agx_ptr p2 = hk_pool_alloc(&f.cmd, burned_size, 16);
   assert(p2.cpu);
   assert(f.cmd.uploader.main.current_bo == bo1);
   struct hk_cmd_bo *bo2 =
      list_last_entry(&f.cmd.uploader.main.bos, struct hk_cmd_bo, link);
   assert(bo2 != bo1 && bo2->map == p2.cpu && bo2->used_size == burned_size);

   /* Bump bo1 to 40 KiB, then allocate 96 KiB -> doesn't fit in bo1 (~88 KiB left),
    * and new bo3 has 32 KiB left < 88 KiB? Wait: 96 KiB > 88 KiB, so first bump
    * bo1 past 64 KiB (to 70 KiB) so bo1 has ~58 KiB left, then alloc 60 KiB:
    * bo3 has 68 KiB left > 58 KiB, retiring bo1 and making bo3 current. */
   assert(hk_pool_alloc(&f.cmd, 50000, 16).cpu);
   const uint32_t bo1_written = f.cmd.uploader.main.offset;
   assert(bo1_written == 70000);

   const uint32_t bo3_written = 62000;
   struct agx_ptr p3 = hk_pool_alloc(&f.cmd, bo3_written, 16);
   assert(p3.cpu);
   struct hk_cmd_bo *bo3 = f.cmd.uploader.main.current_bo;
   assert(bo3 != bo1 && bo3 != bo2);
   assert(bo1->used_size == bo1_written);

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 3);
   assert(find_flush(bo1->map, bo1_written));
   assert(find_flush(bo2->map, burned_size));
   assert(find_flush(bo3->map, bo3_written));

   /* Recycle all three BOs and confirm used_size/flags reset to 0. */
   hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &f.cmd.uploader.main.bos);
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_cmd_bo *recycled = NULL;
      assert(hk_cmd_pool_alloc_bo(&f.pool, HK_CMD_BO_MAIN, &recycled) ==
             VK_SUCCESS);
      assert(recycled->used_size == 0);
      assert(!recycled->stream_only && !recycled->stream_linked);
      list_addtail(&recycled->link, &f.cmd.uploader.main.bos);
   }

   fixture_fini(&f);
   printf("PASS test_retired_and_burned_bo_bounds\n");
}

/* 2. Retired VDM spans flush exact written bytes even if g17p_vdm_last_allocation
 *    was shifted to an older span, and recycle cleanly. */
static void
test_retired_vdm_span_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   struct agx_ptr v1 = hk_pool_vdm_primary_alloc(&f.cmd, 512, 16);
   assert(v1.cpu);
   struct hk_vdm_allocation *alloc1 = f.cmd.uploader.vdm.current_vdm;
   assert(alloc1 && alloc1->size == HK_G17P_VDM_UPLOAD_CHUNK_SIZE);

   /* Request 4000 B -> does not fit in remaining 3584 B of alloc1; retires alloc1
    * at used_size = 512 and opens alloc2 with offset = 4000. */
   struct agx_ptr v2 = hk_pool_vdm_primary_alloc(&f.cmd, 4000, 16);
   assert(v2.cpu);
   struct hk_vdm_allocation *alloc2 = f.cmd.uploader.vdm.current_vdm;
   assert(alloc2 && alloc2 != alloc1);
   assert(alloc1->used_size == 512);

   /* Simulate hk_g17p_vdm_alias() shifting g17p_vdm_last_allocation back to alloc1. */
   f.cmd.g17p_vdm_last_allocation = alloc1;

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 2);
   assert(find_flush(v1.cpu, 512));
   assert(find_flush(v2.cpu, 4000));

   /* Recycle VDM spans and confirm used_size resets to 0. */
   list_del(&alloc1->link);
   hk_cmd_pool_free_vdm_span(&f.pool, alloc1);
   struct agx_ptr r_ptr = {0};
   struct hk_vdm_allocation *recycled = NULL;
   assert(hk_cmd_pool_alloc_vdm_span(&f.pool, HK_G17P_VDM_UPLOAD_CHUNK_SIZE,
                                     HK_G17P_VDM_UPLOAD_CHUNK_SIZE, &r_ptr,
                                     &recycled) == VK_SUCCESS);
   assert(recycled == alloc1);
   assert(recycled->used_size == 0);
   list_addtail(&recycled->link, &f.cmd.vdm_allocations);

   fixture_fini(&f);
   printf("PASS test_retired_vdm_span_bounds\n");
}

/* 3. Per-BO stream_linked isolation: one linked stream BO does not disable
 *    exact unlinked-stream cleaning on other stream_only BOs, and cross-BO
 *    CDM jump targets still get marked stream_linked so they are never skipped. */
static void
test_per_bo_stream_linked_isolation(void)
{
   struct fixture f;
   fixture_init(&f);

   /* Stream BO A (64 KiB stream span): allocate a 16 KiB CDM stream root
    * and fill remaining slots so s2 lands in stream_only BO B. */
   const uint32_t root_sz = hk_cs_root_size(AGX_CHIP_G17P, true);
   assert(root_sz == HK_M5_CDM_ROOT_SIZE);
   assert(hk_cs_root_size(AGX_CHIP_G16G, true) == HK_M5_CDM_ROOT_SIZE);
   assert(hk_cs_space_fits(root_sz, HK_GFX_DRAW_RESERVATION, 16));
   struct agx_ptr s1_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s1_ptr.cpu);
   struct hk_cmd_bo *bo_a = f.cmd.uploader.streams.current_bo;
   assert(bo_a && bo_a->stream_only && !bo_a->stream_linked);
   struct hk_cs *cs1 = hk_cs_create_at(&f.cmd, true, s1_ptr);
   assert(cs1);
   list_addtail(&cs1->node, &f.cmd.control_streams);
   cs1->current = (uint8_t *)cs1->start + 128;
   while (f.cmd.uploader.streams.capacity - f.cmd.uploader.streams.offset >= root_sz) {
      struct agx_ptr filler = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
      assert(filler.cpu);
   }
   const uint32_t bo_a_used = f.cmd.uploader.streams.offset;

   /* Allocate a stream root in a second stream_only BO B. */
   struct agx_ptr s2_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s2_ptr.cpu);
   struct hk_cmd_bo *bo_b = f.cmd.uploader.streams.current_bo;
   assert(bo_b && bo_b != bo_a && bo_b->stream_only && !bo_b->stream_linked);
   struct hk_cs *cs2 = hk_cs_create_at(&f.cmd, true, s2_ptr);
   assert(cs2);
   list_addtail(&cs2->node, &f.cmd.control_streams);
   cs2->current = (uint8_t *)cs2->start + 256;

   /* Fill remaining slots of BO B naturally, then allocate a third stream_only
    * BO C to act as a cross-BO CDM jump target whose hk_cs is removed from
    * control_streams (simulating a linked hk_cs_merge_cdm_until). */
   while (f.cmd.uploader.streams.capacity - f.cmd.uploader.streams.offset >= root_sz) {
      struct agx_ptr filler = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
      assert(filler.cpu);
   }
   const uint32_t bo_b_used = f.cmd.uploader.streams.offset;
   struct agx_ptr s3_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s3_ptr.cpu);
   struct hk_cmd_bo *bo_c = f.cmd.uploader.streams.current_bo;
   assert(bo_c && bo_c != bo_b && bo_c->stream_only && !bo_c->stream_linked);
   assert(bo_b->used_size == bo_b_used);

   /* Emit a real CDM jump from cs1 (in BO A) to s3_ptr.gpu (in BO C). */
   void *jump_end = hk_cmd_buffer_emit_cs_jump(&f.cmd, cs1->current, s3_ptr.gpu,
                                               false);
   assert(jump_end != cs1->current);
   cs1->current = jump_end;
   cs1->stream_linked = true;
   assert(bo_a->stream_linked);
   assert(bo_c->stream_linked);
   assert(!bo_b->stream_linked);

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   /* BO A (linked) flushes its used_size (bo_a_used);
    * BO B (unlinked!) flushes ONLY 256 bytes (exact written extent);
    * BO C (jump target, no hk_cs in control_streams) flushes its used_size (root_sz). */
   assert(flush_count == 3);
   assert(find_flush(bo_a->map, bo_a_used));
   assert(find_flush(cs2->start, 256));
   assert(find_flush(bo_c->map, root_sz));

   fixture_fini(&f);
   printf("PASS test_per_bo_stream_linked_isolation\n");
}

/* Upload a compute root and check the bytes that a shader can read. */
static uint64_t
upload_checked_compute_root(struct fixture *f, const struct hk_shader *cs)
{
   const struct hk_descriptor_state *desc = &f->cmd.state.cs.descriptors;
   const uint64_t gpu = hk_cmd_buffer_upload_compute_root(&f->cmd, cs);
   assert(gpu != 0);

   const uint8_t *cpu = NULL;
   list_for_each_entry(struct hk_cmd_bo, bo, &f->cmd.uploader.root.bos, link) {
      if (gpu >= bo->addr && gpu < bo->addr + bo->size)
         cpu = (const uint8_t *)bo->map + (gpu - bo->addr);
   }
   assert(cpu);

   const uint8_t *root = (const uint8_t *)&desc->root;
   size_t head_B = hk_root_descriptor_offset(cs) + sizeof(desc->root.cs);
   if (cs)
      head_B = MIN2(head_B, cs->root_descriptor_size);

   assert(desc->root.root_desc_addr == gpu);
   assert(memcmp(cpu, root, head_B) == 0);
   if (cs && cs->root_descriptor_size > hk_root_descriptor_offset(push)) {
      const size_t push_off_B = hk_root_descriptor_offset(push);
      assert(memcmp(cpu + push_off_B, root + push_off_B,
                    cs->root_descriptor_size - push_off_B) == 0);
   }
   return gpu;
}

/* 4. Root uploads of every shape (full, trimmed, with a hole in
 *    dynamic_buffers[], and with a gap before the push constants) issue no
 *    clean while recording (preserving CPU L1/L2 reuse comparisons), then
 *    clean and invalidate each root BO to its exact written extent behind a
 *    single fence at publication. */
static void
test_root_bos_are_cleaned_to_written_extent(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f);
   f.dev.dev.chip = chip;
   assert(hk_g17p_cached_cmd_memory(&f.dev.dev));

   struct hk_descriptor_state *desc = &f.cmd.state.cs.descriptors;
   struct hk_shader small_cs = {0}, push_cs = {0};
   small_cs.root_descriptor_size = 128;
   push_cs.root_descriptor_size = hk_root_descriptor_offset(push) + 32;

   const struct {
      const struct hk_shader *cs;
      uint32_t dynamic_buffer_end;
   } shapes[] = {
      {NULL, 0},
      {NULL, HK_MAX_DYNAMIC_BUFFERS - 17},
      {NULL, HK_MAX_DYNAMIC_BUFFERS - 16},
      {NULL, HK_MAX_DYNAMIC_BUFFERS},
      {&small_cs, HK_MAX_DYNAMIC_BUFFERS},
      {&push_cs, HK_MAX_DYNAMIC_BUFFERS},
   };

   struct hk_cmd_bo *first_bo = NULL;
   reset_flushes();
   for (unsigned round = 0; round < 2; ++round) {
      for (unsigned i = 0; i < ARRAY_SIZE(shapes); ++i) {
         desc->generation++;
         desc->dynamic_buffer_end = shapes[i].dynamic_buffer_end;
         desc->root.push[0] = 0x11 + round * 0x10 + i;
         upload_checked_compute_root(&f, shapes[i].cs);
      }
      assert(f.cmd.uploader.root.cpu_cached);
      if (round == 0) {
         first_bo = f.cmd.uploader.root.current_bo;
         f.cmd.uploader.root.offset = f.cmd.uploader.root.capacity;
      }
   }
   struct hk_cmd_bo *second_bo = f.cmd.uploader.root.current_bo;
   const uint32_t second_used = f.cmd.uploader.root.offset;
   assert(second_bo != first_bo && second_used > 0 && second_used < second_bo->size);
   assert(flush_count == 0 && fence_count == 0);

   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(flush_count == 2);
   assert(find_flush(first_bo->map, first_bo->used_size));
   assert(find_flush(second_bo->map, second_used));
   assert(fence_count == 1);

   /* Data next to the roots is cleaned together with the root BOs behind one
    * completion fence. */
   struct agx_ptr data = hk_pool_alloc(&f.cmd, 256, 16);
   assert(data.cpu);
   desc->generation++;
   upload_checked_compute_root(&f, NULL);
   const uint32_t updated_root_used = f.cmd.uploader.root.offset;
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(flush_count == 3);
   assert(find_flush(data.cpu, 256));
   assert(find_flush(first_bo->map, first_bo->used_size));
   assert(find_flush(second_bo->map, updated_root_used));
   assert(fence_count == 1);

   fixture_fini(&f);
   printf("PASS test_root_bos_are_cleaned_to_written_extent chip=%u\n", chip);
}

/* 13. hk_FlushMappedMemoryRanges() cleans and invalidates (dc civac) CPU-cached
 *     mapped allocations (AGX_BO_WRITEBACK and writable AGX_BO_HOST_PTR) behind
 *     one fence, honors VK_WHOLE_SIZE and placed-map clamping to mem->vk.size,
 *     and skips unmapped, WC, and read-only userptr allocations. */
static void
test_flush_mapped_memory_ranges(void)
{
   struct fixture f;
   fixture_init(&f);
   VkDevice dev = hk_device_to_handle(&f.dev);

   uint8_t wb_buf[4096] = {0};
   uint8_t wc_buf[4096] = {0};
   uint8_t host_rw_buf[4096] = {0};
   uint8_t host_ro_buf[4096] = {0};

   /* WB allocation backed by an oversized cached BO (placed-map scenario:
    * mem->vk.size = 2048 < bo.size = 4096). */
   struct agx_bo wb_bo = {
      .size = sizeof(wb_buf),
      .flags = AGX_BO_WRITEBACK,
      ._map = wb_buf,
      ._map_size = sizeof(wb_buf),
   };
   struct hk_device_memory wb_mem = {0};
   vk_object_base_init(&f.dev.vk, &wb_mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   wb_mem.vk.size = 2048;
   wb_mem.bo = &wb_bo;
   wb_mem.map = wb_buf;

   struct agx_bo wc_bo = {
      .size = sizeof(wc_buf),
      .flags = 0,
      ._map = wc_buf,
      ._map_size = sizeof(wc_buf),
   };
   struct hk_device_memory wc_mem = {0};
   vk_object_base_init(&f.dev.vk, &wc_mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   wc_mem.vk.size = sizeof(wc_buf);
   wc_mem.bo = &wc_bo;
   wc_mem.map = wc_buf;

   struct agx_bo host_rw_bo = {
      .size = sizeof(host_rw_buf),
      .flags = AGX_BO_HOST_PTR,
      ._map = host_rw_buf,
      ._map_size = sizeof(host_rw_buf),
   };
   struct hk_device_memory host_rw_mem = {0};
   vk_object_base_init(&f.dev.vk, &host_rw_mem.vk.base,
                       VK_OBJECT_TYPE_DEVICE_MEMORY);
   host_rw_mem.vk.size = sizeof(host_rw_buf);
   host_rw_mem.bo = &host_rw_bo;
   host_rw_mem.map = host_rw_buf;

   struct agx_bo host_ro_bo = {
      .size = sizeof(host_ro_buf),
      .flags = AGX_BO_HOST_PTR | AGX_BO_READONLY,
      ._map = host_ro_buf,
      ._map_size = sizeof(host_ro_buf),
   };
   struct hk_device_memory host_ro_mem = {0};
   vk_object_base_init(&f.dev.vk, &host_ro_mem.vk.base,
                       VK_OBJECT_TYPE_DEVICE_MEMORY);
   host_ro_mem.vk.size = sizeof(host_ro_buf);
   host_ro_mem.bo = &host_ro_bo;
   host_ro_mem.map = host_ro_buf;

   /* Explicit subrange + VK_WHOLE_SIZE clamped to mem->vk.size (2048), batched
    * behind a single fence. */
   const VkMappedMemoryRange wb_ranges[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
         .memory = hk_device_memory_to_handle(&wb_mem),
         .offset = 128,
         .size = 512,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
         .memory = hk_device_memory_to_handle(&wb_mem),
         .offset = 1024,
         .size = VK_WHOLE_SIZE,
      },
   };
   reset_flushes();
   assert(hk_FlushMappedMemoryRanges(dev, 2, wb_ranges) == VK_SUCCESS);
   assert(flush_count == 2);
   assert(fence_count == 1);
   assert(find_flush(wb_buf + 128, 512));
   assert(find_flush(wb_buf + 1024, 1024));

   /* Writable HOST_PTR flushes; WC and read-only HOST_PTR skip dc civac. */
   const VkMappedMemoryRange mixed_ranges[3] = {
      {
         .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
         .memory = hk_device_memory_to_handle(&wc_mem),
         .offset = 0,
         .size = VK_WHOLE_SIZE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
         .memory = hk_device_memory_to_handle(&host_ro_mem),
         .offset = 0,
         .size = VK_WHOLE_SIZE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
         .memory = hk_device_memory_to_handle(&host_rw_mem),
         .offset = 256,
         .size = 768,
      },
   };
   reset_flushes();
   assert(hk_FlushMappedMemoryRanges(dev, 3, mixed_ranges) == VK_SUCCESS);
   assert(flush_count == 1);
   assert(fence_count == 1);
   assert(find_flush(host_rw_buf + 256, 768));

   /* Unmapped WB memory and out-of-bounds offset skip cleanly without fencing. */
   wb_mem.map = NULL;
   reset_flushes();
   assert(hk_FlushMappedMemoryRanges(dev, 1, &wb_ranges[0]) == VK_SUCCESS);
   assert(flush_count == 0 && fence_count == 0);

   wb_mem.map = wb_buf;
   const VkMappedMemoryRange oob_range = {
      .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .memory = hk_device_memory_to_handle(&wb_mem),
      .offset = 2048,
      .size = 64,
   };
   reset_flushes();
   assert(hk_FlushMappedMemoryRanges(dev, 1, &oob_range) == VK_SUCCESS);
   assert(flush_count == 0 && fence_count == 0);

   vk_object_base_finish(&host_ro_mem.vk.base);
   vk_object_base_finish(&host_rw_mem.vk.base);
   vk_object_base_finish(&wc_mem.vk.base);
   vk_object_base_finish(&wb_mem.vk.base);
   fixture_fini(&f);
   printf("PASS test_flush_mapped_memory_ranges\n");
}

/* 5. A trimmed compute root leaves the graphics-only gap before the push
 *    constants unwritten, and reuse does not compare it. */
static void
test_compute_root_reuse_ignores_draw_gap(void)
{
   struct fixture f;
   fixture_init(&f);

   struct hk_descriptor_state *desc = &f.cmd.state.cs.descriptors;
   const size_t cs_end_B =
      hk_root_descriptor_offset(cs) + sizeof(desc->root.cs);
   assert(cs_end_B < hk_root_descriptor_offset(push));

   struct hk_shader push_cs = {0};
   push_cs.root_descriptor_size = hk_root_descriptor_offset(push) + 32;

   desc->root.push[0] = 0x11;
   desc->generation = 1;
   const uint64_t r1 = upload_checked_compute_root(&f, &push_cs);
   const struct hk_cmd_bo *root_bo = f.cmd.uploader.root.current_bo;
   ((uint8_t *)root_bo->map)[r1 - root_bo->addr + cs_end_B] ^= 0xff;
   assert(upload_checked_compute_root(&f, &push_cs) == r1);

   desc->root.push[0] = 0x22;
   desc->generation = 2;
   const uint64_t r2 = upload_checked_compute_root(&f, &push_cs);
   assert(r2 >= r1 + push_cs.root_descriptor_size);

   fixture_fini(&f);
   printf("PASS test_compute_root_reuse_ignores_draw_gap\n");
}

/* 6. Stack-buffer VDM_STREAM_LINK packing (hk_draw_indirect_count_vdm_truncate)
 *    + hk_cmd_buffer_mark_stream_linked_gpu(patch_addr) marks the patch site's
 *    stream_only BO as stream_linked so cache publication flushes its full
 *    used_size rather than taking the unlinked shortcut. */
static void
test_stack_vdm_jump_marks_patch_bo_linked(void)
{
   struct fixture f;
   fixture_init(&f);

   const uint32_t root_sz = hk_cs_root_size(AGX_CHIP_G17P, false);
   struct agx_ptr s1_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s1_ptr.cpu);
   struct hk_cmd_bo *bo_patch = f.cmd.uploader.streams.current_bo;
   assert(bo_patch && bo_patch->stream_only && !bo_patch->stream_linked);

   struct hk_cs *cs = hk_cs_create_at(&f.cmd, false, s1_ptr);
   assert(cs);
   list_addtail(&cs->node, &f.cmd.control_streams);
   cs->current = (uint8_t *)cs->start + 512;

   /* Allocate a second non-stream_only target in uploader.main so
    * hk_cmd_buffer_emit_cs_jump() on a stack buffer cannot mark bo_patch
    * through either current or raw_target. */
   struct agx_ptr target = hk_pool_alloc(&f.cmd, 256, 64);
   assert(target.cpu);

   uint32_t skip_words[2] = {0, 0};
   void *end = hk_cmd_buffer_emit_cs_jump(&f.cmd, skip_words, target.gpu, true);
   assert((uint8_t *)end == (uint8_t *)skip_words + sizeof(skip_words));
   assert(!bo_patch->stream_linked);

   /* Leave the CS unlinked in both cases. Otherwise publication marks its
    * start BO independently and masks a missing patch-site mark.
    */
   assert(!cs->stream_linked);
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(find_flush(cs->start, 512));
   assert(!find_flush(bo_patch->map, root_sz));

   hk_cmd_buffer_mark_stream_linked_gpu(&f.cmd, s1_ptr.gpu + 128);
   assert(bo_patch->stream_linked);

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(find_flush(bo_patch->map, root_sz));
   assert(!find_flush(cs->start, 512));

   fixture_fini(&f);
   printf("PASS test_stack_vdm_jump_marks_patch_bo_linked\n");
}

static void
test_g18g_cached_cmd_memory_and_uploaders(void)
{
   struct fixture f;
   fixture_init(&f);
   f.dev.dev.chip = AGX_CHIP_G18G;

   assert(hk_g17p_cached_cmd_memory(&f.dev.dev));

   /* G18G VDM roots match M5 (32 KiB) and G18G CDM roots shrink from 64 KiB
    * to 32 KiB (HK_G18_CDM_ROOT_SIZE) while fitting a full 256-launch batch
    * plus the final 0x2000 reservation without overflowing into a CDM link. */
   const uint32_t vdm_root_sz = hk_cs_root_size(AGX_CHIP_G18G, false);
   const uint32_t cdm_root_sz = hk_cs_root_size(AGX_CHIP_G18G, true);
   assert(vdm_root_sz == HK_G17P_VDM_ROOT_SIZE);
   assert(cdm_root_sz == HK_G18_CDM_ROOT_SIZE);
   assert(hk_cs_space_fits(cdm_root_sz - HK_HOST_WRITE_FLUSH_SIZE -
                              (HK_AGX3D_BATCH_LAUNCHES - 1u) * 48u,
                           0x2000u, AGX_CDM_STREAM_LINK_LENGTH));

   /* Two 32 KiB G18G roots share one 64 KiB stream_only BO. */
   struct agx_ptr s_ptr = hk_pool_cs_alloc(&f.cmd, cdm_root_sz, 1024);
   assert(s_ptr.cpu != NULL && s_ptr.gpu != 0);
   struct hk_cmd_bo *s_bo = f.cmd.uploader.streams.current_bo;
   assert(s_bo && s_bo->stream_only && !s_bo->stream_linked);
   struct agx_ptr s_ptr2 = hk_pool_cs_alloc(&f.cmd, vdm_root_sz, 1024);
   assert(s_ptr2.cpu != NULL && s_ptr2.gpu != 0);
   assert(f.cmd.uploader.streams.current_bo == s_bo);
   assert(f.cmd.uploader.main.current_bo == NULL);

   /* Root descriptor tables allocate from CPU-cached uploader.root and reuse
    * identical uploads without allocating a second root. */
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS;
   f.cmd.state.cs.descriptors.generation = 1;
   const uint64_t r1 = upload_checked_compute_root(&f, NULL);
   assert(f.cmd.uploader.root.cpu_cached);
   assert(upload_checked_compute_root(&f, NULL) == r1);

   fixture_fini(&f);
   printf("PASS test_g18g_cached_cmd_memory_and_uploaders\n");
}

/* 8. AGX2 (G13/G14) write-combined slab-span sub-allocation (#2647):
 *    Small recordings share 16 KiB spans from WC slabs (MAIN without
 *    AGX_BO_WRITEBACK, USC with AGX_BO_LOW_VA only) with zero cache flushes,
 *    while >16 KiB allocations still take full 128 KiB BOs and HK_CMD_BO_ROOT
 *    retains AGX_BO_WRITEBACK when slabs are uncached. */
static void
test_agx2_wc_cmd_spans_for_chip(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f);
   f.pdev.dev.chip = chip;
   f.dev.dev.chip = chip;
   assert(!hk_g17p_cached_cmd_memory(&f.dev.dev));

   const unsigned live_before = bo_live_count;
   bo_create_count = 0;
   bo_create_bytes = 0;

   struct hk_cmd_buffer cmds[16];
   memset(cmds, 0, sizeof(cmds));
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      cmds[i].vk.base.device = &f.dev.vk;
      cmds[i].vk.pool = &f.pool.vk;
      list_inithead(&cmds[i].uploader.main.bos);
      list_inithead(&cmds[i].uploader.usc.bos);
      list_inithead(&cmds[i].uploader.root.bos);
      list_inithead(&cmds[i].vdm_allocations);
      list_inithead(&cmds[i].control_streams);

      struct agx_ptr pm = hk_pool_alloc(&cmds[i], 512, 16);
      struct agx_ptr pu = hk_pool_usc_alloc(&cmds[i], 512, 16);
      assert(pm.cpu && pm.gpu);
      assert(pu.cpu && pu.gpu);

      struct hk_cmd_bo *mbo = cmds[i].uploader.main.current_bo;
      struct hk_cmd_bo *ubo = cmds[i].uploader.usc.current_bo;
      assert(mbo && mbo->span != NULL && mbo->size == HK_CMD_SPAN_SIZE);
      assert(ubo && ubo->span != NULL && ubo->size == HK_CMD_SPAN_SIZE);
      assert((mbo->bo->flags & (AGX_BO_WRITEBACK | AGX_BO_LOW_VA)) == 0);
      assert((ubo->bo->flags & AGX_BO_WRITEBACK) == 0);
      assert((ubo->bo->flags & AGX_BO_LOW_VA) != 0);
      assert(!cmds[i].uploader.main.cpu_cached);
      assert(!cmds[i].uploader.usc.cpu_cached);

      reset_flushes();
      assert(!hk_cmd_buffer_publish_cached_uploads(&cmds[i]));
      assert(flush_count == 0 && fence_count == 0);
   }

   /* 16 MAIN + 16 USC spans pack into 2 slabs per class (128 KiB + 256 KiB):
    * 4 BOs / 768 KiB total instead of 32 whole 128 KiB BOs (4 MiB). */
   assert(bo_create_count == 4);
   assert(bo_create_bytes == 2 * (HK_CMD_BO_SIZE + 2 * HK_CMD_BO_SIZE));

   /* First 8 spans share slab #1 with distinct 16 KiB-aligned GPU addresses. */
   struct agx_bo *first_main_slab = cmds[0].uploader.main.current_bo->bo;
   struct agx_bo *first_usc_slab = cmds[0].uploader.usc.current_bo->bo;
   for (unsigned i = 1; i < 8; ++i) {
      assert(cmds[i].uploader.main.current_bo->bo == first_main_slab);
      assert(cmds[i].uploader.usc.current_bo->bo == first_usc_slab);
      assert((cmds[i].uploader.main.current_bo->addr & (HK_CMD_SPAN_SIZE - 1)) == 0);
      assert(cmds[i].uploader.main.current_bo->addr !=
             cmds[i - 1].uploader.main.current_bo->addr);
   }

   /* Overflowing a 16 KiB span rolls over to a full 128 KiB WC BO. */
   struct agx_ptr overflow = hk_pool_alloc(&cmds[0], 20000, 16);
   assert(overflow.cpu && overflow.gpu);
   struct hk_cmd_bo *ov_bo = cmds[0].uploader.main.current_bo;
   assert(ov_bo && ov_bo->span == NULL && ov_bo->size == HK_CMD_BO_SIZE);
   assert((ov_bo->bo->flags & AGX_BO_WRITEBACK) == 0);

   /* Return all recordings to pool and verify zero-alloc span reuse. */
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &cmds[i].uploader.main.bos);
      hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_USC, &cmds[i].uploader.usc.bos);
   }
   assert(f.pool.num_free_spans[HK_CMD_BO_MAIN][HK_CMD_SPAN_BUCKET_SMALL] == 16);
   assert(f.pool.num_free_spans[HK_CMD_BO_USC][HK_CMD_SPAN_BUCKET_SMALL] == 16);
   assert(f.pool.num_free_bos[HK_CMD_BO_MAIN] == 1);

   /* First allocation > 16 KiB on an empty uploader takes a full 128 KiB BO. */
   struct agx_ptr big = hk_pool_alloc(&f.cmd, 20000, 16);
   assert(big.cpu && f.cmd.uploader.main.current_bo->span == NULL);
   assert(f.cmd.uploader.main.current_bo->size == HK_CMD_BO_SIZE);

   /* Recycled spans satisfy new small recordings with zero new BOs. */
   const unsigned creates_before_reuse = bo_create_count;
   memset(&cmds[0].uploader, 0, sizeof(cmds[0].uploader));
   list_inithead(&cmds[0].uploader.main.bos);
   list_inithead(&cmds[0].uploader.usc.bos);
   list_inithead(&cmds[0].uploader.root.bos);
   assert(hk_pool_alloc(&cmds[0], 256, 16).cpu);
   assert(hk_pool_usc_alloc(&cmds[0], 256, 16).cpu);
   assert(bo_create_count == creates_before_reuse);
   assert(cmds[0].uploader.main.current_bo->span != NULL);
   assert(cmds[0].uploader.usc.current_bo->span != NULL);
   hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &cmds[0].uploader.main.bos);
   hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_USC, &cmds[0].uploader.usc.bos);

   /* HK_CMD_BO_ROOT always requires AGX_BO_WRITEBACK and must not sub-allocate
    * from an uncached HK_CMD_SLAB_MAIN slab. */
   bool root_cached = false;
   struct agx_ptr pr = hk_pool_alloc_from_cached(
      &f.cmd, &f.cmd.uploader.root, 256, 16, HK_CMD_BO_ROOT, &root_cached);
   assert(pr.cpu && pr.gpu && root_cached);
   struct hk_cmd_bo *rbo = f.cmd.uploader.root.current_bo;
   assert(rbo && rbo->span == NULL && rbo->size == HK_CMD_BO_SIZE);
   assert((rbo->bo->flags & AGX_BO_WRITEBACK) != 0);

   fixture_fini(&f);
   assert(bo_live_count == live_before);
}

static void
test_agx2_wc_cmd_spans(void)
{
   test_agx2_wc_cmd_spans_for_chip(AGX_CHIP_G13G);
   test_agx2_wc_cmd_spans_for_chip(AGX_CHIP_G14G);
   printf("PASS test_agx2_wc_cmd_spans\n");
}

/* 9. AGX2 control-stream roots allocate from uploader.streams (64 KiB WC
 *    stream spans) at 16 KiB each, packing up to four streams per recording
 *    with zero 128 KiB whole BOs, and link cleanly when a pass outgrows its
 *    16 KiB root. */
static void
test_agx2_stream_spans_for_chip(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f);
   f.pdev.dev.chip = chip;
   f.dev.dev.chip = chip;

   assert(hk_cs_root_size(chip, false) == HK_AGX2_CS_ROOT_SIZE);
   assert(hk_cs_root_size(chip, true) == HK_AGX2_CS_ROOT_SIZE);
   assert(hk_cs_space_fits(HK_AGX2_CS_ROOT_SIZE, HK_GFX_DRAW_RESERVATION,
                           AGX_VDM_STREAM_LINK_LENGTH));
   assert(hk_cs_space_fits(HK_AGX2_CS_ROOT_SIZE, 0x2000,
                           AGX_CDM_STREAM_LINK_LENGTH));

   const unsigned live_before = bo_live_count;
   bo_create_count = 0;
   bo_create_bytes = 0;

   struct hk_cmd_buffer cmds[16];
   memset(cmds, 0, sizeof(cmds));
   struct hk_cs *first_vdm = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      cmds[i].vk.base.device = &f.dev.vk;
      cmds[i].vk.pool = &f.pool.vk;
      list_inithead(&cmds[i].uploader.main.bos);
      list_inithead(&cmds[i].uploader.usc.bos);
      list_inithead(&cmds[i].uploader.root.bos);
      list_inithead(&cmds[i].vdm_allocations);
      list_inithead(&cmds[i].control_streams);

      /* Typical small recording: MAIN + USC upload + up to 4 CS roots. */
      assert(hk_pool_alloc(&cmds[i], 512, 16).cpu);
      assert(hk_pool_usc_alloc(&cmds[i], 512, 16).cpu);

      struct hk_cmd_bo *mbo = cmds[i].uploader.main.current_bo;
      struct hk_cmd_bo *ubo = cmds[i].uploader.usc.current_bo;
      assert(mbo && mbo->span != NULL && mbo->size == HK_CMD_SPAN_SIZE);
      assert(ubo && ubo->span != NULL && ubo->size == HK_CMD_SPAN_SIZE);

      struct hk_cmd_bo *sbo = NULL;
      for (unsigned s = 0; s < 4; ++s) {
         struct hk_cs *cs = hk_cs_create(&cmds[i], (s & 1) != 0);
         assert(cs != NULL);
         assert(cs->root_size == HK_AGX2_CS_ROOT_SIZE);
         assert((cs->addr & 1023) == 0);
         list_addtail(&cs->node, &cmds[i].control_streams);
         if (i == 0 && s == 0)
            first_vdm = cs;

         if (s == 0) {
            sbo = cmds[i].uploader.streams.current_bo;
            assert(sbo && sbo != mbo && sbo->span != NULL);
            assert(sbo->size == HK_CMD_STREAM_SPAN_SIZE);
            assert(sbo->stream_only && !sbo->stream_linked);
            assert((sbo->bo->flags & AGX_BO_WRITEBACK) == 0);
         } else {
            /* All four 16 KiB roots share the single 64 KiB stream span. */
            assert(cmds[i].uploader.streams.current_bo == sbo);
         }
      }
      assert(cmds[i].uploader.streams.offset == HK_CMD_STREAM_SPAN_SIZE);
      /* MAIN span was never evicted or overflowed by CS roots. */
      assert(cmds[i].uploader.main.current_bo == mbo);
      assert(cmds[i].uploader.main.offset == 512);
   }

   /* Zero whole 128 KiB BOs were allocated for any of the 16 recordings:
    * every MAIN BO on every cmd is a slab span (1 SMALL + 1 STREAM = 2). */
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      unsigned n_small = 0, n_stream = 0;
      list_for_each_entry(struct hk_cmd_bo, bo, &cmds[i].uploader.main.bos,
                          link) {
         assert(bo->span != NULL);
         if (bo->size == HK_CMD_SPAN_SIZE)
            n_small++;
         else if (bo->size == HK_CMD_STREAM_SPAN_SIZE)
            n_stream++;
         else
            assert(!"unexpected BO size");
      }
      assert(n_small == 1 && n_stream == 1);
   }

   /* Outgrowing a 16 KiB AGX2 root links cleanly to a 64 KiB continuation. */
   assert(first_vdm && !first_vdm->stream_linked);
   first_vdm->current =
      (uint8_t *)first_vdm->end - HK_GFX_DRAW_RESERVATION - HK_CS_SPACE_PADDING;
   hk_ensure_cs_has_space(&cmds[0], first_vdm, HK_GFX_DRAW_RESERVATION);
   assert(!vk_command_buffer_has_error(&cmds[0].vk));
   assert(first_vdm->stream_linked);
   assert((size_t)((uint8_t *)first_vdm->end - (uint8_t *)first_vdm->current) ==
          65536u);

   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i) {
      list_for_each_entry_safe(struct hk_cs, cs, &cmds[i].control_streams, node) {
         list_del(&cs->node);
         hk_cs_destroy(cs);
      }
      hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &cmds[i].uploader.main.bos);
      hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_USC, &cmds[i].uploader.usc.bos);
   }
   assert(f.pool.num_free_spans[HK_CMD_BO_MAIN][HK_CMD_SPAN_BUCKET_SMALL] == 16);
   assert(f.pool.num_free_spans[HK_CMD_BO_MAIN][HK_CMD_SPAN_BUCKET_STREAM] == 16);
   assert(f.pool.num_free_spans[HK_CMD_BO_USC][HK_CMD_SPAN_BUCKET_SMALL] == 16);

   fixture_fini(&f);
   assert(bo_live_count == live_before);
}

static void
test_agx2_stream_spans(void)
{
   test_agx2_stream_spans_for_chip(AGX_CHIP_G13G);
   test_agx2_stream_spans_for_chip(AGX_CHIP_G14G);
   printf("PASS test_agx2_stream_spans\n");
}

/* 11. hk_ensure_cs_has_space() allocates continuation chunks from
 *     uploader.streams, cleans the finished chunk's exact written bytes on
 *     jump, keeps both stream BOs unlinked for exact publication of the final
 *     chunk + any patched chunk-0 agx3_vdm_barrier_ptr, and always fences via
 *     uploader.streams.needs_clean even when the final chunk has 0 written
 *     bytes. */
static void
test_chunk_only_linked_stream_flush_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   /* Keep uploader.main untouched so we verify continuation chunks never
    * spill into or evict uploader.main. */
   struct hk_cs *cs = hk_cs_create(&f.cmd, false);
   assert(cs != NULL);
   list_addtail(&cs->node, &f.cmd.control_streams);
   struct hk_cmd_bo *bo0 = f.cmd.uploader.streams.current_bo;
   assert(bo0 && bo0->stream_only && !bo0->stream_linked);
   assert(f.cmd.uploader.main.current_bo == NULL);

   /* Simulate a render-start VDM barrier word in chunk 0 and fill chunk 0 to
    * the jump threshold. */
   cs->agx3_vdm_barrier_ptr = (uint32_t *)((uint8_t *)cs->start + 16);
   const size_t pre_jump =
      (size_t)((uint8_t *)cs->end - (uint8_t *)cs->start) -
      HK_GFX_DRAW_RESERVATION - HK_CS_SPACE_PADDING;
   cs->current = (uint8_t *)cs->start + pre_jump;

   reset_flushes();
   hk_ensure_cs_has_space(&f.cmd, cs, HK_GFX_DRAW_RESERVATION);
   assert(!vk_command_buffer_has_error(&f.cmd.vk));
   struct hk_cmd_bo *bo1 = f.cmd.uploader.streams.current_bo;
   assert(bo1 && bo1 != bo0 && bo1->stream_only && !bo1->stream_linked);
   assert(!bo0->stream_linked);
   assert(f.cmd.uploader.main.current_bo == NULL);
   assert(cs->stream_linked && cs->chunk_only_linked);
   assert(f.cmd.uploader.streams.needs_clean);
   /* Finished chunk 0 was cleaned on jump with exact [start, link_end) length,
    * without a synchronous fence. */
   assert(fence_count == 0);
   assert(flush_count == 1);
   assert(flushes[0].start == cs->start);
   assert(flushes[0].size > pre_jump && flushes[0].size < bo0->size);

   /* Write 192 bytes in chunk 1; publish cleans only the 4-byte chunk-0
    * agx3_vdm_barrier_ptr + 192 bytes of chunk 1 (not 64 KiB of either BO). */
   cs->current = (uint8_t *)cs->chunk.cpu + 192;
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 2);
   assert(find_flush(cs->agx3_vdm_barrier_ptr, sizeof(uint32_t)));
   assert(find_flush(cs->chunk.cpu, 192));
   assert(!find_flush(bo0->map, bo0->size));
   assert(!find_flush(bo1->map, bo1->size));
   assert(!f.cmd.uploader.streams.needs_clean);

   /* Even with 0 bytes written in a continuation chunk and no barrier pointer,
    * streams.needs_clean guarantees publish_cached_uploads() still fences the
    * jump-time clean. */
   cs->agx3_vdm_barrier_ptr = NULL;
   cs->current = cs->chunk.cpu;
   f.cmd.uploader.streams.needs_clean = true;
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 0);
   assert(!f.cmd.uploader.streams.needs_clean);

   fixture_fini(&f);
   printf("PASS test_chunk_only_linked_stream_flush_bounds\n");
}

/* 12. A G18 indirect launch seeds its stream with a 48-byte no-op launch and
 *     HK_CS_SPACE_PADDING zeroed read-ahead bytes, but advances the stream's
 *     current pointer over the launch alone. Exact-extent publication stops at
 *     current, so every byte the seed dirtied must still be clean, behind one
 *     fence, once hk_cmd_buffer_publish_cached_uploads() returns. */
static void
test_g18_indirect_stream_padding_cleaned(void)
{
   struct fixture f;
   fixture_init(&f);
   f.dev.dev.chip = AGX_CHIP_G18G;
   assert(hk_g17p_cached_cmd_memory(&f.dev.dev));

   uint32_t noop_tmpl[12];
   memset(noop_tmpl, 0x5a, sizeof(noop_tmpl));

   /* The stream as hk_g18_emit_indirect_launch() leaves it: a seeded root,
    * sealed after its one launch. */
   reset_flushes();
   struct agx_ptr root =
      hk_g18_indirect_stream_alloc(&f.cmd, noop_tmpl, sizeof(noop_tmpl));
   assert(f.cmd.uploader.streams.needs_clean);
   assert(root.cpu != NULL && root.gpu != 0);
   assert(memcmp(root.cpu, noop_tmpl, sizeof(noop_tmpl)) == 0);
   struct hk_cmd_bo *bo = f.cmd.uploader.streams.current_bo;
   assert(bo && bo->stream_only && !bo->stream_linked);
   struct hk_cs *cs = hk_cs_create_at(&f.cmd, true, root);
   assert(cs != NULL);
   list_addtail(&cs->node, &f.cmd.control_streams);
   cs->current = (uint8_t *)cs->current + sizeof(noop_tmpl);
   cs->stats.cmds = 1;
   cs->g18_dispatch_sealed = true;
   assert(fence_count == 0);

   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flushes_cover(root.cpu, sizeof(noop_tmpl) + HK_CS_SPACE_PADDING));
   /* The stream BO stays on the exact-extent path. */
   assert(!find_flush(bo->map, bo->size));
   assert(!f.cmd.uploader.streams.needs_clean);

   fixture_fini(&f);
   printf("PASS test_g18_indirect_stream_padding_cleaned\n");
}

static void
test_rt_launch_slot_read_ahead(void)
{
   struct fixture f;
   fixture_init(&f);

   /* Leave one aligned slot and the required read-ahead in the first BO. */
   const uint32_t tail = HK_CMD_BO_SIZE - HK_CS_SPACE_PADDING - 64;
   assert(hk_pool_alloc(&f.cmd, tail, 64).cpu);
   struct hk_uploader *u = &f.cmd.uploader.main;
   struct hk_cmd_bo *first = u->current_bo;
   struct agx_ptr slot = hk_pool_alloc_rt_launch(&f.cmd);
   assert(slot.cpu && slot.gpu == first->addr + tail);
   assert(u->offset == tail + HK_RT_LAUNCH_SLOT_B);

   /* Ordinary uploads can reuse the tail. The next launch would fit in
    * the last cache line, but its command fetch would cross the mapping.
    */
   assert(hk_pool_alloc(&f.cmd, HK_CS_SPACE_PADDING - 64, 64).cpu);
   assert(u->offset == HK_CMD_BO_SIZE - 64);
   slot = hk_pool_alloc_rt_launch(&f.cmd);
   assert(slot.cpu && u->current_bo != first);
   assert(slot.gpu == u->base && !(slot.gpu & 63));
   assert(u->offset == HK_RT_LAUNCH_SLOT_B);
   assert(u->capacity - u->offset >= HK_CS_SPACE_PADDING);
   assert(first->used_size == HK_CMD_BO_SIZE - 64);

   fixture_fini(&f);
}

/* 14. agx_bo_sync_for_device() cleans and invalidates (dc civac) mapped
 *     writable CPU-cached BOs (AGX_BO_WRITEBACK and writable AGX_BO_HOST_PTR),
 *     clamps to _map_size, skips WC/unmapped/read-only host pointers, and
 *     hk_update_physical_sparse_map() flushes both updated bitmap words and
 *     the 16-byte header. */
static void
test_bo_sync_for_device_and_physical_sparse_map(void)
{
   struct fixture f;
   fixture_init(&f);

   uint8_t wb_buf[4096] = {0};
   uint8_t wc_buf[4096] = {0};
   uint8_t host_rw_buf[4096] = {0};
   uint8_t host_ro_buf[4096] = {0};

   struct agx_bo wb_bo = {
      .dev = &f.dev.dev,
      .size = sizeof(wb_buf),
      .flags = AGX_BO_WRITEBACK,
      ._map = wb_buf,
      ._map_size = 2048,
   };
   struct agx_bo wb_gpu_ro_bo = {
      .dev = &f.dev.dev,
      .size = sizeof(wb_buf),
      .flags = AGX_BO_WRITEBACK | AGX_BO_READONLY,
      ._map = wb_buf,
   };
   struct agx_bo wb_unmapped_bo = {
      .dev = &f.dev.dev,
      .size = sizeof(wb_buf),
      .flags = AGX_BO_WRITEBACK,
   };
   struct agx_bo wc_bo = {
      .dev = &f.dev.dev,
      .size = sizeof(wc_buf),
      .flags = 0,
      ._map = wc_buf,
   };
   struct agx_bo host_rw_bo = {
      .dev = &f.dev.dev,
      .size = sizeof(host_rw_buf),
      .flags = AGX_BO_HOST_PTR,
      ._map = host_rw_buf,
   };
   struct agx_bo host_ro_bo = {
      .dev = &f.dev.dev,
      .size = sizeof(host_ro_buf),
      .flags = AGX_BO_HOST_PTR | AGX_BO_READONLY,
      ._map = host_ro_buf,
   };

   /* Mapped WB BO clamps to _map_size (2048) and skips size == 0. */
   reset_flushes();
   assert(agx_bo_sync_for_device(&wb_bo, 1024, 2048) == 0);
   assert(agx_bo_sync_for_device(&wb_bo, 2048, 512) == 0);
   assert(agx_bo_sync_for_device(&wb_bo, 0, 0) == 0);
   assert(init_flush_count == 1);
   assert(find_init_flush(wb_buf + 1024, 1024));

   /* GEM GPU-readonly WB BO and writable userptr both flush; WC, unmapped WB,
    * and read-only userptr must not. */
   reset_flushes();
   assert(agx_bo_sync_for_device(&wb_gpu_ro_bo, 64, 128) == 0);
   assert(agx_bo_sync_for_device(&host_rw_bo, 16, 48) == 0);
   assert(agx_bo_sync_for_device(&wb_unmapped_bo, 0, 256) == 0);
   assert(agx_bo_sync_for_device(&wc_bo, 0, 256) == 0);
   assert(agx_bo_sync_for_device(&host_ro_bo, 0, 256) == 0);
   assert(init_flush_count == 2);
   assert(find_init_flush(wb_buf + 64, 128));
   assert(find_init_flush(host_rw_buf + 16, 48));

   /* hk_update_physical_sparse_map() updates bitmap + header and flushes both. */
   uint32_t sparse_map_mem[AIL_PAGESIZE / sizeof(uint32_t)] = {0};
   struct agx_bo sparse_bo = {
      .dev = &f.dev.dev,
      .size = sizeof(sparse_map_mem),
      .flags = AGX_BO_WRITEBACK | AGX_BO_ZERO_ON_REUSE,
      ._map = sparse_map_mem,
   };
   f.dev.dev.main_heap_base = UINT64_C(0x100000000);
   f.dev.dev.main_heap_size = UINT64_C(1024) * AIL_PAGESIZE;
   f.dev.physical_sparse_map = &sparse_bo;

   reset_flushes();
   assert(hk_update_physical_sparse_map(
             &f.dev, f.dev.dev.main_heap_base + 33 * AIL_PAGESIZE,
             4 * AIL_PAGESIZE, true) == VK_SUCCESS);
   assert(sparse_map_mem[0] == 4);
   assert(sparse_map_mem[4 + 1] == (0xfu << 1));
   assert(init_flush_count == 2);
   assert(find_init_flush((const uint8_t *)sparse_map_mem + 16 + sizeof(uint32_t),
                          sizeof(uint32_t)));
   assert(find_init_flush(sparse_map_mem, 16));
   f.dev.physical_sparse_map = NULL;

   fixture_fini(&f);
   printf("PASS test_bo_sync_for_device_and_physical_sparse_map\n");
}

/* Verify that hk_cmd_buffer_publish_cached_uploads() piggybacks pending
 * descriptor dc civac fences onto its single completion fence when command
 * uploads are dirty, drains the fence on an empty command buffer when
 * descriptor flushes are pending, and emits zero fences on an empty command
 * buffer with no pending descriptor flushes. */
static void
test_desc_flush_fence_hoist_into_cb_publish(void)
{
   struct fixture f;
   fixture_init(&f);

   /* 1. Empty CB + no pending descriptor flush -> 0 fences. */
   hk_desc_clear_unfence_flush();
   reset_flushes();
   assert(!hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 0 && !hk_desc_flush_fence_pending);

   /* 2. Empty CB + pending descriptor flush -> drains 1 fence and clears flag. */
   hk_desc_note_unfence_flush();
   reset_flushes();
   assert(!hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* 3. Dirty CB + pending descriptor flush -> shares the single CB fence. */
   struct agx_ptr p = hk_pool_alloc(&f.cmd, 256, 64);
   assert(p.cpu != NULL);
   hk_desc_note_unfence_flush();
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* 4. hk_FlushMappedMemoryRanges() also clears pending descriptor fence. */
   uint8_t mem_buf[4096] = {0};
   struct agx_bo mem_bo = {
      .dev = &f.dev.dev,
      .size = sizeof(mem_buf),
      .flags = AGX_BO_WRITEBACK,
      ._map = mem_buf,
   };
   struct hk_device_memory mem = {
      .vk = {.size = sizeof(mem_buf)},
      .bo = &mem_bo,
      .map = mem_buf,
   };
   vk_object_base_init(&f.dev.vk, &mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   const VkMappedMemoryRange r = {
      .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .memory = hk_device_memory_to_handle(&mem),
      .offset = 0,
      .size = 256,
   };
   hk_desc_note_unfence_flush();
   reset_flushes();
   assert(hk_FlushMappedMemoryRanges(hk_device_to_handle(&f.dev), 1, &r) ==
          VK_SUCCESS);
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* 5. Direct hk_CmdBindDescriptorSets() flushes a never-updated set's
    *    deferred uncleaned_span and notes the pending fence for CB end. */
   vk_object_base_init(&f.dev.vk, &f.cmd.vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   uint8_t set_buf[256] = {0};
   struct hk_descriptor_set_layout bind_layout = {0};
   vk_object_base_init(&f.dev.vk, &bind_layout.vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   struct vk_pipeline_layout pipe_layout = {0};
   vk_object_base_init(&f.dev.vk, &pipe_layout.base,
                       VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   pipe_layout.set_count = 1;
   pipe_layout.set_layouts[0] = &bind_layout.vk;
   struct hk_descriptor_set bind_set = {0};
   vk_object_base_init(&f.dev.vk, &bind_set.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   bind_set.layout = &bind_layout;
   bind_set.mapped_ptr = set_buf;
   bind_set.addr = UINT64_C(0x60000000);
   bind_set.size = sizeof(set_buf);
   bind_set.cpu_cached = true;
   bind_set.uncleaned_span = hk_desc_uncleaned_pack(0, sizeof(set_buf));

   VkDescriptorSet bind_ds = hk_descriptor_set_to_handle(&bind_set);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(&f.cmd),
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            vk_pipeline_layout_to_handle(&pipe_layout), 0, 1,
                            &bind_ds, 0, NULL);
   assert(bind_set.uncleaned_span == 0);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(find_flush(set_buf, sizeof(set_buf)));
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);
   vk_object_base_finish(&bind_set.base);
   vk_object_base_finish(&pipe_layout.base);
   vk_object_base_finish(&bind_layout.vk.base);

   /* 6. hk_SetEvent() drains a pending descriptor flush fence before setting
    *    the event word visible to waiting GPU work. */
   uint64_t ev_status[2] = {0, 0};
   struct hk_event ev = {0};
   vk_object_base_init(&f.dev.vk, &ev.base, VK_OBJECT_TYPE_EVENT);
   simple_mtx_init(&ev.lock, mtx_plain);
   util_dynarray_init(&ev.ops, NULL);
   ev.status = ev_status;
   hk_desc_note_unfence_flush();
   reset_flushes();
   assert(hk_SetEvent(hk_device_to_handle(&f.dev), hk_event_to_handle(&ev)) ==
          VK_SUCCESS);
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);
   assert(ev_status[0] == HK_EVENT_SET);
   util_dynarray_fini(&ev.ops);
   simple_mtx_destroy(&ev.lock);
   vk_object_base_finish(&ev.base);

   fixture_fini(&f);
   printf("PASS test_desc_flush_fence_hoist_into_cb_publish\n");
}

/* Verify that Ioto arena growth steps through recyclable 16K -> 64K -> 128K
 * slab spans without calling dc civac mid-draw, cleans every retired span to
 * its exact written prefix at publication behind a single fence, recycles all
 * three span sizes in O(1) buckets, and keeps the publication fence when a
 * rare > 128 KiB BO fallback chunk is retired before an empty active chunk. */
static void
test_ioto_arena_deferred_clean_and_bucketed_spans(void)
{
   struct fixture f;
   fixture_init(&f);
   const unsigned bos_before = bo_live_count;

   reset_flushes();

   /* 1. Initial reservation starts at 16 KiB span with zero mid-draw flushes. */
   struct hk_ioto_reservation r1 = {0};
   assert(hk_cmd_reserve_ioto_program(&f.cmd, 4096, "prog1", &r1));
   assert(hk_cmd_publish_ioto_program(&f.cmd, &r1, 3000) == r1.va);
   assert(f.cmd.ioto.span && f.cmd.ioto.capacity == HK_CMD_SPAN_SIZE);
   assert(f.cmd.ioto.cursor == 3000);
   uint8_t *span1_map = f.cmd.ioto.map;
   struct hk_vdm_allocation *span1 = f.cmd.ioto.span;
   assert(flush_count == 0 && fence_count == 0);

   /* 2. Overflow 16 KiB -> grows to 64 KiB stream span, ZERO mid-draw flushes. */
   struct hk_ioto_reservation r2 = {0};
   assert(hk_cmd_reserve_ioto_program(&f.cmd, 15000, "prog2", &r2));
   assert(hk_cmd_publish_ioto_program(&f.cmd, &r2, 14000) == r2.va);
   assert(f.cmd.ioto.span && f.cmd.ioto.capacity == HK_CMD_STREAM_SPAN_SIZE);
   assert(span1->used_size == 3000);
   uint8_t *span2_map = f.cmd.ioto.map;
   struct hk_vdm_allocation *span2 = f.cmd.ioto.span;
   assert(flush_count == 0 && fence_count == 0);

   /* 3. Overflow 64 KiB -> grows to 128 KiB chunk span, ZERO mid-draw flushes. */
   struct hk_ioto_reservation r3 = {0};
   assert(hk_cmd_reserve_ioto_program(&f.cmd, 60000, "prog3", &r3));
   assert(hk_cmd_publish_ioto_program(&f.cmd, &r3, 55000) == r3.va);
   assert(f.cmd.ioto.span && f.cmd.ioto.capacity == HK_CMD_BO_SIZE);
   assert(span2->used_size == 14000);
   uint8_t *span3_map = f.cmd.ioto.map;
   struct hk_vdm_allocation *span3 = f.cmd.ioto.span;
   assert(flush_count == 0 && fence_count == 0);

   /* 4. Publication cleans all 3 spans to their exact written bounds behind 1 fence. */
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 3);
   assert(find_flush(span1_map, 3000));
   assert(find_flush(span2_map, 14000));
   assert(find_flush(span3_map, 55000));

   /* 5. Finishing the arena returns all 3 spans into their distinct O(1) buckets
    *    with used_size cleared, and the next recording reuses the exact same spans
    *    without allocating any new slab BOs. */
   hk_ioto_arena_finish(&f.cmd);
   assert(f.pool.num_free_ioto_spans == 1);
   assert(f.pool.num_free_ioto_stream_spans == 1);
   assert(f.pool.num_free_ioto_chunk_spans == 1);
   assert(span1->used_size == 0 && span2->used_size == 0 && span3->used_size == 0);

   const unsigned bo_creates_before = bo_create_count;
   reset_flushes();
   assert(hk_cmd_reserve_ioto_program(&f.cmd, 1024, "reuse1", &r1));
   assert(hk_cmd_publish_ioto_program(&f.cmd, &r1, 512) == r1.va);
   assert(f.cmd.ioto.span == span1 && f.pool.num_free_ioto_spans == 0);
   assert(hk_cmd_reserve_ioto_program(&f.cmd, 16000, "reuse2", &r2));
   assert(hk_cmd_publish_ioto_program(&f.cmd, &r2, 16000) == r2.va);
   assert(f.cmd.ioto.span == span2 && f.pool.num_free_ioto_stream_spans == 0);
   assert(hk_cmd_reserve_ioto_program(&f.cmd, 50000, "reuse3", &r3));
   assert(hk_cmd_publish_ioto_program(&f.cmd, &r3, 40000) == r3.va);
   assert(f.cmd.ioto.span == span3 && f.pool.num_free_ioto_chunk_spans == 0);
   assert(bo_create_count == bo_creates_before);
   assert(flush_count == 0 && fence_count == 0);

   /* 6. Rare > 128 KiB BO fallback chunk retired before an empty active chunk:
    *    retired BO is cleaned at retirement and publication still emits the fence! */
   struct hk_ioto_reservation r_big = {0};
   const size_t big_sz = HK_CMD_BO_SIZE + 4096;
   assert(hk_cmd_reserve_ioto_program(&f.cmd, big_sz, "big", &r_big));
   assert(hk_cmd_publish_ioto_program(&f.cmd, &r_big, big_sz) == r_big.va);
   assert(!f.cmd.ioto.span && f.cmd.ioto.bo != NULL);
   uint8_t *big_map = f.cmd.ioto.map;
   assert(flush_count == 0);

   /* Grow into a fresh span while leaving the new active chunk empty (cursor == 0). */
   assert(hk_ioto_arena_try_grow(&f.cmd, 256));
   assert(f.cmd.ioto.span != NULL && f.cmd.ioto.cursor == 0);
   assert(f.cmd.ioto.cleaned_retired_bo);
   assert(flush_count == 1 && find_flush(big_map, big_sz));

   /* Clear retired_spans' used_size? No, test that even a fresh CB with only
    * cleaned_retired_bo (no retired_spans, cursor == 0) still emits 1 fence! */
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(!f.cmd.ioto.cleaned_retired_bo);
   /* All 3 earlier slab spans were also cleaned at publish. */
   assert(find_flush(span1_map, 512));
   assert(find_flush(span2_map, 16000));
   assert(find_flush(span3_map, 40000));

   /* Isolated fence test: retired non-span BO followed by empty active span only. */
   hk_ioto_arena_finish(&f.cmd);
   reset_flushes();
   assert(hk_cmd_reserve_ioto_program(&f.cmd, big_sz, "big2", &r_big));
   assert(hk_cmd_publish_ioto_program(&f.cmd, &r_big, big_sz) == r_big.va);
   assert(hk_ioto_arena_try_grow(&f.cmd, 256));
   assert(f.cmd.ioto.cursor == 0 && f.cmd.ioto.cleaned_retired_bo);
   assert(flush_count == 1 && fence_count == 0);
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1 && !f.cmd.ioto.cleaned_retired_bo);

   fixture_fini(&f);
   assert(bo_live_count == bos_before);
   printf("PASS test_ioto_arena_deferred_clean_and_bucketed_spans\n");
}

static void
test_stream_root_sizes(void)
{
   const enum agx_chip linkable[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G17D,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(linkable); ++i) {
      assert(hk_cs_root_size(linkable[i], true) == 16384);
      assert(hk_cs_root_size(linkable[i], false) == 32768);
   }

   assert(hk_cs_root_size(AGX_CHIP_G18G, true) == 32768);
   assert(hk_cs_root_size(AGX_CHIP_UNKNOWN, true) == HK_CS_ROOT_SIZE);
   assert(hk_cs_root_size(AGX_CHIP_UNKNOWN, false) == HK_CS_ROOT_SIZE);
}

int
main(void)
{
   test_stream_root_sizes();
   test_rt_launch_slot_read_ahead();
   test_retired_and_burned_bo_bounds();
   test_retired_vdm_span_bounds();
   test_per_bo_stream_linked_isolation();
   test_root_bos_are_cleaned_to_written_extent(AGX_CHIP_G15G);
   test_root_bos_are_cleaned_to_written_extent(AGX_CHIP_G17P);
   test_root_bos_are_cleaned_to_written_extent(AGX_CHIP_G18G);
   test_compute_root_reuse_ignores_draw_gap();
   test_stack_vdm_jump_marks_patch_bo_linked();
   test_g18g_cached_cmd_memory_and_uploaders();
   test_agx2_wc_cmd_spans();
   test_agx2_stream_spans();
   test_chunk_only_linked_stream_flush_bounds();
   test_g18_indirect_stream_padding_cleaned();
   test_flush_mapped_memory_ranges();
   test_bo_sync_for_device_and_physical_sparse_map();
   test_desc_flush_fence_hoist_into_cb_publish();
   test_ioto_arena_deferred_clean_and_bucketed_spans();
   return 0;
}
