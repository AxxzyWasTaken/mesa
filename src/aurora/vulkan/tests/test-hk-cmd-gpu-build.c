/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only tests for the memory of GPU-built multi-draws (hk_cmd_gpu_alloc()):
 * a draw takes its pieces from a chunk of the recording, not from the slab
 * heaps of the device, an abandoned draw gives everything back, and recordings
 * never share memory. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device_aurora.h"
#include "aurora/lib/agx_va_runtime_hole.h"
#include "util/vma.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"

VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format,
                            ...);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned alignment, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
int __wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                       size_t size_B, uint64_t offset_B, uint32_t flags);
uint64_t __wrap_util_vma_heap_alloc(struct util_vma_heap *heap, uint64_t size,
                                    uint64_t alignment);
uint64_t __real_util_vma_heap_alloc(struct util_vma_heap *heap, uint64_t size,
                                    uint64_t alignment);

VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   return error;
}

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static uint64_t next_va;
static unsigned live_bos;
static bool fail_bo_create;
static enum agx_bo_flags last_bo_flags;
static uint32_t last_bind_flags;
static unsigned bind_calls;
static bool vdm_lock_live;
static struct hk_device dev;

static void
assert_vdm_lock_not_held(void)
{
   if (!vdm_lock_live)
      return;
#if UTIL_FUTEX_SUPPORTED
   assert(p_atomic_read(&dev.vdm.lock.val) == 0);
#else
   assert(mtx_trylock(&dev.vdm.lock.mtx) == thrd_success);
   mtx_unlock(&dev.vdm.lock.mtx);
#endif
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   assert_vdm_lock_not_held();
   /* The GPU writes these slabs: no cached CPU mapping may alias them. */
   assert(!(flags & AGX_BO_WRITEBACK));
   assert(size <= HK_CMD_SLAB_MAX_SIZE);
   if (fail_bo_create)
      return NULL;

   last_bo_flags = flags;
   struct fake_bo *fake = calloc(1, sizeof(*fake));
   assert(fake);
   fake->va = (struct agx_va){.addr = next_va, .size_B = size};
   fake->bo = (struct agx_bo){
      .dev = dev,
      .va = &fake->va,
      .size = size,
      .flags = flags,
      .refcnt = 1,
   };
   next_va += HK_CMD_SLAB_MAX_SIZE;
   live_bos++;
   return &fake->bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   assert_vdm_lock_not_held();
   if (bo && --bo->refcnt == 0) {
      live_bos--;
      free(container_of(bo, struct fake_bo, bo));
   }
}

int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                   size_t size_B, uint64_t offset_B, uint32_t flags)
{
   assert_vdm_lock_not_held();
   if (bo) {
      last_bind_flags = flags;
      bind_calls++;
   }
   return 0;
}

static unsigned heap_allocs;
static unsigned most_holes;

uint64_t
__wrap_util_vma_heap_alloc(struct util_vma_heap *heap, uint64_t size,
                           uint64_t alignment)
{
   heap_allocs++;
   most_holes = MAX2(most_holes, list_length(&heap->holes));
   return __real_util_vma_heap_alloc(heap, size, alignment);
}

struct recorder {
   struct hk_cmd_pool pool;
   struct vk_command_buffer *vk;
   struct hk_cmd_buffer *cmd;
};

static struct hk_instance inst;
static struct hk_physical_device pdev;
static struct recorder rec[2];

static void
begin(struct recorder *r)
{
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(r->cmd), &info) ==
          VK_SUCCESS);
}

static void
setup(enum agx_chip chip)
{
   memset(&inst, 0, sizeof(inst));
   memset(&pdev, 0, sizeof(pdev));
   memset(&dev, 0, sizeof(dev));
   memset(rec, 0, sizeof(rec));
   next_va = UINT64_C(0x8000000000);
   heap_allocs = most_holes = 0;

   vk_object_base_init(NULL, &inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   inst.vk.alloc = *vk_default_allocator();
   vk_object_base_init(NULL, &pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev.vk.instance = &inst.vk;
   pdev.dev.chip = chip;
   pdev.dev.fd = -1;

   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = chip;
   dev.dev.fd = -1;
   simple_mtx_init(&dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&dev.dev.vma_lock, mtx_plain);
   simple_mtx_init(&dev.vdm.lock, mtx_plain);
   vdm_lock_live = true;
   for (unsigned class = 0; class < HK_CMD_SLAB_COUNT; ++class) {
      list_inithead(&dev.vdm.slabs[class]);
      list_inithead(&dev.vdm.full[class]);
   }
   if (hk_g17p_vdm_low_window_enabled(&dev.dev))
      assert(agx_g17p_vdm_alias_heap_init(&dev.dev.g17p_vdm_alias_heap));
   hk_cmd_pending_init(&dev);

   for (unsigned i = 0; i < ARRAY_SIZE(rec); ++i) {
      struct hk_cmd_pool *pool = &rec[i].pool;
      vk_object_base_init(&dev.vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      pool->vk.alloc = *vk_default_allocator();
      list_inithead(&pool->vk.command_buffers);
      list_inithead(&pool->vk.free_command_buffers[0]);
      list_inithead(&pool->vk.free_command_buffers[1]);
      list_inithead(&pool->dirty_cmds);
      for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
         list_inithead(&pool->free_bos[t]);
         for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
            list_inithead(&pool->free_spans[t][b]);
      }
      list_inithead(&pool->free_ioto_spans);
      list_inithead(&pool->free_vdm_spans);
      list_inithead(&pool->free_cs);
      assert(hk_cmd_buffer_ops.create(&pool->vk,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                      &rec[i].vk) == VK_SUCCESS);
      rec[i].cmd = container_of(rec[i].vk, struct hk_cmd_buffer, vk);
      begin(&rec[i]);
   }
}

static void
reset(struct recorder *r)
{
   hk_cmd_buffer_ops.reset(r->vk, 0);
   assert(list_is_empty(&r->cmd->vdm_allocations));
   for (unsigned i = 0; i < HK_CMD_SLAB_GPU_COUNT; ++i)
      assert(!r->cmd->gpu_chunks[i].span && !r->cmd->gpu_chunks[i].cursor);
}

/* Every span went back to its slab, and with the slabs every BO goes. */
static void
teardown(void)
{
   for (unsigned i = 0; i < ARRAY_SIZE(rec); ++i)
      hk_cmd_buffer_ops.destroy(rec[i].vk);
   for (unsigned class = 0; class < HK_CMD_SLAB_COUNT; ++class) {
      assert(list_is_empty(&dev.vdm.full[class]));
      assert(list_length(&dev.vdm.slabs[class]) <= 1);
   }
   hk_device_finish_vdm_slabs(&dev);
   assert(live_bos == 0);
   if (hk_g17p_vdm_low_window_enabled(&dev.dev)) {
      assert(dev.dev.g17p_vdm_alias_heap.free_size ==
             agx_g17p_vdm_alias_heap_capacity());
      util_vma_heap_finish(&dev.dev.g17p_vdm_alias_heap);
   }
   hk_cmd_pending_finish(&dev);
   vdm_lock_live = false;
   simple_mtx_destroy(&dev.cmd_pending_lock);
   simple_mtx_destroy(&dev.vdm.lock);
   simple_mtx_destroy(&dev.dev.vma_lock);
   simple_mtx_destroy(&dev.dev.bo_map_lock);
}

struct range {
   uint64_t start, end;
};

static struct range ranges[16384];
static unsigned num_ranges;

static int
compare_ranges(const void *a, const void *b)
{
   const struct range *x = a, *y = b;
   return x->start < y->start ? -1 : x->start > y->start;
}

static void
check_ranges_disjoint(void)
{
   qsort(ranges, num_ranges, sizeof(ranges[0]), compare_ranges);
   for (unsigned i = 1; i < num_ranges; ++i)
      assert(ranges[i - 1].end <= ranges[i].start);
   num_ranges = 0;
}

/* The span of the recording, or of the draw being built, that holds a piece. */
static struct hk_vdm_allocation *
find_span(struct hk_cmd_buffer *cmd, struct hk_cmd_gpu_build *build,
          uint64_t addr, uint64_t size)
{
   struct list_head *lists[] = {&build->spans, &cmd->vdm_allocations};
   for (unsigned l = 0; l < ARRAY_SIZE(lists); ++l) {
      list_for_each_entry(struct hk_vdm_allocation, span, lists[l], link) {
         if (addr >= span->addr && addr + size <= span->addr + span->size)
            return span;
      }
   }
   return NULL;
}

static struct hk_cmd_gpu_piece
alloc(struct recorder *r, struct hk_cmd_gpu_build *build,
      enum hk_cmd_slab_class class, uint64_t size, uint32_t alignment)
{
   struct hk_cmd_gpu_piece piece = {0};
   assert(hk_cmd_gpu_alloc(r->cmd, build, class, size, alignment, &piece) ==
          VK_SUCCESS);
   assert(piece.addr && piece.addr % alignment == 0);

   const struct hk_vdm_allocation *span =
      find_span(r->cmd, build, piece.addr, size);
   assert(span);
   assert(span->addr % HK_CMD_SPAN_SIZE == 0 &&
          span->size % HK_CMD_SPAN_SIZE == 0);
   assert(piece.alias ==
          (span->alias ? span->alias + (piece.addr - span->addr) : 0));
   return piece;
}

static struct hk_cmd_gpu_piece
draw(struct recorder *r, enum hk_cmd_slab_class class, uint64_t size,
     uint32_t alignment)
{
   struct hk_cmd_gpu_build build;
   hk_cmd_gpu_begin(r->cmd, &build);
   const struct hk_cmd_gpu_piece piece =
      alloc(r, &build, class, size, alignment);
   hk_cmd_gpu_commit(r->cmd, &build);
   assert(list_is_empty(&build.spans));
   return piece;
}

static struct hk_cmd_gpu_chunk *
chunk_of(struct recorder *r, enum hk_cmd_slab_class class)
{
   return &r->cmd->gpu_chunks[class - HK_CMD_SLAB_GPU_FIRST];
}

/* Two command buffers record at the same time, frame after frame. No piece
 * size is a multiple of its alignment, as with most draws. The slab heaps must
 * not see one allocation per draw, nor one hole per live draw. */
static void
test_many_draws(enum agx_chip chip)
{
   const unsigned draws = 1000, frames = 4;
   setup(chip);

   for (unsigned f = 0; f < frames; ++f) {
      heap_allocs = 0;
      for (unsigned i = 0; i < draws; ++i) {
         struct recorder *r = &rec[i % 2];
         const uint32_t records = 1 + (i * 7) % 32;
         const struct {
            enum hk_cmd_slab_class class;
            uint32_t size, alignment;
         } pieces[] = {
            {HK_CMD_SLAB_DATA_GPU, records * 20, 16},
            {HK_CMD_SLAB_DATA_GPU, records * 4, 64},
            {HK_CMD_SLAB_IOTO_GPU, records * 352, 64},
            {HK_CMD_SLAB_VDM_GPU, records * 28 + 20 + HK_CS_SPACE_PADDING, 256},
         };

         struct hk_cmd_gpu_build build;
         hk_cmd_gpu_begin(r->cmd, &build);
         for (unsigned p = 0; p < ARRAY_SIZE(pieces); ++p) {
            const uint64_t addr = alloc(r, &build, pieces[p].class,
                                        pieces[p].size, pieces[p].alignment)
                                     .addr;
            assert(num_ranges < ARRAY_SIZE(ranges));
            ranges[num_ranges++] = (struct range){addr, addr + pieces[p].size};
         }
         hk_cmd_gpu_commit(r->cmd, &build);
      }
      check_ranges_disjoint();
      /* 4 pieces per draw. */
      assert(heap_allocs < 4 * draws / 20);
      assert(most_holes < 32);

      for (unsigned i = 0; i < ARRAY_SIZE(rec); ++i) {
         reset(&rec[i]);
         begin(&rec[i]);
      }
   }
   teardown();
}

static void
test_chunk_growth(void)
{
   setup(AGX_CHIP_G16G);

   /* Two pieces fill the first chunk exactly; each new one is twice as large
    * until the limit. */
   for (unsigned i = 0; i < 2 * (1 + 2 + 4 + 8 + 16 + 16); ++i)
      draw(&rec[0], HK_CMD_SLAB_VDM_GPU, HK_CMD_SPAN_SIZE / 2, 256);

   static const uint32_t expected[] = {16, 32, 64, 128, 256, 256};
   unsigned i = 0;
   list_for_each_entry(struct hk_vdm_allocation, span,
                       &rec[0].cmd->vdm_allocations, link) {
      assert(i < ARRAY_SIZE(expected));
      assert(span->size == expected[i++] * 1024);
   }
   assert(i == ARRAY_SIZE(expected));

   /* The first chunk holds the first piece, whatever its size. */
   draw(&rec[1], HK_CMD_SLAB_DATA_GPU, 40 * 1024, 16);
   assert(chunk_of(&rec[1], HK_CMD_SLAB_DATA_GPU)->span->size == 64 * 1024);

   /* The classes and the command buffers have chunks of their own. */
   assert(!chunk_of(&rec[1], HK_CMD_SLAB_VDM_GPU)->span);
   assert(!chunk_of(&rec[0], HK_CMD_SLAB_DATA_GPU)->span);
   teardown();
}

static void
test_large_pieces(void)
{
   setup(AGX_CHIP_G16G);
   struct recorder *r = &rec[0];
   struct list_head *spans = &r->cmd->vdm_allocations;
   const struct hk_cmd_gpu_chunk *chunk = chunk_of(r, HK_CMD_SLAB_IOTO_GPU);

   /* A large piece leaves the chunk in use. */
   const uint64_t first = draw(r, HK_CMD_SLAB_IOTO_GPU, 100, 64).addr;
   const struct hk_vdm_allocation *span = chunk->span;
   draw(r, HK_CMD_SLAB_IOTO_GPU, HK_CMD_GPU_PIECE_MAX + 1, 64);
   draw(r, HK_CMD_SLAB_IOTO_GPU, HK_CMD_SLAB_MAX_SIZE, 64);
   assert(chunk->span == span && chunk->cursor == 100);
   assert(list_length(spans) == 3);
   assert(draw(r, HK_CMD_SLAB_IOTO_GPU, 100, 64).addr == first + 128);

   /* It goes into the chunk if that has the room. */
   while (chunk->span->size < HK_CMD_GPU_CHUNK_MAX)
      draw(r, HK_CMD_SLAB_IOTO_GPU, HK_CMD_SPAN_SIZE, 64);
   const unsigned before = list_length(spans);
   const uint64_t end = chunk->span->addr + chunk->cursor;
   assert(draw(r, HK_CMD_SLAB_IOTO_GPU, HK_CMD_GPU_PIECE_MAX + 1, 64).addr ==
          end);
   assert(list_length(spans) == before);

   /* Requests that no slab can hold change nothing. */
   const struct hk_cmd_gpu_chunk old = *chunk;
   const uint64_t bad[] = {0, HK_CMD_SLAB_MAX_SIZE + 1, UINT64_MAX};
   for (unsigned i = 0; i < ARRAY_SIZE(bad); ++i) {
      struct hk_cmd_gpu_build build;
      struct hk_cmd_gpu_piece piece;
      hk_cmd_gpu_begin(r->cmd, &build);
      assert(hk_cmd_gpu_alloc(r->cmd, &build, HK_CMD_SLAB_IOTO_GPU, bad[i], 64,
                              &piece) != VK_SUCCESS);
      assert(list_is_empty(&build.spans));
      assert(chunk->span == old.span && chunk->cursor == old.cursor);
      hk_cmd_gpu_abort(r->cmd, &build);
   }
   teardown();
}

static void
test_abort(void)
{
   setup(AGX_CHIP_G16G);
   struct recorder *r = &rec[0];
   struct hk_cmd_gpu_chunk *chunk = chunk_of(r, HK_CMD_SLAB_VDM_GPU);

   for (unsigned recorded = 0; recorded < 2; ++recorded) {
      if (recorded)
         draw(r, HK_CMD_SLAB_VDM_GPU, 5000, 256);
      const struct hk_cmd_gpu_chunk old = *chunk;
      const unsigned spans = list_length(&r->cmd->vdm_allocations);
      uint64_t first = 0;

      /* The draw takes a piece of the chunk in use, a new chunk and a span of
       * its own. The next try gets the same piece of the chunk again. */
      for (unsigned i = 0; i < 1000; ++i) {
         struct hk_cmd_gpu_build build;
         hk_cmd_gpu_begin(r->cmd, &build);
         const uint64_t addr =
            alloc(r, &build, HK_CMD_SLAB_VDM_GPU, 3000, 256).addr;
         alloc(r, &build, HK_CMD_SLAB_VDM_GPU, 60000, 256);
         alloc(r, &build, HK_CMD_SLAB_VDM_GPU, 1 << 20, 256);
         alloc(r, &build, HK_CMD_SLAB_DATA_GPU, 77, 16);
         assert(!i || !recorded || addr == first);
         first = addr;
         hk_cmd_gpu_abort(r->cmd, &build);

         assert(list_is_empty(&build.spans));
         assert(chunk->span == old.span && chunk->cursor == old.cursor);
         assert(!chunk_of(r, HK_CMD_SLAB_DATA_GPU)->span);
         assert(list_length(&r->cmd->vdm_allocations) == spans);
         assert(live_bos <= 4);
      }
      const uint64_t addr = draw(r, HK_CMD_SLAB_VDM_GPU, 3000, 256).addr;
      assert(!recorded || addr == first);
   }
   teardown();
}

/* A reset gives back the memory of that recording only, and the next recording
 * reuses it. */
static void
test_reset(void)
{
   setup(AGX_CHIP_G16G);
   const unsigned draws = 200, rounds = 8;
   struct range kept[200];
   unsigned first_live_bos = 0;

   assert(draws <= ARRAY_SIZE(kept));
   for (unsigned i = 0; i < draws; ++i) {
      const uint64_t addr =
         draw(&rec[1], HK_CMD_SLAB_VDM_GPU, 3001 + i, 256).addr;
      kept[i] = (struct range){addr, addr + 3001 + i};
   }

   for (unsigned round = 0; round < rounds; ++round) {
      for (unsigned i = 0; i < draws; ++i) {
         const uint32_t size = 2003 + (i * 37 + round * 1009) % 9000;
         const uint64_t addr =
            draw(&rec[0], HK_CMD_SLAB_VDM_GPU, size, 256).addr;
         ranges[num_ranges++] = (struct range){addr, addr + size};
      }
      memcpy(ranges + num_ranges, kept, sizeof(kept));
      num_ranges += draws;
      check_ranges_disjoint();

      if (!round)
         first_live_bos = live_bos;
      assert(live_bos <= first_live_bos + 1);
      reset(&rec[0]);
      begin(&rec[0]);
   }
   assert(!list_is_empty(&rec[1].cmd->vdm_allocations));
   teardown();
}

static void
test_out_of_memory(void)
{
   setup(AGX_CHIP_G16G);
   struct recorder *r = &rec[0];
   struct hk_cmd_gpu_build build;
   struct hk_cmd_gpu_piece piece;

   fail_bo_create = true;
   hk_cmd_gpu_begin(r->cmd, &build);
   assert(hk_cmd_gpu_alloc(r->cmd, &build, HK_CMD_SLAB_VDM_GPU, 100, 256,
                           &piece) != VK_SUCCESS);
   assert(list_is_empty(&build.spans));
   assert(!chunk_of(r, HK_CMD_SLAB_VDM_GPU)->span);
   hk_cmd_gpu_abort(r->cmd, &build);
   fail_bo_create = false;

   draw(r, HK_CMD_SLAB_VDM_GPU, 100, 256);
   teardown();
}

/* A18 Pro fetches a sub-stream through an alias of its slab if the slab lies
 * outside the window that VDM records can address. */
static void
test_vdm_alias(void)
{
   setup(AGX_CHIP_G17P);
   assert(!draw(&rec[1], HK_CMD_SLAB_VDM_GPU, 100, 256).alias);

   next_va = AGX_G17P_VDM_USER_LIMIT;
   assert(draw(&rec[1], HK_CMD_SLAB_VDM_GPU, HK_CMD_SLAB_MAX_SIZE, 256).alias);
   unsigned aliased = 0;
   for (unsigned i = 0; i < 500; ++i) {
      const struct hk_cmd_gpu_piece piece =
         draw(&rec[0], HK_CMD_SLAB_VDM_GPU, 2100 + i, 256);
      if (chunk_of(&rec[0], HK_CMD_SLAB_VDM_GPU)->span->addr <
          AGX_G17P_VDM_USER_LIMIT)
         continue;

      uint32_t compact;
      aliased++;
      assert(piece.alias && piece.alias % 256 == 0);
      assert(agx_g17p_vdm_alias_range_valid(piece.alias, 2100 + i));
      assert(agx_g17p_vdm_alias_compact(piece.alias, &compact));
      assert(!draw(&rec[0], HK_CMD_SLAB_DATA_GPU, 20, 16).alias);
   }
   assert(aliased > 400);
   teardown();
}

/* GPU-only command slabs opt into AGX_BO_GPU_CACHED (and propagate
 * AGX_BIND_CACHED onto G17P compact VDM aliases) iff the kernel UAPI exposes
 * cached VM binds. */
static void
test_gpu_cached_slab_flags(void)
{
   /* Negative: without cached-bind support, slabs and aliases stay uncached. */
   setup(AGX_CHIP_G17P);
   dev.dev.asahi_cached_binds = false;
   assert(hk_device_gpu_only_bo_flags(&dev) == 0);

   bind_calls = 0;
   last_bo_flags = 0;
   last_bind_flags = 0;
   next_va = AGX_G17P_VDM_USER_LIMIT;
   assert(draw(&rec[0], HK_CMD_SLAB_VDM_GPU, 256, 256).alias != 0);
   assert((last_bo_flags & AGX_BO_GPU_CACHED) == 0);
   assert(bind_calls == 1);
   assert((last_bind_flags & AGX_BIND_CACHED) == 0);

   last_bo_flags = 0;
   draw(&rec[0], HK_CMD_SLAB_IOTO_GPU, 256, 64);
   assert(last_bo_flags == (AGX_BO_EXEC | AGX_BO_LOW_VA));

   last_bo_flags = 0;
   draw(&rec[0], HK_CMD_SLAB_DATA_GPU, 256, 16);
   assert(last_bo_flags == 0);
   teardown();

   /* Positive: with cached-bind support, all three GPU-only slab classes set
    * AGX_BO_GPU_CACHED and G17P VDM aliases bind with AGX_BIND_CACHED. */
   setup(AGX_CHIP_G17P);
   dev.dev.asahi_cached_binds = true;
   assert(hk_device_gpu_only_bo_flags(&dev) == AGX_BO_GPU_CACHED);

   bind_calls = 0;
   last_bo_flags = 0;
   last_bind_flags = 0;
   next_va = AGX_G17P_VDM_USER_LIMIT;
   assert(draw(&rec[0], HK_CMD_SLAB_VDM_GPU, 256, 256).alias != 0);
   assert(last_bo_flags == AGX_BO_GPU_CACHED);
   assert(bind_calls == 1);
   assert((last_bind_flags & AGX_BIND_CACHED) != 0);

   last_bo_flags = 0;
   draw(&rec[0], HK_CMD_SLAB_IOTO_GPU, 256, 64);
   assert(last_bo_flags == (AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_GPU_CACHED));

   last_bo_flags = 0;
   draw(&rec[0], HK_CMD_SLAB_DATA_GPU, 256, 16);
   assert(last_bo_flags == AGX_BO_GPU_CACHED);
   teardown();
}

int
main(void)
{
   test_many_draws(AGX_CHIP_G16G);
   test_many_draws(AGX_CHIP_G17P);
   test_many_draws(AGX_CHIP_G17S);
   test_chunk_growth();
   test_large_pieces();
   test_abort();
   test_reset();
   test_out_of_memory();
   test_vdm_alias();
   test_gpu_cached_slab_flags();
   printf("test-hk-cmd-gpu-build: PASS\n");
   return 0;
}
