/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Progressive hk_code_heap chunk sizing, low-RAM capping, oversized single-
 * shader fallback, concurrency, and AGX2 device scratch idle trim tests.
 */

#undef NDEBUG

#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "hk_device.h"
#include "hk_shader.h"
#include "util/mesa-blake3.h"
#include "util/u_atomic.h"

#define KIB(n) ((uint64_t)(n) * 1024ull)
#define MIB(n) ((uint64_t)(n) * 1024ull * 1024ull)
#define GIB(n) ((uint64_t)(n) * 1024ull * 1024ull * 1024ull)
#define SEC_NS INT64_C(1000000000)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *backing;
   size_t requested_size;
   bool freed;
};

static struct fake_bo fake_bos[1536];
static uint32_t fake_bo_count;
static uint32_t fake_bo_free_count;
static int fail_create_on_call;
static bool fail_map;
static int64_t fake_now_ns;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
int64_t __wrap_os_time_get_nano(void);

static void
fake_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
             size_t length)
{
   (void)dev;
   (void)bo;
   (void)fixed_addr;
   (void)length;
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)label;
   const uint32_t idx = p_atomic_fetch_add(&fake_bo_count, 1);
   if (fail_create_on_call < 0 || (int)(idx + 1u) == fail_create_on_call)
      return NULL;

   assert(idx < ARRAY_SIZE(fake_bos));
   struct fake_bo *slot = &fake_bos[idx];
   memset(slot, 0, sizeof(*slot));

   const size_t va_align = align > 4096u ? align : 4096u;
   const uint64_t raw_va = UINT64_C(0x10000000) + ((uint64_t)idx + 1u) * MIB(2);
   slot->va.addr = (raw_va + va_align - 1u) & ~(uint64_t)(va_align - 1u);
   slot->va.size_B = size;
   slot->requested_size = size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = size;
   slot->bo.align = align;
   slot->bo.flags = flags;
   if (!fail_map) {
      slot->backing = calloc(1, size);
      assert(slot->backing != NULL);
      slot->bo._map = slot->backing;
      slot->bo._map_size = size;
   }
   p_atomic_set(&slot->bo.refcnt, 1);
   return &slot->bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   const int ref = p_atomic_dec_return(&bo->refcnt);
   assert(ref >= 0);
   if (ref == 0) {
      struct fake_bo *slot = container_of(bo, struct fake_bo, bo);
      assert(!slot->freed);
      slot->freed = true;
      free(slot->backing);
      slot->backing = NULL;
      bo->_map = NULL;
      p_atomic_inc(&fake_bo_free_count);
   }
}

int64_t
__wrap_os_time_get_nano(void)
{
   return p_atomic_read(&fake_now_ns);
}

static void
reset_fakes(void)
{
   for (uint32_t i = 0; i < fake_bo_count && i < ARRAY_SIZE(fake_bos); ++i) {
      free(fake_bos[i].backing);
      fake_bos[i].backing = NULL;
   }
   memset(fake_bos, 0, sizeof(fake_bos));
   fake_bo_count = 0;
   fake_bo_free_count = 0;
   fail_create_on_call = 0;
   fail_map = false;
   fake_now_ns = 10 * SEC_NS;
}

static void
test_max_chunk_size_tiers(void)
{
   assert(hk_code_heap_max_chunk_size(0) == KIB(256));
   assert(hk_code_heap_max_chunk_size(GIB(4)) == KIB(256));
   assert(hk_code_heap_max_chunk_size(GIB(8)) == KIB(256));

   assert(hk_code_heap_max_chunk_size(GIB(8) + 1) == KIB(512));
   assert(hk_code_heap_max_chunk_size(GIB(12)) == KIB(512));
   assert(hk_code_heap_max_chunk_size(GIB(16)) == KIB(512));

   assert(hk_code_heap_max_chunk_size(GIB(16) + 1) == MIB(1));
   assert(hk_code_heap_max_chunk_size(GIB(24)) == MIB(1));
   assert(hk_code_heap_max_chunk_size(GIB(36)) == MIB(1));
   assert(hk_code_heap_max_chunk_size(GIB(64)) == MIB(1));
}

static void
test_progressive_growth_high_ram(void)
{
   reset_fakes();

   struct hk_device dev = {0};
   hk_code_heap_init(&dev.code_heap, GIB(36));

   uint32_t off = 999;
   struct agx_bo *b0 = hk_code_alloc(&dev, 4096, &off);
   assert(b0 != NULL && off == 0);
   assert(b0->size == KIB(128));
   assert((b0->flags & (AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_SHADER_HEAP)) ==
          (AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_SHADER_HEAP));
   assert(p_atomic_read(&b0->refcnt) == 2);

   /* Small follow-up allocations pack into the same 128 KiB chunk, 256 B aligned. */
   struct agx_bo *b1 = hk_code_alloc(&dev, 100, &off);
   assert(b1 == b0 && off == 4096);
   struct agx_bo *b2 = hk_code_alloc(&dev, 64, &off);
   assert(b2 == b0 && off == 4352);
   assert(fake_bo_count == 1);

   /* Overflow 128 KiB -> 256 KiB. */
   struct agx_bo *c1 = hk_code_alloc(&dev, KIB(128), &off);
   assert(c1 != b0 && off == 0);
   assert(c1->size == KIB(256));
   assert(fake_bo_count == 2);

   /* Overflow 256 KiB -> 512 KiB. */
   struct agx_bo *c2 = hk_code_alloc(&dev, KIB(200), &off);
   assert(c2 != c1 && off == 0);
   assert(c2->size == KIB(512));
   assert(fake_bo_count == 3);

   /* Overflow 512 KiB -> 1 MiB. */
   struct agx_bo *c3 = hk_code_alloc(&dev, KIB(400), &off);
   assert(c3 != c2 && off == 0);
   assert(c3->size == MIB(1));
   assert(fake_bo_count == 4);

   /* Overflow 1 MiB -> stays capped at 1 MiB. */
   struct agx_bo *c4 = hk_code_alloc(&dev, KIB(900), &off);
   assert(c4 != c3 && off == 0);
   assert(c4->size == MIB(1));
   assert(fake_bo_count == 5);

   /* Drop all caller refs and tear down heap -> every BO reaches refcnt 0. */
   agx_bo_unreference(&dev.dev, b0);
   agx_bo_unreference(&dev.dev, b1);
   agx_bo_unreference(&dev.dev, b2);
   agx_bo_unreference(&dev.dev, c1);
   agx_bo_unreference(&dev.dev, c2);
   agx_bo_unreference(&dev.dev, c3);
   agx_bo_unreference(&dev.dev, c4);
   assert(fake_bo_free_count == 4); /* c4 still held by dev.code_heap.chunk */

   hk_code_heap_finish(&dev);
   assert(fake_bo_free_count == 5);
}

static void
test_low_ram_caps_and_oversized(void)
{
   /* <= 8 GiB: 128 KiB -> 256 KiB -> 256 KiB, with > 256 KiB dedicated fallback. */
   reset_fakes();
   {
      struct hk_device dev = {0};
      hk_code_heap_init(&dev.code_heap, GIB(8));

      uint32_t off = 1;
      struct agx_bo *a0 = hk_code_alloc(&dev, 4096, &off);
      assert(a0 != NULL && off == 0 && a0->size == KIB(128));

      /* Oversized shader (300 KiB > 256 KiB cap) gets dedicated BO and leaves
       * the active 128 KiB chunk untouched. */
      struct agx_bo *big = hk_code_alloc(&dev, KIB(300), &off);
      assert(big != NULL && big != a0 && off == 0 && big->size == KIB(300));
      assert(p_atomic_read(&big->refcnt) == 1);
      assert(dev.code_heap.chunk == a0);

      /* Next small shader still packs into the existing 128 KiB chunk. */
      struct agx_bo *a1 = hk_code_alloc(&dev, 1024, &off);
      assert(a1 == a0 && off == 4096);

      /* Refills cap at 256 KiB. */
      struct agx_bo *b0 = hk_code_alloc(&dev, KIB(128), &off);
      assert(b0 != a0 && off == 0 && b0->size == KIB(256));
      struct agx_bo *b1 = hk_code_alloc(&dev, KIB(200), &off);
      assert(b1 != b0 && off == 0 && b1->size == KIB(256));

      agx_bo_unreference(&dev.dev, a0);
      agx_bo_unreference(&dev.dev, big);
      agx_bo_unreference(&dev.dev, a1);
      agx_bo_unreference(&dev.dev, b0);
      agx_bo_unreference(&dev.dev, b1);
      hk_code_heap_finish(&dev);
      assert(fake_bo_free_count == fake_bo_count);
   }

   /* <= 16 GiB: 128 KiB -> 256 KiB -> 512 KiB -> 512 KiB. */
   reset_fakes();
   {
      struct hk_device dev = {0};
      hk_code_heap_init(&dev.code_heap, GIB(16));

      uint32_t off = 0;
      struct agx_bo *c0 = hk_code_alloc(&dev, KIB(100), &off);
      assert(c0 && c0->size == KIB(128));
      struct agx_bo *c1 = hk_code_alloc(&dev, KIB(100), &off);
      assert(c1 && c1->size == KIB(256));
      struct agx_bo *c2 = hk_code_alloc(&dev, KIB(200), &off);
      assert(c2 && c2->size == KIB(512));
      struct agx_bo *c3 = hk_code_alloc(&dev, KIB(400), &off);
      assert(c3 && c3->size == KIB(512));

      agx_bo_unreference(&dev.dev, c0);
      agx_bo_unreference(&dev.dev, c1);
      agx_bo_unreference(&dev.dev, c2);
      agx_bo_unreference(&dev.dev, c3);
      hk_code_heap_finish(&dev);
      assert(fake_bo_free_count == fake_bo_count);
   }

   /* Large first shader <= max_chunk steps directly to fitting power-of-two chunk. */
   reset_fakes();
   {
      struct hk_device dev = {0};
      hk_code_heap_init(&dev.code_heap, GIB(36));

      uint32_t off = 1;
      struct agx_bo *c0 = hk_code_alloc(&dev, KIB(300), &off);
      assert(c0 && off == 0 && c0->size == KIB(512));

      /* Remaining 212 KiB of the 512 KiB chunk serves subsequent uploads. */
      struct agx_bo *c1 = hk_code_alloc(&dev, 4096, &off);
      assert(c1 == c0 && off == KIB(300));

      /* Next refill jumps to 1 MiB. */
      struct agx_bo *c2 = hk_code_alloc(&dev, KIB(300), &off);
      assert(c2 != c0 && off == 0 && c2->size == MIB(1));

      agx_bo_unreference(&dev.dev, c0);
      agx_bo_unreference(&dev.dev, c1);
      agx_bo_unreference(&dev.dev, c2);
      hk_code_heap_finish(&dev);
      assert(fake_bo_free_count == fake_bo_count);
   }
}

static void
test_alloc_and_map_failure(void)
{
   reset_fakes();

   struct hk_device dev = {0};
   dev.dev.ops.bo_mmap = fake_bo_mmap;
   hk_code_heap_init(&dev.code_heap, GIB(16));

   uint32_t off = 0;
   struct agx_bo *c0 = hk_code_alloc(&dev, 4096, &off);
   assert(c0 != NULL && c0->size == KIB(128));

   /* Chunk refill BO creation failure preserves the existing chunk. */
   fail_create_on_call = 2;
   assert(hk_code_alloc(&dev, KIB(128), &off) == NULL);
   assert(dev.code_heap.chunk == c0);
   fail_create_on_call = 0;

   /* Map failure unrefs the failed BO and preserves the existing chunk. */
   fail_map = true;
   assert(hk_code_alloc(&dev, KIB(128), &off) == NULL);
   assert(dev.code_heap.chunk == c0);
   fail_map = false;

   agx_bo_unreference(&dev.dev, c0);
   hk_code_heap_finish(&dev);
   assert(fake_bo_free_count == 2); /* c0 + the failed-map BO */
}

struct worker_args {
   struct hk_device *dev;
   unsigned id;
};

static void *
code_heap_worker(void *arg)
{
   struct worker_args *w = arg;
   struct agx_bo *held[32];
   unsigned count = 0;

   for (unsigned i = 0; i < 32; ++i) {
      const size_t sz = (i % 11 == 0) ? KIB(300) : (KIB(16) + (w->id * 37u));
      uint32_t off = UINT32_MAX;
      struct agx_bo *bo = hk_code_alloc(w->dev, sz, &off);
      assert(bo != NULL);
      assert((off & 255u) == 0);
      assert((size_t)off + sz <= bo->size);
      held[count++] = bo;
   }

   for (unsigned i = 0; i < count; ++i)
      agx_bo_unreference(&w->dev->dev, held[i]);

   return NULL;
}

static void
test_concurrent_code_allocs(void)
{
   reset_fakes();

   struct hk_device dev = {0};
   hk_code_heap_init(&dev.code_heap, GIB(8));

   pthread_t threads[8];
   struct worker_args args[8];
   for (unsigned i = 0; i < 8; ++i) {
      args[i] = (struct worker_args){.dev = &dev, .id = i};
      assert(pthread_create(&threads[i], NULL, code_heap_worker, &args[i]) == 0);
   }
   for (unsigned i = 0; i < 8; ++i)
      assert(pthread_join(threads[i], NULL) == 0);

   hk_code_heap_finish(&dev);
   assert(fake_bo_count > 0);
   assert(fake_bo_free_count == fake_bo_count);
}

static void
test_hk_device_scratch_idle_trim(void)
{
   reset_fakes();

   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G13G;
   dev.dev.params.num_clusters_total = 1;
   dev.dev.params.num_cores_per_cluster = 1;
   dev.dev.params.core_masks[0] = 1;

   simple_mtx_init(&dev.scratch.lock, mtx_plain);
   agx_scratch_init(&dev.dev, &dev.scratch.vs);
   agx_scratch_init(&dev.dev, &dev.scratch.fs);
   agx_scratch_init(&dev.dev, &dev.scratch.cs);
   dev.scratch.vs.defer_free = true;
   dev.scratch.fs.defer_free = true;
   dev.scratch.cs.defer_free = true;

   fake_now_ns = 100 * SEC_NS;
   assert(hk_device_alloc_scratch(&dev, MESA_SHADER_VERTEX, 8));
   assert(hk_device_alloc_scratch(&dev, MESA_SHADER_FRAGMENT, 16));
   assert(hk_device_alloc_scratch(&dev, MESA_SHADER_COMPUTE, 8));
   assert(dev.scratch.vs.buf && dev.scratch.fs.buf && dev.scratch.cs.buf);

   /* Grow CS scratch so one retired BO exists. */
   const size_t cs_old_sz = dev.scratch.cs.buf->size;
   assert(hk_device_alloc_scratch(&dev, MESA_SHADER_COMPUTE, 32));
   assert(fake_bo_free_count == 0);

   /* Idle trim before threshold reaps only the retired BO. */
   const size_t early =
      hk_device_trim_scratch_idle(&dev, 102 * SEC_NS, 5 * SEC_NS);
   assert(early == cs_old_sz);
   assert(fake_bo_free_count == 1);
   assert(dev.scratch.vs.buf && dev.scratch.fs.buf && dev.scratch.cs.buf);

   /* Idle trim past threshold frees all three stage scratch BOs. */
   const size_t expected_all = dev.scratch.vs.buf->size +
                               dev.scratch.fs.buf->size +
                               dev.scratch.cs.buf->size;
   const size_t trimmed =
      hk_device_trim_scratch_idle(&dev, 106 * SEC_NS, 5 * SEC_NS);
   assert(trimmed == expected_all);
   assert(!dev.scratch.vs.buf && !dev.scratch.fs.buf && !dev.scratch.cs.buf);
   assert(fake_bo_free_count == 4);

   /* Re-acquiring VA on submit transparently restores the trimmed BO. */
   fake_now_ns = 110 * SEC_NS;
   uint64_t fs_va = 0;
   assert(hk_device_acquire_scratch_va(&dev, MESA_SHADER_FRAGMENT, &fs_va));
   assert(fs_va != 0 && dev.scratch.fs.buf != NULL);
   assert(fs_va == dev.scratch.fs.buf->va->addr);
   assert(!dev.scratch.vs.buf && !dev.scratch.cs.buf);

   /* AGX3 path skips AGX2 scratch trimming cleanly. */
   dev.dev.chip = AGX_CHIP_G17P;
   assert(hk_device_trim_scratch_idle(&dev, 200 * SEC_NS, 5 * SEC_NS) == 0);
   assert(dev.scratch.fs.buf != NULL);

   agx_scratch_fini(&dev.scratch.vs);
   agx_scratch_fini(&dev.scratch.fs);
   agx_scratch_fini(&dev.scratch.cs);
   simple_mtx_destroy(&dev.scratch.lock);
   assert(fake_bo_free_count == fake_bo_count);
}

struct dedup_worker {
   pthread_barrier_t *start;
   struct hk_device *dev;
   const uint8_t *blob;
   size_t size;
   struct agx_bo *bo;
   uint32_t offset;
};

static int
dedup_worker_fn(void *arg)
{
   struct dedup_worker *w = arg;
   pthread_barrier_wait(w->start);
   w->bo = hk_code_upload(w->dev, w->blob, w->size, &w->offset);
   assert(w->bo != NULL);
   return 0;
}

static void
test_code_upload_dedup(void)
{
   reset_fakes();
   struct hk_device dev = {0};
   hk_code_heap_init(&dev.code_heap, GIB(64));

   uint8_t blob_a[512];
   uint8_t blob_b[512];
   memset(blob_a, 0x3c, sizeof(blob_a));
   memset(blob_b, 0x7a, sizeof(blob_b));

   uint32_t off_a1 = 0, off_a2 = 0, off_b = 0;
   struct agx_bo *bo_a1 = hk_code_upload(&dev, blob_a, sizeof(blob_a), &off_a1);
   struct agx_bo *bo_a2 = hk_code_upload(&dev, blob_a, sizeof(blob_a), &off_a2);
   struct agx_bo *bo_b = hk_code_upload(&dev, blob_b, sizeof(blob_b), &off_b);

   assert(bo_a1 != NULL && bo_a2 != NULL && bo_b != NULL);
   assert(bo_a1 == bo_a2 && off_a1 == off_a2);
   assert(bo_b == bo_a1 && off_b == off_a1 + sizeof(blob_a));
   assert(memcmp((uint8_t *)agx_bo_map(bo_a1) + off_a1, blob_a, sizeof(blob_a)) == 0);
   assert(memcmp((uint8_t *)agx_bo_map(bo_b) + off_b, blob_b, sizeof(blob_b)) == 0);
   assert(fake_bo_count == 1);

   /* Concurrent duplicate uploads must all resolve to a single shared entry. */
   uint8_t blob_c[512];
   memset(blob_c, 0x91, sizeof(blob_c));
   struct dedup_worker workers[13];
   thrd_t threads[ARRAY_SIZE(workers)];
   pthread_barrier_t start;
   assert(!pthread_barrier_init(&start, NULL, ARRAY_SIZE(workers)));
   for (unsigned i = 0; i < ARRAY_SIZE(workers); ++i) {
      workers[i] = (struct dedup_worker){
         .start = &start,
         .dev = &dev,
         .blob = blob_c,
         .size = sizeof(blob_c),
      };
      assert(thrd_create(&threads[i], dedup_worker_fn, &workers[i]) ==
             thrd_success);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(workers); ++i)
      assert(thrd_join(threads[i], NULL) == thrd_success);
   pthread_barrier_destroy(&start);
   for (unsigned i = 1; i < ARRAY_SIZE(workers); ++i) {
      assert(workers[i].bo == workers[0].bo);
      assert(workers[i].offset == workers[0].offset);
   }
   assert(dev.code_heap.offset ==
          sizeof(blob_a) + sizeof(blob_b) + sizeof(blob_c));
   for (unsigned i = 0; i < ARRAY_SIZE(workers); ++i)
      agx_bo_unreference(&dev.dev, workers[i].bo);

   /* Dead-chunk reclamation: release all references to chunk 0's blobs, roll
    * over to a new chunk, then trigger a third chunk allocation so the sweep
    * frees chunk 0 while keeping chunk 1's live entries deduplicated. */
   agx_bo_unreference(&dev.dev, bo_a1);
   agx_bo_unreference(&dev.dev, bo_a2);
   agx_bo_unreference(&dev.dev, bo_b);

   uint8_t *big1 = malloc(KIB(128));
   uint8_t *big2 = malloc(KIB(256));
   assert(big1 && big2);
   memset(big1, 0x11, KIB(128));
   memset(big2, 0x22, KIB(256));

   uint32_t off_big1 = 0, off_big1_dup = 0, off_big2 = 0;
   struct agx_bo *bo_big1 = hk_code_upload(&dev, big1, KIB(128), &off_big1);
   assert(bo_big1 != NULL && fake_bo_count == 2);
   /* Chunk 0 was dropped from heap->chunk when chunk 1 installed; creating
    * chunk 2 sweeps chunk 0 because no live shader references it. */
   struct agx_bo *bo_big2 = hk_code_upload(&dev, big2, KIB(256), &off_big2);
   assert(bo_big2 != NULL && fake_bo_count == 3);
   assert(fake_bo_free_count == 1);

   /* Live entries in chunk 1 remain deduplicated after chunk 0 was swept. */
   struct agx_bo *bo_big1_dup =
      hk_code_upload(&dev, big1, KIB(128), &off_big1_dup);
   assert(bo_big1_dup == bo_big1 && off_big1_dup == off_big1);
   assert(fake_bo_count == 3);

   agx_bo_unreference(&dev.dev, bo_big1);
   agx_bo_unreference(&dev.dev, bo_big1_dup);
   agx_bo_unreference(&dev.dev, bo_big2);
   free(big1);
   free(big2);
   hk_code_heap_finish(&dev);
   assert(fake_bo_free_count == fake_bo_count);
}

/* Race a fresh upload of the same key against reclamation of its previous
 * BO. Dedicated allocations can run concurrent sweeps without refill_lock. */
struct churn_worker {
   struct hk_device *dev;
   pthread_barrier_t *barrier;
   const uint8_t *blob;
   struct agx_bo *bo;
};

static void *
upload_and_sweep(void *arg)
{
   struct churn_worker *w = arg;
   for (unsigned i = 0; i < 32; ++i) {
      uint32_t off;
      pthread_barrier_wait(w->barrier);
      w->bo = hk_code_upload(w->dev, w->blob, KIB(300), &off);
      assert(w->bo && off == 0);
      assert(!memcmp(agx_bo_map(w->bo), w->blob, KIB(300)));
      pthread_barrier_wait(w->barrier);
      pthread_barrier_wait(w->barrier);
      agx_bo_unreference(&w->dev->dev, w->bo);
   }
   return NULL;
}

static void
test_concurrent_upload_and_sweep(void)
{
   reset_fakes();
   struct hk_device dev = {0};
   hk_code_heap_init(&dev.code_heap, GIB(8));
   uint8_t *blob = malloc(KIB(300));
   assert(blob);
   memset(blob, 0x58, KIB(300));

   struct churn_worker workers[8];
   pthread_t threads[ARRAY_SIZE(workers)];
   pthread_barrier_t barrier;
   assert(!pthread_barrier_init(&barrier, NULL, ARRAY_SIZE(workers) + 1));
   for (unsigned i = 0; i < ARRAY_SIZE(workers); ++i) {
      workers[i] = (struct churn_worker){&dev, &barrier, blob, NULL};
      assert(!pthread_create(&threads[i], NULL, upload_and_sweep, &workers[i]));
   }

   for (unsigned i = 0; i < 32; ++i) {
      pthread_barrier_wait(&barrier);
      /* Trigger sweeps while the workers try to revive or replace the BO. */
      for (unsigned j = 0; j < 4; ++j) {
         uint32_t off;
         struct agx_bo *bo = hk_code_alloc(&dev, KIB(300), &off);
         assert(bo);
         agx_bo_unreference(&dev.dev, bo);
      }
      pthread_barrier_wait(&barrier);
      for (unsigned j = 1; j < ARRAY_SIZE(workers); ++j)
         assert(workers[j].bo == workers[0].bo);
      assert(p_atomic_read(&workers[0].bo->refcnt) == ARRAY_SIZE(workers) + 1);
      pthread_barrier_wait(&barrier);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(workers); ++i)
      assert(!pthread_join(threads[i], NULL));
   pthread_barrier_destroy(&barrier);
   free(blob);
   hk_code_heap_finish(&dev);
   assert(fake_bo_free_count == fake_bo_count);
}

static void
test_code_usc_headroom_reserve(void)
{
   reset_fakes();
   struct hk_device dev = {0};
   simple_mtx_init(&dev.dev.usc_vma_lock, mtx_plain);
   simple_mtx_init(&dev.dev.bo_cache.lock, mtx_plain);
   list_inithead(&dev.dev.bo_cache.lru);
   dev.dev.shader_base = 0x1000000000ull;
   /* Only 64 MiB free in the USC window: below the 128 MiB reserve. */
   util_vma_heap_init(&dev.dev.usc_heap, dev.dev.shader_base,
                      64ull * 1024 * 1024);
   hk_code_heap_init(&dev.code_heap, GIB(64));

   uint8_t blob[512];
   memset(blob, 0x55, sizeof(blob));
   uint32_t off = 0;
   assert(hk_code_upload(&dev, blob, sizeof(blob), &off) == NULL);
   assert(fake_bo_count == 0);

   /* With 256 MiB free, allocation succeeds and dedup stays active. */
   util_vma_heap_finish(&dev.dev.usc_heap);
   util_vma_heap_init(&dev.dev.usc_heap, dev.dev.shader_base,
                      256ull * 1024 * 1024);
   uint32_t off1 = 0, off2 = 0;
   struct agx_bo *bo1 = hk_code_upload(&dev, blob, sizeof(blob), &off1);
   struct agx_bo *bo2 = hk_code_upload(&dev, blob, sizeof(blob), &off2);
   assert(bo1 != NULL && bo1 == bo2 && off1 == off2);
   assert(fake_bo_count == 1);

   agx_bo_unreference(&dev.dev, bo1);
   agx_bo_unreference(&dev.dev, bo2);
   hk_code_heap_finish(&dev);
   util_vma_heap_finish(&dev.dev.usc_heap);
   simple_mtx_destroy(&dev.dev.bo_cache.lock);
   simple_mtx_destroy(&dev.dev.usc_vma_lock);
   assert(fake_bo_free_count == fake_bo_count);
}

/* An allocation failure must find a dead BO beyond the rotating sweep,
 * without invalidating any live entries in other shards. */
static void
test_code_sweep_on_failure(void)
{
   reset_fakes();
   struct hk_device dev = {0};
   simple_mtx_init(&dev.dev.bo_cache.lock, mtx_plain);
   list_inithead(&dev.dev.bo_cache.lru);
   hk_code_heap_init(&dev.code_heap, GIB(8));

   struct agx_bo *held[5];
   uint8_t *blob = calloc(1, KIB(300));
   assert(blob);
   uint32_t off;
   for (unsigned i = 0; i < ARRAY_SIZE(held); ++i) {
      blob[0] = i;
      held[i] = hk_code_upload(&dev, blob, KIB(300), &off);
      assert(held[i] && off == 0);
   }

   agx_bo_unreference(&dev.dev, held[4]);
   fail_create_on_call = fake_bo_count + 1;
   blob[0] = 5;
   struct agx_bo *retry = hk_code_upload(&dev, blob, KIB(300), &off);
   assert(retry && fake_bo_free_count == 1 && fake_bo_count == 7);
   agx_bo_unreference(&dev.dev, retry);

   for (unsigned i = 0; i < 4; ++i) {
      blob[0] = i;
      struct agx_bo *hit = hk_code_upload(&dev, blob, KIB(300), &off);
      assert(hit == held[i] && off == 0);
      agx_bo_unreference(&dev.dev, hit);
      agx_bo_unreference(&dev.dev, held[i]);
   }
   free(blob);
   hk_code_heap_finish(&dev);
   simple_mtx_destroy(&dev.dev.bo_cache.lock);
   assert(fake_bo_free_count + 1 == fake_bo_count);
}

static void
test_upload_aux(void)
{
   reset_fakes();
   struct hk_device dev = {0};
   hk_code_heap_init(&dev.code_heap, GIB(32));

   /* The first word of rodata and the preamble are deliberately different.
    * The intervening bytes in the binary must never enter the packed key. */
   uint8_t binary[256 + 4096];
   memset(binary, 0xab, sizeof(binary));
   memset(binary + 256, 0xcd, 4096);
   for (unsigned sections = 1; sections <= 3; sections++) {
      const bool rodata = sections & 1, preamble = sections & 2;
      struct hk_shader shader = {
         .linked.lazy_ht = true,
         .info.stage = MESA_SHADER_VERTEX,
         .b = {
            .binary = binary,
            .info = {
               .stage = MESA_SHADER_VERTEX,
               .binary_size = sizeof(binary),
               .rodata = {.offset = 16, .size_16 = rodata ? 3 : 0},
               .has_preamble = preamble,
               .preamble_offset = 256,
               .preamble_size = preamble ? 4096 : 0,
            },
         },
      };
      assert(hk_upload_shader(&dev, &shader) == VK_SUCCESS);
      uint8_t packed[AGX_CODE_ALIGN + 4096] = {0};
      if (rodata)
         memcpy(packed, binary + 16, 8);
      const unsigned rel = rodata ? AGX_CODE_ALIGN : 0;
      if (preamble)
         memcpy(packed + rel, binary + 256, 4096);
      assert(shader.bo_size == (preamble ? rel + 4096 : 8));
      assert(shader.preamble_addr ==
             (preamble ? shader.bo->va->addr + shader.bo_offset + rel : 0));
      uint32_t off;
      struct agx_bo *bo = hk_code_upload(&dev, packed, shader.bo_size, &off);
      assert(bo == shader.bo && off == shader.bo_offset);
      assert(!memcmp((uint8_t *)agx_bo_map(bo) + off, packed, shader.bo_size));
      agx_bo_unreference(&dev.dev, bo);
      agx_bo_unreference(&dev.dev, shader.bo);
   }
   hk_code_heap_finish(&dev);
   assert(fake_bo_free_count == fake_bo_count);
}

/* Run with --bench for a cold heap under parallel pipeline creation. Keep
 * every reference live until all workers finish, including on duplicates.
 * The mock BOs measure host work only. No shader bytes are executed.
 */
enum { THREADS = 13, PROGRAMS = 1536, MAIN_B = 1024, AUX_B = 128 };
enum workload { LEGACY, HASH, LINK, AUX, BOTH };

struct upload_batch {
   struct hk_device *dev;
   pthread_barrier_t *start;
   enum workload work;
   bool duplicate;
   unsigned id;
   struct agx_bo *refs[PROGRAMS][2];
};

static struct agx_bo *
bench_upload(struct agx_device *dev, const void *data, size_t size, uint32_t *off)
{
   return hk_code_upload(container_of(dev, struct hk_device, dev), data, size,
                         off);
}

static struct agx_bo *
bench_alloc(struct agx_device *dev, size_t size, uint32_t *off)
{
   return hk_code_alloc(container_of(dev, struct hk_device, dev), size, off);
}

static void *
upload_batch(void *data)
{
   struct upload_batch *b = data;
   struct hk_device *dev = b->dev;
   uint32_t binary[(MAIN_B + AUX_B) / 4] = {0};
   struct hk_shader shader = {
      .info.stage = MESA_SHADER_VERTEX,
      .linked.lazy_ht = true,
      .b = {
         .binary = binary,
         .info = {
            .stage = MESA_SHADER_VERTEX,
            .binary_size = sizeof(binary),
            .main_size = MAIN_B,
            .has_preamble = true,
            .preamble_offset = MAIN_B,
            .preamble_size = AUX_B,
         },
      },
   };

   pthread_barrier_wait(b->start);
   for (unsigned i = 0; i < PROGRAMS; i++) {
      const uint32_t key = b->duplicate ? i % 256 : b->id * PROGRAMS + i;
      binary[0] = binary[MAIN_B / 4] = key;
      if (b->work == HASH) {
         blake3_hash digest;
         _mesa_blake3_compute(binary, MAIN_B, digest);
         _mesa_blake3_compute(&binary[MAIN_B / 4], AUX_B, digest);
         continue;
      }
      if (b->work != AUX) {
         struct agx_linked_shader linked = {0};
         assert(agx_fast_link(&linked, &dev->dev, false, &shader.b, NULL, NULL,
                              0, NULL));
         assert(!memcmp((uint8_t *)agx_bo_map(linked.bo) + linked.entry_offset,
                        binary, MAIN_B));
         b->refs[i][0] = linked.bo;
      }
      if (b->work == LEGACY) {
         /* Before compact uploads, preambles retained the whole binary. */
         uint32_t off;
         struct agx_bo *bo = hk_code_alloc(dev, sizeof(binary), &off);
         assert(bo);
         memcpy((uint8_t *)agx_bo_map(bo) + off, binary, sizeof(binary));
         b->refs[i][1] = bo;
      } else if (b->work != LINK) {
         assert(hk_upload_shader(dev, &shader) == VK_SUCCESS);
         assert(shader.bo_size == AUX_B);
         assert(!memcmp((uint8_t *)agx_bo_map(shader.bo) + shader.bo_offset,
                        &binary[MAIN_B / 4], AUX_B));
         b->refs[i][1] = shader.bo;
      }
   }
   return NULL;
}

static void
bench_uploads(enum workload work, bool duplicate)
{
   static const char *names[] = {"legacy", "hash", "link", "aux", "both"};
   reset_fakes();
   struct hk_device dev = {0};
   dev.dev.chip = AGX_CHIP_G16S;
   dev.dev.code_alloc = bench_alloc;
   if (work != LEGACY)
      dev.dev.code_upload = bench_upload;
   hk_code_heap_init(&dev.code_heap, GIB(32));

   pthread_barrier_t start;
   assert(!pthread_barrier_init(&start, NULL, THREADS + 1));
   pthread_t threads[THREADS];
   struct upload_batch *b = calloc(THREADS, sizeof(*b));
   assert(b);
   for (unsigned t = 0; t < THREADS; t++) {
      b[t].dev = &dev;
      b[t].id = t;
      b[t].duplicate = duplicate;
      b[t].work = work;
      b[t].start = &start;
      assert(!pthread_create(&threads[t], NULL, upload_batch, &b[t]));
   }
   struct timespec begin, end;
   struct rusage r0, r1;
   getrusage(RUSAGE_SELF, &r0);
   clock_gettime(CLOCK_MONOTONIC, &begin);
   pthread_barrier_wait(&start);
   for (unsigned t = 0; t < THREADS; t++)
      assert(!pthread_join(threads[t], NULL));
   clock_gettime(CLOCK_MONOTONIC, &end);
   getrusage(RUSAGE_SELF, &r1);
   printf("%s %s %.3f ms %ld voluntary switches %u BOs\n", names[work],
          duplicate ? "repeat" : "unique",
          (end.tv_sec - begin.tv_sec) * 1e3 + (end.tv_nsec - begin.tv_nsec) * 1e-6,
          r1.ru_nvcsw - r0.ru_nvcsw, fake_bo_count);
   pthread_barrier_destroy(&start);
   for (unsigned t = 0; t < THREADS; t++) {
      for (unsigned i = 0; i < PROGRAMS; i++) {
         for (unsigned j = 0; j < 2; j++)
            agx_bo_unreference(&dev.dev, b[t].refs[i][j]);
      }
   }
   free(b);
   hk_code_heap_finish(&dev);
   assert(fake_bo_free_count == fake_bo_count);
}

int
main(int argc, char **argv)
{
   if (argc == 2 && !strcmp(argv[1], "--bench")) {
      for (unsigned i = LEGACY; i <= BOTH; i++) {
         bench_uploads(i, false);
         if (i != HASH)
            bench_uploads(i, true);
      }
      return 0;
   }

   test_max_chunk_size_tiers();
   test_progressive_growth_high_ram();
   test_low_ram_caps_and_oversized();
   test_alloc_and_map_failure();
   test_concurrent_code_allocs();
   test_code_upload_dedup();
   test_concurrent_upload_and_sweep();
   test_code_usc_headroom_reserve();
   test_code_sweep_on_failure();
   test_upload_aux();
   test_hk_device_scratch_idle_trim();
   return 0;
}
