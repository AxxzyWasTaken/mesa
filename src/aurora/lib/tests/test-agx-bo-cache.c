/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG

#include <assert.h>
#include <errno.h>
#include <malloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/os_time.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_device_aurora.h"
#include "agx_va_runtime_hole.h"
#include "agx3c_va.h"
#include "pool.h"
#include "agx_scratch.h"
#include "vdrm.h"

#define MIB (1024ull * 1024ull)

struct mock_state {
   uint32_t next_handle;
   uint32_t freed_handles[64];
   unsigned freed_count;
   unsigned total_freed;
   bool ignore_freed_overflow;
   unsigned alloc_calls;
   unsigned bind_calls;
   unsigned bind_batches;
   unsigned last_bind_count;
   struct drm_asahi_gem_bind_op last_binds[128];
   struct drm_asahi_gem_bind_op last_bind;
   bool bind_fail;
   uint64_t bind_fail_addr;
   bool expect_bo_map_locked;
   bool check_cache_detach;
   uint32_t reuse_handle;
   struct agx_bo *replacement;
   bool expect_willneed_unlocked;
   bool madvise_retain;
   unsigned dontneed_calls;
   unsigned willneed_calls;
   uint32_t last_dontneed_handle;
   uint32_t last_willneed_handle;
   unsigned mmap_offset_queries;
   unsigned mmap_calls;
   unsigned munmap_calls;
   size_t last_mmap_length;
   void *last_mmap_fixed_addr;
   bool check_va_alive_during_bo_free;
   bool check_alias_during_bo_free;
   bool check_usc_during_bo_free;
   uint64_t expected_main_free_during_bo_free;
   uint64_t expected_alias_free_during_bo_free;
   uint64_t expected_usc_free_during_bo_free;
   unsigned va_alive_checks;
   bool alloc_va;
   bool alloc_fail;
   bool map_fail;
   bool real_maps;
};

static struct mock_state mock;

static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, struct agx_va *va)
{
   assert(va == NULL);
   mock.alloc_calls++;
   if (mock.alloc_fail)
      return NULL;

   const uint32_t handle = ++mock.next_handle;

   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   assert(!memcmp(bo, &((struct agx_bo){}), sizeof(*bo)));
   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   if (mock.alloc_va) {
      const enum agx_va_flags va_flags =
         (flags & AGX_BO_LOW_VA) ? AGX_VA_USC : 0;
      bo->va = agx_va_alloc(dev, size, align, va_flags, 0);
      assert(bo->va != NULL);
      bo->align = agx_bo_va_align(size, align, bo->va);
   }
   return bo;
}

static void
check_eviction_locks(struct agx_device *dev, uint32_t handle)
{
   if (!mock.check_cache_detach)
      return;

   /* Re-enter both nonrecursive locks, including during VM_BIND retries.
    * The handle slot must already be clear at munmap and GEM_CLOSE. */
   simple_mtx_lock(&dev->bo_cache.lock);
   simple_mtx_unlock(&dev->bo_cache.lock);
   simple_mtx_lock(&dev->bo_map_lock);
   if (handle) {
      struct agx_bo *slot = agx_lookup_bo(dev, handle);
      assert(!memcmp(slot, &((struct agx_bo){}), sizeof(*slot)));
   }
   simple_mtx_unlock(&dev->bo_map_lock);
}

static int
mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             uint32_t count)
{
   assert(count >= 1);
   check_eviction_locks(dev, 0);
   mock.bind_batches++;
   mock.bind_calls += count;
   mock.last_bind_count = count;
   for (uint32_t i = 0; i < count && i < ARRAY_SIZE(mock.last_binds); ++i)
      mock.last_binds[i] = ops[i];
   mock.last_bind = ops[count - 1];
   if (mock.bind_fail)
      return -1;
   if (mock.bind_fail_addr) {
      for (uint32_t i = 0; i < count; ++i) {
         if (ops[i].addr == mock.bind_fail_addr)
            return -1;
      }
   }
   return 0;
}

static void
mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
             size_t length)
{
   assert(bo->_map == NULL);
   mock.mmap_calls++;
   mock.last_mmap_fixed_addr = fixed_addr;
   mock.last_mmap_length = length;
   if (mock.map_fail)
      return;
   if (!bo->has_mmap_offset) {
      mock.mmap_offset_queries++;
      bo->mmap_offset = UINT64_C(0x100000000) + (uint64_t)bo->handle * 0x10000ull;
      bo->has_mmap_offset = true;
   }
   bo->_map_size = length ?: bo->size;
   if (mock.real_maps) {
      bo->_map = calloc(1, bo->_map_size);
      assert(bo->_map != NULL);
      return;
   }
   bo->_map = fixed_addr ? fixed_addr : (void *)(uintptr_t)(0x20000000ull + bo->handle * 0x10000ull);
}

static void
mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   check_eviction_locks(dev, bo->handle);
   mock.munmap_calls++;
   if (mock.real_maps)
      free(bo->_map);
   bo->_map_size = 0;
}

static void
assert_bo_cache_unlocked(struct agx_device *dev)
{
   /* Acquire and release bo_cache.lock without touching simple_mtx_t
    * internals; if the caller erroneously held the non-recursive lock, this
    * deadlocks cleanly and fails the test timeout. */
   simple_mtx_lock(&dev->bo_cache.lock);
   simple_mtx_unlock(&dev->bo_cache.lock);
   (void)agx_bo_cache_has(dev, AIL_PAGESIZE, AIL_PAGESIZE, 0);
}

static void
mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   assert_bo_cache_unlocked(dev);
   check_eviction_locks(dev, handle);

   /* Model immediate kernel reuse before GEM_CLOSE returns to the caller. */
   if (mock.reuse_handle == handle) {
      const uint32_t saved = mock.next_handle;
      mock.reuse_handle = 0;
      mock.next_handle = handle - 1;
      mock.replacement =
         agx_bo_create(dev, AIL_PAGESIZE, 0, AGX_BO_NO_CACHE, "replacement");
      mock.next_handle = saved;
   }

   if (mock.expect_bo_map_locked)
      simple_mtx_assert_locked(&dev->bo_map_lock);

   if (mock.check_va_alive_during_bo_free) {
      assert(dev->main_heap.free_size == mock.expected_main_free_during_bo_free);
      if (mock.check_alias_during_bo_free) {
         assert(dev->g17p_vdm_alias_heap.free_size ==
                mock.expected_alias_free_during_bo_free);
      }
      if (mock.check_usc_during_bo_free) {
         assert(dev->usc_heap.free_size ==
                mock.expected_usc_free_during_bo_free);
      }
      mock.va_alive_checks++;
   }

   mock.total_freed++;
   if (mock.freed_count < ARRAY_SIZE(mock.freed_handles)) {
      mock.freed_handles[mock.freed_count++] = handle;
   } else {
      assert(mock.ignore_freed_overflow);
   }
}

static int
mock_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                bool *retained)
{
   if (dontneed) {
      mock.dontneed_calls++;
      mock.last_dontneed_handle = handle;
      *retained = true;
   } else {
      if (mock.expect_willneed_unlocked) {
         simple_mtx_lock(&dev->bo_cache.lock);
         simple_mtx_unlock(&dev->bo_cache.lock);
      }
      mock.willneed_calls++;
      mock.last_willneed_handle = handle;
      *retained = mock.madvise_retain;
   }
   return 0;
}

static void
init_mock_device(struct agx_device *dev)
{
   memset(dev, 0, sizeof(*dev));
   memset(&mock, 0, sizeof(mock));
   mock.madvise_retain = true;

   util_sparse_array_init(&dev->bo_map, sizeof(struct agx_bo), 64);
   simple_mtx_init(&dev->bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev->bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->vma_lock, mtx_plain);
   simple_mtx_init(&dev->usc_vma_lock, mtx_plain);

   list_inithead(&dev->bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->bo_cache.buckets); ++i)
      list_inithead(&dev->bo_cache.buckets[i]);

   dev->guard_size = AIL_PAGESIZE;
   dev->sparse_ro_offset = UINT64_C(1) << 36;
   util_vma_heap_init(&dev->main_heap, UINT64_C(0x2000000000),
                      UINT64_C(1) << 36);

   dev->ops.bo_alloc = mock_bo_alloc;
   dev->ops.bo_bind = mock_bo_bind;
   dev->ops.bo_mmap = mock_bo_mmap;
   dev->ops.bo_munmap = mock_bo_munmap;
   dev->ops.bo_mmap_independent = true;
   dev->ops.bo_free = mock_bo_free;
   dev->ops.bo_madvise = mock_bo_madvise;
}

static void
finish_mock_device(struct agx_device *dev)
{
   mock.expect_bo_map_locked = false;
   agx_bo_cache_evict_all(dev);
   assert(dev->bo_cache.size == 0);
   assert(list_is_empty(&dev->bo_cache.lru));

   util_vma_heap_finish(&dev->main_heap);
   util_sparse_array_finish(&dev->bo_map);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->bo_map_lock);
   simple_mtx_destroy(&dev->bo_mmap_lock);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
}

static void
test_lifo_bucket_reuse(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   const size_t sz = 64 * 1024;
   struct agx_bo *bo1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo1");
   struct agx_bo *bo2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo2");
   struct agx_bo *bo3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo3");
   assert(bo1 && bo2 && bo3);

   const uint32_t h1 = bo1->handle;
   const uint32_t h2 = bo2->handle;
   const uint32_t h3 = bo3->handle;

   /* Put in order bo1, bo2, bo3. */
   agx_bo_unreference(&dev, bo1);
   agx_bo_unreference(&dev, bo2);
   agx_bo_unreference(&dev, bo3);
   assert(dev.bo_cache.size == 3 * sz);

   /* LIFO: most-recently-put BO must come back first. */
   struct agx_bo *f1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f1");
   struct agx_bo *f2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f2");
   struct agx_bo *f3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f3");
   assert(f1->handle == h3);
   assert(f2->handle == h2);
   assert(f3->handle == h1);
   assert(dev.bo_cache.size == 0);

   agx_bo_unreference(&dev, f1);
   agx_bo_unreference(&dev, f2);
   agx_bo_unreference(&dev, f3);
   finish_mock_device(&dev);
}

static void
test_lifo_avoids_purgeable_willneed(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   const size_t sz = 64 * 1024;
   struct agx_bo *old_bo = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "old");
   struct agx_bo *fresh_bo = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "fresh");
   const uint32_t old_h = old_bo->handle;
   const uint32_t fresh_h = fresh_bo->handle;

   agx_bo_unreference(&dev, old_bo);

   /* Age old_bo past AGX_BO_CACHE_ADVISE_NS (250 ms) while keeping it fresh
    * enough not to be evicted as stale (> 2 s). */
   simple_mtx_lock(&dev.bo_cache.lock);
   old_bo->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);

   /* Putting fresh_bo triggers agx_bo_cache_advise_aged() on old_bo. */
   agx_bo_unreference(&dev, fresh_bo);
   assert(mock.dontneed_calls == 1);
   assert(mock.last_dontneed_handle == old_h);
   assert(old_bo->purgeable);
   assert(!fresh_bo->purgeable);

   /* LIFO fetch returns fresh_bo first with zero WILLNEED ioctls. */
   struct agx_bo *got1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "got1");
   assert(got1->handle == fresh_h);
   assert(mock.willneed_calls == 0);

   /* Next fetch falls back to the older purgeable BO and reclaims it. */
   struct agx_bo *got2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "got2");
   assert(got2->handle == old_h);
   assert(mock.willneed_calls == 1);
   assert(mock.last_willneed_handle == old_h);
   assert(!got2->purgeable);

   /* Also verify purged old_bo is skipped when a fresh entry exists, and freed
    * cleanly when eventually reached. */
   mock.madvise_retain = false;
   mock.willneed_calls = 0;
   mock.freed_count = 0;
   mock.expect_bo_map_locked = true;

   agx_bo_unreference(&dev, got2);
   simple_mtx_lock(&dev.bo_cache.lock);
   got2->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);
   agx_bo_unreference(&dev, got1);
   assert(got2->purgeable && !got1->purgeable);

   struct agx_bo *got3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "got3");
   assert(got3->handle == fresh_h);
   assert(mock.willneed_calls == 0);
   assert(mock.freed_count == 0);

   /* Fetching again hits purged old_bo, frees it outside bo_cache.lock (under
    * bo_map_lock), and allocates a new BO. */
   struct agx_bo *got4 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "got4");
   assert(got4 != NULL);
   assert(got4->handle != old_h);
   assert(mock.willneed_calls == 1);
   assert(mock.freed_count == 1);
   assert(mock.freed_handles[0] == old_h);

   agx_bo_unreference(&dev, got3);
   agx_bo_unreference(&dev, got4);
   finish_mock_device(&dev);
}

static void
test_lru_stale_eviction_drops_oldest(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.expect_bo_map_locked = true;

   const size_t sz = 64 * 1024;
   struct agx_bo *bo1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo1");
   struct agx_bo *bo2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo2");
   struct agx_bo *bo3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo3");
   struct agx_bo *bo4 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo4");
   const uint32_t h1 = bo1->handle;
   const uint32_t h2 = bo2->handle;
   const uint32_t h3 = bo3->handle;
   const uint32_t h4 = bo4->handle;

   agx_bo_unreference(&dev, bo1);
   agx_bo_unreference(&dev, bo2);
   agx_bo_unreference(&dev, bo3);

   /* Backdate only the oldest entry past the 2-second stale threshold. */
   simple_mtx_lock(&dev.bo_cache.lock);
   bo1->last_used -= 5;
   simple_mtx_unlock(&dev.bo_cache.lock);

   /* Putting bo4 triggers stale eviction: bo1 (oldest on LRU) must be evicted
    * and freed outside bo_cache.lock while bo2..bo4 remain cached. */
   agx_bo_unreference(&dev, bo4);
   assert(mock.freed_count == 1);
   assert(mock.freed_handles[0] == h1);
   assert(dev.bo_cache.size == 3 * sz);

   /* Remaining entries still pop in LIFO order: bo4, bo3, bo2. */
   struct agx_bo *f1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f1");
   struct agx_bo *f2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f2");
   struct agx_bo *f3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f3");
   assert(f1->handle == h4);
   assert(f2->handle == h3);
   assert(f3->handle == h2);

   agx_bo_unreference(&dev, f1);
   agx_bo_unreference(&dev, f2);
   agx_bo_unreference(&dev, f3);
   finish_mock_device(&dev);
}

static void
test_lru_capacity_eviction_drops_oldest(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.expect_bo_map_locked = true;

   /* Cache max size is 256 MiB and single cached BOs are capped at 128 MiB
    * (max_cache_size / 2). Put four 64 MiB BOs, then a 32 MiB BO. */
   struct agx_bo *bo1 = agx_bo_create(&dev, 64 * MIB, AIL_PAGESIZE, 0, "a");
   struct agx_bo *bo2 = agx_bo_create(&dev, 64 * MIB, AIL_PAGESIZE, 0, "b");
   struct agx_bo *bo3 = agx_bo_create(&dev, 64 * MIB, AIL_PAGESIZE, 0, "c");
   struct agx_bo *bo4 = agx_bo_create(&dev, 64 * MIB, AIL_PAGESIZE, 0, "d");
   struct agx_bo *bo5 = agx_bo_create(&dev, 32 * MIB, AIL_PAGESIZE, 0, "e");
   const uint32_t h1 = bo1->handle;
   const uint32_t h4 = bo4->handle;
   const uint32_t h5 = bo5->handle;

   agx_bo_unreference(&dev, bo1);
   agx_bo_unreference(&dev, bo2);
   agx_bo_unreference(&dev, bo3);
   agx_bo_unreference(&dev, bo4);
   assert(dev.bo_cache.size == 256 * MIB);
   assert(mock.freed_count == 0);

   /* Putting bo5 must evict bo1 (oldest on LRU) outside bo_cache.lock. */
   agx_bo_unreference(&dev, bo5);
   assert(mock.freed_count == 1);
   assert(mock.freed_handles[0] == h1);
   assert(dev.bo_cache.size == 224 * MIB);

   struct agx_bo *f5 = agx_bo_create(&dev, 32 * MIB, AIL_PAGESIZE, 0, "fe");
   struct agx_bo *f4 = agx_bo_create(&dev, 64 * MIB, AIL_PAGESIZE, 0, "fd");
   assert(f5->handle == h5);
   assert(f4->handle == h4);

   agx_bo_unreference(&dev, f5);
   agx_bo_unreference(&dev, f4);
   finish_mock_device(&dev);
}

static void
test_idle_pending_wake_protocol(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   /* Set up idle_lock/idle_cond without spawning the background thread so the
    * test stays deterministic and sleep-free. */
   assert(mtx_init(&dev.bo_cache.idle_lock, mtx_plain) == thrd_success);
   assert(u_cnd_monotonic_init(&dev.bo_cache.idle_cond) == thrd_success);
   dev.bo_cache.idle_started = true;

   const size_t sz = 64 * 1024;
   struct agx_bo *bo1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo1");
   struct agx_bo *bo2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo2");

   /* Slow path: idle_pending == false must acquire idle_lock and set it. */
   p_atomic_set(&dev.bo_cache.idle_pending, false);
   agx_bo_unreference(&dev, bo1);
   assert(p_atomic_read(&dev.bo_cache.idle_pending) == true);

   /* Fast path: when idle_pending is already true, put must not touch
    * idle_lock (holding idle_lock here would deadlock if it tried). */
   mtx_lock(&dev.bo_cache.idle_lock);
   agx_bo_unreference(&dev, bo2);
   assert(p_atomic_read(&dev.bo_cache.idle_pending) == true);
   mtx_unlock(&dev.bo_cache.idle_lock);

   dev.bo_cache.idle_started = false;
   u_cnd_monotonic_destroy(&dev.bo_cache.idle_cond);
   mtx_destroy(&dev.bo_cache.idle_lock);
   finish_mock_device(&dev);
}

static bool
deny_alloc(size_t size, void *data)
{
   unsigned *calls = data;
   (*calls)++;
   return false;
}

static void
test_create_checked_admission_and_purged_miss(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   struct agx_bo *bo = agx_bo_create(&dev, 64 * MIB, 64 * 1024, 0, "64m");
   assert(bo);
   const uint32_t h = bo->handle;
   agx_bo_unreference(&dev, bo);

   /* Cache hit must succeed without invoking the admission callback. */
   unsigned check_calls = 0;
   unsigned allocs_before = mock.alloc_calls;
   struct agx_bo *hit = agx_bo_create_checked(&dev, 64 * MIB, 64 * 1024, 0,
                                              "hit", deny_alloc, &check_calls);
   assert(hit && hit->handle == h);
   assert(check_calls == 0);
   assert(mock.alloc_calls == allocs_before);

   /* Cache miss must invoke admission check and stop before bo_alloc(). */
   struct agx_bo *miss = agx_bo_create_checked(&dev, 16 * MIB, 64 * 1024, 0,
                                               "miss", deny_alloc, &check_calls);
   assert(miss == NULL);
   assert(check_calls == 1);
   assert(mock.alloc_calls == allocs_before);

   /* A kernel-purged cached BO must be freed and still consult admission. */
   agx_bo_unreference(&dev, hit);
   simple_mtx_lock(&dev.bo_cache.lock);
   hit->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);
   struct agx_bo *poke = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "poke");
   agx_bo_unreference(&dev, poke);
   assert(hit->purgeable);

   mock.madvise_retain = false;
   check_calls = 0;
   allocs_before = mock.alloc_calls;
   struct agx_bo *purged_miss =
      agx_bo_create_checked(&dev, 64 * MIB, 64 * 1024, 0, "purged",
                            deny_alloc, &check_calls);
   assert(purged_miss == NULL);
   /* The idle "poke" BO is still cached, so the refusal evicts it and asks
    * once more. */
   assert(check_calls == 2);
   assert(mock.alloc_calls == allocs_before);
   assert(mock.freed_count == 2 && mock.freed_handles[0] == h);
   assert(dev.bo_cache.size == 0);

   finish_mock_device(&dev);
}

/* Admission that only fits once the BO cache holds nothing, like free system
 * memory that idle cached BOs are still using. */
struct cache_gated_admission {
   struct agx_device *dev;
   unsigned calls;
   bool cache_empty_at_call[4];
};

static bool
admit_when_cache_empty(size_t size, void *data)
{
   struct cache_gated_admission *a = data;
   simple_mtx_lock(&a->dev->bo_cache.lock);
   const bool empty = a->dev->bo_cache.size == 0;
   simple_mtx_unlock(&a->dev->bo_cache.lock);
   assert(a->calls < ARRAY_SIZE(a->cache_empty_at_call));
   a->cache_empty_at_call[a->calls++] = empty;
   return empty;
}

static void
test_create_checked_evicts_cache_before_refusing(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   /* 64 MiB sits idle in the cache; a 48 MiB request cannot reuse it
    * (48 * 1.25 = 60 MiB < 64 MiB). */
   struct agx_bo *cached = agx_bo_create(&dev, 64 * MIB, 64 * 1024, 0, "64m");
   assert(cached);
   const uint32_t h = cached->handle;
   agx_bo_unreference(&dev, cached);
   assert(dev.bo_cache.size == 64 * MIB);
   assert(!agx_bo_cache_has(&dev, 48 * MIB, 64 * 1024, 0));

   /* The first check refuses, the cache is evicted, the second check fits
    * and the BO is allocated. */
   struct cache_gated_admission a = {.dev = &dev};
   unsigned allocs_before = mock.alloc_calls;
   struct agx_bo *bo = agx_bo_create_checked(&dev, 48 * MIB, 64 * 1024, 0,
                                             "after-evict",
                                             admit_when_cache_empty, &a);
   assert(bo && bo->size == 48 * MIB);
   assert(a.calls == 2);
   assert(!a.cache_empty_at_call[0] && a.cache_empty_at_call[1]);
   assert(mock.alloc_calls == allocs_before + 1);
   assert(dev.bo_cache.size == 0);
   assert(mock.freed_count == 1 && mock.freed_handles[0] == h);
   agx_bo_unreference(&dev, bo);
   agx_bo_cache_evict_all(&dev);

   /* Negative control: admission still refuses after eviction, so the call
    * returns NULL without reaching bo_alloc(). */
   cached = agx_bo_create(&dev, 64 * MIB, 64 * 1024, 0, "64m-again");
   const uint32_t h2 = cached->handle;
   agx_bo_unreference(&dev, cached);
   const unsigned freed_before = mock.freed_count;
   unsigned check_calls = 0;
   allocs_before = mock.alloc_calls;
   struct agx_bo *refused = agx_bo_create_checked(&dev, 48 * MIB, 64 * 1024, 0,
                                                  "refused", deny_alloc,
                                                  &check_calls);
   assert(refused == NULL);
   assert(check_calls == 2);
   assert(mock.alloc_calls == allocs_before);
   assert(dev.bo_cache.size == 0);
   assert(mock.freed_count == freed_before + 1 &&
          mock.freed_handles[freed_before] == h2);

   /* With an empty cache there is nothing to free: one check, no retry. */
   check_calls = 0;
   refused = agx_bo_create_checked(&dev, 48 * MIB, 64 * 1024, 0, "refused-empty",
                                   deny_alloc, &check_calls);
   assert(refused == NULL);
   assert(check_calls == 1);
   assert(mock.alloc_calls == allocs_before);

   finish_mock_device(&dev);
}

static void
test_large_buckets_flag_isolation_and_cross_pot_reuse(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   /* Cache 16 MiB, 32 MiB, 64 MiB (flags=0) and 16 MiB (AGX_BO_WRITEBACK).
    * Each BO is <= 128 MiB (max_cache_size / 2) and total = 128 MiB <= 256 MiB
    * -> zero evictions. */
   struct agx_bo *b16 = agx_bo_create(&dev, 16 * MIB, 64 * 1024, 0, "16m");
   struct agx_bo *b32 = agx_bo_create(&dev, 32 * MIB, 64 * 1024, 0, "32m");
   struct agx_bo *b64 = agx_bo_create(&dev, 64 * MIB, 64 * 1024, 0, "64m");
   struct agx_bo *b16_wb =
      agx_bo_create(&dev, 16 * MIB, 64 * 1024, AGX_BO_WRITEBACK, "16m-wb");
   const uint32_t h16 = b16->handle, h32 = b32->handle, h64 = b64->handle;
   const uint32_t h16_wb = b16_wb->handle;

   agx_bo_unreference(&dev, b16);
   agx_bo_unreference(&dev, b32);
   agx_bo_unreference(&dev, b64);
   agx_bo_unreference(&dev, b16_wb);
   assert(dev.bo_cache.size == 128 * MIB);
   assert(mock.freed_count == 0);

   /* Flag isolation + dedicated large buckets hit exact BOs. */
   struct agx_bo *g16_wb =
      agx_bo_create(&dev, 16 * MIB, 64 * 1024, AGX_BO_WRITEBACK, "g16-wb");
   struct agx_bo *g16 = agx_bo_create(&dev, 16 * MIB, 64 * 1024, 0, "g16");
   struct agx_bo *g32 = agx_bo_create(&dev, 32 * MIB, 64 * 1024, 0, "g32");
   struct agx_bo *g64 = agx_bo_create(&dev, 64 * MIB, 64 * 1024, 0, "g64");
   assert(g16_wb->handle == h16_wb);
   assert(g16->handle == h16);
   assert(g32->handle == h32);
   assert(g64->handle == h64);
   assert(dev.bo_cache.size == 0);

   agx_bo_unreference(&dev, g16_wb);
   agx_bo_unreference(&dev, g16);
   agx_bo_unreference(&dev, g32);
   agx_bo_unreference(&dev, g64);
   agx_bo_cache_evict_all(&dev);
   assert(dev.bo_cache.size == 0);

   /* Cross-POT reuse: >= 1 MiB requires <= 1.25x oversize (7 MiB reuses 8 MiB,
    * while 6 MiB misses), whereas < 1 MiB keeps <= 2x reuse (256 KiB reuses
    * 512 KiB). */
   struct agx_bo *b8 = agx_bo_create(&dev, 8 * MIB, 64 * 1024, 0, "8m");
   const uint32_t h8 = b8->handle;
   agx_bo_unreference(&dev, b8);
   assert(!agx_bo_cache_has(&dev, 6 * MIB, 64 * 1024, 0));
   assert(agx_bo_cache_has(&dev, 7 * MIB, 64 * 1024, 0));
   struct agx_bo *g7 = agx_bo_create(&dev, 7 * MIB, 64 * 1024, 0, "7m");
   assert(g7->handle == h8);
   agx_bo_unreference(&dev, g7);
   agx_bo_cache_evict_all(&dev);

   struct agx_bo *b512k = agx_bo_create(&dev, 512 * 1024, 64 * 1024, 0, "512k");
   const uint32_t h512k = b512k->handle;
   agx_bo_unreference(&dev, b512k);
   assert(!agx_bo_cache_has(&dev, 192 * 1024, 64 * 1024, 0));
   assert(agx_bo_cache_has(&dev, 256 * 1024, 64 * 1024, 0));
   struct agx_bo *g256k = agx_bo_create(&dev, 256 * 1024, 64 * 1024, 0, "256k");
   assert(g256k->handle == h512k);
   agx_bo_unreference(&dev, g256k);
   agx_bo_cache_evict_all(&dev);

   /* Uncacheable flags and > max_cache_size/2 allocations bypass cache. */
   const unsigned freed_before = mock.freed_count;
   struct agx_bo *nc =
      agx_bo_create(&dev, 64 * 1024, 64 * 1024, AGX_BO_NO_CACHE, "nocache");
   struct agx_bo *sh =
      agx_bo_create(&dev, 64 * 1024, 64 * 1024, AGX_BO_SHARED, "shared");
   struct agx_bo *over_half =
      agx_bo_create(&dev, 128 * MIB + AIL_PAGESIZE, 64 * 1024, 0, "over-cap");
   struct agx_bo *huge =
      agx_bo_create(&dev, 300 * MIB, 64 * 1024, 0, "huge");
   agx_bo_unreference(&dev, nc);
   agx_bo_unreference(&dev, sh);
   agx_bo_unreference(&dev, over_half);
   agx_bo_unreference(&dev, huge);
   assert(dev.bo_cache.size == 0);
   assert(mock.freed_count == freed_before + 4);
   assert(!agx_bo_cache_has(&dev, 64 * 1024, 64 * 1024, AGX_BO_NO_CACHE));
   assert(!agx_bo_cache_has(&dev, 128 * MIB + AIL_PAGESIZE, 64 * 1024, 0));
   assert(!agx_bo_cache_has(&dev, 300 * MIB, 64 * 1024, 0));

   finish_mock_device(&dev);
}

static void
test_mmap_offset_cache_propagation(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   struct agx_bo *bo = agx_bo_create(&dev, 64 * 1024, 64 * 1024, 0, "map");
   assert(bo && !bo->has_mmap_offset);

   /* First agx_bo_map() queries the mmap offset once and caches it on bo. */
   void *p1 = agx_bo_map(bo);
   assert(p1 != NULL);
   assert(bo->has_mmap_offset && bo->mmap_offset != 0);
   assert(mock.mmap_offset_queries == 1);
   assert(mock.mmap_calls == 1);

   /* Simulate vkUnmapMemory + cache round trip: remap skips offset query. */
   bo->_map = NULL;
   bo->_map_size = 0;
   const uint32_t h = bo->handle;
   agx_bo_unreference(&dev, bo);
   struct agx_bo *reused = agx_bo_create(&dev, 64 * 1024, 64 * 1024, 0, "map2");
   assert(reused && reused->handle == h && reused->has_mmap_offset);

   void *p2 = agx_bo_map(reused);
   assert(p2 != NULL);
   assert(mock.mmap_offset_queries == 1);
   assert(mock.mmap_calls == 2);

   /* Owned mapping also reuses the cached offset without another query. */
   size_t owned_size = 0;
   void *p3 = agx_bo_map_owned(reused, NULL, 0, &owned_size);
   assert(p3 != NULL && owned_size == reused->size);
   assert(mock.mmap_offset_queries == 1);
   assert(mock.mmap_calls == 3);
   agx_bo_unmap_owned(reused, p3, owned_size);
   assert(mock.munmap_calls == 1);

   agx_bo_unreference(&dev, reused);
   finish_mock_device(&dev);
}

/* Out of GPU memory, a pool hands out zeroed host memory at GPU address 0
 * with no BO and marks itself failed, instead of aborting; it allocates BOs
 * again once memory is back. */
static void
test_pool_alloc_failure(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "test", 0, false);

   struct agx_bo *bo = NULL;
   struct agx_ptr ok = agx_pool_alloc_aligned_with_bo(&pool, 64, 64, &bo);
   assert(bo && ok.gpu && !pool.failed);

   const size_t big = 1024 * 1024;
   mock.alloc_fail = true;
   struct agx_ptr sink = agx_pool_alloc_aligned_with_bo(&pool, big, 64, &bo);
   assert(pool.failed && !bo && sink.cpu && sink.gpu == 0);
   for (size_t i = 0; i < big; ++i)
      assert(((const uint8_t *)sink.cpu)[i] == 0);
   memset(sink.cpu, 0xff, big);

   static uint8_t data[1024 * 1024];
   assert(agx_pool_upload_aligned(&pool, data, sizeof(data), 64) == 0);

   assert(util_dynarray_num_elements(&pool.host, void *) == 1);
   mock.alloc_fail = false;
   mock.map_fail = true;
   assert(agx_pool_upload_aligned(&pool, data, sizeof(data), 64) == 0);
   assert(util_dynarray_num_elements(&pool.host, void *) == 1);
   assert(pool.transient_bo->va->addr == ok.gpu);
   mock.map_fail = false;
   pool.failed = false;
   struct agx_ptr again = agx_pool_alloc_aligned_with_bo(&pool, big, 64, &bo);
   assert(bo && again.gpu && !pool.failed);

   agx_pool_cleanup(&pool);
   finish_mock_device(&dev);
}

static void
test_scratch_map_failure(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;
   mock.real_maps = true;
   dev.params.num_cores_per_cluster = dev.params.num_clusters_total = 1;
   dev.params.core_masks[0] = 1;

   struct agx_scratch scratch;
   agx_scratch_init(&dev, &scratch);
   assert(agx_scratch_alloc(&scratch, 8, 1));
   struct agx_bo *old = scratch.buf;
   void *old_header = scratch.header;
   unsigned old_size = scratch.size_dwords;
   mock.map_fail = true;
   assert(!agx_scratch_alloc(&scratch, old_size * 2, 2));
   assert(scratch.buf == old && scratch.header == old_header);
   assert(scratch.size_dwords == old_size && scratch.subgroups == 1);
   mock.map_fail = false;
   assert(agx_scratch_alloc(&scratch, old_size * 2, 2));
   assert(scratch.buf != old);
   agx_scratch_fini(&scratch);
   finish_mock_device(&dev);
}

static void
test_willneed_runs_outside_bo_cache_lock(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.expect_willneed_unlocked = true;

   struct agx_bo *first = agx_bo_create(&dev, 4 * AIL_PAGESIZE, 0, 0, "a");
   struct agx_bo *second = agx_bo_create(&dev, 4 * AIL_PAGESIZE, 0, 0, "b");
   assert(first && second);

   agx_bo_unreference(&dev, first);
   agx_bo_unreference(&dev, second);

   /* Mark both cached entries purgeable so fetch must issue WILLNEED. */
   first->purgeable = true;
   second->purgeable = true;

   /* Case 1: retained BO reclaimed outside bo_cache.lock. */
   mock.madvise_retain = true;
   struct agx_bo *reused = agx_bo_create(&dev, 4 * AIL_PAGESIZE, 0, 0, "c");
   assert(reused == second);
   assert(mock.willneed_calls == 1);

   /* Case 2: purged BO discarded outside bo_cache.lock, falling back to alloc. */
   mock.madvise_retain = false;
   mock.expect_bo_map_locked = true;
   struct agx_bo *fresh = agx_bo_create(&dev, 4 * AIL_PAGESIZE, 0, 0, "d");
   assert(fresh && fresh != first && fresh != second);
   assert(mock.willneed_calls == 2);
   mock.expect_bo_map_locked = false;

   agx_bo_unreference(&dev, reused);
   agx_bo_unreference(&dev, fresh);
   finish_mock_device(&dev);
}

static void
test_usc_vma_lock_independent_of_main_vma_lock(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   util_vma_heap_init(&dev.usc_heap, UINT64_C(0x100000000), UINT64_C(0x10000000));

   /* Holding main vma_lock must not block AGX_VA_USC allocation or free. */
   simple_mtx_lock(&dev.vma_lock);
   struct agx_va *usc_va = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_VA_USC, 0);
   assert(usc_va && usc_va->addr >= UINT64_C(0x100000000));
   agx_va_free(&dev, usc_va, false);
   simple_mtx_unlock(&dev.vma_lock);

   /* Holding usc_vma_lock must not block main_heap allocation or free. */
   simple_mtx_lock(&dev.usc_vma_lock);
   struct agx_va *main_va = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(main_va && main_va->addr >= UINT64_C(0x2000000000));
   agx_va_free(&dev, main_va, false);
   simple_mtx_unlock(&dev.usc_vma_lock);

   util_vma_heap_finish(&dev.usc_heap);
   finish_mock_device(&dev);
}

static void
test_extra_user_heap_spill_and_sparse_isolation(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   util_vma_heap_finish(&dev.main_heap);

   /* Reproduce 96 GiB M2 Max user VA geometry. */
   const uint64_t raw_start = UINT64_C(0x1200000000);
   const uint64_t user_limit = UINT64_C(0x77ffff8000);
   const uint64_t main_start = UINT64_C(0x2000000000);
   const uint64_t main_size = UINT64_C(0x1000000000); /* 64 GiB */
   dev.main_heap_base = main_start;
   dev.main_heap_size = main_size;
   dev.sparse_ro_offset = main_size;
   util_vma_heap_init(&dev.main_heap, main_start, main_size);
   dev.extra_heap_initialized = agx_extra_user_heap_init(
      AGX_CHIP_G14X, &dev.extra_heap, raw_start, user_limit, main_start,
      main_size);
   assert(dev.extra_heap_initialized);
   dev.extra_heap_size = dev.extra_heap.free_size;

   /* Single process allocates 100 GiB of ordinary non-sparse VAs (past the
    * 64 GiB main_heap cap): first fills main_heap, then spills cleanly into
    * extra_heap without ever touching [main_start + main_size, main_start +
    * 2 * main_size). */
   const uint64_t chunk = (UINT64_C(1) << 30) - dev.guard_size;
   struct agx_va *vas[100];
   unsigned in_main = 0, in_extra = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(vas); ++i) {
      vas[i] = agx_va_alloc(&dev, chunk, AIL_PAGESIZE, 0, 0);
      assert(vas[i] != NULL);
      if (vas[i]->flags & AGX_VA_EXTRA) {
         assert(vas[i]->addr < main_start ||
                vas[i]->addr >= main_start + 2 * main_size);
         in_extra++;
      } else {
         assert(vas[i]->addr >= main_start &&
                vas[i]->addr + vas[i]->size_B <= main_start + main_size);
         in_main++;
      }
   }
   assert(in_main == 64 && in_extra == 36);

   /* Negative control: with main_heap exhausted, a sparse-alias VA must refuse
    * rather than spilling into extra_heap where +sparse_ro_offset is invalid. */
   assert(agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_SPARSE_ALIAS,
                       0) == NULL);

   /* Free one main_heap VA: sparse-alias allocation succeeds in main_heap and
    * carries a valid lower-half address (!agx_addr_is_ro). */
   agx_va_free(&dev, vas[0], false);
   vas[0] = NULL;
   struct agx_va *sparse = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_VA_SPARSE_ALIAS, 0);
   assert(sparse != NULL);
   assert(!(sparse->flags & AGX_VA_EXTRA));
   assert(!agx_addr_is_ro(&dev, sparse->addr));
   agx_va_free(&dev, sparse, false);

   for (unsigned i = 1; i < ARRAY_SIZE(vas); ++i)
      agx_va_free(&dev, vas[i], false);
   assert(dev.main_heap.free_size == main_size);
   assert(dev.extra_heap.free_size == dev.extra_heap_size);

   util_vma_heap_finish(&dev.extra_heap);
   dev.extra_heap_initialized = false;
   finish_mock_device(&dev);
}

static void
test_m5_extra_user_heap_spill_and_sparse_isolation(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   util_vma_heap_finish(&dev.main_heap);

   struct agx_m5_va_layout layout;
   assert(agx_m5_va_layout(0x4000, UINT64_C(0x3ffffff8000), 0x20000000,
                           AGX_M5_SHADER_BASE, &layout));
   const uint64_t main_start = layout.data_start; /* 0x40_0000_0000 */
   const uint64_t main_size = UINT64_C(0x2000000000); /* 128 GiB */

   dev.chip = AGX_CHIP_G17D;
   dev.main_heap_base = main_start;
   dev.main_heap_size = main_size;
   dev.sparse_ro_offset = main_size;
   util_vma_heap_init(&dev.main_heap, main_start, main_size);
   dev.extra_heap_initialized = agx_extra_user_heap_init(
      AGX_CHIP_G17D, &dev.extra_heap, layout.driver_end, layout.data_end,
      main_start, main_size);
   assert(dev.extra_heap_initialized);
   dev.extra_heap_size = dev.extra_heap.free_size;
   assert(dev.extra_heap_size == (UINT64_C(160) << 30));

   /* Allocate 160 x 1 GiB non-sparse VAs (past the 128 GiB main_heap cap):
    * first 128 fill main_heap, next 32 spill into extra_heap inside
    * [driver_end, data_start) without touching [driver_start, driver_end) or
    * [data_start + main_size, data_end). */
   const uint64_t chunk = (UINT64_C(1) << 30) - dev.guard_size;
   struct agx_va *vas[160];
   unsigned in_main = 0, in_extra = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(vas); ++i) {
      vas[i] = agx_va_alloc(&dev, chunk, AIL_PAGESIZE, 0, 0);
      assert(vas[i] != NULL);
      uint64_t compact = 0;
      assert(agx_m5_vdm_compact(vas[i]->addr, &compact));
      if (vas[i]->flags & AGX_VA_EXTRA) {
         assert(vas[i]->addr >= layout.driver_end &&
                vas[i]->addr + vas[i]->size_B <= layout.data_start);
         in_extra++;
      } else {
         assert(vas[i]->addr >= main_start &&
                vas[i]->addr + vas[i]->size_B <= main_start + main_size);
         in_main++;
      }
   }
   assert(in_main == 128 && in_extra == 32);

   /* With main_heap full, sparse-alias allocation must fail instead of spilling
    * into extra_heap where +sparse_ro_offset would land inside [0x38.., 0x60..). */
   assert(agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_SPARSE_ALIAS,
                       0) == NULL);

   agx_va_free(&dev, vas[0], false);
   vas[0] = NULL;
   struct agx_va *sparse = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_VA_SPARSE_ALIAS, 0);
   assert(sparse != NULL);
   assert(!(sparse->flags & AGX_VA_EXTRA));
   assert(!agx_addr_is_ro(&dev, sparse->addr));
   agx_va_free(&dev, sparse, false);

   for (unsigned i = 1; i < ARRAY_SIZE(vas); ++i)
      agx_va_free(&dev, vas[i], false);
   assert(dev.main_heap.free_size == main_size);
   assert(dev.extra_heap.free_size == dev.extra_heap_size);

   util_vma_heap_finish(&dev.extra_heap);
   dev.extra_heap_initialized = false;
   finish_mock_device(&dev);
}

static uint64_t
scratch_header_core_blocklist(const void *header, unsigned core_id)
{
   /* Matches struct agx_helper_header in src/aurora/libagx/helper.h:
    * 8-byte header followed by 88-byte per-core records whose first field is
    * the 64-bit blocklist GPU VA. */
   uint64_t va = 0;
   memcpy(&va, (const uint8_t *)header + 8u + (size_t)core_id * 88u, sizeof(va));
   return va;
}

static void
test_scratch_max_log4_block(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;
   mock.real_maps = true;
   dev.params.num_cores_per_cluster = 1;
   dev.params.num_clusters_total = 1;
   dev.params.core_masks[0] = 1;

   /* dwords in [98305, 131072] (3 * 32768 + 1 .. AGX_MAX_SCRATCH_DWORDS) must
    * stay at AGX_MAX_SCRATCH_BLOCK_LOG4 (6 -> 4 MiB blocks, 4 blocks, mask
    * 0x7f) instead of incrementing log4 to 7 (16 MiB block, mask 0xff). */
   const uint32_t cases[] = { 98305u, 131071u, 131072u };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      assert(agx_scratch_alloc(&scratch, cases[i], 1));
      assert(scratch.size_dwords == 131072u);
      assert(scratch.buf != NULL && scratch.buf->va != NULL);
      if (scratch.buf->align != 4 * MIB) {
         fprintf(stderr, "FAIL: dwords=%u got align=0x%zx expected 0x%llx\n",
                 cases[i], scratch.buf->align, (unsigned long long)(4 * MIB));
         exit(1);
      }

      const uint64_t bl_va = scratch_header_core_blocklist(scratch.header, 0);
      assert(bl_va >= scratch.buf->va->addr);
      const uint64_t bl_off = bl_va - scratch.buf->va->addr;
      assert(bl_off + 16u <= scratch.buf->size);
      uint32_t blocks[4];
      memcpy(blocks, (const uint8_t *)scratch.buf->_map + bl_off,
             sizeof(blocks));
      if ((blocks[0] & 0xffu) != 0x7fu || !blocks[1] || !blocks[2] ||
          !blocks[3]) {
         fprintf(stderr,
                 "FAIL: dwords=%u got blocks=[0x%x, 0x%x, 0x%x, 0x%x] "
                 "(mask=0x%x)\n",
                 cases[i], blocks[0], blocks[1], blocks[2], blocks[3],
                 blocks[0] & 0xffu);
         exit(1);
      }
      agx_scratch_fini(&scratch);
   }

   finish_mock_device(&dev);
}

static void
test_scratch_dwords_bounds(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;
   mock.real_maps = true;
   dev.params.num_cores_per_cluster = 1;
   dev.params.num_clusters_total = 1;
   dev.params.core_masks[0] = 1;

   struct agx_scratch scratch;
   agx_scratch_init(&dev, &scratch);
   assert(agx_scratch_alloc(&scratch, 8, 1));
   struct agx_bo *old_buf = scratch.buf;
   const uint32_t old_size = scratch.size_dwords;

   /* Oversized requests must be rejected cleanly without truncating size,
    * wrapping DIV_ROUND_UP, or triggering C11 shift UB. */
   const uint32_t bad_dwords[] = { 131072u + 1u, 1u << 31, UINT32_MAX };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_dwords); ++i) {
      if (agx_scratch_alloc(&scratch, bad_dwords[i], 1)) {
         fprintf(stderr, "FAIL: accepted oversized dwords=%u (size=%u)\n",
                 bad_dwords[i], scratch.size_dwords);
         exit(1);
      }
      assert(scratch.buf == old_buf && scratch.size_dwords == old_size);
   }

   /* Bucket calculation must saturate at AGX_SPILL_SIZE_BUCKETS - 1 (15)
    * instead of wrapping DIV_ROUND_UP. */
   const uint32_t max_bucket = agx_scratch_get_bucket(UINT32_MAX);
   if (max_bucket != 15u) {
      fprintf(stderr, "FAIL: bucket(UINT32_MAX)=%u expected 15\n", max_bucket);
      exit(1);
   }
   assert(agx_scratch_get_bucket(131072u + 1u) == 15u);

   agx_scratch_fini(&scratch);
   finish_mock_device(&dev);
}

static void
test_scratch_core_mask_and_bounds(void)
{
   /* Case 1: core index >= 32 in 64-bit core_masks must not trigger 32-bit
    * BITFIELD_BIT shift UB and must populate hdr->cores[33].blocklist. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = true;
      mock.real_maps = true;
      dev.params.num_clusters_total = 1;
      dev.params.num_cores_per_cluster = 36;
      dev.params.core_masks[0] = UINT64_C(1) << 33;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (scratch.num_cores != 1 || !agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: high core_mask bit 33 failed (num_cores=%u)\n",
                 scratch.num_cores);
         exit(1);
      }
      assert(scratch_header_core_blocklist(scratch.header, 33) != 0);
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }

   /* Case 2: num_clusters_total > DRM_ASAHI_MAX_CLUSTERS must clamp to
    * ARRAY_SIZE(core_masks) rather than reading core_masks out of bounds. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = true;
      mock.real_maps = true;
      dev.params.num_clusters_total = DRM_ASAHI_MAX_CLUSTERS + 4;
      dev.params.num_cores_per_cluster = 1;
      dev.params.core_masks[0] = 1;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (scratch.num_cores != 1 || !agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: oversized num_clusters_total failed (num_cores=%u)\n",
                 scratch.num_cores);
         exit(1);
      }
      assert(scratch_header_core_blocklist(scratch.header, 0) != 0);
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }

   /* Case 3: zero active cores must refuse allocation cleanly. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = true;
      mock.real_maps = true;
      dev.params.num_clusters_total = 1;
      dev.params.num_cores_per_cluster = 1;
      dev.params.core_masks[0] = 0;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: allocated scratch with zero active cores\n");
         exit(1);
      }
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }
}

static void
test_scratch_va_and_null_guards(void)
{
   /* Case 1: NULL pointers must not crash. */
   assert(!agx_scratch_alloc(NULL, 8, 1));
   agx_scratch_init(NULL, NULL);
   agx_scratch_fini(NULL);

   /* Case 2: BO without VA (bo->va == NULL) must fail cleanly instead of
    * dereferencing NULL. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = false;
      mock.real_maps = true;
      dev.params.num_clusters_total = 1;
      dev.params.num_cores_per_cluster = 1;
      dev.params.core_masks[0] = 1;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: accepted BO without VA\n");
         exit(1);
      }
      assert(scratch.buf == NULL);
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }

   /* Case 3: GPU VA >= 1 TiB (1ULL << 40) cannot fit in 32-bit >>8 hardware
    * blocklist fields and must be rejected rather than silently truncated. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      util_vma_heap_finish(&dev.main_heap);
      util_vma_heap_init(&dev.main_heap, UINT64_C(1) << 40, UINT64_C(1) << 30);
      mock.alloc_va = true;
      mock.real_maps = true;
      dev.params.num_clusters_total = 1;
      dev.params.num_cores_per_cluster = 1;
      dev.params.core_masks[0] = 1;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: accepted >40-bit VA 0x%llx (truncated)\n",
                 (unsigned long long)scratch.buf->va->addr);
         exit(1);
      }
      assert(scratch.buf == NULL);
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }
}

static void
test_va_size_overflow_and_zero(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   const uint64_t initial_free = dev.main_heap.free_size;

   /* Positive control: normal allocation includes guard_size and frees cleanly. */
   struct agx_va *ok = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(ok != NULL);
   assert(ok->addr >= dev.main_heap_base);
   assert(ok->size_B == AIL_PAGESIZE + dev.guard_size);
   agx_va_free(&dev, ok, false);
   assert(dev.main_heap.free_size == initial_free);

   /* Negative control 1: size_B + dev.guard_size uint64 wraparound must be
    * rejected rather than allocating a tiny wrapped VA. */
   const uint64_t wrap_to_page = UINT64_MAX - (dev.guard_size / 2) + 1;
   struct agx_va *wrapped = agx_va_alloc(&dev, wrap_to_page, AIL_PAGESIZE, 0, 0);
   if (wrapped != NULL) {
      fprintf(stderr,
              "FAIL: accepted wrapping size_B=0x%llx (got addr=0x%llx size_B=0x%llx)\n",
              (unsigned long long)wrap_to_page,
              (unsigned long long)wrapped->addr,
              (unsigned long long)wrapped->size_B);
      agx_va_free(&dev, wrapped, false);
      finish_mock_device(&dev);
      exit(1);
   }
   assert(dev.main_heap.free_size == initial_free);

   /* Negative control 2: size_B == 0 must be rejected cleanly both with and
    * without a guard page. */
   struct agx_va *zero = agx_va_alloc(&dev, 0, AIL_PAGESIZE, 0, 0);
   if (zero != NULL) {
      fprintf(stderr, "FAIL: accepted zero size_B with guard_size=%llu\n",
              (unsigned long long)dev.guard_size);
      agx_va_free(&dev, zero, false);
      finish_mock_device(&dev);
      exit(1);
   }
   const uint64_t saved_guard = dev.guard_size;
   dev.guard_size = 0;
   zero = agx_va_alloc(&dev, 0, AIL_PAGESIZE, 0, 0);
   if (zero != NULL) {
      fprintf(stderr, "FAIL: accepted zero size_B with guard_size=0\n");
      agx_va_free(&dev, zero, false);
      finish_mock_device(&dev);
      exit(1);
   }
   dev.guard_size = saved_guard;

   /* Negative control 3: AGX_VA_FIXED with fixed_va + total_size_B overflow
    * must be rejected cleanly. */
   const uint64_t high_fixed = UINT64_MAX - AIL_PAGESIZE + 1;
   struct agx_va *fixed_ovf =
      agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED, high_fixed);
   if (fixed_ovf != NULL) {
      fprintf(stderr, "FAIL: accepted overflowing fixed_va=0x%llx\n",
              (unsigned long long)high_fixed);
      agx_va_free(&dev, fixed_ovf, false);
      finish_mock_device(&dev);
      exit(1);
   }
   assert(dev.main_heap.free_size == initial_free);

   finish_mock_device(&dev);
}

static void
test_va_align_and_fixed_guards(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   const uint64_t initial_free = dev.main_heap.free_size;

   /* Positive control: aligned AGX_VA_FIXED allocation succeeds at the exact
    * requested address. */
   const uint64_t fixed_target = UINT64_C(0x2000100000);
   struct agx_va *fixed_ok = agx_va_alloc(
      &dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED, fixed_target);
   assert(fixed_ok != NULL && fixed_ok->addr == fixed_target);
   agx_va_free(&dev, fixed_ok, false);
   assert(dev.main_heap.free_size == initial_free);

   /* align_B == 0 must return NULL instead of crashing with SIGFPE. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, 0, 0, 0) != NULL) {
      fprintf(stderr, "FAIL: accepted align_B == 0\n");
      finish_mock_device(&dev);
      exit(1);
   }

   /* Non-power-of-two align_B (including >32-bit values whose low 32 bits are
    * a power of two) must return NULL instead of aborting. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, 3, 0, 0) != NULL ||
       agx_va_alloc(&dev, AIL_PAGESIZE, 4096 + 1, 0, 0) != NULL ||
       agx_va_alloc(&dev, AIL_PAGESIZE, (UINT64_C(1) << 32) | AIL_PAGESIZE, 0,
                    0) != NULL) {
      fprintf(stderr, "FAIL: accepted non-power-of-two align_B\n");
      finish_mock_device(&dev);
      exit(1);
   }

   /* AGX_VA_FIXED requires non-zero, aligned fixed_va; non-fixed requires 0. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED, 0) !=
       NULL) {
      fprintf(stderr, "FAIL: accepted AGX_VA_FIXED with fixed_va == 0\n");
      finish_mock_device(&dev);
      exit(1);
   }
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED,
                    fixed_target + 4096) != NULL) {
      fprintf(stderr, "FAIL: accepted misaligned AGX_VA_FIXED\n");
      finish_mock_device(&dev);
      exit(1);
   }
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, fixed_target) !=
       NULL) {
      fprintf(stderr, "FAIL: accepted non-fixed alloc with non-zero fixed_va\n");
      finish_mock_device(&dev);
      exit(1);
   }

   assert(dev.main_heap.free_size == initial_free);
   finish_mock_device(&dev);
}

static void
test_va_uninitialized_heap_and_flags(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   const uint64_t initial_free = dev.main_heap.free_size;

   /* NULL device must not crash. */
   assert(agx_va_alloc(NULL, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0) == NULL);

   /* Positive control: once replay_heap is initialized, AGX_VA_CAPTURE_REPLAY
    * allocates inside replay_heap and frees cleanly. */
   const uint64_t replay_base = UINT64_C(0x3000000000);
   const uint64_t replay_size = UINT64_C(0x10000000);
   util_vma_heap_init(&dev.replay_heap, replay_base, replay_size);
   dev.replay_heap_initialized = true;
   struct agx_va *rep_ok = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_VA_CAPTURE_REPLAY, 0);
   assert(rep_ok != NULL && rep_ok->addr >= replay_base &&
          rep_ok->addr + rep_ok->size_B <= replay_base + replay_size);
   agx_va_free(&dev, rep_ok, false);
   assert(dev.replay_heap.free_size == replay_size);
   util_vma_heap_finish(&dev.replay_heap);
   memset(&dev.replay_heap, 0, sizeof(dev.replay_heap));
   dev.replay_heap_initialized = false;

   /* Uninitialized replay_heap must return NULL rather than abort/SIGSEGV. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_CAPTURE_REPLAY,
                    0) != NULL) {
      fprintf(stderr, "FAIL: accepted AGX_VA_CAPTURE_REPLAY on uninitialized heap\n");
      finish_mock_device(&dev);
      exit(1);
   }

   /* Caller-supplied AGX_VA_EXTRA and conflicting heap flags must return NULL. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_EXTRA, 0) !=
       NULL) {
      fprintf(stderr, "FAIL: accepted caller-supplied AGX_VA_EXTRA\n");
      finish_mock_device(&dev);
      exit(1);
   }

   util_vma_heap_init(&dev.usc_heap, UINT64_C(0x100000000), UINT64_C(0x10000000));
   util_vma_heap_init(&dev.replay_heap, replay_base, replay_size);
   dev.replay_heap_initialized = true;
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                    AGX_VA_USC | AGX_VA_CAPTURE_REPLAY, 0) != NULL) {
      fprintf(stderr, "FAIL: accepted conflicting AGX_VA_USC | AGX_VA_CAPTURE_REPLAY\n");
      util_vma_heap_finish(&dev.replay_heap);
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
      exit(1);
   }
   util_vma_heap_finish(&dev.replay_heap);
   dev.replay_heap_initialized = false;
   util_vma_heap_finish(&dev.usc_heap);

   assert(dev.main_heap.free_size == initial_free);
   finish_mock_device(&dev);
}

static void
test_va_free_unbind_leak_and_guards(void)
{
   /* NULL dev/va must not crash. */
   agx_va_free(NULL, NULL, false);
   agx_va_free(NULL, NULL, true);

   struct agx_device dev;
   init_mock_device(&dev);
   util_vma_heap_init(&dev.usc_heap, UINT64_C(0x100000000), UINT64_C(0x10000000));
   const uint64_t initial_free = dev.main_heap.free_size;

   /* Positive control: normal unbind invokes bo_bind with RW+RO unbind ops and
    * recycles the VA range. */
   struct agx_va *ok = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(ok != NULL);
   const uint64_t ok_addr = ok->addr;
   mock.bind_calls = 0;
   mock.bind_fail = false;
   agx_va_free(&dev, ok, true);
   assert(mock.bind_calls == 2);
   assert(mock.last_bind.flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_bind.range == AIL_PAGESIZE);
   assert(mock.last_bind.addr == agx_rw_addr_to_ro(&dev, ok_addr));
   assert(dev.main_heap.free_size == initial_free);

   /* Negative control 1: failed bo_bind must quarantine the VA address (never
    * recycle it into main_heap) while STILL freeing struct agx_va on the host. */
   mock.bind_fail = true;
   const unsigned iters = 2048;
   const uint64_t free_before_fail = dev.main_heap.free_size;
   const struct mallinfo2 mi_before = mallinfo2();
   for (unsigned i = 0; i < iters; ++i) {
      struct agx_va *va = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
      assert(va != NULL);
      agx_va_free(&dev, va, true);
   }
   const struct mallinfo2 mi_after = mallinfo2();
   mock.bind_fail = false;

   /* Every failed-unbind VA must stay quarantined in main_heap. */
   assert(dev.main_heap.free_size ==
          free_before_fail - (uint64_t)iters * (AIL_PAGESIZE + dev.guard_size));
   /* Host heap must not leak 2048 * sizeof(struct agx_va) (~64 KiB). */
   const size_t leaked = mi_after.uordblks > mi_before.uordblks
                            ? mi_after.uordblks - mi_before.uordblks
                            : 0;
   if (leaked >= 4096) {
      fprintf(stderr,
              "FAIL: failed unbind leaked %zu bytes over %u iterations\n",
              leaked, iters);
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
      exit(1);
   }

   /* Negative control 2: unbind on AGX_VA_USC must not abort or unbind a bogus
    * RO shadow address. */
   struct agx_va *usc_va =
      agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_USC, 0);
   assert(usc_va != NULL);
   mock.bind_calls = 0;
   agx_va_free(&dev, usc_va, true);
   if (mock.bind_calls != 0) {
      fprintf(stderr, "FAIL: unbind on AGX_VA_USC called bo_bind (%u)\n",
              mock.bind_calls);
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
      exit(1);
   }

   /* Negative control 3: corrupted size_B < guard_size must not underflow
    * bound_size_B or pass huge range to bo_bind. */
   struct agx_va *short_va = malloc(sizeof(*short_va));
   assert(short_va != NULL);
   *short_va = (struct agx_va){
      .flags = 0,
      .size_B = dev.guard_size - 1,
      .addr = UINT64_C(0x2000000000),
   };
   mock.bind_calls = 0;
   agx_va_free(&dev, short_va, true);
   if (mock.bind_calls != 0) {
      fprintf(stderr, "FAIL: size_B < guard_size called bo_bind (%u)\n",
              mock.bind_calls);
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
      exit(1);
   }

   /* Negative control 4: NULL dev->ops.bo_bind with unbind=true must not
    * crash with SIGSEGV. */
   struct agx_va *nobind_va =
      agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(nobind_va != NULL);
   dev.ops.bo_bind = NULL;
   agx_va_free(&dev, nobind_va, true);
   dev.ops.bo_bind = mock_bo_bind;

   /* Negative control 5: freeing a VA tagged with an uninitialized heap must
    * not crash with SIGSEGV/SIGABRT. */
   struct agx_va *orphan_replay = malloc(sizeof(*orphan_replay));
   assert(orphan_replay != NULL);
   *orphan_replay = (struct agx_va){
      .flags = AGX_VA_CAPTURE_REPLAY,
      .size_B = AIL_PAGESIZE + dev.guard_size,
      .addr = UINT64_C(0x3000000000),
   };
   agx_va_free(&dev, orphan_replay, false);

   util_vma_heap_finish(&dev.usc_heap);
   finish_mock_device(&dev);
}

static void
test_zero_guard_bind_and_unbind_lifecycle(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   util_vma_heap_init(&dev.usc_heap, UINT64_C(0x10000000000),
                      UINT64_C(0x100000000));
   util_vma_heap_init(&dev.extra_heap, UINT64_C(0x4000000000),
                      UINT64_C(0x100000000));
   dev.extra_heap_initialized = true;

   struct agx_bo zero_bo = {
      .dev = &dev,
      .size = 4 * AIL_PAGESIZE,
      .handle = 777,
      .uapi_handle = 777,
   };
   dev.zero_bo = &zero_bo;
   const uint64_t initial_free = dev.main_heap.free_size;

   /* 1. !soft_fault non-USC BO bind batches main BO + read-only zero_bo guard
    * in one bo_bind ioctl, and agx_va_bind_zero_guard binds both guards.
    * agx_va_free(..., false) explicitly unbinds BOTH guard pages before
    * returning the VA to main_heap. */
   struct agx_bo bo = {
      .dev = &dev,
      .size = 4 * AIL_PAGESIZE,
      .handle = 10,
      .uapi_handle = 10,
   };
   bo.va = agx_va_alloc(&dev, bo.size, AIL_PAGESIZE, 0, 0);
   assert(bo.va != NULL);
   assert(agx_bo_bind_with_guard(&dev, &bo, bo.va, bo.va->addr, bo.size, 0,
                                 DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE) ==
          0);
   assert(mock.bind_batches == 1);
   assert(mock.last_bind_count == 2);
   assert(mock.last_binds[0].handle == 10);
   assert(mock.last_binds[0].addr == bo.va->addr);
   assert(mock.last_binds[0].range == bo.size);
   assert(mock.last_binds[1].handle == zero_bo.uapi_handle);
   assert(mock.last_binds[1].addr == bo.va->addr + bo.size);
   assert(mock.last_binds[1].range == dev.guard_size);
   assert(mock.last_binds[1].flags == DRM_ASAHI_BIND_READ);
   assert(bo.va->guard_bound && !bo.va->ro_guard_bound);

   assert(agx_va_bind_zero_guard(&dev, bo.va, true) == 0);
   assert(mock.bind_batches == 2);
   assert(mock.last_bind_count == 2);
   assert(mock.last_binds[0].handle == zero_bo.uapi_handle);
   assert(mock.last_binds[0].addr == bo.va->addr + bo.size);
   assert(mock.last_binds[1].handle == zero_bo.uapi_handle);
   assert(mock.last_binds[1].addr ==
          agx_rw_addr_to_ro(&dev, bo.va->addr) + bo.size);
   assert(mock.last_binds[1].range == dev.guard_size);
   assert(mock.last_binds[1].flags == DRM_ASAHI_BIND_READ);
   assert(bo.va->ro_guard_bound);

   const uint64_t bo_addr = bo.va->addr;
   agx_va_free(&dev, bo.va, false);
   assert(mock.bind_batches == 3);
   assert(mock.last_bind_count == 2);
   assert(mock.last_binds[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[0].addr == bo_addr + bo.size);
   assert(mock.last_binds[0].range == dev.guard_size);
   assert(mock.last_binds[1].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[1].addr == agx_rw_addr_to_ro(&dev, bo_addr) + bo.size);
   assert(mock.last_binds[1].range == dev.guard_size);
   assert(dev.main_heap.free_size == initial_free);

   /* 2. Sparse/capture-replay VA (agx_va_bind_zero_guard + agx_va_free(true))
    * unbinds full va->size_B (bound range + guard page) in both halves. */
   struct agx_va *sva = agx_va_alloc(&dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE,
                                     AGX_VA_SPARSE_ALIAS, 0);
   assert(sva != NULL);
   assert(agx_va_bind_zero_guard(&dev, sva, true) == 0);
   assert(mock.last_bind_count == 2);
   assert(sva->guard_bound && sva->ro_guard_bound);
   const uint64_t sva_addr = sva->addr;
   const uint64_t sva_size = sva->size_B;
   agx_va_free(&dev, sva, true);
   assert(mock.last_bind_count == 2);
   assert(mock.last_binds[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[0].addr == sva_addr);
   assert(mock.last_binds[0].range == sva_size);
   assert(mock.last_binds[1].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[1].addr == agx_rw_addr_to_ro(&dev, sva_addr));
   assert(mock.last_binds[1].range == sva_size);
   assert(dev.main_heap.free_size == initial_free);

   /* 3. Unbind failure must quarantine the VA rather than returning it to the
    * VMA heap (preventing -EEXIST on reuse). */
   struct agx_va *qva = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(qva != NULL);
   assert(agx_va_bind_zero_guard(&dev, qva, false) == 0);
   const uint64_t qva_size = qva->size_B;
   mock.bind_fail = true;
   agx_va_free(&dev, qva, false);
   mock.bind_fail = false;
   assert(dev.main_heap.free_size == initial_free - qva_size);

   /* 4. USC VAs and soft-fault devices do NOT bind a zero guard page. */
   struct agx_va *usc = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                     AGX_VA_USC, 0);
   assert(usc != NULL);
   const unsigned batches_before = mock.bind_batches;
   assert(agx_bo_bind_with_guard(&dev, &bo, usc, usc->addr, AIL_PAGESIZE, 0,
                                 DRM_ASAHI_BIND_READ) == 0);
   assert(mock.bind_batches == batches_before + 1);
   assert(mock.last_bind_count == 1);
   assert(!usc->guard_bound);
   agx_va_free(&dev, usc, false);
   assert(mock.bind_batches == batches_before + 1);

   dev.params.features |= DRM_ASAHI_FEATURE_SOFT_FAULTS;
   struct agx_va *sf = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(sf != NULL);
   assert(agx_bo_bind_with_guard(&dev, &bo, sf, sf->addr, AIL_PAGESIZE, 0,
                                 DRM_ASAHI_BIND_READ) == 0);
   assert(mock.last_bind_count == 1);
   assert(!sf->guard_bound);
   agx_va_free(&dev, sf, false);

   /* 5. Overflow-heap (AGX_VA_EXTRA) BOs still bind and unbind the RW zero
    * guard page cleanly without touching an RO shadow. */
   dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
   struct agx_va *eva = calloc(1, sizeof(*eva));
   assert(eva != NULL);
   const uint64_t extra_initial = dev.extra_heap.free_size;
   eva->size_B = 2 * AIL_PAGESIZE + dev.guard_size;
   eva->addr = util_vma_heap_alloc(&dev.extra_heap, eva->size_B, AIL_PAGESIZE);
   assert(eva->addr != 0);
   eva->flags = AGX_VA_EXTRA;
   assert(agx_bo_bind_with_guard(&dev, &bo, eva, eva->addr, 2 * AIL_PAGESIZE, 0,
                                 DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE) ==
          0);
   assert(mock.last_bind_count == 2);
   assert(eva->guard_bound && !eva->ro_guard_bound);
   const uint64_t eva_addr = eva->addr;
   agx_va_free(&dev, eva, false);
   assert(mock.last_bind_count == 1);
   assert(mock.last_binds[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[0].addr == eva_addr + 2 * AIL_PAGESIZE);
   assert(mock.last_binds[0].range == dev.guard_size);
   assert(dev.extra_heap.free_size == extra_initial);

   util_vma_heap_finish(&dev.extra_heap);
   util_vma_heap_finish(&dev.usc_heap);
   finish_mock_device(&dev);
}

static void
test_live_bo_size_counter_lifecycle(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   p_atomic_uint64_t live_counter = {0};
   p_atomic_uint64_t cached_counter = {0};
   dev.live_bo_size_counter = &live_counter;
   dev.bo_cache.size_counter = &cached_counter;

   const size_t sz = 64 * 1024;

   /* Internal BO increments live_bo_size_counter and transfers to cached on
    * unreference without double-counting. */
   struct agx_bo *bo1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "internal");
   assert(bo1 && bo1->live_counted);
   const uint32_t h1 = bo1->handle;
   assert(p_atomic_read(&live_counter.value) == sz);
   assert(p_atomic_read(&cached_counter.value) == 0);

   agx_bo_unreference(&dev, bo1);
   assert(p_atomic_read(&live_counter.value) == 0);
   assert(p_atomic_read(&cached_counter.value) == sz);

   /* AGX_BO_UNCOUNTED reuses the cached BO without counting in live, and leaves
    * bo->flags clean so subsequent internal allocations reuse it too. */
   struct agx_bo *app = agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_UNCOUNTED,
                                      "app");
   assert(app && app->handle == h1 && !app->live_counted);
   assert(!(app->flags & AGX_BO_UNCOUNTED));
   assert(p_atomic_read(&live_counter.value) == 0);
   assert(p_atomic_read(&cached_counter.value) == 0);

   agx_bo_unreference(&dev, app);
   assert(p_atomic_read(&live_counter.value) == 0);
   assert(p_atomic_read(&cached_counter.value) == sz);

   struct agx_bo *bo2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "internal2");
   assert(bo2 && bo2->handle == h1 && bo2->live_counted);
   assert(p_atomic_read(&live_counter.value) == sz);
   assert(p_atomic_read(&cached_counter.value) == 0);

   /* Direct agx_bo_free() (as on agx_create_fixed_bo() bind failure) must also
    * decrement live_bo_size_counter rather than leaking it. */
   simple_mtx_lock(&dev.bo_map_lock);
   agx_bo_free(&dev, bo2);
   simple_mtx_unlock(&dev.bo_map_lock);
   assert(p_atomic_read(&live_counter.value) == 0);
   assert(p_atomic_read(&cached_counter.value) == 0);

   /* A second device on the same node shares the counters. Tearing it
    * down must leave the first device's live allocation accounted for.
    */
   struct agx_device other;
   init_mock_device(&other);
   other.live_bo_size_counter = &live_counter;
   other.bo_cache.size_counter = &cached_counter;
   struct agx_bo *a = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "first");
   struct agx_bo *b = agx_bo_create(&other, sz, AIL_PAGESIZE, 0, "second");
   assert(a && b);
   assert(p_atomic_read(&live_counter.value) == 2 * sz);
   agx_bo_unreference(&other, b);
   finish_mock_device(&other);
   assert(p_atomic_read(&live_counter.value) == sz);
   assert(p_atomic_read(&cached_counter.value) == 0);
   agx_bo_unreference(&dev, a);
   finish_mock_device(&dev);
   assert(p_atomic_read(&live_counter.value) == 0);
   assert(p_atomic_read(&cached_counter.value) == 0);
}

static void
test_aurora_v2_bo_free_unbind_single(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   struct agx_aurora_v2_state v2 = {0};
   dev.aurora_v2 = &v2;
   dev.chip = AGX_CHIP_G17P;
   mock.alloc_va = true;
   util_vma_heap_init(&dev.g17p_vdm_alias_heap, UINT64_C(0x40000000),
                      UINT64_C(0x10000000));

   const uint64_t main_init = dev.main_heap.free_size;
   const uint64_t alias_init = dev.g17p_vdm_alias_heap.free_size;

   /* 1. Plain RW BO free on drm/aurora emits one UNBIND for bo->size and
    * recycles the VA cleanly. */
   struct agx_bo *bo =
      agx_bo_create(&dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_NO_CACHE, "plain");
   assert(bo && bo->va);
   const uint64_t va1 = bo->va->addr;
   const size_t sz1 = bo->size;
   mock.bind_batches = mock.bind_calls = 0;
   agx_bo_unreference(&dev, bo);
   assert(mock.bind_batches == 1);
   assert(mock.last_bind_count == 1);
   assert(mock.last_binds[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[0].addr == va1);
   assert(mock.last_binds[0].range == sz1);
   assert(dev.main_heap.free_size == main_init);

   /* 2. Guard-extended VA unbinds full va->size_B in one op without a second
    * guard-unbind call from agx_va_free(). */
   bo = agx_bo_create(&dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_NO_CACHE, "guard");
   assert(bo && bo->va);
   bo->va->guard_bound = true;
   const uint64_t va2 = bo->va->addr;
   const uint64_t va2_sz = bo->va->size_B;
   mock.bind_batches = mock.bind_calls = 0;
   agx_bo_unreference(&dev, bo);
   assert(mock.bind_batches == 1);
   assert(mock.last_bind_count == 1);
   assert(mock.last_binds[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[0].addr == va2);
   assert(mock.last_binds[0].range == va2_sz);
   assert(dev.main_heap.free_size == main_init);

   /* 3. RW and RO ranges with their guards + g17p_vdm_alias all pack into ONE
    * single bo_bind batch and recycle both main_heap and g17p_vdm_alias_heap. */
   bo = agx_bo_create(&dev, 3 * AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_NO_CACHE, "all3");
   assert(bo && bo->va);
   bo->va->guard_bound = true;
   bo->va->ro_guard_bound = true;
   bo->g17p_vdm_alias =
      util_vma_heap_alloc(&dev.g17p_vdm_alias_heap, bo->size, AIL_PAGESIZE);
   assert(bo->g17p_vdm_alias != 0);
   const uint64_t va3 = bo->va->addr;
   const uint64_t va3_sz = bo->va->size_B;
   const uint64_t alias3 = bo->g17p_vdm_alias;
   const size_t sz3 = bo->size;
   mock.bind_batches = mock.bind_calls = 0;
   agx_bo_unreference(&dev, bo);
   assert(mock.bind_batches == 1);
   assert(mock.last_bind_count == 3);
   assert(mock.last_binds[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[0].addr == va3);
   assert(mock.last_binds[0].range == va3_sz);
   assert(mock.last_binds[1].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[1].addr == agx_rw_addr_to_ro(&dev, va3));
   assert(mock.last_binds[1].range == va3_sz);
   assert(mock.last_binds[2].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[2].addr == alias3);
   assert(mock.last_binds[2].range == sz3);
   assert(dev.main_heap.free_size == main_init);
   assert(dev.g17p_vdm_alias_heap.free_size == alias_init);

   util_vma_heap_finish(&dev.g17p_vdm_alias_heap);
   finish_mock_device(&dev);
}

static void
test_aurora_v2_bo_free_unbind_failure_quarantine(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   struct agx_aurora_v2_state v2 = {0};
   dev.aurora_v2 = &v2;
   dev.chip = AGX_CHIP_G17P;
   mock.alloc_va = true;
   mock.ignore_freed_overflow = true;
   util_vma_heap_init(&dev.g17p_vdm_alias_heap, UINT64_C(0x40000000),
                      UINT64_C(0x10000000));

   const uint64_t main_init = dev.main_heap.free_size;
   const uint64_t alias_init = dev.g17p_vdm_alias_heap.free_size;

   /* Single BO with VA + g17p_vdm_alias: unbind failure must quarantine BOTH
    * GPU VAs while freeing the host struct agx_va. */
   struct agx_bo *bo =
      agx_bo_create(&dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_NO_CACHE, "q1");
   assert(bo && bo->va);
   bo->g17p_vdm_alias =
      util_vma_heap_alloc(&dev.g17p_vdm_alias_heap, bo->size, AIL_PAGESIZE);
   assert(bo->g17p_vdm_alias != 0);
   const uint64_t va_sz = bo->va->size_B;
   const size_t bo_sz = bo->size;

   mock.bind_fail = true;
   agx_bo_unreference(&dev, bo);
   assert(dev.main_heap.free_size == main_init - va_sz);
   assert(dev.g17p_vdm_alias_heap.free_size == alias_init - bo_sz);

   /* Verify no host struct agx_va leak across 2048 failed unbinds. */
   const unsigned iters = 2048;
   const uint64_t free_before = dev.main_heap.free_size;
   const struct mallinfo2 mi_before = mallinfo2();
   for (unsigned i = 0; i < iters; ++i) {
      mock.next_handle = 0; /* reuse sparse-array slot so bo_map does not grow */
      struct agx_bo *b =
         agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_NO_CACHE, "ql");
      assert(b && b->va);
      agx_bo_unreference(&dev, b);
   }
   const struct mallinfo2 mi_after = mallinfo2();
   mock.bind_fail = false;

   assert(dev.main_heap.free_size ==
          free_before - (uint64_t)iters * (AIL_PAGESIZE + dev.guard_size));
   const size_t leaked = mi_after.uordblks > mi_before.uordblks
                            ? mi_after.uordblks - mi_before.uordblks
                            : 0;
   if (leaked >= 4096) {
      fprintf(stderr,
              "FAIL: aurora_v2 failed unbind leaked %zu host bytes over %u iters\n",
              leaked, iters);
      util_vma_heap_finish(&dev.g17p_vdm_alias_heap);
      finish_mock_device(&dev);
      exit(1);
   }

   util_vma_heap_finish(&dev.g17p_vdm_alias_heap);
   finish_mock_device(&dev);
}

static void
test_aurora_v2_bo_cache_hot_path_zero_unbinds(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   struct agx_aurora_v2_state v2 = {0};
   dev.aurora_v2 = &v2;
   mock.alloc_va = true;

   const uint64_t main_init = dev.main_heap.free_size;
   struct agx_bo *bo = agx_bo_create(&dev, 4 * AIL_PAGESIZE, AIL_PAGESIZE, 0, "hot");
   assert(bo && bo->va);
   const uint32_t handle = bo->handle;
   const uint64_t va = bo->va->addr;

   mock.bind_batches = mock.bind_calls = 0;
   for (unsigned i = 0; i < 16; ++i) {
      agx_bo_unreference(&dev, bo);
      assert(mock.bind_batches == 0 && mock.bind_calls == 0);
      bo = agx_bo_create(&dev, 4 * AIL_PAGESIZE, AIL_PAGESIZE, 0, "hot-reuse");
      assert(bo && bo->handle == handle && bo->va && bo->va->addr == va);
      assert(mock.bind_batches == 0 && mock.bind_calls == 0);
   }

   agx_bo_unreference(&dev, bo);
   assert(mock.bind_batches == 0 && mock.bind_calls == 0);

   agx_bo_cache_evict_all(&dev);
   assert(mock.bind_batches == 1 && mock.bind_calls == 1);
   assert(mock.last_binds[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[0].addr == va);
   assert(dev.main_heap.free_size == main_init);

   finish_mock_device(&dev);
}

static void
test_cache_eviction_handle_reuse(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   struct agx_aurora_v2_state v2 = {0};
   dev.aurora_v2 = &v2;
   mock.alloc_va = true;

   /* Evict an older cached BO while the cache is full and verify immediate
    * kernel handle reuse on the evicted handle works with both cache and map
    * locks dropped. */
   struct agx_bo *a = agx_bo_create(&dev, 128 * MIB, 0, 0, "a");
   struct agx_bo *b = agx_bo_create(&dev, 128 * MIB, 0, 0, "b");
   struct agx_bo *c = agx_bo_create(&dev, AIL_PAGESIZE, 0, 0, "c");
   assert(a && b && c && agx_bo_map(a));
   const uint32_t handle = a->handle;
   agx_bo_unreference(&dev, a);
   agx_bo_unreference(&dev, b);

   mock.check_cache_detach = true;
   mock.reuse_handle = handle;
   agx_bo_unreference(&dev, c);
   assert(mock.munmap_calls == 1 && mock.total_freed == 1);
   assert(mock.replacement == a && a->handle == handle);
   assert(a->size == AIL_PAGESIZE && a->refcnt == 1 && a->va);

   agx_bo_cache_evict_all(&dev);
   assert(mock.bind_batches == 2 && mock.bind_calls == 3);
   assert(a->handle == handle && a->refcnt == 1);
   mock.check_cache_detach = false;
   mock.expect_bo_map_locked = true;
   agx_bo_unreference(&dev, a);
   finish_mock_device(&dev);
}

static void
test_shareable_bo_not_cached(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.expect_bo_map_locked = true;

   const size_t sz = 4 * MIB;
   struct agx_bo *sh =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_SHAREABLE, "shareable");
   assert(sh != NULL);
   const uint32_t h_sh = sh->handle;

   /* Unreferencing an unexported AGX_BO_SHAREABLE BO must free it immediately
    * under bo_map_lock rather than caching an unpurgeable BO. */
   agx_bo_unreference(&dev, sh);
   assert(dev.bo_cache.size == 0);
   assert(mock.total_freed == 1);
   assert(mock.freed_count == 1 && mock.freed_handles[0] == h_sh);
   assert(mock.dontneed_calls == 0);
   assert(!agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, AGX_BO_SHAREABLE));

   /* A subsequent AGX_BO_SHAREABLE allocation must miss the cache and call
    * bo_alloc directly. */
   const unsigned allocs_before = mock.alloc_calls;
   struct agx_bo *sh2 = agx_bo_create(&dev, sz, AIL_PAGESIZE,
                                      AGX_BO_SHAREABLE | AGX_BO_WRITEBACK,
                                      "shareable-wb");
   assert(sh2 != NULL);
   assert(mock.alloc_calls == allocs_before + 1);
   assert(dev.bo_cache.hits == 0);
   agx_bo_unreference(&dev, sh2);
   assert(dev.bo_cache.size == 0);
   assert(mock.total_freed == 2);

   /* Private BOs of the same size remain cache-eligible. */
   struct agx_bo *priv = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "private");
   assert(priv != NULL);
   const uint32_t h_priv = priv->handle;
   agx_bo_unreference(&dev, priv);
   assert(dev.bo_cache.size == sz);
   assert(agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, 0));
   struct agx_bo *reused = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "reused");
   assert(reused && reused->handle == h_priv);
   agx_bo_unreference(&dev, reused);

   finish_mock_device(&dev);
}

static void
test_aurora_v2_bo_free_list_batching_and_fallback(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   struct agx_aurora_v2_state v2 = {0};
   dev.aurora_v2 = &v2;
   dev.chip = AGX_CHIP_G17P;
   mock.alloc_va = true;
   mock.check_cache_detach = true;
   mock.ignore_freed_overflow = true;
   util_vma_heap_init(&dev.g17p_vdm_alias_heap, UINT64_C(0x40000000),
                      UINT64_C(0x10000000));

   const uint64_t main_init = dev.main_heap.free_size;
   const uint64_t alias_init = dev.g17p_vdm_alias_heap.free_size;

   /* 1. Multi-BO eviction packs all 10 BOs (plain, guard, RO, alias) into ONE
    * single bo_bind batch and recycles every VA and alias. */
   struct agx_bo *bos[10];
   uint32_t expected_ops = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i) {
      bos[i] = agx_bo_create(&dev, (i + 1) * AIL_PAGESIZE, AIL_PAGESIZE, 0, "b");
      assert(bos[i] && bos[i]->va);
      expected_ops++;
      if (i % 2 == 0)
         bos[i]->va->guard_bound = true;
      if (i % 3 == 0) {
         bos[i]->va->ro_guard_bound = true;
         expected_ops++;
      }
      if (i % 4 == 0) {
         bos[i]->g17p_vdm_alias =
            util_vma_heap_alloc(&dev.g17p_vdm_alias_heap, bos[i]->size, AIL_PAGESIZE);
         assert(bos[i]->g17p_vdm_alias != 0);
         expected_ops++;
      }
   }
   mock.bind_batches = mock.bind_calls = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      agx_bo_unreference(&dev, bos[i]);
   assert(mock.bind_batches == 0);

   agx_bo_cache_evict_all(&dev);
   assert(mock.bind_batches == 1);
   assert(mock.bind_calls == expected_ops);
   assert(mock.last_bind_count == expected_ops);
   for (uint32_t i = 0; i < expected_ops; ++i)
      assert(mock.last_binds[i].flags == DRM_ASAHI_BIND_UNBIND);
   assert(dev.main_heap.free_size == main_init);
   assert(dev.g17p_vdm_alias_heap.free_size == alias_init);

   /* 2. Transient / single-BO batch failure (VM healthy): falls back to per-BO
    * agx_bo_free(), recycling healthy BOs and quarantining only the bad one. */
   struct agx_bo *fb[4];
   uint64_t bad_va = 0, bad_va_sz = 0;
   size_t bad_alias_sz = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(fb); ++i) {
      fb[i] = agx_bo_create(&dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE, 0, "fb");
      assert(fb[i] && fb[i]->va);
      fb[i]->g17p_vdm_alias =
         util_vma_heap_alloc(&dev.g17p_vdm_alias_heap, fb[i]->size, AIL_PAGESIZE);
      assert(fb[i]->g17p_vdm_alias != 0);
      if (i == 2) {
         bad_va = fb[i]->va->addr;
         bad_va_sz = fb[i]->va->size_B;
         bad_alias_sz = fb[i]->size;
      }
   }
   for (unsigned i = 0; i < ARRAY_SIZE(fb); ++i)
      agx_bo_unreference(&dev, fb[i]);

   mock.bind_batches = mock.bind_calls = 0;
   mock.bind_fail_addr = bad_va;
   agx_bo_cache_evict_all(&dev);
   mock.bind_fail_addr = 0;
   /* 1 failed batch + 4 per-BO fallback calls. */
   assert(mock.bind_batches == 5);
   assert(dev.main_heap.free_size == main_init - bad_va_sz);
   assert(dev.g17p_vdm_alias_heap.free_size == alias_init - bad_alias_sz);

   /* 3. Failed VM: after the first batch fails and agx_aurora_v2_vm_failed()
    * reports a sticky error, quarantine all VAs across multiple chunks (>128
    * BOs) with ZERO per-BO fallback ioctls and ZERO subsequent chunk ioctls. */
   struct drm_aurora_vm_status_page status = {
      .status = DRM_AURORA_VM_STATUS_LOST,
   };
   dev.vm_id = 7;
   v2.vm_status = &status;
   v2.vm_status_vm_id = 7;

   const unsigned many = 135;
   const uint64_t free_before_many = dev.main_heap.free_size;
   struct agx_bo *many_bos[135];
   for (unsigned i = 0; i < many; ++i) {
      many_bos[i] = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "vmfail");
      assert(many_bos[i] && many_bos[i]->va);
   }
   for (unsigned i = 0; i < many; ++i)
      agx_bo_unreference(&dev, many_bos[i]);

   mock.bind_batches = mock.bind_calls = mock.total_freed = 0;
   mock.bind_fail = true;
   agx_bo_cache_evict_all(&dev);
   mock.bind_fail = false;

   assert(mock.bind_batches == 1);
   assert(mock.total_freed == many);
   assert(dev.main_heap.free_size ==
          free_before_many - (uint64_t)many * (AIL_PAGESIZE + dev.guard_size));

   v2.vm_status = NULL;
   util_vma_heap_finish(&dev.g17p_vdm_alias_heap);
   finish_mock_device(&dev);
}

static void
test_stock_asahi_bo_free_no_bo_range_unbind(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   assert(!dev.is_virtio && !dev.aurora_v2);
   dev.chip = AGX_CHIP_G17P;
   mock.alloc_va = true;
   util_vma_heap_init(&dev.g17p_vdm_alias_heap, UINT64_C(0x40000000),
                      UINT64_C(0x10000000));

   const uint64_t main_init = dev.main_heap.free_size;
   const uint64_t alias_init = dev.g17p_vdm_alias_heap.free_size;

   /* Plain BOs on stock drm/asahi do NOT emit BO-range unbinds on single free
    * or cache eviction (GEM_CLOSE handles BO unbind). */
   struct agx_bo *b1 =
      agx_bo_create(&dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_NO_CACHE, "s1");
   assert(b1 && b1->va);
   mock.bind_batches = mock.bind_calls = 0;
   agx_bo_unreference(&dev, b1);
   assert(mock.bind_batches == 0 && mock.bind_calls == 0);
   assert(dev.main_heap.free_size == main_init);

   struct agx_bo *b2 = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "s2");
   struct agx_bo *b3 = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "s3");
   assert(b2 && b3);
   agx_bo_unreference(&dev, b2);
   agx_bo_unreference(&dev, b3);
   mock.bind_batches = mock.bind_calls = 0;
   agx_bo_cache_evict_all(&dev);
   assert(mock.bind_batches == 0 && mock.bind_calls == 0);
   assert(dev.main_heap.free_size == main_init);

   /* Stock drm/asahi BO with g17p_vdm_alias still unbinds ONLY the alias. */
   struct agx_bo *b4 =
      agx_bo_create(&dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_NO_CACHE, "s4");
   assert(b4 && b4->va);
   b4->g17p_vdm_alias =
      util_vma_heap_alloc(&dev.g17p_vdm_alias_heap, b4->size, AIL_PAGESIZE);
   assert(b4->g17p_vdm_alias != 0);
   const uint64_t alias4 = b4->g17p_vdm_alias;
   const size_t sz4 = b4->size;
   mock.bind_batches = mock.bind_calls = 0;
   agx_bo_unreference(&dev, b4);
   assert(mock.bind_batches == 1 && mock.bind_calls == 1);
   assert(mock.last_binds[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_binds[0].addr == alias4);
   assert(mock.last_binds[0].range == sz4);
   assert(dev.main_heap.free_size == main_init);
   assert(dev.g17p_vdm_alias_heap.free_size == alias_init);

   util_vma_heap_finish(&dev.g17p_vdm_alias_heap);
   finish_mock_device(&dev);
}

static void
test_aurora_v2_gpu_cached_alias_binds_and_publish(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   struct agx_aurora_v2_state v2 = {0};
   dev.aurora_v2 = &v2;
   dev.chip = AGX_CHIP_G17P;
   mock.alloc_va = true;
   agx_g17p_vdm_alias_heap_init(&dev.g17p_vdm_alias_heap);

   /* Publishing a GPU-cached BO under trace debug must never CPU-map it. */
   dev.debug = AGX_DBG_TRACE;
   struct agx_bo *cached = agx_bo_create(
      &dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE,
      AGX_BO_GPU_CACHED | AGX_BO_NO_CACHE, "gpu-cached");
   assert(cached && cached->va);
   assert(mock.mmap_calls == 0);
   assert(cached->_map == NULL);
   dev.debug = 0;

   /* Compact G17P VDM alias must propagate AGX_BIND_CACHED for GPU-cached BOs. */
   mock.bind_batches = mock.bind_calls = 0;
   const uint64_t cached_alias = agx_bo_get_g17p_vdm_alias(&dev, cached);
   assert(cached_alias != 0);
   assert(mock.bind_calls == 1);
   assert(mock.last_binds[0].flags ==
          (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE | AGX_BIND_CACHED));

   agx_bo_unreference(&dev, cached);

   /* Uncached private BOs must not set AGX_BIND_CACHED on the VDM alias. */
   struct agx_bo *uncached = agx_bo_create(
      &dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_NO_CACHE, "uncached");
   assert(uncached && uncached->va);
   mock.bind_batches = mock.bind_calls = 0;
   assert(agx_bo_get_g17p_vdm_alias(&dev, uncached) != 0);
   assert(mock.bind_calls == 1);
   assert(mock.last_binds[0].flags ==
          (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE));
   agx_bo_unreference(&dev, uncached);

   /* drm/asahi emits AGX_BIND_CACHED only where the kernel takes it. */
   dev.aurora_v2 = NULL;
   struct agx_bo *legacy = agx_bo_create(
      &dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE,
      AGX_BO_GPU_CACHED | AGX_BO_NO_CACHE, "legacy");
   assert(legacy && legacy->va);
   mock.bind_batches = mock.bind_calls = 0;
   assert(agx_bo_get_g17p_vdm_alias(&dev, legacy) != 0);
   assert(mock.bind_calls == 1);
   assert(mock.last_binds[0].flags ==
          (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE));
   agx_bo_unreference(&dev, legacy);

   dev.asahi_cached_binds = true;
   struct agx_bo *native = agx_bo_create(
      &dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE,
      AGX_BO_GPU_CACHED | AGX_BO_NO_CACHE, "native");
   assert(native && native->va);
   assert(agx_bo_get_g17p_vdm_alias(&dev, native) != 0);
   assert(mock.last_binds[0].flags ==
          (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE | AGX_BIND_CACHED));
   agx_bo_unreference(&dev, native);

   util_vma_heap_finish(&dev.g17p_vdm_alias_heap);
   finish_mock_device(&dev);
}

/* drm/asahi's ioctls, for the tests that run its backend. */
extern const agx_device_ops_t agx_device_drm_ops;
static struct {
   bool active, takes_cached;
   int refusal;
   unsigned creates, maps, unmaps;
   struct drm_asahi_gem_bind_op last_map;
} kernel;

int __real_drmIoctl(int fd, unsigned long request, void *arg);
int __wrap_drmIoctl(int fd, unsigned long request, void *arg);
int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   if (!kernel.active)
      return __real_drmIoctl(fd, request, arg);

   if (request == DRM_IOCTL_ASAHI_GEM_CREATE) {
      struct drm_asahi_gem_create *create = arg;
      kernel.creates++;
      create->handle = ++mock.next_handle;
      return 0;
   }

   assert(request == DRM_IOCTL_ASAHI_VM_BIND);
   const struct drm_asahi_vm_bind *bind = arg;
   const struct drm_asahi_gem_bind_op *ops = (void *)(uintptr_t)bind->userptr;
   assert(bind->stride == sizeof(*ops));
   for (unsigned i = 0; i < bind->num_binds; i++) {
      if (ops[i].flags & DRM_ASAHI_BIND_UNBIND) {
         kernel.unmaps++;
         continue;
      }
      if ((ops[i].flags & AGX_BIND_CACHED) && !kernel.takes_cached) {
         errno = kernel.refusal;
         return -1;
      }
      kernel.maps++;
      kernel.last_map = ops[i];
   }
   return 0;
}

static void
init_asahi_device(struct agx_device *dev)
{
   init_mock_device(dev);
   dev->ops.bo_alloc = agx_device_drm_ops.bo_alloc;
   dev->ops.bo_bind = agx_device_drm_ops.bo_bind;
   memset(&kernel, 0, sizeof(kernel));
   kernel.active = true;
}

static void
test_asahi_cached_bind_probe(void)
{
   static const int refusals[] = {0, EOPNOTSUPP, EINVAL, EIO};
   for (unsigned i = 0; i < ARRAY_SIZE(refusals); i++) {
      struct agx_device dev;
      init_asahi_device(&dev);
      kernel.refusal = refusals[i];
      kernel.takes_cached = !refusals[i];
      struct agx_bo zero = {.uapi_handle = 77};
      dev.zero_bo = &zero;
      const uint64_t free_va = dev.main_heap.free_size;

      assert(agx_drm_probe_cached_binds(&dev) == kernel.takes_cached);
      assert(kernel.creates == 0);
      assert(kernel.maps == (kernel.takes_cached ? 1 : 0));
      if (kernel.takes_cached) {
         /* Never writable: the page stays mapped elsewhere. */
         assert(kernel.last_map.flags ==
                (DRM_ASAHI_BIND_READ | AGX_BIND_CACHED));
         assert(kernel.last_map.handle == 77);
         assert(kernel.unmaps >= 1);
      }
      assert(dev.main_heap.free_size == free_va);

      kernel.active = false;
      dev.zero_bo = NULL;
      finish_mock_device(&dev);
   }
}

/* What drm/asahi maps GPU-cached: private memory that asks for it, where the
 * kernel can. Everything the CPU or another device may write stays uncached. */
static void
test_asahi_cached_binds(void)
{
   const unsigned code = AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_SHADER_HEAP;
   const struct {
      unsigned flags;
      bool cached;
   } cases[] = {
      {AGX_BO_GPU_CACHED, true},
      {AGX_BO_GPU_CACHED | AGX_BO_READONLY, true},
      {0, false},
      {AGX_BO_WRITEBACK, false},
      {AGX_BO_GPU_CACHED | AGX_BO_SHAREABLE, false},
      {AGX_BO_GPU_CACHED | AGX_BO_SHARED, false},
      {AGX_BO_GPU_CACHED | AGX_BO_HOST_PTR, false},
      {code, false},
   };

   for (unsigned takes = 0; takes < 2; takes++) {
      struct agx_device dev;
      init_asahi_device(&dev);
      util_vma_heap_init(&dev.usc_heap, UINT64_C(0x1100000000),
                         UINT64_C(1) << 32);
      kernel.takes_cached = dev.asahi_cached_binds = takes;

      for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
         const unsigned maps = kernel.maps;
         struct agx_bo *bo =
            dev.ops.bo_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                             cases[i].flags, NULL);
         assert(bo && kernel.maps == maps + 1);
         const uint32_t rw = DRM_ASAHI_BIND_READ |
            (cases[i].flags & AGX_BO_READONLY ? 0 : DRM_ASAHI_BIND_WRITE);
         assert(kernel.last_map.flags ==
                (rw | (takes && cases[i].cached ? AGX_BIND_CACHED : 0)));
         agx_bo_free(&dev, bo);
      }

      kernel.active = false;
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
   }
}

struct mock_aurora_madvise_ctx {
   unsigned ioctl_calls;
   uint32_t last_handle;
   uint32_t last_madv;
   uint32_t reply_retained;
   int fail_errno;
};

static int
mock_aurora_madvise_ioctl(int fd, unsigned long req, void *arg, void *user)
{
   (void)fd;
   struct mock_aurora_madvise_ctx *ctx = user;
   assert(req == DRM_IOCTL_AURORA_GEM_MADVISE);
   struct drm_aurora_gem_madvise *args = arg;
   assert(args->pad == 0);
   ctx->ioctl_calls++;
   ctx->last_handle = args->handle;
   ctx->last_madv = args->madv;
   if (ctx->fail_errno) {
      errno = ctx->fail_errno;
      return -1;
   }
   args->retained = ctx->reply_retained;
   return 0;
}

static void
test_aurora_v2_bo_madvise(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   assert(agx_aurora_v2_ops.bo_madvise != NULL);
   dev.ops.bo_madvise = agx_aurora_v2_ops.bo_madvise;

   struct mock_aurora_madvise_ctx ctx = { .reply_retained = 1 };
   struct agx_aurora_v2_state v2 = {
      .ioctl_fn = mock_aurora_madvise_ioctl,
      .ioctl_user = &ctx,
   };
   dev.aurora_v2 = &v2;

   /* 1. Older kernels without DRM_AURORA_FEAT_GEM_MADVISE return -ENOTTY
    * immediately with zero ioctl round-trips and permanently disable cache
    * madvise for the device. */
   bool retained = true;
   assert(dev.ops.bo_madvise(&dev, 42, true, &retained) == -ENOTTY);
   assert(ctx.ioctl_calls == 0);

   const size_t sz = 64 * 1024;
   struct agx_bo *old_bo = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "old");
   struct agx_bo *poke = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "poke");
   assert(old_bo && poke);
   agx_bo_unreference(&dev, old_bo);
   simple_mtx_lock(&dev.bo_cache.lock);
   old_bo->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);
   agx_bo_unreference(&dev, poke);
   assert(dev.bo_cache.madvise == -1);
   assert(!old_bo->purgeable);
   assert(ctx.ioctl_calls == 0);
   agx_bo_cache_evict_all(&dev);

   /* 2. With DRM_AURORA_FEAT_GEM_MADVISE advertised, aged private BOs are
    * advised DONTNEED, retained BOs are reclaimed with WILLNEED, and purged
    * BOs (retained == 0) are discarded and replaced. */
   dev.bo_cache.madvise = 0;
   v2.info.feat_compat = DRM_AURORA_FEAT_GEM_MADVISE;

   struct agx_bo *b1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "b1");
   struct agx_bo *sh =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_SHAREABLE, "sh");
   struct agx_bo *p1 = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "p1");
   assert(b1 && sh && p1);
   const uint32_t h1 = b1->handle;
   const uint32_t hsh = sh->handle;

   mock.freed_count = 0;
   agx_bo_unreference(&dev, b1);
   agx_bo_unreference(&dev, sh);
   /* Shareable BOs bypass bo_cache and are freed immediately rather than
    * sitting unpurgeable in the cache. */
   assert(mock.freed_count == 1 && mock.freed_handles[0] == hsh);
   assert(dev.bo_cache.size == sz);
   assert(!agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, AGX_BO_SHAREABLE));
   simple_mtx_lock(&dev.bo_cache.lock);
   b1->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);
   agx_bo_unreference(&dev, p1);

   assert(ctx.ioctl_calls == 1);
   assert(ctx.last_handle == h1);
   assert(ctx.last_madv == DRM_AURORA_GEM_MADV_DONTNEED);
   assert(b1->purgeable);
   assert(dev.bo_cache.madvise == 1);

   /* WILLNEED with retained == 1 reuses the cached BO. */
   ctx.reply_retained = 1;
   struct agx_bo *reused = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "reused");
   assert(reused && reused->handle == h1);
   assert(!reused->purgeable);
   assert(ctx.ioctl_calls == 2);
   assert(ctx.last_handle == h1);
   assert(ctx.last_madv == DRM_AURORA_GEM_MADV_WILLNEED);

   /* WILLNEED with retained == 0 discards the purged BO and allocates fresh. */
   agx_bo_unreference(&dev, reused);
   simple_mtx_lock(&dev.bo_cache.lock);
   reused->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);
   struct agx_bo *p2 = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "p2");
   agx_bo_unreference(&dev, p2);
   assert(reused->purgeable);
   assert(ctx.ioctl_calls == 3);
   assert(ctx.last_madv == DRM_AURORA_GEM_MADV_DONTNEED);

   mock.freed_count = 0;
   ctx.reply_retained = 0;
   struct agx_bo *fresh = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "fresh");
   assert(fresh && fresh->handle != h1);
   assert(ctx.ioctl_calls == 4);
   assert(ctx.last_handle == h1);
   assert(ctx.last_madv == DRM_AURORA_GEM_MADV_WILLNEED);
   assert(mock.freed_count == 1 && mock.freed_handles[0] == h1);

   /* 3. Kernel ioctl errors propagate as -errno and WILLNEED errors discard. */
   ctx.fail_errno = EIO;
   assert(dev.ops.bo_madvise(&dev, fresh->handle, false, &retained) == -EIO);
   ctx.fail_errno = 0;

   agx_bo_unreference(&dev, fresh);
   dev.aurora_v2 = NULL;
   assert(dev.ops.bo_madvise(&dev, 1, true, &retained) == -ENOTTY);
   finish_mock_device(&dev);
}

static void
test_ram_scaled_unpurgeable_cap_and_oversize_policy(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   /* Unpurgeable (bo_madvise == NULL) on 8 GiB: 64 MiB cap, 32 MiB single BO. */
   dev.ops.bo_madvise = NULL;
   dev.total_ram_B = 8ull * 1024 * MIB;
   struct agx_bo *b36 = agx_bo_create(&dev, 36 * MIB, 64 * 1024, 0, "36m");
   agx_bo_unreference(&dev, b36);
   assert(dev.bo_cache.size == 0); /* 36 MiB > 64/2 = 32 MiB */

   struct agx_bo *b16[5];
   for (unsigned i = 0; i < 5; ++i)
      b16[i] = agx_bo_create(&dev, 16 * MIB, 64 * 1024, 0, "16m");
   for (unsigned i = 0; i < 4; ++i)
      agx_bo_unreference(&dev, b16[i]);
   assert(dev.bo_cache.size == 64 * MIB);
   agx_bo_unreference(&dev, b16[4]);
   assert(dev.bo_cache.size == 64 * MIB); /* LRU evicted oldest 16 MiB */
   agx_bo_cache_evict_all(&dev);

   /* Unpurgeable on 16 GiB: 128 MiB cap, 64 MiB single BO. */
   dev.total_ram_B = 16ull * 1024 * MIB;
   struct agx_bo *b65 =
      agx_bo_create(&dev, 64 * MIB + 512 * 1024, 64 * 1024, 0, "64.5m");
   agx_bo_unreference(&dev, b65);
   assert(dev.bo_cache.size == 0); /* 64.5 MiB > 128/2 = 64 MiB */
   struct agx_bo *b32[5];
   for (unsigned i = 0; i < 5; ++i)
      b32[i] = agx_bo_create(&dev, 32 * MIB, 64 * 1024, 0, "32m");
   for (unsigned i = 0; i < 5; ++i)
      agx_bo_unreference(&dev, b32[i]);
   assert(dev.bo_cache.size == 128 * MIB);
   agx_bo_cache_evict_all(&dev);

   /* Purgeable (bo_madvise != NULL) on 8 GiB keeps 256 MiB / 128 MiB cap,
    * which caches 4K compressed RGBA8 targets (64 MiB + 512 KiB = 64.5 MiB)
    * while still rejecting > 128 MiB allocations. */
   dev.ops.bo_madvise = mock_bo_madvise;
   dev.total_ram_B = 8ull * 1024 * MIB;
   const size_t rt_4k_compressed = 64 * MIB + 512 * 1024;
   struct agx_bo *b4k =
      agx_bo_create(&dev, rt_4k_compressed, 64 * 1024, 0, "64.5m-madv");
   const uint32_t h4k = b4k->handle;
   agx_bo_unreference(&dev, b4k);
   assert(dev.bo_cache.size == rt_4k_compressed);
   assert(agx_bo_cache_has(&dev, rt_4k_compressed, 64 * 1024, 0));
   struct agx_bo *b4k_hit =
      agx_bo_create(&dev, rt_4k_compressed, 64 * 1024, 0, "64.5m-hit");
   assert(b4k_hit->handle == h4k);
   agx_bo_unreference(&dev, b4k_hit);
   agx_bo_cache_evict_all(&dev);

   struct agx_bo *b128 =
      agx_bo_create(&dev, 128 * MIB, 64 * 1024, 0, "128m-madv");
   agx_bo_unreference(&dev, b128);
   assert(dev.bo_cache.size == 128 * MIB);
   agx_bo_cache_evict_all(&dev);

   struct agx_bo *b_over =
      agx_bo_create(&dev, 128 * MIB + AIL_PAGESIZE, 64 * 1024, 0, "over-madv");
   agx_bo_unreference(&dev, b_over);
   assert(dev.bo_cache.size == 0);
   assert(!agx_bo_cache_has(&dev, 128 * MIB + AIL_PAGESIZE, 64 * 1024, 0));

   /* Exact 1.25x boundary at 1 MiB: 1.25 MiB fits 1 MiB, 1.25 MiB + 16 KiB misses. */
   struct agx_bo *exact =
      agx_bo_create(&dev, 1280 * 1024, 64 * 1024, 0, "1.25m");
   agx_bo_unreference(&dev, exact);
   assert(agx_bo_cache_has(&dev, 1024 * 1024, 64 * 1024, 0));
   agx_bo_cache_evict_all(&dev);

   struct agx_bo *over =
      agx_bo_create(&dev, 1280 * 1024 + AIL_PAGESIZE, 64 * 1024, 0, "over");
   agx_bo_unreference(&dev, over);
   assert(!agx_bo_cache_has(&dev, 1024 * 1024, 64 * 1024, 0));
   agx_bo_cache_evict_all(&dev);

   finish_mock_device(&dev);
}

static bool
bytes_all_eq(const uint8_t *buf, size_t len, uint8_t expected)
{
   for (size_t i = 0; i < len; ++i) {
      if (buf[i] != expected)
         return false;
   }
   return true;
}

static struct agx_bo *
mock_bo_alloc_at(struct agx_device *dev, size_t size, size_t align,
                 enum agx_bo_flags flags, struct agx_va *va)
{
   mock.alloc_calls++;
   const uint32_t handle = ++mock.next_handle;

   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->va = va;
   return bo;
}

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

static void
test_zero_on_reuse_cache_interop(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.real_maps = true;

   const size_t sz = 64 * 1024;

   /* 1. Ordinary unzeroed BO -> cached -> reallocated with AGX_BO_ZERO_ON_REUSE
    *    hits the same cached BO, zeroes stale bytes, and keeps bo->flags free
    *    of AGX_BO_ZERO_ON_REUSE. */
   struct agx_bo *bo1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "ord");
   CHECK(bo1 != NULL);
   CHECK((bo1->flags & AGX_BO_ZERO_ON_REUSE) == 0);
   const uint32_t h1 = bo1->handle;
   uint8_t *map1 = agx_bo_map(bo1);
   CHECK(map1 != NULL);
   memset(map1, 0xa5, sz);
   agx_bo_unreference(&dev, bo1);

   CHECK(agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, 0));
   CHECK(agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, AGX_BO_ZERO_ON_REUSE));
   CHECK(agx_bo_cache_has(&dev, sz, AIL_PAGESIZE,
                          AGX_BO_ZERO_ON_REUSE | AGX_BO_UNCOUNTED));

   const unsigned allocs_before = mock.alloc_calls;
   struct agx_bo *bo2 =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_ZERO_ON_REUSE, "zeroed");
   CHECK(bo2 != NULL);
   CHECK(bo2->handle == h1);
   CHECK(mock.alloc_calls == allocs_before);
   CHECK((bo2->flags & AGX_BO_ZERO_ON_REUSE) == 0);
   uint8_t *map2 = agx_bo_map(bo2);
   CHECK(map2 != NULL);
   CHECK(bytes_all_eq(map2, sz, 0x00));

   /* 2. Reverse direction: AGX_BO_ZERO_ON_REUSE BO -> cached -> reallocated
    *    without AGX_BO_ZERO_ON_REUSE hits the same BO and preserves bytes
    *    (no redundant zeroing). */
   memset(map2, 0x5a, sz);
   agx_bo_unreference(&dev, bo2);

   CHECK(agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, 0));
   CHECK(agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, AGX_BO_ZERO_ON_REUSE));

   struct agx_bo *bo3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "ord-reuse");
   CHECK(bo3 != NULL);
   CHECK(bo3->handle == h1);
   CHECK(mock.alloc_calls == allocs_before);
   CHECK((bo3->flags & AGX_BO_ZERO_ON_REUSE) == 0);
   const uint8_t *map3 = agx_bo_map(bo3);
   CHECK(map3 != NULL);
   CHECK(bytes_all_eq(map3, sz, 0x5a));
   agx_bo_unreference(&dev, bo3);
   agx_bo_cache_evict_all(&dev);

   /* Fresh AGX_BO_ZERO_ON_REUSE allocation (cache miss) skips CPU mmap/zeroing
    * and still strips AGX_BO_ZERO_ON_REUSE so ordinary callers can reuse it. */
   const unsigned mmaps_before_fresh = mock.mmap_calls;
   struct agx_bo *fresh_z = agx_bo_create(&dev, sz, AIL_PAGESIZE,
                                          AGX_BO_ZERO_ON_REUSE, "fresh-z");
   CHECK(fresh_z != NULL);
   CHECK((fresh_z->flags & AGX_BO_ZERO_ON_REUSE) == 0);
   CHECK(mock.mmap_calls == mmaps_before_fresh);
   const uint32_t fresh_z_h = fresh_z->handle;
   uint8_t *fresh_z_map = agx_bo_map(fresh_z);
   CHECK(fresh_z_map != NULL);
   memset(fresh_z_map, 0x3c, sz);
   agx_bo_unreference(&dev, fresh_z);

   struct agx_bo *ord_from_z =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "ord-from-z");
   CHECK(ord_from_z != NULL);
   CHECK(ord_from_z->handle == fresh_z_h);
   CHECK(bytes_all_eq(agx_bo_map(ord_from_z), sz, 0x3c));
   agx_bo_unreference(&dev, ord_from_z);
   agx_bo_cache_evict_all(&dev);

   /* 3. Same bidirectional interoperability with AGX_BO_WRITEBACK while keeping
    *    writeback and write-combine buckets isolated. */
   struct agx_bo *wb1 =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_WRITEBACK, "wb-ord");
   CHECK(wb1 != NULL);
   CHECK(wb1->flags == AGX_BO_WRITEBACK);
   const uint32_t wb_h = wb1->handle;
   uint8_t *wb_map1 = agx_bo_map(wb1);
   CHECK(wb_map1 != NULL);
   memset(wb_map1, 0xa5, sz);
   agx_bo_unreference(&dev, wb1);

   CHECK(!agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, AGX_BO_ZERO_ON_REUSE));
   CHECK(agx_bo_cache_has(&dev, sz, AIL_PAGESIZE,
                          AGX_BO_WRITEBACK | AGX_BO_ZERO_ON_REUSE));

   const unsigned allocs_before_wb = mock.alloc_calls;
   struct agx_bo *wb2 = agx_bo_create(
      &dev, sz, AIL_PAGESIZE, AGX_BO_WRITEBACK | AGX_BO_ZERO_ON_REUSE, "wb-z");
   CHECK(wb2 != NULL);
   CHECK(wb2->handle == wb_h);
   CHECK(mock.alloc_calls == allocs_before_wb);
   CHECK(wb2->flags == AGX_BO_WRITEBACK);
   uint8_t *wb_map2 = agx_bo_map(wb2);
   CHECK(wb_map2 != NULL);
   CHECK(bytes_all_eq(wb_map2, sz, 0x00));

   memset(wb_map2, 0x5a, sz);
   agx_bo_unreference(&dev, wb2);

   struct agx_bo *wb3 =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_WRITEBACK, "wb-ord2");
   CHECK(wb3 != NULL);
   CHECK(wb3->handle == wb_h);
   CHECK(mock.alloc_calls == allocs_before_wb);
   CHECK(wb3->flags == AGX_BO_WRITEBACK);
   CHECK(bytes_all_eq(agx_bo_map(wb3), sz, 0x5a));
   agx_bo_unreference(&dev, wb3);
   agx_bo_cache_evict_all(&dev);

   /* 4. AGX_BO_GPU_CACHED | AGX_BO_ZERO_ON_REUSE bypasses the BO cache (never
    *    CPU-zeroes GPU-cached memory), agx_bo_cache_has() reports false, and
    *    the fresh BO still recycles for ordinary AGX_BO_GPU_CACHED callers. */
   struct agx_bo *gpu1 =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_GPU_CACHED, "gpu1");
   CHECK(gpu1 != NULL);
   CHECK(gpu1->flags == AGX_BO_GPU_CACHED);
   const uint32_t gpu_h1 = gpu1->handle;
   agx_bo_unreference(&dev, gpu1);

   CHECK(agx_bo_cache_has(&dev, sz, AIL_PAGESIZE, AGX_BO_GPU_CACHED));
   CHECK(!agx_bo_cache_has(&dev, sz, AIL_PAGESIZE,
                           AGX_BO_GPU_CACHED | AGX_BO_ZERO_ON_REUSE));
   CHECK(!agx_bo_cache_has(&dev, sz, AIL_PAGESIZE,
                           AGX_BO_GPU_CACHED | AGX_BO_ZERO_ON_REUSE |
                              AGX_BO_UNCOUNTED));

   const unsigned allocs_before_gpu = mock.alloc_calls;
   const unsigned mmaps_before_gpu = mock.mmap_calls;
   struct agx_bo *gpu2 = agx_bo_create(
      &dev, sz, AIL_PAGESIZE, AGX_BO_GPU_CACHED | AGX_BO_ZERO_ON_REUSE, "gpu2");
   CHECK(gpu2 != NULL);
   CHECK(gpu2->handle != gpu_h1);
   CHECK(mock.alloc_calls == allocs_before_gpu + 1);
   CHECK(mock.mmap_calls == mmaps_before_gpu);
   CHECK(gpu2->flags == AGX_BO_GPU_CACHED);
   const uint32_t gpu_h2 = gpu2->handle;
   agx_bo_unreference(&dev, gpu2);

   struct agx_bo *gpu3 =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_GPU_CACHED, "gpu3");
   CHECK(gpu3 != NULL);
   CHECK(gpu3->handle == gpu_h2);
   agx_bo_unreference(&dev, gpu3);
   agx_bo_cache_evict_all(&dev);

   /* 5. agx_bo_create_at() strips AGX_BO_ZERO_ON_REUSE from bo->flags. */
   struct agx_va *va = agx_va_alloc(&dev, sz, AIL_PAGESIZE, 0, 0);
   CHECK(va != NULL);
   dev.ops.bo_alloc = mock_bo_alloc_at;
   struct agx_bo *at_bo = agx_bo_create_at(
      &dev, sz, AGX_BO_ZERO_ON_REUSE | AGX_BO_UNCOUNTED, va, "at");
   dev.ops.bo_alloc = mock_bo_alloc;
   CHECK(at_bo != NULL);
   CHECK((at_bo->flags & (AGX_BO_ZERO_ON_REUSE | AGX_BO_UNCOUNTED)) == 0);
   CHECK((at_bo->flags & AGX_BO_NO_CACHE) != 0);
   agx_bo_unreference(&dev, at_bo);

   finish_mock_device(&dev);
}

static void
test_va_huge_align_promotion_and_fallback(void)
{
   /* 1. Sequential >= 2 MiB allocations interleaved with guard pages and small
    *    allocations stay 2 MiB aligned with zero overlaps, while < 2 MiB
    *    allocations reuse trailing gaps above guard pages. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      const uint64_t initial_free = dev.main_heap.free_size;

      const struct {
         uint64_t size;
         uint64_t align;
         enum agx_va_flags flags;
      } seq[] = {
         { 16 * MIB, AIL_PAGESIZE, 0 },
         { 64 * 1024, AIL_PAGESIZE, 0 },
         { 16 * MIB, 64 * 1024, 0 },
         { AIL_PAGESIZE, AIL_PAGESIZE, 0 },
         { 2 * MIB, AIL_PAGESIZE, 0 },
         { MIB, AIL_PAGESIZE, 0 },
         { 4 * MIB, AIL_PAGESIZE, AGX_VA_LOW },
         { 16 * MIB, 64 * 1024, AGX_VA_LOW },
         { 64 * MIB, AIL_PAGESIZE, 0 },
         { 2 * MIB, AIL_PAGESIZE, AGX_VA_SPARSE_ALIAS },
         { 16 * MIB, 64 * 1024, AGX_VA_SPARSE_ALIAS },
         { AGX_VA_HUGE_ALIGN - AIL_PAGESIZE, AIL_PAGESIZE, 0 },
      };

      struct agx_va *vas[ARRAY_SIZE(seq)] = { 0 };
      for (unsigned i = 0; i < ARRAY_SIZE(seq); ++i) {
         vas[i] = agx_va_alloc(&dev, seq[i].size, seq[i].align, seq[i].flags, 0);
         CHECK(vas[i] != NULL);
         CHECK((vas[i]->addr & (seq[i].align - 1)) == 0);
         CHECK(vas[i]->size_B == seq[i].size + dev.guard_size);
         if (seq[i].size >= AGX_VA_HUGE_ALIGN) {
            CHECK((vas[i]->addr & (AGX_VA_HUGE_ALIGN - 1)) == 0);
            if (seq[i].flags & AGX_VA_SPARSE_ALIAS) {
               const uint64_t ro = agx_rw_addr_to_ro(&dev, vas[i]->addr);
               CHECK((ro & (AGX_VA_HUGE_ALIGN - 1)) == 0);
            }
         }
         for (unsigned j = 0; j < i; ++j) {
            CHECK(vas[i]->addr + vas[i]->size_B <= vas[j]->addr ||
                  vas[j]->addr + vas[j]->size_B <= vas[i]->addr);
         }
      }

      /* Free middle 16 MiB slots and reallocate: reuse stays 2 MiB aligned. */
      agx_va_free(&dev, vas[0], false);
      agx_va_free(&dev, vas[2], false);
      vas[0] = agx_va_alloc(&dev, 16 * MIB, AIL_PAGESIZE, 0, 0);
      vas[2] = agx_va_alloc(&dev, 16 * MIB, 64 * 1024, 0, 0);
      CHECK(vas[0] != NULL && (vas[0]->addr & (AGX_VA_HUGE_ALIGN - 1)) == 0);
      CHECK(vas[2] != NULL && (vas[2]->addr & (AGX_VA_HUGE_ALIGN - 1)) == 0);

      for (unsigned i = 0; i < ARRAY_SIZE(seq); ++i)
         agx_va_free(&dev, vas[i], false);
      CHECK(dev.main_heap.free_size == initial_free);
      finish_mock_device(&dev);
   }

   /* 2. Small allocations pack into the trailing (2 MiB - guard_size) gap left
    *    above a 2 MiB BO, and (2 MiB - guard_size) is NOT promoted despite
    *    total size_B == 2 MiB after adding guard_size. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      util_vma_heap_finish(&dev.main_heap);
      const uint64_t base = UINT64_C(0x2000000000);
      util_vma_heap_init(&dev.main_heap, base, 4 * MIB);
      dev.main_heap_base = base;
      dev.main_heap_size = 4 * MIB;

      struct agx_va *big = agx_va_alloc(&dev, 2 * MIB, AIL_PAGESIZE, 0, 0);
      CHECK(big != NULL && big->addr == base);
      /* Remaining hole is [base + 2 MiB + guard, base + 4 MiB) = 2032 KiB. */
      struct agx_va *tail =
         agx_va_alloc(&dev, 2 * MIB - 2 * dev.guard_size, AIL_PAGESIZE, 0, 0);
      CHECK(tail != NULL);
      CHECK(tail->addr == base + 2 * MIB + dev.guard_size);
      CHECK((tail->addr & (AGX_VA_HUGE_ALIGN - 1)) != 0);
      CHECK(dev.main_heap.free_size == 0);
      agx_va_free(&dev, tail, false);
      agx_va_free(&dev, big, false);
      CHECK(dev.main_heap.free_size == 4 * MIB);

      /* Pin [base, base + 64 KiB) and [base + 2 MiB + 64 KiB, base + 4 MiB) so
       * only an unaligned 2 MiB window remains. Allocating (2 MiB - guard)
       * must succeed without promoting to 2 MiB alignment. */
      struct agx_va *lo =
         agx_va_alloc(&dev, 64 * 1024 - dev.guard_size, AIL_PAGESIZE,
                      AGX_VA_FIXED, base);
      struct agx_va *hi =
         agx_va_alloc(&dev, 2 * MIB - 64 * 1024 - dev.guard_size, AIL_PAGESIZE,
                      AGX_VA_FIXED, base + 2 * MIB + 64 * 1024);
      CHECK(lo != NULL && hi != NULL);
      struct agx_va *just_under =
         agx_va_alloc(&dev, AGX_VA_HUGE_ALIGN - dev.guard_size, AIL_PAGESIZE, 0,
                      0);
      CHECK(just_under != NULL);
      CHECK(just_under->addr == base + 64 * 1024);
      CHECK(dev.main_heap.free_size == 0);
      agx_va_free(&dev, just_under, false);
      agx_va_free(&dev, hi, false);
      agx_va_free(&dev, lo, false);
      CHECK(dev.main_heap.free_size == 4 * MIB);
      finish_mock_device(&dev);
   }

   /* 3. Clean fallback when 2 MiB-aligned VA space is exhausted, extra_heap
    *    huge-align preference, sparse isolation, and hard-align enforcement. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      util_vma_heap_finish(&dev.main_heap);
      const uint64_t main_base = UINT64_C(0x2000000000);
      const uint64_t extra_base = UINT64_C(0x4000000000);
      util_vma_heap_init(&dev.main_heap, main_base, 4 * MIB);
      dev.main_heap_base = main_base;
      dev.main_heap_size = 4 * MIB;
      dev.sparse_ro_offset = UINT64_C(1) << 36;
      util_vma_heap_init(&dev.extra_heap, extra_base, 4 * MIB);
      dev.extra_heap_initialized = true;
      dev.extra_heap_size = 4 * MIB;

      /* Fragment main_heap to leave [main_base + 32 KiB, main_base + 3 MiB + 64 KiB):
       * enough for a 2 MiB + 16 KiB VA at 64 KiB/16 KiB alignment, NOT at 2 MiB. */
      struct agx_va *pin_lo =
         agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED, main_base);
      struct agx_va *pin_hi =
         agx_va_alloc(&dev, MIB - 64 * 1024 - dev.guard_size, AIL_PAGESIZE,
                      AGX_VA_FIXED, main_base + 3 * MIB + 64 * 1024);
      CHECK(pin_lo != NULL && pin_hi != NULL);

      /* (a) Non-sparse prefers 2 MiB-aligned extra_heap over degraded main_heap. */
      struct agx_va *spilled =
         agx_va_alloc(&dev, 2 * MIB, AIL_PAGESIZE, 0, 0);
      CHECK(spilled != NULL);
      CHECK((spilled->flags & AGX_VA_EXTRA) != 0);
      CHECK((spilled->addr & (AGX_VA_HUGE_ALIGN - 1)) == 0);

      /* (b) Sparse-alias stays in main_heap and falls back cleanly to 64 KiB. */
      struct agx_va *sparse_fb =
         agx_va_alloc(&dev, 2 * MIB, 64 * 1024, AGX_VA_SPARSE_ALIAS, 0);
      CHECK(sparse_fb != NULL);
      CHECK((sparse_fb->flags & AGX_VA_EXTRA) == 0);
      CHECK((sparse_fb->addr & (64 * 1024 - 1)) == 0);
      CHECK((sparse_fb->addr & (AGX_VA_HUGE_ALIGN - 1)) != 0);
      agx_va_free(&dev, sparse_fb, false);

      /* (c) Explicit hard align_B == 2 MiB must NOT silently downgrade. */
      CHECK(agx_va_alloc(&dev, 2 * MIB, AGX_VA_HUGE_ALIGN, AGX_VA_SPARSE_ALIAS,
                         0) == NULL);

      /* (d) With extra_heap exhausted for 2 MiB, non-sparse falls back to
       *     caller alignment in main_heap instead of failing. */
      struct agx_va *fb_main =
         agx_va_alloc(&dev, 2 * MIB, AIL_PAGESIZE, 0, 0);
      CHECK(fb_main != NULL);
      CHECK((fb_main->flags & AGX_VA_EXTRA) == 0);
      CHECK((fb_main->addr & (AGX_VA_HUGE_ALIGN - 1)) != 0);

      agx_va_free(&dev, fb_main, false);
      agx_va_free(&dev, spilled, false);
      agx_va_free(&dev, pin_hi, false);
      agx_va_free(&dev, pin_lo, false);
      CHECK(dev.main_heap.free_size == 4 * MIB);
      CHECK(dev.extra_heap.free_size == 4 * MIB);
      util_vma_heap_finish(&dev.extra_heap);
      dev.extra_heap_initialized = false;
      finish_mock_device(&dev);
   }

   /* 4. Exclusions: AGX_VA_FIXED, AGX_VA_USC, and AGX_VA_CAPTURE_REPLAY stay
    *    on the caller's requested alignment even for >= 2 MiB allocations. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      const uint64_t usc_base = UINT64_C(0x100000000);
      const uint64_t rep_base = UINT64_C(0x3000000000);
      util_vma_heap_init(&dev.usc_heap, usc_base, 4 * MIB);
      util_vma_heap_init(&dev.replay_heap, rep_base, 4 * MIB);
      dev.replay_heap_initialized = true;

      const uint64_t fixed_addr = UINT64_C(0x2000000000) + 64 * 1024;
      struct agx_va *fixed_va =
         agx_va_alloc(&dev, 2 * MIB, 64 * 1024, AGX_VA_FIXED, fixed_addr);
      CHECK(fixed_va != NULL && fixed_va->addr == fixed_addr);
      agx_va_free(&dev, fixed_va, false);

      /* Take a small slice at the top of usc_heap; a 2 MiB AGX_VA_USC alloc
       * must pack immediately below it rather than burning 2 MiB alignment. */
      struct agx_va *usc_top =
         agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_USC, 0);
      struct agx_va *usc_big =
         agx_va_alloc(&dev, 2 * MIB, AIL_PAGESIZE, AGX_VA_USC, 0);
      CHECK(usc_top != NULL && usc_big != NULL);
      CHECK(usc_big->addr + usc_big->size_B == usc_top->addr);
      CHECK((usc_big->addr & (AGX_VA_HUGE_ALIGN - 1)) != 0);
      agx_va_free(&dev, usc_big, false);
      agx_va_free(&dev, usc_top, false);
      CHECK(dev.usc_heap.free_size == 4 * MIB);

      /* Same check for replay_heap: 2 MiB with 64 KiB align packs at 64 KiB. */
      struct agx_va *rep_top = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                            AGX_VA_CAPTURE_REPLAY, 0);
      struct agx_va *rep_big = agx_va_alloc(&dev, 2 * MIB, 64 * 1024,
                                            AGX_VA_CAPTURE_REPLAY, 0);
      CHECK(rep_top != NULL && rep_big != NULL);
      CHECK((rep_big->addr & (64 * 1024 - 1)) == 0);
      CHECK((rep_big->addr & (AGX_VA_HUGE_ALIGN - 1)) != 0);
      agx_va_free(&dev, rep_big, false);
      agx_va_free(&dev, rep_top, false);
      CHECK(dev.replay_heap.free_size == 4 * MIB);

      util_vma_heap_finish(&dev.replay_heap);
      dev.replay_heap_initialized = false;
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
   }
}

static void
test_bo_cache_huge_align_interop_and_preference(void)
{
   /* 1. Real drm/asahi bo_alloc backend aligns consecutive 16 MiB BOs created
    *    with align=0 to 2 MiB and records bo->align == AGX_VA_HUGE_ALIGN. */
   {
      struct agx_device dev;
      init_asahi_device(&dev);
      struct agx_bo *bos[4];
      for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i) {
         bos[i] = agx_bo_create(&dev, 16 * MIB, 0, 0, "16m-align0");
         CHECK(bos[i] != NULL && bos[i]->va != NULL);
         CHECK((bos[i]->va->addr & (AGX_VA_HUGE_ALIGN - 1)) == 0);
         CHECK((kernel.last_map.addr & (AGX_VA_HUGE_ALIGN - 1)) == 0);
         CHECK(bos[i]->align == AGX_VA_HUGE_ALIGN);
      }
      for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
         agx_bo_unreference(&dev, bos[i]);
      agx_bo_cache_evict_all(&dev);
      kernel.active = false;
      finish_mock_device(&dev);
   }

   /* 2. Cross-caller BO-cache reuse: align=0 BO -> cached -> reused by an
    *    explicit 2 MiB-aligned caller (both via bo->align and via va->addr). */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = true;

      struct agx_bo *b0 = agx_bo_create(&dev, 16 * MIB, 0, 0, "align0");
      CHECK(b0 != NULL && b0->va != NULL);
      CHECK((b0->va->addr & (AGX_VA_HUGE_ALIGN - 1)) == 0);
      CHECK(b0->align == AGX_VA_HUGE_ALIGN);
      const uint32_t h0 = b0->handle;
      agx_bo_unreference(&dev, b0);

      CHECK(agx_bo_cache_has(&dev, 16 * MIB, AGX_VA_HUGE_ALIGN, 0));
      const unsigned allocs_before = mock.alloc_calls;
      struct agx_bo *b_huge =
         agx_bo_create(&dev, 16 * MIB, AGX_VA_HUGE_ALIGN, 0, "vk-2m");
      CHECK(b_huge != NULL && b_huge->handle == h0);
      CHECK(mock.alloc_calls == allocs_before);

      /* Even if an entry recorded only page alignment, a 2 MiB-aligned va->addr
       * still satisfies a 2 MiB cache lookup and raises bo->align. */
      b_huge->align = AIL_PAGESIZE;
      agx_bo_unreference(&dev, b_huge);
      CHECK(agx_bo_cache_has(&dev, 16 * MIB, AGX_VA_HUGE_ALIGN, 0));
      struct agx_bo *b_va_hit =
         agx_bo_create(&dev, 16 * MIB, AGX_VA_HUGE_ALIGN, 0, "vk-2m-va");
      CHECK(b_va_hit != NULL && b_va_hit->handle == h0);
      CHECK(mock.alloc_calls == allocs_before);
      CHECK(b_va_hit->align == AGX_VA_HUGE_ALIGN);
      agx_bo_unreference(&dev, b_va_hit);
      agx_bo_cache_evict_all(&dev);

      /* 3. Cache preference: for >= 2 MiB requests, prefer a deeper 2 MiB-
       *    aligned cached BO over a LIFO-head fallback-aligned BO even when the
       *    caller only requests AIL_PAGESIZE, while still reusing the fallback
       *    BO for a subsequent page-aligned request and refusing it for an
       *    explicit 2 MiB request. */
      struct agx_bo *huge_bo = agx_bo_create(&dev, 2 * MIB, 0, 0, "huge");
      CHECK(huge_bo != NULL && huge_bo->va != NULL);
      CHECK((huge_bo->va->addr & (AGX_VA_HUGE_ALIGN - 1)) == 0);
      const uint32_t h_huge = huge_bo->handle;

      /* Allocate a fallback-aligned 2 MiB VA via AGX_VA_FIXED at +64 KiB. */
      const uint64_t fb_addr = UINT64_C(0x2000000000) + 64 * 1024;
      struct agx_va *fb_va =
         agx_va_alloc(&dev, 2 * MIB, 64 * 1024, AGX_VA_FIXED, fb_addr);
      CHECK(fb_va != NULL);
      dev.ops.bo_alloc = mock_bo_alloc_at;
      struct agx_bo *fb_bo =
         agx_bo_create_at(&dev, 2 * MIB, 0, fb_va, "fallback");
      dev.ops.bo_alloc = mock_bo_alloc;
      CHECK(fb_bo != NULL);
      /* Allow fb_bo into the cache as a 64 KiB-aligned fallback BO. */
      fb_bo->flags &= ~AGX_BO_NO_CACHE;
      fb_bo->align = 64 * 1024;
      const uint32_t h_fb = fb_bo->handle;

      /* Put huge_bo first (deeper), then fb_bo (at LIFO head). */
      agx_bo_unreference(&dev, huge_bo);
      agx_bo_unreference(&dev, fb_bo);

      const unsigned allocs_pref = mock.alloc_calls;
      struct agx_bo *pick1 =
         agx_bo_create(&dev, 2 * MIB, AIL_PAGESIZE, 0, "pick-huge");
      CHECK(pick1 != NULL && pick1->handle == h_huge);
      CHECK(mock.alloc_calls == allocs_pref);

      /* Only fallback-aligned fb_bo remains: explicit 2 MiB must miss, while
       * page-aligned request reuses fb_bo cleanly. */
      CHECK(!agx_bo_cache_has(&dev, 2 * MIB, AGX_VA_HUGE_ALIGN, 0));
      CHECK(agx_bo_cache_has(&dev, 2 * MIB, AIL_PAGESIZE, 0));
      struct agx_bo *pick2 =
         agx_bo_create(&dev, 2 * MIB, AIL_PAGESIZE, 0, "pick-fb");
      CHECK(pick2 != NULL && pick2->handle == h_fb);
      CHECK(mock.alloc_calls == allocs_pref);

      agx_bo_unreference(&dev, pick1);
      agx_bo_unreference(&dev, pick2);
      agx_bo_cache_evict_all(&dev);
      finish_mock_device(&dev);
   }
}

extern const agx_device_ops_t agx_virtio_device_ops;

static struct {
   unsigned calls;
   uint32_t last_handle;
   size_t last_size;
   void *last_placed_addr;
   void *return_ptr;
} mock_vdrm_map;

static void *
mock_vdrm_bo_map(struct vdrm_device *vdev, uint32_t handle, size_t size,
                 void *placed_addr)
{
   (void)vdev;
   mock_vdrm_map.calls++;
   mock_vdrm_map.last_handle = handle;
   mock_vdrm_map.last_size = size;
   mock_vdrm_map.last_placed_addr = placed_addr;
   return mock_vdrm_map.return_ptr;
}

static void
test_bo_map_placed_size_owned_and_virtio(void)
{
   /* 1. agx_bo_map_placed() validates _map_size == wanted_size on both the
    *    lockless fast path and locked path, and remaps when a shorter placed
    *    mapping is followed by a full agx_bo_map() or a different length at
    *    the same fixed address. */
   {
      struct agx_device dev;
      init_mock_device(&dev);

      const size_t full_sz = 64 * 1024;
      const size_t part_sz = 16 * 1024;
      const size_t mid_sz = 32 * 1024;
      void *const fixed = (void *)(uintptr_t)0x30000000ull;

      struct agx_bo *bo = agx_bo_create(&dev, full_sz, AIL_PAGESIZE, 0, "pl");
      CHECK(bo != NULL);

      void *p = agx_bo_map_placed(bo, fixed, part_sz);
      CHECK(p == fixed && bo->_map == fixed && bo->_map_size == part_sz);
      CHECK(mock.mmap_calls == 1 && mock.munmap_calls == 0);
      CHECK(mock.last_mmap_fixed_addr == fixed &&
            mock.last_mmap_length == part_sz);

      /* Same fixed_addr + same length hits the lockless fast path. */
      CHECK(agx_bo_map_placed(bo, fixed, part_sz) == fixed);
      CHECK(mock.mmap_calls == 1 && mock.munmap_calls == 0);

      /* Same fixed_addr + larger length must unmap and remap. */
      p = agx_bo_map_placed(bo, fixed, mid_sz);
      CHECK(p == fixed && bo->_map == fixed && bo->_map_size == mid_sz);
      CHECK(mock.mmap_calls == 2 && mock.munmap_calls == 1);
      CHECK(mock.last_mmap_fixed_addr == fixed &&
            mock.last_mmap_length == mid_sz);

      /* Full agx_bo_map() must NOT return the truncated placed mapping. */
      p = agx_bo_map(bo);
      CHECK(p != NULL && p != fixed && bo->_map == p &&
            bo->_map_size == full_sz);
      CHECK(mock.mmap_calls == 3 && mock.munmap_calls == 2);
      CHECK(mock.last_mmap_fixed_addr == NULL && mock.last_mmap_length == 0);

      /* Calling agx_bo_map() again hits the lockless fast path. */
      CHECK(agx_bo_map(bo) == p);
      CHECK(mock.mmap_calls == 3 && mock.munmap_calls == 2);

      /* agx_bo_map_owned() with fixed_addr + length leaves bo->_map untouched
       * and clears *size on failure. */
      size_t owned_size = 0xdeadbeefu;
      void *owned = agx_bo_map_owned(bo, fixed, part_sz, &owned_size);
      CHECK(owned == fixed && owned_size == part_sz);
      CHECK(bo->_map == p && bo->_map_size == full_sz);
      agx_bo_unmap_owned(bo, owned, owned_size);
      CHECK(bo->_map == p && bo->_map_size == full_sz);

      mock.map_fail = true;
      owned_size = 0xdeadbeefu;
      CHECK(agx_bo_map_owned(bo, fixed, part_sz, &owned_size) == NULL);
      CHECK(owned_size == 0);
      CHECK(bo->_map == p && bo->_map_size == full_sz);
      mock.map_fail = false;

      agx_bo_unreference(&dev, bo);
      finish_mock_device(&dev);
   }

   /* 2. AGX_BO_ZERO_ON_REUSE on a BO with a shorter _map_size remaps to the
    *    full bo->size before memset(map, 0, bo->size). */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.real_maps = true;

      const size_t full_sz = 64 * 1024;
      const size_t part_sz = 16 * 1024;
      void *const fixed = (void *)(uintptr_t)0x30000000ull;

      struct agx_bo *bo = agx_bo_create(&dev, full_sz, AIL_PAGESIZE, 0, "zr");
      CHECK(bo != NULL);
      const uint32_t h = bo->handle;
      void *part_map = agx_bo_map_placed(bo, fixed, part_sz);
      CHECK(part_map != NULL && bo->_map_size == part_sz);
      memset(part_map, 0xaa, part_sz);
      agx_bo_unreference(&dev, bo);

      const unsigned munmaps_before = mock.munmap_calls;
      const unsigned mmaps_before = mock.mmap_calls;
      struct agx_bo *reused =
         agx_bo_create(&dev, full_sz, AIL_PAGESIZE, AGX_BO_ZERO_ON_REUSE, "zr2");
      CHECK(reused != NULL && reused->handle == h);
      CHECK(mock.munmap_calls == munmaps_before + 1);
      CHECK(mock.mmap_calls == mmaps_before + 1);
      CHECK(reused->_map_size == full_sz);
      CHECK(bytes_all_eq((const uint8_t *)reused->_map, full_sz, 0x00));

      agx_bo_unreference(&dev, reused);
      finish_mock_device(&dev);
   }

   /* 3. agx_virtio_device_ops.bo_mmap honors explicit length and clears
    *    _map_size on vdrm_bo_map() failure. */
   {
      struct agx_device dev;
      init_mock_device(&dev);

      static const struct vdrm_device_funcs vfuncs = {
         .bo_map = mock_vdrm_bo_map,
      };
      struct vdrm_device vdev = {.funcs = &vfuncs};
      dev.vdrm = &vdev;

      struct agx_bo bo = {
         .dev = &dev,
         .size = 64 * 1024,
         .handle = 17,
      };
      void *const fixed = (void *)(uintptr_t)0x40000000ull;

      memset(&mock_vdrm_map, 0, sizeof(mock_vdrm_map));
      mock_vdrm_map.return_ptr = fixed;
      agx_virtio_device_ops.bo_mmap(&dev, &bo, fixed, 16 * 1024);
      CHECK(mock_vdrm_map.calls == 1);
      CHECK(mock_vdrm_map.last_handle == 17);
      CHECK(mock_vdrm_map.last_size == 16 * 1024);
      CHECK(mock_vdrm_map.last_placed_addr == fixed);
      CHECK(bo._map == fixed && bo._map_size == 16 * 1024);

      /* length == 0 falls back to bo->size. */
      bo._map = NULL;
      bo._map_size = 0;
      mock_vdrm_map.return_ptr = (void *)(uintptr_t)0x50000000ull;
      agx_virtio_device_ops.bo_mmap(&dev, &bo, NULL, 0);
      CHECK(mock_vdrm_map.calls == 2);
      CHECK(mock_vdrm_map.last_size == bo.size);
      CHECK(mock_vdrm_map.last_placed_addr == NULL);
      CHECK(bo._map == (void *)(uintptr_t)0x50000000ull &&
            bo._map_size == bo.size);

      /* Failed map clears _map and _map_size. */
      bo._map = NULL;
      bo._map_size = 0;
      mock_vdrm_map.return_ptr = NULL;
      agx_virtio_device_ops.bo_mmap(&dev, &bo, fixed, 16 * 1024);
      CHECK(mock_vdrm_map.calls == 3);
      CHECK(bo._map == NULL && bo._map_size == 0);

      dev.vdrm = NULL;
      finish_mock_device(&dev);
   }
}

/* On stock drm/asahi, GEM_CLOSE (dev->ops.bo_free) is what unbinds the BO's
 * GPU mapping in the kernel. The userspace GPU VA (and VDM alias) must stay
 * allocated until after bo_free() returns, so another thread cannot allocate
 * and VM_BIND the same VA range while the kernel still holds the old mapping. */
static void
test_stock_asahi_bo_free_va_recycled_after_gem_close(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   assert(!dev.is_virtio && !dev.aurora_v2);
   dev.chip = AGX_CHIP_G17P;
   mock.alloc_va = true;
   mock.expect_bo_map_locked = true;
   util_vma_heap_init(&dev.usc_heap, UINT64_C(0x1100000000), UINT64_C(1) << 32);
   util_vma_heap_init(&dev.g17p_vdm_alias_heap, UINT64_C(0x40000000),
                      UINT64_C(0x10000000));

   const uint64_t main_init = dev.main_heap.free_size;
   const uint64_t usc_init = dev.usc_heap.free_size;
   const uint64_t alias_init = dev.g17p_vdm_alias_heap.free_size;

   /* 1. Single uncached BO with guard_bound=false and guard_bound=true, plus
    *    a G17P VDM alias. */
   for (unsigned guard = 0; guard < 2; ++guard) {
      struct agx_bo *bo = agx_bo_create(&dev, 2 * AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_BO_NO_CACHE, "va-order");
      CHECK(bo != NULL && bo->va != NULL);
      bo->va->guard_bound = guard != 0;
      bo->g17p_vdm_alias =
         util_vma_heap_alloc(&dev.g17p_vdm_alias_heap, bo->size, AIL_PAGESIZE);
      CHECK(bo->g17p_vdm_alias != 0);

      mock.check_va_alive_during_bo_free = true;
      mock.check_alias_during_bo_free = true;
      mock.check_usc_during_bo_free = false;
      mock.expected_main_free_during_bo_free = dev.main_heap.free_size;
      mock.expected_alias_free_during_bo_free =
         dev.g17p_vdm_alias_heap.free_size;
      mock.va_alive_checks = 0;

      agx_bo_unreference(&dev, bo);

      CHECK(mock.va_alive_checks == 1);
      CHECK(dev.main_heap.free_size == main_init);
      CHECK(dev.g17p_vdm_alias_heap.free_size == alias_init);
      mock.check_va_alive_during_bo_free = false;
      mock.check_alias_during_bo_free = false;
   }

   /* 2. Low-VA shader BO from usc_heap. */
   {
      struct agx_bo *bo = agx_bo_create(
         &dev, AIL_PAGESIZE, AIL_PAGESIZE,
         AGX_BO_LOW_VA | AGX_BO_EXEC | AGX_BO_NO_CACHE, "usc-order");
      CHECK(bo != NULL && bo->va != NULL);
      CHECK(dev.usc_heap.free_size < usc_init);

      mock.check_va_alive_during_bo_free = true;
      mock.check_alias_during_bo_free = false;
      mock.check_usc_during_bo_free = true;
      mock.expected_main_free_during_bo_free = main_init;
      mock.expected_usc_free_during_bo_free = dev.usc_heap.free_size;
      mock.va_alive_checks = 0;

      agx_bo_unreference(&dev, bo);

      CHECK(mock.va_alive_checks == 1);
      CHECK(dev.usc_heap.free_size == usc_init);
      mock.check_va_alive_during_bo_free = false;
      mock.check_usc_during_bo_free = false;
   }

   /* 3. Cache eviction path (agx_bo_free_list) also closes GEM before VA free. */
   {
      struct agx_bo *bo = agx_bo_create(&dev, 4 * AIL_PAGESIZE, AIL_PAGESIZE, 0,
                                        "evict-order");
      CHECK(bo != NULL && bo->va != NULL);
      const uint64_t free_while_live = dev.main_heap.free_size;
      agx_bo_unreference(&dev, bo);
      CHECK(dev.main_heap.free_size == free_while_live);

      mock.check_va_alive_during_bo_free = true;
      mock.expected_main_free_during_bo_free = free_while_live;
      mock.va_alive_checks = 0;

      agx_bo_cache_evict_all(&dev);

      CHECK(mock.va_alive_checks == 1);
      CHECK(dev.main_heap.free_size == main_init);
      mock.check_va_alive_during_bo_free = false;
   }

   mock.expect_bo_map_locked = false;
   util_vma_heap_finish(&dev.g17p_vdm_alias_heap);
   util_vma_heap_finish(&dev.usc_heap);
   finish_mock_device(&dev);
}

#undef CHECK

int
main(int argc, char **argv)
{
   if (argc == 2) {
      if (!strcmp(argv[1], "--check-scratch-max-log4-block")) {
         test_scratch_max_log4_block();
         return 0;
      }
      if (!strcmp(argv[1], "--check-scratch-dwords-bounds")) {
         test_scratch_dwords_bounds();
         return 0;
      }
      if (!strcmp(argv[1], "--check-scratch-core-mask-and-bounds")) {
         test_scratch_core_mask_and_bounds();
         return 0;
      }
      if (!strcmp(argv[1], "--check-scratch-va-and-null-guards")) {
         test_scratch_va_and_null_guards();
         return 0;
      }
      if (!strcmp(argv[1], "--check-va-size-overflow-and-zero")) {
         test_va_size_overflow_and_zero();
         return 0;
      }
      if (!strcmp(argv[1], "--check-va-align-and-fixed-guards")) {
         test_va_align_and_fixed_guards();
         return 0;
      }
      if (!strcmp(argv[1], "--check-va-uninitialized-heap-and-flags")) {
         test_va_uninitialized_heap_and_flags();
         return 0;
      }
      if (!strcmp(argv[1], "--check-va-free-unbind-leak-and-guards")) {
         test_va_free_unbind_leak_and_guards();
         return 0;
      }
      fprintf(stderr, "unknown option: %s\n", argv[1]);
      return 2;
   }

   test_lifo_bucket_reuse();
   test_lifo_avoids_purgeable_willneed();
   test_lru_stale_eviction_drops_oldest();
   test_lru_capacity_eviction_drops_oldest();
   test_idle_pending_wake_protocol();
   test_create_checked_admission_and_purged_miss();
   test_create_checked_evicts_cache_before_refusing();
   test_large_buckets_flag_isolation_and_cross_pot_reuse();
   test_ram_scaled_unpurgeable_cap_and_oversize_policy();
   test_mmap_offset_cache_propagation();
   test_pool_alloc_failure();
   test_scratch_map_failure();
   test_scratch_max_log4_block();
   test_scratch_dwords_bounds();
   test_scratch_core_mask_and_bounds();
   test_scratch_va_and_null_guards();
   test_willneed_runs_outside_bo_cache_lock();
   test_usc_vma_lock_independent_of_main_vma_lock();
   test_extra_user_heap_spill_and_sparse_isolation();
   test_m5_extra_user_heap_spill_and_sparse_isolation();
   test_va_size_overflow_and_zero();
   test_va_align_and_fixed_guards();
   test_va_uninitialized_heap_and_flags();
   test_va_free_unbind_leak_and_guards();
   test_zero_guard_bind_and_unbind_lifecycle();
   test_live_bo_size_counter_lifecycle();
   test_aurora_v2_bo_free_unbind_single();
   test_aurora_v2_bo_free_unbind_failure_quarantine();
   test_aurora_v2_bo_cache_hot_path_zero_unbinds();
   test_cache_eviction_handle_reuse();
   test_shareable_bo_not_cached();
   test_aurora_v2_bo_free_list_batching_and_fallback();
   test_stock_asahi_bo_free_no_bo_range_unbind();
   test_aurora_v2_gpu_cached_alias_binds_and_publish();
   test_asahi_cached_bind_probe();
   test_asahi_cached_binds();
   test_aurora_v2_bo_madvise();
   test_zero_on_reuse_cache_interop();
   test_va_huge_align_promotion_and_fallback();
   test_bo_cache_huge_align_interop_and_preference();
   test_bo_map_placed_size_owned_and_virtio();
   test_stock_asahi_bo_free_va_recycled_after_gem_close();

   printf("agx bo cache: ok\n");
   return 0;
}
