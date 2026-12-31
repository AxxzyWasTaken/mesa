/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG

#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "agx_bo.h"
#include "agx_device.h"

#define MIB (1024ull * 1024ull)

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct lock_mock_state {
   uint32_t next_handle;
   uint32_t alloc_calls;
   uint32_t free_calls;
   uint32_t dontneed_calls;
   uint32_t willneed_calls;
   bool assert_dontneed_unlocked;
   bool assert_bo_map_locked_on_free;
   bool madvise_retain;
   int dontneed_ret;
   bool fill_on_dontneed;
   struct agx_bo *fill_bos[4];
   unsigned fill_count;
};

static struct lock_mock_state mock;

static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, struct agx_va *va)
{
   assert(va == NULL);
   p_atomic_inc(&mock.alloc_calls);

   const uint32_t handle = p_atomic_inc_return(&mock.next_handle);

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
   return bo;
}

static void
mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)handle;
   /* bo_cache.lock must never be held across agx_bo_free(). */
   simple_mtx_lock(&dev->bo_cache.lock);
   simple_mtx_unlock(&dev->bo_cache.lock);

   if (mock.assert_bo_map_locked_on_free)
      simple_mtx_assert_locked(&dev->bo_map_lock);

   p_atomic_inc(&mock.free_calls);
}

static int
mock_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                bool *retained)
{
   (void)handle;
   if (dontneed) {
      if (mock.assert_dontneed_unlocked) {
         /* Non-recursive mutexes deadlock immediately if either lock is held. */
         simple_mtx_lock(&dev->bo_map_lock);
         simple_mtx_unlock(&dev->bo_map_lock);
         simple_mtx_lock(&dev->bo_cache.lock);
         simple_mtx_unlock(&dev->bo_cache.lock);
         (void)agx_bo_cache_has(dev, AIL_PAGESIZE, AIL_PAGESIZE, 0);
      }

      p_atomic_inc(&mock.dontneed_calls);

      if (mock.fill_on_dontneed) {
         mock.fill_on_dontneed = false;
         for (unsigned i = 0; i < mock.fill_count; ++i)
            agx_bo_unreference(dev, mock.fill_bos[i]);
      }

      if (mock.dontneed_ret)
         return mock.dontneed_ret;

      *retained = true;
      return 0;
   }

   p_atomic_inc(&mock.willneed_calls);
   *retained = mock.madvise_retain;
   return 0;
}

static void
init_device(struct agx_device *dev, p_atomic_uint64_t *live_counter,
            p_atomic_uint64_t *cache_counter)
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

   dev->live_bo_size_counter = live_counter;
   dev->bo_cache.size_counter = cache_counter;

   dev->ops.bo_alloc = mock_bo_alloc;
   dev->ops.bo_free = mock_bo_free;
   dev->ops.bo_madvise = mock_bo_madvise;
}

static void
finish_device(struct agx_device *dev)
{
   agx_bo_cache_evict_all(dev);
   assert(dev->bo_cache.size == 0);
   assert(list_is_empty(&dev->bo_cache.lru));
   assert(dev->bo_cache.next_unadvised == 0);
   assert(p_atomic_read(&mock.free_calls) == p_atomic_read(&mock.alloc_calls));

   util_sparse_array_finish(&dev->bo_map);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->bo_map_lock);
   simple_mtx_destroy(&dev->bo_mmap_lock);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
}

static void
test_dontneed_runs_with_both_locks_unlocked(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   init_device(&dev, &live, &cached);
   mock.assert_dontneed_unlocked = true;
   mock.assert_bo_map_locked_on_free = true;

   const size_t sz = 64 * 1024;
   struct agx_bo *aged_priv = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "aged1");
   struct agx_bo *fresh_priv = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "fresh1");
   const uint32_t aged_h = aged_priv->handle;
   const uint32_t fresh_h = fresh_priv->handle;

   agx_bo_unreference(&dev, aged_priv);
   simple_mtx_lock(&dev.bo_cache.lock);
   aged_priv->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);

   /* Private put triggers DONTNEED with both bo_cache.lock and bo_map_lock unlocked. */
   agx_bo_unreference(&dev, fresh_priv);
   assert(p_atomic_read(&mock.dontneed_calls) == 1);
   assert(aged_priv->purgeable);
   assert(!fresh_priv->purgeable);
   assert(dev.bo_cache.size == 2 * sz);
   assert(p_atomic_read(&cached.value) == 2 * sz);

   /* Bucket LIFO ordering preserved: fresh BO pops before purgeable tail entry. */
   struct agx_bo *g1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "g1");
   assert(g1 && g1->handle == fresh_h);
   assert(p_atomic_read(&mock.willneed_calls) == 0);
   struct agx_bo *g2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "g2");
   assert(g2 && g2->handle == aged_h);
   assert(p_atomic_read(&mock.willneed_calls) == 1);

   /* Shareable BOs bypass bo_cache and free directly under bo_map_lock
    * without triggering DONTNEED; a subsequent private put advises aged g2
    * with both bo_cache.lock and bo_map_lock unlocked. */
   struct agx_bo *sh =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_SHAREABLE, "sh");
   agx_bo_unreference(&dev, g2);
   simple_mtx_lock(&dev.bo_cache.lock);
   g2->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);

   agx_bo_unreference(&dev, sh);
   assert(p_atomic_read(&mock.dontneed_calls) == 1);
   assert(!g2->purgeable);
   assert(dev.bo_cache.size == sz);
   assert(p_atomic_read(&cached.value) == sz);

   agx_bo_unreference(&dev, g1);
   assert(p_atomic_read(&mock.dontneed_calls) == 2);
   assert(g2->purgeable);
   assert(!g1->purgeable);
   finish_device(&dev);
   assert(p_atomic_read(&live.value) == 0);
   assert(p_atomic_read(&cached.value) == 0);
}

struct holder_ctx {
   struct agx_device *dev;
   int32_t locked;
   int32_t release;
};

static int
bo_map_lock_holder_thread(void *arg)
{
   struct holder_ctx *h = arg;
   simple_mtx_lock(&h->dev->bo_map_lock);
   p_atomic_set(&h->locked, 1);
   while (!p_atomic_read(&h->release))
      thrd_yield();
   simple_mtx_unlock(&h->dev->bo_map_lock);
   return 0;
}

static void
test_private_unreference_skips_bo_map_lock(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   init_device(&dev, &live, &cached);
   mock.assert_bo_map_locked_on_free = true;

   const size_t sz = 64 * 1024;
   struct agx_bo *bo = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "priv");
   assert(bo != NULL);
   assert(p_atomic_read(&live.value) == sz);

   /* Hold bo_map_lock on another thread; private unreference into cache must
    * complete without waiting on bo_map_lock. */
   struct holder_ctx h = {.dev = &dev};
   thrd_t thr;
   assert(thrd_create(&thr, bo_map_lock_holder_thread, &h) == thrd_success);
   while (!p_atomic_read(&h.locked))
      thrd_yield();

   agx_bo_unreference(&dev, bo);
   assert(p_atomic_read(&live.value) == 0);
   assert(p_atomic_read(&cached.value) == sz);
   assert(dev.bo_cache.size == sz);

   p_atomic_set(&h.release, 1);
   thrd_join(thr, NULL);

   /* Uncacheable private BO still acquires bo_map_lock for agx_bo_free(). */
   struct agx_bo *nc =
      agx_bo_create(&dev, sz, AIL_PAGESIZE, AGX_BO_NO_CACHE, "nc");
   assert(nc != NULL);
   const uint32_t frees_before = p_atomic_read(&mock.free_calls);
   agx_bo_unreference(&dev, nc);
   assert(p_atomic_read(&mock.free_calls) == frees_before + 1);

   finish_device(&dev);
   assert(p_atomic_read(&live.value) == 0);
   assert(p_atomic_read(&cached.value) == 0);
}

static void
test_advise_retry_batch_stale_and_overflow(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   init_device(&dev, &live, &cached);
   mock.assert_dontneed_unlocked = true;
   mock.assert_bo_map_locked_on_free = true;

   const size_t sz = 64 * 1024;

   /* 1. Transient DONTNEED error keeps BO eligible for retry on next put. */
   struct agx_bo *b1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "b1");
   struct agx_bo *p1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "p1");
   struct agx_bo *p2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "p2");
   agx_bo_unreference(&dev, b1);
   simple_mtx_lock(&dev.bo_cache.lock);
   b1->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);

   mock.dontneed_ret = -EAGAIN;
   agx_bo_unreference(&dev, p1);
   assert(p_atomic_read(&mock.dontneed_calls) == 1);
   assert(!b1->purgeable);
   assert(dev.bo_cache.next_unadvised == b1->handle);

   mock.dontneed_ret = 0;
   agx_bo_unreference(&dev, p2);
   assert(p_atomic_read(&mock.dontneed_calls) == 2);
   assert(b1->purgeable);

   /* 2. Already-stale BO (> 2 s) is evicted directly without a wasted DONTNEED. */
   struct agx_bo *stale = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "stale");
   struct agx_bo *poke = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "poke");
   agx_bo_cache_evict_all(&dev);
   agx_bo_unreference(&dev, stale);
   simple_mtx_lock(&dev.bo_cache.lock);
   stale->cached_ns -= INT64_C(5000) * 1000 * 1000;
   stale->last_used -= 5;
   simple_mtx_unlock(&dev.bo_cache.lock);

   const uint32_t dn_before = p_atomic_read(&mock.dontneed_calls);
   const uint32_t free_before = p_atomic_read(&mock.free_calls);
   agx_bo_unreference(&dev, poke);
   assert(p_atomic_read(&mock.dontneed_calls) == dn_before);
   assert(p_atomic_read(&mock.free_calls) == free_before + 1);
   agx_bo_cache_evict_all(&dev);

   /* 3. Bounded batching: 24 aged BOs advise in batches of 16 + 8. */
   struct agx_bo *aged[24];
   for (unsigned i = 0; i < 24; ++i)
      aged[i] = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "aged");
   struct agx_bo *t1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "t1");
   struct agx_bo *t2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "t2");
   struct agx_bo *t3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "t3");

   for (unsigned i = 0; i < 24; ++i)
      agx_bo_unreference(&dev, aged[i]);
   simple_mtx_lock(&dev.bo_cache.lock);
   for (unsigned i = 0; i < 24; ++i)
      aged[i]->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);

   p_atomic_set(&mock.dontneed_calls, 0);
   agx_bo_unreference(&dev, t1);
   assert(p_atomic_read(&mock.dontneed_calls) == 16);
   agx_bo_unreference(&dev, t2);
   assert(p_atomic_read(&mock.dontneed_calls) == 24);
   agx_bo_unreference(&dev, t3);
   assert(p_atomic_read(&mock.dontneed_calls) == 24);
   for (unsigned i = 0; i < 24; ++i)
      assert(aged[i]->purgeable);
   assert(dev.bo_cache.size == 27 * sz);
   agx_bo_cache_evict_all(&dev);

   /* 4. Overflow during unlocked DONTNEED frees detached BO under bo_map_lock
    * instead of overflowing cache capacity. */
   struct agx_bo *victim = agx_bo_create(&dev, 32 * MIB, AIL_PAGESIZE, 0, "v");
   struct agx_bo *trigger = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "trig");
   for (unsigned i = 0; i < 4; ++i)
      mock.fill_bos[i] = agx_bo_create(&dev, 64 * MIB, AIL_PAGESIZE, 0, "fill");
   mock.fill_count = 4;

   agx_bo_unreference(&dev, victim);
   simple_mtx_lock(&dev.bo_cache.lock);
   victim->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);

   const uint32_t frees_pre_overflow = p_atomic_read(&mock.free_calls);
   mock.fill_on_dontneed = true;
   agx_bo_unreference(&dev, trigger);
   /* All 4 x 64 MiB fills evicted trigger (64 KiB) to fit at 256 MiB, and
    * victim (32 MiB) could not fit on re-insert and was freed cleanly. */
   assert(dev.bo_cache.size <= 256 * MIB);
   assert(p_atomic_read(&mock.free_calls) == frees_pre_overflow + 2);

   finish_device(&dev);
   assert(p_atomic_read(&live.value) == 0);
   assert(p_atomic_read(&cached.value) == 0);
}

struct stress_worker_ctx {
   struct agx_device *dev;
   unsigned id;
   unsigned iters;
   int32_t *stop_holder;
};

static int
stress_worker_fn(void *arg)
{
   struct stress_worker_ctx *w = arg;
   static const size_t sizes[] = {
      16 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024, 32 * MIB,
   };
   uint32_t rng = 0x1234567u ^ (w->id * 0x9e3779b9u);

   for (unsigned i = 0; i < w->iters; ++i) {
      rng = rng * 1664525u + 1013904223u;
      const size_t sz = sizes[(rng >> 24) % ARRAY_SIZE(sizes)];
      const enum agx_bo_flags flags = ((rng >> 16) & 0x1f) == 0 ?
         AGX_BO_SHAREABLE : 0;

      struct agx_bo *bo = agx_bo_create(w->dev, sz, AIL_PAGESIZE, flags, "s");
      assert(bo != NULL);

      /* Periodically age the head of the LRU to exercise concurrent unlocked
       * DONTNEED + WILLNEED + eviction. */
      if ((i & 31u) == 0) {
         simple_mtx_lock(&w->dev->bo_cache.lock);
         if (!list_is_empty(&w->dev->bo_cache.lru)) {
            struct agx_bo *head = list_first_entry(&w->dev->bo_cache.lru,
                                                   struct agx_bo, lru_link);
            head->cached_ns -= INT64_C(500) * 1000 * 1000;
         }
         assert(w->dev->bo_cache.size <= 256 * MIB);
         simple_mtx_unlock(&w->dev->bo_cache.lock);
      }

      agx_bo_unreference(w->dev, bo);
   }
   return 0;
}

static int
stress_map_lock_contender_fn(void *arg)
{
   struct stress_worker_ctx *w = arg;
   while (!p_atomic_read(w->stop_holder)) {
      simple_mtx_lock(&w->dev->bo_map_lock);
      simple_mtx_unlock(&w->dev->bo_map_lock);
      thrd_yield();
   }
   return 0;
}

static void
test_concurrent_multithread_stress(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   init_device(&dev, &live, &cached);
   mock.assert_bo_map_locked_on_free = true;

   enum { NR_WORKERS = 4, ITERS_PER_WORKER = 2500 };
   int32_t stop_holder = 0;
   struct stress_worker_ctx workers[NR_WORKERS];
   struct stress_worker_ctx holder = {
      .dev = &dev,
      .stop_holder = &stop_holder,
   };
   thrd_t threads[NR_WORKERS], holder_thread;

   const int64_t t0 = os_time_get_nano();
   assert(thrd_create(&holder_thread, stress_map_lock_contender_fn, &holder) ==
          thrd_success);
   for (unsigned i = 0; i < NR_WORKERS; ++i) {
      workers[i] = (struct stress_worker_ctx){
         .dev = &dev,
         .id = i + 1,
         .iters = ITERS_PER_WORKER,
      };
      assert(thrd_create(&threads[i], stress_worker_fn, &workers[i]) ==
             thrd_success);
   }

   for (unsigned i = 0; i < NR_WORKERS; ++i)
      thrd_join(threads[i], NULL);
   p_atomic_set(&stop_holder, 1);
   thrd_join(holder_thread, NULL);
   const int64_t dt_ns = os_time_get_nano() - t0;

   assert(p_atomic_read(&live.value) == 0);
   /* Whether an aged BO is advised here depends on thread timing: another
    * worker can reuse it first. The cases above check exact counts. */
   const uint32_t allocs = p_atomic_read(&mock.alloc_calls);
   const uint32_t dontneeds = p_atomic_read(&mock.dontneed_calls);
   const uint32_t willneeds = p_atomic_read(&mock.willneed_calls);

   finish_device(&dev);
   assert(p_atomic_read(&cached.value) == 0);

   printf("agx bo cache locks stress: %u ops in %.2f ms (allocs=%u "
          "dontneed=%u willneed=%u)\n",
          NR_WORKERS * ITERS_PER_WORKER, (double)dt_ns / 1e6,
          allocs, dontneeds, willneeds);
}

static void
test_evict_all_locks_bo_map_only_when_nonempty(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   init_device(&dev, &live, &cached);
   mock.assert_bo_map_locked_on_free = true;

   const size_t sz = 64 * 1024;
   struct agx_bo *a = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "evict_a");
   struct agx_bo *b = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "evict_b");
   CHECK(a != NULL && b != NULL);
   agx_bo_unreference(&dev, a);
   agx_bo_unreference(&dev, b);
   CHECK(dev.bo_cache.size == 2 * sz);

   /* Non-empty eviction must hold bo_map_lock across agx_bo_free() while
    * keeping bo_cache.lock unlocked (both verified by mock_bo_free()). */
   const uint32_t frees_before = p_atomic_read(&mock.free_calls);
   agx_bo_cache_evict_all(&dev);
   CHECK(dev.bo_cache.size == 0);
   CHECK(p_atomic_read(&mock.free_calls) == frees_before + 2);

   /* Contrasting empty-cache fast path: with bo_map_lock held on another
    * thread, evicting an empty cache must complete without acquiring
    * bo_map_lock. */
   struct holder_ctx h = {.dev = &dev};
   thrd_t thr;
   CHECK(thrd_create(&thr, bo_map_lock_holder_thread, &h) == thrd_success);
   while (!p_atomic_read(&h.locked))
      thrd_yield();

   agx_bo_cache_evict_all(&dev);
   CHECK(p_atomic_read(&mock.free_calls) == frees_before + 2);

   p_atomic_set(&h.release, 1);
   thrd_join(thr, NULL);

   finish_device(&dev);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);
}

static void
test_idle_trim_empty_start_and_bo_map_lock_discipline(void)
{
#ifdef HAVE_LIBDRM
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   init_device(&dev, &live, &cached);
   dev.is_virtio = true;
   mock.assert_bo_map_locked_on_free = true;

   /* 1. Starting idle trim on an empty cache must not arm idle_pending or
    * schedule a spurious 1s timer wakeup. */
   agx_bo_cache_start_idle_trim(&dev);
   CHECK(dev.bo_cache.idle_started);
   CHECK(!p_atomic_read(&dev.bo_cache.idle_pending));

   /* 2. A fresh cached BO wakes idle_trim to compute its expiry deadline and
    * sleep directly until then, without ever acquiring bo_map_lock while
    * nothing is stale. Allocate the BO before holding bo_map_lock (mock
    * allocation takes bo_map_lock; private unref does not). */
   const size_t sz = 64 * 1024;
   struct agx_bo *fresh = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "fresh");
   CHECK(fresh != NULL);

   struct holder_ctx h = {.dev = &dev};
   thrd_t thr;
   CHECK(thrd_create(&thr, bo_map_lock_holder_thread, &h) == thrd_success);
   while (!p_atomic_read(&h.locked))
      thrd_yield();

   const uint32_t frees_before = p_atomic_read(&mock.free_calls);
   const uint64_t scans_before = p_atomic_read(&dev.bo_cache.idle_scans);
   agx_bo_unreference(&dev, fresh);
   simple_mtx_lock(&dev.bo_cache.lock);
   CHECK(dev.bo_cache.size == sz);
   simple_mtx_unlock(&dev.bo_cache.lock);

   /* Wait deterministically for idle_trim to wake, complete its LRU scan, and
    * park on its expiry deadline while bo_map_lock stays held on the contender
    * thread. Stopping idle_trim while bo_map_lock is still held proves it did
    * not block on bo_map_lock. */
   const int64_t scan_deadline = os_time_get_nano() + INT64_C(500000000);
   while (p_atomic_read(&dev.bo_cache.idle_scans) == scans_before &&
          os_time_get_nano() < scan_deadline)
      os_time_sleep(1000);
   CHECK(p_atomic_read(&dev.bo_cache.idle_scans) > scans_before);

   agx_bo_cache_stop_idle_trim(&dev);
   CHECK(p_atomic_read(&mock.free_calls) == frees_before);
   simple_mtx_lock(&dev.bo_cache.lock);
   CHECK(dev.bo_cache.size == sz);
   simple_mtx_unlock(&dev.bo_cache.lock);

   p_atomic_set(&h.release, 1);
   thrd_join(thr, NULL);

   /* 3. Backdating the cached BO past the 2-second stale window and starting
    * idle_trim must evict it promptly under bo_map_lock (well under 1s) and
    * disarm idle_pending once the cache drains. */
   simple_mtx_lock(&dev.bo_cache.lock);
   fresh->last_used -= 10;
   simple_mtx_unlock(&dev.bo_cache.lock);

   dev.bo_cache.idle_stop = false;
   agx_bo_cache_start_idle_trim(&dev);
   CHECK(dev.bo_cache.idle_started);

   const int64_t deadline = os_time_get_nano() + INT64_C(500000000);
   while (p_atomic_read(&mock.free_calls) == frees_before &&
          os_time_get_nano() < deadline)
      os_time_sleep(2000);

   CHECK(p_atomic_read(&mock.free_calls) == frees_before + 1);
   simple_mtx_lock(&dev.bo_cache.lock);
   CHECK(dev.bo_cache.size == 0);
   simple_mtx_unlock(&dev.bo_cache.lock);

   /* Wait briefly for idle_trim to park back on idle_cond with idle_pending
    * cleared. */
   while (p_atomic_read(&dev.bo_cache.idle_pending) &&
          os_time_get_nano() < deadline)
      os_time_sleep(1000);
   CHECK(!p_atomic_read(&dev.bo_cache.idle_pending));

   agx_bo_cache_stop_idle_trim(&dev);
   finish_device(&dev);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);
#endif
}

static void
test_idle_trim_oscillating_empty_churn(void)
{
#ifdef HAVE_LIBDRM
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   init_device(&dev, &live, &cached);
   dev.is_virtio = true;

   agx_bo_cache_start_idle_trim(&dev);
   CHECK(dev.bo_cache.idle_started);
   CHECK(!p_atomic_read(&dev.bo_cache.idle_pending));

   const size_t sz = 64 * 1024;
   struct agx_bo *bo = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "churn");
   CHECK(bo != NULL);

   const uint64_t wakes_before = p_atomic_read(&dev.bo_cache.idle_wakes);
   const uint64_t scans_before = p_atomic_read(&dev.bo_cache.idle_scans);

   /* Contrasting 0 -> 1 -> 0 churn: repeatedly put the sole BO into an empty
    * cache and immediately fetch it back before idle_trim scans. The empty
    * grace window must keep idle_pending armed so wakeups stay O(1), not O(N). */
   for (unsigned i = 0; i < 200; i++) {
      agx_bo_unreference(&dev, bo);
      bo = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "churn");
      CHECK(bo != NULL);
      os_time_sleep(500);
   }

   const uint64_t wakes = p_atomic_read(&dev.bo_cache.idle_wakes) - wakes_before;
   const uint64_t scans = p_atomic_read(&dev.bo_cache.idle_scans) - scans_before;
   CHECK(scans >= 1);
   CHECK(wakes <= 2);
   CHECK(scans <= 2);
   CHECK(p_atomic_read(&dev.bo_cache.idle_pending));

   agx_bo_unreference(&dev, bo);
   agx_bo_cache_stop_idle_trim(&dev);
   finish_device(&dev);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);
#endif
}

int
main(void)
{
   test_dontneed_runs_with_both_locks_unlocked();
   test_private_unreference_skips_bo_map_lock();
   test_advise_retry_batch_stale_and_overflow();
   test_evict_all_locks_bo_map_only_when_nonempty();
   test_idle_trim_empty_start_and_bo_map_lock_discipline();
   test_idle_trim_oscillating_empty_churn();
   test_concurrent_multithread_stress();

   printf("agx bo cache locks: ok\n");
   return 0;
}
