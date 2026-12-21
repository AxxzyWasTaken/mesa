/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_bo.h"
#include "agx_device.h"
#include "pool.h"

#define KIB (1024ull)
#define MIB (1024ull * 1024ull)

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct mock_bo_state {
   uint32_t next_handle;
   unsigned alloc_calls;
   unsigned free_calls;
   unsigned dontneed_calls;
   unsigned willneed_calls;
   bool madvise_retain;
};

static struct mock_bo_state mock;

static struct agx_bo *
mock_alloc(struct agx_device *dev, size_t size, size_t align,
           enum agx_bo_flags flags, struct agx_va *va)
{
   __atomic_fetch_add(&mock.alloc_calls, 1, __ATOMIC_RELAXED);
   const uint32_t handle =
      __atomic_add_fetch(&mock.next_handle, 1, __ATOMIC_RELAXED);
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
   return bo;
}

static void
mock_free(struct agx_device *dev, uint32_t handle)
{
   __atomic_fetch_add(&mock.free_calls, 1, __ATOMIC_RELAXED);
}

static int
mock_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
             bool *retained)
{
   if (dontneed) {
      __atomic_fetch_add(&mock.dontneed_calls, 1, __ATOMIC_RELAXED);
      *retained = true;
   } else {
      __atomic_fetch_add(&mock.willneed_calls, 1, __ATOMIC_RELAXED);
      *retained = mock.madvise_retain;
   }
   return 0;
}

static void
init_dev(struct agx_device *dev)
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

   dev->ops.bo_alloc = mock_alloc;
   dev->ops.bo_free = mock_free;
   dev->ops.bo_madvise = mock_madvise;
}

static void
finish_dev(struct agx_device *dev)
{
   agx_bo_cache_evict_all(dev);
   CHECK(dev->bo_cache.size == 0);
   util_sparse_array_finish(&dev->bo_map);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->bo_map_lock);
   simple_mtx_destroy(&dev->bo_mmap_lock);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
}

/* Ping-pong mixed sizes in the same power-of-two bucket: freeing the larger
 * BO last puts it at the LIFO head, so naive first-fit steals the larger BO
 * for the smaller request and misses on the subsequent larger request.
 * Bounded best-fit must hit 100% after warmup with zero oversized stealing. */
static void
test_same_bucket_mixed_size_pingpong(void)
{
   struct agx_device dev;
   init_dev(&dev);

   const size_t small_sz = 64 * KIB;
   const size_t large_sz = 96 * KIB;
   const unsigned iters = 200;

   for (unsigned i = 0; i < iters; ++i) {
      struct agx_bo *s = agx_bo_create(&dev, small_sz, AIL_PAGESIZE, 0, "s");
      struct agx_bo *l = agx_bo_create(&dev, large_sz, AIL_PAGESIZE, 0, "l");
      CHECK(s && l);
      CHECK(s->size == small_sz);
      CHECK(l->size == large_sz);
      /* Free small then large -> large sits at bucket LIFO head. */
      agx_bo_unreference(&dev, s);
      agx_bo_unreference(&dev, l);
   }

   unsigned allocs_2sz = __atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST);
   CHECK(allocs_2sz == 2);
   fprintf(stderr,
           "[bo-cache-bestfit] 64K/96K pingpong x%u: allocs=%u\n",
           iters, allocs_2sz);

   /* Same behavior for multi-MiB attachments within the 1.25x tight band. */
   __atomic_store_n(&mock.alloc_calls, 0, __ATOMIC_SEQ_CST);
   const size_t rt_a = 16 * MIB;
   const size_t rt_b = 20 * MIB;
   for (unsigned i = 0; i < 50; ++i) {
      struct agx_bo *a = agx_bo_create(&dev, rt_a, AIL_PAGESIZE, 0, "rta");
      struct agx_bo *b = agx_bo_create(&dev, rt_b, AIL_PAGESIZE, 0, "rtb");
      CHECK(a && b);
      CHECK(a->size == rt_a);
      CHECK(b->size == rt_b);
      agx_bo_unreference(&dev, a);
      agx_bo_unreference(&dev, b);
   }
   unsigned allocs_rt = __atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST);
   CHECK(allocs_rt == 2);
   fprintf(stderr,
           "[bo-cache-bestfit] 16M/20M pingpong x50: allocs=%u\n", allocs_rt);

   /* 4-size same-bucket rotation (64/80/96/112 KiB): exact fit with 4 allocs. */
   agx_bo_cache_evict_all(&dev);
   __atomic_store_n(&mock.alloc_calls, 0, __ATOMIC_SEQ_CST);
   const size_t sz4[4] = {64 * KIB, 80 * KIB, 96 * KIB, 112 * KIB};
   for (unsigned i = 0; i < 50; ++i) {
      struct agx_bo *bos[4];
      for (unsigned j = 0; j < 4; ++j) {
         bos[j] = agx_bo_create(&dev, sz4[j], AIL_PAGESIZE, 0, "m4");
         CHECK(bos[j] && bos[j]->size == sz4[j]);
      }
      for (unsigned j = 0; j < 4; ++j)
         agx_bo_unreference(&dev, bos[j]);
   }
   unsigned allocs_4sz = __atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST);
   CHECK(allocs_4sz == 4);
   fprintf(stderr,
           "[bo-cache-bestfit] 64K/80K/96K/112K rotation x50: allocs=%u\n",
           allocs_4sz);

   finish_dev(&dev);
}

/* Warm non-purgeable BOs in the same bucket must be preferred over an aged
 * purgeable BO sitting closer to the head, avoiding GEM_MADVISE(WILLNEED). */
static void
test_prefer_warm_over_purgeable_tighter_or_earlier(void)
{
   struct agx_device dev;
   init_dev(&dev);

   struct agx_bo *warm = agx_bo_create(&dev, 80 * KIB, AIL_PAGESIZE, 0, "warm");
   struct agx_bo *cold = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "cold");
   CHECK(warm && cold);
   const uint32_t warm_h = warm->handle;
   const uint32_t cold_h = cold->handle;

   /* Put warm first, then cold; mark cold purgeable directly so cold sits
    * ahead of warm in the same bucket. */
   agx_bo_unreference(&dev, warm);
   agx_bo_unreference(&dev, cold);
   simple_mtx_lock(&dev.bo_cache.lock);
   cold->purgeable = true;
   simple_mtx_unlock(&dev.bo_cache.lock);

   struct agx_bo *got = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "req");
   CHECK(got && got->handle == warm_h);
   CHECK(__atomic_load_n(&mock.willneed_calls, __ATOMIC_SEQ_CST) == 0);

   /* Next 64 KiB request reclaims cold via WILLNEED. */
   struct agx_bo *got2 = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "req2");
   CHECK(got2 && got2->handle == cold_h);
   CHECK(__atomic_load_n(&mock.willneed_calls, __ATOMIC_SEQ_CST) == 1);

   agx_bo_unreference(&dev, got);
   agx_bo_unreference(&dev, got2);
   finish_dev(&dev);
}

/* Exact-size ties must keep LIFO warmth order. */
static void
test_exact_fit_preserves_lifo_order(void)
{
   struct agx_device dev;
   init_dev(&dev);

   struct agx_bo *a = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "a");
   struct agx_bo *b = agx_bo_create(&dev, 80 * KIB, AIL_PAGESIZE, 0, "b");
   struct agx_bo *c = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "c");
   CHECK(a && b && c);
   const uint32_t ha = a->handle;
   const uint32_t hc = c->handle;

   agx_bo_unreference(&dev, a);
   agx_bo_unreference(&dev, c);
   agx_bo_unreference(&dev, b);

   struct agx_bo *g1 = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "g1");
   struct agx_bo *g2 = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "g2");
   CHECK(g1 && g2);
   CHECK(g1->handle == hc);
   CHECK(g2->handle == ha);

   agx_bo_unreference(&dev, g1);
   agx_bo_unreference(&dev, g2);
   finish_dev(&dev);
}

/* Search limit must only bound refinement after a fit is found, never skip a
 * valid larger entry sitting behind > AGX_BO_CACHE_SEARCH_LIMIT smaller
 * entries in the same bucket. */
static void
test_deep_bucket_still_finds_larger_entry(void)
{
   struct agx_device dev;
   init_dev(&dev);

   struct agx_bo *big = agx_bo_create(&dev, 96 * KIB, AIL_PAGESIZE, 0, "big");
   CHECK(big != NULL);
   const uint32_t big_h = big->handle;
   agx_bo_unreference(&dev, big);

   struct agx_bo *smalls[40];
   for (unsigned i = 0; i < ARRAY_SIZE(smalls); ++i) {
      smalls[i] = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "small");
      CHECK(smalls[i] != NULL);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(smalls); ++i)
      agx_bo_unreference(&dev, smalls[i]);

   unsigned allocs_before = __atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST);
   struct agx_bo *got = agx_bo_create(&dev, 96 * KIB, AIL_PAGESIZE, 0, "want_big");
   CHECK(got && got->handle == big_h);
   CHECK(__atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST) == allocs_before);

   agx_bo_unreference(&dev, got);
   finish_dev(&dev);
}

struct mt_worker_arg {
   struct agx_device *dev;
   pthread_barrier_t *barrier;
   unsigned iters;
};

static void *
mt_mixed_worker(void *p)
{
   struct mt_worker_arg *a = p;
   pthread_barrier_wait(a->barrier);
   for (unsigned i = 0; i < a->iters; ++i) {
      struct agx_bo *b0 = agx_bo_create(a->dev, 64 * KIB, AIL_PAGESIZE, 0, "m0");
      struct agx_bo *b1 = agx_bo_create(a->dev, 80 * KIB, AIL_PAGESIZE, 0, "m1");
      struct agx_bo *b2 = agx_bo_create(a->dev, 96 * KIB, AIL_PAGESIZE, 0, "m2");
      CHECK(b0 && b1 && b2);
      CHECK(b0->size >= 64 * KIB && b1->size >= 80 * KIB && b2->size >= 96 * KIB);
      agx_bo_unreference(a->dev, b0);
      agx_bo_unreference(a->dev, b1);
      agx_bo_unreference(a->dev, b2);
   }
   return NULL;
}

/* Concurrent 4-thread mixed-size requests in a primed deep bucket must stay
 * race-free and incur zero new kernel allocations. */
static void
test_concurrent_mixed_size_deep_bucket(void)
{
   struct agx_device dev;
   init_dev(&dev);

   struct agx_bo *primed[48];
   for (unsigned i = 0; i < 16; ++i)
      primed[i] = agx_bo_create(&dev, 64 * KIB, AIL_PAGESIZE, 0, "p64");
   for (unsigned i = 0; i < 16; ++i)
      primed[16 + i] = agx_bo_create(&dev, 80 * KIB, AIL_PAGESIZE, 0, "p80");
   for (unsigned i = 0; i < 16; ++i)
      primed[32 + i] = agx_bo_create(&dev, 96 * KIB, AIL_PAGESIZE, 0, "p96");
   for (unsigned i = 0; i < ARRAY_SIZE(primed); ++i) {
      CHECK(primed[i] != NULL);
      agx_bo_unreference(&dev, primed[i]);
   }

   __atomic_store_n(&mock.alloc_calls, 0, __ATOMIC_SEQ_CST);
   pthread_t threads[4];
   struct mt_worker_arg args[4];
   pthread_barrier_t barrier;
   pthread_barrier_init(&barrier, NULL, ARRAY_SIZE(threads));
   for (unsigned t = 0; t < ARRAY_SIZE(threads); ++t) {
      args[t] = (struct mt_worker_arg){
         .dev = &dev,
         .barrier = &barrier,
         .iters = 500,
      };
      CHECK(pthread_create(&threads[t], NULL, mt_mixed_worker, &args[t]) == 0);
   }
   for (unsigned t = 0; t < ARRAY_SIZE(threads); ++t)
      CHECK(pthread_join(threads[t], NULL) == 0);
   pthread_barrier_destroy(&barrier);

   CHECK(__atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST) == 0);
   finish_dev(&dev);
}

static struct agx_bo *
mock_pool_alloc(struct agx_device *dev, size_t size, size_t align,
                enum agx_bo_flags flags, struct agx_va *va)
{
   struct agx_bo *bo = mock_alloc(dev, size, align, flags, va);
   if (!bo)
      return NULL;

   const uint64_t effective_align =
      align > AIL_PAGESIZE ? align : (uint64_t)AIL_PAGESIZE;
   bo->va = agx_va_alloc(dev, size, effective_align, AGX_VA_LOW, 0);
   CHECK(bo->va != NULL);
   return bo;
}

static void
mock_pool_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
               size_t length)
{
   (void)dev;
   (void)fixed_addr;
   bo->_map_size = length ? length : bo->size;
   bo->_map = calloc(1, bo->_map_size);
   CHECK(bo->_map != NULL);
}

static void
mock_pool_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static int
mock_pool_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
               uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

/* Oversized or fallback pool allocations must not strand a roomier active slab
 * when the fresh BO has less remaining space than the current transient BO. */
static void
test_pool_retains_roomier_slab(void)
{
   struct agx_device dev;
   init_dev(&dev);
   dev.guard_size = AIL_PAGESIZE;
   dev.ops.bo_alloc = mock_pool_alloc;
   dev.ops.bo_mmap = mock_pool_mmap;
   dev.ops.bo_munmap = mock_pool_munmap;
   dev.ops.bo_bind = mock_pool_bind;
   util_vma_heap_init(&dev.main_heap, UINT64_C(0x10004000),
                      UINT64_C(0x40000000));

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-retain-slab", 0, false);

   /* 1) Small allocation creates initial 32 KiB slab (32704 B free). */
   struct agx_bo *bo1 = NULL;
   struct agx_ptr p1 = agx_pool_alloc_aligned_with_bo(&pool, 64, 64, &bo1);
   CHECK(bo1 != NULL && p1.cpu != NULL && p1.gpu != 0 && !pool.failed);
   CHECK(bo1->size == AGX_POOL_INITIAL_SLAB_SIZE);
   CHECK(__atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST) == 1);
   memset(p1.cpu, 0x5a, 64);

   /* 2) Fallback 48 KiB allocation uses the 64 KiB next_slab_size, leaving
    *    16 KiB trailing in bo_big (< 32704 B free in bo1). Pool must keep bo1
    *    active while still advancing next_slab_size (64 -> 128 KiB). */
   struct agx_bo *bo_big = NULL;
   struct agx_ptr p_big =
      agx_pool_alloc_aligned_with_bo(&pool, 48 * KIB, 64, &bo_big);
   CHECK(bo_big != NULL && bo_big != bo1 && p_big.cpu != NULL && !pool.failed);
   CHECK(bo_big->size == AGX_POOL_INITIAL_SLAB_SIZE * 2);
   CHECK(__atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST) == 2);
   memset(p_big.cpu, 0xa5, 48 * KIB);

   CHECK(pool.transient_bo == bo1);
   CHECK(pool.transient_offset == 64);
   CHECK(pool.next_slab_size == AGX_POOL_INITIAL_SLAB_SIZE * 4);

   /* 3) Follow-up 8 KiB allocation + 200 steady-state 64 B fast-path allocations
    *    must reuse bo1 with ZERO additional BO allocations. */
   struct agx_bo *bo_reuse = NULL;
   struct agx_ptr p_reuse =
      agx_pool_alloc_aligned_with_bo(&pool, 8 * KIB, 64, &bo_reuse);
   CHECK(bo_reuse == bo1 && p_reuse.gpu == p1.gpu + 64 && !pool.failed);

   uint64_t prev_gpu = p_reuse.gpu + 8 * KIB;
   for (unsigned i = 0; i < 200; ++i) {
      struct agx_bo *b = NULL;
      struct agx_ptr p = agx_pool_alloc_aligned_with_bo(&pool, 64, 64, &b);
      CHECK(b == bo1 && p.gpu == prev_gpu && !pool.failed);
      prev_gpu += 64;
   }
   CHECK(__atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST) == 2);

   /* Verify neither live allocation was corrupted. */
   for (unsigned i = 0; i < 64; ++i)
      CHECK(((const uint8_t *)p1.cpu)[i] == 0x5a);
   CHECK(((const uint8_t *)p_big.cpu)[0] == 0xa5);
   CHECK(((const uint8_t *)p_big.cpu)[48 * KIB - 1] == 0xa5);

   /* 4) Contrasting case: when the current slab is nearly full (1 KiB left)
    *    and a 300 KiB allocation gets a 304 KiB page-aligned BO (4 KiB free),
    *    the fresh BO is roomier so the pool switches to it and reuses its tail. */
   size_t fill_sz = (bo1->size - pool.transient_offset) - 1024;
   struct agx_bo *bo_fill = NULL;
   struct agx_ptr p_fill =
      agx_pool_alloc_aligned_with_bo(&pool, fill_sz, 16, &bo_fill);
   CHECK(bo_fill == bo1 && p_fill.gpu != 0 && !pool.failed);
   CHECK(bo1->size - pool.transient_offset == 1024);

   struct agx_bo *bo_big2 = NULL;
   struct agx_ptr p_big2 =
      agx_pool_alloc_aligned_with_bo(&pool, 300 * KIB, 16, &bo_big2);
   CHECK(bo_big2 != NULL && bo_big2 != bo1 && !pool.failed);
   CHECK(pool.transient_bo == bo_big2);
   CHECK(__atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST) == 3);

   struct agx_bo *bo_tail = NULL;
   struct agx_ptr p_tail =
      agx_pool_alloc_aligned_with_bo(&pool, 2 * KIB, 16, &bo_tail);
   CHECK(bo_tail == bo_big2 && p_tail.gpu == p_big2.gpu + 300 * KIB);
   CHECK(__atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST) == 3);

   agx_pool_cleanup(&pool);
   finish_dev(&dev);
   util_vma_heap_finish(&dev.main_heap);
}

/* Regression test: keeping a roomier initial slab must still advance
 * next_slab_size so a run of 100 x 40 KiB allocations grows to 128/256 KiB
 * slabs (19 BOs) instead of allocating a fresh 64 KiB BO every time (101 BOs). */
static void
test_pool_medium_run_grows_slabs(void)
{
   struct agx_device dev;
   init_dev(&dev);
   dev.guard_size = AIL_PAGESIZE;
   dev.ops.bo_alloc = mock_pool_alloc;
   dev.ops.bo_mmap = mock_pool_mmap;
   dev.ops.bo_munmap = mock_pool_munmap;
   dev.ops.bo_bind = mock_pool_bind;
   util_vma_heap_init(&dev.main_heap, UINT64_C(0x10004000),
                      UINT64_C(0x40000000));

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-medium-run", 0, false);

   struct agx_bo *bo1 = NULL;
   struct agx_ptr p1 = agx_pool_alloc_aligned_with_bo(&pool, 64, 64, &bo1);
   CHECK(bo1 != NULL && p1.cpu != NULL && p1.gpu != 0 && !pool.failed);
   CHECK(__atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST) == 1);

   for (unsigned i = 0; i < 100; ++i) {
      struct agx_bo *bo = NULL;
      struct agx_ptr p =
         agx_pool_alloc_aligned_with_bo(&pool, 40 * KIB, 64, &bo);
      CHECK(bo != NULL && p.cpu != NULL && p.gpu != 0 && !pool.failed);
   }

   const unsigned bo_count =
      util_dynarray_num_elements(&pool.bos, struct agx_bo *);
   const unsigned alloc_calls =
      __atomic_load_n(&mock.alloc_calls, __ATOMIC_SEQ_CST);
   CHECK(bo_count == 19);
   CHECK(bo_count <= 20);
   CHECK(alloc_calls == bo_count);
   CHECK(pool.next_slab_size == AGX_POOL_MAX_SLAB_SIZE);

   agx_pool_cleanup(&pool);
   finish_dev(&dev);
   util_vma_heap_finish(&dev.main_heap);
}

int
main(void)
{
   test_same_bucket_mixed_size_pingpong();
   test_prefer_warm_over_purgeable_tighter_or_earlier();
   test_exact_fit_preserves_lifo_order();
   test_deep_bucket_still_finds_larger_entry();
   test_concurrent_mixed_size_deep_bucket();
   test_pool_retains_roomier_slab();
   test_pool_medium_run_grows_slabs();
   return 0;
}
