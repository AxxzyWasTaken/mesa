/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "c11/threads.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "agx_bo.h"
#include "agx_device.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
         abort();                                                              \
      }                                                                        \
   } while (0)

#define MAX_MOCK_HANDLES 64u

struct mock_kernel_state {
   simple_mtx_t lock;
   bool live_handles[MAX_MOCK_HANDLES + 1];
   uint32_t dmabuf_handle;
   int dmabuf_fd;
   uint32_t alloc_calls;
   uint32_t import_new_handles;
   uint32_t free_calls;
   bool assert_bo_map_locked_on_free;
};

static struct mock_kernel_state kernel;

static uint32_t
kernel_alloc_handle_locked(void)
{
   /* Always pick the lowest free handle (starting at 1) to aggressively
    * exercise handle/slot reuse between GEM_CLOSE and subsequent allocations
    * or imports. */
   for (uint32_t h = 1; h <= MAX_MOCK_HANDLES; ++h) {
      if (!kernel.live_handles[h]) {
         kernel.live_handles[h] = true;
         return h;
      }
   }
   CHECK(!"out of mock GEM handles");
   return 0;
}

int __wrap_drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle);
int __wrap_drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags,
                              int *prime_fd);

int
__wrap_drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle)
{
   (void)fd;
   CHECK(prime_fd >= 0);

   simple_mtx_lock(&kernel.lock);
   if (!kernel.dmabuf_handle) {
      kernel.dmabuf_handle = kernel_alloc_handle_locked();
      p_atomic_inc(&kernel.import_new_handles);
   }
   *handle = kernel.dmabuf_handle;
   simple_mtx_unlock(&kernel.lock);
   return 0;
}

int
__wrap_drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags,
                          int *prime_fd)
{
   (void)fd;
   (void)flags;
   CHECK(handle >= 1 && handle <= MAX_MOCK_HANDLES);

   simple_mtx_lock(&kernel.lock);
   CHECK(kernel.live_handles[handle]);
   kernel.dmabuf_handle = handle;
   const int dup_fd = os_dupfd_cloexec(kernel.dmabuf_fd);
   simple_mtx_unlock(&kernel.lock);

   if (dup_fd < 0)
      return -1;

   *prime_fd = dup_fd;
   return 0;
}

static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, struct agx_va *va)
{
   CHECK(va == NULL);

   simple_mtx_lock(&kernel.lock);
   const uint32_t handle = kernel_alloc_handle_locked();
   simple_mtx_unlock(&kernel.lock);
   p_atomic_inc(&kernel.alloc_calls);

   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   CHECK(!memcmp(bo, &((struct agx_bo){}), sizeof(*bo)));
   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->va = agx_va_alloc(dev, size, align, 0, 0);
   CHECK(bo->va != NULL);
   return bo;
}

static int
mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             uint32_t count)
{
   (void)dev;
   (void)ops;
   CHECK(count >= 1);
   return 0;
}

static void
mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   /* bo_cache.lock must never be held across agx_bo_free(). */
   simple_mtx_lock(&dev->bo_cache.lock);
   simple_mtx_unlock(&dev->bo_cache.lock);

   if (kernel.assert_bo_map_locked_on_free)
      simple_mtx_assert_locked(&dev->bo_map_lock);

   /* Must never close handle 0 or double-close an already freed handle. */
   CHECK(handle >= 1 && handle <= MAX_MOCK_HANDLES);

   simple_mtx_lock(&kernel.lock);
   CHECK(kernel.live_handles[handle]);
   kernel.live_handles[handle] = false;
   if (kernel.dmabuf_handle == handle)
      kernel.dmabuf_handle = 0;
   simple_mtx_unlock(&kernel.lock);

   p_atomic_inc(&kernel.free_calls);
}

static FILE *
init_device(struct agx_device *dev, p_atomic_uint64_t *live_counter,
            p_atomic_uint64_t *cache_counter)
{
   memset(dev, 0, sizeof(*dev));
   memset(&kernel, 0, sizeof(kernel));
   simple_mtx_init(&kernel.lock, mtx_plain);
   kernel.assert_bo_map_locked_on_free = true;

   FILE *backing = tmpfile();
   CHECK(backing != NULL);
   CHECK(ftruncate(fileno(backing), AIL_PAGESIZE) == 0);
   kernel.dmabuf_fd = fileno(backing);

   dev->fd = -1;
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

   dev->live_bo_size_counter = live_counter;
   dev->bo_cache.size_counter = cache_counter;

   dev->ops.bo_alloc = mock_bo_alloc;
   dev->ops.bo_bind = mock_bo_bind;
   dev->ops.bo_free = mock_bo_free;

   return backing;
}

static void
finish_device(struct agx_device *dev, FILE *backing)
{
   agx_bo_cache_evict_all(dev);
   CHECK(dev->bo_cache.size == 0);
   CHECK(list_is_empty(&dev->bo_cache.lru));
   CHECK(kernel.dmabuf_handle == 0);
   CHECK(p_atomic_read(&kernel.free_calls) ==
         p_atomic_read(&kernel.alloc_calls) +
            p_atomic_read(&kernel.import_new_handles));
   for (uint32_t h = 1; h <= MAX_MOCK_HANDLES; ++h)
      CHECK(!kernel.live_handles[h]);

   util_vma_heap_finish(&dev->main_heap);
   util_sparse_array_finish(&dev->bo_map);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->bo_map_lock);
   simple_mtx_destroy(&dev->bo_mmap_lock);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
   simple_mtx_destroy(&kernel.lock);
   fclose(backing);
}

struct unref_ctx {
   struct agx_device *dev;
   struct agx_bo *bo;
   int32_t entered;
   int32_t done;
};

static int
unref_thread_fn(void *arg)
{
   struct unref_ctx *u = arg;
   p_atomic_set(&u->entered, 1);
   agx_bo_unreference(u->dev, u->bo);
   p_atomic_set(&u->done, 1);
   return 0;
}

struct holder_ctx {
   struct agx_device *dev;
   int32_t locked;
   int32_t release;
};

static int
bo_map_lock_holder_fn(void *arg)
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
test_shareable_unref_keeps_refcnt_positive_until_lock(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   FILE *backing = init_device(&dev, &live, &cached);

   /* 1. Last unref of an imported BO must NOT decrement 1 -> 0 before
    * acquiring bo_map_lock. */
   struct agx_bo *bo = agx_bo_import(&dev, kernel.dmabuf_fd);
   CHECK(bo != NULL);
   CHECK(p_atomic_read(&bo->refcnt) == 1);
   CHECK((bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) ==
         (AGX_BO_SHARED | AGX_BO_SHAREABLE));
   CHECK(bo->prime_fd >= 0);

   simple_mtx_lock(&dev.bo_map_lock);

   struct unref_ctx u = {.dev = &dev, .bo = bo};
   thrd_t thr;
   CHECK(thrd_create(&thr, unref_thread_fn, &u) == thrd_success);
   while (!p_atomic_read(&u.entered))
      thrd_yield();
   /* Give the worker time to execute p_atomic_dec_not_one() and block on
    * bo_map_lock. */
   os_time_sleep(5000);

   CHECK(!p_atomic_read(&u.done));
   CHECK(p_atomic_read(&bo->refcnt) == 1);
   CHECK(bo->size == AIL_PAGESIZE);

   simple_mtx_unlock(&dev.bo_map_lock);
   thrd_join(thr, NULL);

   CHECK(p_atomic_read(&u.done) == 1);
   CHECK(p_atomic_read(&kernel.free_calls) == 1);
   CHECK(dev.bo_cache.size == 0);
   CHECK(bo->size == 0 && bo->handle == 0);

   /* 2. If another thread takes a reference under bo_map_lock (as
    * agx_bo_import() does) while an unref is waiting on bo_map_lock, the
    * waiting unref drops 2 -> 1 and must NOT free or cache the BO. */
   bo = agx_bo_import(&dev, kernel.dmabuf_fd);
   CHECK(bo != NULL);
   CHECK(p_atomic_read(&bo->refcnt) == 1);
   const uint32_t frees_before = p_atomic_read(&kernel.free_calls);

   simple_mtx_lock(&dev.bo_map_lock);

   u = (struct unref_ctx){.dev = &dev, .bo = bo};
   CHECK(thrd_create(&thr, unref_thread_fn, &u) == thrd_success);
   while (!p_atomic_read(&u.entered))
      thrd_yield();
   os_time_sleep(5000);

   CHECK(!p_atomic_read(&u.done));
   CHECK(p_atomic_read(&bo->refcnt) == 1);
   /* Simulate concurrent agx_bo_import() acquiring a reference under
    * bo_map_lock. */
   agx_bo_reference(bo);
   CHECK(p_atomic_read(&bo->refcnt) == 2);

   simple_mtx_unlock(&dev.bo_map_lock);
   thrd_join(thr, NULL);

   CHECK(p_atomic_read(&u.done) == 1);
   CHECK(p_atomic_read(&kernel.free_calls) == frees_before);
   CHECK(p_atomic_read(&bo->refcnt) == 1);
   CHECK(bo->size == AIL_PAGESIZE);
   CHECK(bo->prime_fd >= 0);

   agx_bo_unreference(&dev, bo);
   CHECK(p_atomic_read(&kernel.free_calls) == frees_before + 1);

   finish_device(&dev, backing);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);
}

static void
test_shareable_refcnt_gt_one_fast_path(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   FILE *backing = init_device(&dev, &live, &cached);

   struct agx_bo *bo1 = agx_bo_import(&dev, kernel.dmabuf_fd);
   struct agx_bo *bo2 = agx_bo_import(&dev, kernel.dmabuf_fd);
   CHECK(bo1 != NULL && bo2 == bo1);
   CHECK(p_atomic_read(&bo1->refcnt) == 2);

   /* Hold bo_map_lock on another thread: dropping refcnt 2 -> 1 on a shareable
    * BO must complete locklessly via p_atomic_dec_not_one(). */
   struct holder_ctx h = {.dev = &dev};
   thrd_t thr;
   CHECK(thrd_create(&thr, bo_map_lock_holder_fn, &h) == thrd_success);
   while (!p_atomic_read(&h.locked))
      thrd_yield();

   agx_bo_unreference(&dev, bo2);
   CHECK(p_atomic_read(&bo1->refcnt) == 1);

   p_atomic_set(&h.release, 1);
   thrd_join(thr, NULL);

   agx_bo_unreference(&dev, bo1);
   finish_device(&dev, backing);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);
}

static void
test_shared_without_shareable_flag(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   FILE *backing = init_device(&dev, &live, &cached);

   /* Timestamp buffers are allocated with AGX_BO_SHARED without
    * AGX_BO_SHAREABLE. They must still follow the shareable unref path and
    * never enter bo_cache. */
   struct agx_bo *bo = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                     AGX_BO_WRITEBACK | AGX_BO_SHARED, "ts");
   CHECK(bo != NULL);
   CHECK((bo->flags & AGX_BO_SHARED) && !(bo->flags & AGX_BO_SHAREABLE));
   CHECK(p_atomic_read(&bo->refcnt) == 1);

   simple_mtx_lock(&dev.bo_map_lock);

   struct unref_ctx u = {.dev = &dev, .bo = bo};
   thrd_t thr;
   CHECK(thrd_create(&thr, unref_thread_fn, &u) == thrd_success);
   while (!p_atomic_read(&u.entered))
      thrd_yield();
   os_time_sleep(5000);

   CHECK(!p_atomic_read(&u.done));
   CHECK(p_atomic_read(&bo->refcnt) == 1);

   simple_mtx_unlock(&dev.bo_map_lock);
   thrd_join(thr, NULL);

   CHECK(p_atomic_read(&kernel.free_calls) == 1);
   CHECK(dev.bo_cache.size == 0);

   finish_device(&dev, backing);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);
}

static void
test_make_shared_export_import_and_unexported_cache(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   FILE *backing = init_device(&dev, &live, &cached);

   /* 1. Unexported AGX_BO_SHAREABLE BO bypasses bo_cache and frees immediately
    * on last unref; a subsequent AGX_BO_SHAREABLE allocation comes fresh from
    * the kernel. */
   struct agx_bo *bo = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                     AGX_BO_SHAREABLE, "shareable");
   CHECK(bo != NULL);
   agx_bo_unreference(&dev, bo);
   CHECK(dev.bo_cache.size == 0);
   CHECK(p_atomic_read(&kernel.free_calls) == 1);

   const uint32_t allocs_before = p_atomic_read(&kernel.alloc_calls);
   bo = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_SHAREABLE,
                      "fresh-shareable");
   CHECK(bo != NULL);
   CHECK(p_atomic_read(&kernel.alloc_calls) == allocs_before + 1);

   /* 2. Exporting transitions bo to AGX_BO_SHARED; importing the exported fd
    * bumps refcnt on the same BO, and dropping both refs frees it instead of
    * caching it. */
   int exp_fd = agx_bo_export(&dev, bo);
   CHECK(exp_fd >= 0);
   CHECK((bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) ==
         (AGX_BO_SHARED | AGX_BO_SHAREABLE));
   CHECK(bo->prime_fd >= 0);

   struct agx_bo *imp = agx_bo_import(&dev, exp_fd);
   CHECK(imp == bo);
   CHECK(p_atomic_read(&bo->refcnt) == 2);
   close(exp_fd);

   agx_bo_unreference(&dev, imp);
   CHECK(p_atomic_read(&bo->refcnt) == 1);
   CHECK(p_atomic_read(&kernel.free_calls) == 1);

   agx_bo_unreference(&dev, bo);
   CHECK(p_atomic_read(&kernel.free_calls) == 2);
   CHECK(dev.bo_cache.size == 0);

   finish_device(&dev, backing);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);
}

struct aba_worker_ctx {
   struct agx_device *dev;
   unsigned iters;
   int32_t *stop;
};

static int
aba_import_unref_worker_fn(void *arg)
{
   struct aba_worker_ctx *w = arg;
   for (unsigned i = 0; i < w->iters; ++i) {
      struct agx_bo *bo = agx_bo_import(w->dev, kernel.dmabuf_fd);
      CHECK(bo != NULL);
      CHECK(bo->size == AIL_PAGESIZE);
      CHECK(bo->handle >= 1 && bo->handle <= MAX_MOCK_HANDLES);
      CHECK((bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) ==
            (AGX_BO_SHARED | AGX_BO_SHAREABLE));
      CHECK(bo->prime_fd >= 0);
      CHECK(p_atomic_read(&bo->refcnt) >= 1);

      /* Yield occasionally to widen the window between import and unref. */
      if ((i & 7u) == 0)
         thrd_yield();

      agx_bo_unreference(w->dev, bo);
   }
   return 0;
}

static int
aba_private_churn_worker_fn(void *arg)
{
   struct aba_worker_ctx *w = arg;
   unsigned iter = 0;
   while (!p_atomic_read(w->stop)) {
      /* Alternate cacheable and uncacheable private BOs so private allocations
       * continuously compete for recycled handle 1 and exercise bo_cache. */
      const enum agx_bo_flags flags = (iter & 1u) ? AGX_BO_NO_CACHE : 0;
      struct agx_bo *bo =
         agx_bo_create(w->dev, AIL_PAGESIZE, AIL_PAGESIZE, flags, "priv");
      CHECK(bo != NULL);
      CHECK(bo->size == AIL_PAGESIZE);
      CHECK(bo->handle >= 1 && bo->handle <= MAX_MOCK_HANDLES);
      CHECK(bo->prime_fd == -1);
      CHECK(p_atomic_read(&bo->refcnt) == 1);

      agx_bo_unreference(w->dev, bo);

      if ((iter & 31u) == 0) {
         /* Verify bo_cache never contains a zeroed slot or shared BO. */
         simple_mtx_lock(&w->dev->bo_cache.lock);
         list_for_each_entry(struct agx_bo, entry, &w->dev->bo_cache.lru,
                             lru_link) {
            CHECK(entry->size > 0);
            CHECK(entry->handle >= 1 && entry->handle <= MAX_MOCK_HANDLES);
            CHECK(entry->prime_fd == -1);
            CHECK(!(entry->flags & AGX_BO_SHARED));
            CHECK(p_atomic_read(&entry->refcnt) == 0);
         }
         simple_mtx_unlock(&w->dev->bo_cache.lock);
         agx_bo_cache_evict_all(w->dev);
      }
      iter++;
   }
   return 0;
}

static void
test_concurrent_import_unref_aba_stress(void)
{
   const bool fd0_was_open = fcntl(0, F_GETFD) != -1;

   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   FILE *backing = init_device(&dev, &live, &cached);

   enum {
      NR_IMPORTERS = 4,
      NR_PRIV_WORKERS = 2,
      ITERS_PER_IMPORTER = 3000,
   };

   int32_t stop = 0;
   struct aba_worker_ctx imp_ctx[NR_IMPORTERS];
   struct aba_worker_ctx priv_ctx[NR_PRIV_WORKERS];
   thrd_t imp_threads[NR_IMPORTERS];
   thrd_t priv_threads[NR_PRIV_WORKERS];

   const int64_t t0 = os_time_get_nano();

   for (unsigned i = 0; i < NR_PRIV_WORKERS; ++i) {
      priv_ctx[i] = (struct aba_worker_ctx){.dev = &dev, .stop = &stop};
      CHECK(thrd_create(&priv_threads[i], aba_private_churn_worker_fn,
                        &priv_ctx[i]) == thrd_success);
   }
   for (unsigned i = 0; i < NR_IMPORTERS; ++i) {
      imp_ctx[i] = (struct aba_worker_ctx){
         .dev = &dev,
         .iters = ITERS_PER_IMPORTER,
      };
      CHECK(thrd_create(&imp_threads[i], aba_import_unref_worker_fn,
                        &imp_ctx[i]) == thrd_success);
   }

   for (unsigned i = 0; i < NR_IMPORTERS; ++i)
      thrd_join(imp_threads[i], NULL);
   p_atomic_set(&stop, 1);
   for (unsigned i = 0; i < NR_PRIV_WORKERS; ++i)
      thrd_join(priv_threads[i], NULL);

   const int64_t dt_ns = os_time_get_nano() - t0;

   /* Regression check for close(0) from zeroed slot corruption. */
   if (fd0_was_open)
      CHECK(fcntl(0, F_GETFD) != -1);

   const uint32_t fresh_imports = p_atomic_read(&kernel.import_new_handles);
   const uint32_t priv_allocs = p_atomic_read(&kernel.alloc_calls);

   finish_device(&dev, backing);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);

   printf("agx bo import/unref ABA stress: %u import-unref ops in %.2f ms "
          "(fresh_imports=%u priv_allocs=%u)\n",
          NR_IMPORTERS * ITERS_PER_IMPORTER, (double)dt_ns / 1e6,
          fresh_imports, priv_allocs);
}

struct make_shared_race_ctx {
   struct agx_device *dev;
   struct agx_bo *bo;
   int32_t go;
};

static int
make_shared_unref_worker_fn(void *arg)
{
   struct make_shared_race_ctx *c = arg;
   while (!p_atomic_read(&c->go))
      thrd_yield();
   agx_bo_unreference(c->dev, c->bo);
   return 0;
}

static void
test_concurrent_make_shared_and_unref(void)
{
   struct agx_device dev;
   p_atomic_uint64_t live = {0}, cached = {0};
   FILE *backing = init_device(&dev, &live, &cached);

   for (unsigned i = 0; i < 400; ++i) {
      struct agx_bo *bo = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_BO_SHAREABLE, "ms-race");
      CHECK(bo != NULL);
      agx_bo_reference(bo);

      struct make_shared_race_ctx ctx = {.dev = &dev, .bo = bo, .go = 0};
      thrd_t thr;
      CHECK(thrd_create(&thr, make_shared_unref_worker_fn, &ctx) ==
            thrd_success);

      p_atomic_set(&ctx.go, 1);
      CHECK(agx_bo_make_shared(&dev, bo));
      agx_bo_unreference(&dev, bo);
      thrd_join(thr, NULL);

      /* Once exported via agx_bo_make_shared(), the BO must never enter
       * bo_cache when the last reference drops. */
      CHECK(dev.bo_cache.size == 0);
   }

   finish_device(&dev, backing);
   CHECK(p_atomic_read(&live.value) == 0);
   CHECK(p_atomic_read(&cached.value) == 0);
}

int
main(void)
{
   test_shareable_unref_keeps_refcnt_positive_until_lock();
   test_shareable_refcnt_gt_one_fast_path();
   test_shared_without_shareable_flag();
   test_make_shared_export_import_and_unexported_cache();
   test_concurrent_import_unref_aba_stress();
   test_concurrent_make_shared_and_unref();

   printf("agx bo import/unref aba: ok\n");
   return 0;
}
