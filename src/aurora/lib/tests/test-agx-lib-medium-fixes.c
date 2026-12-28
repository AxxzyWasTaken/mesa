/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for aurora/lib and libagx fixes:
 * - M22 (lib half): agx_bo_make_shared() transactional prime_fd publication
 *   and release/acquire ordering with agx_bo_is_shared().
 * - M23: error-path agx_bo_free() bo_map_lock discipline (agx_bo_alloc,
 *   agx_bo_import_host_ptr, agx_aurora_v2_bo_alloc), agxdecode_track_alloc()
 *   ordering/locking after VA assignment, and agx_bo_dump_all_periodic()
 *   locking + NULL bo->label handling.
 * - M24: agx_cleanup_partial_device() VM_DESTROY cleanup, agx_close_device()
 *   vdrm_device_close() + mutex teardown, and agxdecode_destroy_context()
 *   mmap_array cleanup.
 * - M25: 64-bit byte offset arithmetic in libagx_copy_image_offset[_pow2]()
 *   for >= 4 GiB linear copies and 8x MSAA resolves.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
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
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_precompiled.h"
#include "compiler/spirv/nir_spirv.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/aurora_drm.h"
#include "drm-uapi/dma-buf.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "agx_bo.h"
#include "agx_compile.h"
#include "agx_device.h"
#include "agx_device_aurora.h"
#include "agx_pack.h"
#include "decode.h"
#include "libagx_shaders.h"
#include "vdrm.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
         abort();                                                              \
      }                                                                        \
   } while (0)

/*
 * External libdrm interposition via RTLD_NEXT (no intra-TU --wrap).
 */
static struct {
   bool active;
   uint32_t next_handle;
   int dmabuf_backing_fd;
   int sync_export_ret;
   int sync_import_ret;
   int gem_create_ret;
   int gem_userptr_ret;
   int vm_bind_ret;
   bool vm_status_supported;
   int32_t vm_status_err;
   unsigned gem_close_calls;
   unsigned sync_export_calls;
   unsigned sync_import_calls;
} drm_mock;

extern const agx_device_ops_t agx_device_drm_ops;

__attribute__((visibility("default"))) int
drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags, int *prime_fd)
{
   if (!drm_mock.active) {
      int (*next)(int, uint32_t, uint32_t, int *) =
         dlsym(RTLD_NEXT, "drmPrimeHandleToFD");
      return next(fd, handle, flags, prime_fd);
   }
   (void)fd;
   (void)handle;
   (void)flags;
   int dup_fd = os_dupfd_cloexec(drm_mock.dmabuf_backing_fd);
   if (dup_fd < 0)
      return -1;
   *prime_fd = dup_fd;
   return 0;
}

__attribute__((visibility("default"))) int
drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   if (!drm_mock.active) {
      int (*next)(int, uint32_t, int *) =
         dlsym(RTLD_NEXT, "drmSyncobjExportSyncFile");
      return next(fd, handle, sync_file_fd);
   }
   (void)fd;
   CHECK(handle != 0);
   drm_mock.sync_export_calls++;
   if (drm_mock.sync_export_ret) {
      errno = -drm_mock.sync_export_ret;
      return drm_mock.sync_export_ret;
   }
   int sfd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(sfd >= 0);
   *sync_file_fd = sfd;
   return 0;
}

__attribute__((visibility("default"))) int
drmIoctl(int fd, unsigned long request, void *arg)
{
   if (!drm_mock.active) {
      int (*next)(int, unsigned long, void *) = dlsym(RTLD_NEXT, "drmIoctl");
      return next(fd, request, arg);
   }
   (void)fd;

   if (request == DMA_BUF_IOCTL_IMPORT_SYNC_FILE) {
      drm_mock.sync_import_calls++;
      if (drm_mock.sync_import_ret) {
         errno = -drm_mock.sync_import_ret;
         return -1;
      }
      return 0;
   }

   if (request == DRM_IOCTL_ASAHI_GEM_CREATE) {
      if (drm_mock.gem_create_ret) {
         errno = -drm_mock.gem_create_ret;
         return -1;
      }
      struct drm_asahi_gem_create *gc = arg;
      gc->handle = ++drm_mock.next_handle;
      return 0;
   }

   if (request == DRM_IOCTL_ASAHI_GEM_USERPTR) {
      if (drm_mock.gem_userptr_ret) {
         errno = -drm_mock.gem_userptr_ret;
         return -1;
      }
      struct drm_asahi_gem_userptr *u = arg;
      u->handle = ++drm_mock.next_handle;
      return 0;
   }

   if (request == DRM_IOCTL_ASAHI_VM_BIND) {
      if (drm_mock.vm_bind_ret) {
         errno = -drm_mock.vm_bind_ret;
         return -1;
      }
      return 0;
   }

   if (request == DRM_IOCTL_ASAHI_GET_PARAMS) {
      struct drm_asahi_get_params *gp = arg;
      if (gp->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS &&
          drm_mock.vm_status_supported) {
         struct drm_asahi_vm_status *st =
            (struct drm_asahi_vm_status *)(uintptr_t)gp->pointer;
         st->error = drm_mock.vm_status_err;
         return 0;
      }
      errno = EINVAL;
      return -1;
   }

   if (request == DRM_IOCTL_GEM_CLOSE) {
      drm_mock.gem_close_calls++;
      return 0;
   }

   errno = ENOTTY;
   return -1;
}

static void
init_base_device(struct agx_device *dev, uint64_t heap_size)
{
   memset(dev, 0, sizeof(*dev));
   dev->fd = -1;
   dev->vm_id = 1;
   dev->guard_size = AIL_PAGESIZE;
   dev->sparse_ro_offset = heap_size;
   dev->main_heap_base = UINT64_C(0x2000000000);
   dev->main_heap_size = heap_size;
   dev->shader_base = UINT64_C(0x1000000000);
   dev->agxdecode = agxdecode_new_context(dev->shader_base);
   CHECK(dev->agxdecode != NULL);

   util_sparse_array_init(&dev->bo_map, sizeof(struct agx_bo), 64);
   simple_mtx_init(&dev->bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev->bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->vma_lock, mtx_plain);
   simple_mtx_init(&dev->usc_vma_lock, mtx_plain);

   list_inithead(&dev->bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->bo_cache.buckets); ++i)
      list_inithead(&dev->bo_cache.buckets[i]);

   util_vma_heap_init(&dev->main_heap, dev->main_heap_base, heap_size);
   util_vma_heap_init(&dev->usc_heap, dev->shader_base, UINT64_C(0x100000000));
}

static void
fini_base_device(struct agx_device *dev)
{
   agx_bo_cache_evict_all(dev);
   util_sparse_array_finish(&dev->bo_map);
   agxdecode_destroy_context(dev->agxdecode);
   dev->agxdecode = NULL;
   util_vma_heap_finish(&dev->main_heap);
   util_vma_heap_finish(&dev->usc_heap);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->bo_map_lock);
   simple_mtx_destroy(&dev->bo_mmap_lock);
}

/* -------------------------------------------------------------------------
 * M22 (lib half): agx_bo_make_shared() transactional rollback & rel/acq
 * ------------------------------------------------------------------------- */
struct shared_reader_state {
   struct agx_bo *current_bo;
   int32_t generation;
   int32_t done_count;
   int32_t stop;
   int32_t bad_prime_fd;
};

static int
shared_reader_fn(void *arg)
{
   struct shared_reader_state *s = arg;
   int32_t seen_gen = 0;

   while (!p_atomic_read(&s->stop)) {
      int32_t gen = p_atomic_read(&s->generation);
      if (gen == seen_gen) {
         thrd_yield();
         continue;
      }

      struct agx_bo *bo = s->current_bo;
      while (!p_atomic_read(&s->stop)) {
         if (agx_bo_is_shared(bo)) {
            if (bo->prime_fd < 0)
               p_atomic_inc(&s->bad_prime_fd);
            break;
         }
      }
      seen_gen = gen;
      p_atomic_inc(&s->done_count);
   }
   return 0;
}

static void
test_m22_make_shared_atomic_and_rollback(void)
{
   struct agx_device dev;
   init_base_device(&dev, UINT64_C(1) << 30);
   dev.ops = agx_device_drm_ops;

   FILE *backing = tmpfile();
   CHECK(backing != NULL);
   CHECK(ftruncate(fileno(backing), AIL_PAGESIZE) == 0);

   memset(&drm_mock, 0, sizeof(drm_mock));
   drm_mock.active = true;
   drm_mock.dmabuf_backing_fd = fileno(backing);

   struct agx_bo *bo =
      agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_BO_SHAREABLE, "m22");
   CHECK(bo != NULL);
   CHECK(bo->prime_fd == -1 && !agx_bo_is_shared(bo));

   /* Pending writer: syncobj export failure must keep prime_fd == -1 and
    * AGX_BO_SHARED unset. */
   p_atomic_set(&bo->writer, agx_bo_writer(7, 99));
   drm_mock.sync_export_ret = -ENOENT;
   CHECK(!agx_bo_make_shared(&dev, bo));
   CHECK(errno == ENOENT);
   CHECK(bo->prime_fd == -1);
   CHECK(!agx_bo_is_shared(bo));
   CHECK(drm_mock.sync_export_calls == 1);

   /* Sync file import failure must also leave prime_fd == -1 and unset. */
   drm_mock.sync_export_ret = 0;
   drm_mock.sync_import_ret = -EINVAL;
   CHECK(!agx_bo_make_shared(&dev, bo));
   CHECK(errno == EINVAL);
   CHECK(bo->prime_fd == -1);
   CHECK(!agx_bo_is_shared(bo));
   CHECK(drm_mock.sync_import_calls == 1);

   /* Retry succeeds and publishes prime_fd + AGX_BO_SHARED. */
   drm_mock.sync_import_ret = 0;
   CHECK(agx_bo_make_shared(&dev, bo));
   CHECK(agx_bo_is_shared(bo));
   CHECK(bo->prime_fd >= 0);

   p_atomic_set(&bo->writer, 0);
   agx_bo_unreference(&dev, bo);

   /* Multithreaded release/acquire stress: readers polling agx_bo_is_shared()
    * must never observe prime_fd < 0 once AGX_BO_SHARED becomes visible. */
   struct shared_reader_state rs = {0};
   thrd_t readers[2];
   for (unsigned i = 0; i < ARRAY_SIZE(readers); ++i)
      CHECK(thrd_create(&readers[i], shared_reader_fn, &rs) == thrd_success);

   for (unsigned iter = 0; iter < 200; ++iter) {
      struct agx_bo *b = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                       AGX_BO_SHAREABLE, "m22-race");
      CHECK(b != NULL);
      p_atomic_set(&rs.done_count, 0);
      rs.current_bo = b;
      p_atomic_set(&rs.generation, (int32_t)(iter + 1));

      CHECK(agx_bo_make_shared(&dev, b));
      CHECK(agx_bo_is_shared(b) && b->prime_fd >= 0);

      while (p_atomic_read(&rs.done_count) < (int32_t)ARRAY_SIZE(readers))
         thrd_yield();
      agx_bo_unreference(&dev, b);
   }

   p_atomic_set(&rs.stop, 1);
   for (unsigned i = 0; i < ARRAY_SIZE(readers); ++i)
      thrd_join(readers[i], NULL);

   CHECK(p_atomic_read(&rs.bad_prime_fd) == 0);

   drm_mock.active = false;
   fclose(backing);
   fini_base_device(&dev);
}

/* -------------------------------------------------------------------------
 * M23: Error-path agx_bo_free() locking, agxdecode_track_alloc() after VA,
 *      and agx_bo_dump_all_periodic() locking + NULL bo->label.
 * ------------------------------------------------------------------------- */
static struct {
   bool assert_bo_map_locked;
   unsigned free_calls;
   uint32_t last_freed_handle;
} m23_free_state;

static void
m23_checked_bo_free(struct agx_device *dev, uint32_t handle)
{
   /* simple_mtx_assert_locked() checks nothing in NDEBUG builds. */
   if (m23_free_state.assert_bo_map_locked)
      CHECK(p_atomic_read(&dev->bo_map_lock.val) != 0);
   m23_free_state.free_calls++;
   m23_free_state.last_freed_handle = handle;
   agx_drm_bo_close(dev, handle);
}

static int
m23_aurora_v2_mock_ioctl(int fd, unsigned long req, void *arg, void *user)
{
   (void)fd;
   int *bind_ret = user;
   if (req == DRM_IOCTL_AURORA_GEM_CREATE) {
      struct drm_aurora_gem_create *gc = arg;
      gc->handle = ++drm_mock.next_handle;
      return 0;
   }
   if (req == DRM_IOCTL_AURORA_VM_BIND) {
      if (*bind_ret) {
         errno = -*bind_ret;
         return -1;
      }
      return 0;
   }
   errno = ENOTTY;
   return -1;
}

static void
test_m23_error_path_bo_free_and_host_ptr_decode(void)
{
   /* 1. agx_bo_alloc() VA exhaustion and bind failure. */
   struct agx_device dev;
   init_base_device(&dev, 4 * AIL_PAGESIZE);
   dev.ops = agx_device_drm_ops;
   dev.ops.bo_free = m23_checked_bo_free;
   dev.params.features = DRM_ASAHI_FEATURE_USERPTR;

   memset(&drm_mock, 0, sizeof(drm_mock));
   drm_mock.active = true;
   memset(&m23_free_state, 0, sizeof(m23_free_state));

   /* VA alloc failure: larger than the 4-page heap. agx_bo_create() tries
    * bo_alloc() once, evicts the cache, and retries once (2 closes total). */
   m23_free_state.assert_bo_map_locked = false;
   struct agx_bo *bo =
      agx_bo_create(&dev, 8 * AIL_PAGESIZE, AIL_PAGESIZE, 0, "too-big");
   CHECK(bo == NULL && errno == ENOSPC);
   CHECK(m23_free_state.free_calls == 2);
   uint32_t failed_h = m23_free_state.last_freed_handle;
   CHECK(failed_h != 0);
   CHECK(agx_lookup_bo(&dev, failed_h)->size == 0);

   /* Bind failure in agx_bo_alloc(): bo_free MUST be called with bo_map_lock
    * held so agx_debug_fault() cannot UAF bo->va. */
   drm_mock.vm_bind_ret = -EIO;
   m23_free_state.assert_bo_map_locked = true;
   bo = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "bind-fail");
   CHECK(bo == NULL);
   CHECK(m23_free_state.free_calls == 4);
   failed_h = m23_free_state.last_freed_handle;
   CHECK(agx_lookup_bo(&dev, failed_h)->size == 0);
   CHECK(agx_lookup_bo(&dev, failed_h)->va == NULL);

   /* 2. agx_bo_import_host_ptr(): VA failure, bind failure, and success with
    * AGX_DBG_TRACE (agxdecode_track_alloc must run AFTER bo->va is assigned). */
   void *host_buf = aligned_alloc(AIL_PAGESIZE, AIL_PAGESIZE);
   CHECK(host_buf != NULL);
   memset(host_buf, 0, AIL_PAGESIZE);
   /* Pack a CDM_STREAM_TERMINATE at the start so agxdecode can decode it. */
   agx_pack(host_buf, CDM_STREAM_TERMINATE, cfg) {}

   dev.debug = AGX_DBG_TRACE;

   /* Host-ptr VA failure (too big for 4-page heap). */
   m23_free_state.assert_bo_map_locked = false;
   bo = agx_bo_import_host_ptr(&dev, host_buf, 8 * AIL_PAGESIZE, AIL_PAGESIZE,
                               AGX_HOST_PTR_WRITABLE);
   CHECK(bo == NULL && errno == ENOMEM);
   CHECK(m23_free_state.free_calls == 5);

   /* Host-ptr bind failure: bo_map_lock MUST be held across agx_bo_free(). */
   drm_mock.vm_bind_ret = -EIO;
   m23_free_state.assert_bo_map_locked = true;
   bo = agx_bo_import_host_ptr(&dev, host_buf, AIL_PAGESIZE, AIL_PAGESIZE,
                               AGX_HOST_PTR_WRITABLE);
   CHECK(bo == NULL);
   CHECK(m23_free_state.free_calls == 6);
   CHECK(agx_lookup_bo(&dev, m23_free_state.last_freed_handle)->size == 0);

   /* Host-ptr success: agxdecode must find the BO by its GPU VA (would fail
    * with "Invalid address" if tracked before bo->va was assigned). */
   drm_mock.vm_bind_ret = 0;
   bo = agx_bo_import_host_ptr(&dev, host_buf, AIL_PAGESIZE, AIL_PAGESIZE,
                               AGX_HOST_PTR_WRITABLE);
   CHECK(bo != NULL && bo->va != NULL);

   /* Decode a 1-command compute cmdbuf pointing at bo->va->addr into a temp
    * dump file and confirm agxdecode resolved the host_ptr BO handle. */
   char dump_tmpl[] = "/tmp/agxdecode-m23-XXXXXX";
   int tmp_fd = mkstemp(dump_tmpl);
   CHECK(tmp_fd >= 0);
   close(tmp_fd);
   unlink(dump_tmpl);
   setenv("AGXDECODE_DUMP_FILE", dump_tmpl, 1);

   struct util_dynarray cmdbuf = UTIL_DYNARRAY_INIT;
   struct drm_asahi_cmd_header hdr = {
      .cmd_type = DRM_ASAHI_CMD_COMPUTE,
      .size = sizeof(struct drm_asahi_cmd_compute),
   };
   struct drm_asahi_cmd_compute comp = {
      .cdm_ctrl_stream_base = bo->va->addr,
      .cdm_ctrl_stream_end = bo->va->addr + 4,
   };
   util_dynarray_append(&cmdbuf, hdr);
   util_dynarray_append(&cmdbuf, comp);

   struct drm_asahi_params_global g13_params = {
      .gpu_generation = 13,
      .gpu_variant = 'G',
      .chip_id = 0x8103,
      .num_clusters_total = 1,
   };
   agxdecode_drm_cmdbuf(dev.agxdecode, &g13_params, &cmdbuf, false);
   agxdecode_close();
   util_dynarray_fini(&cmdbuf);

   char dump_path[1024];
   snprintf(dump_path, sizeof(dump_path), "%s.%ld.0000", dump_tmpl,
            (long)getpid());
   FILE *fp = fopen(dump_path, "r");
   CHECK(fp != NULL);
   char text[4096] = {0};
   size_t nread = fread(text, 1, sizeof(text) - 1, fp);
   fclose(fp);
   unlink(dump_path);
   unsetenv("AGXDECODE_DUMP_FILE");
   CHECK(nread > 0);
   char expected[64];
   snprintf(expected, sizeof(expected), "handle %u", bo->handle);
   CHECK(strstr(text, expected) != NULL);
   CHECK(strstr(text, "Invalid address") == NULL);

   agx_bo_unreference(&dev, bo);
   free(host_buf);
   fini_base_device(&dev);

   /* 3. agx_aurora_v2_bo_alloc(): zero-guard bind failure must hold
    * bo_map_lock across agx_bo_free(). */
   struct agx_device v2dev;
   init_base_device(&v2dev, UINT64_C(1) << 24);
   CHECK(agx_aurora_v2_open_device(&v2dev));
   v2dev.ops = agx_aurora_v2_ops;
   v2dev.ops.bo_free = m23_checked_bo_free;
   v2dev.aurora_v2->info.vm_page_size = AIL_PAGESIZE;
   int v2_bind_ret = -EIO;
   v2dev.aurora_v2->ioctl_fn = m23_aurora_v2_mock_ioctl;
   v2dev.aurora_v2->ioctl_user = &v2_bind_ret;

   m23_free_state.free_calls = 0;
   m23_free_state.assert_bo_map_locked = true;
   /* Provide a zero_bo so agx_va_needs_zero_guard() is true and
    * agx_aurora_v2_bo_alloc() exercises the zero-guard bind failure path. */
   struct agx_bo fake_zero = {.size = AIL_PAGESIZE, .uapi_handle = 1};
   v2dev.zero_bo = &fake_zero;
   bo = agx_bo_create(&v2dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "v2-guard-fail");
   CHECK(bo == NULL);
   CHECK(m23_free_state.free_calls == 2);
   CHECK(agx_lookup_bo(&v2dev, m23_free_state.last_freed_handle)->size == 0);
   v2dev.zero_bo = NULL;

   agx_aurora_v2_close_device(&v2dev);
   fini_base_device(&v2dev);
   drm_mock.active = false;
}

struct dump_create_ctx {
   struct agx_device *dev;
   struct agx_bo *bo;
   int32_t started;
   int32_t done;
};

static int
dump_create_thread_fn(void *arg)
{
   struct dump_create_ctx *c = arg;
   p_atomic_set(&c->started, 1);
   /* NULL label exercises the NULL bo->label guard in agx_bo_dump_all_locked(),
    * and bodump must block until the main thread releases bo_map_lock. */
   c->bo = agx_bo_create(c->dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, NULL);
   p_atomic_set(&c->done, 1);
   return 0;
}

static struct agx_bo *
simple_mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                     enum agx_bo_flags flags, struct agx_va *va)
{
   uint32_t h = ++drm_mock.next_handle;
   struct agx_va *bo_va = va ?: agx_va_alloc(dev, size, align, 0, 0);
   CHECK(bo_va != NULL);

   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, h);
   agx_include_bo_handle(dev, h);
   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = h;
   bo->prime_fd = -1;
   bo->va = bo_va;
   simple_mtx_unlock(&dev->bo_map_lock);
   return bo;
}

static void
simple_mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   (void)handle;
}

static void
test_m23_bo_dump_locking_and_null_label(void)
{
   struct agx_device dev;
   init_base_device(&dev, UINT64_C(1) << 24);
   dev.ops.bo_alloc = simple_mock_bo_alloc;
   dev.ops.bo_free = simple_mock_bo_free;
   dev.debug = AGX_DBG_BODUMP | AGX_DBG_BODUMPVERBOSE;
   memset(&drm_mock, 0, sizeof(drm_mock));

   /* 1. Unlabeled BO dump on create must not assert or segfault. */
   struct agx_bo *bo1 =
      agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, NULL);
   CHECK(bo1 != NULL);
   CHECK(dev.bo_dump_last_time != 0);

   /* 2. Concurrent create with bodump active must wait for bo_map_lock. */
   dev.bo_dump_last_time = 0;
   simple_mtx_lock(&dev.bo_map_lock);
   struct dump_create_ctx dc = {.dev = &dev};
   thrd_t thr;
   CHECK(thrd_create(&thr, dump_create_thread_fn, &dc) == thrd_success);
   while (!p_atomic_read(&dc.started))
      thrd_yield();
   os_time_sleep(5000);
   CHECK(!p_atomic_read(&dc.done));
   simple_mtx_unlock(&dev.bo_map_lock);
   thrd_join(thr, NULL);
   CHECK(p_atomic_read(&dc.done) == 1 && dc.bo != NULL);

   /* 3. Unref of both private and shareable BOs with bodump forced must not
    * self-deadlock on bo_map_lock. */
   struct agx_bo *bo_shared = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                            AGX_BO_SHAREABLE, NULL);
   CHECK(bo_shared != NULL);
   dev.bo_dump_last_time = 0;
   agx_bo_unreference(&dev, bo_shared);
   CHECK(dev.bo_dump_last_time != 0);

   dev.bo_dump_last_time = 0;
   agx_bo_unreference(&dev, dc.bo);
   CHECK(dev.bo_dump_last_time != 0);

   dev.bo_dump_last_time = 0;
   agx_bo_unreference(&dev, bo1);

   fini_base_device(&dev);
}

/* -------------------------------------------------------------------------
 * M24: agx_cleanup_partial_device() VM_DESTROY, agx_close_device() vdrm +
 *      mutex destruction, and agxdecode_destroy_context() mmap_array free.
 * ------------------------------------------------------------------------- */
static struct {
   bool fail_bo_alloc;
   unsigned vm_create_calls;
   unsigned vm_destroy_calls;
   uint32_t destroyed_vm_id;
   unsigned vdrm_close_calls;
   bool vdrm_close_saw_open_fd;
   struct agx_device *vdrm_dev;
   uint32_t next_handle;
} m24_state;

static ssize_t
m24_get_params(struct agx_device *dev, void *buf, size_t size)
{
   (void)dev;
   struct drm_asahi_params_global p = {
      .gpu_generation = 13,
      .gpu_variant = 'G',
      .chip_id = 0x8103,
      .num_clusters_total = 1,
      .num_dies = 1,
      .vm_start = UINT64_C(0x1100000000),
      .vm_end = UINT64_C(0x3f800000000),
      .vm_kernel_min_size = UINT64_C(0x800000000),
      .command_timestamp_frequency_hz = 24000000,
   };
   size_t n = MIN2(size, sizeof(p));
   memcpy(buf, &p, n);
   return (ssize_t)n;
}

static int
m24_simple_ioctl(struct agx_device *dev, unsigned cmd, void *req)
{
   (void)dev;
   if (cmd == DRM_IOCTL_ASAHI_VM_CREATE) {
      struct drm_asahi_vm_create *c = req;
      m24_state.vm_create_calls++;
      c->vm_id = 42;
      return 0;
   }
   if (cmd == DRM_IOCTL_ASAHI_VM_DESTROY) {
      struct drm_asahi_vm_destroy *d = req;
      m24_state.vm_destroy_calls++;
      m24_state.destroyed_vm_id = d->vm_id;
      return 0;
   }
   return 0;
}

static struct agx_bo *
m24_bo_alloc(struct agx_device *dev, size_t size, size_t align,
             enum agx_bo_flags flags, struct agx_va *va)
{
   if (m24_state.fail_bo_alloc) {
      agx_va_free(dev, va, false);
      errno = ENOMEM;
      return NULL;
   }
   uint32_t h = ++m24_state.next_handle;
   struct agx_va *bo_va = va ?: agx_va_alloc(dev, size, align, 0, 0);
   CHECK(bo_va != NULL);

   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, h);
   agx_include_bo_handle(dev, h);
   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = h;
   bo->prime_fd = -1;
   bo->va = bo_va;
   simple_mtx_unlock(&dev->bo_map_lock);
   return bo;
}

static int
m24_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
            uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

static void
m24_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
            size_t length)
{
   (void)dev;
   (void)fixed_addr;
   bo->_map_size = length ?: bo->size;
   bo->_map = calloc(1, bo->_map_size);
}

static void
m24_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
m24_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   (void)handle;
}

static void
m24_mock_vdrm_close(struct vdrm_device *vdev)
{
   (void)vdev;
   m24_state.vdrm_close_calls++;
   m24_state.vdrm_close_saw_open_fd =
      m24_state.vdrm_dev && m24_state.vdrm_dev->fd >= 0;
}

static const struct vdrm_device_funcs m24_vdrm_funcs = {
   .close = m24_mock_vdrm_close,
};

static void
test_m24_teardown_leaks(void)
{
   /* 1. Partial open failure after VM_CREATE must destroy the kernel VM. */
   memset(&m24_state, 0, sizeof(m24_state));
   m24_state.fail_bo_alloc = true;

   struct agx_device dev = {
      .fd = open("/dev/null", O_RDONLY | O_CLOEXEC),
      .ops = {
         .get_params = m24_get_params,
         .simple_ioctl = m24_simple_ioctl,
         .bo_alloc = m24_bo_alloc,
         .bo_bind = m24_bo_bind,
         .bo_mmap = m24_bo_mmap,
         .bo_munmap = m24_bo_munmap,
         .bo_free = m24_bo_free,
      },
   };
   CHECK(dev.fd >= 0);
   CHECK(!agx_open_device(NULL, &dev));
   CHECK(m24_state.vm_create_calls == 1);
   CHECK(m24_state.vm_destroy_calls == 1);
   CHECK(m24_state.destroyed_vm_id == 42);
   CHECK(dev.vm_id == 0);
   CHECK(dev.agxdecode == NULL);
   /* Caller retains fd on failed open. */
   CHECK(dev.fd >= 0);
   close(dev.fd);

   /* 2. Full open + agx_close_device() must close vdrm (while fd is still
    * open), destroy the VM, and destroy all 5 mutexes cleanly. */
   memset(&m24_state, 0, sizeof(m24_state));
   struct agx_device dev2 = {
      .fd = open("/dev/null", O_RDONLY | O_CLOEXEC),
      .ops = {
         .get_params = m24_get_params,
         .simple_ioctl = m24_simple_ioctl,
         .bo_alloc = m24_bo_alloc,
         .bo_bind = m24_bo_bind,
         .bo_mmap = m24_bo_mmap,
         .bo_munmap = m24_bo_munmap,
         .bo_free = m24_bo_free,
      },
   };
   CHECK(dev2.fd >= 0);
   CHECK(agx_open_device(NULL, &dev2));
   CHECK(m24_state.vm_create_calls == 1 && dev2.vm_id == 42);

   struct vdrm_device *fake_vdrm = calloc(1, sizeof(*fake_vdrm));
   CHECK(fake_vdrm != NULL);
   fake_vdrm->funcs = &m24_vdrm_funcs;
   dev2.vdrm = fake_vdrm;
   m24_state.vdrm_dev = &dev2;

   agx_close_device(&dev2);
   CHECK(m24_state.vm_destroy_calls == 1 && m24_state.destroyed_vm_id == 42);
   CHECK(m24_state.vdrm_close_calls == 1);
   CHECK(m24_state.vdrm_close_saw_open_fd);
   CHECK(dev2.vdrm == NULL);
   CHECK(dev2.agxdecode == NULL);
   CHECK(dev2.fd == -1);

   /* 3. agxdecode_destroy_context() frees mmap_array and handles NULL. */
   agxdecode_destroy_context(NULL);
   struct agxdecode_ctx *ctx = agxdecode_new_context(UINT64_C(0x1000000000));
   CHECK(ctx != NULL);
   for (unsigned i = 1; i <= 64; ++i) {
      struct agx_bo dummy = {.handle = i, .size = AIL_PAGESIZE};
      agxdecode_track_alloc(ctx, &dummy);
   }
   agxdecode_destroy_context(ctx);
}

/* -------------------------------------------------------------------------
 * M25: libagx_copy_image_offset[_pow2]() 64-bit byte offsets at >= 4 GiB.
 * ------------------------------------------------------------------------- */
static uint32_t *
read_file_u32(const char *path, size_t *out_bytes)
{
   FILE *fp = fopen(path, "rb");
   CHECK(fp != NULL);
   CHECK(fseek(fp, 0, SEEK_END) == 0);
   long len = ftell(fp);
   CHECK(len > 0 && (len % 4) == 0);
   rewind(fp);
   uint32_t *buf = malloc((size_t)len);
   CHECK(buf != NULL);
   CHECK(fread(buf, 1, (size_t)len, fp) == (size_t)len);
   fclose(fp);
   *out_bytes = (size_t)len;
   return buf;
}

static uint64_t
read_arg_bytes(const void *args_buf, size_t args_size, unsigned offset,
               unsigned byte_size)
{
   CHECK(offset + byte_size <= args_size);
   uint64_t v = 0;
   memcpy(&v, (const uint8_t *)args_buf + offset, byte_size);
   return v;
}

static struct {
   const void *buf;
   size_t size;
} m25_arg_src;

static nir_def *
m25_load_kernel_input(nir_builder *b, unsigned num_components,
                      unsigned bit_size, unsigned offset_B)
{
   CHECK(num_components == 1 && (bit_size == 32 || bit_size == 64));
   uint64_t val =
      read_arg_bytes(m25_arg_src.buf, m25_arg_src.size, offset_B, bit_size / 8);
   return bit_size == 64 ? nir_imm_int64(b, val) : nir_imm_int(b, (uint32_t)val);
}

/* Build a concrete variant of a kernel from libagx.spv using the exact same
 * nir_precompiled_build_variant() path as asahi_clc, substitute constant
 * kernel args and global invocation ID, constant-fold, and return the exact
 * 64-bit load_global and store_global addresses. */
static void
eval_libagx_kernel_addrs(nir_shader *lib, const char *kernel_name,
                         unsigned variant, const void *args_buf,
                         size_t args_size, const uint32_t gid[3],
                         uint64_t *out_load_addr, uint64_t *out_store_addr)
{
   nir_function *target = NULL;
   nir_foreach_function(f, lib) {
      if (f->name && !strcmp(f->name, kernel_name)) {
         target = f;
         break;
      }
   }
   CHECK(target != NULL);

   m25_arg_src.buf = args_buf;
   m25_arg_src.size = args_size;
   const struct nir_precomp_opts opt = {.arg_align_B = 2};
   nir_shader *s = nir_precompiled_build_variant(
      target, MESA_SHADER_COMPUTE, variant, &agx_nir_options, &opt,
      m25_load_kernel_input);
   CHECK(s != NULL);

   nir_link_shader_functions(s, lib);
   NIR_PASS(_, s, nir_inline_functions);
   nir_remove_non_entrypoints(s);

   /* Substitute constant global invocation ID before lowering function_temp
    * variables so cl_global_id's uvec3 compound literal promotes cleanly to
    * SSA instead of spilling into load_scratch/store_scratch. */
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
            b.cursor = nir_before_instr(instr);
            const unsigned bs = intr->def.bit_size;
            const unsigned nc = intr->def.num_components;
            nir_def *comps[4] = {0};
            for (unsigned c = 0; c < nc; ++c)
               comps[c] = nir_imm_intN_t(&b, c < 3 ? gid[c] : 0, bs);
            nir_def *v = nir_vec(&b, comps, nc);
            nir_def_rewrite_uses(&intr->def, v);
            nir_instr_remove(instr);
         } else if (intr->intrinsic ==
                    nir_intrinsic_load_base_global_invocation_id) {
            b.cursor = nir_before_instr(instr);
            nir_def *z =
               nir_imm_zero(&b, intr->def.num_components, intr->def.bit_size);
            nir_def_rewrite_uses(&intr->def, z);
            nir_instr_remove(instr);
         }
      }
   }

   NIR_PASS(_, s, nir_lower_vec3_to_vec4,
            nir_var_shader_temp | nir_var_function_temp | nir_var_mem_shared |
               nir_var_mem_global | nir_var_mem_constant);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, s, nir_opt_deref);
      NIR_PASS(progress, s, nir_split_struct_vars, nir_var_function_temp);
      NIR_PASS(progress, s, nir_lower_var_copies);
      NIR_PASS(progress, s, nir_opt_copy_prop_vars);
      NIR_PASS(progress, s, nir_lower_vars_to_ssa);
      NIR_PASS(progress, s, nir_lower_convert_alu_types, NULL);
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_remove_phis);
      NIR_PASS(progress, s, nir_lower_all_phis_to_scalar);
      NIR_PASS(progress, s, nir_opt_cse);
      nir_opt_peephole_select_options peephole_opts = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, s, nir_opt_peephole_select, &peephole_opts);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_undef);
      NIR_PASS(progress, s, nir_lower_undef_to_zero, NULL);
      NIR_PASS(progress, s, nir_opt_dead_cf);
      NIR_PASS(progress, s, nir_opt_dce);
      NIR_PASS(progress, s, nir_opt_if, 0);
      NIR_PASS(progress, s, nir_opt_shrink_vectors, true);
      NIR_PASS(progress, s, nir_opt_loop_unroll);
   } while (progress);

   NIR_PASS(_, s, nir_remove_dead_derefs);
   NIR_PASS(_, s, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, NULL);
   NIR_PASS(_, s, nir_lower_vars_to_explicit_types,
            nir_var_shader_temp | nir_var_function_temp |
               nir_var_mem_shared | nir_var_mem_global | nir_var_mem_constant,
            glsl_get_cl_type_size_align);
   NIR_PASS(_, s, nir_lower_explicit_io,
            nir_var_shader_temp | nir_var_function_temp |
               nir_var_mem_shared | nir_var_mem_global,
            nir_address_format_62bit_generic);

   do {
      progress = false;
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_dead_cf);
      NIR_PASS(progress, s, nir_opt_dce);
   } while (progress);

   bool found_load = false, found_store = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if ((intr->intrinsic == nir_intrinsic_load_global ||
              intr->intrinsic == nir_intrinsic_load_global_constant) &&
             !found_load) {
            CHECK(nir_src_is_const(intr->src[0]));
            *out_load_addr = nir_src_as_uint(intr->src[0]);
            found_load = true;
         } else if (intr->intrinsic == nir_intrinsic_store_global &&
                    !found_store) {
            CHECK(nir_src_is_const(intr->src[1]));
            *out_store_addr = nir_src_as_uint(intr->src[1]);
            found_store = true;
         }
      }
   }
   CHECK(found_load && found_store);
   ralloc_free(s);
}

static uint32_t
ref_space_bits_7(uint32_t x)
{
   x &= 0x7fu;
   x = (x | (x << 4)) & 0x0f0fu;
   x = (x | (x << 2)) & 0x3333u;
   x = (x | (x << 1)) & 0x5555u;
   return x;
}

static void
test_m25_copy_image_64bit_offsets(const char *spv_path)
{
   glsl_type_singleton_init_or_ref();

   size_t spv_bytes = 0;
   uint32_t *spv = read_file_u32(spv_path, &spv_bytes);

   static const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_OPENCL,
      .shared_addr_format = nir_address_format_62bit_generic,
      .global_addr_format = nir_address_format_62bit_generic,
      .temp_addr_format = nir_address_format_62bit_generic,
      .constant_addr_format = nir_address_format_64bit_global,
      .create_library = true,
      .printf = true,
   };
   nir_shader *lib = spirv_to_nir(spv, spv_bytes / 4, NULL, MESA_SHADER_KERNEL,
                                  "library", &spirv_options, &agx_nir_options);
   CHECK(lib != NULL);
   nir_fixup_is_exported(lib);
   NIR_PASS(_, lib, nir_lower_system_values);
   NIR_PASS(_, lib, nir_lower_calls_to_builtins);
   NIR_PASS(_, lib, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, lib, nir_lower_returns);
   NIR_PASS(_, lib, nir_inline_functions);
   nir_remove_non_exported(lib);

   const uint64_t dst_base = UINT64_C(0x1000000000);
   const uint64_t src_base = UINT64_C(0x2000000000);

   /* Case A: libagx_copy_image linear wide-stride copy with byte offset > 4 GiB. */
   {
      struct libagx_copy_image_args args = {
         .dest = dst_base,
         .src = src_base,
         .dest_slice_stride_B = 0,
         .src_slice_stride_B = 0,
         .width_el = 16384,
         .height_el = 16384,
         .slice_count = 1,
         .dest_x_el = 0,
         .dest_y_el = 0,
         .src_x_el = 0,
         .src_y_el = 0,
         .dest_pitch_B = 524288u, /* 512 KiB/row */
         .src_pitch_B = 524288u,
         .blocksize_B = 16u,
         .dest_tiled = 0u,
         .src_tiled = 0u,
      };
      const uint32_t gid[3] = {3u, 8192u, 0u};
      uint64_t load_addr = 0, store_addr = 0;
      eval_libagx_kernel_addrs(lib, "libagx_copy_image", 5u, &args,
                               sizeof(args), gid, &load_addr, &store_addr);
      const uint64_t expected_off =
         (uint64_t)8192u * 524288u + (uint64_t)3u * 16u; /* 0x1_0000_0030 */
      CHECK(expected_off > UINT32_MAX);
      CHECK(load_addr == src_base + expected_off);
      CHECK(store_addr == dst_base + expected_off);
   }

   /* Case B: libagx_copy_image tiled 16384x16384 with 32-byte elements
    * (8x MSAA / >= 4 GiB surface). */
   {
      struct libagx_copy_image_args args = {
         .dest = dst_base,
         .src = src_base,
         .width_el = 16384,
         .height_el = 16384,
         .slice_count = 1,
         .dest_tiles_per_row = 512u,
         .src_tiles_per_row = 512u,
         .dest_tile_width_log2 = 5u,
         .dest_tile_height_log2 = 5u,
         .src_tile_width_log2 = 5u,
         .src_tile_height_log2 = 5u,
         .blocksize_B = 32u,
         .dest_tiled = 1u,
         .src_tiled = 1u,
      };
      const uint32_t gid[3] = {5u, 16383u, 0u};
      uint64_t load_addr = 0, store_addr = 0;
      eval_libagx_kernel_addrs(lib, "libagx_copy_image", 0u, &args,
                               sizeof(args), gid, &load_addr, &store_addr);
      const uint64_t tile_idx = (uint64_t)(16383u >> 5) * 512u + (5u >> 5);
      const uint64_t morton =
         ref_space_bits_7(5u & 31u) | (ref_space_bits_7(16383u & 31u) << 1);
      const uint64_t expected_off = ((tile_idx << 10) + morton) * 32ull;
      CHECK(expected_off > UINT32_MAX);
      CHECK(load_addr == src_base + expected_off);
      CHECK(store_addr == dst_base + expected_off);
   }

   /* Case C: libagx_resolve_unorm8x4 on 16384x16384 8x MSAA tiled source
    * (8 GiB source surface; 32-bit offset wrapped modulo 4 GiB). */
   {
      struct libagx_resolve_unorm8x4_args args = {
         .dest = dst_base,
         .src = src_base,
         .width_px = 16384u,
         .height_px = 16384u,
         .dest_x_px = 0u,
         .dest_y_px = 0u,
         .src_x_px = 0u,
         .src_y_px = 0u,
         .dest_pitch_B = 16384u * 4u,
         .dest_stride_el = 16384u,
         .src_stride_el = 16384u,
         .dest_tile_width_el = 32u,
         .dest_tile_height_el = 32u,
         .src_tile_width_el = 32u,
         .src_tile_height_el = 32u,
         .sample_count = 8u,
         .dest_tiled = 0u,
         .src_tiled = 1u,
         .resolve_mode = 0u,
      };
      const uint32_t x = 7u, y = 16383u;
      const uint32_t gid[3] = {y * 16384u + x, 0u, 0u};
      uint64_t load_addr = 0, store_addr = 0;
      eval_libagx_kernel_addrs(lib, "libagx_resolve_unorm8x4", 0u, &args,
                               sizeof(args), gid, &load_addr, &store_addr);
      const uint64_t tile_idx = (uint64_t)(y >> 5) * 512u + (x >> 5);
      const uint64_t morton =
         ref_space_bits_7(x & 31u) | (ref_space_bits_7(y & 31u) << 1);
      const uint64_t expected_src_off = ((tile_idx << 10) + morton) * 32ull;
      const uint64_t expected_dst_off = (uint64_t)y * (16384u * 4u) + x * 4u;
      CHECK(expected_src_off > UINT32_MAX);
      CHECK(load_addr == src_base + expected_src_off);
      CHECK(store_addr == dst_base + expected_dst_off);
   }

   /* Verify precompiled G17G/M5 copy and resolve binaries stay scratch-free. */
   static const enum libagx_program progs[] = {
      LIBAGX_COPY_IMAGE_0, LIBAGX_COPY_IMAGE_1, LIBAGX_COPY_IMAGE_2,
      LIBAGX_COPY_IMAGE_3, LIBAGX_COPY_IMAGE_4, LIBAGX_COPY_IMAGE_5,
      LIBAGX_RESOLVE_UNORM8X4,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(progs); ++i) {
      const struct agx_precompiled_kernel_info *info =
         (const void *)libagx_g17g[progs[i]];
      CHECK(info && info->main_size > 0 && info->scratch_size == 0);
   }

   ralloc_free(lib);
   free(spv);
   glsl_type_singleton_decref();
}

int
main(int argc, char **argv)
{
   CHECK(argc == 2);
   test_m22_make_shared_atomic_and_rollback();
   test_m23_error_path_bo_free_and_host_ptr_decode();
   test_m23_bo_dump_locking_and_null_label();
   test_m24_teardown_leaks();
   test_m25_copy_image_64bit_offsets(argv[1]);
   printf("asahi-agx-lib-medium-fixes: ok\n");
   return 0;
}
