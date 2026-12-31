/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Unit tests for Gallium Aurora synchronization and retirement fixes:
 *  - H70: agx_batch_submit() m5_split_prepass attaches a private out_sync to
 *    every split prepass submission and passes the last accepted fence to
 *    agx_retire_failed_submit() on any subsequent dispatch or tail failure,
 *    preventing premature recycling of in-flight batch BOs/pools.
 *  - H71: agx_sync_foreign_access() clones the foreign writer syncobj under
 *    screen->destroy_lock into a private pooled syncobj, unlocks before
 *    blocking, retries libdrm -1/errno==EINTR via agx_syncobj_wait_retry(),
 *    and stays safe under concurrent foreign context destruction.
 *
 * Uses RTLD_NEXT interposition on external libdrm symbols (no intra-TU
 * -Wl,--wrap=), compatible with both GCC and Clang CI.
 */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/lib/agx_chip.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_fence.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,      \
                 #expr);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

enum fence_state {
   FENCE_ABSENT = 0,
   FENCE_PENDING,
   FENCE_COMPLETE,
};

struct tracked_fence {
   uint32_t handle;
   enum fence_state state;
   bool live;
   bool is_dispatch0;
   bool is_foreign_clone;
};

static pthread_mutex_t mock_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mock_cond = PTHREAD_COND_INITIALIZER;
static struct tracked_fence fences[1024];
static unsigned fence_count;
static uint32_t next_handle = 100;

/* H70 test state */
static struct {
   bool active;
   unsigned fail_on_call;      /* 1-indexed submit call to fail */
   int fail_errno;
   bool fail_writes_signaled_out;
   bool fail_wait;
   unsigned submit_calls;
   unsigned blocking_waits_on_d0;
   uint32_t d0_syncobj;
   struct agx_device *dev;
   struct agx_bo *probe;
   struct agx_bo *during_wait;
   size_t probe_size;
   enum agx_bo_flags probe_flags;
} h70;

/* H71 test state */
static struct {
   bool active;
   struct agx_screen *screen;
   uint32_t foreign_handle;
   uint32_t transferred_dst;
   unsigned transfer_calls;
   bool fail_transfer;
   unsigned eintr_remaining;
   bool use_libdrm_errno;
   unsigned wait_calls;
   bool lock_was_free_during_wait;
   bool lock_was_held_during_wait;
   /* Concurrent destroy race coordination */
   bool race_destroy;
   bool in_wait;
   bool destroy_finished;
   bool saw_destroyed_transfer_src;
} h71;

static struct tracked_fence *
find_fence_locked(uint32_t handle)
{
   for (unsigned i = 0; i < fence_count; ++i) {
      if (fences[i].live && fences[i].handle == handle)
         return &fences[i];
   }
   return NULL;
}

static struct tracked_fence *
ensure_fence_locked(uint32_t handle)
{
   struct tracked_fence *f = find_fence_locked(handle);
   if (f)
      return f;
   CHECK(fence_count < ARRAY_SIZE(fences));
   f = &fences[fence_count++];
   memset(f, 0, sizeof(*f));
   f->handle = handle;
   f->state = FENCE_ABSENT;
   f->live = true;
   return f;
}

int
drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   pthread_mutex_lock(&mock_lock);
   uint32_t h = next_handle++;
   struct tracked_fence *f = ensure_fence_locked(h);
   f->state = (flags & DRM_SYNCOBJ_CREATE_SIGNALED) ? FENCE_COMPLETE
                                                    : FENCE_ABSENT;
   pthread_mutex_unlock(&mock_lock);
   *handle = h;
   return 0;
}

int
drmSyncobjReset(int fd, const uint32_t *handles, uint32_t count)
{
   pthread_mutex_lock(&mock_lock);
   for (uint32_t i = 0; i < count; ++i) {
      struct tracked_fence *f = find_fence_locked(handles[i]);
      if (f) {
         f->state = FENCE_ABSENT;
         f->is_dispatch0 = false;
         f->is_foreign_clone = false;
      }
   }
   pthread_mutex_unlock(&mock_lock);
   return 0;
}

int
drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t count)
{
   pthread_mutex_lock(&mock_lock);
   for (uint32_t i = 0; i < count; ++i) {
      struct tracked_fence *f = find_fence_locked(handles[i]);
      if (f)
         f->state = FENCE_COMPLETE;
   }
   pthread_mutex_unlock(&mock_lock);
   return 0;
}

int
drmSyncobjDestroy(int fd, uint32_t handle)
{
   pthread_mutex_lock(&mock_lock);
   struct tracked_fence *f = find_fence_locked(handle);
   if (f) {
      /* Must never destroy a pending dispatch-0 fence or cloned wait fence
       * before waiting for it (unless quarantined at exit). */
      if (h70.active && f->is_dispatch0)
         CHECK(f->state != FENCE_PENDING);
      if (h71.active && f->is_foreign_clone)
         CHECK(f->state != FENCE_PENDING);
      f->live = false;
   }
   pthread_mutex_unlock(&mock_lock);
   return 0;
}

int
drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                   uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
   if (h71.active && dst_point == 0 && src_point == 0 &&
       src_handle == h71.foreign_handle) {
      pthread_mutex_lock(&mock_lock);
      h71.transfer_calls++;
      struct tracked_fence *src = find_fence_locked(src_handle);
      if (!src || !src->live) {
         h71.saw_destroyed_transfer_src = true;
         pthread_mutex_unlock(&mock_lock);
         errno = ENOENT;
         return -1;
      }
      if (h71.fail_transfer) {
         pthread_mutex_unlock(&mock_lock);
         errno = ENOMEM;
         return -1;
      }
      struct tracked_fence *dst = ensure_fence_locked(dst_handle);
      dst->state = src->state;
      dst->is_foreign_clone = true;
      h71.transferred_dst = dst_handle;
      pthread_mutex_unlock(&mock_lock);
      return 0;
   }
   int (*real_transfer)(int, uint32_t, uint64_t, uint32_t, uint64_t, uint32_t) =
      dlsym(RTLD_NEXT, "drmSyncobjTransfer");
   CHECK(real_transfer);
   return real_transfer(fd, dst_handle, dst_point, src_handle, src_point, flags);
}

int
drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
               unsigned flags, uint32_t *first_signaled)
{
   /* H70 wait interception */
   if (h70.active && count == 1) {
      pthread_mutex_lock(&mock_lock);
      struct tracked_fence *f = find_fence_locked(handles[0]);
      if (f && f->handle >= 100) {
         if (f->state == FENCE_ABSENT) {
            pthread_mutex_unlock(&mock_lock);
            errno = EINVAL;
            return -1;
         }
         if (f->state == FENCE_PENDING) {
            if (timeout == 0) {
               pthread_mutex_unlock(&mock_lock);
               errno = ETIME;
               return -1;
            }
            CHECK(timeout == INT64_MAX);
            if (f->is_dispatch0) {
               h70.blocking_waits_on_d0++;
               /* Probe BO must still be held by the batch (not yet recycled
                * into the BO cache) while dispatch 0 is in flight! */
               CHECK(h70.probe && h70.probe->refcnt == 1);
               pthread_mutex_unlock(&mock_lock);
               if (!h70.during_wait) {
                  h70.during_wait = agx_bo_create(
                     h70.dev, h70.probe_size, 0x4000, h70.probe_flags,
                     "H70 alloc during prepass wait");
                  CHECK(h70.during_wait && h70.during_wait != h70.probe);
               }
               pthread_mutex_lock(&mock_lock);
            }
            if (h70.fail_wait) {
               pthread_mutex_unlock(&mock_lock);
               errno = EIO;
               return -1;
            }
            f->state = FENCE_COMPLETE;
         }
         pthread_mutex_unlock(&mock_lock);
         if (first_signaled)
            *first_signaled = 0;
         return 0;
      }
      pthread_mutex_unlock(&mock_lock);
   }

   /* H71 wait interception */
   if (h71.active && count == 1 &&
       (handles[0] == h71.transferred_dst || handles[0] == h71.foreign_handle)) {
      /* Check whether screen->destroy_lock is held during the wait without
       * deadlocking (trylock succeeds iff no reader/writer holds it). */
      const int trylock_ret =
         pthread_rwlock_trywrlock(&h71.screen->destroy_lock.rwlock);
      if (trylock_ret == 0) {
         pthread_rwlock_unlock(&h71.screen->destroy_lock.rwlock);
         h71.lock_was_free_during_wait = true;
      } else {
         h71.lock_was_held_during_wait = true;
      }

      pthread_mutex_lock(&mock_lock);
      h71.wait_calls++;

      if (h71.race_destroy) {
         h71.in_wait = true;
         pthread_cond_broadcast(&mock_cond);
         while (!h71.destroy_finished)
            pthread_cond_wait(&mock_cond, &mock_lock);
      }

      if (h71.eintr_remaining > 0) {
         h71.eintr_remaining--;
         const bool libdrm = h71.use_libdrm_errno;
         pthread_mutex_unlock(&mock_lock);
         if (libdrm) {
            errno = EINTR;
            return -1;
         }
         return -EINTR;
      }

      struct tracked_fence *f = find_fence_locked(handles[0]);
      CHECK(f && f->live);
      f->state = FENCE_COMPLETE;
      pthread_mutex_unlock(&mock_lock);
      if (first_signaled)
         *first_signaled = 0;
      return 0;
   }

   int (*real_wait)(int, uint32_t *, unsigned, int64_t, unsigned, uint32_t *) =
      dlsym(RTLD_NEXT, "drmSyncobjWait");
   CHECK(real_wait);
   return real_wait(fd, handles, count, timeout, flags, first_signaled);
}

static int
h70_mock_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                struct agx_submit_virt *virt)
{
   h70.submit_calls++;
   const struct drm_asahi_sync *out =
      (const void *)((uintptr_t)submit->syncs +
                     submit->in_sync_count * sizeof(*out));

   if (h70.submit_calls == 1) {
      /* First split prepass dispatch: must carry a private out_sync_count == 1
       * and stay PENDING (asynchronous queue). */
      CHECK(submit->out_sync_count == 1);
      CHECK(out[0].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(out[0].handle >= 100);
      pthread_mutex_lock(&mock_lock);
      struct tracked_fence *f = ensure_fence_locked(out[0].handle);
      f->state = FENCE_PENDING;
      f->is_dispatch0 = true;
      h70.d0_syncobj = out[0].handle;
      pthread_mutex_unlock(&mock_lock);
      return 0;
   }

   if (h70.submit_calls == h70.fail_on_call) {
      /* On a failing second prepass dispatch, ensure its out_sync is distinct
       * from dispatch 0's syncobj (ping-pong) so a signaled error fence here
       * cannot clobber dispatch 0's pending fence. */
      if (submit->out_sync_count == 1) {
         CHECK(out[0].handle != h70.d0_syncobj);
         if (h70.fail_writes_signaled_out) {
            pthread_mutex_lock(&mock_lock);
            struct tracked_fence *f = ensure_fence_locked(out[0].handle);
            f->state = FENCE_COMPLETE;
            pthread_mutex_unlock(&mock_lock);
         }
      }
      errno = h70.fail_errno;
      return -1;
   }

   /* Any intermediate accepted prepass dispatch stays pending too. */
   if (submit->out_sync_count == 1) {
      pthread_mutex_lock(&mock_lock);
      struct tracked_fence *f = ensure_fence_locked(out[0].handle);
      f->state = FENCE_PENDING;
      f->is_dispatch0 = true;
      h70.d0_syncobj = out[0].handle;
      pthread_mutex_unlock(&mock_lock);
   }
   return 0;
}

static void
run_h70_case(struct pipe_screen *screen, unsigned num_dispatches,
             bool with_render, unsigned fail_on_call, int fail_errno,
             bool fail_writes_signaled_out, bool fail_wait)
{
   struct agx_device *dev = agx_device(screen);
   int (*orig_submit)(struct agx_device *, struct drm_asahi_submit *,
                      struct agx_submit_virt *) = dev->ops.submit;
   dev->ops.submit = h70_mock_submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   memset(&h70, 0, sizeof(h70));
   h70.active = true;
   h70.dev = dev;
   h70.fail_on_call = fail_on_call;
   h70.fail_errno = fail_errno;
   h70.fail_writes_signaled_out = fail_writes_signaled_out;
   h70.fail_wait = fail_wait;
   h70.probe_size = 8 * 1024 * 1024;
   h70.probe_flags = AGX_BO_READONLY | AGX_BO_WRITEBACK;

   struct agx_batch *batch = with_render ? agx_get_batch(ctx)
                                         : agx_get_compute_batch(ctx);
   CHECK(batch);
   if (!batch->cdm.bo)
      batch->cdm = agx_encoder_allocate(batch, dev);
   CHECK(batch->cdm.bo);

   h70.probe = agx_bo_create(dev, h70.probe_size, 0x4000, h70.probe_flags,
                             "H70 probe BO");
   CHECK(h70.probe);
   agx_batch_add_bo(batch, h70.probe);
   agx_bo_unreference(dev, h70.probe);
   CHECK(h70.probe->refcnt == 1);

   for (unsigned i = 0; i < num_dispatches; ++i) {
      struct agx_cdm_dispatch d = {
         .start = i * 32,
         .end = (i + 1) * 32,
         .trace_mode = AGX_CDM_MODE_DIRECT,
      };
      util_dynarray_append(&batch->cdm_dispatch, d);
   }
   ctx->batch = NULL;

   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, batch, &c, with_render ? &r : NULL);

   CHECK(h70.submit_calls == fail_on_call);
   CHECK(h70.d0_syncobj != 0);
   CHECK(h70.blocking_waits_on_d0 == 1);
   CHECK(h70.during_wait != NULL && h70.during_wait != h70.probe);

   if (fail_wait) {
      /* Inconclusive wait must quarantine the batch and keep probe out of
       * the BO cache. */
      CHECK(batch->submit_quarantined);
      CHECK(ctx->submit_quarantined);
      CHECK(ctx->any_faults);
      struct agx_bo *after = agx_bo_create(dev, h70.probe_size, 0x4000,
                                           h70.probe_flags,
                                           "H70 after quarantine");
      CHECK(after && after != h70.probe);
      agx_bo_unreference(dev, after);
      agx_bo_unreference(dev, h70.during_wait);
      /* Reset quarantined flags so this test process can keep running. */
      p_atomic_set(&agx_screen(screen)->submit_quarantined, false);
   } else {
      CHECK(!batch->submit_quarantined);
      if (fail_errno == 524)
         CHECK(!ctx->any_faults);
      else
         CHECK(ctx->any_faults);
      /* Now that dispatch 0 completed and retired, probe is safely back in the
       * BO cache. */
      agx_bo_unreference(dev, h70.during_wait);
   }

   h70.active = false;
   dev->ops.submit = orig_submit;
   pctx->destroy(pctx);
}

static void
test_h70_m5_split_prepass_failure_retirement(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const bool m5_split =
      agx_chip_m5_paths(dev->chip) && !agx_m5_render_resources(dev);
   if (!m5_split)
      return;

   /* 1. Dispatch 0 accepted -> Dispatch 1 fails with EIO (including when
    * failing Dispatch 1 writes a signaled error fence to its own out_sync). */
   run_h70_case(screen, 3, false, 2, EIO, true, false);

   /* 2. Dispatch 0 accepted -> Dispatch 1 refused with ENOTSUPP (524):
    * refusal still must wait for accepted Dispatch 0 before cleanup. */
   run_h70_case(screen, 3, false, 2, 524, false, false);

   /* 3. Dispatch 0 accepted -> Tail render submit fails with EIO. */
   run_h70_case(screen, 1, true, 2, EIO, false, false);

   /* 4. Dispatch 0 accepted -> Tail render refused with ENOTSUPP (524). */
   run_h70_case(screen, 1, true, 2, 524, false, false);

   /* 5. Dispatch 0 accepted -> Tail fails AND waiting on Dispatch 0 fails:
    * batch and probe BO must be quarantined, never recycled. */
   run_h70_case(screen, 1, true, 2, EIO, false, true);
}

static void *
destroy_ctx_thread(void *arg)
{
   struct pipe_context *pctx1 = arg;
   pthread_mutex_lock(&mock_lock);
   while (!h71.in_wait)
      pthread_cond_wait(&mock_cond, &mock_lock);
   pthread_mutex_unlock(&mock_lock);

   /* Destroying ctx1 acquires wrlock(&screen->destroy_lock) and destroys
    * ctx1's batch syncobjs (including foreign_handle). Because ctx2 released
    * destroy_lock after drmSyncobjTransfer(), this must complete without
    * deadlocking while ctx2 is still blocked in drmSyncobjWait()! */
   pctx1->destroy(pctx1);

   pthread_mutex_lock(&mock_lock);
   h71.destroy_finished = true;
   pthread_cond_broadcast(&mock_cond);
   pthread_mutex_unlock(&mock_lock);
   return NULL;
}

static void
test_h71_sync_foreign_access(struct pipe_screen *screen)
{
   struct agx_screen *agx_scr = agx_screen(screen);

   struct pipe_resource templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 1024,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SHADER_BUFFER,
   };

   /* Subtest A: Pooled transfer under rdlock, unlock before blocking wait,
    * retry libdrm -1/errno==EINTR 3 times. */
   {
      struct pipe_context *pctx1 = screen->context_create(screen, NULL, 0);
      struct pipe_context *pctx2 = screen->context_create(screen, NULL, 0);
      CHECK(pctx1 && pctx2);
      struct agx_context *ctx1 = agx_context(pctx1);
      struct pipe_resource *buf = screen->resource_create(screen, &templ);
      CHECK(buf);
      struct agx_resource *rsrc = agx_resource(buf);

      uint32_t foreign_sync = 0;
      CHECK(drmSyncobjCreate(agx_scr->dev.fd, 0, &foreign_sync) == 0);
      pthread_mutex_lock(&mock_lock);
      ensure_fence_locked(foreign_sync)->state = FENCE_PENDING;
      pthread_mutex_unlock(&mock_lock);
      /* Assign a distinct foreign queue id (different from ctx2->queue_id). */
      const uint32_t foreign_queue = 42;
      p_atomic_set(&rsrc->bo->writer, agx_bo_writer(foreign_queue, foreign_sync));

      memset(&h71, 0, sizeof(h71));
      h71.active = true;
      h71.screen = agx_scr;
      h71.foreign_handle = foreign_sync;
      h71.eintr_remaining = 3;
      h71.use_libdrm_errno = true;

      struct pipe_transfer *xfer = NULL;
      void *map = pipe_buffer_map_range(pctx2, buf, 0, 64, PIPE_MAP_READ, &xfer);
      CHECK(map && xfer);
      pipe_buffer_unmap(pctx2, xfer);

      CHECK(h71.transfer_calls == 1);
      CHECK(h71.transferred_dst != 0 && h71.transferred_dst != foreign_sync);
      CHECK(h71.wait_calls == 4); /* 3 EINTR retries + 1 success */
      CHECK(h71.lock_was_free_during_wait);
      CHECK(!h71.lock_was_held_during_wait);
      CHECK(!h71.saw_destroyed_transfer_src);

      h71.active = false;
      p_atomic_set(&rsrc->bo->writer, 0);
      drmSyncobjDestroy(agx_scr->dev.fd, foreign_sync);
      pipe_resource_reference(&buf, NULL);
      (void)ctx1;
      pctx1->destroy(pctx1);
      pctx2->destroy(pctx2);
   }

   /* Subtest B: Transfer failure fallback waits directly under rdlock and
    * still retries both -1/errno==EINTR and -EINTR. */
   {
      struct pipe_context *pctx2 = screen->context_create(screen, NULL, 0);
      CHECK(pctx2);
      struct pipe_resource *buf = screen->resource_create(screen, &templ);
      CHECK(buf);
      struct agx_resource *rsrc = agx_resource(buf);

      uint32_t foreign_sync = 0;
      CHECK(drmSyncobjCreate(agx_scr->dev.fd, 0, &foreign_sync) == 0);
      pthread_mutex_lock(&mock_lock);
      ensure_fence_locked(foreign_sync)->state = FENCE_PENDING;
      pthread_mutex_unlock(&mock_lock);
      p_atomic_set(&rsrc->bo->writer, agx_bo_writer(43, foreign_sync));

      memset(&h71, 0, sizeof(h71));
      h71.active = true;
      h71.screen = agx_scr;
      h71.foreign_handle = foreign_sync;
      h71.fail_transfer = true;
      h71.eintr_remaining = 2;
      h71.use_libdrm_errno = true;

      struct pipe_transfer *xfer = NULL;
      void *map = pipe_buffer_map_range(pctx2, buf, 0, 64, PIPE_MAP_READ, &xfer);
      CHECK(map && xfer);
      pipe_buffer_unmap(pctx2, xfer);

      CHECK(h71.transfer_calls == 1);
      CHECK(h71.wait_calls == 3);
      CHECK(h71.lock_was_held_during_wait);
      CHECK(!h71.lock_was_free_during_wait);

      h71.active = false;
      p_atomic_set(&rsrc->bo->writer, 0);
      drmSyncobjDestroy(agx_scr->dev.fd, foreign_sync);
      pipe_resource_reference(&buf, NULL);
      pctx2->destroy(pctx2);
   }

   /* Subtest C: Concurrent foreign context destroy races while ctx2 blocks in
    * drmSyncobjWait() on the transferred private syncobj. ctx1's destroy
    * destroys ctx1->batches.slots[0].syncobj under wrlock(destroy_lock), which
    * must complete while ctx2 is still in wait and without affecting ctx2's
    * private handle. */
   {
      struct pipe_context *pctx1 = screen->context_create(screen, NULL, 0);
      struct pipe_context *pctx2 = screen->context_create(screen, NULL, 0);
      CHECK(pctx1 && pctx2);
      struct agx_context *ctx1 = agx_context(pctx1);
      struct pipe_resource *buf = screen->resource_create(screen, &templ);
      CHECK(buf);
      struct agx_resource *rsrc = agx_resource(buf);

      uint32_t foreign_sync = 0;
      CHECK(drmSyncobjCreate(agx_scr->dev.fd, 0, &foreign_sync) == 0);
      ctx1->batches.slots[0].syncobj = foreign_sync;
      pthread_mutex_lock(&mock_lock);
      ensure_fence_locked(foreign_sync)->state = FENCE_PENDING;
      pthread_mutex_unlock(&mock_lock);
      p_atomic_set(&rsrc->bo->writer, agx_bo_writer(44, foreign_sync));

      memset(&h71, 0, sizeof(h71));
      h71.active = true;
      h71.screen = agx_scr;
      h71.foreign_handle = foreign_sync;
      h71.eintr_remaining = 1;
      h71.use_libdrm_errno = true;
      h71.race_destroy = true;

      pthread_t thr;
      CHECK(pthread_create(&thr, NULL, destroy_ctx_thread, pctx1) == 0);

      struct pipe_transfer *xfer = NULL;
      void *map = pipe_buffer_map_range(pctx2, buf, 0, 64, PIPE_MAP_READ, &xfer);
      CHECK(map && xfer);
      pipe_buffer_unmap(pctx2, xfer);

      CHECK(pthread_join(thr, NULL) == 0);
      CHECK(h71.destroy_finished);
      CHECK(h71.transfer_calls == 1);
      CHECK(h71.wait_calls == 2);
      CHECK(h71.lock_was_free_during_wait);
      CHECK(!h71.saw_destroyed_transfer_src);

      h71.active = false;
      p_atomic_set(&rsrc->bo->writer, 0);
      pipe_resource_reference(&buf, NULL);
      pctx2->destroy(pctx2);
   }
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   test_h70_m5_split_prepass_failure_retirement(screen);
   test_h71_sync_foreign_access(screen);

   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
