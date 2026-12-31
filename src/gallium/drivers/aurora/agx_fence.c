/*
 * Based on panfrost/pan_fence.c:
 *
 * Copyright 2022 Amazon.com, Inc. or its affiliates.
 * Copyright 2008 VMware, Inc.
 * Copyright 2014 Broadcom
 * Copyright 2018 Alyssa Rosenzweig
 * Copyright 2019 Collabora, Ltd.
 * Copyright 2012 Rob Clark
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <inttypes.h>
#include <xf86drm.h>
#include <string.h>
#include <unistd.h>

#include "agx_fence.h"
#include "agx_state.h"

#include "util/libsync.h"
#include "util/os_time.h"
#include "util/u_inlines.h"

static int
agx_drm_error(int ret)
{
   if (ret >= 0)
      return 0;
   if (ret == -1)
      return errno ? errno : EIO;
   return -ret;
}

static int
agx_syncobj_wait_eintr(int fd, uint32_t *handles, unsigned count,
                       int64_t timeout, unsigned flags,
                       uint32_t *first_signaled)
{
   int ret;
   do {
      errno = 0;
      ret = drmSyncobjWait(fd, handles, count, timeout, flags, first_signaled);
   } while (ret < 0 && agx_drm_error(ret) == EINTR);
   return ret;
}

static void
agx_fence_mark_context_fault(struct agx_context *ctx)
{
   agx_context_mark_reset(ctx, PIPE_GUILTY_CONTEXT_RESET);
}

int
agx_acquire_submit_syncobj(struct agx_screen *screen, uint32_t *handle)
{
   if (!screen || !handle)
      return -EINVAL;

   const unsigned capacity = ARRAY_SIZE(screen->submit_syncobjs.handles);
   uint32_t *handles = screen->submit_syncobjs.handles;

   simple_mtx_lock(&screen->submit_syncobjs.lock);
   if (screen->submit_syncobjs.returned == capacity) {
      /* An empty output distinguishes failure before publication from a
       * newly published fence. Reset all returned handles before reuse.
       */
      if (drmSyncobjReset(screen->dev.fd, handles, capacity) == 0) {
         screen->submit_syncobjs.ready = capacity;
      } else {
         for (unsigned i = 0; i < capacity; ++i)
            drmSyncobjDestroy(screen->dev.fd, handles[i]);
      }
      screen->submit_syncobjs.returned = 0;
   }

   if (screen->submit_syncobjs.ready) {
      *handle = handles[--screen->submit_syncobjs.ready];
      simple_mtx_unlock(&screen->submit_syncobjs.lock);
      return 0;
   }
   simple_mtx_unlock(&screen->submit_syncobjs.lock);
   return drmSyncobjCreate(screen->dev.fd, 0, handle);
}

void
agx_recycle_submit_syncobj(struct agx_screen *screen, uint32_t handle)
{
   if (!screen || !handle)
      return;

   const unsigned capacity = ARRAY_SIZE(screen->submit_syncobjs.handles);
   simple_mtx_lock(&screen->submit_syncobjs.lock);
   if (screen->submit_syncobjs.ready + screen->submit_syncobjs.returned < capacity) {
      unsigned index = capacity - ++screen->submit_syncobjs.returned;
      screen->submit_syncobjs.handles[index] = handle;
      simple_mtx_unlock(&screen->submit_syncobjs.lock);
      return;
   }
   simple_mtx_unlock(&screen->submit_syncobjs.lock);
   drmSyncobjDestroy(screen->dev.fd, handle);
}

void
agx_fence_reference(struct pipe_screen *pscreen, struct pipe_fence_handle **ptr,
                    struct pipe_fence_handle *fence)
{
   if (!ptr || !pscreen)
      return;

   struct pipe_fence_handle *old = *ptr;
   struct agx_device *dev = agx_device(pscreen);

   if (pipe_reference(old ? &old->reference : NULL,
                      fence ? &fence->reference : NULL)) {
      tc_unflushed_batch_token_reference(&old->tc_token, NULL);
      util_queue_fence_destroy(&old->ready);
      if (old->owns_private_handle && old->syncobj)
         agx_recycle_submit_syncobj(agx_screen(pscreen), old->syncobj);
      else if (old->syncobj)
         drmSyncobjDestroy(dev->fd, old->syncobj);
      free(old);
   }

   *ptr = fence;
}

static bool
agx_fence_wait_ready(struct pipe_context *ctx, struct pipe_fence_handle *fence,
                     uint64_t timeout, int64_t abs_timeout)
{
   if (util_queue_fence_is_signalled(&fence->ready))
      return true;

   if (fence->tc_token && ctx)
      threaded_context_flush(ctx, fence->tc_token, timeout == 0);

   if (!timeout)
      return util_queue_fence_is_signalled(&fence->ready);

   if (timeout == OS_TIMEOUT_INFINITE) {
      util_queue_fence_wait(&fence->ready);
      return true;
   }

   return util_queue_fence_wait_timeout(&fence->ready, abs_timeout);
}

static void
agx_fence_reap_if_idle(struct pipe_screen *pscreen, struct pipe_context *ctx)
{
   struct pipe_context *raw = threaded_context_unwrap_if_idle(ctx);
   if (agx_is_pipe_context(raw) && raw->screen == pscreen)
      agx_reap_completed_batches(agx_context(raw));
}

bool
agx_fence_finish(struct pipe_screen *pscreen, struct pipe_context *ctx,
                 struct pipe_fence_handle *fence, uint64_t timeout)
{
   if (!pscreen || !fence)
      return false;

   struct agx_device *dev = agx_device(pscreen);
   int ret;

   int64_t abs_timeout = os_time_get_absolute_timeout(timeout);
   if (!agx_fence_wait_ready(ctx, fence, timeout, abs_timeout))
      return false;

   /* Preserve pre-TC NULL fence semantics for faulted fences so glClientWaitSync
    * completes instead of timing out forever; the reset is reported on the
    * faulting context itself.
    */
   if (fence->faulted || !fence->syncobj)
      return true;

   if (p_atomic_read(&fence->signaled)) {
      agx_fence_reap_if_idle(pscreen, ctx);
      return true;
   }

   /* When about to block in the kernel waiting for an older fence while the
    * threaded_context driver thread is idle with buffered draws, kick that
    * batch asynchronously before sleeping so the driver thread can encode
    * and submit the next frame's work in parallel with the wait instead of
    * leaving the GPU idle after the waited fence completes. */
   if (timeout != 0 && threaded_context_has_idle_pending_batch(ctx)) {
      ret = agx_syncobj_wait_eintr(dev->fd, &fence->syncobj, 1, 0,
                                   DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
      if (ret == 0) {
         p_atomic_set(&fence->signaled, true);
         agx_fence_reap_if_idle(pscreen, ctx);
         return true;
      }

      const int err = agx_drm_error(ret);
      if (err != ETIME) {
         agx_msg("fence wait failed: %s\n", strerror(err));
         return false;
      }

      threaded_context_flush_if_idle(ctx);
   }

   uint64_t drm_timeout =
      (uint64_t)abs_timeout == OS_TIMEOUT_INFINITE ? INT64_MAX : abs_timeout;

   ret = agx_syncobj_wait_eintr(dev->fd, &fence->syncobj, 1, drm_timeout,
                                DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);

   if (ret < 0) {
      const int err = agx_drm_error(ret);
      if (err != ETIME)
         agx_msg("fence wait failed: %s\n", strerror(err));
      return false;
   }

   p_atomic_set(&fence->signaled, true);
   agx_fence_reap_if_idle(pscreen, ctx);
   return true;
}

int
agx_fence_get_fd(struct pipe_screen *screen, struct pipe_fence_handle *f)
{
   if (!screen || !f)
      return -1;

   struct agx_device *dev = agx_device(screen);
   int fd = -1;

   if (!util_queue_fence_is_signalled(&f->ready))
      util_queue_fence_wait(&f->ready);

   if (f->faulted || !f->syncobj)
      return -1;

   int ret = drmSyncobjExportSyncFile(dev->fd, f->syncobj, &fd);
   if (ret || fd < 0) {
      if (fd >= 0)
         close(fd);
      agx_msg("fence export failed\n");
      return -1;
   }

   return fd;
}

struct pipe_fence_handle *
agx_fence_from_fd(struct agx_context *ctx, int fd, enum pipe_fd_type type)
{
   if (!ctx || !ctx->base.screen || fd < 0)
      return NULL;

   if (type != PIPE_FD_TYPE_NATIVE_SYNC && type != PIPE_FD_TYPE_SYNCOBJ) {
      agx_msg("unsupported fence fd type %d\n", type);
      return NULL;
   }

   struct agx_screen *screen = agx_screen(ctx->base.screen);
   struct agx_device *dev = &screen->dev;
   int ret;

   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   if (!f)
      return NULL;

   if (type == PIPE_FD_TYPE_NATIVE_SYNC) {
      ret = agx_acquire_submit_syncobj(screen, &f->syncobj);
      if (ret) {
         agx_msg("create syncobj failed\n");
         goto err_free_fence;
      }

      ret = drmSyncobjImportSyncFile(dev->fd, f->syncobj, fd);
      if (ret) {
         agx_msg("import syncfile failed\n");
         goto err_recycle_syncobj;
      }
      f->owns_private_handle = true;
   } else {
      ret = drmSyncobjFDToHandle(dev->fd, fd, &f->syncobj);
      if (ret) {
         agx_msg("import syncobj FD failed\n");
         goto err_free_fence;
      }
      f->is_semaphore = true;
   }

   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);

   return f;

err_recycle_syncobj:
   agx_recycle_submit_syncobj(screen, f->syncobj);
err_free_fence:
   free(f);
   return NULL;
}

struct pipe_fence_handle *
agx_semaphore_create(struct pipe_screen *pscreen)
{
   if (!pscreen)
      return NULL;

   struct agx_device *dev = agx_device(pscreen);
   uint32_t syncobj = 0;
   if (drmSyncobjCreate(dev->fd, 0, &syncobj)) {
      agx_msg("create semaphore syncobj failed\n");
      return NULL;
   }

   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   if (!f) {
      drmSyncobjDestroy(dev->fd, syncobj);
      return NULL;
   }

   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);
   f->syncobj = syncobj;
   f->is_semaphore = true;
   return f;
}

static bool
agx_fence_copy_syncobj(struct agx_device *dev, uint32_t dst_syncobj,
                       uint32_t src_syncobj)
{
   int ret = drmSyncobjTransfer(dev->fd, dst_syncobj, 0, src_syncobj, 0, 0);
   if (!ret)
      return true;

   const int err = agx_drm_error(ret);
   if (err != EOPNOTSUPP && err != ENOSYS) {
      agx_msg("syncobj transfer failed: %s\n", strerror(err));
      return false;
   }

   int fd = -1;
   ret = drmSyncobjExportSyncFile(dev->fd, src_syncobj, &fd);
   if (ret || fd < 0) {
      if (fd >= 0)
         close(fd);
      agx_msg("export failed\n");
      return false;
   }

   ret = drmSyncobjImportSyncFile(dev->fd, dst_syncobj, fd);
   close(fd);
   if (ret) {
      agx_msg("import syncfile failed\n");
      return false;
   }

   return true;
}

static bool
agx_fence_copy_ctx_to_syncobj(struct agx_context *ctx, uint32_t dst_syncobj)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   /* Common path with no deferred server-wait fence: copy ctx->syncobj
    * directly without allocating a sync_file. */
   if (ctx->in_sync_fd < 0)
      return agx_fence_copy_syncobj(dev, dst_syncobj, ctx->syncobj);

   int fd = -1;
   int import_fd = -1;
   bool close_import_fd = false;

   /* A fence-only flush or signal can have a server wait that has yet to reach
    * a GPU submission. The exported fence or signaled semaphore must still
    * follow that wait. In particular, Wayland explicit-sync clients use
    * exactly this sequence when forwarding an acquire fence to a release fence
    * without drawing.
    *
    * Poll the last rendering fence before exporting it: when it has already
    * signaled, import ctx->in_sync_fd directly without exporting ctx->syncobj,
    * duping, or merging sync_files. Leave ctx->in_sync_fd intact: a later real
    * submission must wait on it too.
    */
   int ret = agx_syncobj_wait_eintr(dev->fd, &ctx->syncobj, 1, 0,
                                    DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);

   if (ret == 0) {
      import_fd = ctx->in_sync_fd;
   } else if (agx_drm_error(ret) == ETIME) {
      ret = drmSyncobjExportSyncFile(dev->fd, ctx->syncobj, &fd);
      if (ret || fd < 0) {
         if (fd >= 0)
            close(fd);
         agx_msg("export failed\n");
         return false;
      }

      int merged = sync_merge("aurora-fence", fd, ctx->in_sync_fd);
      if (merged >= 0) {
         close(fd);
         import_fd = merged;
         close_import_fd = true;
      } else if (agx_fallback_wait(fd, "fence merge failed") ||
                 agx_fallback_wait(ctx->in_sync_fd, "fence merge failed")) {
         close(fd);
         agx_msg("failed to snapshot pending server wait\n");
         return false;
      } else {
         import_fd = fd;
         close_import_fd = true;
      }
   } else {
      agx_msg("failed to snapshot pending server wait\n");
      return false;
   }

   ret = drmSyncobjImportSyncFile(dev->fd, dst_syncobj, import_fd);
   if (close_import_fd)
      close(import_fd);
   if (ret) {
      agx_msg("import syncfile failed\n");
      return false;
   }

   return true;
}

static bool
agx_fence_snapshot_syncobj(struct agx_context *ctx, struct pipe_fence_handle *f)
{
   if (!ctx || !ctx->base.screen || !f)
      return false;

   struct agx_screen *screen = agx_screen(ctx->base.screen);

   /* A failed submission must not export an earlier rendering success. */
   if (p_atomic_read(&ctx->any_faults))
      return false;

   /* Ensure ctx->syncobj reflects any queued work before snapshotting it. */
   agx_submit_pending(ctx);
   agx_reap_completed_batches(ctx);
   if (p_atomic_read(&ctx->any_faults))
      return false;

   /* The private submit output already contains an immutable snapshot.
    * Further fences on the same batch can snapshot its reusable syncobj. */
   if (ctx->in_sync_fd < 0 && ctx->last_submit_fence) {
      f->syncobj = ctx->last_submit_fence;
      /* Both outputs were attached to the same successful submit.
       * Only its private snapshot may share this batch's completion.
       */
      if (ctx->last_submit_batch) {
         agx_fence_reference(ctx->base.screen,
                             &ctx->last_submit_batch->exported_fence, f);
      } else if (ctx->last_submit_complete) {
         p_atomic_set(&f->signaled, true);
      }
      ctx->last_submit_batch = NULL;
      ctx->last_submit_fence = 0;
      return true;
   }

   uint32_t syncobj = 0;
   if (agx_acquire_submit_syncobj(screen, &syncobj)) {
      agx_msg("create syncobj failed\n");
      return false;
   }

   if (!agx_fence_copy_ctx_to_syncobj(ctx, syncobj)) {
      agx_recycle_submit_syncobj(screen, syncobj);
      return false;
   }

   f->syncobj = syncobj;
   return true;
}

struct pipe_fence_handle *
agx_fence_create(struct agx_context *ctx)
{
   if (!ctx || !ctx->base.screen)
      return NULL;

   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   if (!f)
      return NULL;

   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);
   if (!agx_fence_snapshot_syncobj(ctx, f)) {
      util_queue_fence_destroy(&f->ready);
      free(f);
      return NULL;
   }

   f->owns_private_handle = true;
   return f;
}

struct pipe_fence_handle *
agx_fence_create_unflushed(struct pipe_context *pctx,
                           struct tc_unflushed_batch_token *token)
{
   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   if (!f)
      return NULL;

   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);
   util_queue_fence_reset(&f->ready);
   tc_unflushed_batch_token_reference(&f->tc_token, token);
   return f;
}

void
agx_fence_populate(struct agx_context *ctx, struct pipe_fence_handle *f)
{
   if (!f)
      return;

   if (ctx && agx_fence_snapshot_syncobj(ctx, f)) {
      f->owns_private_handle = true;
   } else {
      f->faulted = true;
   }

   util_queue_fence_signal(&f->ready);
}

void
agx_create_fence_fd(struct pipe_context *pctx,
                    struct pipe_fence_handle **pfence, int fd,
                    enum pipe_fd_type type)
{
   if (!pfence)
      return;

   if (!pctx) {
      *pfence = NULL;
      return;
   }

   *pfence = agx_fence_from_fd(agx_context(pctx), fd, type);
}

void
agx_fence_server_sync(struct pipe_context *pctx, struct pipe_fence_handle *f,
                      uint64_t value)
{
   if (!pctx || !pctx->screen || !f)
      return;

   struct agx_device *dev = agx_device(pctx->screen);
   struct agx_context *ctx = agx_context(pctx);
   int fd = -1, ret;

   agx_finish_late_resolve(ctx);

   if (value) {
      agx_msg("unsupported non-zero server-wait fence value %" PRIu64 "\n",
              value);
      agx_fence_mark_context_fault(ctx);
      return;
   }

   if (!util_queue_fence_is_signalled(&f->ready))
      util_queue_fence_wait(&f->ready);

   /* Preserve pre-TC NULL fence semantics: server-waiting on a faulted fence
    * is a no-op and must not mark an innocent waiting context as faulted.
    */
   if (f->faulted || !f->syncobj)
      return;

   /* Batches queued before this server wait must not depend on the incoming
    * acquire fence (which may even depend on those earlier batches). */
   agx_submit_pending(ctx);

   ret = drmSyncobjExportSyncFile(dev->fd, f->syncobj, &fd);
   if ((ret || fd < 0) && f->is_semaphore && agx_drm_error(ret) == EINVAL) {
      if (fd >= 0) {
         close(fd);
         fd = -1;
      }

      /* A threaded Vulkan submit may not have materialized the dma_fence onto
       * the shared syncobj yet. Wait for materialization without blocking on
       * GPU completion, then retry the export. */
      uint64_t point = 0;
      do {
         ret = drmSyncobjTimelineWait(dev->fd, &f->syncobj, &point, 1,
                                      INT64_MAX,
                                      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE,
                                      NULL);
      } while (ret < 0 && agx_drm_error(ret) == EINTR);

      if (!ret)
         ret = drmSyncobjExportSyncFile(dev->fd, f->syncobj, &fd);
   }
   if (ret || fd < 0) {
      if (fd >= 0)
         close(fd);
      agx_msg("server-wait fence export failed\n");
      agx_fence_mark_context_fault(ctx);
      return;
   }

   /* EXT_external_objects resets binary semaphore state upon wait consumption
    * so the syncobj can be re-signaled on the next frame. The exported
    * sync_file holds its own kernel reference to the dma_fence. */
   if (f->is_semaphore) {
      p_atomic_set(&f->signaled, false);
      if (drmSyncobjReset(dev->fd, &f->syncobj, 1))
         agx_msg("semaphore syncobj reset failed\n");
   }

   ret = sync_accumulate("aurora", &ctx->in_sync_fd, fd);
   if (ret || ctx->in_sync_fd < 0) {
      /* Keep the previous accumulated fence and consume this dependency on
       * the CPU if the kernel cannot allocate a merged sync file. Dropping it
       * would let the next GPU submission run before the acquire fence. */
      if (agx_fallback_wait(fd, "fence accumulation failed")) {
         agx_msg("server-wait fence accumulation and fallback wait failed\n");
         agx_fence_mark_context_fault(ctx);
      }
   }
   close(fd);
}

void
agx_fence_server_signal(struct pipe_context *pctx, struct pipe_fence_handle *f,
                        uint64_t value)
{
   if (!pctx || !pctx->screen || !f)
      return;

   struct agx_device *dev = agx_device(pctx->screen);
   struct agx_context *ctx = agx_context(pctx);

   if (value) {
      agx_msg("unsupported non-zero server-signal fence value %" PRIu64 "\n",
              value);
      agx_fence_mark_context_fault(ctx);
      return;
   }

   if (!util_queue_fence_is_signalled(&f->ready))
      util_queue_fence_wait(&f->ready);

   if (f->faulted || !f->syncobj)
      return;

   p_atomic_set(&f->signaled, false);

   /* EXT_external_objects requires glSignalSemaphoreEXT to flush synchronously
    * so the kernel has the signal fence attached before any external consumer
    * submits a wait on this syncobj. */
   pctx->flush(pctx, NULL, 0);

   if (p_atomic_read(&ctx->any_faults)) {
      /* Do not leave an external consumer waiting forever on a faulted
       * context; attach the already-signaled dummy syncobj instead. */
      agx_fence_copy_syncobj(dev, f->syncobj, ctx->dummy_syncobj);
      return;
   }

   if (!agx_fence_copy_ctx_to_syncobj(ctx, f->syncobj)) {
      agx_fence_mark_context_fault(ctx);
      agx_fence_copy_syncobj(dev, f->syncobj, ctx->dummy_syncobj);
   }
}
