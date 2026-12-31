/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* On a queue created with DRM_ASAHI_QUEUE_CREATE_ASYNC_SUBMIT the submit
 * ioctl returns before the work retires, so a batch that fails afterwards
 * only signals its output fence with the error. Retirement must read that
 * status from the exported sync_file and report the context as reset.
 *
 * The real Gallium batch submit and retirement run against the no-op shim;
 * only the kernel submit, the syncobj export and SYNC_IOC_FILE_INFO on the
 * exported file are replaced. No command executes on a GPU.
 */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <linux/sync_file.h>
#include <sys/ioctl.h>

#include "util/driconf.h"
#include "util/xmlconfig.h"
#include "agx_device_aurora.h"
#include "agx_fence.h"
#include "agx_state.h"

/* after agx_state.h, as in the other gallium tests */
#include "agx_public.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

enum export_mode {
   EXPORT_OK,
   EXPORT_FAILS,
   EXPORT_NO_FD,
   EXPORT_FAILS_WITH_FD,
   EXPORT_EINVAL_ONCE,
};

static enum export_mode export_mode;
static bool polls_pending;
static int info_status, info_errno;
static unsigned exports, infos, resets, wait_calls, sync_merges;
static unsigned syncobj_creates, syncobj_destroys, syncobj_resets;
static unsigned syncobj_transfers, syncobj_imports, timeline_waits;
static uint32_t last_reset_handle, last_transfer_dst, last_transfer_src;
static uint32_t last_import_handle, last_timeline_wait_handle;
static uint64_t last_timeline_wait_point;
static unsigned last_timeline_wait_flags;
static int transfer_errno, timeline_wait_errno;
static unsigned timeline_wait_eintr_remaining;
static unsigned wait_eintr_remaining;
static bool wait_errno_etime;
static void (*wait_blocking_hook)(void);
static enum pipe_reset_status last_reset;
static int sync_file = -1;
static bool vm_status_mock_active;
static int32_t vm_status_mock_error;
static unsigned vm_status_ioctl_calls;

/* Whatever was exported has been closed again. */
static void
check_closed(void)
{
   if (sync_file >= 0) {
      CHECK(fcntl(sync_file, F_GETFD) == -1 && errno == EBADF);
      sync_file = -1;
   }
}

/* The shim stubs DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD; hand out a private file
 * whose SYNC_IOC_FILE_INFO the ioctl() below answers. */
int
drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   exports++;
   CHECK(handle);
   if (export_mode == EXPORT_FAILS)
      return -EINVAL;
   if (export_mode == EXPORT_EINVAL_ONCE) {
      export_mode = EXPORT_OK;
      return -EINVAL;
   }
   if (export_mode == EXPORT_FAILS_WITH_FD) {
      check_closed();
      sync_file = open("/dev/null", O_RDONLY | O_CLOEXEC);
      CHECK(sync_file >= 0);
      *sync_file_fd = sync_file;
      return -EIO;
   }
   if (export_mode == EXPORT_NO_FD) {
      *sync_file_fd = -1;
      return 0;
   }
   check_closed();
   sync_file = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(sync_file >= 0);
   *sync_file_fd = sync_file;
   return 0;
}

int
ioctl(int fd, unsigned long request, ...)
{
   va_list args;
   va_start(args, request);
   void *arg = va_arg(args, void *);
   va_end(args);

   if (fd >= 0 && fd == sync_file && request == SYNC_IOC_FILE_INFO) {
      infos++;
      if (info_errno) {
         errno = info_errno;
         return -1;
      }
      struct sync_file_info *info = arg;
      info->status = info_status;
      return 0;
   }

   if (fd >= 0 && fd == sync_file && request == SYNC_IOC_MERGE) {
      sync_merges++;
      struct sync_merge_data *merge = arg;
      int merged = open("/dev/null", O_RDONLY | O_CLOEXEC);
      CHECK(merged >= 0);
      merge->fence = merged;
      return 0;
   }

   if (vm_status_mock_active && request == DRM_IOCTL_ASAHI_GET_PARAMS) {
      struct drm_asahi_get_params *params = arg;
      if (params && params->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS &&
          params->size >= sizeof(struct drm_asahi_vm_status)) {
         vm_status_ioctl_calls++;
         struct drm_asahi_vm_status *status =
            (struct drm_asahi_vm_status *)(uintptr_t)params->pointer;
         status->error = vm_status_mock_error;
         return 0;
      }
   }

   /* Everything else belongs to the drm-shim preload. */
   static int (*next)(int, unsigned long, ...);
   if (!next)
      next = dlsym(RTLD_NEXT, "ioctl");
   CHECK(next);
   return next(fd, request, arg);
}

int
drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   syncobj_creates++;
   static int (*next)(int, uint32_t, uint32_t *);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjCreate");
   CHECK(next);
   return next(fd, flags, handle);
}

int
drmSyncobjDestroy(int fd, uint32_t handle)
{
   syncobj_destroys++;
   static int (*next)(int, uint32_t);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjDestroy");
   CHECK(next);
   return next(fd, handle);
}

int
drmSyncobjReset(int fd, const uint32_t *handles, uint32_t handle_count)
{
   syncobj_resets++;
   if (handles && handle_count)
      last_reset_handle = handles[0];
   static int (*next)(int, const uint32_t *, uint32_t);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjReset");
   CHECK(next);
   return next(fd, handles, handle_count);
}

int
drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                   uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
   syncobj_transfers++;
   last_transfer_dst = dst_handle;
   last_transfer_src = src_handle;
   if (transfer_errno) {
      errno = transfer_errno;
      return -1;
   }
   static int (*next)(int, uint32_t, uint64_t, uint32_t, uint64_t, uint32_t);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjTransfer");
   CHECK(next);
   return next(fd, dst_handle, dst_point, src_handle, src_point, flags);
}

int
drmSyncobjImportSyncFile(int fd, uint32_t handle, int sync_file_fd)
{
   syncobj_imports++;
   last_import_handle = handle;
   static int (*next)(int, uint32_t, int);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjImportSyncFile");
   CHECK(next);
   return next(fd, handle, sync_file_fd);
}

int
drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t num_handles, int64_t timeout_nsec,
                       unsigned flags, uint32_t *first_signaled)
{
   timeline_waits++;
   if (handles && num_handles)
      last_timeline_wait_handle = handles[0];
   if (points && num_handles)
      last_timeline_wait_point = points[0];
   last_timeline_wait_flags = flags;
   if (timeline_wait_eintr_remaining) {
      timeline_wait_eintr_remaining--;
      errno = EINTR;
      return -1;
   }
   if (timeline_wait_errno) {
      errno = timeline_wait_errno;
      return -1;
   }
   static int (*next)(int, uint32_t *, uint64_t *, uint32_t, int64_t, unsigned,
                      uint32_t *);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjTimelineWait");
   CHECK(next);
   return next(fd, handles, points, num_handles, timeout_nsec, flags,
               first_signaled);
}

int
drmSyncobjFDToHandle(int fd, int obj_fd, uint32_t *handle)
{
   static uint32_t synthetic_handle = 0x7000u;
   static int (*next)(int, int, uint32_t *);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjFDToHandle");
   CHECK(next);
   int ret = next(fd, obj_fd, handle);
   if (!ret && handle && *handle == 0)
      *handle = ++synthetic_handle;
   return ret;
}

/* With polls_pending, a zero-timeout poll sees every batch still running,
 * so batches retire only through the blocking wait in agx_sync_all().
 * Otherwise the shim reports them done and agx_batch_submit() retires them
 * through agx_cleanup_batches(). */
int
drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
               unsigned flags, uint32_t *first_signaled)
{
   wait_calls++;
   if (wait_eintr_remaining > 0) {
      wait_eintr_remaining--;
      errno = EINTR;
      return -EINTR;
   }
   if (wait_errno_etime) {
      errno = ETIME;
      return -1;
   }
   if (polls_pending && !timeout)
      return -ETIME;
   if (timeout != 0 && wait_blocking_hook)
      wait_blocking_hook();
   static int (*next)(int, uint32_t *, unsigned, int64_t, unsigned, uint32_t *);
   if (!next)
      next = dlsym(RTLD_NEXT, "drmSyncobjWait");
   CHECK(next);
   return next(fd, handles, count, timeout, flags, first_signaled);
}

static int
submit_ok(struct agx_device *dev, struct drm_asahi_submit *submit,
          struct agx_submit_virt *virt)
{
   return 0;
}

static void
on_reset(void *data, enum pipe_reset_status status)
{
   resets++;
   last_reset = status;
}

/* Submit compute batches, then retire them as a wait for results would. */
static void
run(struct pipe_context *pctx, unsigned count)
{
   struct agx_context *ctx = agx_context(pctx);
   for (unsigned i = 0; i < count; i++) {
      struct agx_batch *batch = agx_get_batch(ctx);
      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);
      CHECK(agx_batch_is_submitted(batch) == polls_pending);
      check_closed();
   }
   agx_sync_all(ctx, "async fence test");
   check_closed();
   CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
}

struct scenario {
   const char *name;
   bool async, callback, polls_pending;
   enum export_mode export_mode;
   int status, info_errno;
   unsigned batches;
   /* expected */
   unsigned exports, infos, resets;
   bool fault;
};

static const struct scenario scenarios[] = {
   /* Synchronous queues report failures from the submit ioctl itself. */
   {"sync queue", false, true, true, EXPORT_OK, -EIO, 0, 1, 0, 0, 0, false},
   {"signalled", true, true, true, EXPORT_OK, 1, 0, 2, 2, 2, 0, false},
   {"still active", true, true, true, EXPORT_OK, 0, 0, 1, 1, 1, 0, false},
   {"export fails", true, true, true, EXPORT_FAILS, -EIO, 0, 1, 1, 0, 0, false},
   {"export without fd", true, true, true, EXPORT_NO_FD, -EIO, 0, 1, 1, 0, 0,
    false},
   {"info fails", true, true, true, EXPORT_OK, -EIO, EINVAL, 1, 1, 1, 0, false},
   /* Both batches retire after the first failed: only it calls the reset
    * callback. */
   {"failed, blocking wait", true, true, true, EXPORT_OK, -EIO, 0, 2, 2, 2, 1,
    true},
   /* Retired by the poll in agx_batch_submit(). */
   {"failed, poll", true, true, false, EXPORT_OK, -EIO, 0, 1, 1, 1, 1, true},
   {"failed, no callback", true, false, true, EXPORT_OK, -ENODEV, 0, 1, 1, 1, 0,
    true},
};

/* An async batch that fails after submit returns must be retired on the next
 * Gallium flush or fence snapshot so the fault is reported promptly and no
 * stale success fence is exported. */
static void
check_flush_retirement(struct pipe_screen *screen)
{
   for (unsigned mode = 0; mode < 4; mode++) {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      ctx->async_submit = true;
      struct pipe_device_reset_callback cb = {.reset = on_reset};
      pctx->set_device_reset_callback(pctx, &cb);

      /* Keep the batch pending during submit, as on real async hardware. */
      polls_pending = true;
      export_mode = EXPORT_OK;
      info_status = (mode == 3) ? 1 : -EIO;
      info_errno = 0;
      exports = infos = resets = 0;
      last_reset = PIPE_NO_RESET;

      struct agx_batch *batch = agx_get_batch(ctx);
      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);
      CHECK(agx_batch_is_submitted(batch));

      /* The GPU has now completed the batch. */
      polls_pending = false;

      if (mode == 0) {
         /* Plain flush without fence retires the failed batch. */
         pctx->flush(pctx, NULL, 0);
         CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
         CHECK(exports == 1 && infos == 1);
         CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
         CHECK(p_atomic_read(&ctx->any_faults));
         CHECK(pctx->get_device_reset_status(pctx) ==
               PIPE_GUILTY_CONTEXT_RESET);
      } else if (mode == 1) {
         /* Fence flush retires the failed batch and refuses fence export. */
         struct pipe_fence_handle *fence = NULL;
         pctx->flush(pctx, &fence, 0);
         CHECK(!fence);
         CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
         CHECK(exports == 1 && infos == 1);
         CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
         CHECK(p_atomic_read(&ctx->any_faults));
         CHECK(pctx->get_device_reset_status(pctx) ==
               PIPE_GUILTY_CONTEXT_RESET);
      } else if (mode == 2) {
         /* Direct fence creation also retires the failed batch first. */
         struct pipe_fence_handle *fence = agx_fence_create(ctx);
         CHECK(!fence);
         CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
         CHECK(exports == 1 && infos == 1);
         CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
         CHECK(p_atomic_read(&ctx->any_faults));
         CHECK(pctx->get_device_reset_status(pctx) ==
               PIPE_GUILTY_CONTEXT_RESET);
      } else {
         /* A completed healthy async batch still exports a signalled fence. */
         struct pipe_fence_handle *fence = NULL;
         pctx->flush(pctx, &fence, 0);
         CHECK(fence && p_atomic_read(&fence->signaled));
         CHECK(BITSET_IS_EMPTY(ctx->batches.submitted));
         CHECK(exports == 1 && infos == 1);
         CHECK(resets == 0 && !p_atomic_read(&ctx->any_faults));
         CHECK(pctx->get_device_reset_status(pctx) == PIPE_NO_RESET);
         screen->fence_reference(screen, &fence, NULL);
      }

      check_closed();
      export_mode = EXPORT_FAILS;
      pctx->destroy(pctx);
   }
}

static void
check_fence_null_args(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *agx_scr = agx_screen(screen);

   uint32_t handle = 123;
   CHECK(agx_acquire_submit_syncobj(NULL, &handle) < 0);
   CHECK(agx_acquire_submit_syncobj(agx_scr, NULL) < 0);
   agx_recycle_submit_syncobj(NULL, 1);

   struct pipe_fence_handle *f = NULL;
   agx_fence_reference(NULL, &f, NULL);
   CHECK(f == NULL);
   struct pipe_fence_handle *owner = agx_fence_create(ctx);
   CHECK(owner);
   agx_fence_reference(NULL, &f, owner);
   CHECK(f == NULL);
   CHECK(owner->reference.count == 1);
   agx_fence_reference(screen, &owner, NULL);
   CHECK(owner == NULL);
   agx_fence_reference(screen, NULL, NULL);
   CHECK(!agx_fence_finish(NULL, pctx, NULL, 0));
   CHECK(!agx_fence_finish(screen, pctx, NULL, 0));
   CHECK(agx_fence_get_fd(NULL, NULL) == -1);
   CHECK(agx_fence_get_fd(screen, NULL) == -1);
   CHECK(agx_fence_from_fd(NULL, -1, PIPE_FD_TYPE_NATIVE_SYNC) == NULL);
   CHECK(agx_fence_create(NULL) == NULL);
   agx_fence_populate(ctx, NULL);

   f = (struct pipe_fence_handle *)(uintptr_t)0x1;
   agx_create_fence_fd(NULL, &f, -1, PIPE_FD_TYPE_NATIVE_SYNC);
   CHECK(f == NULL);
   agx_create_fence_fd(pctx, NULL, -1, PIPE_FD_TYPE_NATIVE_SYNC);

   agx_fence_server_sync(NULL, NULL, 0);
   agx_fence_server_sync(pctx, NULL, 0);

   pctx->destroy(pctx);
}

static void
check_fence_recycle_zero(struct pipe_screen *screen)
{
   struct agx_screen *agx_scr = agx_screen(screen);
   const unsigned before_returned = agx_scr->submit_syncobjs.returned;
   const unsigned before_ready = agx_scr->submit_syncobjs.ready;

   agx_recycle_submit_syncobj(agx_scr, 0);
   CHECK(agx_scr->submit_syncobjs.returned == before_returned);
   CHECK(agx_scr->submit_syncobjs.ready == before_ready);

   /* Dropping a fence marked owns_private_handle with syncobj == 0 must not
    * poison the submit_syncobjs pool with handle 0 either. */
   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   CHECK(f);
   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);
   f->owns_private_handle = true;
   f->syncobj = 0;
   agx_fence_reference(screen, &f, NULL);
   CHECK(f == NULL);
   CHECK(agx_scr->submit_syncobjs.returned == before_returned);

   uint32_t h = 0;
   CHECK(agx_acquire_submit_syncobj(agx_scr, &h) == 0);
   CHECK(h != 0);
   agx_recycle_submit_syncobj(agx_scr, h);
}

static void
check_fence_finish_eintr(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   export_mode = EXPORT_OK;
   polls_pending = false;
   wait_errno_etime = false;
   wait_eintr_remaining = 0;

   struct pipe_fence_handle *f = agx_fence_create(ctx);
   CHECK(f && f->syncobj != 0);
   p_atomic_set(&f->signaled, false);

   wait_calls = 0;
   wait_eintr_remaining = 2;
   CHECK(agx_fence_finish(screen, pctx, f, OS_TIMEOUT_INFINITE));
   CHECK(wait_calls == 3);
   CHECK(p_atomic_read(&f->signaled));

   agx_fence_reference(screen, &f, NULL);
   pctx->destroy(pctx);
}

static void
check_fence_wait_errno_etime(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   export_mode = EXPORT_OK;
   polls_pending = false;
   wait_eintr_remaining = 0;
   sync_merges = 0;

   /* Pending deferred server-wait fence while drmSyncobjWait returns -1 with
    * errno == ETIME (standard libdrm/ioctl error convention) must take the
    * sync_merge path rather than failing export. */
   ctx->in_sync_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(ctx->in_sync_fd >= 0);

   wait_errno_etime = true;
   struct pipe_fence_handle *f = agx_fence_create(ctx);
   CHECK(f != NULL);
   CHECK(f->syncobj != 0);
   CHECK(sync_merges == 1);
   check_closed();

   /* agx_fence_finish() must also treat -1 / errno=ETIME as a quiet timeout. */
   p_atomic_set(&f->signaled, false);
   CHECK(!agx_fence_finish(screen, pctx, f, 0));
   CHECK(!p_atomic_read(&f->signaled));

   wait_errno_etime = false;
   agx_fence_reference(screen, &f, NULL);
   close(ctx->in_sync_fd);
   ctx->in_sync_fd = -1;
   pctx->destroy(pctx);
}

static void
check_fence_from_fd_invalid(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   CHECK(agx_fence_from_fd(ctx, -1, PIPE_FD_TYPE_NATIVE_SYNC) == NULL);
   CHECK(agx_fence_from_fd(ctx, -1, PIPE_FD_TYPE_SYNCOBJ) == NULL);

   int dummy = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(dummy >= 0);
   CHECK(agx_fence_from_fd(ctx, dummy, (enum pipe_fd_type)99) == NULL);
   close(dummy);

   pctx->destroy(pctx);
}

static void
check_fence_server_sync_value(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = on_reset};
   pctx->set_device_reset_callback(pctx, &cb);

   export_mode = EXPORT_OK;
   polls_pending = false;
   wait_errno_etime = false;
   wait_eintr_remaining = 0;
   resets = 0;
   last_reset = PIPE_NO_RESET;

   struct pipe_fence_handle *f = agx_fence_create(ctx);
   CHECK(f != NULL);

   agx_fence_server_sync(pctx, f, 1);
   CHECK(p_atomic_read(&ctx->any_faults));
   CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);

   agx_fence_reference(screen, &f, NULL);
   pctx->destroy(pctx);
}

static void
check_fence_server_sync_export_reset(struct pipe_screen *screen)
{
   for (unsigned mode = 0; mode < 2; mode++) {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      struct pipe_device_reset_callback cb = {.reset = on_reset};
      pctx->set_device_reset_callback(pctx, &cb);

      export_mode = EXPORT_OK;
      polls_pending = false;
      wait_errno_etime = false;
      wait_eintr_remaining = 0;

      struct pipe_fence_handle *f = agx_fence_create(ctx);
      CHECK(f != NULL);

      resets = 0;
      last_reset = PIPE_NO_RESET;
      export_mode = mode == 0 ? EXPORT_FAILS : EXPORT_FAILS_WITH_FD;
      agx_fence_server_sync(pctx, f, 0);

      CHECK(p_atomic_read(&ctx->any_faults));
      CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
      check_closed();

      agx_fence_reference(screen, &f, NULL);
      export_mode = EXPORT_FAILS;
      pctx->destroy(pctx);
   }
}

static void
check_fence_populate_null_ctx(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   struct pipe_fence_handle *f = agx_fence_create_unflushed(pctx, NULL);
   CHECK(f != NULL);
   CHECK(!util_queue_fence_is_signalled(&f->ready));

   agx_fence_populate(NULL, f);
   CHECK(util_queue_fence_is_signalled(&f->ready));
   CHECK(f->faulted);
   CHECK(agx_fence_finish(screen, pctx, f, 0));
   CHECK(agx_fence_get_fd(screen, f) == -1);

   agx_fence_reference(screen, &f, NULL);
   pctx->destroy(pctx);
}

static struct threaded_context *hook_tc;
static unsigned hook_seen_blocking_calls;
static bool hook_saw_empty_next_batch;

static void
on_blocking_fence_wait(void)
{
   hook_seen_blocking_calls++;
   hook_saw_empty_next_batch =
      hook_tc && hook_tc->batch_slots[hook_tc->next].num_total_slots == 0;
}

static void
check_fence_finish_flushes_idle_tc(struct pipe_screen *screen)
{
   /* Non-TC context with non-NULL priv must never be treated as TC. */
   struct pipe_context *raw =
      screen->context_create(screen, (void *)(uintptr_t)0x1234, 0);
   CHECK(raw);
   CHECK(!threaded_context_has_idle_pending_batch(raw));
   threaded_context_flush_if_idle(raw);
   raw->destroy(raw);

   struct pipe_context *pctx =
      screen->context_create(screen, NULL, PIPE_CONTEXT_PREFER_THREADED);
   CHECK(pctx);
   struct threaded_context *tc = threaded_context(pctx);
   CHECK(!threaded_context_has_idle_pending_batch(pctx));

   struct pipe_fence_handle *f = NULL;
   pctx->flush(pctx, &f, 0);
   CHECK(f);
   CHECK(util_queue_fence_is_signalled(&tc->batch_slots[tc->last].fence));

   /* Buffer a call on the frontend without flushing the TC batch. */
   pctx->set_sample_mask(pctx, 0xf);
   CHECK(tc->batch_slots[tc->next].num_total_slots > 0);
   CHECK(threaded_context_has_idle_pending_batch(pctx));

   /* Non-blocking timeout=0 poll must not kick the pending TC batch. */
   wait_errno_etime = true;
   CHECK(!agx_fence_finish(screen, pctx, f, 0));
   wait_errno_etime = false;
   CHECK(tc->batch_slots[tc->next].num_total_slots > 0);

   /* Already-signaled fence must return early without kicking the TC batch. */
   polls_pending = false;
   CHECK(agx_fence_finish(screen, pctx, f, OS_TIMEOUT_INFINITE));
   CHECK(tc->batch_slots[tc->next].num_total_slots > 0);

   /* Blocking wait on an unsignaled fence must kick the idle TC batch before
    * entering the blocking kernel wait. */
   p_atomic_set(&f->signaled, false);
   polls_pending = true;
   hook_tc = tc;
   hook_seen_blocking_calls = 0;
   hook_saw_empty_next_batch = false;
   wait_blocking_hook = on_blocking_fence_wait;

   CHECK(agx_fence_finish(screen, pctx, f, OS_TIMEOUT_INFINITE));
   wait_blocking_hook = NULL;
   hook_tc = NULL;
   polls_pending = false;

   CHECK(hook_seen_blocking_calls == 1);
   CHECK(hook_saw_empty_next_batch);

   screen->fence_reference(screen, &f, NULL);
   pctx->destroy(pctx);
}

static void
check_fence_pool_and_handoff(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *agx_scr = agx_screen(screen);
   const unsigned capacity = ARRAY_SIZE(agx_scr->submit_syncobjs.handles);

   export_mode = EXPORT_OK;
   polls_pending = false;
   wait_errno_etime = false;
   wait_eintr_remaining = 0;

   int dummy_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(dummy_fd >= 0);

   /* Warm the private syncobj pool up to capacity. */
   for (unsigned i = 0; i < capacity; i++) {
      struct pipe_fence_handle *f =
         agx_fence_from_fd(ctx, dummy_fd, PIPE_FD_TYPE_NATIVE_SYNC);
      CHECK(f && f->syncobj != 0 && f->owns_private_handle);
      agx_fence_reference(screen, &f, NULL);
   }

   /* 1. Steady-state PIPE_FD_TYPE_NATIVE_SYNC imports reuse pooled handles
    * without drmSyncobjCreate/Destroy churn.
    */
   syncobj_creates = 0;
   syncobj_destroys = 0;
   for (unsigned i = 0; i < capacity * 2; i++) {
      struct pipe_fence_handle *f =
         agx_fence_from_fd(ctx, dummy_fd, PIPE_FD_TYPE_NATIVE_SYNC);
      CHECK(f && f->syncobj != 0 && f->owns_private_handle);
      agx_fence_reference(screen, &f, NULL);
   }
   CHECK(syncobj_creates == 0 && syncobj_destroys == 0);

   /* 2. Steady-state snapshot transfer fences reuse pooled handles too. */
   for (unsigned i = 0; i < capacity * 2; i++) {
      struct pipe_fence_handle *f = agx_fence_create(ctx);
      CHECK(f && f->syncobj != 0 && f->owns_private_handle);
      agx_fence_reference(screen, &f, NULL);
   }
   CHECK(syncobj_creates == 0 && syncobj_destroys == 0);

   /* 3. Pending server-wait handoff with already-signaled ctx->syncobj
    * skips exporting ctx->syncobj and merging sync_files while keeping
    * ctx->in_sync_fd open and reusing pooled handles.
    */
   ctx->in_sync_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(ctx->in_sync_fd >= 0);
   exports = 0;
   sync_merges = 0;
   for (unsigned i = 0; i < capacity * 2; i++) {
      struct pipe_fence_handle *f = agx_fence_create(ctx);
      CHECK(f && f->syncobj != 0 && f->owns_private_handle);
      CHECK(fcntl(ctx->in_sync_fd, F_GETFD) != -1);
      agx_fence_reference(screen, &f, NULL);
   }
   CHECK(exports == 0 && sync_merges == 0);
   CHECK(syncobj_creates == 0 && syncobj_destroys == 0);

   /* 4. Contrasting case: when ctx->syncobj is still pending (ETIME), the
    * handoff must still export and sync_merge while reusing a pooled handle.
    */
   wait_errno_etime = true;
   exports = 0;
   sync_merges = 0;
   struct pipe_fence_handle *merged = agx_fence_create(ctx);
   CHECK(merged && merged->syncobj != 0 && merged->owns_private_handle);
   CHECK(exports == 1 && sync_merges == 1);
   CHECK(syncobj_creates == 0 && syncobj_destroys == 0);
   check_closed();
   wait_errno_etime = false;
   agx_fence_reference(screen, &merged, NULL);

   /* 5. Contrasting case: PIPE_FD_TYPE_SYNCOBJ imports a shared handle and
    * must never mark owns_private_handle or return it to the private pool.
    */
   const unsigned before_ready = agx_scr->submit_syncobjs.ready;
   const unsigned before_returned = agx_scr->submit_syncobjs.returned;
   struct pipe_fence_handle *shared =
      agx_fence_from_fd(ctx, dummy_fd, PIPE_FD_TYPE_SYNCOBJ);
   if (shared) {
      CHECK(!shared->owns_private_handle);
      if (shared->syncobj == 0)
         shared->syncobj = 0xdeadbeefu;
      syncobj_destroys = 0;
      agx_fence_reference(screen, &shared, NULL);
      CHECK(syncobj_destroys == 1);
      CHECK(agx_scr->submit_syncobjs.ready == before_ready);
      CHECK(agx_scr->submit_syncobjs.returned == before_returned);
   }

   close(ctx->in_sync_fd);
   ctx->in_sync_fd = -1;
   close(dummy_fd);
   pctx->destroy(pctx);
}

static void
check_ext_semaphore_fd(struct pipe_screen *screen)
{
   CHECK(screen->caps.fence_signal);
   CHECK(screen->semaphore_create == agx_semaphore_create);

   struct agx_screen *agx_scr = agx_screen(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   CHECK(pctx->create_fence_fd == agx_create_fence_fd);
   CHECK(pctx->fence_server_sync == agx_fence_server_sync);
   CHECK(pctx->fence_server_signal == agx_fence_server_signal);

   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = on_reset};
   pctx->set_device_reset_callback(pctx, &cb);

   export_mode = EXPORT_OK;
   polls_pending = false;
   wait_errno_etime = false;
   wait_eintr_remaining = 0;
   transfer_errno = 0;

   /* Null-argument safety. */
   CHECK(agx_semaphore_create(NULL) == NULL);
   agx_fence_server_signal(NULL, NULL, 0);
   agx_fence_server_signal(pctx, NULL, 0);

   /* 1. semaphore_create() allocates a non-pooled semaphore syncobj. */
   const unsigned pool_ready = agx_scr->submit_syncobjs.ready;
   const unsigned pool_ret = agx_scr->submit_syncobjs.returned;
   struct pipe_fence_handle *created_sem = screen->semaphore_create(screen);
   CHECK(created_sem && created_sem->syncobj != 0);
   CHECK(created_sem->is_semaphore && !created_sem->owns_private_handle);
   syncobj_destroys = 0;
   agx_fence_reference(screen, &created_sem, NULL);
   CHECK(syncobj_destroys == 1);
   CHECK(agx_scr->submit_syncobjs.ready == pool_ready);
   CHECK(agx_scr->submit_syncobjs.returned == pool_ret);

   /* 2. PIPE_FD_TYPE_SYNCOBJ import marks is_semaphore; fence_server_sync
    * exports the syncobj into ctx->in_sync_fd AND resets the binary syncobj. */
   int dummy_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(dummy_fd >= 0);
   struct pipe_fence_handle *sem = NULL;
   pctx->create_fence_fd(pctx, &sem, dummy_fd, PIPE_FD_TYPE_SYNCOBJ);
   CHECK(sem && sem->syncobj != 0 && sem->is_semaphore &&
         !sem->owns_private_handle);

   syncobj_resets = 0;
   last_reset_handle = 0;
   exports = 0;
   pctx->fence_server_sync(pctx, sem, 0);
   CHECK(exports == 1);
   CHECK(syncobj_resets == 1 && last_reset_handle == sem->syncobj);
   CHECK(ctx->in_sync_fd >= 0);
   check_closed();

   /* 2b. Unmaterialized semaphore (-EINVAL on first export) waits for fence
    * availability via WAIT_AVAILABLE (retrying EINTR) without faulting. */
   close(ctx->in_sync_fd);
   ctx->in_sync_fd = -1;
   export_mode = EXPORT_EINVAL_ONCE;
   exports = 0;
   syncobj_resets = 0;
   timeline_waits = 0;
   timeline_wait_errno = 0;
   timeline_wait_eintr_remaining = 1;
   last_timeline_wait_handle = 0;
   last_timeline_wait_point = UINT64_MAX;
   last_timeline_wait_flags = 0;
   pctx->fence_server_sync(pctx, sem, 0);
   CHECK(exports == 2);
   CHECK(timeline_waits == 2);
   CHECK(last_timeline_wait_handle == sem->syncobj);
   CHECK(last_timeline_wait_point == 0);
   CHECK(last_timeline_wait_flags == DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE);
   CHECK(syncobj_resets == 1 && last_reset_handle == sem->syncobj);
   CHECK(!p_atomic_read(&ctx->any_faults));
   CHECK(ctx->in_sync_fd >= 0);
   check_closed();

   /* 3. Wait -> Signal with no intervening draw forwards ctx->in_sync_fd into
    * the signaled semaphore without exporting signaled ctx->syncobj. */
   struct pipe_fence_handle *sem_out = screen->semaphore_create(screen);
   CHECK(sem_out && sem_out->syncobj != 0);
   exports = 0;
   syncobj_imports = 0;
   last_import_handle = 0;
   pctx->fence_server_signal(pctx, sem_out, 0);
   CHECK(exports == 0);
   CHECK(syncobj_imports == 1 && last_import_handle == sem_out->syncobj);
   CHECK(fcntl(ctx->in_sync_fd, F_GETFD) != -1);

   close(ctx->in_sync_fd);
   ctx->in_sync_fd = -1;

   /* 4. Normal fence_server_sync on a non-semaphore fence must NOT reset it. */
   struct pipe_fence_handle *regular = agx_fence_create(ctx);
   CHECK(regular && !regular->is_semaphore);
   syncobj_resets = 0;
   pctx->fence_server_sync(pctx, regular, 0);
   CHECK(syncobj_resets == 0);
   check_closed();
   agx_fence_reference(screen, &regular, NULL);
   close(ctx->in_sync_fd);
   ctx->in_sync_fd = -1;

   /* 5. fence_server_signal flushes pending work and copies ctx->syncobj to
    * sem_out->syncobj via drmSyncobjTransfer. */
   syncobj_transfers = 0;
   last_transfer_dst = last_transfer_src = 0;
   pctx->fence_server_signal(pctx, sem_out, 0);
   CHECK(syncobj_transfers == 1);
   CHECK(last_transfer_dst == sem_out->syncobj);
   CHECK(last_transfer_src == ctx->syncobj);

   /* 6. EOPNOTSUPP from drmSyncobjTransfer falls back to export + import. */
   transfer_errno = EOPNOTSUPP;
   exports = 0;
   syncobj_imports = 0;
   last_import_handle = 0;
   pctx->fence_server_signal(pctx, sem_out, 0);
   CHECK(exports == 1);
   CHECK(syncobj_imports == 1 && last_import_handle == sem_out->syncobj);
   check_closed();
   transfer_errno = 0;

   /* 7. Non-zero timeline value faults the context. */
   resets = 0;
   last_reset = PIPE_NO_RESET;
   pctx->fence_server_signal(pctx, sem_out, 1);
   CHECK(p_atomic_read(&ctx->any_faults));
   CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);

   /* 8. Signaling on an already-faulted context transfers ctx->dummy_syncobj
    * so external waiters do not hang indefinitely. */
   syncobj_transfers = 0;
   last_transfer_dst = last_transfer_src = 0;
   pctx->fence_server_signal(pctx, sem_out, 0);
   CHECK(syncobj_transfers == 1);
   CHECK(last_transfer_dst == sem_out->syncobj);
   CHECK(last_transfer_src == ctx->dummy_syncobj);

   agx_fence_reference(screen, &sem, NULL);
   agx_fence_reference(screen, &sem_out, NULL);
   close(dummy_fd);
   pctx->destroy(pctx);
}

/* When the kernel fails a VM asynchronously (e.g. a compute job hits the
 * watchdog timeout), get_device_reset_status() must report
 * PIPE_GUILTY_CONTEXT_RESET immediately without waiting for the next submit,
 * and retiring a batch on drm/aurora must also mark the context faulted. */
static void
check_vm_failed_reset_status(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   struct agx_aurora_v2_state *saved_v2 = dev->aurora_v2;
   const uint64_t saved_features = dev->params.features;

   /* 1. drm/aurora mapped VM status page with DRM_AURORA_FEAT_VM_STATUS_ERROR. */
   struct drm_aurora_vm_status_page page = {
      .status = DRM_AURORA_VM_STATUS_OK,
      .error = 0,
   };
   struct agx_aurora_v2_state v2 = {
      .info.feat_compat = DRM_AURORA_FEAT_VM_STATUS_ERROR,
      .vm_status = &page,
      .vm_status_size = sizeof(page),
      .vm_status_vm_id = dev->vm_id,
   };
   dev->aurora_v2 = &v2;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   struct pipe_context *unknown_ctx = screen->context_create(screen, NULL, 0);
   struct pipe_context *tc_ctx =
      screen->context_create(screen, NULL, PIPE_CONTEXT_PREFER_THREADED);
   CHECK(pctx && unknown_ctx && tc_ctx);

   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = on_reset};
   pctx->set_device_reset_callback(pctx, &cb);

   /* Healthy VM: clean context reports NO_RESET, unknown-reset context keeps
    * PIPE_UNKNOWN_CONTEXT_RESET. */
   agx_context_mark_reset(agx_context(unknown_ctx), PIPE_UNKNOWN_CONTEXT_RESET);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_NO_RESET);
   CHECK(unknown_ctx->get_device_reset_status(unknown_ctx) ==
         PIPE_UNKNOWN_CONTEXT_RESET);
   CHECK(tc_ctx->get_device_reset_status(tc_ctx) == PIPE_NO_RESET);

   /* Submit a compute batch on drm/aurora (ctx->async_submit == false) and
    * keep it in flight while the kernel fails the VM with -ETIMEDOUT. */
   polls_pending = true;
   resets = 0;
   last_reset = PIPE_NO_RESET;
   ctx->async_submit = false;
   struct agx_batch *batch = agx_get_batch(ctx);
   struct drm_asahi_cmd_compute c = {0};
   agx_batch_submit(ctx, batch, &c, NULL);
   CHECK(agx_batch_is_submitted(batch));

   __atomic_store_n(&page.error, -ETIMEDOUT, __ATOMIC_RELEASE);

   /* Before any next submit or batch retirement, get_device_reset_status()
    * immediately reports PIPE_GUILTY_CONTEXT_RESET and upgrades an earlier
    * PIPE_UNKNOWN_CONTEXT_RESET. */
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);
   CHECK(unknown_ctx->get_device_reset_status(unknown_ctx) ==
         PIPE_GUILTY_CONTEXT_RESET);
   CHECK(tc_ctx->get_device_reset_status(tc_ctx) == PIPE_GUILTY_CONTEXT_RESET);

   /* Retiring the completed batch on drm/aurora (even with async_submit false)
    * marks ctx->any_faults and fires the reset callback once. */
   polls_pending = false;
   CHECK(agx_reap_completed_batches(ctx) == 1);
   CHECK(p_atomic_read(&ctx->any_faults));
   CHECK(resets == 1 && last_reset == PIPE_GUILTY_CONTEXT_RESET);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);

   tc_ctx->destroy(tc_ctx);
   unknown_ctx->destroy(unknown_ctx);
   pctx->destroy(pctx);

   /* 2. drm/aurora legacy status word (without DRM_AURORA_FEAT_VM_STATUS_ERROR). */
   v2.info.feat_compat = 0;
   page.error = 0;
   page.status = DRM_AURORA_VM_STATUS_OK;
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_NO_RESET);
   __atomic_store_n(&page.status, DRM_AURORA_VM_STATUS_FAULT, __ATOMIC_RELEASE);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);
   __atomic_store_n(&page.status, DRM_AURORA_VM_STATUS_LOST, __ATOMIC_RELEASE);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);
   pctx->destroy(pctx);

   /* 3. Stock drm/asahi DRM_ASAHI_FEATURE_VM_STATUS ioctl path. */
   const bool saved_is_virtio = dev->is_virtio;
   dev->aurora_v2 = NULL;
   dev->is_virtio = false;
   dev->params.features |= DRM_ASAHI_FEATURE_VM_STATUS;
   vm_status_mock_active = true;
   vm_status_mock_error = 0;
   vm_status_ioctl_calls = 0;
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_NO_RESET);
   CHECK(vm_status_ioctl_calls == 1);
   vm_status_mock_error = -ETIMEDOUT;
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);
   CHECK(vm_status_ioctl_calls == 2);

   /* 4. Virtio guests hold a virtgpu fd and must not send raw asahi ioctls. */
   dev->is_virtio = true;
   vm_status_ioctl_calls = 0;
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_NO_RESET);
   CHECK(vm_status_ioctl_calls == 0);
   dev->is_virtio = saved_is_virtio;

   pctx->destroy(pctx);

   vm_status_mock_active = false;
   vm_status_mock_error = 0;
   vm_status_ioctl_calls = 0;
   dev->params.features = saved_features;
   dev->aurora_v2 = saved_v2;
}

int
main(int argc, char **argv)
{
   const char *submode = argc > 1 ? argv[1] : NULL;
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = submit_ok;

   if (submode) {
      if (!strcmp(submode, "fence-null-args"))
         check_fence_null_args(screen);
      else if (!strcmp(submode, "fence-recycle-zero"))
         check_fence_recycle_zero(screen);
      else if (!strcmp(submode, "fence-finish-eintr"))
         check_fence_finish_eintr(screen);
      else if (!strcmp(submode, "fence-wait-errno-etime"))
         check_fence_wait_errno_etime(screen);
      else if (!strcmp(submode, "fence-from-fd-invalid"))
         check_fence_from_fd_invalid(screen);
      else if (!strcmp(submode, "fence-server-sync-value"))
         check_fence_server_sync_value(screen);
      else if (!strcmp(submode, "fence-server-sync-export-reset"))
         check_fence_server_sync_export_reset(screen);
      else if (!strcmp(submode, "fence-populate-null-ctx"))
         check_fence_populate_null_ctx(screen);
      else {
         fprintf(stderr, "unknown submode: %s\n", submode);
         screen->destroy(screen);
         driDestroyOptionInfo(&info);
         close(fd);
         return 2;
      }
      screen->destroy(screen);
      driDestroyOptionInfo(&info);
      close(fd);
      fprintf(stderr, "async fence (%s): ok\n", submode);
      return 0;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(scenarios); i++) {
      const struct scenario *s = &scenarios[i];
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      /* The context creates its queue at the first submission, which gets
       * async submission when the kernel offers it. */
      if (s->async)
         dev->params.features |= DRM_ASAHI_FEATURE_ASYNC_SUBMIT;
      else
         dev->params.features &= ~DRM_ASAHI_FEATURE_ASYNC_SUBMIT;
      if (s->callback) {
         struct pipe_device_reset_callback cb = {.reset = on_reset};
         pctx->set_device_reset_callback(pctx, &cb);
      }

      polls_pending = s->polls_pending;
      export_mode = s->export_mode;
      info_status = s->status;
      info_errno = s->info_errno;
      exports = infos = resets = 0;
      last_reset = PIPE_NO_RESET;
      run(pctx, s->batches);
      CHECK(ctx->async_submit == s->async);

      fprintf(stderr, "%s: exports %u infos %u resets %u fault %d\n", s->name,
              exports, infos, resets, ctx->any_faults);
      CHECK(exports == s->exports);
      CHECK(infos == s->infos);
      CHECK(resets == s->resets);
      CHECK(ctx->any_faults == s->fault);
      if (s->resets)
         CHECK(last_reset == PIPE_GUILTY_CONTEXT_RESET);
      CHECK(pctx->get_device_reset_status(pctx) ==
            (s->fault ? PIPE_GUILTY_CONTEXT_RESET : PIPE_NO_RESET));

      /* Context teardown retires nothing more through the export. */
      export_mode = EXPORT_FAILS;
      polls_pending = false;
      pctx->destroy(pctx);
   }

   check_flush_retirement(screen);
   check_fence_null_args(screen);
   check_fence_recycle_zero(screen);
   check_fence_finish_eintr(screen);
   check_fence_wait_errno_etime(screen);
   check_fence_from_fd_invalid(screen);
   check_fence_server_sync_value(screen);
   check_fence_server_sync_export_reset(screen);
   check_fence_populate_null_ctx(screen);
   check_fence_finish_flushes_idle_tc(screen);
   check_fence_pool_and_handoff(screen);
   check_ext_semaphore_fd(screen);
   check_vm_failed_reset_status(screen);

   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   fprintf(stderr, "async fence: ok\n");
   return 0;
}
