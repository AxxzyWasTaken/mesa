/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Exercise the real Gallium batch/BO lifetime and submit builder, replacing
 * only the kernel submit operation. The shim supplies device setup, not GPU
 * execution. Inspect barriers and fence placement at the ioctl boundary. */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <unistd.h>
#include "drm-uapi/dma-buf.h"
#include "util/driconf.h"
#include "util/libsync.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_fence.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

static unsigned calls, computes, renders, expected_inputs;
static struct agx_context *current_ctx;
static bool fail_submit, hold_submitted, check_custom_barriers;
static bool expect_fragment_barriers;
static uint16_t expected_vdm_barrier, expected_cdm_barrier;
static uint32_t first_output, expected_acquire;
static bool hold_retirement;
static struct {
   unsigned count;
   uint16_t size[4];
   uint32_t flags[4];
   struct drm_asahi_g18_compute_resources resources[4];
} recorded_computes;

/* Model a dma-buf's acquire and release without requiring a real GPU. */
static uint32_t expected_anchor;
static int shared_fd = -1;
static int shared_ro_fd = -1;
static int shared_extra_fds[24];
static unsigned shared_extra_fd_count;
static uint64_t shared_export_flags, shared_import_flags;
static uint64_t shared_ro_export_flags, shared_ro_import_flags;
static unsigned shared_export_count, shared_import_count;
static unsigned shared_ro_export_count, shared_ro_import_count;
static uint64_t shared_sync_start_flags, shared_sync_end_flags;
static unsigned shared_sync_count;
static bool shared_sync_info_mock;
static int shared_sync_info_status;
static bool released;
static unsigned poll_calls;
int __real_poll(struct pollfd *fds, nfds_t nfds, int timeout);
int __wrap_poll(struct pollfd *fds, nfds_t nfds, int timeout);

int
__wrap_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
   poll_calls++;
   return __real_poll(fds, nfds, timeout);
}

static struct {
   bool active;
   bool hold_prior;
   uint32_t prior_syncobj;
   uint32_t unsent_syncobj;
   struct agx_batch *prior_batch;
   struct agx_bo *prior_probe;
   uint32_t probe_handle;
   bool probe_closed;
   unsigned drain_waits;
   bool saw_unsent_wait;
} refusal_drain;

int __real_drmIoctl(int fd, unsigned long request, void *arg);
int __wrap_drmIoctl(int fd, unsigned long request, void *arg);

int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   if (refusal_drain.active && request == DRM_IOCTL_GEM_CLOSE &&
       refusal_drain.probe_handle) {
      const struct drm_gem_close *close_arg = arg;
      if (close_arg->handle == refusal_drain.probe_handle)
         refusal_drain.probe_closed = true;
   }
   if (request == SYNC_IOC_FILE_INFO && shared_sync_info_mock) {
      struct sync_file_info *info = arg;
      info->status = shared_sync_info_status;
      return 0;
   }
   if (shared_fd >= 0 && fd == shared_fd) {
      if (request == DMA_BUF_IOCTL_SYNC) {
         struct dma_buf_sync *sync = arg;
         if (sync->flags & DMA_BUF_SYNC_END)
            shared_sync_end_flags = sync->flags;
         else
            shared_sync_start_flags = sync->flags;
         shared_sync_count++;
         return 0;
      }
      if (request == DMA_BUF_IOCTL_EXPORT_SYNC_FILE) {
         struct dma_buf_export_sync_file *sync = arg;
         shared_export_flags = sync->flags;
         shared_export_count++;
         sync->fd = dup(fd);
         CHECK(sync->fd >= 0);
         return 0;
      }
      CHECK(request == DMA_BUF_IOCTL_IMPORT_SYNC_FILE);
      struct dma_buf_import_sync_file *sync = arg;
      CHECK(sync->fd >= 0);
      shared_import_flags = sync->flags;
      shared_import_count++;
      released = true;
      return 0;
   }
   if (shared_ro_fd >= 0 && fd == shared_ro_fd) {
      if (request == DMA_BUF_IOCTL_EXPORT_SYNC_FILE) {
         struct dma_buf_export_sync_file *sync = arg;
         shared_ro_export_flags = sync->flags;
         shared_ro_export_count++;
         sync->fd = dup(fd);
         CHECK(sync->fd >= 0);
         return 0;
      }
      CHECK(request == DMA_BUF_IOCTL_IMPORT_SYNC_FILE);
      struct dma_buf_import_sync_file *sync = arg;
      CHECK(sync->fd >= 0);
      shared_ro_import_flags = sync->flags;
      shared_ro_import_count++;
      return 0;
   }
   for (unsigned i = 0; i < shared_extra_fd_count; ++i) {
      if (shared_extra_fds[i] >= 0 && fd == shared_extra_fds[i]) {
         if (request == DMA_BUF_IOCTL_EXPORT_SYNC_FILE) {
            struct dma_buf_export_sync_file *sync = arg;
            sync->fd = dup(fd);
            CHECK(sync->fd >= 0);
            return 0;
         }
         CHECK(request == DMA_BUF_IOCTL_IMPORT_SYNC_FILE);
         struct dma_buf_import_sync_file *sync = arg;
         CHECK(sync->fd >= 0);
         return 0;
      }
   }
   return __real_drmIoctl(fd, request, arg);
}

struct g18_indirect_wait_step {
   uint32_t *dst;
   uint32_t values[6];
   unsigned count;
};

static struct {
   bool active;
   bool fail_next_wait;
   uint32_t pending_syncobj;
   unsigned wait_calls;
   unsigned submit_calls;
   struct {
      unsigned in_sync_count;
      unsigned out_sync_count;
      size_t cmdbuf_size;
      unsigned computes;
      unsigned renders;
   } submits[16];
   struct g18_indirect_wait_step steps[8];
   unsigned step_count;
   unsigned step_next;
} g18_indirect_state;

/* The last syncobj that the driver signalled itself */
static uint32_t signalled_syncobj;

int __real_drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t count);
int __wrap_drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t count);

int
__wrap_drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t count)
{
   if (count)
      signalled_syncobj = handles[count - 1];
   return __real_drmSyncobjSignal(fd, handles, count);
}

int __real_drmSyncobjWait(int fd, uint32_t *handles, unsigned count,
                         int64_t timeout, unsigned flags, uint32_t *first);
int __wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned count,
                         int64_t timeout, unsigned flags, uint32_t *first);

int
__wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned count,
                     int64_t timeout, unsigned flags, uint32_t *first)
{
   if (g18_indirect_state.active && timeout != 0 && count == 1 &&
       handles[0] && handles[0] == g18_indirect_state.pending_syncobj) {
      g18_indirect_state.wait_calls++;
      g18_indirect_state.pending_syncobj = 0;
      if (g18_indirect_state.fail_next_wait) {
         g18_indirect_state.fail_next_wait = false;
         errno = EIO;
         return -EIO;
      }
      if (g18_indirect_state.step_next < g18_indirect_state.step_count) {
         struct g18_indirect_wait_step *st =
            &g18_indirect_state.steps[g18_indirect_state.step_next++];
         if (st->dst && st->count)
            memcpy(st->dst, st->values, st->count * sizeof(uint32_t));
      }
   }
   if (refusal_drain.active) {
      if (refusal_drain.unsent_syncobj) {
         for (unsigned i = 0; i < count; ++i) {
            if (handles[i] == refusal_drain.unsent_syncobj)
               refusal_drain.saw_unsent_wait = true;
         }
      }
      if (refusal_drain.hold_prior) {
         if (timeout == 0)
            return -ETIME;
         CHECK(count == 1 && handles[0] == refusal_drain.prior_syncobj);
         CHECK((flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) != 0);
         CHECK(timeout > 0);
         CHECK(agx_batch_is_submitted(refusal_drain.prior_batch));
         CHECK(refusal_drain.prior_probe->refcnt == 1);
         CHECK(!refusal_drain.probe_closed);
         refusal_drain.drain_waits++;
         refusal_drain.hold_prior = false;
         if (first)
            *first = 0;
         return 0;
      }
   }
   /* Keep submitted batches in flight for the driver's retirement poll. */
   if (timeout == 0 && (hold_submitted || (hold_retirement && first)))
      return -ETIME;
   return __real_drmSyncobjWait(fd, handles, count, timeout, flags, first);
}


static int
inspect_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   calls++;
   struct agx_context *ctx = current_ctx;
   CHECK(submit->in_sync_count == expected_inputs);
   const struct drm_asahi_sync *syncs = (void *)(uintptr_t)submit->syncs;
   if (expected_acquire) {
      CHECK(syncs[0].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(syncs[0].handle == expected_acquire);
   }
   /* Once a context has sibling work, the final submission of a batch also
    * signals the context's cumulative anchor, at a fresh point. */
   if (ctx->sib.anchored && submit->out_sync_count == 4) {
      const struct drm_asahi_sync *anchor =
         &syncs[submit->in_sync_count + 3];
      CHECK(anchor->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ_CUMULATIVE);
      CHECK(anchor->handle == ctx->sib.anchor);
      CHECK(anchor->timeline_value == ctx->sib.anchor_point + 1);
   } else {
      CHECK(submit->out_sync_count == 0 || submit->out_sync_count == 1 ||
            submit->out_sync_count == 3);
   }
   const bool split_hal200 = agx_chip_native_hal200(dev->chip);
   if (submit->out_sync_count == 1) {
      CHECK(syncs[submit->in_sync_count].handle);
      if (split_hal200)
         first_output = syncs[submit->in_sync_count].handle;
   } else if (submit->out_sync_count >= 3) {
      CHECK(syncs[submit->in_sync_count].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(syncs[submit->in_sync_count + 1].sync_type ==
            DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
      CHECK(syncs[submit->in_sync_count + 1].timeline_value != 0);
      CHECK(syncs[submit->in_sync_count + 2].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      if (first_output)
         CHECK(syncs[submit->in_sync_count - 1].handle == first_output);
   }
   unsigned prefix[2] = {0};
   const uint8_t *data = (void *)(uintptr_t)submit->cmdbuf;
   size_t cursor = 0;
   while (cursor < submit->cmdbuf_size) {
      CHECK(submit->cmdbuf_size - cursor >= sizeof(struct drm_asahi_cmd_header));
      const struct drm_asahi_cmd_header *h = (void *)(data + cursor);
      CHECK(h->size <= submit->cmdbuf_size - cursor - sizeof(*h));
      if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         CHECK(h->vdm_barrier == (check_custom_barriers ? expected_vdm_barrier : 0) &&
               h->cdm_barrier == (check_custom_barriers ? expected_cdm_barrier : 0));
         if (recorded_computes.count < ARRAY_SIZE(recorded_computes.size)) {
            const unsigned idx = recorded_computes.count++;
            recorded_computes.size[idx] = h->size;
            const struct drm_asahi_cmd_compute *c =
               (const void *)(data + cursor + sizeof(*h));
            recorded_computes.flags[idx] = c->flags;
            if (h->size == sizeof(struct drm_asahi_cmd_compute_g18)) {
               const struct drm_asahi_cmd_compute_g18 *g =
                  (const void *)(data + cursor + sizeof(*h));
               recorded_computes.resources[idx] = g->resources;
            }
         }
         prefix[1]++;
         computes++;
      } else if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         CHECK(h->vdm_barrier == (prefix[1] ? DRM_ASAHI_BARRIER_NONE
                                            : (check_custom_barriers ? expected_vdm_barrier : 0)));
         CHECK(h->cdm_barrier == (prefix[1] ? 1
                                            : (check_custom_barriers ? expected_cdm_barrier : 0)));
         const size_t expected_render_size =
            dev->chip == AGX_CHIP_G18G ? sizeof(struct drm_asahi_cmd_render)
                                       : agx_render_command_size(dev);
         CHECK(h->size == expected_render_size);
         const struct drm_asahi_cmd_render *r =
            (const void *)(data + cursor + sizeof(*h));
         CHECK(!!(r->flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) ==
               expect_fragment_barriers);
         prefix[0]++;
         renders++;
      } else {
         CHECK(h->cmd_type == DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS);
         CHECK(h->vdm_barrier == DRM_ASAHI_BARRIER_NONE &&
               h->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
      }
      cursor += sizeof(*h) + h->size;
   }
   CHECK(prefix[0] <= 1 && prefix[1] <= 1);
   if (submit->out_sync_count == 1) {
      if (split_hal200)
         expected_inputs++;
      else
         expected_inputs = 0;
   }
   return fail_submit ? -EINVAL : 0;
}

static void
run_batch(struct pipe_context *pctx, bool compute, bool render, bool split,
          bool fail, unsigned bo_count)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pctx->screen);
   struct agx_screen *screen = agx_screen(pctx->screen);
   current_ctx = ctx;
   dev->params.max_commands_per_submission = split ? 1 : 64;
   struct agx_batch *batch = agx_get_batch(ctx);

   /* Sparse, large handles used to allocate gigabytes or overflow growth.
    * These BOs retain a caller reference, so retirement never frees them. */
   struct agx_va va = {.addr = 0x4000};
   struct agx_bo bos[129] = {0};
   CHECK(bo_count <= ARRAY_SIZE(bos));
   for (unsigned i = 0; i < bo_count; i++) {
      bos[i].handle = i ? UINT32_MAX - i : 7;
      bos[i].refcnt = 1;
      bos[i].va = &va;
      bos[i].writer = agx_bo_writer(ctx->queue_id + 1, ctx->dummy_syncobj);
      agx_batch_add_bo(batch, &bos[i]);
      agx_batch_add_bo(batch, &bos[i]);
      CHECK(bos[i].refcnt == 2);
   }
   CHECK(batch->bo_list.set->entries == bo_count);
   CHECK(util_dynarray_num_elements(&batch->bo_list.list, struct agx_bo *) == bo_count);
   CHECK(batch->bo_list.list.capacity <= MAX2(64, bo_count * 2 * sizeof(void *)));
   CHECK(batch->bo_list.set->size < MAX2(32, bo_count * 4));

   /* BO inputs, an explicit acquire, and a cross-context timeline input
    * fill the capacity including both outputs and the split fallback fence. */
   int acquire[2];
   CHECK(pipe(acquire) == 0);
   ctx->in_sync_fd = acquire[0];
   p_atomic_set(&screen->flush_wait_seqid, p_atomic_inc_return(&screen->flush_cur_seqid));
   p_atomic_inc(&screen->flush_pub_gen);
   calls = computes = renders = first_output = 0;
   expected_inputs = bo_count + 2;
   fail_submit = fail;
   expect_fragment_barriers = false;
   memset(&ctx->submit_perf, 0, sizeof(ctx->submit_perf));
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   uint64_t last_seqid = ctx->flush_last_seqid;
   agx_batch_submit(ctx, batch, compute ? &c : NULL, render ? &r : NULL);
   /* A HAL200 kernel limited to one command splits a mixed batch in two
    * (split_compute in agx_batch_submit()). */
   const bool split_compute =
      split && compute && render && agx_chip_native_hal200(dev->chip);
   CHECK(calls == (split_compute ? 2 : 1));
   CHECK(computes == compute && renders == render);
   CHECK(ctx->submit_perf.batches == 1);
   CHECK(ctx->submit_perf.mixed_batches == (compute && render));
   CHECK(ctx->submit_perf.submits == calls);
   CHECK(ctx->submit_perf.failures == fail);
   CHECK(ctx->any_faults == fail);
   CHECK(fail ? ctx->flush_last_seqid == last_seqid :
                ctx->flush_last_seqid > last_seqid);
   close(acquire[1]);
   if (ctx->in_sync_fd >= 0) {
      close(ctx->in_sync_fd);
      ctx->in_sync_fd = -1;
   }
   agx_sync_all(ctx, "submit test retirement");
   for (unsigned i = 0; i < bo_count; i++)
      CHECK(bos[i].refcnt == 1);
   pctx->flush(pctx, NULL, 0);
   CHECK(ctx->submit_perf.submits == 0 && ctx->submit_perf.batches == 0);
}

struct coalesced_record {
   unsigned in_sync_count;
   unsigned in_binary_sync_count;
   unsigned in_timeline_sync_count;
   uint64_t in_timeline_value;
   unsigned out_sync_count;
   unsigned renders;
   unsigned computes;
   unsigned virt_extres_count;
   unsigned att_sets;
   unsigned att_clears;
   uint16_t render_vdm_barriers[32];
   uint16_t render_cdm_barriers[32];
   uint64_t render_flags[32];
   uint64_t render_zls_ctrl[32];
   uint16_t ta_vdm[32], ta_cdm[32];
   uint64_t anchor;
   uint16_t compute_vdm_barriers[32];
   uint16_t compute_cdm_barriers[32];
   uint64_t compute_flags[32];
};

static struct coalesced_record coalesced_log[16];
static unsigned coalesced_calls;
static bool coalesced_fail;
static int exported_acquire_fd = -1;
static uint32_t last_exported_syncobj;
struct late_pub_hook_state {
   bool armed;
   bool ran;
   struct agx_context *ctx_a;
   struct pipe_screen *screen;
   struct pipe_context *pctx_b;
   struct pipe_context *pctx_c;
   uint64_t seq_b;
   uint64_t gen_b;
};
static struct late_pub_hook_state late_pub_hook;

/* The no-op drm-shim stubs DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD; provide a dummy
 * file descriptor so agx_fence_create() and fence_server_sync() can run. */
int
drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   CHECK(handle);
   last_exported_syncobj = handle;
   int dup_fd = exported_acquire_fd >= 0
      ? fcntl(exported_acquire_fd, F_DUPFD_CLOEXEC, 0)
      : open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(dup_fd >= 0);
   *sync_file_fd = dup_fd;
   return 0;
}

static int
inspect_coalesced_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                         struct agx_submit_virt *virt)
{
   /* Deterministic hook for the 3-context late-publication race: pause
    * Context A after it reserved seqid A, run B (flush) and C (wait +
    * retire), then let A finish submitting and flush late. */
   if (late_pub_hook.armed && late_pub_hook.ctx_a &&
       submit->queue_id == late_pub_hook.ctx_a->queue_id) {
      late_pub_hook.armed = false;
      struct agx_screen *ascreen = agx_screen(late_pub_hook.screen);
      struct agx_context *ctx_b = agx_context(late_pub_hook.pctx_b);
      struct agx_context *ctx_c = agx_context(late_pub_hook.pctx_c);
      struct drm_asahi_cmd_render r = {0};

      /* B submits seqid B > seqid A and flushes normally. */
      struct agx_batch *b_b = agx_get_batch(ctx_b);
      agx_batch_queue_or_submit(ctx_b, b_b, NULL, &r);
      late_pub_hook.pctx_b->flush(late_pub_hook.pctx_b, NULL, 0);
      late_pub_hook.seq_b = ctx_b->flush_last_seqid;
      late_pub_hook.gen_b = p_atomic_read(&ascreen->flush_pub_gen);
      CHECK(late_pub_hook.seq_b > 0);
      CHECK(p_atomic_read(&ascreen->flush_wait_seqid) == late_pub_hook.seq_b);
      CHECK(late_pub_hook.gen_b == 1);

      /* C submits waiting on B (deferred flush), completes, and retires. */
      const unsigned c0_idx = coalesced_calls;
      struct agx_batch *b_c0 = agx_get_batch(ctx_c);
      agx_batch_queue_or_submit(ctx_c, b_c0, NULL, &r);
      late_pub_hook.pctx_c->flush(late_pub_hook.pctx_c, NULL,
                                  PIPE_FLUSH_DEFERRED);
      CHECK(coalesced_calls == c0_idx + 1);
      CHECK(coalesced_log[c0_idx].in_sync_count == 1);
      CHECK(coalesced_log[c0_idx].in_timeline_sync_count == 1);
      CHECK(coalesced_log[c0_idx].in_timeline_value == late_pub_hook.seq_b);

      agx_sync_all(ctx_c, "retire c0 before late a");
      CHECK(ctx_c->flush_retired_seqid == late_pub_hook.seq_b);
      CHECK(ctx_c->flush_retired_gen == late_pub_hook.gen_b);

      /* Before A publishes late, C elides the already-retired wait on B. */
      const unsigned c1_idx = coalesced_calls;
      struct agx_batch *b_c1 = agx_get_batch(ctx_c);
      agx_batch_queue_or_submit(ctx_c, b_c1, NULL, &r);
      late_pub_hook.pctx_c->flush(late_pub_hook.pctx_c, NULL,
                                  PIPE_FLUSH_DEFERRED);
      CHECK(coalesced_calls == c1_idx + 1);
      CHECK(coalesced_log[c1_idx].in_sync_count == 0);
      agx_sync_all(ctx_c, "retire c1 before late a");

      /* Keep A's read in flight while A finishes submitting and flushes. */
      hold_submitted = true;
      late_pub_hook.ran = true;
   }

   CHECK(coalesced_calls < ARRAY_SIZE(coalesced_log));
   struct coalesced_record *rec = &coalesced_log[coalesced_calls++];
   memset(rec, 0, sizeof(*rec));
   rec->in_sync_count = submit->in_sync_count;
   rec->virt_extres_count = virt ? virt->extres_count : 0;
   const struct drm_asahi_sync *syncs = (void *)(uintptr_t)submit->syncs;
   for (unsigned i = 0; i < submit->in_sync_count; ++i) {
      if (syncs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ) {
         rec->in_binary_sync_count++;
      } else if (syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ) {
         rec->in_timeline_sync_count++;
         rec->in_timeline_value = syncs[i].timeline_value;
      }
   }
   rec->out_sync_count = submit->out_sync_count;
   for (unsigned i = 0; i < submit->out_sync_count; ++i) {
      const struct drm_asahi_sync *out = &syncs[submit->in_sync_count + i];
      if (out->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ_CUMULATIVE &&
          expected_anchor && out->handle == expected_anchor)
         rec->anchor = out->timeline_value;
   }

   const uint8_t *data = (void *)(uintptr_t)submit->cmdbuf;
   size_t cursor = 0;
   while (cursor < submit->cmdbuf_size) {
      CHECK(submit->cmdbuf_size - cursor >= sizeof(struct drm_asahi_cmd_header));
      const struct drm_asahi_cmd_header *h = (void *)(data + cursor);
      CHECK(h->size <= submit->cmdbuf_size - cursor - sizeof(*h));
      if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         if (rec->renders < ARRAY_SIZE(rec->render_vdm_barriers)) {
            const struct drm_asahi_cmd_render *rc = (const void *)(h + 1);
            rec->render_vdm_barriers[rec->renders] = h->vdm_barrier;
            rec->render_cdm_barriers[rec->renders] = h->cdm_barrier;
            const unsigned i = rec->renders;
            rec->render_flags[i] = rc->flags;
            rec->render_zls_ctrl[i] = rc->zls_ctrl;
            rec->ta_vdm[i] = h->vdm_barrier;
            rec->ta_cdm[i] = h->cdm_barrier;
            if (rc->flags & DRM_ASAHI_RENDER_STAGE_PREFIXES) {
               CHECK(!(rc->flags & (DRM_ASAHI_RENDER_FRAGMENT_BARRIERS |
                                    DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS)));
               if (dev->params.features &
                   DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2) {
                  const struct drm_asahi_cmd_render_staged *r =
                     (const void *)rc;
                  CHECK(h->size == sizeof(*r));
                  rec->ta_vdm[i] = r->stage_prefixes.ta_vdm_barrier;
                  rec->ta_cdm[i] = r->stage_prefixes.ta_cdm_barrier;
                  CHECK(!r->stage_prefixes.ta_prior_cdm &&
                        !r->stage_prefixes.ta_prior_vdm);
               } else {
                  const struct drm_asahi_cmd_render_with_stage_prefixes *r =
                     (const void *)rc;
                  CHECK(dev->params.features &
                        DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES);
                  CHECK(h->size == sizeof(*r));
                  rec->ta_vdm[i] = r->ta_vdm_barrier;
                  rec->ta_cdm[i] = r->ta_cdm_barrier;
                  CHECK(!r->ta_prior_cdm && !r->ta_prior_vdm);
               }
            } else if (rc->flags & DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS) {
               const struct drm_asahi_cmd_render_with_stage_prior *r =
                  (const void *)rc;
               CHECK(h->size == sizeof(*r));
               rec->ta_cdm[i] = r->ta_cdm_barrier;
            } else if (rc->flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) {
               rec->ta_vdm[i] = DRM_ASAHI_BARRIER_NONE;
            }
         }
         rec->renders++;
      } else if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         if (rec->computes < ARRAY_SIZE(rec->compute_vdm_barriers)) {
            const struct drm_asahi_cmd_compute *cc = (const void *)(h + 1);
            rec->compute_vdm_barriers[rec->computes] = h->vdm_barrier;
            rec->compute_cdm_barriers[rec->computes] = h->cdm_barrier;
            rec->compute_flags[rec->computes] = cc->flags;
         }
         rec->computes++;
      } else if (h->cmd_type == DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS) {
         CHECK(h->vdm_barrier == DRM_ASAHI_BARRIER_NONE &&
               h->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
         if (h->size > 0)
            rec->att_sets++;
         else
            rec->att_clears++;
      }
      cursor += sizeof(*h) + h->size;
   }
   return coalesced_fail ? -EINVAL : 0;
}

static void
run_stage_prefix_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved = dev->params.features;
   const bool m5 = agx_chip_g17_m5(dev->chip);
   const uint16_t none = DRM_ASAHI_BARRIER_NONE;
   const uint64_t v1 = DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES;
   const uint64_t v2 = DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   const uint64_t compute = DRM_ASAHI_FEATURE_COMPUTE_STAGE_BARRIERS;
   const uint64_t modes[] = {v1, v2, compute, 0};
   dev->params.max_commands_per_submission = 64;
   dev->ops.submit = inspect_coalesced_submit;
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_resource *buf = pipe_buffer_create(
      screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT, 4096);
   struct pipe_resource *rt = pipe_buffer_create(
      screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT, 4096);
   CHECK(buf && rt);
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};

   for (unsigned mode = 0; mode < ARRAY_SIZE(modes); ++mode) {
      dev->params.features = (saved & ~(v1 | v2 | compute)) | modes[mode] |
                             DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                             DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      coalesced_calls = 0;
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(rt), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      /* A clear targets an attachment, not a vertex input. */
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(buf), 0);
      if (m5) {
         struct agx_cdm_dispatch dispatch = {.end = 4};
         util_dynarray_append(&b->cdm_dispatch, dispatch);
      }
      agx_batch_queue_or_submit(ctx, b, &c, NULL);
      b = agx_get_batch(ctx);
      agx_batch_reads(b, agx_resource(rt));
      agx_batch_reads(b, agx_resource(buf));
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      /* The same compute output used as a vertex input retains the wait. */
      for (unsigned binding = 0; binding < 4; ++binding) {
         b = agx_get_batch(ctx);
         struct agx_stage *vs = &ctx->stage[MESA_SHADER_VERTEX];
         if (binding == 0) {
            struct agx_vertex_elements attr = {.num_attribs = 1};
            attr.key[0].format = PIPE_FORMAT_R32_FLOAT;
            ctx->attributes = &attr;
            ctx->vb_mask = 1;
            ctx->vertex_buffers[0].buffer.resource = buf;
            agx_upload_vbos(b);
            ctx->vertex_buffers[0].buffer.resource = NULL;
            ctx->vb_mask = 0;
            ctx->attributes = NULL;
         } else if (binding == 1) {
            vs->cb_mask = 1;
            vs->cb[0] =
               (struct pipe_constant_buffer){.buffer = buf, .buffer_size = 16};
            agx_set_cbuf_uniforms(b, MESA_SHADER_VERTEX);
            vs->cb[0] = (struct pipe_constant_buffer){0};
            vs->cb_mask = 0;
         } else if (binding == 2) {
            vs->ssbo[0] =
               (struct pipe_shader_buffer){.buffer = buf, .buffer_size = 16};
            agx_set_ssbo_uniforms(b, MESA_SHADER_VERTEX);
            vs->ssbo[0] = (struct pipe_shader_buffer){0};
         } else {
            /* Shared by sampled textures, indices and indirect arguments. */
            agx_batch_reads_stage(b, agx_resource(buf), MESA_SHADER_VERTEX);
         }
         CHECK(b->vtx_needs_compute_barrier);
         agx_batch_reads(b, agx_resource(rt));
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
      }

      hold_submitted = true;
      if (m5) {
         b = agx_get_batch(ctx);
         b->vs_preamble_scratch = 16;
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         /* Submit the TPS batch in the first group so the next disjoint render
          * lands in a second ioctl while TPS is in flight. */
         agx_submit_pending(ctx);
         b = agx_get_batch(ctx);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         /* A later barrier must not retroactively order this render. */
         agx_memory_barrier(pctx, PIPE_BARRIER_FRAMEBUFFER);
      }

      agx_submit_pending(ctx);
      const struct coalesced_record *log = coalesced_log;
      CHECK(coalesced_calls == (m5 ? 2 : 1) && log->computes == 1);
      CHECK(log->render_vdm_barriers[1] == 1 &&
            log->render_cdm_barriers[1] == 1);
      CHECK(!!(log->render_flags[1] & DRM_ASAHI_RENDER_STAGE_PREFIXES) ==
            (mode < 2));
      CHECK(log->ta_vdm[1] == (m5 || mode == 2 ? 1 : none));
      CHECK(log->ta_cdm[1] == (mode < 2 || (mode == 2 && !m5) ? none : 1));
      for (unsigned i = 2; i < 6; ++i)
         CHECK(log->ta_cdm[i] == 1);
      if (m5) {
         /* The eighth command (TPS) ends the first group. A disjoint
          * render in the next ioctl can overlap even with it in flight. */
         CHECK(log->renders == 7 && log->ta_vdm[6] == 6);
         CHECK(log[1].renders == 1 && log[1].ta_vdm[0] == none);
         CHECK(!(log->render_flags[1] & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));
      }

      /* Same producer, now in a prior ioctl. */
      b = agx_get_batch(ctx);
      agx_batch_reads_stage(b, agx_resource(buf), MESA_SHADER_VERTEX);
      agx_batch_reads_stage(b, agx_resource(rt), MESA_SHADER_FRAGMENT);
      CHECK(b->vtx_needs_compute_barrier && !b->vtx_needs_render_barrier);
      ctx->batch = NULL;
      agx_batch_submit(ctx, b, NULL, &r);
      const struct coalesced_record *direct = &log[coalesced_calls - 1];
      CHECK(direct->renders == 1 && direct->ta_cdm[0] == 0);
      CHECK(direct->ta_vdm[0] == (m5 ? 0 : none));
      hold_submitted = false;
      agx_sync_all(ctx, "stage prefixes");
   }

   pipe_resource_reference(&buf, NULL);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
   dev->params.features = saved;
}

static void
check_coalescing_limits(struct agx_context *ctx)
{
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   coalesced_calls = 0;

   /* Twenty-two batches, twenty-three hardware commands including a mixed prepass. */
   for (unsigned i = 0; i < 22; ++i) {
      struct agx_batch *b = agx_get_batch(ctx);
      b->draws = 1;
      agx_batch_queue_or_submit(ctx, b, i == 0 ? &c : NULL, &r);
      CHECK(!coalesced_calls);
   }
   CHECK(ctx->pending.hw_cmds == 23);
   agx_batch_queue_or_submit(ctx, agx_get_compute_batch(ctx), &c, NULL);
   CHECK(coalesced_calls == 1 && !ctx->pending.hw_cmds);
   CHECK(coalesced_log[0].renders == 22 && coalesced_log[0].computes == 2);

   struct agx_batch *b = agx_get_batch(ctx);
   b->draws = 15;
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 1 && ctx->pending.hw_cmds == 1);
   b = agx_get_batch(ctx);
   b->draws = 16;
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 2 && !ctx->pending.hw_cmds);
   CHECK(coalesced_log[1].renders == 2);
   agx_sync_all(ctx, "bounded coalescing");
}

static void
check_vertex_dependencies(struct agx_context *ctx)
{
   const uint16_t none = DRM_ASAHI_BARRIER_NONE;
   const unsigned barriers[] = {
      PIPE_BARRIER_FRAMEBUFFER | PIPE_BARRIER_TEXTURE,
      PIPE_BARRIER_VERTEX_BUFFER | PIPE_BARRIER_INDEX_BUFFER |
         PIPE_BARRIER_INDIRECT_BUFFER | PIPE_BARRIER_CONSTANT_BUFFER |
         PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE,
   };
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   struct pipe_resource *buf[3];
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i) {
      buf[i] = pipe_buffer_create(ctx->base.screen, PIPE_BIND_SHADER_BUFFER,
                                  PIPE_USAGE_DEFAULT, 4096);
      CHECK(buf[i]);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(barriers); ++i) {
      coalesced_calls = 0;
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes_storage_range(b, agx_resource(buf[0]), 0, 16);
      b->incoherent_writes = true;
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      struct pipe_image_view image = {
         .resource = buf[1], .shader_access = PIPE_IMAGE_ACCESS_WRITE,
         .format = PIPE_FORMAT_R32_UINT, .u.buf.size = 16,
      };
      agx_batch_track_image(b, MESA_SHADER_COMPUTE, &image, true);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);
      ctx->base.memory_barrier(&ctx->base, barriers[i]);

      /* The same two outputs go to fragment, vertex fetch, then a VS
       * image. Keep both header waits, deferring only the unused TA ones. */
      b = agx_get_batch(ctx);
      agx_batch_reads_stage(b, agx_resource(buf[0]), MESA_SHADER_FRAGMENT);
      agx_batch_reads_stage(b, agx_resource(buf[1]), MESA_SHADER_FRAGMENT);
      agx_batch_reads_stage(b, agx_resource(buf[2]), MESA_SHADER_VERTEX);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      b = agx_get_batch(ctx);
      agx_batch_reads_stage(b, agx_resource(buf[0]), MESA_SHADER_VERTEX);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      b = agx_get_batch(ctx);
      image.shader_access = PIPE_IMAGE_ACCESS_READ;
      agx_batch_track_image(b, MESA_SHADER_VERTEX, &image, false);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);

      const struct coalesced_record *log = coalesced_log;
      CHECK(coalesced_calls == 1 && log->renders == 4 && log->computes == 1);
      CHECK(log->render_flags[1] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
      CHECK(log->render_vdm_barriers[1] == 1 && log->render_cdm_barriers[1] == 1);
      CHECK(log->ta_vdm[1] == none && log->ta_cdm[1] == none);
      CHECK(log->ta_vdm[2] == 1 && log->ta_cdm[2] == none);
      CHECK(log->ta_vdm[3] == none && log->ta_cdm[3] == 1);
      agx_sync_all(ctx, "vertex dependencies after memory barrier");
   }
   for (unsigned i = 0; i < ARRAY_SIZE(buf); ++i)
      pipe_resource_reference(&buf[i], NULL);
}

static pipe_draw_func post_barrier_orig_draw;
static unsigned post_barrier_draw_calls;

static void
observe_post_barrier_draws(struct pipe_context *pipe,
                           const struct pipe_draw_info *info,
                           unsigned drawid,
                           const struct pipe_draw_indirect_info *indirect,
                           const struct pipe_draw_start_count_bias *draws,
                           unsigned num_draws)
{
   struct agx_context *ctx = agx_context(pipe);

   post_barrier_orig_draw(pipe, info, drawid, indirect, draws, num_draws);
   struct agx_batch *batch = ctx->batch;
   CHECK(batch && agx_batch_is_active(batch));
   uint64_t before = batch->work_barriers.shader_epoch;

   /* Barrier while the render batch stays open (!incoherent_writes), then a
    * repeat draw with clean descriptors (agx_draw_vbo_repeat). */
   agx_memory_barrier(pipe, PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE);
   CHECK(ctx->shader_barrier_epoch > before);
   CHECK(ctx->batch == batch);
   CHECK(batch->work_barriers.shader_epoch == before);
   post_barrier_orig_draw(pipe, info, drawid, indirect, draws, num_draws);
   CHECK(ctx->batch == batch);
   CHECK(batch->work_barriers.shader_epoch == ctx->shader_barrier_epoch);

   /* Barrier again, invalidate repeat template so the next draw takes
    * agx_draw_vbo() directly with unchanged descriptor state (stage.dirty == 0). */
   before = batch->work_barriers.shader_epoch;
   batch->repeat.valid = false;
   agx_memory_barrier(pipe, PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE);
   CHECK(ctx->shader_barrier_epoch > before);
   CHECK(ctx->batch == batch);
   CHECK(batch->work_barriers.shader_epoch == before);
   post_barrier_orig_draw(pipe, info, drawid, indirect, draws, num_draws);
   CHECK(ctx->batch == batch);
   CHECK(batch->work_barriers.shader_epoch == ctx->shader_barrier_epoch);

   post_barrier_draw_calls++;
}

static void
run_post_barrier_single_draw_check(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_Z24_UNORM_S8_UINT,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *dst = screen->resource_create(screen, &tmpl);
   struct pipe_resource *src = screen->resource_create(screen, &tmpl);
   CHECK(src && dst);
   agx_resource_set_valid(agx_resource(src), 0);
   agx_resource_set_valid(agx_resource(dst), 0);

   post_barrier_orig_draw = pctx->draw_vbo;
   post_barrier_draw_calls = 0;
   pctx->draw_vbo = observe_post_barrier_draws;

   const struct pipe_box box = {.width = 128, .height = 64, .depth = 1};
   struct pipe_blit_info blit = {
      .src = {
         .resource = src,
         .format = src->format,
         .box = box,
      },
      .dst = {
         .resource = dst,
         .format = dst->format,
         .box = box,
      },
      .mask = PIPE_MASK_Z,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   pctx->blit(pctx, &blit);
   CHECK(post_barrier_draw_calls == 1);

   pctx->draw_vbo = post_barrier_orig_draw;
   pctx->flush(pctx, NULL, 0);
   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
   pctx->destroy(pctx);
}

static void
run_unanchored_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved = dev->params.features;
   const uint16_t none = DRM_ASAHI_BARRIER_NONE;
   dev->params.features = (saved & ~DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL) |
                          DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                          DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                          DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                          DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   dev->ops.submit = inspect_coalesced_submit;
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   CHECK(ctx->sib.anchor && !ctx->sib.anchored);
   check_coalescing_limits(ctx);
   check_vertex_dependencies(ctx);
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   struct agx_resource res[3] = {0};
   struct agx_va va = {.addr = 0x8000};
   struct agx_bo bos[3] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(bos); i++) {
      bos[i] = (struct agx_bo){.handle = 100 + i, .refcnt = 1, .va = &va};
      res[i].base.b.screen = screen;
      res[i].base.b.target = PIPE_BUFFER;
      res[i].bo = &bos[i];
   }

   coalesced_calls = 0;
   struct agx_batch *b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[1], 0);
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   b = agx_get_compute_batch(ctx);
   agx_batch_reads(b, &res[0]);
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   agx_batch_reads(b, &res[1]);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[1], 0);
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   CHECK(coalesced_calls == 0);

   /* An unsignaled shared pass must not put a sync on these six commands. */
   int unsignaled_shared[2];
   CHECK(pipe(unsignaled_shared) == 0);
   shared_fd = unsignaled_shared[0];
   released = false;
   bos[2].prime_fd = shared_fd;
   bos[2].flags = AGX_BO_SHARED;
   hold_submitted = true;
   b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[2], 0);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 2 && released);
   CHECK(agx_batch_is_submitted(b) && !b->barrier_untracked);
   const struct coalesced_record *log = coalesced_log;
   CHECK(!log->in_sync_count && log->renders == 3 && log->computes == 3);
   CHECK(log->compute_vdm_barriers[0] == none &&
         log->compute_cdm_barriers[0] == none);
   CHECK(log->compute_vdm_barriers[1] == 1 &&
         log->compute_cdm_barriers[1] == none);
   CHECK(log->render_vdm_barriers[2] == 1 && log->render_cdm_barriers[2] == 2);
   CHECK(log->render_flags[2] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
   CHECK(log->ta_vdm[2] == none && log->ta_cdm[2] == none);
   CHECK(log->compute_vdm_barriers[2] == 3 &&
         log->compute_cdm_barriers[2] == 1);
   CHECK(log[1].in_binary_sync_count == 1 && log[1].renders == 1);
   CHECK(!(log[1].render_flags[0] & DRM_ASAHI_RENDER_STAGE_PREFIXES));
   /* The shared writer is still live. The next frame's private render
    * only waits for the earlier private output in its fragment stage. */
   b = agx_get_batch(ctx);
   agx_batch_reads_stage(b, &res[0], MESA_SHADER_FRAGMENT);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 3 && !log[2].in_sync_count);
   CHECK(log[2].render_flags[0] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
   CHECK(log[2].render_vdm_barriers[0] == 0 &&
         log[2].render_cdm_barriers[0] == none && log[2].ta_vdm[0] == none);

   /* Reusing the shared BO itself must reacquire and order tiling. */
   b = agx_get_batch(ctx);
   agx_batch_reads_stage(b, &res[2], MESA_SHADER_VERTEX);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 4 && log[3].in_binary_sync_count == 1);
   CHECK(log[3].ta_vdm[0] == 0 && log[3].ta_cdm[0] == 0);
   hold_submitted = false;
   agx_sync_all(ctx, "shared submit");
   close(unsignaled_shared[0]);
   close(unsignaled_shared[1]);
   shared_fd = -1;
   bos[2].prime_fd = -1;
   bos[2].flags = 0;

   /* Timestamp publication is a retirement side effect. Only global
    * addressing must block TA even without an explicit vertex BO. */
   coalesced_calls = 0;
   uint64_t times[2] = {0, UINT64_MAX};
   struct agx_query query = {
      .type = PIPE_QUERY_TIMESTAMP, .bo = &bos[0], .ptr.cpu = times,
   };
   b = agx_get_batch(ctx);
   agx_batch_add_timestamp_query(b, &query);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   struct pipe_resource *global = NULL;
   util_dynarray_append(&ctx->global_buffers, global);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   util_dynarray_clear(&ctx->global_buffers);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 1 && log->renders == 2);
   CHECK(log->render_flags[0] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
   CHECK(log->ta_vdm[0] == none && log->ta_cdm[0] == none);
   CHECK(log->ta_vdm[1] == 1 && log->ta_cdm[1] == 0);
   agx_sync_all(ctx, "timestamp and global bindings");

   /* A real full-surface clear begins as a graphics batch. Its conversion
    * at flush must leave a compute producer for both attachment types. */
   if (agx_precomp_launchable(ctx, LIBAGX_FAST_CLEAR(2, 0))) {
      for (unsigned depth = 0; depth < 2; ++depth) {
         struct pipe_resource templ = {
            .target = PIPE_TEXTURE_2D,
            .format =
               depth ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 256,
            .height0 = 256,
            .depth0 = 1,
            .array_size = 1,
            .nr_samples = 1,
            .nr_storage_samples = 1,
            .bind = PIPE_BIND_SAMPLER_VIEW |
                    (depth ? PIPE_BIND_DEPTH_STENCIL : PIPE_BIND_RENDER_TARGET),
         };
         struct pipe_resource *tex = screen->resource_create(screen, &templ);
         CHECK(tex);
         struct pipe_framebuffer_state fb = {
            .width = 256,
            .height = 256,
            .layers = 1,
            .samples = 1,
            .nr_cbufs = !depth,
         };
         struct pipe_surface *surf = depth ? &fb.zsbuf : &fb.cbufs[0];
         surf->texture = tex;
         surf->format = templ.format;
         pctx->set_framebuffer_state(pctx, &fb);
         coalesced_calls = 0;
         const union pipe_color_union color = {.f = {0.5f, 0.5f, 0.5f, 1.0f}};
         pctx->clear(pctx, depth ? PIPE_CLEAR_DEPTH : PIPE_CLEAR_COLOR0, 0xf, 0,
                     NULL, &color, 0.5, 0);
         CHECK(ctx->batch);
         agx_flush_batch(ctx, ctx->batch);
         b = agx_get_batch(ctx);
         agx_batch_init_state(b);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         agx_submit_pending(ctx);
         CHECK(coalesced_calls == 1 && log->computes == 1 && log->renders == 1);
         CHECK(log->render_cdm_barriers[0] == 1 && log->ta_cdm[0] == none);
         agx_sync_all(ctx, "fast clear attachment");
         pipe_resource_reference(&tex, NULL);
      }
      struct pipe_framebuffer_state empty = {0};
      pctx->set_framebuffer_state(pctx, &empty);
   }

   /* Only the conflicting command in the next group waits on an earlier
    * ioctl. A query orders both subqueues without a vertex dependency. */
   coalesced_calls = 0;
   hold_submitted = true;
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   agx_batch_submit(ctx, b, &c, NULL);
   CHECK(log->compute_vdm_barriers[0] == none &&
         log->compute_cdm_barriers[0] == none);
   b = agx_get_batch(ctx);
   agx_batch_reads(b, &res[1]);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_batch(ctx);
   agx_batch_reads(b, &res[0]);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   b = agx_get_compute_batch(ctx);
   b->query_access = true;
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   agx_submit_pending(ctx);
   CHECK(log[1].render_cdm_barriers[0] == none);
   CHECK(log[1].render_cdm_barriers[1] == 0 && log[1].ta_cdm[1] == none);
   CHECK(log[1].compute_vdm_barriers[0] == 2 &&
         log[1].compute_cdm_barriers[0] == 0);
   CHECK(log[1].render_vdm_barriers[2] == 2 &&
         log[1].render_cdm_barriers[2] == 1);
   CHECK(log[1].ta_vdm[2] == none && log[1].ta_cdm[2] == none);
   hold_submitted = false;
   agx_sync_all(ctx, "per-command waits");

   coalesced_calls = 0;
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes_storage(b, &res[0], 0);
   b->incoherent_writes = true;
   struct agx_batch *reader = agx_get_batch(ctx);
   agx_batch_reads(reader, &res[0]);
   agx_batch_reads(reader, &res[1]);
   agx_memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
   CHECK(agx_batch_is_queued(b));
   CHECK(agx_batch_is_active(reader) && ctx->pending_shader_readers);
   agx_batch_queue_or_submit(ctx, reader, NULL, &r);
   agx_flush_shader_readers(ctx);
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes_storage(b, &res[0], 0);
   agx_batch_writes_storage(b, &res[1], 0);
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   hold_submitted = true;
   agx_submit_pending(ctx);
   CHECK(log->render_cdm_barriers[0] == 1 && log->ta_cdm[0] == none);
   CHECK(log->compute_vdm_barriers[1] == 1);
   CHECK(log->compute_cdm_barriers[1] == 1);
   /* Disjoint unanchored render does not stall on tracked SHADER_BUFFER barrier. */
   b = agx_get_batch(ctx);
   ctx->batch = NULL;
   agx_batch_submit(ctx, b, NULL, &r);
   CHECK(log[1].render_cdm_barriers[0] == none &&
         log[1].render_vdm_barriers[0] == none);
   CHECK(log[1].ta_cdm[0] == none && log[1].ta_vdm[0] == none);
   /* Untracked MAPPED_BUFFER barrier still forces an unanchored render wait. */
   agx_memory_barrier(pctx, PIPE_BARRIER_MAPPED_BUFFER);
   b = agx_get_batch(ctx);
   ctx->batch = NULL;
   agx_batch_submit(ctx, b, NULL, &r);
   CHECK(log[2].render_cdm_barriers[0] == 0 &&
         log[2].render_vdm_barriers[0] == 0);
   CHECK(log[2].ta_cdm[0] == none && log[2].ta_vdm[0] == none);
   hold_submitted = false;
   agx_sync_all(ctx, "unanchored barrier");

   /* Keep the active reader until a later shader store needs ordering. */
   coalesced_calls = 0;
   reader = agx_get_compute_batch(ctx);
   agx_batch_init_state(reader);
   agx_batch_reads(reader, &res[1]);
   agx_memory_barrier(pctx, PIPE_BARRIER_IMAGE);
   CHECK(agx_batch_is_active(reader));
   agx_flush_shader_readers(ctx);
   CHECK(agx_batch_is_queued(reader));
   /* Disjoint post-barrier image store does not stall on reader of res[1]. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes_storage(b, &res[0], 0);
   b->incoherent_writes = true;
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   /* Conflicting post-barrier image store to res[1] still orders after reader. */
   struct agx_batch *war = agx_get_compute_batch(ctx);
   war->initialized = true;
   agx_batch_writes_storage(war, &res[1], 0);
   war->incoherent_writes = true;
   agx_batch_queue_or_submit(ctx, war, &c, NULL);
   agx_submit_pending(ctx);
   CHECK(log->computes == 3);
   CHECK(log->compute_cdm_barriers[1] == none);
   CHECK(log->compute_cdm_barriers[2] == 1);
   agx_sync_all(ctx, "deferred image barrier");

   /* Disjoint batches recorded before a tracked shader barrier must not
    * serialize on each other or stall a disjoint post-barrier batch, while a
    * conflicting post-barrier batch orders after the conflicting producer. */
   coalesced_calls = 0;
   struct pipe_framebuffer_state saved_fb = ctx->framebuffer;
   ctx->framebuffer.width = 64;
   ctx->batch = NULL;
   struct agx_batch *pre0 = agx_get_batch(ctx);
   pre0->initialized = true;
   agx_batch_writes(pre0, &res[0], 0);
   ctx->framebuffer.width = 128;
   ctx->batch = NULL;
   struct agx_batch *pre1 = agx_get_batch(ctx);
   pre1->initialized = true;
   CHECK(pre1 != pre0);
   agx_batch_writes(pre1, &res[1], 0);
   agx_memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER | PIPE_BARRIER_IMAGE);
   agx_batch_queue_or_submit(ctx, pre0, &c, NULL);
   agx_batch_queue_or_submit(ctx, pre1, &c, NULL);
   struct agx_batch *post = agx_get_compute_batch(ctx);
   post->initialized = true;
   agx_batch_writes_storage(post, &res[2], 0);
   post->incoherent_writes = true;
   agx_batch_queue_or_submit(ctx, post, &c, NULL);
   struct agx_batch *post_dep = agx_get_compute_batch(ctx);
   post_dep->initialized = true;
   agx_batch_reads(post_dep, &res[1]);
   agx_batch_queue_or_submit(ctx, post_dep, &c, NULL);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 1 && log->computes == 4);
   CHECK(log->compute_cdm_barriers[0] == none);
   CHECK(log->compute_cdm_barriers[1] == none);
   CHECK(log->compute_cdm_barriers[2] == none);
   CHECK(log->compute_cdm_barriers[3] == 2);
   agx_sync_all(ctx, "pre-barrier disjoint flush");

   /* Untracked barrier domains (e.g. MAPPED_BUFFER) still enforce global
    * ordering across disjoint batches recorded before and after the barrier,
    * including an active pre-barrier batch that receives post-barrier work. */
   coalesced_calls = 0;
   ctx->framebuffer.width = 64;
   ctx->batch = NULL;
   pre0 = agx_get_batch(ctx);
   pre0->initialized = true;
   agx_batch_writes(pre0, &res[0], 0);
   ctx->framebuffer.width = 128;
   ctx->batch = NULL;
   pre1 = agx_get_batch(ctx);
   pre1->initialized = true;
   CHECK(pre1 != pre0);
   agx_batch_writes(pre1, &res[1], 0);
   agx_memory_barrier(pctx, PIPE_BARRIER_MAPPED_BUFFER);
   agx_batch_reads(pre1, &res[2]);
   agx_batch_queue_or_submit(ctx, pre0, &c, NULL);
   agx_batch_queue_or_submit(ctx, pre1, &c, NULL);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 1 && log->computes == 2);
   CHECK(log->compute_cdm_barriers[0] == none);
   CHECK(log->compute_cdm_barriers[1] == 1);
   ctx->framebuffer = saved_fb;
   ctx->batch = NULL;
   agx_sync_all(ctx, "post-barrier work update");

   /* A foreign writer and a new timeline publication each start their
    * own group without attaching an acquire to an earlier render. */
   coalesced_calls = 0;
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   bos[2].writer = agx_bo_writer(ctx->queue_id + 1, ctx->dummy_syncobj);
   b = agx_get_batch(ctx);
   agx_batch_add_bo(b, &bos[2]);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   CHECK(coalesced_calls == 2 && !log[0].in_sync_count);
   CHECK(log[1].in_binary_sync_count == 1);
   bos[2].writer = 0;
   agx_sync_all(ctx, "foreign writer");

   coalesced_calls = 0;
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   struct agx_screen *ascreen = agx_screen(screen);
   hold_submitted = true;
   uint64_t point = p_atomic_inc_return(&ascreen->flush_cur_seqid);
   p_atomic_set(&ascreen->flush_wait_seqid, point);
   p_atomic_inc(&ascreen->flush_pub_gen);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 2 && !log[0].in_sync_count);
   CHECK(log[1].in_timeline_value == point);
   CHECK(!b->barrier_untracked);
   b = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b, NULL, &r);
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 3 && log[2].in_timeline_value == point);
   hold_submitted = false;
   agx_sync_all(ctx, "foreign publication");
   CHECK(ctx->flush_retired_seqid == point);
   p_atomic_set(&ascreen->flush_wait_seqid, 0);

   coalesced_calls = 0;
   b = agx_get_compute_batch(ctx);
   b->storage_dispatches = 1;
   b->storage_min_threads = AGX_SIBLING_COMPUTE_MIN_THREADS - 1;
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   CHECK(agx_batch_is_queued(b) && !ctx->sib.anchored);
   expected_anchor = ctx->sib.anchor;
   b = agx_get_compute_batch(ctx);
   b->storage_dispatches = 1;
   b->storage_min_threads = AGX_SIBLING_COMPUTE_MIN_THREADS;
   agx_batch_queue_or_submit(ctx, b, &c, NULL);
   CHECK(coalesced_calls == 2 && ctx->sib.anchored);
   CHECK(log[0].compute_vdm_barriers[0] == none && !log[0].anchor);
   CHECK(log[1].anchor == ctx->sib.anchor_point && log[1].anchor == 2);
   CHECK(log[1].compute_vdm_barriers[0] == 0 &&
         log[1].compute_cdm_barriers[0] == 0);
   expected_anchor = 0;
   agx_sync_all(ctx, "anchor activation");
   pctx->destroy(pctx);
   dev->params.features = saved;
}

static void
run_coalesced_tests(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const bool agx3 =
      agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev);
   const uint16_t none = agx3 ? DRM_ASAHI_BARRIER_NONE : 0;
   dev->ops.submit = inspect_coalesced_submit;
   dev->params.max_commands_per_submission = 64;

   /* 1. Multi-batch render + compute coalescing + SET_FRAGMENT_ATTACHMENTS clear */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      /* Earlier scenarios leave a cross-context flush wait on the shared
       * screen, which correctly disables barrier elision. Start clean. */
      p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
      ctx->flush_my_seqid = 0;
      ctx->flush_other_seqid = 0;
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 16,
         .height0 = 16,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *tex = screen->resource_create(screen, &templ);
      CHECK(tex);

      struct pipe_framebuffer_state fb_att = {
         .width = 16,
         .height = 16,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex, .format = templ.format},
      };
      struct pipe_framebuffer_state fb_none = {.width = 16, .height = 16};

      coalesced_calls = 0;
      coalesced_fail = false;
      struct drm_asahi_cmd_render r = {0};
      struct drm_asahi_cmd_compute c = {0};

      /* Batch 0: render with attachment */
      pctx->set_framebuffer_state(pctx, &fb_att);
      struct agx_batch *b0 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b0));

      /* Batch 1: attachmentless render (must clear fragment attachments) */
      pctx->set_framebuffer_state(pctx, &fb_none);
      struct agx_batch *b1 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b1));

      /* Batch 2: compute-only batch */
      struct agx_batch *b2 = agx_get_compute_batch(ctx);
      agx_batch_queue_or_submit(ctx, b2, &c, NULL);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b2));

      /* Batch 3: mixed compute + render batch */
      pctx->set_framebuffer_state(pctx, &fb_att);
      struct agx_batch *b3 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b3, &c, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b3));

      /* Hold retirement so the exported fence snapshots the last group. */
      struct pipe_fence_handle *group_fence = NULL;
      hold_submitted = true;
      pctx->flush(pctx, &group_fence, 0);
      CHECK(group_fence && b3->exported_fence == group_fence);
      CHECK(group_fence->syncobj && !p_atomic_read(&group_fence->signaled));
      CHECK(coalesced_calls == 1);
      CHECK(coalesced_log[0].renders == 3 && coalesced_log[0].computes == 2);
      CHECK(coalesced_log[0].out_sync_count == 4 + 2);
      CHECK(coalesced_log[0].att_sets == 2 && coalesced_log[0].att_clears == 1);
      CHECK(coalesced_log[0].render_vdm_barriers[0] == none &&
            coalesced_log[0].render_cdm_barriers[0] == none);
      CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1) &&
            coalesced_log[0].render_cdm_barriers[1] == none);
      CHECK(coalesced_log[0].compute_vdm_barriers[0] == (agx3 ? none : 2) &&
            coalesced_log[0].compute_cdm_barriers[0] == none);
      CHECK(coalesced_log[0].compute_vdm_barriers[1] == (agx3 ? none : 2) &&
            coalesced_log[0].compute_cdm_barriers[1] == (agx3 ? none : 1));
      CHECK(coalesced_log[0].render_vdm_barriers[2] == DRM_ASAHI_BARRIER_NONE &&
            coalesced_log[0].render_cdm_barriers[2] == 2);

      hold_submitted = false;
      agx_sync_all(ctx, "coalesced test 1");
      CHECK(p_atomic_read(&group_fence->signaled));
      screen->fence_reference(screen, &group_fence, NULL);
      pipe_resource_reference(&tex, NULL);
      pctx->destroy(pctx);
   }

   /* 2. Command-limit overflow splits cleanly across submissions. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      dev->params.max_commands_per_submission = 3;
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};

      coalesced_calls = 0;
      coalesced_fail = false;
      for (unsigned i = 0; i < 5; ++i) {
         struct agx_batch *b = agx_get_batch(ctx);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
      }
      /* 4th batch overflowed limit=3 and flushed first 3. */
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 3);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 2 && coalesced_log[1].renders == 2);
      dev->params.max_commands_per_submission = 64;
      agx_sync_all(ctx, "coalesced overflow");
      pctx->destroy(pctx);
   }

   /* 3. fence_server_sync drains prior queued batches before attaching in_sync. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};

      coalesced_calls = 0;
      coalesced_fail = false;
      struct agx_batch *b0 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      CHECK(coalesced_calls == 0);

      struct pipe_fence_handle *f = agx_fence_create(ctx);
      /* agx_fence_create drained b0 already. */
      CHECK(f && coalesced_calls == 1 && coalesced_log[0].renders == 1);

      struct agx_batch *b1 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      CHECK(coalesced_calls == 1);
      int acquire[2];
      CHECK(pipe(acquire) == 0);
      exported_acquire_fd = acquire[0];
      pctx->fence_server_sync(pctx, f, 0);
      exported_acquire_fd = -1;
      /* fence_server_sync must have drained b1 before recording in_sync_fd,
       * while a subsequent batch b2 receives the explicit acquire fence.
       * Retiring b0 may drop a stale cross-context timeline wait on b1, so
       * verify the binary acquire sync count directly as well. */
      CHECK(coalesced_calls == 2 && coalesced_log[1].renders == 1);
      CHECK(coalesced_log[0].in_binary_sync_count == 0);
      CHECK(coalesced_log[1].in_binary_sync_count == 0);
      CHECK(coalesced_log[1].in_sync_count <= coalesced_log[0].in_sync_count);

      struct agx_batch *b2 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b2, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 3 && coalesced_log[2].renders == 1);
      CHECK(coalesced_log[2].in_binary_sync_count == 1);
      CHECK(coalesced_log[2].in_sync_count ==
            coalesced_log[1].in_sync_count + 1);
      struct agx_batch *b3 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b3, NULL, &r);
      CHECK(coalesced_calls == 4 && coalesced_log[3].in_binary_sync_count == 1);
      CHECK(write(acquire[1], "x", 1) == 1);
      close(acquire[0]);
      close(acquire[1]);
      screen->fence_reference(screen, &f, NULL);
      agx_sync_all(ctx, "coalesced fence");
      pctx->destroy(pctx);
   }

   /* 4. Failed coalesced submission retires all queued batches cleanly. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};

      coalesced_calls = 0;
      coalesced_fail = true;
      struct agx_batch *b0 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      struct agx_batch *b1 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1);
      CHECK(ctx->any_faults);
      CHECK(!agx_batch_is_queued(b0) && !agx_batch_is_queued(b1));
      CHECK(!agx_batch_is_submitted(b0) && !agx_batch_is_submitted(b1));
      coalesced_fail = false;
      pctx->destroy(pctx);
   }

   /* 5. DRM_ASAHI_RENDER_FRAGMENT_BARRIERS and DRM_ASAHI_RENDER_FEW_PRIMITIVES */
   {
      const uint64_t saved_features = dev->params.features;
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
      ctx->flush_my_seqid = 0;
      ctx->flush_other_seqid = 0;
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 16,
         .height0 = 16,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *tex = screen->resource_create(screen, &templ);
      CHECK(tex);
      struct agx_resource *rsrc = agx_resource(tex);

      struct pipe_framebuffer_state fb = {
         .width = 16,
         .height = 16,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex, .format = templ.format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};
      struct drm_asahi_cmd_compute c = {0};

      dev->params.features = saved_features |
                             DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                             DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      coalesced_calls = 0;
      coalesced_fail = false;

      /* Render 0 writes tex; disjoint on AGX3 -> flag clear on AGX3, set otherwise. */
      struct agx_batch *b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, rsrc, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);

      /* Render 1 consumes render 0's output only in fragment. */
      struct agx_batch *b1 = agx_get_batch(ctx);
      agx_batch_reads(b1, rsrc);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);

      /* Render 2 reads render-written tex in VS -> flag suppressed. */
      struct agx_batch *b2 = agx_get_batch(ctx);
      agx_batch_reads(b2, rsrc);
      agx_batch_note_vtx_read(b2, rsrc);
      CHECK(b2->vtx_needs_render_barrier);
      agx_batch_queue_or_submit(ctx, b2, NULL, &r);

      /* Render 3 is mixed compute+render (vdm_barrier == NONE) -> flag clear. */
      struct agx_batch *b3 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b3, &c, &r);

      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 4);
      CHECK(!!(coalesced_log[0].render_flags[0] &
               DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
      CHECK(coalesced_log[0].render_flags[1] &
            DRM_ASAHI_RENDER_FRAGMENT_BARRIERS);
      CHECK(!(coalesced_log[0].render_flags[2] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));
      CHECK(!(coalesced_log[0].render_flags[3] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));

      /* Once the prior render retires, reading tex in VS no longer forces a
       * stale render barrier. */
      agx_sync_all(ctx, "retire render writer");
      coalesced_calls = 0;
      struct agx_batch *b_after = agx_get_batch(ctx);
      agx_batch_note_vtx_read(b_after, rsrc);
      CHECK(!b_after->vtx_needs_render_barrier);
      agx_batch_queue_or_submit(ctx, b_after, NULL, &r);
      struct agx_batch *b_after2 = agx_get_batch(ctx);
      agx_batch_note_vtx_read(b_after2, rsrc);
      CHECK(!b_after2->vtx_needs_render_barrier);
      agx_batch_queue_or_submit(ctx, b_after2, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
      CHECK(!!(coalesced_log[0].render_flags[1] &
               DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
      CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1));

      /* Dependent render pass (fragment-only read of prior render's output):
       * M5 keeps TA(B) ordered after 3D(A), while other chips defer the wait
       * to the fragment stage for TA/3D overlap. */
      agx_sync_all(ctx, "retire before dependent pass check");
      coalesced_calls = 0;
      struct agx_batch *b_prod = agx_get_batch(ctx);
      b_prod->initialized = true;
      agx_batch_writes(b_prod, rsrc, 0);
      agx_batch_queue_or_submit(ctx, b_prod, NULL, &r);
      struct agx_batch *b_cons = agx_get_batch(ctx);
      agx_batch_reads(b_cons, rsrc);
      CHECK(!b_cons->vtx_needs_render_barrier);
      agx_batch_queue_or_submit(ctx, b_cons, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
      CHECK(!!(coalesced_log[0].render_flags[1] &
               DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) ==
            !agx_chip_g17_m5(dev->chip));

      /* Stale inter-context wait_seqid (ctx->flush_other_seqid) is waited on
       * once, retired on clean batch completion, and elided thereafter so it
       * does not permanently suppress DRM_ASAHI_RENDER_FRAGMENT_BARRIERS. */
      agx_sync_all(ctx, "retire before flush_other_seqid check");
      struct agx_screen *ascreen = agx_screen(screen);
      const uint64_t other_seq = p_atomic_inc_return(&ascreen->flush_cur_seqid);
      const uint64_t my_seq = p_atomic_inc_return(&ascreen->flush_cur_seqid);
      const uint64_t other_gen = p_atomic_inc_return(&ascreen->flush_pub_gen);
      const uint64_t my_gen = p_atomic_inc_return(&ascreen->flush_pub_gen);
      p_atomic_set(&ascreen->flush_wait_seqid, my_seq);
      ctx->flush_my_seqid = my_seq;
      ctx->flush_my_gen = my_gen;
      ctx->flush_other_seqid = other_seq;
      ctx->flush_other_gen = other_gen;
      ctx->flush_retired_seqid = 0;
      ctx->flush_retired_gen = 0;

      coalesced_calls = 0;
      struct agx_batch *b_w0 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b_w0, NULL, &r);
      struct agx_batch *b_w1 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b_w1, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
      CHECK(coalesced_log[0].in_sync_count == 1);
      CHECK(coalesced_log[0].in_timeline_sync_count == 1);
      CHECK(coalesced_log[0].in_timeline_value == other_seq);
      CHECK(!(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));
      CHECK(!(coalesced_log[0].render_flags[1] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));

      agx_sync_all(ctx, "retire waited flush seqid");
      CHECK(ctx->flush_retired_seqid == other_seq);
      CHECK(ctx->flush_retired_gen == other_gen);

      /* Across this context's own normal flushes with no new foreign
       * publication, the retired wait remains elided on every frame. */
      for (unsigned frame = 0; frame < 2; ++frame) {
         coalesced_calls = 0;
         struct agx_batch *b_w2 = agx_get_batch(ctx);
         agx_batch_queue_or_submit(ctx, b_w2, NULL, &r);
         struct agx_batch *b_w3 = agx_get_batch(ctx);
         agx_batch_queue_or_submit(ctx, b_w3, NULL, &r);
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
         CHECK(coalesced_log[0].in_sync_count == 0);
         CHECK(!!(coalesced_log[0].render_flags[1] &
                  DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
         CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1));
      }

      p_atomic_set(&ascreen->flush_wait_seqid, 0);
      p_atomic_set(&ascreen->flush_pub_gen, 0);
      ctx->flush_my_seqid = 0;
      ctx->flush_my_gen = 0;
      ctx->flush_other_seqid = 0;
      ctx->flush_other_gen = 0;
      ctx->flush_retired_seqid = 0;
      ctx->flush_retired_gen = 0;

      /* A kernel that accepts the flag but may drop the wait
       * (no ORDERED_FRAGMENT_BARRIERS) never gets it. */
      dev->params.features =
         (saved_features | DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS) &
         ~DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      coalesced_calls = 0;
      struct agx_batch *b4 = agx_get_batch(ctx);
      agx_batch_queue_or_submit(ctx, b4, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));

      /* FEW_PRIMITIVES via real agx_cmdbuf() path on native/M5 chips. */
      if (agx_chip_agx3bc_path(dev->chip)) {
         union pipe_color_union color = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};
         dev->params.features =
            saved_features | DRM_ASAHI_FEATURE_FEW_PRIMITIVES;

         coalesced_calls = 0;
         pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0.0, 0);
         ctx->batch->known_prims = 2;
         ctx->batch->prims_unknown = false;
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(coalesced_log[0].render_flags[0] &
               DRM_ASAHI_RENDER_FEW_PRIMITIVES);

         coalesced_calls = 0;
         pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0.0, 0);
         ctx->batch->known_prims = 5;
         ctx->batch->prims_unknown = false;
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(!(coalesced_log[0].render_flags[0] &
                 DRM_ASAHI_RENDER_FEW_PRIMITIVES));

         coalesced_calls = 0;
         pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0.0, 0);
         ctx->batch->known_prims = 1;
         ctx->batch->prims_unknown = true;
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(!(coalesced_log[0].render_flags[0] &
                 DRM_ASAHI_RENDER_FEW_PRIMITIVES));

         dev->params.features =
            saved_features & ~DRM_ASAHI_FEATURE_FEW_PRIMITIVES;
         coalesced_calls = 0;
         pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &color, 0.0, 0);
         ctx->batch->known_prims = 1;
         ctx->batch->prims_unknown = false;
         pctx->flush(pctx, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(!(coalesced_log[0].render_flags[0] &
                 DRM_ASAHI_RENDER_FEW_PRIMITIVES));
      }

      dev->params.features = saved_features;
      agx_sync_all(ctx, "coalesced flags");
      pipe_resource_reference(&tex, NULL);
      pctx->destroy(pctx);
   }
   /* 6. Coalesced submissions preserve inter-submission barrier elision and
    * untracked state on native AGX3 queues. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
      ctx->flush_my_seqid = 0;
      ctx->flush_other_seqid = 0;
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx->set_framebuffer_state(pctx, &fb);
      struct drm_asahi_cmd_render r = {0};
      struct drm_asahi_cmd_compute c = {0};

      struct agx_va va = {.addr = 0x10000};
      struct agx_bo bos[2] = {0};
      struct agx_resource res[2] = {0};
      for (unsigned i = 0; i < 2; i++) {
         bos[i].handle = 20 + i;
         bos[i].refcnt = 1;
         bos[i].va = &va;
         res[i].base.b.screen = screen;
         res[i].base.b.target = PIPE_BUFFER;
         res[i].bo = &bos[i];
      }

      hold_submitted = true;
      coalesced_calls = 0;
      coalesced_fail = false;

      /* Submit R1 writing res[0]. */
      struct agx_batch *b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res[0], 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(coalesced_log[0].render_vdm_barriers[0] == none &&
            coalesced_log[0].render_cdm_barriers[0] == none);

      /* Coalesced disjoint C1 writing res[1] while R1 is in flight: elided. */
      struct agx_batch *b1 = agx_get_compute_batch(ctx);
      b1->initialized = true;
      agx_batch_writes(b1, &res[1], 0);
      agx_batch_queue_or_submit(ctx, b1, &c, NULL);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 2 && coalesced_log[1].computes == 1);
      CHECK(coalesced_log[1].compute_vdm_barriers[0] == none &&
            coalesced_log[1].compute_cdm_barriers[0] == none);

      /* Coalesced C2 reading res[0] (RAW vs R1): waits on VDM only. */
      struct agx_batch *b2 = agx_get_compute_batch(ctx);
      b2->initialized = true;
      agx_batch_reads(b2, &res[0]);
      agx_batch_queue_or_submit(ctx, b2, &c, NULL);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 3 && coalesced_log[2].computes == 1);
      CHECK(coalesced_log[2].compute_vdm_barriers[0] == 0 &&
            coalesced_log[2].compute_cdm_barriers[0] == none);

      /* Coalesced untracked batch keeps barrier_untracked so later submits
       * stay serialized until it retires. */
      struct agx_batch *b3 = agx_get_compute_batch(ctx);
      b3->initialized = true;
      b3->query_access = true;
      agx_batch_queue_or_submit(ctx, b3, &c, NULL);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 4 && coalesced_log[3].computes == 1);
      CHECK(coalesced_log[3].compute_vdm_barriers[0] == 0 &&
            coalesced_log[3].compute_cdm_barriers[0] == 0);

      struct agx_batch *b4 = agx_get_compute_batch(ctx);
      b4->initialized = true;
      agx_batch_queue_or_submit(ctx, b4, &c, NULL);
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 5 && coalesced_log[4].computes == 1);
      CHECK(coalesced_log[4].compute_vdm_barriers[0] == none &&
            coalesced_log[4].compute_cdm_barriers[0] == 0);

      hold_submitted = false;
      agx_sync_all(ctx, "coalesced barrier elision");
      for (unsigned i = 0; i < 2; i++)
         CHECK(bos[i].refcnt == 1);
      pctx->destroy(pctx);
   }

   /* 7. 3-context out-of-order late publication race (A=1 late, B=2, C=3):
    * A reserves seqid 1 and pauses before submitting a read of private BO X;
    * B submits 2 and flushes; C submits 3 waiting on 2 (deferred flush) and
    * retires it; A then finishes submitting 1 and flushes normally while its
    * read is still running (screen flush_wait_seqid stays 2, but flush_pub_gen
    * advances). C writing X must keep the timeline wait on 2. Also verify
    * single-context multi-frame draws keep zero inter-context waits. */
   {
      const uint64_t saved_features = dev->params.features;
      dev->params.features |= DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                              DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      struct agx_screen *ascreen = agx_screen(screen);
      p_atomic_set(&ascreen->flush_wait_seqid, 0);
      p_atomic_set(&ascreen->flush_pub_gen, 0);

      struct pipe_context *pctx_a = screen->context_create(screen, NULL, 0);
      struct pipe_context *pctx_b = screen->context_create(screen, NULL, 0);
      struct pipe_context *pctx_c = screen->context_create(screen, NULL, 0);
      CHECK(pctx_a && pctx_b && pctx_c);
      struct agx_context *ctx_a = agx_context(pctx_a);
      struct agx_context *ctx_b = agx_context(pctx_b);
      struct agx_context *ctx_c = agx_context(pctx_c);
      struct pipe_framebuffer_state fb = {.width = 16, .height = 16};
      pctx_a->set_framebuffer_state(pctx_a, &fb);
      pctx_b->set_framebuffer_state(pctx_b, &fb);
      pctx_c->set_framebuffer_state(pctx_c, &fb);

      struct pipe_resource templ = {
         .target = PIPE_BUFFER,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 256,
         .height0 = 1,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_SHADER_BUFFER,
      };
      struct pipe_resource *buf_x = screen->resource_create(screen, &templ);
      CHECK(buf_x);
      struct agx_resource *rsrc_x = agx_resource(buf_x);
      struct drm_asahi_cmd_render r = {0};

      coalesced_calls = 0;
      coalesced_fail = false;
      hold_submitted = false;
      late_pub_hook = (struct late_pub_hook_state){
         .armed = true,
         .ran = false,
         .ctx_a = ctx_a,
         .screen = screen,
         .pctx_b = pctx_b,
         .pctx_c = pctx_c,
      };

      /* A starts submitting a read of private BO X, pauses after reserving
       * seqid A while B flushes seqid B and C retires B, then A submits
       * and flushes late while its read is still in flight. */
      struct agx_batch *b_a = agx_get_batch(ctx_a);
      b_a->initialized = true;
      agx_batch_reads(b_a, rsrc_x);
      agx_batch_queue_or_submit(ctx_a, b_a, NULL, &r);
      pctx_a->flush(pctx_a, NULL, 0);

      CHECK(late_pub_hook.ran);
      CHECK(ctx_a->flush_last_seqid > 0 &&
            ctx_a->flush_last_seqid < late_pub_hook.seq_b);
      CHECK(p_atomic_read(&ascreen->flush_wait_seqid) == late_pub_hook.seq_b);
      CHECK(p_atomic_read(&ascreen->flush_pub_gen) == late_pub_hook.gen_b + 1);

      /* C now writes private BO X: both coalesced and direct submit paths
       * must keep the timeline wait on seq_b despite flush_retired_seqid ==
       * seq_b, because flush_pub_gen advanced when A published late. */
      coalesced_calls = 0;
      struct agx_batch *b_c_write = agx_get_batch(ctx_c);
      b_c_write->initialized = true;
      agx_batch_writes(b_c_write, rsrc_x, 0);
      agx_batch_queue_or_submit(ctx_c, b_c_write, NULL, &r);
      pctx_c->flush(pctx_c, NULL, PIPE_FLUSH_DEFERRED);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(coalesced_log[0].in_sync_count == 1);
      CHECK(coalesced_log[0].in_timeline_sync_count == 1);
      CHECK(coalesced_log[0].in_timeline_value == late_pub_hook.seq_b);
      CHECK(!(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_FRAGMENT_BARRIERS));

      struct agx_batch *b_c_direct = agx_get_batch(ctx_c);
      b_c_direct->initialized = true;
      agx_batch_writes(b_c_direct, rsrc_x, 0);
      agx_batch_submit(ctx_c, b_c_direct, NULL, &r);
      CHECK(coalesced_calls == 2 && coalesced_log[1].renders == 1);
      CHECK(coalesced_log[1].in_sync_count == 1);
      CHECK(coalesced_log[1].in_timeline_sync_count == 1);
      CHECK(coalesced_log[1].in_timeline_value == late_pub_hook.seq_b);

      /* Once A's read and C's post-late-publish wait retire, C records the
       * new generation and elides the wait again. */
      hold_submitted = false;
      agx_sync_all(ctx_a, "retire late a");
      agx_sync_all(ctx_b, "retire b");
      agx_sync_all(ctx_c, "retire post-late c");
      CHECK(ctx_c->flush_retired_seqid == late_pub_hook.seq_b);
      CHECK(ctx_c->flush_retired_gen == late_pub_hook.gen_b + 1);

      coalesced_calls = 0;
      struct agx_batch *b_c_ok0 = agx_get_batch(ctx_c);
      agx_batch_queue_or_submit(ctx_c, b_c_ok0, NULL, &r);
      struct agx_batch *b_c_ok1 = agx_get_batch(ctx_c);
      agx_batch_queue_or_submit(ctx_c, b_c_ok1, NULL, &r);
      pctx_c->flush(pctx_c, NULL, PIPE_FLUSH_DEFERRED);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
      CHECK(coalesced_log[0].in_sync_count == 0);
      CHECK(!!(coalesced_log[0].render_flags[1] &
               DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
      CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1));

      agx_sync_all(ctx_c, "retire c final");
      pipe_resource_reference(&buf_x, NULL);
      pctx_a->destroy(pctx_a);
      pctx_b->destroy(pctx_b);
      pctx_c->destroy(pctx_c);

      /* Single-context multi-frame draws with normal SwapBuffers flushes
       * keep zero inter-context waits and full TA/3D overlap every frame. */
      p_atomic_set(&ascreen->flush_wait_seqid, 0);
      p_atomic_set(&ascreen->flush_pub_gen, 0);
      struct pipe_context *pctx_s = screen->context_create(screen, NULL, 0);
      CHECK(pctx_s);
      struct agx_context *ctx_s = agx_context(pctx_s);
      pctx_s->set_framebuffer_state(pctx_s, &fb);
      for (unsigned frame = 0; frame < 3; ++frame) {
         coalesced_calls = 0;
         struct agx_batch *bs0 = agx_get_batch(ctx_s);
         agx_batch_queue_or_submit(ctx_s, bs0, NULL, &r);
         struct agx_batch *bs1 = agx_get_batch(ctx_s);
         agx_batch_queue_or_submit(ctx_s, bs1, NULL, &r);
         pctx_s->flush(pctx_s, NULL, 0);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2);
         CHECK(coalesced_log[0].in_sync_count == 0);
         CHECK(!!(coalesced_log[0].render_flags[1] &
                  DRM_ASAHI_RENDER_FRAGMENT_BARRIERS) == !agx3);
         CHECK(coalesced_log[0].render_vdm_barriers[1] == (agx3 ? none : 1));
      }
      agx_sync_all(ctx_s, "retire single-ctx frames");
      pctx_s->destroy(pctx_s);

      p_atomic_set(&ascreen->flush_wait_seqid, 0);
      p_atomic_set(&ascreen->flush_pub_gen, 0);
      dev->params.features = saved_features;
   }
}

static void
submit_barrier_case(struct agx_context *ctx, struct agx_batch *batch,
                    bool is_compute, uint16_t exp_vdm, uint16_t exp_cdm)
{
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   calls = computes = renders = first_output = 0;
   expected_inputs = 0;
   fail_submit = false;
   check_custom_barriers = true;
   expected_vdm_barrier = exp_vdm;
   expected_cdm_barrier = exp_cdm;
   agx_batch_submit(ctx, batch, is_compute ? &c : NULL, is_compute ? NULL : &r);
   CHECK(calls == 1);
   CHECK(computes == is_compute && renders == !is_compute);
   check_custom_barriers = false;
}

static void
test_disjoint_cdm_barriers(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = inspect_submit;
   const bool agx3 =
      agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev);
   const uint16_t none = agx3 ? DRM_ASAHI_BARRIER_NONE : 0;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);
   ctx->flush_my_seqid = 0;
   ctx->flush_other_seqid = 0;
   dev->params.max_commands_per_submission = 64;

   /* Keep prior submissions in flight so inter-batch overlap is exercised. */
   hold_submitted = true;

   struct agx_va va = {.addr = 0x8000};
   struct agx_bo bos[3] = {0};
   struct agx_resource res[3] = {0};
   for (unsigned i = 0; i < 3; i++) {
      bos[i].handle = 10 + i;
      bos[i].refcnt = 1;
      bos[i].va = &va;
      res[i].base.b.screen = screen;
      res[i].base.b.target = PIPE_BUFFER;
      res[i].bo = &bos[i];
   }

   /* R1 writes res[0] with no prior in-flight batches: no barriers needed. */
   struct agx_batch *b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   submit_barrier_case(ctx, b, false, none, none);

   /* C1 writes disjoint res[1] while R1 is in flight: 2-pipe CDM overlap. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[1], 0);
   submit_barrier_case(ctx, b, true, none, none);

   /* C2 reads res[0] (RAW against R1): waits on VDM only. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_reads(b, &res[0]);
   submit_barrier_case(ctx, b, true, 0, none);

   /* C3 writes res[1] (WAW against C1): waits on CDM only. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[1], 0);
   submit_barrier_case(ctx, b, true, none, 0);

   /* C4 writes res[0] (WAW against R1 + WAR against C2): waits on both. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[0], 0);
   submit_barrier_case(ctx, b, true, 0, 0);

   /* R2 writes disjoint res[2] while R1 and C1..C4 are in flight: no barrier. */
   b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[2], 0);
   submit_barrier_case(ctx, b, false, none, none);

   /* Explicit memory barrier forces serialization until prior batches retire. */
   agx_memory_barrier(pctx, PIPE_BARRIER_ALL);
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   submit_barrier_case(ctx, b, true, 0, 0);

   /* Once pre-barrier batches retire, disjoint CDM elision resumes. */
   hold_submitted = false;
   agx_sync_all(ctx, "retire barrier test batches");
   hold_submitted = true;

   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   submit_barrier_case(ctx, b, true, none, none);

   /* A texture barrier serializes against the in-flight compute: CDM only. */
   pctx->texture_barrier(pctx, PIPE_TEXTURE_BARRIER_SAMPLER);
   b = agx_get_batch(ctx);
   b->initialized = true;
   submit_barrier_case(ctx, b, false, none, 0);

   hold_submitted = false;
   agx_sync_all(ctx, "retire texture barrier batches");
   hold_submitted = true;

   /* A directly submitted batch with an untracked side effect takes full
    * barriers itself and keeps later disjoint batches waiting on it. */
   b = agx_get_compute_batch(ctx);
   b->initialized = true;
   b->query_access = true;
   submit_barrier_case(ctx, b, true, 0, 0);
   CHECK(b->barrier_untracked && b->submitted_has_cdm && !b->submitted_has_vdm);

   b = agx_get_batch(ctx);
   b->initialized = true;
   agx_batch_writes(b, &res[2], 0);
   submit_barrier_case(ctx, b, false, none, 0);
   CHECK(!b->barrier_untracked && b->submitted_has_vdm && !b->submitted_has_cdm);

   hold_submitted = false;
   agx_sync_all(ctx, "cleanup barrier test batches");
   for (unsigned i = 0; i < 3; i++)
      CHECK(bos[i].refcnt == 1);
   pctx->destroy(pctx);
}

static void
run_fragment_barrier_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   dev->ops.submit = inspect_submit;
   const uint64_t saved_features = dev->params.features;
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   struct agx_screen *ascreen = agx_screen(screen);
   p_atomic_set(&ascreen->flush_wait_seqid, 0);
   dev->params.max_commands_per_submission = 64;

   for (unsigned mode = 0; mode < 5; mode++) {
      dev->params.features = mode == 3
         ? (saved_features & ~DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS)
         : (saved_features | DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS);

      if (mode == 4)
         dev->params.features |= DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;
      else
         dev->params.features &= ~DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;

      struct agx_va va = {.addr = 0x4000};
      struct agx_bo clean_bo = {.handle = 11, .refcnt = 1, .va = &va};
      struct agx_resource clean_rsrc = {.bo = &clean_bo};
      struct drm_asahi_cmd_render producer = {0};
      dev->ops.submit = inspect_coalesced_submit;
      coalesced_calls = 0;
      hold_submitted = true;
      struct agx_batch *writer = agx_get_batch(ctx);
      writer->initialized = true;
      agx_batch_writes(writer, &clean_rsrc, 0);
      agx_batch_queue_or_submit(ctx, writer, NULL, &producer);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1);
      dev->ops.submit = inspect_submit;
      struct agx_batch *batch = agx_get_batch(ctx);
      agx_batch_reads(batch, &clean_rsrc);
      CHECK(!batch->vtx_needs_render_barrier);

      if (mode == 1) {
         struct agx_bo shared_bo = {
            .handle = 12,
            .refcnt = 1,
            .va = &va,
            .flags = AGX_BO_SHARED,
         };
         struct agx_resource shared_rsrc = {.bo = &shared_bo};
         agx_batch_note_vtx_read(batch, &shared_rsrc);
         CHECK(batch->vtx_needs_render_barrier);
      }

      const bool compute = (mode == 2);
      calls = computes = renders = first_output = 0;
      expected_inputs = 0;
      fail_submit = false;
      expect_fragment_barriers = mode == 4;
      check_custom_barriers = true;
      expected_vdm_barrier = 0;
      expected_cdm_barrier =
         (agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev))
            ? DRM_ASAHI_BARRIER_NONE
            : 0;

      struct drm_asahi_cmd_compute c = {0};
      struct drm_asahi_cmd_render r = {0};
      agx_batch_submit(ctx, batch, compute ? &c : NULL, &r);
      CHECK(calls == 1 && computes == compute && renders == 1);
      check_custom_barriers = false;
      hold_submitted = false;
      agx_sync_all(ctx, "fragment barrier test retirement");
   }

   dev->params.features = saved_features;
   pctx->destroy(pctx);
}

/* Sibling kernel queues: what one compute or render batch submission named. */
static struct {
   unsigned calls;
   uint32_t queue_id;
   uint64_t anchor_wait;
   uint64_t anchor_signal;
   int fail_errno;
} sib;

static int
sibling_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   const struct drm_asahi_sync *syncs = (void *)(uintptr_t)submit->syncs;
   struct agx_context *ctx = current_ctx;

   sib.calls++;
   sib.queue_id = submit->queue_id;
   sib.anchor_wait = 0;
   for (unsigned i = 0; i < submit->in_sync_count; ++i) {
      if (syncs[i].handle == ctx->sib.anchor) {
         CHECK(syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
         sib.anchor_wait = syncs[i].timeline_value;
      }
   }

   /* The anchor appears exactly when the context has started it. */
   CHECK(submit->out_sync_count == (ctx->sib.anchored ? 4 : 3));
   if (ctx->sib.anchored) {
      const struct drm_asahi_sync *anchor =
         &syncs[submit->in_sync_count + submit->out_sync_count - 1];
      CHECK(anchor->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ_CUMULATIVE);
      CHECK(anchor->handle == ctx->sib.anchor);
      CHECK(anchor->timeline_value == ctx->sib.anchor_point + 1);
      CHECK(anchor->timeline_value > sib.anchor_signal);
      if (!sib.fail_errno)
         sib.anchor_signal = anchor->timeline_value;
   }

   /* Compute commands of a sibling submission wait only on that queue. */
   const struct drm_asahi_cmd_header *h = (void *)(uintptr_t)submit->cmdbuf;
   if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
      const uint16_t wait =
         !ctx->sib.anchored &&
               (agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev))
            ? DRM_ASAHI_BARRIER_NONE
            : 0;
      CHECK(h->vdm_barrier == wait && h->cdm_barrier == wait);
   }
   return sib.fail_errno ? -sib.fail_errno : 0;
}

static void
submit_storage_dispatch(struct agx_context *ctx, struct agx_batch *batch,
                        uint64_t threads, bool coherent)
{
   batch->storage_dispatches = 1;
   batch->storage_min_threads = threads;
   batch->coherent_writes = coherent;
   /* M5 drops compute batches without a recorded dispatch, even when the
    * kernel does not advertise render resources.
    */
   if (agx_chip_g17_m5(agx_device(ctx->base.screen)->chip)) {
      struct agx_cdm_dispatch dispatch = {.end = 4};
      util_dynarray_append(&batch->cdm_dispatch, dispatch);
   }
   if (ctx->batch == batch)
      ctx->batch = NULL;

   struct drm_asahi_cmd_compute c = {0};
   CHECK(ctx->sib.anchor);
   agx_batch_queue_or_submit(ctx, batch, &c, NULL);
   if (threads < AGX_SIBLING_COMPUTE_MIN_THREADS && !ctx->sib.anchored)
      agx_submit_pending(ctx);
   CHECK(!agx_batch_is_queued(batch));
}

/* Submit one compute-only batch that dispatched `threads` threads through
 * shader storage, touching `bo`. */
static void
submit_storage_batch(struct agx_context *ctx, struct agx_bo *bo,
                     uint64_t threads, bool coherent)
{
   struct agx_batch *batch = agx_get_compute_batch(ctx);
   agx_batch_add_bo(batch, bo);
   submit_storage_dispatch(ctx, batch, threads, coherent);
}

static void
run_sibling_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);

   /* Only kernels that can keep completion ordered get siblings. */
   CHECK((ctx->sib.count > 1) == agx_sibling_compute_supported(dev));
   if (ctx->sib.count == 1) {
      CHECK(ctx->sib.id[0] == ctx->queue_id);
      pctx->destroy(pctx);
      return;
   }

   int (*saved)(struct agx_device *, struct drm_asahi_submit *,
                struct agx_submit_virt *) = dev->ops.submit;
   dev->ops.submit = sibling_submit;
   memset(&sib, 0, sizeof(sib));

   struct agx_va va = {.addr = 0x4000};
   struct agx_bo bos[8] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(bos); i++)
      bos[i] = (struct agx_bo){.handle = 100 + i, .refcnt = 1, .va = &va};

   /* Small dispatches stay on the context's queue however deep, and do not
    * start the anchor. */
   for (unsigned i = 0; i < 4; ++i) {
      submit_storage_batch(ctx, &bos[i], AGX_SIBLING_COMPUTE_MIN_THREADS - 1,
                           false);
      CHECK(sib.queue_id == ctx->queue_id && !sib.anchor_wait);
   }
   CHECK(!ctx->sib.anchored);
   agx_sync_all(ctx, "sibling test");

   /* Independent storage-only batches go round-robin once at least two
    * earlier submissions are in flight. */
   bool sibling_used = false;
   for (unsigned i = 0; i < 6; ++i) {
      submit_storage_batch(ctx, &bos[i], AGX_SIBLING_COMPUTE_MIN_THREADS,
                           false);
      CHECK(ctx->sib.anchored);
      CHECK(!sib.anchor_wait);
      /* The first candidate starts the anchor on the context's queue. */
      if (i == 0)
         CHECK(sib.queue_id == ctx->queue_id);
      sibling_used |= sib.queue_id != ctx->queue_id;
      if (sib.queue_id != ctx->queue_id)
         CHECK(ctx->sib.pending_point == sib.anchor_signal);
   }
   CHECK(sibling_used);
   CHECK(ctx->sib.pending_point);
   const uint64_t pending = ctx->sib.pending_point;

   /* A batch with a coherent write waits for the sibling work, on the
    * context's own queue, and settles it for the work after. */
   submit_storage_batch(ctx, &bos[6], AGX_SIBLING_COMPUTE_MIN_THREADS, true);
   CHECK(sib.queue_id == ctx->queue_id && sib.anchor_wait == pending);
   CHECK(!ctx->sib.pending_point);

   /* A memory barrier starts a new epoch: batches recorded before it are no
    * longer exempt from the BO overlap check. The shim retires every
    * submission at once, so nothing is left in flight to overlap here and the
    * next storage-only batch stays independent. */
   const uint64_t epoch = ctx->memory_barrier_epoch;
   pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
   CHECK(ctx->memory_barrier_epoch == epoch + 1);
   submit_storage_batch(ctx, &bos[7], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(!sib.anchor_wait);

   /* A recoverable refusal after the anchor has started leaves an error fence
    * on the old anchor; retirement waits for earlier sibling points and
    * replaces the anchor so later submissions stay clean. Give the old anchor
    * a sentinel handle distinct from drm-shim's constant handle 1 so the test
    * observes the replacement. */
   for (unsigned i = 0; i < 6; ++i)
      submit_storage_batch(ctx, &bos[i], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(ctx->sib.anchored && ctx->sib.pending_point);
   const uint32_t poisoned_anchor = 42;
   ctx->sib.anchor = poisoned_anchor;
   const uint64_t pending_before_refusal = ctx->sib.pending_point;
   sib.fail_errno = 524; /* ENOTSUPP */
   submit_storage_batch(ctx, &bos[6], AGX_SIBLING_COMPUTE_MIN_THREADS, true);
   CHECK(sib.anchor_wait == pending_before_refusal);
   CHECK(!ctx->any_faults && !ctx->submit_quarantined);
   CHECK(ctx->sib.anchor && ctx->sib.anchor != poisoned_anchor);
   CHECK(!ctx->sib.anchored);
   CHECK(ctx->sib.anchor_point == 1 && ctx->sib.anchor_signalled == 1);
   CHECK(!ctx->sib.pending_point);

   /* Subsequent valid work starts fresh on the new anchor without waiting on
    * the discarded handle. */
   sib.fail_errno = 0;
   sib.anchor_signal = 0;
   submit_storage_batch(ctx, &bos[7], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(ctx->sib.anchored && !sib.anchor_wait);
   CHECK(ctx->sib.anchor_point == 2 && sib.anchor_signal == 2);
   CHECK(!ctx->any_faults);

   agx_sync_all(ctx, "sibling test retirement");
   dev->ops.submit = saved;
   pctx->destroy(pctx);
}

/* A SUBMIT the kernel refuses with ENOMEM or ENOSPC, injected here. With
 * DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED the driver waits for this
 * context's own in-flight work, gives back its BO cache, and sends the same
 * submission again; refused twice, it drops the batch, keeps ctx->any_faults
 * false so non-robust callers stay usable, and reports
 * PIPE_UNKNOWN_CONTEXT_RESET so robust callers know deferred work was lost.
 * E2BIG, for a render beyond the GPU's limits, does the same without sending
 * it again, whatever the bit.
 * Without the bit, or with another errno, the context faults with
 * PIPE_GUILTY_CONTEXT_RESET as before. */
static struct {
   unsigned calls, refuse;
   int error;
   uint32_t sizes[2], hashes[2];
   bool verify_drained_before_retry;
   bool saw_drained_on_retry;
} refusal;
static unsigned refusal_resets;
static enum pipe_reset_status refusal_last_reset;

static int
refusing_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                struct agx_submit_virt *virt)
{
   if (refusal.verify_drained_before_retry && refusal.calls == 1) {
      CHECK(refusal_drain.drain_waits == 1);
      CHECK(!refusal_drain.saw_unsent_wait);
      CHECK(!agx_batch_is_submitted(refusal_drain.prior_batch));
      CHECK(refusal_drain.probe_closed);
      simple_mtx_lock(&dev->bo_cache.lock);
      const bool cache_empty = list_is_empty(&dev->bo_cache.lru);
      simple_mtx_unlock(&dev->bo_cache.lock);
      CHECK(cache_empty);
      refusal.saw_drained_on_retry = true;
      /* Once the retry succeeds, the batch is submitted and post-submit
       * agx_reap_completed_batches() is expected to poll its syncobj. */
      refusal_drain.unsent_syncobj = 0;
   }
   if (refusal.calls < ARRAY_SIZE(refusal.sizes)) {
      const uint8_t *data = (const void *)(uintptr_t)submit->cmdbuf;
      uint32_t hash = 2166136261u;
      for (uint32_t i = 0; i < submit->cmdbuf_size; ++i)
         hash = (hash ^ data[i]) * 16777619u;
      refusal.sizes[refusal.calls] = submit->cmdbuf_size;
      refusal.hashes[refusal.calls] = hash;
   }
   refusal.calls++;
   if (refusal.refuse) {
      refusal.refuse--;
      return -refusal.error;
   }
   return 0;
}

static void
count_reset(void *data, enum pipe_reset_status status)
{
   refusal_last_reset = status;
   refusal_resets++;
}

static void
refusal_case(struct pipe_screen *screen, bool feature, int error,
             unsigned refuse, unsigned expect_calls, bool expect_fault,
             enum pipe_reset_status expect_status)
{
   struct agx_device *dev = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   pctx->set_device_reset_callback(
      pctx, &(struct pipe_device_reset_callback){.reset = count_reset});
   const uint64_t saved = dev->params.features;
   if (feature)
      dev->params.features |= DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;
   else
      dev->params.features &= ~DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;
   memset(&refusal, 0, sizeof(refusal));
   refusal_resets = 0;
   refusal_last_reset = PIPE_NO_RESET;
   refusal.refuse = refuse;
   refusal.error = error;

   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   struct agx_batch *batch = agx_get_batch(ctx);
   const uint32_t batch_syncobj = batch->syncobj;
   if (error == E2BIG)
      batch->syncobj = 1003;
   signalled_syncobj = 0;
   agx_batch_submit(ctx, batch, &c, &r);
   CHECK(refusal.calls == expect_calls);
   if (error == E2BIG) {
      /* The kernel left an error fence there, which would fail a later wait. */
      CHECK(signalled_syncobj == 1003);
      batch->syncobj = batch_syncobj;
   }
   if (expect_calls == 2)
      CHECK(refusal.sizes[1] == refusal.sizes[0] &&
            refusal.hashes[1] == refusal.hashes[0]);
   CHECK(ctx->any_faults == expect_fault);
   CHECK(pctx->get_device_reset_status(pctx) == expect_status);
   CHECK(refusal_resets == (expect_status != PIPE_NO_RESET));
   CHECK(refusal_last_reset == expect_status);

   if (!expect_fault) {
      agx_batch_submit(ctx, agx_get_batch(ctx), &c, &r);
      CHECK(refusal.calls == expect_calls + 1 && !ctx->any_faults);
      CHECK(pctx->get_device_reset_status(pctx) == expect_status);
      struct pipe_fence_handle *fence = NULL;
      pctx->flush(pctx, &fence, 0);
      CHECK(fence);
      screen->fence_reference(screen, &fence, NULL);
   }

   /* A repeated untouched refusal on an already-reset context must not fire
    * the callback again or downgrade PIPE_GUILTY_CONTEXT_RESET. */
   if (feature && expect_status == PIPE_UNKNOWN_CONTEXT_RESET) {
      refusal.calls = 0;
      refusal.refuse = 2;
      refusal.error = ENOMEM;
      agx_batch_submit(ctx, agx_get_batch(ctx), &c, &r);
      CHECK(refusal.calls == 2);
      CHECK(!ctx->any_faults);
      CHECK(refusal_resets == 1);
      CHECK(pctx->get_device_reset_status(pctx) == PIPE_UNKNOWN_CONTEXT_RESET);
   } else if (feature && expect_status == PIPE_GUILTY_CONTEXT_RESET) {
      refusal.calls = 0;
      refusal.refuse = 2;
      refusal.error = ENOMEM;
      agx_batch_submit(ctx, agx_get_batch(ctx), &c, &r);
      CHECK(ctx->any_faults);
      CHECK(refusal_resets == 1);
      CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);
      CHECK(refusal_last_reset == PIPE_GUILTY_CONTEXT_RESET);
   }

   agx_sync_all(ctx, "refusal test retirement");
   dev->params.features = saved;
   pctx->destroy(pctx);
}

static void
refusal_drain_retry_case(struct pipe_screen *screen, int error)
{
   struct agx_device *dev = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   pctx->set_device_reset_callback(
      pctx, &(struct pipe_device_reset_callback){.reset = count_reset});
   const uint64_t saved = dev->params.features;
   dev->params.features |= DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;

   /* Submit a prior batch and keep it in flight, holding a probe BO. */
   agx_bo_cache_evict_all(dev);
   memset(&refusal, 0, sizeof(refusal));
   memset(&refusal_drain, 0, sizeof(refusal_drain));
   refusal_resets = 0;
   refusal_last_reset = PIPE_NO_RESET;

   struct agx_batch *prior = agx_get_batch(ctx);
   const uint32_t orig_prior_syncobj = prior->syncobj;
   prior->syncobj = 1001;
   struct agx_bo *probe = agx_bo_create(
      dev, 4 * 1024 * 1024, 0x4000, AGX_BO_READONLY | AGX_BO_WRITEBACK,
      "refusal drain probe");
   CHECK(probe);
   const uint32_t probe_handle = probe->handle;
   agx_batch_add_bo(prior, probe);
   agx_bo_unreference(dev, probe);
   CHECK(probe->refcnt == 1);

   refusal_drain.active = true;
   refusal_drain.hold_prior = true;
   refusal_drain.prior_syncobj = prior->syncobj;
   refusal_drain.prior_batch = prior;
   refusal_drain.prior_probe = probe;
   refusal_drain.probe_handle = probe_handle;

   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, prior, NULL, &r);
   CHECK(agx_batch_is_submitted(prior));
   CHECK(!refusal_drain.probe_closed);

   /* Now submit a second batch whose first ioctl returns untouched
    * ENOMEM/ENOSPC. The retry must first wait for prior's syncobj (never the
    * unsent batch's), retire prior, evict the BO cache (closing probe), and
    * then retry and succeed cleanly with PIPE_NO_RESET. */
   struct agx_batch *next = agx_get_batch(ctx);
   CHECK(next != prior);
   const uint32_t orig_next_syncobj = next->syncobj;
   next->syncobj = 1002;
   refusal_drain.unsent_syncobj = next->syncobj;

   memset(&refusal, 0, sizeof(refusal));
   refusal.refuse = 1;
   refusal.error = error;
   refusal.verify_drained_before_retry = true;
   agx_batch_submit(ctx, next, NULL, &r);

   CHECK(refusal.calls == 2);
   CHECK(refusal.saw_drained_on_retry);
   CHECK(refusal_drain.drain_waits == 1);
   CHECK(!refusal_drain.saw_unsent_wait);
   CHECK(!agx_batch_is_submitted(prior));
   CHECK(refusal_drain.probe_closed);
   CHECK(!ctx->any_faults);
   CHECK(refusal_resets == 0);
   CHECK(refusal_last_reset == PIPE_NO_RESET);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_NO_RESET);

   refusal_drain.active = false;
   agx_sync_all(ctx, "refusal drain retry retirement");
   prior->syncobj = orig_prior_syncobj;
   next->syncobj = orig_next_syncobj;
   dev->params.features = saved;
   pctx->destroy(pctx);
}

/* Dropping a batch that exceeds the GPU's limits must wait for the earlier
 * work first: the batch may have taken over as the writer of a resource that
 * the earlier work still writes. */
static void
refusal_drain_drop_case(struct pipe_screen *screen, bool coalesced)
{
   struct agx_device *dev = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;

   struct agx_batch *prior = agx_get_batch(ctx);
   const uint32_t orig_prior_syncobj = prior->syncobj;
   prior->syncobj = 1001;
   struct agx_bo *probe =
      agx_bo_create(dev, 0x4000, 0x4000, 0, "refusal drop probe");
   CHECK(probe);
   agx_batch_add_bo(prior, probe);
   agx_bo_unreference(dev, probe);

   memset(&refusal, 0, sizeof(refusal));
   memset(&refusal_drain, 0, sizeof(refusal_drain));
   refusal_drain.active = true;
   refusal_drain.hold_prior = true;
   refusal_drain.prior_syncobj = prior->syncobj;
   refusal_drain.prior_batch = prior;
   refusal_drain.prior_probe = probe;

   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, prior, NULL, &r);
   CHECK(agx_batch_is_submitted(prior));

   struct agx_batch *next = agx_get_batch(ctx);
   CHECK(next != prior);
   const uint32_t orig_next_syncobj = next->syncobj;
   next->syncobj = 1002;
   refusal_drain.unsent_syncobj = next->syncobj;

   refusal.calls = 0;
   refusal.refuse = 1;
   refusal.error = E2BIG;
   if (coalesced) {
      agx_batch_queue_or_submit(ctx, next, NULL, &r);
      agx_batch_queue_or_submit(ctx, agx_get_batch(ctx), NULL, &r);
      CHECK(ctx->pending.batches.size > 0);
      agx_submit_pending(ctx);
   } else {
      agx_batch_submit(ctx, next, NULL, &r);
   }

   CHECK(refusal.calls == 1);
   CHECK(refusal_drain.drain_waits == 1);
   CHECK(!refusal_drain.saw_unsent_wait);
   CHECK(!agx_batch_is_submitted(prior));
   CHECK(!agx_batch_is_submitted(next));
   CHECK(!ctx->any_faults);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_UNKNOWN_CONTEXT_RESET);

   refusal_drain.active = false;
   agx_sync_all(ctx, "refusal drop retirement");
   prior->syncobj = orig_prior_syncobj;
   next->syncobj = orig_next_syncobj;
   pctx->destroy(pctx);
}

static void
refusal_pending_case(struct pipe_screen *screen, int error,
                     unsigned expect_calls)
{
   struct agx_device *dev = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   pctx->set_device_reset_callback(
      pctx, &(struct pipe_device_reset_callback){.reset = count_reset});
   const uint64_t saved = dev->params.features;
   dev->params.features |= DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;

   memset(&refusal, 0, sizeof(refusal));
   refusal_resets = 0;
   refusal_last_reset = PIPE_NO_RESET;
   refusal.refuse = expect_calls;
   refusal.error = error;

   /* Queue two coalesced batches into ctx->pending and submit them together. */
   struct drm_asahi_cmd_render r = {0};
   struct agx_batch *b1 = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   struct agx_batch *b2 = agx_get_batch(ctx);
   const uint32_t orig_syncobj = b2->syncobj;
   b2->syncobj = 1003;
   agx_batch_queue_or_submit(ctx, b2, NULL, &r);
   CHECK(ctx->pending.batches.size > 0);

   signalled_syncobj = 0;
   agx_submit_pending(ctx);
   CHECK(refusal.calls == expect_calls);
   CHECK(signalled_syncobj == 1003);
   b2->syncobj = orig_syncobj;
   CHECK(!agx_batch_is_submitted(b1) && !agx_batch_is_submitted(b2));
   CHECK(!ctx->any_faults);
   CHECK(refusal_resets == 1);
   CHECK(refusal_last_reset == PIPE_UNKNOWN_CONTEXT_RESET);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_UNKNOWN_CONTEXT_RESET);

   /* Subsequent work still submits if a non-robust caller continues. */
   agx_batch_submit(ctx, agx_get_batch(ctx), NULL, &r);
   CHECK(refusal.calls == expect_calls + 1 && !ctx->any_faults);
   CHECK(refusal_resets == 1);

   agx_sync_all(ctx, "refusal pending retirement");
   dev->params.features = saved;
   pctx->destroy(pctx);
}

static void
refusal_alloc_failed_case(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   pctx->set_device_reset_callback(
      pctx, &(struct pipe_device_reset_callback){.reset = count_reset});
   memset(&refusal, 0, sizeof(refusal));
   refusal_resets = 0;
   refusal_last_reset = PIPE_NO_RESET;

   struct agx_batch *b = agx_get_batch(ctx);
   b->pool.failed = true;
   agx_batch_drop_alloc_failed(ctx, b);
   CHECK(!ctx->any_faults);
   CHECK(refusal_resets == 1);
   CHECK(refusal_last_reset == PIPE_UNKNOWN_CONTEXT_RESET);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_UNKNOWN_CONTEXT_RESET);

   /* Subsequent batch remains usable if caller continues, and a second
    * alloc-failed drop does not re-fire the callback. */
   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, agx_get_batch(ctx), NULL, &r);
   CHECK(refusal.calls == 1 && !ctx->any_faults);

   struct agx_batch *b2 = agx_get_batch(ctx);
   b2->pool.failed = true;
   agx_batch_drop_alloc_failed(ctx, b2);
   CHECK(!ctx->any_faults && refusal_resets == 1);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_UNKNOWN_CONTEXT_RESET);

   /* A prior PIPE_GUILTY_CONTEXT_RESET is never downgraded by
    * agx_batch_drop_alloc_failed(). */
   agx_context_mark_reset(ctx, PIPE_GUILTY_CONTEXT_RESET);
   CHECK(ctx->any_faults);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);
   CHECK(refusal_last_reset == PIPE_GUILTY_CONTEXT_RESET);
   const unsigned resets_after_guilty = refusal_resets;

   struct agx_batch *b3 = agx_get_batch(ctx);
   b3->pool.failed = true;
   agx_batch_drop_alloc_failed(ctx, b3);
   CHECK(ctx->any_faults);
   CHECK(refusal_resets == resets_after_guilty);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);

   agx_sync_all(ctx, "alloc failed refusal retirement");
   pctx->destroy(pctx);
}

static void
run_refusal_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   int (*saved)(struct agx_device *, struct drm_asahi_submit *,
                struct agx_submit_virt *) = dev->ops.submit;
   const uint32_t saved_max = dev->params.max_commands_per_submission;
   const uint64_t saved_features = dev->params.features;
   dev->params.max_commands_per_submission = 64;
   dev->ops.submit = refusing_submit;

   refusal_case(screen, true, ENOSPC, 1, 2, false, PIPE_NO_RESET);
   refusal_case(screen, true, ENOMEM, 2, 2, false, PIPE_UNKNOWN_CONTEXT_RESET);
   refusal_case(screen, false, ENOSPC, 1, 1, true, PIPE_GUILTY_CONTEXT_RESET);
   refusal_case(screen, true, EIO, 1, 1, true, PIPE_GUILTY_CONTEXT_RESET);
   refusal_case(screen, true, 524, 1, 1, false, PIPE_NO_RESET);
   refusal_case(screen, true, E2BIG, 1, 1, false, PIPE_UNKNOWN_CONTEXT_RESET);
   refusal_case(screen, false, E2BIG, 1, 1, false, PIPE_UNKNOWN_CONTEXT_RESET);

   /* G17 EINVAL refusal keeps PIPE_NO_RESET semantics intact. */
   if (agx_m5_render_resources(dev))
      refusal_case(screen, true, EINVAL, 1, 1, false, PIPE_NO_RESET);

   /* Untouched ENOMEM/ENOSPC waits for prior in-flight batches and evicts the
    * BO cache before retrying. */
   refusal_drain_retry_case(screen, ENOMEM);
   refusal_drain_retry_case(screen, ENOSPC);

   /* Coalesced pending batches hitting repeated untouched ENOMEM. */
   refusal_pending_case(screen, ENOMEM, 2);

   /* One of them needs more than the GPU's limits. */
   refusal_pending_case(screen, E2BIG, 1);

   refusal_drain_drop_case(screen, false);
   refusal_drain_drop_case(screen, true);

   /* agx_batch_drop_alloc_failed() reports PIPE_UNKNOWN_CONTEXT_RESET without
    * poisoning ctx->any_faults or downgrading PIPE_GUILTY_CONTEXT_RESET. */
   refusal_alloc_failed_case(screen);

   dev->ops.submit = saved;
   dev->params.max_commands_per_submission = saved_max;
   dev->params.features = saved_features;
}

static struct {
   bool acquire, unordered;
   uint32_t queue_id;
   unsigned inputs;
   uint64_t anchor_wait;
   uint16_t vdm_barrier, cdm_barrier;
} overlap_submit;

static int
inspect_overlap_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                       struct agx_submit_virt *virt)
{
   const struct drm_asahi_sync *syncs = (void *)(uintptr_t)submit->syncs;
   memset(&overlap_submit, 0, sizeof(overlap_submit));
   overlap_submit.queue_id = submit->queue_id;
   overlap_submit.inputs = submit->in_sync_count;
   for (unsigned i = 0; i < submit->in_sync_count; ++i) {
      if (syncs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ &&
          syncs[i].handle == current_ctx->in_sync_obj)
         overlap_submit.acquire = true;
      if (syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ &&
          syncs[i].handle == current_ctx->sib.anchor)
         overlap_submit.anchor_wait = syncs[i].timeline_value;
   }

   const uint8_t *data = (void *)(uintptr_t)submit->cmdbuf;
   for (size_t offset = 0; offset < submit->cmdbuf_size;) {
      const struct drm_asahi_cmd_header *h = (const void *)(data + offset);
      if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         overlap_submit.vdm_barrier = h->vdm_barrier;
         overlap_submit.cdm_barrier = h->cdm_barrier;
         overlap_submit.unordered = h->vdm_barrier == DRM_ASAHI_BARRIER_NONE &&
                                    h->cdm_barrier == DRM_ASAHI_BARRIER_NONE;
      }
      offset += sizeof(*h) + h->size;
   }
   return 0;
}

static void
run_server_wait_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved_features = dev->params.features;
   const bool multi_channel = agx_m5_render_resources(dev);
   if (multi_channel)
      dev->params.features |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
   CHECK(multi_channel ? agx_kernel_compute_overlap_supported(dev)
                       : agx_sibling_compute_supported(dev));
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   dev->ops.submit = inspect_overlap_submit;

   struct agx_va va = {.addr = 0x4000};
   struct agx_bo bos[5] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      bos[i] = (struct agx_bo){.handle = 100 + i, .refcnt = 1, .va = &va};

   /* Start the anchor and get deep enough for the next eligible batch to
    * use a sibling queue on kernels without multi-channel compute. */
   for (unsigned i = 0; i < 3; ++i)
      submit_storage_batch(ctx, &bos[i], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(ctx->sib.anchored);

   /* An empty pipe models a native sync file whose fence has not signalled.
    * The shim stubs its import. The intervening render must not consume the
    * acquire for a subsequent compute batch with disjoint BOs. */
   int acquire[2];
   CHECK(pipe(acquire) == 0);
   ctx->in_sync_fd = acquire[0];
   struct agx_batch *batch = agx_get_batch(ctx);
   ctx->batch = NULL;
   struct drm_asahi_cmd_render render = {0};
   agx_batch_submit(ctx, batch, NULL, &render);
   CHECK(overlap_submit.acquire);

   submit_storage_batch(ctx, &bos[3], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(!overlap_submit.unordered && overlap_submit.queue_id == ctx->queue_id);
   CHECK(overlap_submit.acquire);

   /* Once the acquire signals, independent work can overlap again. */
   CHECK(write(acquire[1], "x", 1) == 1);
   close(acquire[1]);
   submit_storage_batch(ctx, &bos[4], AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(!overlap_submit.acquire && ctx->in_sync_fd == -1);
   CHECK(multi_channel ? overlap_submit.unordered
                       : overlap_submit.queue_id != ctx->queue_id);

   agx_sync_all(ctx, "server wait test retirement");
   pctx->destroy(pctx);
   dev->params.features = saved_features;
}

static void
run_memory_barrier_checks(struct pipe_screen *screen, bool prior_read)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved_features = dev->params.features;
   const bool multi_channel = agx_m5_render_resources(dev);
   if (multi_channel)
      dev->params.features |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
   CHECK(multi_channel ? agx_kernel_compute_overlap_supported(dev)
                       : agx_sibling_compute_supported(dev));
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   dev->ops.submit = inspect_overlap_submit;

   struct pipe_resource *before =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         4096);
   struct pipe_resource *after =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         4096);
   CHECK(before && after);
   CHECK(agx_resource(before)->bo != agx_resource(after)->bo);

   hold_retirement = true;
   if (!multi_channel) {
      /* Start the anchor and put work on a sibling before the barrier. */
      for (unsigned i = 0; i < 3; ++i)
         submit_storage_batch(ctx, agx_resource(before)->bo,
                              AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   }

   struct agx_batch *batch = agx_get_compute_batch(ctx);
   const unsigned pre_barrier_idx = agx_batch_idx(batch);
   if (prior_read) {
      agx_batch_reads(batch, agx_resource(before));
   } else {
      agx_batch_init_state(batch);
      agx_batch_writes_storage(batch, agx_resource(before), 0);
      batch->incoherent_writes = true;
   }
   submit_storage_dispatch(ctx, batch, AGX_SIBLING_COMPUTE_MIN_THREADS, false);
   CHECK(ctx->sib.anchored);
   const uint64_t pending = ctx->sib.pending_point;
   CHECK((pending != 0) == !multi_channel);

   /* Gallium's translation of glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT).
    * Even a write to an unrelated SSBO must wait for every prior access. */
   pctx->memory_barrier(pctx, PIPE_BARRIER_SHADER_BUFFER);
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(BITSET_TEST(ctx->batches.submitted, pre_barrier_idx));
      batch = agx_get_compute_batch(ctx);
      agx_batch_init_state(batch);
      agx_batch_writes_storage(batch, agx_resource(after), 0);
      batch->incoherent_writes = true;
      submit_storage_dispatch(ctx, batch, AGX_SIBLING_COMPUTE_MIN_THREADS,
                              false);
      CHECK(overlap_submit.queue_id == ctx->queue_id);
      CHECK(overlap_submit.vdm_barrier == 0 && overlap_submit.cdm_barrier == 0);
      CHECK(overlap_submit.inputs == (!i && pending ? 1 : 0));
      CHECK(overlap_submit.anchor_wait == (i ? 0 : pending));
   }

   hold_retirement = false;
   agx_sync_all(ctx, "memory barrier test retirement");
   if (multi_channel) {
      /* Subsequent independent work can overlap once older work retires. */
      hold_retirement = true;
      submit_storage_batch(ctx, agx_resource(before)->bo,
                           AGX_SIBLING_COMPUTE_MIN_THREADS, false);
      submit_storage_batch(ctx, agx_resource(after)->bo,
                           AGX_SIBLING_COMPUTE_MIN_THREADS, false);
      CHECK(overlap_submit.unordered && !overlap_submit.inputs);
      hold_retirement = false;
      agx_sync_all(ctx, "overlap test retirement");
   }
   pipe_resource_reference(&before, NULL);
   pipe_resource_reference(&after, NULL);
   pctx->destroy(pctx);
   dev->params.features = saved_features;
}

static void
run_single_compute_acquire(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;

   /* Model a pending native acquire at the point where server sync leaves
    * it. The DRM shim accepts the import without requiring a real sync file. */
   int acquire[2];
   CHECK(pipe(acquire) == 0);
   ctx->in_sync_fd = acquire[0];
   expected_acquire = ctx->in_sync_obj;
   CHECK(expected_acquire);
   expected_inputs = 1;

   struct agx_batch *batch = agx_get_compute_batch(ctx);
   struct agx_cdm_dispatch dispatch = {
      .end = sizeof(uint32_t),
      .trace_mode = AGX_CDM_MODE_DIRECT,
   };
   util_dynarray_append(&batch->cdm_dispatch, dispatch);
   ctx->batch = NULL;

   struct drm_asahi_cmd_compute c = {0};
   agx_batch_submit(ctx, batch, &c, NULL);
   CHECK(calls == 1 && computes == 1 && renders == 0);

   close(acquire[1]);
   agx_sync_all(ctx, "single compute acquire retirement");
   pctx->destroy(pctx);
}

static void
run_g18_compute_resources(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   CHECK(dev->chip == AGX_CHIP_G18G);
   const uint64_t saved_features = dev->params.features;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;

   for (unsigned with_feat = 0; with_feat < 2; ++with_feat) {
      if (with_feat)
         dev->params.features = saved_features |
                                DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
      else
         dev->params.features = saved_features &
                                ~DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
      CHECK(agx_g18_compute_resources(dev) == (with_feat != 0));

      calls = computes = renders = expected_inputs = 0;
      expected_acquire = first_output = 0;
      memset(&recorded_computes, 0, sizeof(recorded_computes));

      /* Two dispatches exercise both the intermediate prepass submit and the
       * tail submit in agx_batch_submit(). */
      struct agx_batch *batch = agx_get_compute_batch(ctx);
      struct agx_cdm_dispatch first = {
         .start = 0,
         .end = 32,
         .trace_mode = AGX_CDM_MODE_DIRECT,
         .resources = {
            .version = 2,
            .flags = 1,
            .registers_16 = 48,
            .scratch_bytes = 128,
            .spectpr_scratch_bytes = 128,
            .staging_16 = 6,
            .local_bytes = 512,
            .local_size = {32, 2, 1},
         },
      };
      struct agx_cdm_dispatch second = {
         .start = 32,
         .end = 64,
         .trace_mode = AGX_CDM_MODE_DIRECT,
         .resources = {
            .version = 0,
            .flags = 1,
            .registers_16 = 32,
         },
      };
      util_dynarray_append(&batch->cdm_dispatch, first);
      util_dynarray_append(&batch->cdm_dispatch, second);
      ctx->batch = NULL;

      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);

      CHECK(calls == 2 && computes == 2 && renders == 0);
      CHECK(recorded_computes.count == 2);
      for (unsigned i = 0; i < 2; ++i) {
         if (with_feat) {
            CHECK(recorded_computes.size[i] ==
                  sizeof(struct drm_asahi_cmd_compute_g18));
            CHECK(recorded_computes.flags[i] & DRM_ASAHI_COMPUTE_G18_RESOURCES);
         } else {
            CHECK(recorded_computes.size[i] ==
                  sizeof(struct drm_asahi_cmd_compute));
            CHECK(!(recorded_computes.flags[i] &
                    DRM_ASAHI_COMPUTE_G18_RESOURCES));
         }
      }
      if (with_feat) {
         CHECK(recorded_computes.resources[0].version == 2);
         CHECK(recorded_computes.resources[0].registers_16 == 48);
         CHECK(recorded_computes.resources[0].scratch_bytes == 128);
         CHECK(recorded_computes.resources[0].local_bytes == 512);
         CHECK(recorded_computes.resources[1].version == 1);
         CHECK(recorded_computes.resources[1].registers_16 == 32);
      }
      agx_sync_all(ctx, "g18 compute resources retirement");

      /* Zero-private-scratch textured dispatches: legacy kernels without
       * DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES cannot establish the bit-18
       * texture-state contract and must refuse cleanly without emitting bit 18
       * or partial prepass submits; kernels advertising bit 52 submit the
       * 264-byte versioned payload carrying both flags. */
      const struct agx_cdm_dispatch zero_scratch_buf = {
         .start = 0,
         .end = 32,
         .trace_mode = AGX_CDM_MODE_DIRECT,
         .texture_state = false,
         .resources = {
            .version = 2,
            .flags = 1,
            .registers_16 = 32,
            .scratch_bytes = 0,
            .spectpr_scratch_bytes = 0,
            .local_bytes = 0,
            .local_size = {32, 1, 1},
         },
      };
      const struct agx_cdm_dispatch zero_scratch_tex = {
         .start = 32,
         .end = 64,
         .trace_mode = AGX_CDM_MODE_DIRECT,
         .texture_state = true,
         .resources = {
            .version = 2,
            .flags = 1,
            .registers_16 = 40,
            .scratch_bytes = 0,
            .spectpr_scratch_bytes = 0,
            .local_bytes = 0,
            .local_size = {32, 1, 1},
         },
      };

      if (with_feat) {
         calls = computes = renders = expected_inputs = 0;
         expected_acquire = first_output = 0;
         memset(&recorded_computes, 0, sizeof(recorded_computes));
         ctx->any_faults = false;

         struct agx_batch *tex_batch = agx_get_compute_batch(ctx);
         struct agx_cdm_dispatch prepass_tex = zero_scratch_tex;
         prepass_tex.start = 0;
         prepass_tex.end = 32;
         util_dynarray_append(&tex_batch->cdm_dispatch, prepass_tex);
         util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_tex);
         ctx->batch = NULL;

         struct drm_asahi_cmd_compute tc = {0};
         agx_batch_submit(ctx, tex_batch, &tc, NULL);

         CHECK(!ctx->any_faults);
         CHECK(calls == 2 && computes == 2 && renders == 0);
         CHECK(recorded_computes.count == 2);
         for (unsigned i = 0; i < 2; ++i) {
            CHECK(recorded_computes.size[i] ==
                  sizeof(struct drm_asahi_cmd_compute_g18));
            CHECK((recorded_computes.flags[i] &
                   (DRM_ASAHI_COMPUTE_G18_RESOURCES |
                    DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE)) ==
                  (DRM_ASAHI_COMPUTE_G18_RESOURCES |
                   DRM_ASAHI_COMPUTE_USES_TEXTURE_STATE));
            CHECK(recorded_computes.resources[i].version == 2);
            CHECK(recorded_computes.resources[i].registers_16 == 40);
            CHECK(recorded_computes.resources[i].scratch_bytes == 0);
            CHECK(recorded_computes.resources[i].spectpr_scratch_bytes == 0);
         }
         agx_sync_all(ctx, "g18 textured compute retirement");
      } else {
         /* Exercise textured dispatch in prepass position, tail position after
          * a buffer-only prepass, and single-dispatch tail position. */
         for (unsigned pattern = 0; pattern < 3; ++pattern) {
            calls = computes = renders = expected_inputs = 0;
            expected_acquire = first_output = 0;
            memset(&recorded_computes, 0, sizeof(recorded_computes));
            ctx->any_faults = false;

            struct agx_batch *tex_batch = agx_get_compute_batch(ctx);
            if (pattern == 0) {
               struct agx_cdm_dispatch prepass_tex = zero_scratch_tex;
               prepass_tex.start = 0;
               prepass_tex.end = 32;
               util_dynarray_append(&tex_batch->cdm_dispatch, prepass_tex);
               util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_buf);
            } else if (pattern == 1) {
               util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_buf);
               util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_tex);
            } else {
               util_dynarray_append(&tex_batch->cdm_dispatch, zero_scratch_tex);
            }
            ctx->batch = NULL;

            struct drm_asahi_cmd_compute tc = {0};
            agx_batch_submit(ctx, tex_batch, &tc, NULL);

            CHECK(ctx->any_faults);
            CHECK(calls == 0 && computes == 0 && renders == 0);
            CHECK(recorded_computes.count == 0);
            ctx->any_faults = false;
            agx_sync_all(ctx, "g18 legacy textured compute refusal");
         }
      }
   }

   dev->params.features = saved_features;

   /* Empty compute passes (cdm.bo allocated with 0 recorded dispatches):
    * - On G18G, a mixed batch drops compute, submits the render, and must set
    *   batch->compute_dropped so query_state[].has_cdm stays false and
    *   retirement does not consume unwritten compute timestamps.
    * - On G17G (base M5), a mixed batch must follow the shared M5 path
    *   (drop compute, set batch->compute_dropped, and submit the render)
    *   instead of rejecting the whole batch; a compute-only empty batch must
    *   retire cleanly without native_rejected. */
   {
      const enum agx_chip saved_chip = dev->chip;
      const enum agx_chip chips[2] = {AGX_CHIP_G18G, AGX_CHIP_G17G};

      for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
         dev->chip = chips[ci];
         calls = computes = renders = expected_inputs = 0;
         expected_acquire = first_output = 0;
         memset(&recorded_computes, 0, sizeof(recorded_computes));
         ctx->any_faults = false;
         hold_submitted = true;

         struct agx_batch *mixed = agx_get_batch(ctx);
         const unsigned idx = agx_batch_idx(mixed);
         mixed->cdm = agx_encoder_allocate(mixed, dev);
         ctx->batch = NULL;

         struct drm_asahi_cmd_compute c = {0};
         struct drm_asahi_cmd_render r = {0};
         agx_batch_submit(ctx, mixed, &c, &r);

         CHECK(!mixed->native_rejected);
         CHECK(mixed->compute_dropped);
         CHECK(calls == 1 && computes == 0 && renders == 1);
         CHECK(!ctx->batches.query_state[idx].has_cdm);
         CHECK(ctx->batches.query_state[idx].has_vdm);

         hold_submitted = false;
         agx_sync_all(ctx, "empty compute mixed batch retirement");
      }

      /* G17G compute-only batch with 0 dispatches retires cleanly via
       * compute_dropped without native_rejected. */
      dev->chip = AGX_CHIP_G17G;
      calls = computes = renders = expected_inputs = 0;
      expected_acquire = first_output = 0;
      memset(&recorded_computes, 0, sizeof(recorded_computes));
      ctx->any_faults = false;

      struct agx_batch *empty_cs = agx_get_compute_batch(ctx);
      ctx->batch = NULL;
      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, empty_cs, &c, NULL);

      CHECK(!empty_cs->native_rejected);
      CHECK(empty_cs->compute_dropped);
      CHECK(calls == 0 && computes == 0 && renders == 0);

      /* Dropped render on HAL300 (all draws refused in a mixed batch):
       * compute still submits, batch->render_dropped is set so
       * query_state[].has_vdm stays false, and retirement folds only compute
       * timestamps instead of unwritten/stale render timestamps. */
      for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
         dev->chip = chips[ci];
         calls = computes = renders = expected_inputs = 0;
         expected_acquire = first_output = 0;
         memset(&recorded_computes, 0, sizeof(recorded_computes));
         ctx->any_faults = false;
         hold_submitted = true;

         struct agx_batch *mixed = agx_get_batch(ctx);
         const unsigned idx = agx_batch_idx(mixed);
         mixed->vdm = agx_encoder_allocate(mixed, dev);
         mixed->cdm = agx_encoder_allocate(mixed, dev);
         struct agx_cdm_dispatch dispatch = {
            .start = 0,
            .end = 32,
            .trace_mode = AGX_CDM_MODE_DIRECT,
            .resources = {.version = 0, .flags = 1, .registers_16 = 32},
         };
         util_dynarray_append(&mixed->cdm_dispatch, dispatch);
         mixed->draws_refused = 1;
         mixed->draws = 0;

         uint64_t qvals[2] = {0, UINT64_MAX};
         struct agx_batch_timestamp qts = {.cpu = qvals};
         util_dynarray_append(&mixed->timestamps, qts);
         mixed->has_cdm_end_ts = true;
         CHECK(agx_ensure_timestamps(ctx));
         struct agx_timestamps *ts_map =
            ctx->timestamps ? agx_bo_map(ctx->timestamps) : NULL;
         CHECK(ts_map);
         ts_map[idx].comp_start = 500;
         ts_map[idx].comp_end = 600;
         ts_map[idx].vtx_start = 1;
         ts_map[idx].frag_end = 999999;

         ctx->batch = NULL;
         struct drm_asahi_cmd_compute c = {0};
         struct drm_asahi_cmd_render r = {0};
         agx_batch_submit(ctx, mixed, &c, &r);

         CHECK(!mixed->native_rejected);
         CHECK(mixed->render_dropped);
         CHECK(!mixed->compute_dropped);
         CHECK(calls == 1 && computes == 1 && renders == 0);
         CHECK(ctx->batches.query_state[idx].has_cdm);
         CHECK(!ctx->batches.query_state[idx].has_vdm);

         hold_submitted = false;
         agx_sync_all(ctx, "dropped render mixed batch retirement");
         CHECK(qvals[1] == 500 && qvals[0] == 600);
      }

      /* Native-rejected batch must never fold unwritten/stale timestamps on
       * retirement. */
      dev->chip = AGX_CHIP_G17G;
      calls = computes = renders = expected_inputs = 0;
      expected_acquire = first_output = 0;
      memset(&recorded_computes, 0, sizeof(recorded_computes));
      ctx->any_faults = false;

      struct agx_batch *rejected = agx_get_batch(ctx);
      const unsigned ridx = agx_batch_idx(rejected);
      rejected->vdm = agx_encoder_allocate(rejected, dev);
      rejected->cdm = agx_encoder_allocate(rejected, dev);
      rejected->native_rejected = true;

      uint64_t rqvals[2] = {0, UINT64_MAX};
      struct agx_batch_timestamp rqts = {.cpu = rqvals};
      util_dynarray_append(&rejected->timestamps, rqts);
      CHECK(agx_ensure_timestamps(ctx));
      struct agx_timestamps *rts_map =
         ctx->timestamps ? agx_bo_map(ctx->timestamps) : NULL;
      CHECK(rts_map);
      rts_map[ridx].comp_start = 10;
      rts_map[ridx].comp_end = 20;
      rts_map[ridx].vtx_start = 1;
      rts_map[ridx].frag_end = 999999;

      ctx->batch = NULL;
      struct drm_asahi_cmd_compute rc = {0};
      struct drm_asahi_cmd_render rr = {0};
      agx_batch_submit(ctx, rejected, &rc, &rr);

      CHECK(calls == 0 && computes == 0 && renders == 0);
      CHECK(rqvals[0] == 0 && rqvals[1] == UINT64_MAX);

      dev->chip = saved_chip;
   }

   pctx->destroy(pctx);
}


static struct pipe_resource *
create_test_tex2d(struct pipe_screen *screen, enum pipe_format fmt, unsigned w,
                  unsigned h, unsigned bind)
{
   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = fmt,
      .width0 = w,
      .height0 = h,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 1,
      .bind = bind,
   };
   struct pipe_resource *r = screen->resource_create(screen, &tmpl);
   CHECK(r);
   return r;
}

static void
run_clear_absorption_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   if (agx_chip_g17_m5(dev->chip))
      return;

   dev->ops.submit = inspect_coalesced_submit;
   dev->params.max_commands_per_submission = 64;

   /* 1. Whole-batch absorption across distinct FBO keys (RT remap + depth). */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      coalesced_calls = 0;

      struct pipe_resource *tex_a = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *tex_b = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *depth_a = create_test_tex2d(
         screen, PIPE_FORMAT_Z32_FLOAT, 32, 32,
         PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW);

      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
         .zsbuf = {.texture = depth_a, .format = depth_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0xffffffff, 0xff,
                  NULL, &col, 0.25, 0);

      struct agx_batch *w = agx_writer_get(ctx, agx_resource(tex_a)->bo->handle);
      CHECK(w && agx_batch_is_active(w));
      CHECK(w->clear == (PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH));

      /* Switch to FBO B: tex_a remapped to RT1, depth_a kept, tex_b added at RT0. */
      struct pipe_framebuffer_state fb_b = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 2,
         .cbufs[0] = {.texture = tex_b, .format = tex_b->format},
         .cbufs[1] = {.texture = tex_a, .format = tex_a->format},
         .zsbuf = {.texture = depth_a, .format = depth_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_init_state(b);

      CHECK(!agx_batch_is_active(w));
      CHECK(b->clear == (PIPE_CLEAR_COLOR1 | PIPE_CLEAR_DEPTH));
      CHECK(b->resolve == (PIPE_CLEAR_COLOR1 | PIPE_CLEAR_DEPTH));
      CHECK(!(b->load & PIPE_CLEAR_COLOR1));
      CHECK(b->clear_depth == 0.25);
      CHECK(b->clear_color[1].f[0] == 0.25f && b->clear_color[1].f[1] == 0.5f &&
            b->clear_color[1].f[2] == 0.75f && b->clear_color[1].f[3] == 1.0f);
      CHECK(b->uploaded_clear_color[1] != 0);
      CHECK(agx_writer_get(ctx, agx_resource(tex_a)->bo->handle) == b);
      CHECK(agx_writer_get(ctx, agx_resource(depth_a)->bo->handle) == b);
      CHECK(coalesced_calls == 0);

      agx_sync_all(ctx, "clear absorb positive");
      pipe_resource_reference(&tex_a, NULL);
      pipe_resource_reference(&tex_b, NULL);
      pipe_resource_reference(&depth_a, NULL);
      pctx->destroy(pctx);
   }

   /* 2. Partial coverage must NOT leave w half-absorbed. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      coalesced_calls = 0;

      struct pipe_resource *tex_a = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *tex_b = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);

      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 2,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
         .cbufs[1] = {.texture = tex_b, .format = tex_b->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_COLOR1, 0xffffffff, 0xff,
                  NULL, &col, 1.0, 0);

      struct agx_batch *w = agx_writer_get(ctx, agx_resource(tex_a)->bo->handle);
      CHECK(w && agx_batch_is_active(w));

      /* FBO B only binds tex_a, missing cleared tex_b -> cannot absorb w. */
      struct pipe_framebuffer_state fb_b = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_init_state(b);

      CHECK(b->clear == 0);
      CHECK(b->load & PIPE_CLEAR_COLOR0);
      CHECK(!agx_batch_is_active(w)); /* flushed normally by agx_batch_writes */

      agx_sync_all(ctx, "clear absorb partial reject");
      pipe_resource_reference(&tex_a, NULL);
      pipe_resource_reference(&tex_b, NULL);
      pctx->destroy(pctx);
   }

   /* 3. Dimension mismatch (mip 0 vs mip 1) must NOT absorb. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);

      struct pipe_resource *tex_a = create_test_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);

      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format, .level = 0},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col = {.f = {0.4f, 0.5f, 0.6f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xffffffff, 0xff, NULL, &col, 1.0, 0);

      struct pipe_framebuffer_state fb_b = {
         .width = 16,
         .height = 16,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format, .level = 1},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_init_state(b);

      CHECK(b->clear == 0);

      agx_sync_all(ctx, "clear absorb dim mismatch");
      pipe_resource_reference(&tex_a, NULL);
      pctx->destroy(pctx);
   }

   /* 4. Re-clearing an absorbed attachment on a different FBO with a new clear
    * value V2 must preserve V2 rather than letting absorption overwrite it with
    * the earlier clear value V1 (including on AGX2 / G18G). */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);

      struct pipe_resource *tex_a =
         create_test_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
                           PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *tex_b =
         create_test_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
                           PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);

      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col_v1 = {.f = {0.1f, 0.2f, 0.3f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xffffffff, 0xff, NULL, &col_v1, 0.25, 0);

      struct pipe_framebuffer_state fb_b = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 2,
         .cbufs[0] = {.texture = tex_b, .format = tex_b->format},
         .cbufs[1] = {.texture = tex_a, .format = tex_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      union pipe_color_union col_v2 = {.f = {0.9f, 0.8f, 0.7f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR1, 0xffffffff, 0xff, NULL, &col_v2, 0.75, 0);

      struct agx_batch *b = agx_writer_get(ctx, agx_resource(tex_a)->bo->handle);
      CHECK(b && agx_batch_is_active(b));
      CHECK((b->clear & PIPE_CLEAR_COLOR1) != 0);
      CHECK(b->clear_color[1].f[0] == col_v2.f[0] &&
            b->clear_color[1].f[1] == col_v2.f[1] &&
            b->clear_color[1].f[2] == col_v2.f[2]);

      agx_sync_all(ctx, "clear absorb V1->V2");
      pipe_resource_reference(&tex_a, NULL);
      pipe_resource_reference(&tex_b, NULL);
      pctx->destroy(pctx);
   }

   /* 5. Uncleared companion attachment rejection: if FBO A binds tex_b without
    * clearing it (taking over ctx->writers[tex_b] from an earlier writer w0),
    * FBO B binding only tex_a must refuse absorption so ctx->writers[tex_b] is
    * never cleared to NULL while w0 is still in flight. */
   {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);

      struct pipe_resource *tex_a =
         create_test_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
                           PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      struct pipe_resource *tex_b =
         create_test_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 32,
                           PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);

      /* Prior writer w0 on tex_b */
      struct pipe_framebuffer_state fb_b0 = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_b, .format = tex_b->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b0);
      union pipe_color_union col0 = {.f = {0.4f, 0.5f, 0.6f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xffffffff, 0xff, NULL, &col0, 1.0, 0);

      /* FBO A binds {tex_a, tex_b} but clears ONLY COLOR0 (tex_a). */
      struct pipe_framebuffer_state fb_a = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 2,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
         .cbufs[1] = {.texture = tex_b, .format = tex_b->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_a);
      union pipe_color_union col1 = {.f = {0.2f, 0.3f, 0.4f, 1.0f}};
      pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xffffffff, 0xff, NULL, &col1, 1.0, 0);

      /* FBO B binds ONLY tex_a: must refuse absorbing FBO A and keep tex_b's writer. */
      struct pipe_framebuffer_state fb_b = {
         .width = 32,
         .height = 32,
         .nr_cbufs = 1,
         .cbufs[0] = {.texture = tex_a, .format = tex_a->format},
      };
      pctx->set_framebuffer_state(pctx, &fb_b);
      struct agx_batch *b = agx_get_batch(ctx);
      agx_batch_init_state(b);

      CHECK(b->clear == 0);
      CHECK(agx_writer_get(ctx, agx_resource(tex_b)->bo->handle) != NULL);

      agx_sync_all(ctx, "clear absorb companion writer");
      pipe_resource_reference(&tex_a, NULL);
      pipe_resource_reference(&tex_b, NULL);
      pctx->destroy(pctx);
   }
}

static int
g18_indirect_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
                    struct agx_submit_virt *virt)
{
   CHECK(g18_indirect_state.submit_calls <
         ARRAY_SIZE(g18_indirect_state.submits));
   unsigned idx = g18_indirect_state.submit_calls++;
   unsigned c_cnt = 0, r_cnt = 0;
   const uint8_t *data = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   size_t cursor = 0;
   while (cursor < submit->cmdbuf_size) {
      const struct drm_asahi_cmd_header *h = (const void *)(data + cursor);
      if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE)
         c_cnt++;
      else if (h->cmd_type == DRM_ASAHI_CMD_RENDER)
         r_cnt++;
      cursor += sizeof(*h) + h->size;
   }
   g18_indirect_state.submits[idx].in_sync_count = submit->in_sync_count;
   g18_indirect_state.submits[idx].out_sync_count = submit->out_sync_count;
   g18_indirect_state.submits[idx].cmdbuf_size = submit->cmdbuf_size;
   g18_indirect_state.submits[idx].computes = c_cnt;
   g18_indirect_state.submits[idx].renders = r_cnt;

   /* Simulate asynchronous drm/aurora submission: do not publish GPU-written
    * indirect counts here; only publish them when the driver waits on the
    * explicit output syncobj via drmSyncobjWait(). */
   if (submit->out_sync_count == 1) {
      const struct drm_asahi_sync *syncs = (const void *)(uintptr_t)submit->syncs;
      CHECK(syncs[submit->in_sync_count].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      g18_indirect_state.pending_syncobj = syncs[submit->in_sync_count].handle;
      CHECK(g18_indirect_state.pending_syncobj != 0);
   }
   return 0;
}

static void
run_g18_indirect_sync(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   CHECK(dev->chip == AGX_CHIP_G18G);
   dev->ops.submit = g18_indirect_submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;

   /* 1. Direct -> Direct -> Indirect (local) -> Indirect (local) + Render
    * (models tessellation + geometry shader prepass on G18G). Every split
    * prepass submission carries a private out_sync_count == 1 for safe failed
    * submit retirement, while only Indirect reads wait on it (wait_calls == 2). */
   {
      memset(&g18_indirect_state, 0, sizeof(g18_indirect_state));
      g18_indirect_state.active = true;

      struct agx_batch *batch = agx_get_batch(ctx);
      batch->cdm = agx_encoder_allocate(batch, dev);
      struct agx_ptr ind2 = agx_pool_alloc_aligned(&batch->pool, 24, 16);
      struct agx_ptr ind3 = agx_pool_alloc_aligned(&batch->pool, 24, 16);
      uint32_t zero_local[6] = {0, 0, 1, 64, 1, 1};
      memcpy(ind2.cpu, zero_local, sizeof(zero_local));
      memcpy(ind3.cpu, zero_local, sizeof(zero_local));

      g18_indirect_state.steps[0] = (struct g18_indirect_wait_step){
         .dst = ind2.cpu, .values = {1, 1, 1, 64, 1, 1}, .count = 6,
      };
      g18_indirect_state.steps[1] = (struct g18_indirect_wait_step){
         .dst = ind3.cpu, .values = {2, 1, 1, 64, 1, 1}, .count = 6,
      };
      g18_indirect_state.step_count = 2;

      struct agx_cdm_dispatch d[4] = {
         {.start = 0, .end = 32, .trace_mode = AGX_CDM_MODE_DIRECT},
         {.start = 32, .end = 64, .trace_mode = AGX_CDM_MODE_DIRECT},
         {.start = 64, .end = 96, .trace_mode = AGX_CDM_MODE_INDIRECT_LOCAL,
          .trace_indirect = ind2.gpu},
         {.start = 96, .end = 128, .trace_mode = AGX_CDM_MODE_INDIRECT_LOCAL,
          .trace_indirect = ind3.gpu},
      };
      for (unsigned i = 0; i < 4; ++i)
         util_dynarray_append(&batch->cdm_dispatch, d[i]);
      ctx->batch = NULL;

      struct drm_asahi_cmd_compute c = {0};
      struct drm_asahi_cmd_render r = {0};
      agx_batch_submit(ctx, batch, &c, &r);

      CHECK(!ctx->any_faults);
      CHECK(g18_indirect_state.wait_calls == 2);
      CHECK(g18_indirect_state.submit_calls == 5);
      /* Direct -> Direct: async (private out_sync for failure retirement, zero CPU wait). */
      CHECK(g18_indirect_state.submits[0].computes == 1 &&
            g18_indirect_state.submits[0].out_sync_count == 1);
      /* Direct -> Indirect: explicit out_sync wait before reading ind2. */
      CHECK(g18_indirect_state.submits[1].computes == 1 &&
            g18_indirect_state.submits[1].out_sync_count == 1);
      /* Indirect -> Indirect: non-empty after wait, explicit wait before ind3. */
      CHECK(g18_indirect_state.submits[2].computes == 1 &&
            g18_indirect_state.submits[2].out_sync_count == 1);
      /* Indirect -> Render: non-empty after wait, private out_sync, no extra wait. */
      CHECK(g18_indirect_state.submits[3].computes == 1 &&
            g18_indirect_state.submits[3].out_sync_count == 1);
      /* Final render tail carries batch output syncs. */
      CHECK(g18_indirect_state.submits[4].renders == 1 &&
            g18_indirect_state.submits[4].out_sync_count >= 3);

      g18_indirect_state.active = false;
      agx_sync_all(ctx, "g18 indirect tess+gs retirement");
   }

   /* 2. Indirect-first pure-compute batch (cdm_dispatch[0] is INDIRECT_GLOBAL):
    * must submit a 0-cmd fence wait with out_sync_count == 1 and wait before
    * reading the indirect grid, so the non-empty dispatch is submitted. */
   {
      memset(&g18_indirect_state, 0, sizeof(g18_indirect_state));
      g18_indirect_state.active = true;

      struct agx_batch *batch = agx_get_compute_batch(ctx);
      struct agx_ptr ind0 = agx_pool_alloc_aligned(&batch->pool, 12, 16);
      uint32_t zero_global[3] = {0, 0, 0};
      memcpy(ind0.cpu, zero_global, sizeof(zero_global));

      g18_indirect_state.steps[0] = (struct g18_indirect_wait_step){
         .dst = ind0.cpu, .values = {4, 1, 1, 0, 0, 0}, .count = 3,
      };
      g18_indirect_state.step_count = 1;

      struct agx_cdm_dispatch d0 = {
         .start = 0, .end = 32,
         .trace_mode = AGX_CDM_MODE_INDIRECT_GLOBAL,
         .trace_indirect = ind0.gpu,
      };
      util_dynarray_append(&batch->cdm_dispatch, d0);
      ctx->batch = NULL;

      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);

      CHECK(!ctx->any_faults);
      CHECK(g18_indirect_state.wait_calls == 1);
      CHECK(g18_indirect_state.submit_calls == 2);
      /* 0-cmd fence wait */
      CHECK(g18_indirect_state.submits[0].cmdbuf_size == 0 &&
            g18_indirect_state.submits[0].computes == 0 &&
            g18_indirect_state.submits[0].out_sync_count == 1);
      /* Non-empty indirect compute tail */
      CHECK(g18_indirect_state.submits[1].computes == 1 &&
            g18_indirect_state.submits[1].out_sync_count >= 3);

      g18_indirect_state.active = false;
      agx_sync_all(ctx, "g18 indirect-first retirement");
   }

   /* 3. Truly empty indirect dispatch still skipped after waiting. */
   {
      memset(&g18_indirect_state, 0, sizeof(g18_indirect_state));
      g18_indirect_state.active = true;

      struct agx_batch *batch = agx_get_compute_batch(ctx);
      struct agx_ptr ind0 = agx_pool_alloc_aligned(&batch->pool, 24, 16);
      uint32_t zero_local[6] = {0, 0, 1, 64, 1, 1};
      memcpy(ind0.cpu, zero_local, sizeof(zero_local));

      struct agx_cdm_dispatch d0 = {
         .start = 0, .end = 32,
         .trace_mode = AGX_CDM_MODE_INDIRECT_LOCAL,
         .trace_indirect = ind0.gpu,
      };
      util_dynarray_append(&batch->cdm_dispatch, d0);
      ctx->batch = NULL;

      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);

      CHECK(!ctx->any_faults);
      CHECK(g18_indirect_state.wait_calls == 1);
      CHECK(g18_indirect_state.submit_calls == 2);
      CHECK(g18_indirect_state.submits[0].cmdbuf_size == 0 &&
            g18_indirect_state.submits[0].out_sync_count == 1);
      /* Empty indirect dispatch skipped; tail still publishes output syncs. */
      CHECK(g18_indirect_state.submits[1].computes == 0 &&
            g18_indirect_state.submits[1].out_sync_count >= 3);

      g18_indirect_state.active = false;
      agx_sync_all(ctx, "g18 empty indirect retirement");
   }

   /* 4. Contrasting all-direct fast path: zero CPU waits while each prepass
    * still carries a private out_sync for safe failure retirement. */
   {
      memset(&g18_indirect_state, 0, sizeof(g18_indirect_state));
      g18_indirect_state.active = true;

      struct agx_batch *batch = agx_get_compute_batch(ctx);
      for (unsigned i = 0; i < 3; ++i) {
         struct agx_cdm_dispatch d = {
            .start = i * 32, .end = (i + 1) * 32,
            .trace_mode = AGX_CDM_MODE_DIRECT,
         };
         util_dynarray_append(&batch->cdm_dispatch, d);
      }
      ctx->batch = NULL;

      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);

      CHECK(!ctx->any_faults);
      CHECK(g18_indirect_state.wait_calls == 0);
      CHECK(g18_indirect_state.submit_calls == 3);
      CHECK(g18_indirect_state.submits[0].out_sync_count == 1);
      CHECK(g18_indirect_state.submits[1].out_sync_count == 1);
      CHECK(g18_indirect_state.submits[2].out_sync_count >= 3);

      g18_indirect_state.active = false;
      agx_sync_all(ctx, "g18 direct fast-path retirement");
   }

   /* 5. Wait failure after an accepted prepass submit hands the output syncobj
    * to agx_retire_failed_submit() and faults the context cleanly without
    * submitting subsequent dispatches. */
   {
      memset(&g18_indirect_state, 0, sizeof(g18_indirect_state));
      g18_indirect_state.active = true;
      g18_indirect_state.fail_next_wait = true;

      struct agx_batch *batch = agx_get_compute_batch(ctx);
      struct agx_ptr ind1 = agx_pool_alloc_aligned(&batch->pool, 24, 16);
      uint32_t nonzero_local[6] = {1, 1, 1, 64, 1, 1};
      memcpy(ind1.cpu, nonzero_local, sizeof(nonzero_local));

      struct agx_cdm_dispatch d[2] = {
         {.start = 0, .end = 32, .trace_mode = AGX_CDM_MODE_DIRECT},
         {.start = 32, .end = 64, .trace_mode = AGX_CDM_MODE_INDIRECT_LOCAL,
          .trace_indirect = ind1.gpu},
      };
      util_dynarray_append(&batch->cdm_dispatch, d[0]);
      util_dynarray_append(&batch->cdm_dispatch, d[1]);
      ctx->batch = NULL;
      ctx->any_faults = false;

      struct drm_asahi_cmd_compute c = {0};
      agx_batch_submit(ctx, batch, &c, NULL);

      CHECK(ctx->any_faults);
      CHECK(g18_indirect_state.wait_calls == 1);
      CHECK(g18_indirect_state.submit_calls == 1);
      CHECK(g18_indirect_state.submits[0].out_sync_count == 1);

      g18_indirect_state.active = false;
      ctx->any_faults = false;
      agx_sync_all(ctx, "g18 indirect wait-failure retirement");
   }

   pctx->destroy(pctx);
}

static void
run_zls_depth_only_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   int (*saved_submit)(struct agx_device *, struct drm_asahi_submit *,
                       struct agx_submit_virt *) = dev->ops.submit;
   dev->ops.submit = inspect_coalesced_submit;
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   const uint64_t saved_features = dev->params.features;
   const bool chip_eligible = agx_chip_zls_depth_only(dev->chip);

   struct pipe_resource z32_templ = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_Z32_FLOAT,
      .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *z32 = screen->resource_create(screen, &z32_templ);
   CHECK(z32);

   struct pipe_resource z16_templ = z32_templ;
   z16_templ.format = PIPE_FORMAT_Z16_UNORM;
   struct pipe_resource *z16 = screen->resource_create(screen, &z16_templ);
   CHECK(z16);

   struct pipe_resource zs_templ = z32_templ;
   zs_templ.format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   struct pipe_resource *zs = screen->resource_create(screen, &zs_templ);
   CHECK(zs);

   struct pipe_resource ms_templ = z32_templ;
   ms_templ.nr_samples = ms_templ.nr_storage_samples = 4;
   struct pipe_resource *z32_ms = screen->resource_create(screen, &ms_templ);
   CHECK(z32_ms);

   struct pipe_resource col_templ = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *col = screen->resource_create(screen, &col_templ);
   CHECK(col);

   const union pipe_color_union clear_col = {.f = {0.25f, 0.5f, 0.75f, 1.0f}};

   /* 1. Single-sample depth-only (Z32F and Z16) with feature bit set. */
   dev->params.features = saved_features | DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY;
   struct pipe_resource *depths[2] = {z32, z16};
   for (unsigned i = 0; i < 2; ++i) {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .zsbuf = {.texture = depths[i], .format = depths[i]->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!!(coalesced_log[0].render_zls_ctrl[0] & 1ull) == chip_eligible);
   }

   /* 2. Without the feature, only the existing G17 paths keep bit 0. */
   dev->params.features = saved_features & ~DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY;
   for (unsigned i = 0; i < ARRAY_SIZE(depths); ++i) {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .zsbuf = {.texture = depths[i], .format = depths[i]->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      const bool expect_without_feat =
         chip_eligible && !agx_chip_is_agx3d(dev->chip) &&
         agx_chip_submission_model(dev->chip) != AGX_SUBMISSION_MODEL_CLASSIC;
      CHECK(!!(coalesced_log[0].render_zls_ctrl[0] & 1ull) == expect_without_feat);
   }

   dev->params.features = saved_features | DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY;

   /* 3. Negative: colour attachment present -> bit 0 clear. */
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = col, .format = col->format},
         .zsbuf = {.texture = z32, .format = z32->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0x1, 0, NULL,
                  &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_zls_ctrl[0] & 1ull));
   }

   /* 4. Negative: stencil attachment present -> bit 0 clear. */
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .zsbuf = {.texture = zs, .format = zs->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL, 0, 0, NULL,
                  &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_zls_ctrl[0] & 1ull));
   }

   /* 5. Negative: multisampled (4x) depth-only pass -> bit 0 clear. */
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .samples = 4,
         .zsbuf = {.texture = z32_ms, .format = z32_ms->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_zls_ctrl[0] & 1ull));
   }

   /* 6. Negative: shader memory writes in batch -> bit 0 clear. */
   {
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
         .zsbuf = {.texture = z32, .format = z32->format},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      coalesced_calls = 0;
      pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &clear_col, 0.5, 0);
      ctx->batch->draws = 1;
      ctx->batch->m5_shader_writes = true;
      pctx->flush(pctx, NULL, 0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(!(coalesced_log[0].render_zls_ctrl[0] & 1ull));
   }

   struct pipe_framebuffer_state none = {0};
   pctx->set_framebuffer_state(pctx, &none);
   dev->params.features = saved_features;
   dev->ops.submit = saved_submit;
   agx_sync_all(ctx, "zls depth only");
   pipe_resource_reference(&z32, NULL);
   pipe_resource_reference(&z16, NULL);
   pipe_resource_reference(&zs, NULL);
   pipe_resource_reference(&z32_ms, NULL);
   pipe_resource_reference(&col, NULL);
   pctx->destroy(pctx);
}

static void
run_shared_coalesce_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   struct agx_screen *agx_scr = agx_screen(screen);
   const uint64_t saved_features = dev->params.features;
   int (*saved_submit)(struct agx_device *, struct drm_asahi_submit *,
                       struct agx_submit_virt *) = dev->ops.submit;
   const bool agx3 =
      agx_chip_native_agx3(dev->chip) || agx_m5_render_resources(dev);
   const bool stage_pfx =
      agx_chip_agx3bc_path(dev->chip) && !agx_chip_g17_m5(dev->chip);
   const uint16_t none = agx3 ? DRM_ASAHI_BARRIER_NONE : 0;

   dev->ops.submit = inspect_coalesced_submit;
   dev->params.max_commands_per_submission = 64;
   if (stage_pfx)
      dev->params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   p_atomic_set(&agx_scr->flush_wait_seqid, 0);
   ctx->flush_my_seqid = 0;
   ctx->flush_other_seqid = 0;

   int ready_rw_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
   int ready_ro_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
   int unsignaled_pipe[2];
   int ro_ready_rw_busy_pipe[2];
   CHECK(ready_rw_fd >= 0 && ready_ro_fd >= 0);
   CHECK(pipe(unsignaled_pipe) == 0);
   CHECK(pipe(ro_ready_rw_busy_pipe) == 0);
   /* A non-empty pipe read end reports POLLIN (no pending writer) while
    * reporting !POLLOUT (pending reader), mirroring a dma-buf with active
    * foreign readers. */
   CHECK(write(ro_ready_rw_busy_pipe[1], "r", 1) == 1);

   struct agx_va va = {.addr = 0x20000};
   struct agx_bo bo_priv0 = {.handle = 401, .refcnt = 1, .va = &va};
   struct agx_bo bo_priv1 = {.handle = 402, .refcnt = 1, .va = &va};
   struct agx_bo bo_shared_ro = {
      .handle = 403, .refcnt = 1, .va = &va, .flags = AGX_BO_SHARED,
      .prime_fd = ready_ro_fd,
   };
   struct agx_bo bo_shared_rw = {
      .handle = 404, .refcnt = 1, .va = &va, .flags = AGX_BO_SHARED,
      .prime_fd = ready_rw_fd,
   };
   struct agx_resource res_priv0 = {0}, res_priv1 = {0};
   struct agx_resource res_ro = {0}, res_rw = {0};
   res_priv0.base.b.screen = screen;
   res_priv0.base.b.target = PIPE_BUFFER;
   res_priv0.bo = &bo_priv0;
   res_priv1.base.b.screen = screen;
   res_priv1.base.b.target = PIPE_BUFFER;
   res_priv1.bo = &bo_priv1;
   res_ro.base.b.screen = screen;
   res_ro.base.b.target = PIPE_BUFFER;
   res_ro.bo = &bo_shared_ro;
   res_rw.base.b.screen = screen;
   res_rw.base.b.target = PIPE_BUFFER;
   res_rw.bo = &bo_shared_rw;

   struct drm_asahi_cmd_render r = {0};
   struct drm_asahi_cmd_compute c = {0};

   /* 1. Private -> ready shared (cleanly signaled sync_file): coalesces into
    * one ioctl with zero redundant in_syncs, preserving RAW barrier and stage
    * prefixes, while immediately closing the group and exporting the release
    * fence to the shared BO. */
   shared_fd = ready_rw_fd;
   shared_ro_fd = ready_ro_fd;
   shared_sync_info_mock = true;
   shared_sync_info_status = 1;
   coalesced_calls = 0;
   shared_export_count = shared_import_count = 0;
   shared_export_flags = shared_import_flags = 0;
   last_exported_syncobj = 0;
   released = false;

   struct agx_batch *b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   CHECK(coalesced_calls == 0 && agx_batch_is_queued(b0));

   struct agx_batch *b1 = agx_get_batch(ctx);
   b1->initialized = true;
   uint32_t b1_syncobj = b1->syncobj;
   agx_batch_reads_stage(b1, &res_priv0, MESA_SHADER_FRAGMENT);
   agx_batch_writes(b1, &res_rw, 0);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   CHECK(coalesced_calls == 1 && !ctx->pending.batches.size);
   CHECK(coalesced_log[0].renders == 2 && coalesced_log[0].in_sync_count == 0);
   CHECK(coalesced_log[0].render_vdm_barriers[1] == 1);
   if (stage_pfx) {
      CHECK(coalesced_log[0].render_flags[1] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
      CHECK(coalesced_log[0].ta_vdm[1] == DRM_ASAHI_BARRIER_NONE);
   }
   CHECK(released && shared_export_count == 1 && shared_import_count == 1);
   CHECK(last_exported_syncobj == b1_syncobj);
   CHECK(shared_export_flags == DMA_BUF_SYNC_RW);
   CHECK(shared_import_flags == DMA_BUF_SYNC_WRITE);
   agx_sync_all(ctx, "shared coalesce 1");

   /* 2. Compositor pattern: shared RO -> private -> shared RO + shared RW.
    * The first standalone shared RO pass submits immediately (releasing the
    * client buffer right away with 0 poll() calls), while the subsequent
    * private pass coalesces into the final shared RO + shared RW composite
    * pass and flushes immediately. */
   coalesced_calls = 0;
   poll_calls = 0;
   shared_export_count = shared_import_count = 0;
   shared_ro_export_count = shared_ro_import_count = 0;
   shared_export_flags = shared_import_flags = 0;
   shared_ro_export_flags = shared_ro_import_flags = 0;
   released = false;

   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_reads(b0, &res_ro);
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   CHECK(coalesced_calls == 1 && !ctx->pending.batches.size && poll_calls == 0);
   CHECK(coalesced_log[0].renders == 1 && coalesced_log[0].in_sync_count == 0);
   CHECK(shared_ro_export_count == 1 && shared_ro_import_count == 1);

   b1 = agx_get_batch(ctx);
   b1->initialized = true;
   agx_batch_reads(b1, &res_priv0);
   agx_batch_writes(b1, &res_priv1, 0);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   CHECK(coalesced_calls == 1 && agx_batch_is_queued(b1));

   struct agx_batch *b2 = agx_get_batch(ctx);
   b2->initialized = true;
   agx_batch_reads(b2, &res_ro);
   agx_batch_reads(b2, &res_priv1);
   agx_batch_writes(b2, &res_rw, 0);
   agx_batch_queue_or_submit(ctx, b2, NULL, &r);
   CHECK(coalesced_calls == 2 && !ctx->pending.batches.size);
   CHECK(coalesced_log[1].renders == 2 && coalesced_log[1].in_sync_count == 0);
   CHECK(coalesced_log[1].render_vdm_barriers[1] == 1);
   CHECK(shared_ro_export_count == 2 && shared_ro_import_count == 2);
   CHECK(shared_ro_export_flags == DMA_BUF_SYNC_READ);
   CHECK(shared_ro_import_flags == DMA_BUF_SYNC_READ);
   CHECK(released && shared_export_count == 1 && shared_import_count == 1);
   CHECK(shared_export_flags == DMA_BUF_SYNC_RW);
   CHECK(shared_import_flags == DMA_BUF_SYNC_WRITE);
   agx_sync_all(ctx, "shared coalesce 2");

   /* 2b. Contrasting release-fence latency checks: a shared-BO write or read
    * (whether 1st in a group or after queued private passes) MUST close its
    * submission immediately so trailing private passes never join it and delay
    * the shared BO's dma-buf release fence. */
   for (unsigned variant = 0; variant < 4; ++variant) {
      const bool leading_priv = variant >= 2;
      const bool is_write = (variant & 1) == 0;
      coalesced_calls = 0;
      poll_calls = 0;
      shared_export_count = shared_import_count = 0;
      shared_ro_export_count = shared_ro_import_count = 0;
      last_exported_syncobj = 0;

      if (leading_priv) {
         for (unsigned p = 0; p < 2; ++p) {
            struct agx_batch *bp = agx_get_batch(ctx);
            bp->initialized = true;
            agx_batch_writes(bp, &res_priv0, 0);
            agx_batch_queue_or_submit(ctx, bp, NULL, &r);
         }
         CHECK(coalesced_calls == 0 && poll_calls == 0);
      }

      struct agx_batch *bs = agx_get_batch(ctx);
      bs->initialized = true;
      uint32_t shared_syncobj = bs->syncobj;
      if (is_write)
         agx_batch_writes(bs, &res_rw, 0);
      else
         agx_batch_reads(bs, &res_ro);
      agx_batch_queue_or_submit(ctx, bs, NULL, &r);

      /* Shared batch must have flushed immediately with its own syncobj. */
      CHECK(coalesced_calls == 1 && !ctx->pending.batches.size);
      CHECK(coalesced_log[0].renders == (leading_priv ? 3 : 1));
      CHECK(coalesced_log[0].in_sync_count == 0);
      CHECK(poll_calls == (leading_priv ? 1 : 0));
      CHECK(last_exported_syncobj == shared_syncobj);
      if (is_write)
         CHECK(shared_import_count == 1 && shared_ro_import_count == 0);
      else
         CHECK(shared_ro_import_count == 1 && shared_import_count == 0);

      /* 6 trailing private passes queue separately and submit in submit #2
       * without re-importing or delaying the shared BO's release fence. */
      for (unsigned p = 0; p < 6; ++p) {
         struct agx_batch *bt = agx_get_batch(ctx);
         bt->initialized = true;
         agx_batch_writes(bt, &res_priv1, 0);
         agx_batch_queue_or_submit(ctx, bt, NULL, &r);
      }
      CHECK(coalesced_calls == 1);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 2 && coalesced_log[1].renders == 6);
      CHECK(coalesced_log[1].in_sync_count == 0);
      CHECK(last_exported_syncobj == shared_syncobj);
      if (is_write)
         CHECK(shared_import_count == 1 && shared_ro_import_count == 0);
      else
         CHECK(shared_ro_import_count == 1 && shared_import_count == 0);
      agx_sync_all(ctx, "shared coalesce 2b");
   }

   /* 2c. Direct-path agx_batch_submit() with agx_collect_shared_bo_in_sync():
    * a cleanly signaled shared BO drops the redundant input syncobj on both
    * render and storage-only compute submits, while unsignaled (0) and errored
    * (-ECANCELED) fences stay as explicit binary input syncs. */
   {
      shared_sync_info_status = 1;
      coalesced_calls = 0;
      shared_export_count = shared_import_count = 0;
      released = false;
      struct agx_batch *bd = agx_get_batch(ctx);
      bd->initialized = true;
      agx_batch_writes(bd, &res_rw, 0);
      agx_batch_submit(ctx, bd, NULL, &r);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(coalesced_log[0].in_sync_count == 0);
      CHECK(released && shared_export_count == 1 && shared_import_count == 1);
      agx_sync_all(ctx, "shared direct render clean");

      coalesced_calls = 0;
      shared_export_count = shared_import_count = 0;
      released = false;
      bd = agx_get_compute_batch(ctx);
      bd->initialized = true;
      agx_batch_writes(bd, &res_rw, 0);
      agx_batch_submit(ctx, bd, &c, NULL);
      CHECK(coalesced_calls == 1 && coalesced_log[0].computes == 1);
      CHECK(coalesced_log[0].in_sync_count == 0);
      CHECK(released && shared_export_count == 1 && shared_import_count == 1);
      agx_sync_all(ctx, "shared direct compute clean");

      const int direct_keep_statuses[] = {0, -ECANCELED};
      for (unsigned s = 0; s < ARRAY_SIZE(direct_keep_statuses); ++s) {
         shared_sync_info_status = direct_keep_statuses[s];
         coalesced_calls = 0;
         bd = agx_get_batch(ctx);
         bd->initialized = true;
         agx_batch_writes(bd, &res_rw, 0);
         agx_batch_submit(ctx, bd, NULL, &r);
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
         CHECK(coalesced_log[0].in_binary_sync_count == 1);
         agx_sync_all(ctx, "shared direct keep");
      }
      shared_sync_info_status = 1;
   }

   /* 3. Multi-pass offscreen render+compute (6 passes) + ready clean shared
    * swapchain pass: coalesces all 7 into 1 ioctl and flushes immediately on
    * the shared pass while preserving exact intra-submission BARRIER_NONE and
    * STAGE_PREFIXES on the offscreen passes. */
   coalesced_calls = 0;
   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   b0 = agx_get_batch(ctx);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   b0 = agx_get_compute_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv1, 0);
   agx_batch_queue_or_submit(ctx, b0, &c, NULL);
   b0 = agx_get_compute_batch(ctx);
   agx_batch_reads(b0, &res_priv0);
   agx_batch_queue_or_submit(ctx, b0, &c, NULL);
   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_reads(b0, &res_priv1);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   b0 = agx_get_compute_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv1, 0);
   agx_batch_queue_or_submit(ctx, b0, &c, NULL);
   CHECK(coalesced_calls == 0);
   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_rw, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   CHECK(coalesced_calls == 1 && !ctx->pending.batches.size &&
         !coalesced_log[0].in_sync_count);
   CHECK(coalesced_log[0].renders == 4 && coalesced_log[0].computes == 3);
   if (agx3) {
      CHECK(coalesced_log[0].compute_vdm_barriers[0] == none &&
            coalesced_log[0].compute_cdm_barriers[0] == none);
      CHECK(coalesced_log[0].compute_vdm_barriers[1] == 1 &&
            coalesced_log[0].compute_cdm_barriers[1] == none);
      CHECK(coalesced_log[0].render_vdm_barriers[2] == 1 &&
            coalesced_log[0].render_cdm_barriers[2] == 2);
      CHECK(coalesced_log[0].compute_vdm_barriers[2] == 3 &&
            coalesced_log[0].compute_cdm_barriers[2] == 1);
      CHECK(coalesced_log[0].render_vdm_barriers[3] == none &&
            coalesced_log[0].render_cdm_barriers[3] == none);
   }
   if (stage_pfx) {
      CHECK(coalesced_log[0].render_flags[2] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
      CHECK(coalesced_log[0].ta_vdm[2] == none &&
            coalesced_log[0].ta_cdm[2] == none);
   }
   agx_sync_all(ctx, "shared coalesce 3");

   /* 4. Contrasting worst-case: unsignaled foreign producer fence (POLLIN==0)
    * must NOT delay an already-queued private batch. Once signaled, the next
    * private + shared pair coalesces into 1 ioctl. */
   bo_shared_ro.prime_fd = unsignaled_pipe[0];
   shared_ro_fd = unsignaled_pipe[0];
   shared_sync_info_status = 0;
   coalesced_calls = 0;
   shared_ro_export_flags = shared_ro_import_flags = 0;

   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   CHECK(coalesced_calls == 0);

   b1 = agx_get_batch(ctx);
   b1->initialized = true;
   agx_batch_reads(b1, &res_ro);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   /* Private b0 flushed first without in_sync; waiting b1 submitted alone. */
   CHECK(coalesced_calls == 2);
   CHECK(coalesced_log[0].renders == 1 && coalesced_log[0].in_sync_count == 0);
   CHECK(coalesced_log[1].renders == 1 &&
         coalesced_log[1].in_binary_sync_count == 1);
   CHECK(shared_ro_export_flags == DMA_BUF_SYNC_READ);
   CHECK(shared_ro_import_flags == DMA_BUF_SYNC_READ);
   agx_sync_all(ctx, "shared coalesce 4a");

   /* Signal the foreign producer fence -> POLLIN becomes ready -> coalesces. */
   CHECK(write(unsignaled_pipe[1], "s", 1) == 1);
   shared_sync_info_status = 1;
   coalesced_calls = 0;
   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   b1 = agx_get_batch(ctx);
   b1->initialized = true;
   agx_batch_reads(b1, &res_ro);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   CHECK(coalesced_calls == 1 && !ctx->pending.batches.size &&
         coalesced_log[0].renders == 2 && coalesced_log[0].in_sync_count == 0);
   agx_sync_all(ctx, "shared coalesce 4b");

   /* 5. Contrasting worst-case: foreign reader active (POLLIN==1, POLLOUT==0).
    * Shared READ coalesces with a queued private batch and flushes immediately,
    * while shared WRITE drains the private batch first so it does not stall on
    * foreign readers. */
   bo_shared_rw.prime_fd = ro_ready_rw_busy_pipe[0];
   shared_fd = ro_ready_rw_busy_pipe[0];
   shared_sync_info_status = 1;
   coalesced_calls = 0;

   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   b1 = agx_get_batch(ctx);
   b1->initialized = true;
   agx_batch_reads(b1, &res_rw);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   CHECK(coalesced_calls == 1 && !ctx->pending.batches.size &&
         coalesced_log[0].renders == 2);
   agx_sync_all(ctx, "shared coalesce 5a");

   shared_sync_info_status = 0;
   coalesced_calls = 0;
   shared_export_flags = shared_import_flags = 0;
   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   b1 = agx_get_batch(ctx);
   b1->initialized = true;
   agx_batch_writes(b1, &res_rw, 0);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   CHECK(coalesced_calls == 2);
   CHECK(coalesced_log[0].renders == 1 && coalesced_log[0].in_sync_count == 0);
   CHECK(coalesced_log[1].renders == 1 &&
         coalesced_log[1].in_binary_sync_count == 1);
   CHECK(shared_export_flags == DMA_BUF_SYNC_RW);
   CHECK(shared_import_flags == DMA_BUF_SYNC_WRITE);
   agx_sync_all(ctx, "shared coalesce 5b");

   /* Restore ready fds. */
   bo_shared_ro.prime_fd = ready_ro_fd;
   bo_shared_rw.prime_fd = ready_rw_fd;
   shared_ro_fd = ready_ro_fd;
   shared_fd = ready_rw_fd;

   /* 6. Contrasting worst-case: signaled-with-error fence (status == -ECANCELED)
    * and raced unsignaled fence (status == 0) must NEVER be dropped, and must
    * trigger conservative barriers without stage prefixes. */
   const int non_clean_statuses[] = {-ECANCELED, 0};
   for (unsigned s = 0; s < ARRAY_SIZE(non_clean_statuses); ++s) {
      shared_sync_info_status = non_clean_statuses[s];
      coalesced_calls = 0;
      b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res_priv0, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      b1 = agx_get_batch(ctx);
      b1->initialized = true;
      agx_batch_writes(b1, &res_rw, 0);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      CHECK(coalesced_calls == 1 && !ctx->pending.batches.size &&
            coalesced_log[0].renders == 2);
      CHECK(coalesced_log[0].in_binary_sync_count == 1);
      CHECK(coalesced_log[0].render_vdm_barriers[1] == 1);
      CHECK(!(coalesced_log[0].render_flags[1] &
              DRM_ASAHI_RENDER_STAGE_PREFIXES));
      agx_sync_all(ctx, "shared coalesce 6");
   }

   /* 7. WAR -> RAW -> WAW ordering across 3 private passes coalesced into a
    * final shared write, plus 4 consecutive standalone shared passes flushing
    * promptly with 0 poll() calls. */
   shared_sync_info_status = 1;
   coalesced_calls = 0;
   shared_export_count = shared_import_count = 0;
   shared_export_flags = shared_import_flags = 0;

   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_reads(b0, &res_priv0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   b1 = agx_get_batch(ctx);
   b1->initialized = true;
   agx_batch_writes(b1, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   b2 = agx_get_batch(ctx);
   b2->initialized = true;
   agx_batch_reads(b2, &res_priv0);
   agx_batch_writes(b2, &res_priv1, 0);
   agx_batch_queue_or_submit(ctx, b2, NULL, &r);
   CHECK(coalesced_calls == 0);
   struct agx_batch *b3 = agx_get_batch(ctx);
   b3->initialized = true;
   agx_batch_reads(b3, &res_priv1);
   agx_batch_writes(b3, &res_rw, 0);
   agx_batch_queue_or_submit(ctx, b3, NULL, &r);
   CHECK(coalesced_calls == 1 && !ctx->pending.batches.size &&
         coalesced_log[0].renders == 4);
   CHECK(coalesced_log[0].in_sync_count == 0);
   CHECK(coalesced_log[0].render_vdm_barriers[1] == 1);
   CHECK(coalesced_log[0].render_vdm_barriers[2] == 2);
   CHECK(coalesced_log[0].render_vdm_barriers[3] == 3);
   CHECK(shared_export_count == 1 && shared_import_count == 1);
   CHECK(shared_export_flags == DMA_BUF_SYNC_RW);
   CHECK(shared_import_flags == DMA_BUF_SYNC_WRITE);
   agx_sync_all(ctx, "shared coalesce 7");

   /* 8. Contrasting 0 -> 1 -> 0 oscillation, repeated standalone shared
    * passes, and pure-private zero-overhead check. */
   coalesced_calls = 0;
   shared_export_count = shared_import_count = 0;
   for (unsigned i = 0; i < 8; ++i) {
      b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res_priv0, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      CHECK(coalesced_calls == i && agx_batch_is_queued(b0));

      b1 = agx_get_batch(ctx);
      b1->initialized = true;
      agx_batch_writes(b1, &res_rw, 0);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      CHECK(coalesced_calls == i + 1 && !ctx->pending.batches.size);
      CHECK(coalesced_log[i].renders == 2 &&
            coalesced_log[i].in_sync_count == 0);
   }
   CHECK(shared_export_count == 8 && shared_import_count == 8);
   agx_sync_all(ctx, "shared coalesce 8a");

   /* Alternating private -> unsignaled shared: private batches never inherit
    * the foreign in_sync. */
   int osc_pipe[2];
   CHECK(pipe(osc_pipe) == 0);
   bo_shared_rw.prime_fd = osc_pipe[0];
   shared_fd = osc_pipe[0];
   shared_sync_info_status = 0;
   coalesced_calls = 0;
   for (unsigned i = 0; i < 4; ++i) {
      b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res_priv0, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);

      b1 = agx_get_batch(ctx);
      b1->initialized = true;
      agx_batch_writes(b1, &res_rw, 0);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   }
   CHECK(coalesced_calls == 8);
   for (unsigned i = 0; i < 4; ++i) {
      CHECK(coalesced_log[2 * i].renders == 1 &&
            coalesced_log[2 * i].in_sync_count == 0);
      CHECK(coalesced_log[2 * i + 1].renders == 1 &&
            coalesced_log[2 * i + 1].in_binary_sync_count == 1);
   }
   agx_sync_all(ctx, "shared coalesce 8b");
   close(osc_pipe[0]);
   close(osc_pipe[1]);

   /* Repeated standalone ready shared batches submit directly with 0 poll()
    * calls and 0 redundant input syncs. */
   bo_shared_rw.prime_fd = ready_rw_fd;
   shared_fd = ready_rw_fd;
   shared_sync_info_status = 1;
   poll_calls = 0;
   shared_export_count = shared_import_count = 0;
   for (unsigned i = 0; i < 16; ++i) {
      coalesced_calls = 0;
      b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res_rw, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1 &&
            coalesced_log[0].in_sync_count == 0);
   }
   CHECK(poll_calls == 0);
   CHECK(shared_export_count == 16 && shared_import_count == 16);
   agx_sync_all(ctx, "shared coalesce 8c");

   /* Pure-private streak touches zero shared sync paths and zero poll(). */
   coalesced_calls = 0;
   poll_calls = 0;
   shared_export_count = shared_import_count = 0;
   shared_ro_export_count = shared_ro_import_count = 0;
   for (unsigned i = 0; i < 48; ++i) {
      b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res_priv0, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   }
   agx_submit_pending(ctx);
   CHECK(coalesced_calls == 2 && coalesced_log[0].renders == 24 &&
         coalesced_log[1].renders == 24);
   CHECK(poll_calls == 0);
   CHECK(shared_export_count == 0 && shared_import_count == 0 &&
         shared_ro_export_count == 0 && shared_ro_import_count == 0);
   agx_sync_all(ctx, "shared coalesce 8d");

   /* 9. Batched poll() crossing the 16-fd stack chunk (20 shared BOs). */
   struct agx_bo extra_bos[20];
   struct agx_resource extra_res[20];
   memset(extra_bos, 0, sizeof(extra_bos));
   memset(extra_res, 0, sizeof(extra_res));
   shared_extra_fd_count = ARRAY_SIZE(extra_bos);
   for (unsigned i = 0; i < ARRAY_SIZE(extra_bos); ++i) {
      shared_extra_fds[i] = open("/dev/null", O_RDWR | O_CLOEXEC);
      CHECK(shared_extra_fds[i] >= 0);
      extra_bos[i] = (struct agx_bo){
         .handle = 500 + i, .refcnt = 1, .va = &va, .flags = AGX_BO_SHARED,
         .prime_fd = shared_extra_fds[i],
      };
      extra_res[i].base.b.screen = screen;
      extra_res[i].base.b.target = PIPE_BUFFER;
      extra_res[i].bo = &extra_bos[i];
   }

   /* 9a. All 20 shared BOs ready -> coalesces with prior private batch in
    * 2 chunked poll() calls (16 + 4), with 0 poll() calls for the private pass. */
   shared_sync_info_status = 1;
   coalesced_calls = 0;
   poll_calls = 0;
   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   CHECK(poll_calls == 0);
   b1 = agx_get_batch(ctx);
   b1->initialized = true;
   for (unsigned i = 0; i < ARRAY_SIZE(extra_res); ++i)
      agx_batch_reads(b1, &extra_res[i]);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   CHECK(coalesced_calls == 1 && !ctx->pending.batches.size &&
         coalesced_log[0].renders == 2 &&
         coalesced_log[0].in_sync_count == 0 && poll_calls == 2);
   agx_sync_all(ctx, "shared coalesce 9a");

   /* 9b. Unsignaled shared BO at index 18 (second poll chunk) -> rejects
    * coalescing and flushes prior private batch without stall. */
   int chunk2_pipe[2];
   CHECK(pipe(chunk2_pipe) == 0);
   int saved_extra_18 = shared_extra_fds[18];
   shared_extra_fds[18] = chunk2_pipe[0];
   extra_bos[18].prime_fd = chunk2_pipe[0];
   shared_sync_info_status = 0;
   coalesced_calls = 0;
   poll_calls = 0;
   b0 = agx_get_batch(ctx);
   b0->initialized = true;
   agx_batch_writes(b0, &res_priv0, 0);
   agx_batch_queue_or_submit(ctx, b0, NULL, &r);
   b1 = agx_get_batch(ctx);
   b1->initialized = true;
   for (unsigned i = 0; i < ARRAY_SIZE(extra_res); ++i)
      agx_batch_reads(b1, &extra_res[i]);
   agx_batch_queue_or_submit(ctx, b1, NULL, &r);
   CHECK(coalesced_calls == 2 && poll_calls == 2);
   CHECK(coalesced_log[0].renders == 1 && coalesced_log[0].in_sync_count == 0);
   CHECK(coalesced_log[1].renders == 1 &&
         coalesced_log[1].in_binary_sync_count >= 1);
   agx_sync_all(ctx, "shared coalesce 9b");

   shared_extra_fds[18] = saved_extra_18;
   extra_bos[18].prime_fd = saved_extra_18;
   close(chunk2_pipe[0]);
   close(chunk2_pipe[1]);
   for (unsigned i = 0; i < ARRAY_SIZE(extra_bos); ++i) {
      close(shared_extra_fds[i]);
      shared_extra_fds[i] = -1;
   }
   shared_extra_fd_count = 0;

   /* 9c. Invalid prime_fd (< 0) on a shared BO must flush prior private batch
    * instead of queueing (tested on an isolated context since direct submit
    * intentionally fails on invalid prime_fd). */
   {
      struct pipe_context *bad_pctx = screen->context_create(screen, NULL, 0);
      CHECK(bad_pctx);
      struct agx_context *bad_ctx = agx_context(bad_pctx);
      struct agx_bo bad_bo = {
         .handle = 599, .refcnt = 1, .va = &va, .flags = AGX_BO_SHARED,
         .prime_fd = -1,
      };
      struct agx_resource bad_res = {0};
      bad_res.base.b.screen = screen;
      bad_res.base.b.target = PIPE_BUFFER;
      bad_res.bo = &bad_bo;

      coalesced_calls = 0;
      struct agx_batch *pb0 = agx_get_batch(bad_ctx);
      pb0->initialized = true;
      agx_batch_writes(pb0, &res_priv0, 0);
      agx_batch_queue_or_submit(bad_ctx, pb0, NULL, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(pb0));

      struct agx_batch *pb1 = agx_get_batch(bad_ctx);
      pb1->initialized = true;
      agx_batch_reads(pb1, &bad_res);
      agx_batch_queue_or_submit(bad_ctx, pb1, NULL, &r);
      /* Prior private batch flushed cleanly; invalid shared batch failed
       * directly without entering ctx->pending.batches. */
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1 &&
            coalesced_log[0].in_sync_count == 0);
      CHECK(bad_ctx->any_faults && !bad_ctx->pending.batches.size);
      bad_pctx->destroy(bad_pctx);
   }

   /* 10. Virtio: guest poll() cannot observe host-side fences carried via
    * virt.extres, so shared BOs (both write and read) must never coalesce with
    * earlier private batches even when guest prime_fd polls ready. */
   {
      const bool saved_is_virtio = dev->is_virtio;
      dev->is_virtio = true;
      shared_sync_info_status = 1;

      /* 10a. Private -> shared write on virtio: flushed separately. */
      coalesced_calls = 0;
      poll_calls = 0;
      b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res_priv0, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b0));

      b1 = agx_get_batch(ctx);
      b1->initialized = true;
      agx_batch_writes(b1, &res_rw, 0);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      CHECK(coalesced_calls == 2 && poll_calls == 0);
      CHECK(coalesced_log[0].renders == 1 &&
            coalesced_log[0].virt_extres_count == 0);
      CHECK(coalesced_log[1].renders == 1 &&
            coalesced_log[1].virt_extres_count == 1);
      agx_sync_all(ctx, "shared coalesce 10a");

      /* 10b. Private -> shared read on virtio: also flushed separately. */
      coalesced_calls = 0;
      poll_calls = 0;
      b0 = agx_get_batch(ctx);
      b0->initialized = true;
      agx_batch_writes(b0, &res_priv0, 0);
      agx_batch_queue_or_submit(ctx, b0, NULL, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b0));

      b1 = agx_get_batch(ctx);
      b1->initialized = true;
      agx_batch_reads(b1, &res_ro);
      agx_batch_queue_or_submit(ctx, b1, NULL, &r);
      CHECK(coalesced_calls == 2 && poll_calls == 0);
      CHECK(coalesced_log[0].renders == 1 &&
            coalesced_log[0].virt_extres_count == 0);
      CHECK(coalesced_log[1].renders == 1 &&
            coalesced_log[1].virt_extres_count == 1);
      agx_sync_all(ctx, "shared coalesce 10b");

      dev->is_virtio = saved_is_virtio;
   }

   shared_sync_info_mock = false;
   shared_sync_info_status = 0;
   shared_fd = -1;
   shared_ro_fd = -1;
   close(ready_rw_fd);
   close(ready_ro_fd);
   close(unsignaled_pipe[0]);
   close(unsignaled_pipe[1]);
   close(ro_ready_rw_busy_pipe[0]);
   close(ro_ready_rw_busy_pipe[1]);
   dev->ops.submit = saved_submit;
   dev->params.features = saved_features;
   pctx->destroy(pctx);
}

static void
add_dummy_m5_dispatch(struct agx_device *dev, struct agx_batch *b)
{
   if (agx_chip_g17_m5(dev->chip) || agx_chip_is_agx3d(dev->chip)) {
      struct agx_cdm_dispatch dispatch = {
         .start = 0,
         .end = 4,
         .trace_mode = AGX_CDM_MODE_DIRECT,
      };
      util_dynarray_append(&b->cdm_dispatch, dispatch);
   }
}

static void
run_explicit_barrier_checks(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const uint64_t saved_features = dev->params.features;
   const uint32_t saved_max_cmds = dev->params.max_commands_per_submission;
   const uint32_t saved_max_att = dev->params.max_attachments;
   const bool saved_ordered_cdm = dev->ordered_partial_renders_compute;
   int (*saved_submit)(struct agx_device *, struct drm_asahi_submit *,
                       struct agx_submit_virt *) = dev->ops.submit;

   dev->ops.submit = inspect_coalesced_submit;
   dev->params.max_commands_per_submission = 64;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   current_ctx = ctx;
   p_atomic_set(&agx_screen(screen)->flush_wait_seqid, 0);

   struct pipe_resource tex_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *col0 = screen->resource_create(screen, &tex_templ);
   struct pipe_resource *col1 = screen->resource_create(screen, &tex_templ);
   struct pipe_resource big_templ = tex_templ;
   big_templ.width0 = 128;
   big_templ.height0 = 128;
   struct pipe_resource *col_big = screen->resource_create(screen, &big_templ);
   struct pipe_resource zs_templ = tex_templ;
   zs_templ.format = PIPE_FORMAT_Z32_FLOAT;
   zs_templ.bind = PIPE_BIND_DEPTH_STENCIL;
   struct pipe_resource *zs0 = screen->resource_create(screen, &zs_templ);
   struct pipe_resource *buf0 = pipe_buffer_create(
      screen, PIPE_BIND_SHADER_BUFFER | PIPE_BIND_VERTEX_BUFFER,
      PIPE_USAGE_DEFAULT, 4096);
   CHECK(col0 && col1 && col_big && zs0 && buf0);

   const uint16_t none = DRM_ASAHI_BARRIER_NONE;
   const bool m5 = agx_chip_g17_m5(dev->chip);
   const bool direct_only =
      agx_chip_m5_paths(dev->chip) && !agx_m5_render_resources(dev);
   const uint16_t exp_dep = direct_only ? 0 : 1;
   struct drm_asahi_cmd_render r = {0};
   struct drm_asahi_cmd_compute c = {0};

   /* 1. Feature-driven exact barriers & split stage prefixes across ALL GPUs
    * (including AGX2 g13g and G18G g18g when drm/aurora advertises them). */
   {
      dev->params.features =
         saved_features | DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
         DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
         DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
         DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS |
         DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS;
      dev->ordered_partial_renders_compute = true;

      hold_submitted = true;
      coalesced_calls = 0;
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col1), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(buf0), 0);
      add_dummy_m5_dispatch(dev, b);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);

      /* Fragment-only consumer of col0 (R0) and buf0 (C0): exact barriers
       * (R0=1, skipping disjoint R1=2) and split TA prefixes on ALL GPUs. */
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_reads_stage(b, agx_resource(col0), MESA_SHADER_FRAGMENT);
      agx_batch_reads_stage(b, agx_resource(buf0), MESA_SHADER_FRAGMENT);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      /* Vertex consumer of buf0 (C0) keeps ta_cdm while still splitting ta_vdm. */
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_reads_stage(b, agx_resource(col0), MESA_SHADER_FRAGMENT);
      agx_batch_reads_stage(b, agx_resource(buf0), MESA_SHADER_VERTEX);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      agx_submit_pending(ctx);
      if (direct_only) {
         /* Non-coalesced bringup chips (G18G) submit each batch directly. */
         CHECK(coalesced_calls == 5);
         CHECK(coalesced_log[1].renders == 1 &&
               coalesced_log[1].render_vdm_barriers[0] == none);
         CHECK(coalesced_log[2].computes == 1 &&
               coalesced_log[2].compute_vdm_barriers[0] == 0);
         CHECK(coalesced_log[3].renders == 1 &&
               coalesced_log[3].render_vdm_barriers[0] == 0 &&
               coalesced_log[3].render_cdm_barriers[0] == 0);
         CHECK(coalesced_log[3].render_flags[0] &
               DRM_ASAHI_RENDER_STAGE_PREFIXES);
         CHECK(coalesced_log[3].ta_vdm[0] == none &&
               coalesced_log[3].ta_cdm[0] == none);
         CHECK(coalesced_log[4].renders == 1);
         CHECK(coalesced_log[4].render_flags[0] &
               DRM_ASAHI_RENDER_STAGE_PREFIXES);
         CHECK(coalesced_log[4].ta_vdm[0] == none &&
               coalesced_log[4].ta_cdm[0] == 0);
      } else {
         CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 4 &&
               coalesced_log[0].computes == 1);
         CHECK(coalesced_log[0].render_vdm_barriers[1] == none &&
               coalesced_log[0].render_cdm_barriers[1] == none);
         CHECK(coalesced_log[0].compute_vdm_barriers[0] == none &&
               coalesced_log[0].compute_cdm_barriers[0] == none);
         CHECK(coalesced_log[0].render_vdm_barriers[2] == 1 &&
               coalesced_log[0].render_cdm_barriers[2] == 1);
         CHECK(coalesced_log[0].render_flags[2] &
               DRM_ASAHI_RENDER_STAGE_PREFIXES);
         CHECK(coalesced_log[0].ta_vdm[2] == none &&
               coalesced_log[0].ta_cdm[2] == none);
         CHECK(coalesced_log[0].render_flags[3] &
               DRM_ASAHI_RENDER_STAGE_PREFIXES);
         CHECK(coalesced_log[0].ta_vdm[3] == none &&
               coalesced_log[0].ta_cdm[3] == 1);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 1a");

      /* Legacy AGX2 / G18G without EXACT_PRIOR_BARRIERS or stage prefixes stays
       * conservative. */
      if (!agx_chip_native_agx3(dev->chip) && !agx_m5_render_resources(dev)) {
         dev->params.features =
            saved_features & ~(DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                               DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES |
                               DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                               DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                               DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS);
         hold_submitted = true;
         coalesced_calls = 0;
         b = agx_get_batch(ctx);
         b->initialized = true;
         agx_batch_writes(b, agx_resource(col0), 0);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         b = agx_get_batch(ctx);
         b->initialized = true;
         agx_batch_writes(b, agx_resource(col1), 0);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         agx_submit_pending(ctx);
         const struct coalesced_record *rrec =
            &coalesced_log[coalesced_calls - 1];
         const unsigned ridx = rrec->renders - 1;
         CHECK(rrec->render_vdm_barriers[ridx] == exp_dep);
         CHECK(!(rrec->render_flags[ridx] & DRM_ASAHI_RENDER_STAGE_PREFIXES));
         hold_submitted = false;
         agx_sync_all(ctx, "explicit barriers test 1b");
      }
   }

   /* 2. OOM partial-render attachment hazard guard (VDM + CDM, prims bound,
    * ORDERED_PARTIAL_RENDERS, ordered_partial_renders_compute, partial tiles). */
   {
      struct pipe_framebuffer_state fb0 = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = col0, .format = col0->format},
      };
      struct pipe_framebuffer_state fb1 = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = col1, .format = col1->format},
      };
      struct pipe_framebuffer_state fb_partial = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = col_big, .format = col_big->format},
      };

      const uint64_t base_feat =
         (saved_features & ~DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS) |
         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
         DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
         DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
         DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS;

      /* 2a. !ORDERED_PARTIAL_RENDERS + heavy render (> 256 prims) sharing col0
       * attachment with prior render -> suppress split_vdm. */
      dev->params.features = base_feat;
      dev->ordered_partial_renders_compute = false;
      hold_submitted = true;
      coalesced_calls = 0;
      pctx->set_framebuffer_state(pctx, &fb0);
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      b->known_prims = AGX_NO_OVERFLOW_PRIMITIVES + 1;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      {
         const struct coalesced_record *rrec =
            &coalesced_log[coalesced_calls - 1];
         const unsigned ridx = rrec->renders - 1;
         CHECK(rrec->render_vdm_barriers[ridx] == exp_dep);
         CHECK(rrec->ta_vdm[ridx] == exp_dep);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 2a");

      /* 2b. !ORDERED_PARTIAL_RENDERS + prims_unknown sharing col0 -> suppress. */
      hold_submitted = true;
      coalesced_calls = 0;
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      b->prims_unknown = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      {
         const struct coalesced_record *rrec =
            &coalesced_log[coalesced_calls - 1];
         const unsigned ridx = rrec->renders - 1;
         CHECK(rrec->ta_vdm[ridx] == exp_dep);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 2b");

      /* 2c. !ORDERED_PARTIAL_RENDERS + <= 256 prims (no overflow) -> allow
       * split_vdm on non-M5 chips. */
      if (!m5) {
         hold_submitted = true;
         coalesced_calls = 0;
         b = agx_get_batch(ctx);
         b->initialized = true;
         agx_batch_writes(b, agx_resource(col0), 0);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);

         b = agx_get_batch(ctx);
         b->initialized = true;
         b->known_prims = AGX_NO_OVERFLOW_PRIMITIVES;
         agx_batch_writes(b, agx_resource(col0), 0);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         agx_submit_pending(ctx);
         {
            const struct coalesced_record *rrec =
               &coalesced_log[coalesced_calls - 1];
            const unsigned ridx = rrec->renders - 1;
            CHECK(rrec->render_flags[ridx] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
            CHECK(rrec->ta_vdm[ridx] == none);
         }
         hold_submitted = false;
         agx_sync_all(ctx, "explicit barriers test 2c");

         /* 2d. !ORDERED_PARTIAL_RENDERS + heavy render (> 256 prims) on
          * disjoint FBO col1 sampling col0 in fragment -> allow split_vdm. */
         hold_submitted = true;
         coalesced_calls = 0;
         pctx->set_framebuffer_state(pctx, &fb0);
         b = agx_get_batch(ctx);
         b->initialized = true;
         agx_batch_writes(b, agx_resource(col0), 0);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);

         pctx->set_framebuffer_state(pctx, &fb1);
         b = agx_get_batch(ctx);
         b->initialized = true;
         b->known_prims = AGX_NO_OVERFLOW_PRIMITIVES + 1;
         agx_batch_reads_stage(b, agx_resource(col0), MESA_SHADER_FRAGMENT);
         agx_batch_writes(b, agx_resource(col1), 0);
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         agx_submit_pending(ctx);
         {
            const struct coalesced_record *rrec =
               &coalesced_log[coalesced_calls - 1];
            const unsigned ridx = rrec->renders - 1;
            CHECK(rrec->render_flags[ridx] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
            CHECK(rrec->ta_vdm[ridx] == none);
         }
         hold_submitted = false;
         agx_sync_all(ctx, "explicit barriers test 2d");
      }

      /* 2e. !ORDERED_PARTIAL_RENDERS + heavy render sharing col0 with prior
       * fast-clear compute -> suppress split_cdm; <= 256 prims -> allow. */
      pctx->set_framebuffer_state(pctx, &fb0);
      coalesced_calls = 0;
      hold_submitted = true;
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      add_dummy_m5_dispatch(dev, b);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);

      b = agx_get_batch(ctx);
      b->initialized = true;
      b->known_prims = AGX_NO_OVERFLOW_PRIMITIVES + 1;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      {
         const struct coalesced_record *rrec =
            &coalesced_log[coalesced_calls - 1];
         CHECK(rrec->renders == 1);
         CHECK(rrec->ta_cdm[0] == exp_dep);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 2e-heavy");

      coalesced_calls = 0;
      hold_submitted = true;
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      add_dummy_m5_dispatch(dev, b);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);

      b = agx_get_batch(ctx);
      b->initialized = true;
      b->known_prims = AGX_NO_OVERFLOW_PRIMITIVES;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      {
         const struct coalesced_record *rrec =
            &coalesced_log[coalesced_calls - 1];
         CHECK(rrec->renders == 1);
         CHECK(rrec->render_flags[0] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
         CHECK(rrec->ta_cdm[0] == none);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 2e-small");

      /* 2f. ORDERED_PARTIAL_RENDERS set, ordered_partial_renders_compute=false:
       * heavy render sharing col0 with R0 and C0 splits VDM (even on M5!) but
       * keeps CDM ordered in TA. */
      dev->params.features = base_feat | DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS;
      dev->ordered_partial_renders_compute = false;
      coalesced_calls = 0;
      hold_submitted = true;
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      add_dummy_m5_dispatch(dev, b);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);

      b = agx_get_batch(ctx);
      b->initialized = true;
      b->known_prims = AGX_NO_OVERFLOW_PRIMITIVES + 1;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      {
         const struct coalesced_record *rrec =
            &coalesced_log[coalesced_calls - 1];
         const unsigned ridx = rrec->renders - 1;
         CHECK(rrec->render_flags[ridx] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
         CHECK(rrec->ta_vdm[ridx] == none);
         CHECK(rrec->ta_cdm[ridx] == exp_dep);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 2f");

      /* 2g. ORDERED_PARTIAL_RENDERS + ordered_partial_renders_compute=true:
       * heavy render splits BOTH VDM and CDM. */
      dev->ordered_partial_renders_compute = true;
      coalesced_calls = 0;
      hold_submitted = true;
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      add_dummy_m5_dispatch(dev, b);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);

      b = agx_get_batch(ctx);
      b->initialized = true;
      b->known_prims = AGX_NO_OVERFLOW_PRIMITIVES + 1;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      {
         const struct coalesced_record *rrec =
            &coalesced_log[coalesced_calls - 1];
         const unsigned ridx = rrec->renders - 1;
         CHECK(rrec->render_flags[ridx] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
         CHECK(rrec->ta_vdm[ridx] == none && rrec->ta_cdm[ridx] == none);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 2g");

      /* 2h. Partial attachment extent (128x128 in 64x64 fb): suppresses both
       * VDM and CDM TA splits on shared attachment even with
       * ORDERED_PARTIAL_RENDERS + small prim count. */
      pctx->set_framebuffer_state(pctx, &fb_partial);
      coalesced_calls = 0;
      hold_submitted = true;
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col_big), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col_big), 0);
      add_dummy_m5_dispatch(dev, b);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);

      b = agx_get_batch(ctx);
      b->initialized = true;
      b->known_prims = 1;
      agx_batch_writes(b, agx_resource(col_big), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      {
         const struct coalesced_record *rrec =
            &coalesced_log[coalesced_calls - 1];
         const unsigned ridx = rrec->renders - 1;
         CHECK(rrec->ta_vdm[ridx] == exp_dep);
         CHECK(rrec->ta_cdm[ridx] == exp_dep);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 2h");

      struct pipe_framebuffer_state fb_none = {0};
      pctx->set_framebuffer_state(pctx, &fb_none);
   }

   /* 3. M5 TA || 3D unlock with ORDERED_PARTIAL_RENDERS & exact vdm_barrier
    * preservation without clobbering. */
   if (m5) {
      /* 3a. With ORDERED_PARTIAL_RENDERS: R2 depending only on R0 (skipping
       * disjoint R1) gets exact vdm_barrier==1 and TA||3D (ta_vdm==NONE);
       * vertex TPS R3 still forces full render prefix vdm_barrier==3. */
      dev->params.features =
         saved_features | DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
         DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
         DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
         DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS |
         DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS;
      coalesced_calls = 0;
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col1), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_reads_stage(b, agx_resource(col0), MESA_SHADER_FRAGMENT);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      b->vs_preamble_scratch = 16;
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 4);
      CHECK(coalesced_log[0].render_vdm_barriers[2] == 1);
      CHECK(coalesced_log[0].render_flags[2] & DRM_ASAHI_RENDER_STAGE_PREFIXES);
      CHECK(coalesced_log[0].ta_vdm[2] == none);
      CHECK(coalesced_log[0].render_vdm_barriers[3] == 3 &&
            coalesced_log[0].ta_vdm[3] == 3);
      agx_sync_all(ctx, "explicit barriers test 3a");

      /* 3b. Without ORDERED_PARTIAL_RENDERS: R2 suppresses TA split
       * (ta_vdm==1) WITHOUT clobbering exact vdm_barrier (stays 1, not 2!). */
      dev->params.features &= ~DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS;
      coalesced_calls = 0;
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col1), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_reads_stage(b, agx_resource(col0), MESA_SHADER_FRAGMENT);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 3);
      CHECK(coalesced_log[0].render_vdm_barriers[2] == 1 &&
            coalesced_log[0].ta_vdm[2] == 1);
      agx_sync_all(ctx, "explicit barriers test 3b");
   }

   /* 4. DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS & cross-chip SHADER_WRITES. */
   {
      struct pipe_framebuffer_state fb_whole = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = col0, .format = col0->format},
         .zsbuf = {.texture = zs0, .format = zs0->format},
      };
      struct pipe_framebuffer_state fb_mismatch = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
         .cbufs[0] = {.texture = col_big, .format = col_big->format},
      };
      struct pipe_framebuffer_state fb_empty = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = 0,
      };

      dev->params.features = saved_features |
                             DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS |
                             DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES;
      dev->params.max_attachments = 16;

      /* 4a. Clean matching attachments -> WHOLE_ATTACHMENTS set, SHADER_WRITES clear. */
      pctx->set_framebuffer_state(pctx, &fb_whole);
      coalesced_calls = 0;
      r = (struct drm_asahi_cmd_render){0};
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);
      CHECK(coalesced_log[0].render_flags[0] &
            DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS);
      CHECK(!(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_SHADER_WRITES));
      agx_sync_all(ctx, "explicit barriers test 4a");

      /* 4b. Mismatched attachment extent -> WHOLE_ATTACHMENTS clear. */
      pctx->set_framebuffer_state(pctx, &fb_mismatch);
      coalesced_calls = 0;
      r = (struct drm_asahi_cmd_render){0};
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 &&
            !(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));
      agx_sync_all(ctx, "explicit barriers test 4b");

      /* 4c. Attachmentless render -> WHOLE_ATTACHMENTS clear. */
      pctx->set_framebuffer_state(pctx, &fb_empty);
      coalesced_calls = 0;
      r = (struct drm_asahi_cmd_render){0};
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 &&
            !(coalesced_log[0].render_flags[0] &
              DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));
      agx_sync_all(ctx, "explicit barriers test 4c");

      /* 4d & 4e. Truncated (max_attachments < count) & max_attachments == 0
       * -> WHOLE_ATTACHMENTS clear. */
      pctx->set_framebuffer_state(pctx, &fb_whole);
      const uint32_t limits[] = {1, 0};
      for (unsigned li = 0; li < ARRAY_SIZE(limits); ++li) {
         dev->params.max_attachments = limits[li];
         coalesced_calls = 0;
         r = (struct drm_asahi_cmd_render){0};
         b = agx_get_batch(ctx);
         b->initialized = true;
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         agx_submit_pending(ctx);
         CHECK(coalesced_calls == 1 &&
               !(coalesced_log[0].render_flags[0] &
                 DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS));
         agx_sync_all(ctx, "explicit barriers test 4de");
      }
      dev->params.max_attachments = 16;

      /* 4f. Cross-chip fail-closed SHADER_WRITES (m5_shader_writes,
       * incoherent_writes, barrier_untracked) orthogonal to WHOLE_ATTACHMENTS. */
      for (unsigned kind = 0; kind < 3; ++kind) {
         coalesced_calls = 0;
         r = (struct drm_asahi_cmd_render){0};
         b = agx_get_batch(ctx);
         b->initialized = true;
         if (kind == 0)
            b->m5_shader_writes = true;
         else if (kind == 1)
            b->incoherent_writes = true;
         else
            b->barrier_untracked = true;
         agx_batch_queue_or_submit(ctx, b, NULL, &r);
         agx_submit_pending(ctx);
         CHECK(coalesced_calls == 1);
         CHECK(coalesced_log[0].render_flags[0] &
               DRM_ASAHI_RENDER_SHADER_WRITES);
         CHECK(coalesced_log[0].render_flags[0] &
               DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS);
         agx_sync_all(ctx, "explicit barriers test 4f");
      }

      /* 4g. Feature bits cleared -> neither flag emitted. */
      dev->params.features = saved_features &
                             ~(DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS |
                               DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES);
      coalesced_calls = 0;
      r = (struct drm_asahi_cmd_render){0};
      b = agx_get_batch(ctx);
      b->initialized = true;
      b->m5_shader_writes = true;
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 &&
            !(coalesced_log[0].render_flags[0] &
              (DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS |
               DRM_ASAHI_RENDER_SHADER_WRITES)));
      agx_sync_all(ctx, "explicit barriers test 4g");

      struct pipe_framebuffer_state fb_none = {0};
      pctx->set_framebuffer_state(pctx, &fb_none);
      r = (struct drm_asahi_cmd_render){0};
   }

   /* 5. DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS via real agx_flush_batch(). */
   {
      dev->params.features =
         saved_features | DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

      /* 5a. Clean compute batch sets COMPUTE_NO_QUERY_ACCESS. */
      coalesced_calls = 0;
      struct agx_batch *b = agx_get_compute_batch(ctx);
      b->initialized = true;
      add_dummy_m5_dispatch(dev, b);
      agx_flush_batch(ctx, b);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 && coalesced_log[0].computes == 1);
      CHECK(coalesced_log[0].compute_flags[0] &
            DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS);
      agx_sync_all(ctx, "explicit barriers test 5a");

      /* 5b. Fail-closed on query_access, barrier_untracked, and
       * uses_timestamp_queries (has_cdm_end_ts). */
      struct agx_bo *saved_ts = ctx->timestamps;
      struct agx_bo fake_ts = {.handle = 999, .refcnt = 1};
      for (unsigned kind = 0; kind < 3; ++kind) {
         coalesced_calls = 0;
         b = agx_get_compute_batch(ctx);
         b->initialized = true;
         add_dummy_m5_dispatch(dev, b);
         if (kind == 0) {
            b->query_access = true;
         } else if (kind == 1) {
            b->barrier_untracked = true;
         } else {
            ctx->timestamps = &fake_ts;
            p_atomic_set(&ctx->uses_timestamp_queries, 1);
         }
         agx_flush_batch(ctx, b);
         agx_submit_pending(ctx);
         p_atomic_set(&ctx->uses_timestamp_queries, 0);
         ctx->timestamps = saved_ts;
         CHECK(coalesced_calls == 1 && coalesced_log[0].computes == 1);
         CHECK(!(coalesced_log[0].compute_flags[0] &
                 DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS));
         agx_sync_all(ctx, "explicit barriers test 5b");
      }

      /* 5c. Feature absent -> clear. */
      dev->params.features =
         saved_features & ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      coalesced_calls = 0;
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      add_dummy_m5_dispatch(dev, b);
      agx_flush_batch(ctx, b);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 && coalesced_log[0].computes == 1);
      CHECK(!(coalesced_log[0].compute_flags[0] &
              DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS));
      agx_sync_all(ctx, "explicit barriers test 5c");
   }

   /* 6. M5 multi-dispatch & direct-submit compute barriers. */
   if (agx_m5_render_resources(dev)) {
      dev->params.features =
         saved_features | DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;

      /* 6a. Coalesced 2-dispatch M5 compute reading R0 (with disjoint R1):
       * dispatch 0 waits on R0 (vdm=1, cdm=NONE); dispatch 1 chains on
       * dispatch 0 (cdm=1) with vdm=NONE (not 0!). */
      coalesced_calls = 0;
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col1), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_reads(b, agx_resource(col0));
      struct agx_cdm_dispatch d0 = {.start = 0, .end = 4};
      struct agx_cdm_dispatch d1 = {.start = 4, .end = 8};
      util_dynarray_append(&b->cdm_dispatch, d0);
      util_dynarray_append(&b->cdm_dispatch, d1);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);
      agx_submit_pending(ctx);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 2 &&
            coalesced_log[0].computes == 2);
      CHECK(coalesced_log[0].compute_vdm_barriers[0] == 1 &&
            coalesced_log[0].compute_cdm_barriers[0] == none);
      CHECK(coalesced_log[0].compute_vdm_barriers[1] == none &&
            coalesced_log[0].compute_cdm_barriers[1] == 1);
      agx_sync_all(ctx, "explicit barriers test 6a");

      /* 6b. Direct agx_batch_submit() honors computed vdm/cdm barriers instead
       * of hardcoding 0, 0 on non-anchored contexts. */
      hold_submitted = true;
      coalesced_calls = 0;
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      ctx->batch = NULL;
      agx_batch_submit(ctx, b, NULL, &r);

      /* Disjoint 2-dispatch M5 compute -> NONE, NONE on d0; NONE, 1 on d1. */
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(buf0), 0);
      util_dynarray_append(&b->cdm_dispatch, d0);
      util_dynarray_append(&b->cdm_dispatch, d1);
      ctx->batch = NULL;
      agx_batch_submit(ctx, b, &c, NULL);

      /* Conflicting 2-dispatch M5 compute reading col0 -> 0, NONE on d0;
       * NONE, 1 on d1. */
      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_reads(b, agx_resource(col0));
      util_dynarray_append(&b->cdm_dispatch, d0);
      util_dynarray_append(&b->cdm_dispatch, d1);
      ctx->batch = NULL;
      agx_batch_submit(ctx, b, &c, NULL);

      CHECK(coalesced_calls == 3);
      CHECK(coalesced_log[1].computes == 2);
      CHECK(coalesced_log[1].compute_vdm_barriers[0] == none &&
            coalesced_log[1].compute_cdm_barriers[0] == none);
      CHECK(coalesced_log[1].compute_vdm_barriers[1] == none &&
            coalesced_log[1].compute_cdm_barriers[1] == 1);
      CHECK(coalesced_log[2].computes == 2);
      CHECK(coalesced_log[2].compute_vdm_barriers[0] == 0 &&
            coalesced_log[2].compute_cdm_barriers[0] == none);
      CHECK(coalesced_log[2].compute_vdm_barriers[1] == none &&
            coalesced_log[2].compute_cdm_barriers[1] == 1);
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 6b");
   }

   /* 7. agx_flush_resource() preserves inter-frame overlap for disjoint
    * next-frame passes while keeping per-BO ordering for the flushed resource. */
   {
      dev->params.features =
         saved_features | DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      hold_submitted = true;
      coalesced_calls = 0;

      /* Use buf0 (takes the non-shareable flush_resource path without
       * transitioning to AGX_BO_SHARED so no dma-buf prime_fd ioctl runs).
       * Queue b in pending first so flush_resource() submits it cleanly via
       * agx_submit_pending() without invoking full render shader compilation. */
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(buf0), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      CHECK(coalesced_calls == (direct_only ? 1 : 0));
      pctx->flush_resource(pctx, buf0);
      CHECK(coalesced_calls == 1 && coalesced_log[0].renders == 1);

      /* Disjoint next-frame render & compute overlap Frame N without stalling. */
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col1), 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);

      b = agx_get_compute_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, agx_resource(col0), 0);
      add_dummy_m5_dispatch(dev, b);
      agx_batch_queue_or_submit(ctx, b, &c, NULL);

      /* Dependent pass reading the flushed buf0 STILL orders behind Frame N. */
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_reads(b, agx_resource(buf0));
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      agx_submit_pending(ctx);

      if (direct_only) {
         CHECK(coalesced_calls == 4);
         CHECK(coalesced_log[1].render_vdm_barriers[0] == none);
         CHECK(coalesced_log[2].compute_vdm_barriers[0] == 0);
         CHECK(coalesced_log[3].render_vdm_barriers[0] == 0);
      } else {
         CHECK(coalesced_calls == 2 && coalesced_log[1].renders == 2 &&
               coalesced_log[1].computes == 1);
         CHECK(coalesced_log[1].render_vdm_barriers[0] == none &&
               coalesced_log[1].render_cdm_barriers[0] == none);
         CHECK(coalesced_log[1].compute_vdm_barriers[0] == none &&
               coalesced_log[1].compute_cdm_barriers[0] == none);
         CHECK(coalesced_log[1].render_vdm_barriers[1] == 0);
      }
      hold_submitted = false;
      agx_sync_all(ctx, "explicit barriers test 7");
   }

   pipe_resource_reference(&col0, NULL);
   pipe_resource_reference(&col1, NULL);
   pipe_resource_reference(&col_big, NULL);
   pipe_resource_reference(&zs0, NULL);
   pipe_resource_reference(&buf0, NULL);
   dev->ops.submit = saved_submit;
   dev->params.features = saved_features;
   dev->params.max_commands_per_submission = saved_max_cmds;
   dev->params.max_attachments = saved_max_att;
   dev->ordered_partial_renders_compute = saved_ordered_cdm;
   pctx->destroy(pctx);
}

int
main(int argc, char **argv)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct agx_device *dev = agx_device(screen);
   if (argc == 2 && !strcmp(argv[1], "stage-prefixes")) {
      run_stage_prefix_checks(screen);
      goto done;
   }
   if (argc == 2 && !strcmp(argv[1], "server-wait")) {
      run_server_wait_checks(screen);
      goto done;
   }
   if (argc == 3 && !strcmp(argv[1], "memory-barrier")) {
      run_memory_barrier_checks(screen, !strcmp(argv[2], "read"));
      goto done;
   }
   dev->debug |= AGX_DBG_PERF;
   dev->ops.submit = inspect_submit;
   if (argc == 2 && !strcmp(argv[1], "single-compute-acquire")) {
      run_single_compute_acquire(screen);
      goto done;
   }
   if (argc == 2 && !strcmp(argv[1], "g18-compute-resources")) {
      run_g18_compute_resources(screen);
      goto done;
   }
   if (argc == 2 && !strcmp(argv[1], "g18-indirect-sync")) {
      run_g18_indirect_sync(screen);
      goto done;
   }
   if (argc == 2 && !strcmp(argv[1], "zls-depth-only")) {
      run_zls_depth_only_checks(screen);
      goto done;
   }
   if (argc == 2 && !strcmp(argv[1], "explicit-barriers")) {
      run_explicit_barrier_checks(screen);
      goto done;
   }

   /* Each scenario gets a fresh context, including after injected failure. */
   for (unsigned scenario = 0; scenario < 7; scenario++) {
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      run_batch(pctx, scenario != 0, scenario != 1,
                scenario == 3, scenario == 4,
                scenario == 5 ? 129 : scenario == 6 ? 0 : 2);
      if (scenario == 2)
         run_batch(pctx, true, true, false, false, 2);
      pctx->destroy(pctx);
   }
   const uint64_t saved_features = dev->params.features;
   const uint64_t single_queue =
      saved_features & ~(DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                         DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL |
                         DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                         DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS);

   /* Stage prefixes take precedence over fragment barriers even when
    * fragment deferral is off. Exercise the base command and fragment
    * fallback separately from the formats in run_stage_prefix_checks().
    */
   const uint64_t stage_features = DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES |
                                   DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                                   DRM_ASAHI_FEATURE_COMPUTE_STAGE_BARRIERS;
   dev->params.features = single_queue & ~stage_features;
   test_disjoint_cdm_barriers(screen);
   run_coalesced_tests(screen);
   dev->params.features = single_queue;
   run_clear_absorption_checks(screen);
   dev->params.features = saved_features & ~stage_features;
   run_fragment_barrier_checks(screen);
   dev->params.features = saved_features;
   run_refusal_checks(screen);
   run_sibling_checks(screen);
   if (agx_chip_native_agx3(dev->chip)) {
      run_unanchored_checks(screen);
      run_post_barrier_single_draw_check(screen);
      run_stage_prefix_checks(screen);
   }
   run_zls_depth_only_checks(screen);
   {
      /* Compositor-style frame reading a client shared dmabuf while writing a
       * scanout shared dmabuf: read-only shared BO must use DMA_BUF_SYNC_READ
       * for both export and release import, written BO must keep RW/WRITE, and
       * input syncobjs must recycle back to the screen pool. */
      struct agx_screen *agx_scr = agx_screen(screen);
      int (*saved_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *) = dev->ops.submit;
      dev->ops.submit = inspect_coalesced_submit;
      p_atomic_set(&agx_scr->flush_wait_seqid, 0);

      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      CHECK(pctx);
      struct agx_context *ctx = agx_context(pctx);
      current_ctx = ctx;

      shared_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
      shared_ro_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
      CHECK(shared_fd >= 0 && shared_ro_fd >= 0);

      struct agx_va va = {.addr = 0x10000};
      struct agx_bo bo_ro = {
         .handle = 301, .refcnt = 1, .va = &va, .flags = AGX_BO_SHARED,
         .prime_fd = shared_ro_fd,
      };
      struct agx_bo bo_rw = {
         .handle = 302, .refcnt = 1, .va = &va, .flags = AGX_BO_SHARED,
         .prime_fd = shared_fd,
      };
      struct agx_resource res_ro = {0}, res_rw = {0};
      res_ro.base.b.screen = screen;
      res_ro.base.b.target = PIPE_BUFFER;
      res_ro.bo = &bo_ro;
      res_rw.base.b.screen = screen;
      res_rw.base.b.target = PIPE_BUFFER;
      res_rw.bo = &bo_rw;

      struct drm_asahi_cmd_render r = {0};
      /* 1. Direct agx_batch_submit() path. */
      coalesced_calls = 0;
      shared_export_flags = shared_import_flags = 0;
      shared_ro_export_flags = shared_ro_import_flags = 0;
      released = false;
      struct agx_batch *b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_reads(b, &res_ro);
      agx_batch_writes(b, &res_rw, 0);

      /* Mock /dev/null fds do not implement SYNC_IOC_MERGE, exercising the
       * graceful per-BO fallback path with 2 pooled input syncobjs. */
      agx_batch_submit(ctx, b, NULL, &r);
      CHECK(coalesced_calls == 1 && coalesced_log[0].in_binary_sync_count == 2);
      CHECK(released);
      CHECK(shared_ro_export_flags == DMA_BUF_SYNC_READ);
      CHECK(shared_ro_import_flags == DMA_BUF_SYNC_READ);
      CHECK(shared_export_flags == DMA_BUF_SYNC_RW);
      CHECK(shared_import_flags == DMA_BUF_SYNC_WRITE);
      CHECK(agx_scr->submit_syncobjs.ready + agx_scr->submit_syncobjs.returned >= 2);

      /* 2. Pending agx_submit_pending() coalesced path: queue a private batch
       * first so the subsequent shared batch coalesces into ctx->pending and
       * immediately submits the 2-batch group via agx_submit_pending(). */
      struct agx_bo bo_priv = {.handle = 303, .refcnt = 1, .va = &va};
      struct agx_resource res_priv = {0};
      res_priv.base.b.screen = screen;
      res_priv.base.b.target = PIPE_BUFFER;
      res_priv.bo = &bo_priv;

      coalesced_calls = 0;
      shared_export_flags = shared_import_flags = 0;
      shared_ro_export_flags = shared_ro_import_flags = 0;
      released = false;
      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_writes(b, &res_priv, 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      CHECK(coalesced_calls == 0 && agx_batch_is_queued(b));

      b = agx_get_batch(ctx);
      b->initialized = true;
      agx_batch_reads(b, &res_ro);
      agx_batch_writes(b, &res_rw, 0);
      agx_batch_queue_or_submit(ctx, b, NULL, &r);
      CHECK(coalesced_calls == 1 && !ctx->pending.batches.size &&
            coalesced_log[0].renders == 2 &&
            coalesced_log[0].in_binary_sync_count == 2);
      CHECK(released);
      CHECK(shared_ro_export_flags == DMA_BUF_SYNC_READ);
      CHECK(shared_ro_import_flags == DMA_BUF_SYNC_READ);
      CHECK(shared_export_flags == DMA_BUF_SYNC_RW);
      CHECK(shared_import_flags == DMA_BUF_SYNC_WRITE);

      /* 3. Conservative fallback when bindless heap is present: even read-only
       * shared BOs must be treated as RW/WRITE. */
      coalesced_calls = 0;
      shared_ro_export_flags = shared_ro_import_flags = 0;
      b = agx_get_batch(ctx);
      b->initialized = true;
      b->heap = va.addr;
      agx_batch_reads(b, &res_ro);
      agx_batch_submit(ctx, b, NULL, &r);
      CHECK(coalesced_calls == 1 && coalesced_log[0].in_binary_sync_count == 1);
      CHECK(shared_ro_export_flags == DMA_BUF_SYNC_RW);
      CHECK(shared_ro_import_flags == DMA_BUF_SYNC_WRITE);

      /* 4. CPU map and texture_subdata on a shared dmabuf: PIPE_MAP_READ uses
       * DMA_BUF_SYNC_READ, while PIPE_MAP_WRITE and texture_subdata must use
       * DMA_BUF_SYNC_RW so CPU writes wait for in-flight foreign readers. */
      struct pipe_resource lin_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 16,
         .height0 = 16,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .bind = PIPE_BIND_LINEAR | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *lin_res =
         screen->resource_create(screen, &lin_templ);
      CHECK(lin_res != NULL);
      struct agx_resource *lin_agx = agx_resource(lin_res);
      CHECK(lin_agx->modifier == DRM_FORMAT_MOD_LINEAR);
      lin_agx->bo->flags |= AGX_BO_SHARED;
      lin_agx->bo->prime_fd = shared_fd;

      struct pipe_box box16 = {.width = 16, .height = 16, .depth = 1};
      struct pipe_transfer *xfer = NULL;

      shared_sync_count = 0;
      shared_sync_start_flags = shared_sync_end_flags = 0;
      void *map = pctx->texture_map(pctx, lin_res, 0, PIPE_MAP_READ, &box16,
                                    &xfer);
      CHECK(map != NULL && xfer != NULL);
      pctx->texture_unmap(pctx, xfer);
      CHECK(shared_sync_count == 2);
      CHECK(shared_sync_start_flags ==
            (DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ));
      CHECK(shared_sync_end_flags == (DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ));

      shared_sync_count = 0;
      shared_sync_start_flags = shared_sync_end_flags = 0;
      map = pctx->texture_map(pctx, lin_res, 0, PIPE_MAP_WRITE, &box16, &xfer);
      CHECK(map != NULL && xfer != NULL);
      pctx->texture_unmap(pctx, xfer);
      CHECK(shared_sync_count == 2);
      CHECK(shared_sync_start_flags == (DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW));
      CHECK(shared_sync_end_flags == (DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW));

      shared_sync_count = 0;
      shared_sync_start_flags = shared_sync_end_flags = 0;
      map = pctx->texture_map(pctx, lin_res, 0, PIPE_MAP_READ | PIPE_MAP_WRITE,
                              &box16, &xfer);
      CHECK(map != NULL && xfer != NULL);
      pctx->texture_unmap(pctx, xfer);
      CHECK(shared_sync_count == 2);
      CHECK(shared_sync_start_flags == (DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW));
      CHECK(shared_sync_end_flags == (DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW));

      shared_sync_count = 0;
      shared_sync_start_flags = shared_sync_end_flags = 0;
      map = pctx->texture_map(pctx, lin_res, 0,
                              PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED, &box16,
                              &xfer);
      CHECK(map != NULL && xfer != NULL);
      pctx->texture_unmap(pctx, xfer);
      CHECK(shared_sync_count == 0);

      lin_agx->bo->prime_fd = -1;
      pipe_resource_reference(&lin_res, NULL);

      /* Twiddled uncompressed texture_subdata() path also calls
       * agx_prepare_for_map(..., PIPE_MAP_WRITE | ...). */
      struct pipe_resource twid_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 16,
         .height0 = 16,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE,
      };
      struct pipe_resource *twid_res =
         screen->resource_create(screen, &twid_templ);
      CHECK(twid_res != NULL);
      struct agx_resource *twid_agx = agx_resource(twid_res);
      CHECK(ail_is_level_twiddled_uncompressed(&twid_agx->layout, 0));
      twid_agx->bo->flags |= AGX_BO_SHARED;
      twid_agx->bo->prime_fd = shared_fd;

      uint32_t pixels[16 * 16] = {0};
      shared_sync_count = 0;
      shared_sync_start_flags = shared_sync_end_flags = 0;
      pctx->texture_subdata(pctx, twid_res, 0, 0, &box16, pixels, 16 * 4,
                            sizeof(pixels));
      CHECK(shared_sync_count == 2);
      CHECK(shared_sync_start_flags == (DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW));
      CHECK(shared_sync_end_flags == (DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW));

      twid_agx->bo->prime_fd = -1;
      pipe_resource_reference(&twid_res, NULL);

      agx_sync_all(ctx, "shared bo sync checks");
      dev->ops.submit = saved_submit;
      close(shared_fd);
      close(shared_ro_fd);
      shared_fd = -1;
      shared_ro_fd = -1;
      pctx->destroy(pctx);
   }
   run_shared_coalesce_checks(screen);
done:
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
