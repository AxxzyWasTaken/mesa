/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify Borealis zero-sleep host_seq timeline waits backed by drm/aurora
 * queue progress completed_timeline, including:
 *  - fast-path instant hit and bounded spin hit without kernel wait ioctls
 *  - external / shared / exported / imported syncobj exclusion
 *  - multi-queue switch and host_seq_seen monotonicity
 *  - VM fault, device lost, and kernel queue replacement fallback
 *  - zero-ioctl hk_submit_has_external_wait() for host-signaled and
 *    host_seq-completed timeline waits (both pure-CPU and ping-pong timelines)
 */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "aurora/lib/agx_device_aurora.h"
#include "drm-uapi/aurora_drm.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_gpu_waits.h"
#include "hk_queue.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_sync_provider.h"
#include "vk_drm_syncobj.h"
#include "vk_sync.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

int __wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                           uint32_t handle_count);
int __wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                          int64_t timeout_nsec, unsigned flags,
                          uint32_t *first_signaled);

static unsigned drm_query_calls;
static uint64_t drm_query_value;
static unsigned drm_wait_calls;

int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t handle_count)
{
   (void)fd;
   (void)handles;
   drm_query_calls++;
   for (uint32_t i = 0; i < handle_count; ++i)
      points[i] = drm_query_value;
   return 0;
}

int
__wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                      int64_t timeout_nsec, unsigned flags,
                      uint32_t *first_signaled)
{
   (void)fd;
   (void)handles;
   (void)num_handles;
   (void)timeout_nsec;
   (void)flags;
   drm_wait_calls++;
   if (first_signaled)
      *first_signaled = 0;
   return -ETIME;
}

struct mock_sync_provider {
   struct util_sync_provider base;
   unsigned kernel_waits;
   unsigned kernel_signals;
   uint64_t kernel_value;
   uint32_t next_handle;
   bool wait_returns_etime;
};

static int
mock_create(struct util_sync_provider *base, uint32_t flags, uint32_t *handle)
{
   (void)flags;
   struct mock_sync_provider *p = (struct mock_sync_provider *)base;
   *handle = ++p->next_handle;
   return 0;
}

static int
mock_destroy(struct util_sync_provider *base, uint32_t handle)
{
   (void)base;
   (void)handle;
   return 0;
}

static int
mock_signal(struct util_sync_provider *base, const uint32_t *handles, uint32_t count)
{
   (void)handles;
   (void)count;
   struct mock_sync_provider *p = (struct mock_sync_provider *)base;
   p->kernel_signals++;
   return 0;
}

static int
mock_timeline_signal(struct util_sync_provider *base, const uint32_t *handles,
                     uint64_t *points, uint32_t count)
{
   (void)handles;
   struct mock_sync_provider *p = (struct mock_sync_provider *)base;
   p->kernel_signals++;
   if (count > 0 && points[0] > p->kernel_value)
      p->kernel_value = points[0];
   return 0;
}

static int
mock_reset(struct util_sync_provider *base, const uint32_t *handles,
           uint32_t count)
{
   (void)base;
   (void)handles;
   (void)count;
   return 0;
}

static int
mock_import_sync_file(struct util_sync_provider *base, uint32_t handle, int fd)
{
   (void)base;
   (void)handle;
   (void)fd;
   return 0;
}

static int
mock_export_sync_file(struct util_sync_provider *base, uint32_t handle, int *fd)
{
   (void)base;
   (void)handle;
   *fd = 88;
   return 0;
}

static int
mock_wait(struct util_sync_provider *base, uint32_t *handles, unsigned count,
          int64_t timeout, unsigned flags, uint32_t *first)
{
   (void)handles;
   (void)count;
   (void)timeout;
   (void)flags;
   (void)first;
   struct mock_sync_provider *p = (struct mock_sync_provider *)base;
   p->kernel_waits++;
   if (p->wait_returns_etime) {
      errno = ETIME;
      return -1;
   }
   return 0;
}

static int
mock_timeline_wait(struct util_sync_provider *base, uint32_t *handles,
                   uint64_t *points, unsigned count, int64_t timeout,
                   unsigned flags, uint32_t *first)
{
   (void)handles;
   (void)points;
   (void)count;
   (void)timeout;
   (void)flags;
   (void)first;
   struct mock_sync_provider *p = (struct mock_sync_provider *)base;
   p->kernel_waits++;
   return 0;
}

static int
mock_query(struct util_sync_provider *base, uint32_t *handles, uint64_t *points,
           uint32_t count, uint32_t flags)
{
   (void)handles;
   (void)flags;
   struct mock_sync_provider *p = (struct mock_sync_provider *)base;
   for (uint32_t i = 0; i < count; ++i)
      points[i] = p->kernel_value;
   return 0;
}

static int
mock_fd_to_handle(struct util_sync_provider *base, int fd, uint32_t *handle)
{
   (void)fd;
   struct mock_sync_provider *p = (struct mock_sync_provider *)base;
   *handle = ++p->next_handle;
   return 0;
}

static int
mock_handle_to_fd(struct util_sync_provider *base, uint32_t handle, int *fd)
{
   (void)base;
   (void)handle;
   *fd = 77;
   return 0;
}

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_aurora_v2_state v2;
   struct drm_aurora_queue_progress prog_a;
   struct drm_aurora_queue_progress prog_b;
   int32_t vm_error_word;
   struct hk_queue q_a;
   struct hk_queue q_b;
   struct mock_sync_provider provider;
   struct vk_sync_type base_type;
   struct vk_sync_type wrapped_type;
};

static void
fixture_init(struct fixture *f, uint32_t spin_us)
{
   memset(f, 0, sizeof(*f));
   f->dev.dev.fd = -1;
   f->dev.dev.aurora_v2 = &f->v2;
   f->v2.info.feat_compat = DRM_AURORA_FEAT_QUEUE_PROGRESS_TIMELINE;
   simple_mtx_init(&f->v2.queues_lock, mtx_plain);

   f->v2.queues[0].active = true;
   f->v2.queues[0].queue_id = 11;
   f->v2.queues[0].progress = &f->prog_a;

   f->v2.queues[1].active = true;
   f->v2.queues[1].queue_id = 22;
   f->v2.queues[1].progress = &f->prog_b;

   simple_mtx_init(&f->dev.host_seq.lock, mtx_plain);
   f->q_a.vk.base.device = &f->dev.vk;
   f->q_b.vk.base.device = &f->dev.vk;
   f->q_a.drm.id = 11;
   f->q_b.drm.id = 22;
   hk_queue_host_seq_init(&f->dev, &f->q_a);
   hk_queue_host_seq_init(&f->dev, &f->q_b);
   f->dev.vm_status_mirror.word = &f->vm_error_word;

   f->provider.base = (struct util_sync_provider){
      .create = mock_create,
      .destroy = mock_destroy,
      .reset = mock_reset,
      .signal = mock_signal,
      .timeline_signal = mock_timeline_signal,
      .import_sync_file = mock_import_sync_file,
      .export_sync_file = mock_export_sync_file,
      .wait = mock_wait,
      .timeline_wait = mock_timeline_wait,
      .query = mock_query,
      .fd_to_handle = mock_fd_to_handle,
      .handle_to_fd = mock_handle_to_fd,
   };
   f->dev.vk.sync = &f->provider.base;
   f->dev.vk.host_seq_passed = hk_queue_host_seq_passed;
   f->dev.vk.host_seq_status = hk_queue_host_seq_status;
   f->dev.vk.host_seq_spin_us = spin_us;
   simple_mtx_init(&f->dev.vk.host_seq_mtx, mtx_plain);
   list_inithead(&f->dev.vk.queues);

   f->base_type = vk_drm_syncobj_get_type_from_provider(&f->provider.base);
   f->provider.kernel_waits = 0;

   f->dev.vk.physical = &f->pdev.vk;
   f->pdev.syncobj_base_type = f->base_type;
   f->wrapped_type = f->base_type;
   hk_gpu_waits_wrap_type(&f->wrapped_type, &f->pdev.syncobj_base_type);
   simple_mtx_init(&f->dev.gpu_waits.lock, mtx_plain);
   f->dev.gpu_waits.enabled = true;
   f->dev.gpu_waits.done_enabled = true;

   drm_query_calls = 0;
   drm_query_value = 0;
   drm_wait_calls = 0;
}

static void
fixture_fini(struct fixture *f)
{
   hk_queue_host_seq_finish(&f->dev, &f->q_a);
   hk_queue_host_seq_finish(&f->dev, &f->q_b);
   simple_mtx_destroy(&f->dev.host_seq.lock);
   simple_mtx_destroy(&f->dev.gpu_waits.lock);
   simple_mtx_destroy(&f->dev.vk.host_seq_mtx);
   simple_mtx_destroy(&f->v2.queues_lock);
}

static void
init_timeline(struct fixture *f, struct vk_drm_syncobj *sobj,
              enum vk_sync_flags extra_flags, uint64_t initial_value)
{
   memset(sobj, 0, sizeof(*sobj));
   CHECK(vk_sync_init(&f->dev.vk, &sobj->base, &f->wrapped_type,
                      VK_SYNC_IS_TIMELINE | extra_flags,
                      initial_value) == VK_SUCCESS);
}

static VkResult
wait_timeline(struct fixture *f, struct vk_drm_syncobj *sobj, uint64_t value,
              uint64_t abs_timeout_ns)
{
   const struct vk_sync_wait wait = {
      .sync = &sobj->base,
      .stage_mask = ~0ull,
      .wait_value = value,
   };
   return f->wrapped_type.wait_many(&f->dev.vk, 1, &wait,
                                    VK_SYNC_WAIT_COMPLETE, abs_timeout_ns);
}

struct spin_advancer {
   struct drm_aurora_queue_progress *prog;
   uint64_t target;
};

static int
spin_advance_thread(void *arg)
{
   struct spin_advancer *a = arg;
   struct timespec ts = {.tv_sec = 0, .tv_nsec = 200000}; /* 200 us */
   thrd_sleep(&ts, NULL);
   __atomic_store_n(&a->prog->completed_timeline, a->target, __ATOMIC_RELEASE);
   return 0;
}

static void
test_fast_path_and_bounded_spin(void)
{
   struct fixture f;
   fixture_init(&f, 50000 /* 50 ms budget for deterministic thread wake */);

   struct vk_drm_syncobj tl;
   init_timeline(&f, &tl, 0, 0);

   /* Instant hit when completed_timeline already reached target seq. */
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &tl.base, f.q_a.host_seq_src, 7, 10);
   __atomic_store_n(&f.prog_a.completed_timeline, 7, __ATOMIC_RELEASE);

   CHECK(wait_timeline(&f, &tl, 10, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 0);
   CHECK(__atomic_load_n(&f.q_a.host_seq_slot->signalled_value, __ATOMIC_ACQUIRE) >= 7);

   /* Bounded spin hit: another thread simulates hard-IRQ advancing
    * completed_timeline while vk_drm_syncobj_host_seq_wait spins. */
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &tl.base, f.q_a.host_seq_src, 8, 11);
   struct spin_advancer adv = {.prog = &f.prog_a, .target = 8};
   thrd_t thr;
   CHECK(thrd_create(&thr, spin_advance_thread, &adv) == thrd_success);
   CHECK(wait_timeline(&f, &tl, 11, INT64_MAX) == VK_SUCCESS);
   CHECK(thrd_join(thr, NULL) == thrd_success);
   CHECK(f.provider.kernel_waits == 0);

   /* Timeout / miss falls back to kernel instead of spinning forever. */
   f.dev.vk.host_seq_spin_us = 100;
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &tl.base, f.q_a.host_seq_src, 9, 12);
   CHECK(wait_timeline(&f, &tl, 12, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   fixture_fini(&f);
   printf("hk_host_seq fast_path_and_bounded_spin: PASS\n");
}

static void
test_external_and_shared_exclusion(void)
{
   struct fixture f;
   fixture_init(&f, 100);

   /* Already-shared timeline must never use host_seq. */
   struct vk_drm_syncobj shared_tl;
   init_timeline(&f, &shared_tl, VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED, 0);
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &shared_tl.base, f.q_a.host_seq_src, 4, 5);
   __atomic_store_n(&f.prog_a.completed_timeline, 4, __ATOMIC_RELEASE);

   CHECK(shared_tl.host_seq_src == NULL);
   CHECK(wait_timeline(&f, &shared_tl, 5, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   /* Private timeline exported via opaque FD clears host_seq and falls back. */
   struct vk_drm_syncobj exported_tl;
   init_timeline(&f, &exported_tl, VK_SYNC_IS_SHAREABLE, 0);
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &exported_tl.base, f.q_a.host_seq_src, 4, 6);
   CHECK(wait_timeline(&f, &exported_tl, 6, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   int fd = -1;
   CHECK(vk_sync_export_opaque_fd(&f.dev.vk, &exported_tl.base, &fd) ==
         VK_SUCCESS);
   CHECK(exported_tl.host_seq_src == NULL);
   CHECK(exported_tl.host_seq_seen == 0);
   CHECK(wait_timeline(&f, &exported_tl, 6, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 2);

   /* Subsequent set_host_seq on now-shared timeline is ignored. */
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &exported_tl.base, f.q_a.host_seq_src, 4, 7);
   CHECK(exported_tl.host_seq_src == NULL);
   CHECK(wait_timeline(&f, &exported_tl, 7, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 3);

   fixture_fini(&f);
   printf("hk_host_seq external_and_shared_exclusion: PASS\n");
}

static void
test_multi_queue_switch(void)
{
   struct fixture f;
   fixture_init(&f, 0 /* single-check, deterministic fallback */);

   struct vk_drm_syncobj tl;
   init_timeline(&f, &tl, 0, 0);

   /* Queue A signals value 1 at seq 3 and completes. */
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &tl.base, f.q_a.host_seq_src, 3, 1);
   __atomic_store_n(&f.prog_a.completed_timeline, 3, __ATOMIC_RELEASE);
   CHECK(wait_timeline(&f, &tl, 1, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 0);

   /* Queue B signals value 2 at seq 5 (not complete yet). */
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &tl.base, f.q_b.host_seq_src, 5, 2);
   __atomic_store_n(&f.prog_b.completed_timeline, 4, __ATOMIC_RELEASE);

   /* Waiting on value 1 still succeeds with 0 kernel waits via host_seq_seen. */
   CHECK(wait_timeline(&f, &tl, 1, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 0);

   /* Waiting on value 2 checks Queue B (not A), sees 4 < 5, falls back. */
   CHECK(wait_timeline(&f, &tl, 2, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   /* Once Queue B reaches 5, waiting on value 2 skips the kernel. */
   __atomic_store_n(&f.prog_b.completed_timeline, 5, __ATOMIC_RELEASE);
   CHECK(wait_timeline(&f, &tl, 2, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   fixture_fini(&f);
   printf("hk_host_seq multi_queue_switch: PASS\n");
}

static void
test_fault_and_queue_replacement_fallback(void)
{
   struct fixture f;
   fixture_init(&f, 0);

   struct vk_drm_syncobj tl;
   init_timeline(&f, &tl, 0, 0);
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &tl.base, f.q_a.host_seq_src, 10, 5);
   __atomic_store_n(&f.prog_a.completed_timeline, 10, __ATOMIC_RELEASE);

   /* VM fault forces fallback to kernel wait even when completed_timeline >= 10. */
   __atomic_store_n(&f.vm_error_word, -EIO, __ATOMIC_RELEASE);
   CHECK(!hk_queue_host_seq_passed(&f.dev.vk, f.q_a.host_seq_src, 10));
   CHECK(wait_timeline(&f, &tl, 5, INT64_MAX) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   /* Clear VM fault: now test kernel queue replacement (drm.id == UINT32_MAX). */
   __atomic_store_n(&f.vm_error_word, 0, __ATOMIC_RELEASE);
   hk_queue_note_signalled(&f.q_a, 10);
   hk_queue_set_drm_id(&f.q_a, UINT32_MAX);
   /* Prior point <= 10 still passes via signalled_value. */
   CHECK(hk_queue_host_seq_passed(&f.dev.vk, f.q_a.host_seq_src, 10));
   /* Newer point 11 safely returns false while drm.id == UINT32_MAX. */
   CHECK(!hk_queue_host_seq_passed(&f.dev.vk, f.q_a.host_seq_src, 11));

   /* Device lost causes host_seq_passed to return false and wait_many to fail
    * with VK_ERROR_DEVICE_LOST. */
   hk_queue_set_drm_id(&f.q_a, 11);
   __atomic_store_n(&f.prog_a.completed_timeline, 11, __ATOMIC_RELEASE);
   p_atomic_set(&f.dev.vk._lost.lost, 1);
   f.dev.vk._lost.reported = true;
   CHECK(!hk_queue_host_seq_passed(&f.dev.vk, f.q_a.host_seq_src, 10));
   CHECK(wait_timeline(&f, &tl, 5, INT64_MAX) == VK_ERROR_DEVICE_LOST);

   fixture_fini(&f);
   printf("hk_host_seq fault_and_queue_replacement_fallback: PASS\n");
}

static void
test_submit_wait_query_elision(void)
{
   struct fixture f;
   fixture_init(&f, 0);

   /* 1. Pure CPU-signaled private timeline: 0 drmSyncobjQuery calls. */
   struct vk_drm_syncobj cpu_tl;
   init_timeline(&f, &cpu_tl, 0, 0);
   CHECK(vk_sync_signal(&f.dev.vk, &cpu_tl.base, 3) == VK_SUCCESS);

   struct vk_sync_wait w_cpu = {
      .sync = &cpu_tl.base,
      .wait_value = 3,
   };
   struct vk_queue_submit sub = {
      .wait_count = 1,
      .waits = &w_cpu,
   };
   drm_query_calls = 0;
   CHECK(!hk_submit_has_external_wait(&f.dev, &sub));
   CHECK(drm_query_calls == 0);

   /* 2. Ping-pong private timeline: GPU signals 2 (not yet done), host signals 3.
    * While GPU 2 is NOT done, must fall back to drmSyncobjQuery! */
   struct vk_drm_syncobj pp_tl;
   init_timeline(&f, &pp_tl, 0, 0);
   vk_sync_note_gpu_signal(&pp_tl.base);
   struct vk_sync_signal sig2 = {
      .sync = &pp_tl.base,
      .signal_value = 2,
   };
   uint64_t tok = hk_gpu_waits_begin_submit(&f.dev, 1, &sig2);
   hk_gpu_waits_end_submit(&f.dev, &f.q_a, tok, 1, &sig2, VK_SUCCESS, 0, 4);
   vk_drm_syncobj_set_host_seq(&f.dev.vk, &pp_tl.base, f.q_a.host_seq_src, 4, 2);
   __atomic_store_n(&f.prog_a.completed_timeline, 3, __ATOMIC_RELEASE);
   CHECK(vk_sync_signal(&f.dev.vk, &pp_tl.base, 3) == VK_SUCCESS);

   struct vk_sync_wait w_pp = {
      .sync = &pp_tl.base,
      .wait_value = 3,
   };
   sub.waits = &w_pp;
   drm_query_calls = 0;
   drm_query_value = 1; /* kernel still sees 1 < 3 */
   CHECK(hk_submit_has_external_wait(&f.dev, &sub));
   CHECK(drm_query_calls == 1);

   /* Once GPU 2 completes (completed_timeline reaches 4), ping-pong wait on
    * host-signaled point 3 elides drmSyncobjQuery completely! */
   __atomic_store_n(&f.prog_a.completed_timeline, 4, __ATOMIC_RELEASE);
   drm_query_calls = 0;
   CHECK(!hk_submit_has_external_wait(&f.dev, &sub));
   CHECK(drm_query_calls == 0);

   /* 3. Shared timeline must ALWAYS fall back to drmSyncobjQuery. */
   struct vk_drm_syncobj ext_tl;
   init_timeline(&f, &ext_tl, VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED, 0);
   CHECK(vk_sync_signal(&f.dev.vk, &ext_tl.base, 5) == VK_SUCCESS);
   struct vk_sync_wait w_ext = {
      .sync = &ext_tl.base,
      .wait_value = 5,
   };
   sub.waits = &w_ext;
   drm_query_calls = 0;
   drm_query_value = 5;
   CHECK(!hk_submit_has_external_wait(&f.dev, &sub));
   CHECK(drm_query_calls == 1);

   fixture_fini(&f);
   printf("hk_host_seq submit_wait_query_elision: PASS\n");
}

static void
init_binary(struct fixture *f, struct vk_drm_syncobj *sobj,
            enum vk_sync_flags extra_flags)
{
   memset(sobj, 0, sizeof(*sobj));
   CHECK(vk_sync_init(&f->dev.vk, &sobj->base, &f->wrapped_type, extra_flags,
                      0) == VK_SUCCESS);
}

static VkResult
wait_fences(struct fixture *f, uint32_t count, const struct vk_sync_wait *waits,
            enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   return f->wrapped_type.wait_many(&f->dev.vk, count, waits, wait_flags,
                                    abs_timeout_ns);
}

static void
test_binary_fence_poll_spin_reset_and_fault(void)
{
   struct fixture f;
   fixture_init(&f, 50000 /* 50 ms budget for deterministic spin thread */);

   struct vk_drm_syncobj fence;
   init_binary(&f, &fence, 0);

   uint64_t gen = vk_drm_syncobj_prepare_binary_host_seq(&f.dev.vk, &fence.base);
   CHECK(gen != 0);
   vk_drm_syncobj_set_binary_host_seq(&f.dev.vk, &fence.base,
                                      f.q_a.host_seq_src, 10, gen);

   const struct vk_sync_wait w = { .sync = &fence.base, .stage_mask = ~0ull };

   /* 1. timeout=0 poll before completion -> VK_TIMEOUT with 0 kernel waits! */
   __atomic_store_n(&f.prog_a.completed_timeline, 9, __ATOMIC_RELEASE);
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 0);

   /* 2. Short timeout (10 us) before completion -> VK_TIMEOUT with 0 kernel waits! */
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE,
                     os_time_get_absolute_timeout(10000)) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 0);
   CHECK(p_atomic_read(&f.dev.vk.host_seq_spin_misses) == 0);

   /* 3. VM fault while pending must NOT silently return VK_TIMEOUT; must fall back! */
   __atomic_store_n(&f.vm_error_word, -EIO, __ATOMIC_RELEASE);
   f.provider.wait_returns_etime = true;
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 1);
   __atomic_store_n(&f.vm_error_word, 0, __ATOMIC_RELEASE);
   f.provider.wait_returns_etime = false;

   /* 4. Bounded spin sees background completion land with 0 new kernel waits. */
   struct spin_advancer adv = { .prog = &f.prog_a, .target = 10 };
   thrd_t thr;
   CHECK(thrd_create(&thr, spin_advance_thread, &adv) == thrd_success);
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE, INT64_MAX) == VK_SUCCESS);
   CHECK(thrd_join(thr, NULL) == thrd_success);
   CHECK(f.provider.kernel_waits == 1);

   /* 5. Post-completion timeout=0 poll returns VK_SUCCESS with 0 new kernel waits. */
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   /* 6. vkResetFences clears host_seq so post-reset poll returns VK_TIMEOUT via
    * kernel even though completed_timeline >= old seq 10! */
   CHECK(vk_sync_reset(&f.dev.vk, &fence.base) == VK_SUCCESS);
   CHECK(fence.host_seq_src == NULL);
   f.provider.wait_returns_etime = true;
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 2);

   /* 7. Submit-vs-reset generation race: concurrent reset drops stale publish. */
   gen = vk_drm_syncobj_prepare_binary_host_seq(&f.dev.vk, &fence.base);
   CHECK(vk_sync_reset(&f.dev.vk, &fence.base) == VK_SUCCESS);
   vk_drm_syncobj_set_binary_host_seq(&f.dev.vk, &fence.base,
                                      f.q_a.host_seq_src, 10, gen);
   CHECK(fence.host_seq_src == NULL);
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 3);

   fixture_fini(&f);
   printf("hk_host_seq binary_fence_poll_spin_reset_and_fault: PASS\n");
}

static void
test_binary_multi_fence_and_wait_elision(void)
{
   struct fixture f;
   fixture_init(&f, 0);

   struct vk_drm_syncobj f_a1, f_a2, f_b, f_ext;
   init_binary(&f, &f_a1, 0);
   init_binary(&f, &f_a2, 0);
   init_binary(&f, &f_b, 0);
   init_binary(&f, &f_ext, 0);

   vk_drm_syncobj_set_binary_host_seq(&f.dev.vk, &f_a1.base, f.q_a.host_seq_src, 5, 0);
   vk_drm_syncobj_set_binary_host_seq(&f.dev.vk, &f_a2.base, f.q_a.host_seq_src, 9, 0);
   vk_drm_syncobj_set_binary_host_seq(&f.dev.vk, &f_b.base, f.q_b.host_seq_src, 7, 0);

   const struct vk_sync_wait all3[3] = {
      { .sync = &f_a1.base }, { .sync = &f_a2.base }, { .sync = &f_b.base },
   };
   __atomic_store_n(&f.prog_a.completed_timeline, 4, __ATOMIC_RELEASE);
   __atomic_store_n(&f.prog_b.completed_timeline, 6, __ATOMIC_RELEASE);
   CHECK(wait_fences(&f, 3, all3, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(wait_fences(&f, 3, all3, VK_SYNC_WAIT_ANY, 0) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 0);

   /* f_a1 passes (5 <= 6), f_a2 and f_b pending -> WAIT_ANY succeeds, WAIT_ALL times out. */
   __atomic_store_n(&f.prog_a.completed_timeline, 6, __ATOMIC_RELEASE);
   CHECK(wait_fences(&f, 3, all3, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS);
   CHECK(wait_fences(&f, 3, all3, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 0);

   /* Mixed host_seq + non-host_seq fence. */
   const struct vk_sync_wait mixed_pending[2] = {
      { .sync = &f_a2.base }, { .sync = &f_ext.base },
   };
   /* WAIT_ALL poll sees f_a2 PENDING -> VK_TIMEOUT (0 kernel waits). */
   CHECK(wait_fences(&f, 2, mixed_pending, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 0);
   /* WAIT_ANY sees f_a2 PENDING and f_ext uncovered -> must fall back to kernel. */
   CHECK(wait_fences(&f, 2, mixed_pending, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   /* Once f_a2 passes, mixed WAIT_ANY succeeds with 0 new kernel waits! */
   __atomic_store_n(&f.prog_a.completed_timeline, 9, __ATOMIC_RELEASE);
   CHECK(wait_fences(&f, 2, mixed_pending, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   /* Binary semaphore wait in hk_submit_has_external_wait: 0 drmSyncobjWait ioctls
    * for both PENDING and PASSED host_seq-backed private binary semaphores! */
   struct vk_sync_wait wb = { .sync = &f_b.base, .wait_value = 0 };
   struct vk_queue_submit sub = { .wait_count = 1, .waits = &wb };
   drm_wait_calls = 0;
   CHECK(hk_submit_has_external_wait(&f.dev, &sub)); /* f_b@7 pending (6 < 7) */
   CHECK(drm_wait_calls == 0);
   __atomic_store_n(&f.prog_b.completed_timeline, 7, __ATOMIC_RELEASE);
   CHECK(!hk_submit_has_external_wait(&f.dev, &sub)); /* f_b@7 passed */
   CHECK(drm_wait_calls == 0);

   fixture_fini(&f);
   printf("hk_host_seq binary_multi_fence_and_wait_elision: PASS\n");
}

static void
test_queue_teardown_lifetime_safety(void)
{
   struct fixture f;
   fixture_init(&f, 0);

   /* Heap-allocate a queue, bind a VkFence to it, then destroy + poison + free
    * the queue while the VkFence is still alive! */
   struct hk_queue *dyn_q = calloc(1, sizeof(*dyn_q));
   CHECK(dyn_q != NULL);
   dyn_q->drm.id = 11;
   hk_queue_host_seq_init(&f.dev, dyn_q);
   CHECK(dyn_q->host_seq_src != NULL);

   struct vk_drm_syncobj fence;
   init_binary(&f, &fence, 0);
   uint64_t gen = vk_drm_syncobj_prepare_binary_host_seq(&f.dev.vk, &fence.base);
   vk_drm_syncobj_set_binary_host_seq(&f.dev.vk, &fence.base,
                                      dyn_q->host_seq_src, 5, gen);

   const struct vk_sync_wait w = { .sync = &fence.base };
   __atomic_store_n(&f.prog_a.completed_timeline, 4, __ATOMIC_RELEASE);
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(f.provider.kernel_waits == 0);

   /* Retire & free dyn_q completely while fence is still live. */
   const void *stale_src = dyn_q->host_seq_src;
   hk_queue_host_seq_finish(&f.dev, dyn_q);
   memset(dyn_q, 0xdd, sizeof(*dyn_q));
   free(dyn_q);

   /* Even after completed_timeline advances past 5, stale_src must report
    * VK_HOST_SEQ_UNKNOWN (zero UAF) and fall back to the kernel. */
   __atomic_store_n(&f.prog_a.completed_timeline, 10, __ATOMIC_RELEASE);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, stale_src, 5) == VK_HOST_SEQ_UNKNOWN);
   CHECK(wait_fences(&f, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS);
   CHECK(f.provider.kernel_waits == 1);

   /* Creating a brand-new queue that reuses the same slot must bump the
    * generation so the old fence can NEVER alias the new queue (ABA safety)! */
   struct hk_queue *dyn_q2 = calloc(1, sizeof(*dyn_q2));
   CHECK(dyn_q2 != NULL);
   dyn_q2->drm.id = 11;
   hk_queue_host_seq_init(&f.dev, dyn_q2);
   CHECK(dyn_q2->host_seq_src != NULL && dyn_q2->host_seq_src != stale_src);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, stale_src, 5) == VK_HOST_SEQ_UNKNOWN);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, dyn_q2->host_seq_src, 5) ==
         VK_HOST_SEQ_PASSED);

   hk_queue_host_seq_finish(&f.dev, dyn_q2);
   free(dyn_q2);
   fixture_fini(&f);
   printf("hk_host_seq queue_teardown_lifetime_safety: PASS\n");
}

static void
test_drm_id_replacement_drm_gen_and_monotonic_cas(void)
{
   struct fixture f;
   fixture_init(&f, 0);

   struct hk_host_seq_slot *slot = f.q_a.host_seq_slot;
   CHECK(slot != NULL);
   const uint64_t g0 = __atomic_load_n(&slot->drm_gen, __ATOMIC_ACQUIRE);
   CHECK((g0 & 1u) == 0);

   /* 1. Mid-transition odd drm_gen forces VK_HOST_SEQ_UNKNOWN and never
    * poisons slot->signalled_value even when completed_timeline is high. */
   __atomic_store_n(&f.prog_a.completed_timeline, 500, __ATOMIC_RELEASE);
   __atomic_store_n(&slot->drm_gen, g0 + 1u, __ATOMIC_RELEASE);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, f.q_a.host_seq_src, 10) ==
         VK_HOST_SEQ_UNKNOWN);
   CHECK(__atomic_load_n(&slot->signalled_value, __ATOMIC_ACQUIRE) < 10);
   __atomic_store_n(&slot->drm_gen, g0, __ATOMIC_RELEASE);

   /* 2. hk_queue_set_drm_id() advances drm_gen by +2 on each transition. */
   hk_queue_note_signalled(&f.q_a, 10);
   hk_queue_set_drm_id(&f.q_a, UINT32_MAX);
   const uint64_t g1 = __atomic_load_n(&slot->drm_gen, __ATOMIC_ACQUIRE);
   CHECK(g1 == g0 + 2u);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, f.q_a.host_seq_src, 10) ==
         VK_HOST_SEQ_PASSED);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, f.q_a.host_seq_src, 11) ==
         VK_HOST_SEQ_UNKNOWN);

   /* 3. After installing a fresh kernel queue (drm_id = 22, prog_b = 0),
    * completed seq 10 still passes via monotonic signalled_value while
    * in-flight seq 11 stays PENDING, and a smaller done value (8) on the
    * new queue never clobbers signalled_value backwards from 10 to 8. */
   __atomic_store_n(&f.prog_b.completed_timeline, 0, __ATOMIC_RELEASE);
   hk_queue_set_drm_id(&f.q_a, 22);
   const uint64_t g2 = __atomic_load_n(&slot->drm_gen, __ATOMIC_ACQUIRE);
   CHECK(g2 == g1 + 2u);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, f.q_a.host_seq_src, 10) ==
         VK_HOST_SEQ_PASSED);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, f.q_a.host_seq_src, 11) ==
         VK_HOST_SEQ_PENDING);

   __atomic_store_n(&f.prog_b.completed_timeline, 8, __ATOMIC_RELEASE);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, f.q_a.host_seq_src, 11) ==
         VK_HOST_SEQ_PENDING);
   CHECK(__atomic_load_n(&slot->signalled_value, __ATOMIC_ACQUIRE) == 10);

   /* 4. Monotonic advance on new queue (done = 15 >= 11) advances
    * signalled_value to 15 and passes seq 11. */
   __atomic_store_n(&f.prog_b.completed_timeline, 15, __ATOMIC_RELEASE);
   CHECK(hk_queue_host_seq_status(&f.dev.vk, f.q_a.host_seq_src, 11) ==
         VK_HOST_SEQ_PASSED);
   CHECK(__atomic_load_n(&slot->signalled_value, __ATOMIC_ACQUIRE) == 15);

   fixture_fini(&f);
   printf("hk_host_seq drm_id_replacement_drm_gen_and_monotonic_cas: PASS\n");
}

struct replace_stress_ctx {
   struct fixture *f;
   uint32_t ready;
   uint32_t stop;
   uint64_t polls;
};

static int
replace_stress_reader(void *arg)
{
   struct replace_stress_ctx *ctx = arg;
   bool signaled_ready = false;
   while (!__atomic_load_n(&ctx->stop, __ATOMIC_ACQUIRE)) {
      enum vk_host_seq_status st =
         hk_queue_host_seq_status(&ctx->f->dev.vk, ctx->f->q_a.host_seq_src, 50);
      /* Active prog_a stays at 49 (or jumps to 500 only after drm.id has
       * already moved away from 11) while prog_b stays at 10; seq 50 must
       * NEVER report PASSED, and must never crash. */
      CHECK(st == VK_HOST_SEQ_PENDING || st == VK_HOST_SEQ_UNKNOWN);
      __atomic_fetch_add(&ctx->polls, 1u, __ATOMIC_RELAXED);
      if (!signaled_ready) {
         signaled_ready = true;
         __atomic_fetch_add(&ctx->ready, 1u, __ATOMIC_RELEASE);
      }
   }
   return 0;
}

static void
test_concurrent_queue_replace_and_status_stress(void)
{
   struct fixture f;
   fixture_init(&f, 0);

   __atomic_store_n(&f.prog_a.completed_timeline, 49, __ATOMIC_RELEASE);
   __atomic_store_n(&f.prog_b.completed_timeline, 10, __ATOMIC_RELEASE);

   struct replace_stress_ctx ctx = { .f = &f };
   thrd_t readers[2];
   for (unsigned i = 0; i < ARRAY_SIZE(readers); i++)
      CHECK(thrd_create(&readers[i], replace_stress_reader, &ctx) ==
            thrd_success);
   while (__atomic_load_n(&ctx.ready, __ATOMIC_ACQUIRE) < ARRAY_SIZE(readers))
      thrd_yield();

   /* Phase 1: rapid drm_id switching with neither active queue reaching 50. */
   for (unsigned iter = 0; iter < 5000; iter++) {
      hk_queue_set_drm_id(&f.q_a, UINT32_MAX);
      hk_queue_set_drm_id(&f.q_a, (iter & 1u) ? 22u : 11u);
   }

   const uint64_t polls_before_p2 = __atomic_load_n(&ctx.polls, __ATOMIC_RELAXED);

   /* Phase 2: recycled kernel queue ID ABA stress. Start on queue 11 (49),
    * detach via UINT32_MAX, immediately spike old queue 11's progress page to
    * 500 (simulating kernel recycling ID 11 for another queue), then install
    * queue 22 (10). Any concurrent reader that cached drm_id == 11 before
    * detach and reads 500 after must observe drm_gen changed, discard 500,
    * and never publish >= 50 to slot->signalled_value or return PASSED. */
   for (unsigned iter = 0; iter < 2000; iter++) {
      hk_queue_set_drm_id(&f.q_a, UINT32_MAX);
      __atomic_store_n(&f.prog_a.completed_timeline, 49, __ATOMIC_RELEASE);
      hk_queue_set_drm_id(&f.q_a, 11u);

      hk_queue_set_drm_id(&f.q_a, UINT32_MAX);
      __atomic_store_n(&f.prog_a.completed_timeline, 500, __ATOMIC_RELEASE);
      hk_queue_set_drm_id(&f.q_a, 22u);
   }
   while (__atomic_load_n(&ctx.polls, __ATOMIC_RELAXED) == polls_before_p2)
      thrd_yield();

   __atomic_store_n(&ctx.stop, 1u, __ATOMIC_RELEASE);
   for (unsigned i = 0; i < ARRAY_SIZE(readers); i++)
      CHECK(thrd_join(readers[i], NULL) == thrd_success);

   CHECK(__atomic_load_n(&ctx.polls, __ATOMIC_RELAXED) > polls_before_p2);
   /* Neither active queue ever reached 50, so signalled_value must never have
    * been poisoned to >= 50 across 7000 concurrent transitions. */
   CHECK(__atomic_load_n(&f.q_a.host_seq_slot->signalled_value,
                         __ATOMIC_ACQUIRE) < 50);

   fixture_fini(&f);
   printf("hk_host_seq concurrent_queue_replace_and_status_stress: PASS\n");
}

int
main(void)
{
   test_fast_path_and_bounded_spin();
   test_external_and_shared_exclusion();
   test_multi_queue_switch();
   test_fault_and_queue_replacement_fallback();
   test_submit_wait_query_elision();
   test_binary_fence_poll_spin_reset_and_fault();
   test_binary_multi_fence_and_wait_elision();
   test_queue_teardown_lifetime_safety();
   test_drm_id_replacement_drm_gen_and_monotonic_cas();
   test_concurrent_queue_replace_and_status_stress();
   return EXIT_SUCCESS;
}
