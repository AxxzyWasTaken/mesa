/* SPDX-License-Identifier: MIT */

/* Host-visible submit sequences (vk_device::host_seq_passed): host waits and
 * value queries on timeline syncobjs must use a recorded sequence when it
 * proves the wait complete, and fall back to the kernel otherwise.  The
 * kernel is a mock that counts calls; the test plays the GPU's sequence.
 */

#include "vk_device.h"
#include "vk_drm_syncobj.h"
#include "c11/threads.h"
#include "util/os_time.h"
#include "util/u_sync_provider.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>

struct test_provider {
   struct util_sync_provider base;
   unsigned kernel_waits;
   uint64_t kernel_value;
};

/* The "GPU": sequence written so far, and how many host_seq_passed calls
 * it takes for it to advance to gpu_seq_next (0 = never).
 */
static uint32_t gpu_seq;
static uint32_t gpu_seq_b;
static uint32_t gpu_seq_next;
static unsigned gpu_seq_advance_after;
static unsigned passed_calls;
static const void *passed_src;
static bool force_unknown;
static bool binary_wait_returns_etime;
static uint32_t status_delay_ns;

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "FAIL: %s\n", message);
      exit(EXIT_FAILURE);
   }
}

static int
create(struct util_sync_provider *p, uint32_t flags, uint32_t *handle)
{
   *handle = 1;
   return 0;
}

static int
destroy(struct util_sync_provider *p, uint32_t handle)
{
   return 0;
}

static int
fd_to_handle(struct util_sync_provider *p, int fd, uint32_t *handle)
{
   *handle = 2;
   return 0;
}

static int
handle_to_fd(struct util_sync_provider *p, uint32_t handle, int *fd)
{
   *fd = 99;
   return 0;
}

static int
mock_reset(struct util_sync_provider *base, const uint32_t *handles,
           uint32_t count)
{
   return 0;
}

static int
mock_signal(struct util_sync_provider *base, const uint32_t *handles,
            uint32_t count)
{
   return 0;
}

static int
mock_import_sync_file(struct util_sync_provider *base, uint32_t handle, int fd)
{
   return 0;
}

static int
mock_export_sync_file(struct util_sync_provider *base, uint32_t handle, int *fd)
{
   *fd = 88;
   return 0;
}

static int
mock_transfer(struct util_sync_provider *base, uint32_t dst_handle,
              uint64_t dst_point, uint32_t src_handle, uint64_t src_point,
              uint32_t flags)
{
   return 0;
}

static int
binary_wait(struct util_sync_provider *base, uint32_t *handles,
            unsigned count, int64_t timeout, unsigned flags, uint32_t *first)
{
   struct test_provider *p = (struct test_provider *)base;
   p->kernel_waits++;
   if (binary_wait_returns_etime) {
      errno = ETIME;
      return -1;
   }
   return 0;
}

static int
timeline_wait(struct util_sync_provider *base, uint32_t *handles,
              uint64_t *points, unsigned count, int64_t timeout,
              unsigned flags, uint32_t *first)
{
   struct test_provider *p = (struct test_provider *)base;
   p->kernel_waits++;
   return 0;
}

static int
query(struct util_sync_provider *base, uint32_t *handles, uint64_t *points,
      uint32_t count, uint32_t flags)
{
   struct test_provider *p = (struct test_provider *)base;
   points[0] = p->kernel_value;
   return 0;
}

static int queue_a, queue_b;

static enum vk_host_seq_status
host_seq_status(struct vk_device *device, const void *src, uint32_t seq)
{
   passed_calls++;
   passed_src = src;
   if (status_delay_ns) {
      struct timespec ts = { .tv_sec = 0, .tv_nsec = (long)status_delay_ns };
      thrd_sleep(&ts, NULL);
   }
   if (force_unknown)
      return VK_HOST_SEQ_UNKNOWN;
   if (gpu_seq_advance_after && passed_calls >= gpu_seq_advance_after)
      gpu_seq = gpu_seq_next;
   uint32_t cur = (src == &queue_b) ? __atomic_load_n(&gpu_seq_b, __ATOMIC_ACQUIRE)
                                    : __atomic_load_n(&gpu_seq, __ATOMIC_ACQUIRE);
   return (int32_t)(cur - seq) >= 0 ? VK_HOST_SEQ_PASSED : VK_HOST_SEQ_PENDING;
}

static bool
host_seq_passed(struct vk_device *device, const void *src, uint32_t seq)
{
   return host_seq_status(device, src, seq) == VK_HOST_SEQ_PASSED;
}

struct fixture {
   struct vk_device device;
   struct test_provider provider;
   struct vk_sync_type type;
   struct vk_drm_syncobj timeline;
   struct vk_drm_syncobj binary;
};

static void
fixture_init(struct fixture *f, uint32_t spin_us)
{
   gpu_seq = 0;
   gpu_seq_b = 0;
   gpu_seq_next = 0;
   gpu_seq_advance_after = 0;
   passed_calls = 0;
   passed_src = NULL;
   force_unknown = false;
   binary_wait_returns_etime = false;
   status_delay_ns = 0;

   memset(f, 0, sizeof(*f));
   f->device._lost.reported = true;
   f->device.host_seq_passed = host_seq_passed;
   f->device.host_seq_spin_us = spin_us;
   simple_mtx_init(&f->device.host_seq_mtx, mtx_plain);
   f->provider.base = (struct util_sync_provider) {
      .create = create,
      .destroy = destroy,
      .fd_to_handle = fd_to_handle,
      .handle_to_fd = handle_to_fd,
      .reset = mock_reset,
      .signal = mock_signal,
      .import_sync_file = mock_import_sync_file,
      .export_sync_file = mock_export_sync_file,
      .transfer = mock_transfer,
      .wait = binary_wait,
      .timeline_wait = timeline_wait,
      .query = query,
   };
   f->device.sync = &f->provider.base;
   f->type = vk_drm_syncobj_get_type_from_provider(&f->provider.base);
   require(f->type.wait_many && f->type.get_value, "mock type lacks waits");
   /* Building the type probes the kernel wait once */
   f->provider.kernel_waits = 0;

   f->timeline.base.type = &f->type;
   f->timeline.base.flags = VK_SYNC_IS_TIMELINE;
   require(f->type.init(&f->device, &f->timeline.base, 0) == VK_SUCCESS,
           "timeline init");
   f->binary.base.type = &f->type;
   require(f->type.init(&f->device, &f->binary.base, 0) == VK_SUCCESS,
           "binary init");

   gpu_seq = 0;
   gpu_seq_b = 0;
   gpu_seq_next = 0;
   gpu_seq_advance_after = 0;
   passed_calls = 0;
   passed_src = NULL;
   force_unknown = false;
   binary_wait_returns_etime = false;
   status_delay_ns = 0;
}

static VkResult
wait_one_timeout(struct fixture *f, struct vk_drm_syncobj *sobj,
                 uint64_t value, enum vk_sync_wait_flags flags,
                 uint64_t abs_timeout_ns)
{
   const struct vk_sync_wait wait = {
      .sync = &sobj->base,
      .stage_mask = ~0,
      .wait_value = value,
   };
   return f->type.wait_many(&f->device, 1, &wait, flags, abs_timeout_ns);
}

static VkResult
wait_one(struct fixture *f, struct vk_drm_syncobj *sobj, uint64_t value,
         enum vk_sync_wait_flags flags)
{
   return wait_one_timeout(f, sobj, value, flags, INT64_MAX);
}

static void
test_passed_sequence_skips_kernel(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 7, 5);
   gpu_seq = 7;

   require(wait_one(&f, &f.timeline, 5, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS,
           "wait result");
   require(f.provider.kernel_waits == 0, "passed sequence reached the kernel");
   require(passed_src == &queue_a, "wrong sequence source");
   require(wait_one(&f, &f.timeline, 3, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 0, "earlier point reached the kernel");
   printf("passed sequence skips the kernel: PASS\n");
}

static void
test_spin_sees_sequence_land(void)
{
   struct fixture f;
   fixture_init(&f, 1000000 /* 1 s budget, ends as soon as it lands */);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 9, 2);
   gpu_seq = 8;
   gpu_seq_next = 9;
   gpu_seq_advance_after = 50;

   require(wait_one(&f, &f.timeline, 2, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS,
           "wait result");
   require(f.provider.kernel_waits == 0, "spin fell back to the kernel");
   require(passed_calls >= 50, "spin did not poll");
   printf("spin sees the sequence land: PASS\n");
}

static void
test_spin_miss_falls_back_and_backs_off(void)
{
   struct fixture f;
   fixture_init(&f, 200);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 4, 1);
   gpu_seq = 3;

   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS,
           "wait result");
   require(f.provider.kernel_waits == 1, "miss did not fall back");
   require(p_atomic_read(&f.device.host_seq_spin_skip) == 0,
           "a single miss started the back-off");

   /* Polls and short timeouts are not misses */
   passed_calls = 0;
   require(wait_one_timeout(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE, 0) ==
           VK_SUCCESS && passed_calls == 1, "poll spun");
   require(wait_one_timeout(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE,
                            os_time_get_nano() + 20000) == VK_SUCCESS,
           "wait result");
   require(f.provider.kernel_waits == 3 &&
           p_atomic_read(&f.device.host_seq_spin_misses) == 1,
           "caller-bounded waits counted as misses");

   /* A second consecutive miss starts it */
   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 4, "second miss did not fall back");
   require(p_atomic_read(&f.device.host_seq_spin_skip) == 2,
           "second miss did not start the back-off");

   /* During the back-off the sequence is still checked once, no spin */
   passed_calls = 0;
   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS,
           "wait result");
   require(passed_calls == 1, "backed-off wait spun");
   require(f.provider.kernel_waits == 5, "backed-off wait skipped the kernel");

   gpu_seq = 4;
   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 5,
           "backed-off wait ignored a passed sequence");

   /* A spin that sees the sequence resets the back-off */
   p_atomic_set(&f.device.host_seq_spin_skip, 0);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 5, 2);
   gpu_seq_next = 5;
   gpu_seq_advance_after = passed_calls + 3;
   require(wait_one(&f, &f.timeline, 2, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 5, "spin hit fell back");
   require(p_atomic_read(&f.device.host_seq_spin_misses) == 0,
           "spin hit kept the miss count");
   printf("spin miss falls back and backs off: PASS\n");
}

static void
test_uncovered_waits_use_kernel(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 4, 6);
   gpu_seq = 4;

   /* A later point than the record covers */
   require(wait_one(&f, &f.timeline, 7, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 1, "uncovered point skipped the kernel");

   /* Binary syncs are never recorded */
   vk_drm_syncobj_set_host_seq(&f.device, &f.binary.base, &queue_a, 4, 1);
   require(f.binary.host_seq_src == NULL, "binary sync got a record");
   require(wait_one(&f, &f.binary, 0, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 2, "binary wait skipped the kernel");

   /* Wait-any uses host_seq when covered and passed; wait-pending stays kernel */
   require(wait_one(&f, &f.timeline, 6, VK_SYNC_WAIT_ANY) == VK_SUCCESS &&
           f.provider.kernel_waits == 2, "wait-any did not use host_seq");
   require(wait_one(&f, &f.timeline, 6, VK_SYNC_WAIT_PENDING) == VK_SUCCESS &&
           f.provider.kernel_waits == 3, "wait-pending skipped the kernel");

   /* An older signal never lowers the record */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_b, 9, 2);
   require(f.timeline.host_seq_value == 6 && f.timeline.host_seq_src == &queue_a,
           "older signal replaced the record");
   printf("uncovered waits use the kernel: PASS\n");
}

static void
test_get_value_reports_passed_sequence(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   f.provider.kernel_value = 3;
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 12, 5);

   uint64_t value = 0;
   gpu_seq = 11;
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value == 3, "unpassed sequence changed the value");
   gpu_seq = 12;
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value == 5, "passed sequence not reported");
   f.provider.kernel_value = 8;
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value == 8, "record lowered the kernel value");

   /* A newer record whose sequence has not passed must not take back a
    * point already reported while the kernel still lags.
    */
   f.provider.kernel_value = 3;
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 14, 9);
   gpu_seq = 13;
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value == 5, "newer record lowered a reported value");

   /* Same for a point a fast wait returned on */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 15, 10);
   gpu_seq = 15;
   require(wait_one(&f, &f.timeline, 7, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 0, "wait reached the kernel");
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 16, 11);
   require(f.type.get_value(&f.device, &f.timeline.base, &value) == VK_SUCCESS &&
           value >= 7, "value below a completed wait");
   printf("get_value reports the passed sequence: PASS\n");
}

static void
test_import_clears_record(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 2, 4);
   gpu_seq = 2;

   require(f.type.import_opaque_fd(&f.device, &f.timeline.base, 42) ==
           VK_SUCCESS, "import");
   require(f.timeline.host_seq_src == NULL, "import kept the record");
   require(wait_one(&f, &f.timeline, 4, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 1, "imported payload used a stale record");
   printf("import clears the record: PASS\n");
}

static void
test_export_and_shared_exclude_host_seq(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 5, 4);
   gpu_seq = 5;

   require(vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 4),
           "private timeline should report signaled");

   int fd = -1;
   require(f.type.export_opaque_fd(&f.device, &f.timeline.base, &fd) ==
           VK_SUCCESS, "export_opaque_fd");
   require(f.timeline.host_seq_src == NULL && f.timeline.host_seq_seen == 0,
           "export_opaque_fd kept host_seq record");
   vk_sync_add_flags(&f.timeline.base, VK_SYNC_IS_SHARED);

   /* Shared timelines must ignore set_host_seq and always hit the kernel. */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 6, 8);
   require(f.timeline.host_seq_src == NULL, "shared timeline got a record");
   require(!vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 4),
           "shared timeline used host_seq_is_signaled");
   require(wait_one(&f, &f.timeline, 4, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 1, "shared timeline skipped the kernel");

   f.provider.kernel_value = 2;
   uint64_t val = 0;
   require(f.type.get_value(&f.device, &f.timeline.base, &val) == VK_SUCCESS &&
           val == 2, "shared timeline altered get_value");
   printf("export and shared exclude host_seq: PASS\n");
}

static void
test_host_seq_seen_and_is_signaled(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 10, 5);
   gpu_seq = 9;
   require(!vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 5),
           "unpassed seq reported signaled");
   require(vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 0),
           "timeline value 0 must be signaled");
   require(!vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.binary.base, 0),
           "binary sync must not use host_seq_is_signaled");

   gpu_seq = 10;
   require(vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 5),
           "passed seq not reported signaled");

   /* A newer in-flight record on another queue replaces host_seq_src, but
    * waiting for an already-seen point must still skip spinning and the kernel.
    */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_b, 20, 9);
   passed_calls = 0;
   require(wait_one(&f, &f.timeline, 5, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 0 && passed_calls == 0,
           "already-seen point did not fast-path without polling");
   require(vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 5),
           "already-seen point failed is_signaled");
   require(!vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 9),
           "in-flight point reported signaled");
   printf("host_seq_seen and is_signaled: PASS\n");
}

static void
test_pipelined_ring_and_inexact_no_spin(void)
{
   struct fixture f;
   fixture_init(&f, 10000);

   /* Queue 16 pipelined submits on one timeline semaphore. */
   for (uint32_t i = 1; i <= 16; i++)
      vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 100 + i, i);

   /* Only submit 1 has completed: waiting on 1 must succeed immediately
    * without draining submits 2..16 or entering the kernel. */
   gpu_seq = 101;
   require(wait_one(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 0,
           "pipelined wait on point 1 did not use its own ring entry");
   require(vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 1),
           "pipelined is_signaled(1) failed");
   require(!vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.timeline.base, 2),
           "pipelined is_signaled(2) falsely passed");

   /* get_value should report point 4 once seq 104 completes, even while 5..16
    * are still in flight. */
   gpu_seq = 104;
   f.provider.kernel_value = 0;
   uint64_t val = 0;
   require(f.type.get_value(&f.device, &f.timeline.base, &val) == VK_SUCCESS &&
           val == 4, "pipelined get_value did not walk history ring");

   /* Waiting on an unrecorded intermediate point (between 16 and 20) when 20
    * has not completed yet must NOT spin waiting for 20; it falls straight
    * back to the kernel without consuming spin-miss budget. */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 120, 20);
   passed_calls = 0;
   require(wait_one(&f, &f.timeline, 18, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 1 && passed_calls == 1 &&
           f.device.host_seq_spin_misses == 0,
           "inexact wait spun on a newer pipelined submission");

   /* Once 20 has passed, the single non-spinning check still proves 18 done. */
   gpu_seq = 120;
   require(wait_one(&f, &f.timeline, 18, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 1,
           "passed newer point did not satisfy earlier wait without kernel");

   printf("pipelined ring and inexact no-spin: PASS\n");
}

static void
init_binary(struct fixture *f, struct vk_drm_syncobj *sobj,
            enum vk_sync_flags flags)
{
   memset(sobj, 0, sizeof(*sobj));
   sobj->base.type = &f->type;
   sobj->base.flags = flags;
   require(f->type.init(&f->device, &sobj->base, 0) == VK_SUCCESS,
           "binary init");
}

static VkResult
wait_many_timeout(struct fixture *f, uint32_t count,
                  const struct vk_sync_wait *waits,
                  enum vk_sync_wait_flags flags, uint64_t abs_timeout_ns)
{
   return f->type.wait_many(&f->device, count, waits, flags, abs_timeout_ns);
}

static void
test_binary_fence_poll_spin_and_reset(void)
{
   struct fixture f;
   fixture_init(&f, 100);
   f.device.host_seq_status = host_seq_status;

   uint64_t gen = vk_drm_syncobj_prepare_binary_host_seq(&f.device, &f.binary.base);
   require(gen != 0, "prepare binary returned 0");
   vk_drm_syncobj_set_binary_host_seq(&f.device, &f.binary.base, &queue_a, 10, gen);

   /* Before seq 10: timeout == 0 poll returns VK_TIMEOUT with 0 kernel waits. */
   gpu_seq = 9;
   require(wait_one_timeout(&f, &f.binary, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT &&
           f.provider.kernel_waits == 0,
           "binary poll did not return VK_TIMEOUT without kernel");
   require(vk_drm_syncobj_host_seq_query_sync(&f.device, &f.binary.base, 0) ==
              VK_HOST_SEQ_PENDING,
           "binary query_sync should be PENDING");
   require(!vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.binary.base, 0),
           "pending binary reported signaled");

   /* Short timeout (10 us) returns VK_TIMEOUT with 0 kernel waits & 0 spin misses. */
   require(wait_one_timeout(&f, &f.binary, 0, VK_SYNC_WAIT_COMPLETE,
                            os_time_get_absolute_timeout(10000)) == VK_TIMEOUT &&
           f.provider.kernel_waits == 0 &&
           p_atomic_read(&f.device.host_seq_spin_misses) == 0,
           "short binary timeout hit kernel or counted miss");

   /* Unknown status falls back to kernel (never silently returns VK_TIMEOUT). */
   force_unknown = true;
   binary_wait_returns_etime = true;
   require(wait_one_timeout(&f, &f.binary, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT &&
           f.provider.kernel_waits == 1,
           "unknown status did not fall back to kernel");
   force_unknown = false;
   binary_wait_returns_etime = false;
   status_delay_ns = 0;

   /* Spin sees completion land without kernel wait. */
   f.device.host_seq_spin_us = 10000;
   gpu_seq_next = 10;
   gpu_seq_advance_after = passed_calls + 4;
   require(wait_one(&f, &f.binary, 0, VK_SYNC_WAIT_COMPLETE) == VK_SUCCESS &&
           f.provider.kernel_waits == 1,
           "binary spin hit fell back to kernel");
   require(vk_drm_syncobj_host_seq_is_signaled(&f.device, &f.binary.base, 0),
           "passed binary not reported signaled");

   /* Instant poll returns VK_SUCCESS with 0 kernel waits. */
   require(wait_one_timeout(&f, &f.binary, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
           f.provider.kernel_waits == 1,
           "passed binary poll hit kernel");

   /* vkResetFences clears host_seq so post-reset poll NEVER returns falsely signaled
    * even though gpu_seq >= old seq 10! */
   require(f.type.reset(&f.device, &f.binary.base) == VK_SUCCESS, "reset");
   require(f.binary.host_seq_src == NULL, "reset kept host_seq_src");
   binary_wait_returns_etime = true;
   require(wait_one_timeout(&f, &f.binary, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT &&
           f.provider.kernel_waits == 2,
           "post-reset binary returned falsely signaled or skipped kernel");

   /* reset_many clears all fences. */
   struct vk_drm_syncobj b2;
   init_binary(&f, &b2, 0);
   gen = vk_drm_syncobj_prepare_binary_host_seq(&f.device, &f.binary.base);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &f.binary.base, &queue_a, 10, gen);
   uint64_t gen2 = vk_drm_syncobj_prepare_binary_host_seq(&f.device, &b2.base);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &b2.base, &queue_a, 10, gen2);
   struct vk_sync *reset_list[2] = { &f.binary.base, &b2.base };
   require(f.type.reset_many(&f.device, 2, reset_list) == VK_SUCCESS, "reset_many");
   require(f.binary.host_seq_src == NULL && b2.host_seq_src == NULL,
           "reset_many kept host_seq_src");

   /* Generation race: concurrent reset between prepare and set drops stale publish. */
   gen = vk_drm_syncobj_prepare_binary_host_seq(&f.device, &f.binary.base);
   require(f.type.reset(&f.device, &f.binary.base) == VK_SUCCESS, "concurrent reset");
   vk_drm_syncobj_set_binary_host_seq(&f.device, &f.binary.base, &queue_a, 10, gen);
   require(f.binary.host_seq_src == NULL,
           "stale publish survived concurrent reset");

   printf("binary fence poll, spin, reset, and gen race: PASS\n");
}

static void
test_binary_multi_fence_all_any_and_mixed(void)
{
   struct fixture f;
   fixture_init(&f, 0);
   f.device.host_seq_status = host_seq_status;

   struct vk_drm_syncobj f1, f2, f3, ext;
   init_binary(&f, &f1, 0);
   init_binary(&f, &f2, 0);
   init_binary(&f, &f3, 0);
   init_binary(&f, &ext, 0);

   /* f1 = queue_a@5, f2 = queue_a@10, f3 = queue_b@8, ext = uncovered */
   vk_drm_syncobj_set_binary_host_seq(&f.device, &f1.base, &queue_a, 5, 0);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &f2.base, &queue_a, 10, 0);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &f3.base, &queue_b, 8, 0);

   const struct vk_sync_wait same_q[2] = {
      { .sync = &f1.base }, { .sync = &f2.base },
   };
   gpu_seq = 4;
   require(wait_many_timeout(&f, 2, same_q, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT &&
           wait_many_timeout(&f, 2, same_q, VK_SYNC_WAIT_ANY, 0) == VK_TIMEOUT &&
           f.provider.kernel_waits == 0,
           "same-queue all/any pending hit kernel");

   /* seq 7: f1 passed, f2 still pending -> WAIT_ANY succeeds, WAIT_ALL times out. */
   gpu_seq = 7;
   require(wait_many_timeout(&f, 2, same_q, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT &&
           wait_many_timeout(&f, 2, same_q, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS &&
           f.provider.kernel_waits == 0,
           "same-queue partial completion failed");

   gpu_seq = 10;
   require(wait_many_timeout(&f, 2, same_q, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
           f.provider.kernel_waits == 0,
           "same-queue all passed hit kernel");

   /* Multi-queue f1 (q_a@5) + f3 (q_b@8). */
   const struct vk_sync_wait multi_q[2] = {
      { .sync = &f1.base }, { .sync = &f3.base },
   };
   gpu_seq = 5;
   gpu_seq_b = 7;
   require(wait_many_timeout(&f, 2, multi_q, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT &&
           wait_many_timeout(&f, 2, multi_q, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS &&
           f.provider.kernel_waits == 0,
           "multi-queue partial completion failed");
   gpu_seq_b = 8;
   require(wait_many_timeout(&f, 2, multi_q, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
           f.provider.kernel_waits == 0,
           "multi-queue all passed hit kernel");

   /* Mixed host_seq (f2 = q_a@10) + uncovered (ext): */
   const struct vk_sync_wait mixed[2] = {
      { .sync = &f2.base }, { .sync = &ext.base },
   };
   gpu_seq = 9;
   /* Mixed WAIT_ALL poll with covered fence PENDING -> VK_TIMEOUT (0 kernel)! */
   require(wait_many_timeout(&f, 2, mixed, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT &&
           f.provider.kernel_waits == 0,
           "mixed WAIT_ALL poll with pending fence hit kernel");
   /* Mixed WAIT_ANY with covered fence PENDING -> MUST hit kernel for ext! */
   require(wait_many_timeout(&f, 2, mixed, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS &&
           f.provider.kernel_waits == 1,
           "mixed WAIT_ANY pending skipped kernel");
   /* Mixed WAIT_ANY with covered fence PASSED -> VK_SUCCESS (0 new kernel)! */
   gpu_seq = 10;
   require(wait_many_timeout(&f, 2, mixed, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS &&
           f.provider.kernel_waits == 1,
           "mixed WAIT_ANY passed hit kernel");
   /* Mixed WAIT_ALL with covered fence PASSED -> MUST hit kernel for ext! */
   require(wait_many_timeout(&f, 2, mixed, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
           f.provider.kernel_waits == 2,
           "mixed WAIT_ALL passed skipped kernel");

   /* WAIT_ANY over two timelines must only advance host_seq_seen on the passed one. */
   struct vk_drm_syncobj tl_a, tl_b;
   memset(&tl_a, 0, sizeof(tl_a));
   memset(&tl_b, 0, sizeof(tl_b));
   tl_a.base.type = &f.type;
   tl_a.base.flags = VK_SYNC_IS_TIMELINE;
   tl_b.base.type = &f.type;
   tl_b.base.flags = VK_SYNC_IS_TIMELINE;
   require(f.type.init(&f.device, &tl_a.base, 0) == VK_SUCCESS &&
           f.type.init(&f.device, &tl_b.base, 0) == VK_SUCCESS, "tl init");
   vk_drm_syncobj_set_host_seq(&f.device, &tl_a.base, &queue_a, 5, 10);
   vk_drm_syncobj_set_host_seq(&f.device, &tl_b.base, &queue_b, 20, 30);
   gpu_seq = 5;
   gpu_seq_b = 1;
   const struct vk_sync_wait tl_any[2] = {
      { .sync = &tl_a.base, .wait_value = 10 },
      { .sync = &tl_b.base, .wait_value = 30 },
   };
   require(wait_many_timeout(&f, 2, tl_any, VK_SYNC_WAIT_ANY, INT64_MAX) == VK_SUCCESS &&
           f.provider.kernel_waits == 2,
           "timeline WAIT_ANY hit kernel");
   require(tl_a.host_seq_seen == 10 && tl_b.host_seq_seen == 0,
           "timeline WAIT_ANY corrupted unpassed timeline host_seq_seen");

   printf("binary multi-fence WAIT_ALL, WAIT_ANY, and mixed: PASS\n");
}

static void
test_binary_invalidation_paths(void)
{
   struct fixture f;
   fixture_init(&f, 0);
   f.device.host_seq_status = host_seq_status;

   struct vk_drm_syncobj dst, src;
   init_binary(&f, &dst, 0);
   init_binary(&f, &src, 0);

   /* 1. CPU signal clears host_seq and invalidates pending gen. */
   uint64_t g = vk_drm_syncobj_prepare_binary_host_seq(&f.device, &src.base);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, g);
   require(f.type.signal(&f.device, &src.base, 0) == VK_SUCCESS &&
           src.host_seq_src == NULL, "CPU signal kept host_seq");
   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, g);
   require(src.host_seq_src == NULL, "CPU signal did not bump gen");

   /* 2. signal_many clears binary host_seq. */
   g = vk_drm_syncobj_prepare_binary_host_seq(&f.device, &src.base);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, g);
   const struct vk_sync_signal sig = { .sync = &src.base, .signal_value = 0 };
   require(f.type.signal_many(&f.device, 1, &sig) == VK_SUCCESS &&
           src.host_seq_src == NULL, "signal_many kept host_seq");

   /* 3. move clears both dst and src host_seq. */
   vk_drm_syncobj_set_binary_host_seq(&f.device, &dst.base, &queue_a, 10, 0);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, 0);
   require(f.type.move(&f.device, &dst.base, &src.base) == VK_SUCCESS &&
           dst.host_seq_src == NULL && src.host_seq_src == NULL,
           "move kept host_seq");

   /* 4. import/export opaque_fd and sync_file clear host_seq. */
   int fd = -1;
   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, 0);
   require(f.type.export_sync_file(&f.device, &src.base, &fd) == VK_SUCCESS &&
           src.host_seq_src == NULL, "export_sync_file kept host_seq");

   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, 0);
   require(f.type.import_sync_file(&f.device, &src.base, 5) == VK_SUCCESS &&
           src.host_seq_src == NULL, "import_sync_file kept host_seq");

   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, 0);
   require(f.type.export_opaque_fd(&f.device, &src.base, &fd) == VK_SUCCESS &&
           src.host_seq_src == NULL, "export_opaque_fd kept host_seq");

   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, 0);
   require(f.type.import_opaque_fd(&f.device, &src.base, 5) == VK_SUCCESS &&
           src.host_seq_src == NULL, "import_opaque_fd kept host_seq");

   /* 5. Shared binary fence ignores prepare and set. */
   vk_sync_add_flags(&src.base, VK_SYNC_IS_SHARED);
   require(vk_drm_syncobj_prepare_binary_host_seq(&f.device, &src.base) == 0,
           "shared binary prepare returned non-zero");
   vk_drm_syncobj_set_binary_host_seq(&f.device, &src.base, &queue_a, 10, 0);
   require(src.host_seq_src == NULL, "shared binary accepted set_binary_host_seq");

   /* 6. Binary semaphore wait consume (clear_binary_host_seq) clears & bumps gen. */
   g = vk_drm_syncobj_prepare_binary_host_seq(&f.device, &dst.base);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &dst.base, &queue_a, 10, g);
   vk_drm_syncobj_clear_binary_host_seq(&f.device, &dst.base);
   require(dst.host_seq_src == NULL, "clear_binary_host_seq kept host_seq");
   vk_drm_syncobj_set_binary_host_seq(&f.device, &dst.base, &queue_a, 10, g);
   require(dst.host_seq_src == NULL, "clear_binary_host_seq did not bump gen");

   printf("binary invalidation paths: PASS\n");
}

struct delayed_signal_ctx {
   uint32_t *seq_ptr;
   uint32_t target;
   uint32_t delay_ns;
};

static int
delayed_signal_thread(void *arg)
{
   struct delayed_signal_ctx *c = arg;
   struct timespec ts = { .tv_sec = 0, .tv_nsec = (long)c->delay_ns };
   thrd_sleep(&ts, NULL);
   __atomic_store_n(c->seq_ptr, c->target, __ATOMIC_RELEASE);
   return 0;
}

static void
test_contrasting_spin_workloads(void)
{
   struct fixture f;
   fixture_init(&f, 200);
   f.device.host_seq_status = host_seq_status;

   /* (a) Immediate-ready wait: 0 spins (1 status eval, 0 kernel waits). */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 10, 1);
   __atomic_store_n(&gpu_seq, 10, __ATOMIC_RELEASE);
   passed_calls = 0;
   require(wait_one_timeout(&f, &f.timeline, 1, VK_SYNC_WAIT_COMPLETE,
                            OS_TIMEOUT_INFINITE) == VK_SUCCESS &&
           passed_calls == 1 && f.provider.kernel_waits == 0,
           "immediate-ready infinite wait spun or hit kernel");

   /* (b) Short wait (~30 us signal from another thread) with OS_TIMEOUT_INFINITE. */
   f.device.host_seq_spin_us = 20000; /* 20 ms budget for deterministic CI wake */
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 11, 2);
   struct delayed_signal_ctx sig = {
      .seq_ptr = &gpu_seq,
      .target = 11,
      .delay_ns = 30000,
   };
   thrd_t thr;
   require(thrd_create(&thr, delayed_signal_thread, &sig) == thrd_success,
           "thrd_create short wait");
   require(wait_one_timeout(&f, &f.timeline, 2, VK_SYNC_WAIT_COMPLETE,
                            OS_TIMEOUT_INFINITE) == VK_SUCCESS,
           "short wait failed");
   require(thrd_join(thr, NULL) == thrd_success, "thrd_join short wait");
   require(f.provider.kernel_waits == 0 &&
           p_atomic_read(&f.device.host_seq_spin_misses) == 0,
           "short wait hit kernel or recorded miss");

   /* (c) Long wait exceeding host_seq_spin_us with OS_TIMEOUT_INFINITE:
    * falls back cleanly without gross overshoot and triggers backoff on 2nd miss. */
   f.device.host_seq_spin_us = 200;
   vk_drm_syncobj_set_host_seq(&f.device, &f.timeline.base, &queue_a, 12, 3);
   int64_t t0 = os_time_get_nano();
   require(wait_one_timeout(&f, &f.timeline, 3, VK_SYNC_WAIT_COMPLETE,
                            OS_TIMEOUT_INFINITE) == VK_SUCCESS,
           "long wait miss 1 failed");
   int64_t dt1 = os_time_get_nano() - t0;
   require(f.provider.kernel_waits == 1 && dt1 >= 150000 && dt1 < 500000000,
           "long wait miss 1 duration out of bounds");
   require(wait_one_timeout(&f, &f.timeline, 3, VK_SYNC_WAIT_COMPLETE,
                            OS_TIMEOUT_INFINITE) == VK_SUCCESS,
           "long wait miss 2 failed");
   require(f.provider.kernel_waits == 2 &&
           p_atomic_read(&f.device.host_seq_spin_skip) == 2,
           "long wait miss 2 did not engage backoff");

   /* Backed-off OS_TIMEOUT_INFINITE wait skips spin with single eval. */
   passed_calls = 0;
   require(wait_one_timeout(&f, &f.timeline, 3, VK_SYNC_WAIT_COMPLETE,
                            OS_TIMEOUT_INFINITE) == VK_SUCCESS &&
           passed_calls == 1 && f.provider.kernel_waits == 3,
           "backed-off infinite wait spun");

   /* (d) Contrasting slow-callback test: status takes ~25 us per call and
    * finite timeout is 60 us. Adaptive batching must NOT batch 16x and
    * overshoot to 400+ us; it must stop within a few iterations. */
   p_atomic_set(&f.device.host_seq_spin_skip, 0);
   p_atomic_set(&f.device.host_seq_spin_misses, 0);
   f.device.host_seq_spin_us = 10000;
   struct vk_drm_syncobj b_slow;
   init_binary(&f, &b_slow, 0);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &b_slow.base, &queue_a, 99, 0);
   status_delay_ns = 25000; /* 25 us per eval */
   passed_calls = 0;
   const uint64_t slow_deadline = os_time_get_absolute_timeout(60000); /* 60 us */
   require(wait_one_timeout(&f, &b_slow, 0, VK_SYNC_WAIT_COMPLETE,
                            slow_deadline) == VK_TIMEOUT,
           "slow callback finite timeout did not time out");
   /* Initial check (1) + at most a few loop checks (far below 16x batch) + final check. */
   require(passed_calls <= 6,
           "slow callback overshot due to uncalibrated clock batching");
   require(f.provider.kernel_waits == 3 &&
           p_atomic_read(&f.device.host_seq_spin_misses) == 0,
           "slow callback finite timeout hit kernel or counted miss");
   status_delay_ns = 0;

   /* (e) Already-expired finite timeout: 0 spins, returns VK_TIMEOUT without miss. */
   passed_calls = 0;
   require(wait_one_timeout(&f, &b_slow, 0, VK_SYNC_WAIT_COMPLETE, 1) ==
           VK_TIMEOUT && passed_calls == 1 &&
           p_atomic_read(&f.device.host_seq_spin_misses) == 0,
           "already-expired binary wait spun or counted miss");

   /* (f) Multi-syncobj WAIT_ALL and WAIT_ANY with OS_TIMEOUT_INFINITE. */
   struct vk_drm_syncobj b1, b2;
   init_binary(&f, &b1, 0);
   init_binary(&f, &b2, 0);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &b1.base, &queue_a, 20, 0);
   vk_drm_syncobj_set_binary_host_seq(&f.device, &b2.base, &queue_b, 30, 0);
   const struct vk_sync_wait both[2] = {
      { .sync = &b1.base }, { .sync = &b2.base },
   };
   __atomic_store_n(&gpu_seq, 20, __ATOMIC_RELEASE);
   __atomic_store_n(&gpu_seq_b, 29, __ATOMIC_RELEASE);
   require(wait_many_timeout(&f, 2, both, VK_SYNC_WAIT_ANY,
                             OS_TIMEOUT_INFINITE) == VK_SUCCESS &&
           f.provider.kernel_waits == 3,
           "multi-syncobj WAIT_ANY infinite hit kernel");

   f.device.host_seq_spin_us = 20000;
   struct delayed_signal_ctx sig_b = {
      .seq_ptr = &gpu_seq_b,
      .target = 30,
      .delay_ns = 30000,
   };
   require(thrd_create(&thr, delayed_signal_thread, &sig_b) == thrd_success,
           "thrd_create multi WAIT_ALL");
   require(wait_many_timeout(&f, 2, both, VK_SYNC_WAIT_COMPLETE,
                             OS_TIMEOUT_INFINITE) == VK_SUCCESS,
           "multi-syncobj WAIT_ALL infinite failed");
   require(thrd_join(thr, NULL) == thrd_success, "thrd_join multi WAIT_ALL");
   require(f.provider.kernel_waits == 3,
           "multi-syncobj WAIT_ALL infinite hit kernel");

   printf("contrasting spin workloads: PASS\n");
}

int
main(void)
{
   test_passed_sequence_skips_kernel();
   test_spin_sees_sequence_land();
   test_spin_miss_falls_back_and_backs_off();
   test_uncovered_waits_use_kernel();
   test_get_value_reports_passed_sequence();
   test_import_clears_record();
   test_export_and_shared_exclude_host_seq();
   test_host_seq_seen_and_is_signaled();
   test_pipelined_ring_and_inexact_no_spin();
   test_binary_fence_poll_spin_and_reset();
   test_binary_multi_fence_all_any_and_mixed();
   test_binary_invalidation_paths();
   test_contrasting_spin_workloads();
   return EXIT_SUCCESS;
}
