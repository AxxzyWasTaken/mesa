/*
 * Copyright © 2021 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "vk_drm_syncobj.h"

#include <sched.h>
#include <xf86drm.h>

#include "drm-uapi/drm.h"

#include "util/libsync.h"
#include "util/os_time.h"
#include "util/u_sync_provider.h"

#include "vk_device.h"
#include "vk_log.h"
#include "vk_physical_device.h"
#include "vk_util.h"

static struct vk_drm_syncobj *
to_drm_syncobj(struct vk_sync *sync)
{
   assert(vk_sync_type_is_drm_syncobj(sync->type));
   return container_of(sync, struct vk_drm_syncobj, base);
}

static VkResult
vk_drm_syncobj_init(struct vk_device *device,
                    struct vk_sync *sync,
                    uint64_t initial_value)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   sobj->host_seq_src = NULL;
   sobj->host_seq_value = 0;
   sobj->host_seq_seen = 0;
   sobj->host_seq_gen = 0;
   sobj->host_seq = 0;
   sobj->host_seq_hist_head = 0;
   sobj->host_seq_hist_count = 0;

   uint32_t flags = 0;
   if (!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE) && initial_value)
      flags |= DRM_SYNCOBJ_CREATE_SIGNALED;

   int err = device->sync->create(device->sync, flags, &sobj->syncobj);
   if (err < 0) {
      return vk_errorf(device, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "DRM_IOCTL_SYNCOBJ_CREATE failed: %m");
   }

   if ((vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE) && initial_value) {
      err = device->sync->timeline_signal(device->sync, &sobj->syncobj,
                                          &initial_value, 1);
      if (err < 0) {
         vk_drm_syncobj_finish(device, sync);
         return vk_errorf(device, VK_ERROR_OUT_OF_HOST_MEMORY,
                          "DRM_IOCTL_SYNCOBJ_CREATE failed: %m");
      }
   }

   return VK_SUCCESS;
}

void
vk_drm_syncobj_finish(struct vk_device *device,
                      struct vk_sync *sync)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   ASSERTED int err = device->sync->destroy(device->sync, sobj->syncobj);
   assert(err == 0);
}

static void
vk_drm_syncobj_clear_host_seq(struct vk_device *device,
                              struct vk_drm_syncobj *sobj);

static VkResult
vk_drm_syncobj_signal(struct vk_device *device,
                      struct vk_sync *sync,
                      uint64_t value)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   int err;
   if (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE) {
      err = device->sync->timeline_signal(device->sync, &sobj->syncobj, &value, 1);
   } else {
      vk_drm_syncobj_clear_host_seq(device, sobj);
      err = device->sync->signal(device->sync, &sobj->syncobj, 1);
   }
   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_SIGNAL failed: %m");
   }

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_signal_many(struct vk_device *device,
                           uint32_t signal_count,
                           const struct vk_sync_signal *signals)
{
   if (signal_count == 0)
      return VK_SUCCESS;

   STACK_ARRAY(uint32_t, timeline_handles, signal_count);
   STACK_ARRAY(uint32_t, binary_handles, signal_count);
   STACK_ARRAY(uint64_t, timeline_values, signal_count);
   uint32_t timeline_count = 0, binary_count = 0;

   for (uint32_t i = 0; i < signal_count; i++) {
      struct vk_drm_syncobj *signal_sobj = to_drm_syncobj(signals[i].sync);

      if (vk_sync_get_flags(&signal_sobj->base) & VK_SYNC_IS_TIMELINE) {
         timeline_handles[timeline_count] = signal_sobj->syncobj;
         timeline_values[timeline_count] = signals[i].signal_value;
         timeline_count++;
      } else {
         vk_drm_syncobj_clear_host_seq(device, signal_sobj);
         binary_handles[binary_count] = signal_sobj->syncobj;
         binary_count++;
      }
   }

   int err = 0;
   if (timeline_count > 0) {
      err =  device->sync->timeline_signal(device->sync, timeline_handles,
                                           timeline_values, timeline_count);
   }
   if (binary_count > 0) {
      err |= device->sync->signal(device->sync, binary_handles,
                                  binary_count);
   }

   STACK_ARRAY_FINISH(timeline_handles);
   STACK_ARRAY_FINISH(binary_handles);
   STACK_ARRAY_FINISH(timeline_values);

   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_SIGNAL failed: %m");
   }

   return VK_SUCCESS;
}

/* Spins that keep running out of budget back off: after the second
 * consecutive miss the next 2 waits skip the spin, then 4, 8, ... up to
 * this many (they still check the sequence once), so long GPU jobs don't
 * burn a CPU core.  A spin that sees the sequence resets the back-off.
 */
#define VK_DRM_SYNCOBJ_HOST_SEQ_MAX_SKIP 64

/* Upper bound on distinct sequence sources (queues) in one fast wait */
#define VK_DRM_SYNCOBJ_HOST_SEQ_MAX_SRCS 8

static inline bool
vk_device_has_host_seq(const struct vk_device *device)
{
   return device->host_seq_passed != NULL || device->host_seq_status != NULL;
}

static inline enum vk_host_seq_status
vk_device_query_host_seq(struct vk_device *device, const void *src, uint32_t seq)
{
   if (device->host_seq_status != NULL)
      return device->host_seq_status(device, src, seq);
   return device->host_seq_passed(device, src, seq) ?
          VK_HOST_SEQ_PASSED : VK_HOST_SEQ_PENDING;
}

/* Batch clock reads inside the host_seq spin loop once iteration 1 measures
 * single-poll latency, scaling the power-of-2 batch factor to target ~2 us
 * deadline overshoot (sub-microsecond for fast polls).
 * On aarch64 the architectural virtual counter (cntvct_el0) removes vDSO calls
 * from the spin loop entirely, with a periodic CLOCK_MONOTONIC sanity check.
 */
#define HOST_SEQ_SPIN_BATCH_OS_TIME 16u
#define HOST_SEQ_SPIN_BATCH_CNTVCT  8u
#define HOST_SEQ_SPIN_BATCH_BUDGET_NS 2000ull

static inline void
host_seq_cpu_pause(void)
{
#if defined(__aarch64__)
   /* On Apple Silicon and most single-threaded ARM64 cores, `yield` is a
    * 1-cycle NOP. `isb` pauses the pipeline (~10-15 ns on Apple Silicon)
    * without burning execution/bus ports or trapping in EL0. */
   __asm__ volatile("isb" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
   __asm__ volatile("pause" ::: "memory");
#endif
}

#if defined(__aarch64__)
static inline uint64_t
host_seq_read_cntfrq(void)
{
   uint64_t freq;
   __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
   return freq;
}

static inline uint64_t
host_seq_read_cntvct(void)
{
   uint64_t cnt;
   __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(cnt) :: "memory");
   return cnt;
}
#endif

struct host_seq_spin_clock {
   uint64_t start;
   uint64_t limit;        /* elapsed ticks (cntvct) or absolute deadline (ns) */
   uint64_t batch_budget; /* max batch overshoot window in ticks or ns */
#if defined(__aarch64__)
   uint64_t os_deadline_ns; /* lazy CLOCK_MONOTONIC fallback guard for cntvct */
#endif
   uint32_t batch_mask;
   bool use_cntvct;
};

static inline void
host_seq_spin_clock_init(struct host_seq_spin_clock *clk,
                         bool has_now_ns, uint64_t now_ns, uint64_t wait_ns)
{
#if defined(__aarch64__)
   const uint64_t freq = host_seq_read_cntfrq();
   if (likely(freq >= 1000000ull && freq <= 10000000000ull)) {
      clk->use_cntvct = true;
      clk->start = host_seq_read_cntvct();
      /* ceil(wait_ns * freq / 1e9) without 64-bit overflow */
      clk->limit = (uint64_t)(((__uint128_t)wait_ns * freq + 999999999ull) /
                              1000000000ull);
      clk->batch_budget =
         (uint64_t)(((__uint128_t)HOST_SEQ_SPIN_BATCH_BUDGET_NS * freq) /
                    1000000000ull);
      if (clk->batch_budget == 0)
         clk->batch_budget = 1;
      clk->os_deadline_ns =
         has_now_ns
            ? ((UINT64_MAX - now_ns < wait_ns) ? UINT64_MAX : now_ns + wait_ns)
            : 0;
      clk->batch_mask = 0;
      return;
   }
#endif

   if (!has_now_ns)
      now_ns = (uint64_t)os_time_get_nano();

   clk->use_cntvct = false;
   clk->start = now_ns;
   clk->limit = (UINT64_MAX - now_ns < wait_ns) ? UINT64_MAX : now_ns + wait_ns;
   clk->batch_budget = HOST_SEQ_SPIN_BATCH_BUDGET_NS;
#if defined(__aarch64__)
   clk->os_deadline_ns = clk->limit;
#endif
   clk->batch_mask = 0;
}

static inline bool
host_seq_spin_clock_expired(struct host_seq_spin_clock *clk,
                            uint32_t iter, uint64_t wait_ns)
{
   if ((iter & clk->batch_mask) != 0)
      return false;

   uint64_t elapsed;
   bool expired;
#if defined(__aarch64__)
   if (clk->use_cntvct) {
      elapsed = host_seq_read_cntvct() - clk->start;
      expired = elapsed >= clk->limit;
      /* Periodically cross-check CLOCK_MONOTONIC on long spins so a broken or
       * misreported cntfrq_el0 cannot spin past the budget. */
      if (!expired && unlikely((iter & 255u) == 0)) {
         const uint64_t cur = (uint64_t)os_time_get_nano();
         if (clk->os_deadline_ns == 0) {
            clk->os_deadline_ns =
               (UINT64_MAX - cur < wait_ns) ? UINT64_MAX : cur + wait_ns;
         } else if (cur >= clk->os_deadline_ns) {
            expired = true;
         }
      }
   } else
#endif
   {
      const uint64_t cur = (uint64_t)os_time_get_nano();
      elapsed = cur - clk->start;
      expired = cur >= clk->limit;
   }

   if (expired)
      return true;

   /* After the first iteration, choose the largest power-of-2 batch whose
    * estimated duration fits within batch_budget (~2 us target), and only when
    * the total budget is large enough that batching cannot materially overshoot. */
   if (unlikely(iter == 1) &&
       wait_ns >= 8ull * HOST_SEQ_SPIN_BATCH_BUDGET_NS) {
      uint32_t batch = clk->use_cntvct ? HOST_SEQ_SPIN_BATCH_CNTVCT
                                       : HOST_SEQ_SPIN_BATCH_OS_TIME;
      while (batch > 1u && elapsed > clk->batch_budget / batch)
         batch >>= 1;
      clk->batch_mask = batch - 1u;
   }
   return false;
}

static inline void
vk_drm_syncobj_clear_host_seq_locked(struct vk_drm_syncobj *sobj)
{
   sobj->host_seq_src = NULL;
   sobj->host_seq_value = 0;
   sobj->host_seq_seen = 0;
   sobj->host_seq = 0;
   sobj->host_seq_hist_head = 0;
   sobj->host_seq_hist_count = 0;
   sobj->host_seq_gen++;
   if (unlikely(sobj->host_seq_gen == 0))
      sobj->host_seq_gen = 1;
}

static void
vk_drm_syncobj_clear_host_seq(struct vk_device *device,
                              struct vk_drm_syncobj *sobj)
{
   simple_mtx_lock(&device->host_seq_mtx);
   vk_drm_syncobj_clear_host_seq_locked(sobj);
   simple_mtx_unlock(&device->host_seq_mtx);
}

/** Records that timeline \p sync reaches \p value once host-visible
 * sequence \p seq of \p src has passed (see vk_device::host_seq_passed).
 *
 * Call it after the submit that signals \p value is queued.  Binary syncs
 * and non-syncobj syncs are ignored; binary syncs use
 * vk_drm_syncobj_prepare_binary_host_seq() /
 * vk_drm_syncobj_set_binary_host_seq().
 */
void
vk_drm_syncobj_set_host_seq(struct vk_device *device, struct vk_sync *sync,
                            const void *src, uint32_t seq, uint64_t value)
{
   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   if (!vk_sync_type_is_drm_syncobj(sync->type) ||
       !(flags & VK_SYNC_IS_TIMELINE) ||
       (flags & VK_SYNC_IS_SHARED))
      return;

   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   simple_mtx_lock(&device->host_seq_mtx);
   if (sobj->host_seq_src == NULL || value >= sobj->host_seq_value) {
      sobj->host_seq_src = src;
      sobj->host_seq_value = value;
      sobj->host_seq = seq;
      if (src != NULL) {
         if (sobj->host_seq_hist_count > 0) {
            uint8_t last = (sobj->host_seq_hist_head +
                            sobj->host_seq_hist_count - 1) %
                           VK_DRM_SYNCOBJ_HOST_SEQ_HIST;
            if (sobj->host_seq_hist[last].value == value) {
               sobj->host_seq_hist[last].src = src;
               sobj->host_seq_hist[last].seq = seq;
            } else if (sobj->host_seq_hist_count < VK_DRM_SYNCOBJ_HOST_SEQ_HIST) {
               uint8_t idx = (sobj->host_seq_hist_head +
                              sobj->host_seq_hist_count) %
                             VK_DRM_SYNCOBJ_HOST_SEQ_HIST;
               sobj->host_seq_hist[idx] = (struct vk_drm_syncobj_host_seq_entry) {
                  .src = src, .value = value, .seq = seq,
               };
               sobj->host_seq_hist_count++;
            } else {
               uint8_t idx = sobj->host_seq_hist_head;
               sobj->host_seq_hist[idx] = (struct vk_drm_syncobj_host_seq_entry) {
                  .src = src, .value = value, .seq = seq,
               };
               sobj->host_seq_hist_head =
                  (sobj->host_seq_hist_head + 1) % VK_DRM_SYNCOBJ_HOST_SEQ_HIST;
            }
         } else {
            sobj->host_seq_hist_head = 0;
            sobj->host_seq_hist_count = 1;
            sobj->host_seq_hist[0] = (struct vk_drm_syncobj_host_seq_entry) {
               .src = src, .value = value, .seq = seq,
            };
         }
      } else {
         sobj->host_seq_hist_head = 0;
         sobj->host_seq_hist_count = 0;
      }
   }
   simple_mtx_unlock(&device->host_seq_mtx);
}

uint64_t
vk_drm_syncobj_prepare_binary_host_seq(struct vk_device *device,
                                       struct vk_sync *sync)
{
   if (sync == NULL || !vk_sync_type_is_drm_syncobj(sync->type))
      return 0;

   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   if (flags & VK_SYNC_IS_TIMELINE)
      return 0;

   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   simple_mtx_lock(&device->host_seq_mtx);
   vk_drm_syncobj_clear_host_seq_locked(sobj);
   const uint64_t gen =
      (vk_sync_get_flags(sync) & VK_SYNC_IS_SHARED) ? 0 : sobj->host_seq_gen;
   simple_mtx_unlock(&device->host_seq_mtx);
   return gen;
}

void
vk_drm_syncobj_set_binary_host_seq(struct vk_device *device,
                                   struct vk_sync *sync,
                                   const void *src, uint32_t seq,
                                   uint64_t expected_gen)
{
   if (sync == NULL || !vk_sync_type_is_drm_syncobj(sync->type))
      return;

   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   if ((flags & VK_SYNC_IS_TIMELINE) || (flags & VK_SYNC_IS_SHARED))
      return;

   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   simple_mtx_lock(&device->host_seq_mtx);
   if (!(vk_sync_get_flags(sync) & VK_SYNC_IS_SHARED) &&
       (expected_gen == 0 || sobj->host_seq_gen == expected_gen)) {
      sobj->host_seq_src = src;
      sobj->host_seq_value = 0;
      sobj->host_seq_seen = 0;
      sobj->host_seq = seq;
      sobj->host_seq_hist_head = 0;
      sobj->host_seq_hist_count = 0;
   }
   simple_mtx_unlock(&device->host_seq_mtx);
}

void
vk_drm_syncobj_clear_binary_host_seq(struct vk_device *device,
                                     struct vk_sync *sync)
{
   if (sync == NULL || !vk_sync_type_is_drm_syncobj(sync->type))
      return;

   if (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE)
      return;

   vk_drm_syncobj_clear_host_seq(device, to_drm_syncobj(sync));
}

struct host_seq_target {
   const void *src;
   uint32_t seq;
};

static enum vk_host_seq_status
host_seq_eval_all(struct vk_device *device,
                  const struct host_seq_target *targets, uint32_t count)
{
   enum vk_host_seq_status agg = VK_HOST_SEQ_PASSED;

   for (uint32_t i = 0; i < count; i++) {
      enum vk_host_seq_status st =
         vk_device_query_host_seq(device, targets[i].src, targets[i].seq);
      if (st == VK_HOST_SEQ_UNKNOWN)
         return VK_HOST_SEQ_UNKNOWN;
      if (st == VK_HOST_SEQ_PENDING)
         agg = VK_HOST_SEQ_PENDING;
   }
   return agg;
}

static enum vk_host_seq_status
host_seq_eval_any(struct vk_device *device,
                  const struct host_seq_target *targets, uint32_t count,
                  uint32_t *passed_idx_out)
{
   bool any_unknown = false;

   for (uint32_t i = 0; i < count; i++) {
      enum vk_host_seq_status st =
         vk_device_query_host_seq(device, targets[i].src, targets[i].seq);
      if (st == VK_HOST_SEQ_PASSED) {
         *passed_idx_out = i;
         return VK_HOST_SEQ_PASSED;
      }
      if (st == VK_HOST_SEQ_UNKNOWN)
         any_unknown = true;
   }
   return any_unknown ? VK_HOST_SEQ_UNKNOWN : VK_HOST_SEQ_PENDING;
}

/* Every wait has been proven complete through the records: remember the
 * timeline points so a later value query never reports less, even once newer
 * records replace these and the kernel has not caught up yet.
 */
static void
host_seq_note_waits(struct vk_device *device, uint32_t wait_count,
                    const struct vk_sync_wait *waits)
{
   simple_mtx_lock(&device->host_seq_mtx);
   for (uint32_t i = 0; i < wait_count; i++) {
      if (!(vk_sync_get_flags(waits[i].sync) & VK_SYNC_IS_TIMELINE))
         continue;
      struct vk_drm_syncobj *sobj = to_drm_syncobj(waits[i].sync);
      sobj->host_seq_seen = MAX2(sobj->host_seq_seen, waits[i].wait_value);
   }
   simple_mtx_unlock(&device->host_seq_mtx);
}

static void
host_seq_note_wait_any(struct vk_device *device, uint32_t wait_count,
                       const struct vk_sync_wait *waits,
                       const void *passed_src, uint32_t passed_seq)
{
   simple_mtx_lock(&device->host_seq_mtx);
   for (uint32_t i = 0; i < wait_count; i++) {
      const enum vk_sync_flags flags = vk_sync_get_flags(waits[i].sync);
      if (!(flags & VK_SYNC_IS_TIMELINE) || (flags & VK_SYNC_IS_SHARED) ||
          waits[i].wait_value == 0)
         continue;

      struct vk_drm_syncobj *sobj = to_drm_syncobj(waits[i].sync);
      if (waits[i].wait_value <= sobj->host_seq_seen ||
          sobj->host_seq_src == NULL ||
          waits[i].wait_value > sobj->host_seq_value)
         continue;

      const void *entry_src = sobj->host_seq_src;
      uint32_t entry_seq = sobj->host_seq;
      for (uint8_t h = 0; h < sobj->host_seq_hist_count; h++) {
         uint8_t idx = (sobj->host_seq_hist_head + h) %
                       VK_DRM_SYNCOBJ_HOST_SEQ_HIST;
         if (sobj->host_seq_hist[idx].value >= waits[i].wait_value) {
            entry_src = sobj->host_seq_hist[idx].src;
            entry_seq = sobj->host_seq_hist[idx].seq;
            break;
         }
      }
      if (entry_src == passed_src && (int32_t)(passed_seq - entry_seq) >= 0)
         sobj->host_seq_seen = MAX2(sobj->host_seq_seen, waits[i].wait_value);
   }
   simple_mtx_unlock(&device->host_seq_mtx);
}

static void
host_seq_add_target(struct host_seq_target *targets, uint32_t *target_count,
                    bool is_any, const void *src, uint32_t seq,
                    bool *all_covered)
{
   uint32_t t;
   for (t = 0; t < *target_count; t++) {
      if (targets[t].src == src)
         break;
   }
   if (t == *target_count) {
      if (*target_count == VK_DRM_SYNCOBJ_HOST_SEQ_MAX_SRCS) {
         *all_covered = false;
         return;
      }
      targets[(*target_count)++] = (struct host_seq_target) {
         .src = src,
         .seq = seq,
      };
   } else if (is_any) {
      if ((int32_t)(seq - targets[t].seq) < 0)
         targets[t].seq = seq;
   } else {
      if ((int32_t)(seq - targets[t].seq) > 0)
         targets[t].seq = seq;
   }
}

/* Attempts to resolve a wait through host sequence records, spinning for up
 * to vk_device::host_seq_spin_us (bounded by the caller's deadline).
 *
 * Returns:
 * - VK_SUCCESS: host sequence records proved the wait complete.
 * - VK_TIMEOUT: all relevant private binary waits reported VK_HOST_SEQ_PENDING
 *   through vk_device::host_seq_status and the caller's timeout expired.
 * - VK_INCOMPLETE: unknown / uncovered / faulted / spin budget exhausted;
 *   caller must fall back to the kernel wait.
 */
static VkResult
vk_drm_syncobj_host_seq_wait(struct vk_device *device, uint32_t wait_count,
                             const struct vk_sync_wait *waits,
                             enum vk_sync_wait_flags wait_flags,
                             uint64_t abs_timeout_ns)
{
   const bool is_any = (wait_flags & VK_SYNC_WAIT_ANY) != 0;
   struct host_seq_target targets[VK_DRM_SYNCOBJ_HOST_SEQ_MAX_SRCS];
   uint32_t target_count = 0;
   bool all_covered = true;
   bool all_binary = true;
   bool can_spin = true;

   simple_mtx_lock(&device->host_seq_mtx);
   for (uint32_t i = 0; i < wait_count; i++) {
      const enum vk_sync_flags flags = vk_sync_get_flags(waits[i].sync);
      const struct vk_drm_syncobj *sobj = to_drm_syncobj(waits[i].sync);

      if (flags & VK_SYNC_IS_TIMELINE) {
         all_binary = false;
         if (flags & VK_SYNC_IS_SHARED) {
            all_covered = false;
            continue;
         }

         /* Waiting for 0 on a timeline is a no-op */
         if (waits[i].wait_value == 0 ||
             waits[i].wait_value <= sobj->host_seq_seen) {
            if (is_any) {
               simple_mtx_unlock(&device->host_seq_mtx);
               return VK_SUCCESS;
            }
            continue;
         }

         if (sobj->host_seq_src == NULL ||
             waits[i].wait_value > sobj->host_seq_value) {
            all_covered = false;
            continue;
         }

         const void *entry_src = sobj->host_seq_src;
         uint32_t entry_seq = sobj->host_seq;
         uint64_t entry_val = sobj->host_seq_value;
         for (uint8_t h = 0; h < sobj->host_seq_hist_count; h++) {
            uint8_t idx = (sobj->host_seq_hist_head + h) %
                          VK_DRM_SYNCOBJ_HOST_SEQ_HIST;
            if (sobj->host_seq_hist[idx].value >= waits[i].wait_value) {
               entry_src = sobj->host_seq_hist[idx].src;
               entry_seq = sobj->host_seq_hist[idx].seq;
               entry_val = sobj->host_seq_hist[idx].value;
               break;
            }
         }
         /* Never spin waiting on a newer pipelined submission than wait_value:
          * still allow the single non-spinning check below in case that newer
          * point has already completed, but otherwise hand off to the kernel.
          */
         if (entry_val != waits[i].wait_value)
            can_spin = false;

         host_seq_add_target(targets, &target_count, is_any,
                             entry_src, entry_seq, &all_covered);
      } else {
         if ((flags & VK_SYNC_IS_SHARED) || sobj->host_seq_src == NULL) {
            all_covered = false;
            continue;
         }
         host_seq_add_target(targets, &target_count, is_any,
                             sobj->host_seq_src, sobj->host_seq, &all_covered);
      }
   }
   simple_mtx_unlock(&device->host_seq_mtx);

   const bool can_return_timeout =
      all_binary && device->host_seq_status != NULL;

   uint32_t passed_idx = 0;
   enum vk_host_seq_status st;

   if (is_any) {
      if (target_count == 0)
         return VK_INCOMPLETE;
      st = host_seq_eval_any(device, targets, target_count, &passed_idx);
      if (st == VK_HOST_SEQ_PASSED) {
         if (!all_binary) {
            host_seq_note_wait_any(device, wait_count, waits,
                                   targets[passed_idx].src,
                                   targets[passed_idx].seq);
         }
         return VK_SUCCESS;
      }
      if (!all_covered || st == VK_HOST_SEQ_UNKNOWN)
         return VK_INCOMPLETE;
   } else {
      if (!all_covered) {
         /* Even in a mixed WAIT_ALL over binary fences, if any private
          * host_seq-tracked fence is definitively PENDING on a zero-timeout
          * poll, the conjunction is definitively not ready.
          */
         if (can_return_timeout && abs_timeout_ns == 0 && target_count > 0 &&
             host_seq_eval_all(device, targets, target_count) ==
                VK_HOST_SEQ_PENDING)
            return VK_TIMEOUT;
         return VK_INCOMPLETE;
      }
      st = host_seq_eval_all(device, targets, target_count);
      if (st == VK_HOST_SEQ_PASSED) {
         if (!all_binary)
            host_seq_note_waits(device, wait_count, waits);
         return VK_SUCCESS;
      }
      if (st == VK_HOST_SEQ_UNKNOWN)
         return VK_INCOMPLETE;
   }

   /* A poll (abs_timeout_ns == 0 or already expired) gets the single check
    * above.  It is not a spin miss and must not use up the back-off either.
    */
   if (abs_timeout_ns == 0)
      return can_return_timeout ? VK_TIMEOUT : VK_INCOMPLETE;

   if (!can_spin || device->host_seq_spin_us == 0) {
      if (can_return_timeout && abs_timeout_ns != OS_TIMEOUT_INFINITE &&
          (uint64_t)os_time_get_nano() >= abs_timeout_ns)
         return VK_TIMEOUT;
      return VK_INCOMPLETE;
   }

   const bool infinite_timeout = (abs_timeout_ns == OS_TIMEOUT_INFINITE);
   const uint64_t spin_budget_ns = (uint64_t)device->host_seq_spin_us * 1000ull;
   uint64_t now = 0;
   uint64_t wait_ns = spin_budget_ns;
   bool caller_bounded = false;

   if (!infinite_timeout) {
      now = (uint64_t)os_time_get_nano();
      if (abs_timeout_ns <= now)
         return can_return_timeout ? VK_TIMEOUT : VK_INCOMPLETE;
      const uint64_t remaining_ns = abs_timeout_ns - now;
      if (remaining_ns <= spin_budget_ns) {
         wait_ns = remaining_ns;
         caller_bounded = true;
      }
   }

   /* Skip the spin for a while after spins kept running out of budget */
   uint32_t skip = p_atomic_read(&device->host_seq_spin_skip);
   while (skip > 0) {
      uint32_t prev = p_atomic_cmpxchg(&device->host_seq_spin_skip,
                                       skip, skip - 1);
      if (prev == skip)
         return VK_INCOMPLETE;
      skip = prev;
   }

   struct host_seq_spin_clock clk;
   host_seq_spin_clock_init(&clk, !infinite_timeout, now, wait_ns);

   uint32_t iter = 0;
   for (;;) {
      host_seq_cpu_pause();
      st = is_any ? host_seq_eval_any(device, targets, target_count, &passed_idx)
                  : host_seq_eval_all(device, targets, target_count);
      if (st == VK_HOST_SEQ_PASSED) {
         p_atomic_set(&device->host_seq_spin_misses, 0);
         if (!all_binary) {
            if (is_any) {
               host_seq_note_wait_any(device, wait_count, waits,
                                      targets[passed_idx].src,
                                      targets[passed_idx].seq);
            } else {
               host_seq_note_waits(device, wait_count, waits);
            }
         }
         return VK_SUCCESS;
      }
      if (st == VK_HOST_SEQ_UNKNOWN)
         return VK_INCOMPLETE;

      iter++;
      if (host_seq_spin_clock_expired(&clk, iter, wait_ns))
         break;
   }

   /* On a caller-bounded finite timeout using cntvct_el0, ensure CLOCK_MONOTONIC
    * has actually reached abs_timeout_ns before returning VK_TIMEOUT (guards
    * against sub-microsecond NTP skew between cntvct_el0 and CLOCK_MONOTONIC).
    */
   if (caller_bounded && can_return_timeout && clk.use_cntvct) {
      while ((uint64_t)os_time_get_nano() < abs_timeout_ns) {
         host_seq_cpu_pause();
         st = is_any ? host_seq_eval_any(device, targets, target_count, &passed_idx)
                     : host_seq_eval_all(device, targets, target_count);
         if (st == VK_HOST_SEQ_PASSED) {
            p_atomic_set(&device->host_seq_spin_misses, 0);
            return VK_SUCCESS;
         }
         if (st == VK_HOST_SEQ_UNKNOWN)
            return VK_INCOMPLETE;
      }
   }

   /* Final check at deadline so completions landing right at timeout aren't missed. */
   st = is_any ? host_seq_eval_any(device, targets, target_count, &passed_idx)
               : host_seq_eval_all(device, targets, target_count);
   if (st == VK_HOST_SEQ_PASSED) {
      p_atomic_set(&device->host_seq_spin_misses, 0);
      if (!all_binary) {
         if (is_any) {
            host_seq_note_wait_any(device, wait_count, waits,
                                   targets[passed_idx].src,
                                   targets[passed_idx].seq);
         } else {
            host_seq_note_waits(device, wait_count, waits);
         }
      }
      return VK_SUCCESS;
   }
   if (st == VK_HOST_SEQ_UNKNOWN)
      return VK_INCOMPLETE;

   /* Only a spin that used its whole budget is a miss; one cut short by
    * the caller's timeout says nothing about how long the GPU takes.
    */
   if (caller_bounded)
      return can_return_timeout ? VK_TIMEOUT : VK_INCOMPLETE;

   const uint32_t misses = p_atomic_inc_return(&device->host_seq_spin_misses);
   if (misses >= 2) {
      p_atomic_set(&device->host_seq_spin_skip,
                   MIN2(1u << MIN2(misses - 1, 6),
                        VK_DRM_SYNCOBJ_HOST_SEQ_MAX_SKIP));
   }
   return VK_INCOMPLETE;
}

enum vk_host_seq_status
vk_drm_syncobj_host_seq_query_sync(struct vk_device *device,
                                   struct vk_sync *sync,
                                   uint64_t value)
{
   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   if (flags & VK_SYNC_IS_TIMELINE) {
      if (value == 0)
         return VK_HOST_SEQ_PASSED;

      if (!vk_device_has_host_seq(device) ||
          !vk_sync_type_is_drm_syncobj(sync->type) ||
          (flags & VK_SYNC_IS_SHARED))
         return VK_HOST_SEQ_UNKNOWN;

      struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

      simple_mtx_lock(&device->host_seq_mtx);
      if (sobj->host_seq_seen >= value) {
         simple_mtx_unlock(&device->host_seq_mtx);
         return VK_HOST_SEQ_PASSED;
      }
      const void *src = sobj->host_seq_src;
      uint32_t seq = sobj->host_seq;
      uint64_t seq_value = sobj->host_seq_value;
      if (src != NULL && value <= seq_value) {
         for (uint8_t h = 0; h < sobj->host_seq_hist_count; h++) {
            uint8_t idx = (sobj->host_seq_hist_head + h) %
                          VK_DRM_SYNCOBJ_HOST_SEQ_HIST;
            if (sobj->host_seq_hist[idx].value >= value) {
               src = sobj->host_seq_hist[idx].src;
               seq = sobj->host_seq_hist[idx].seq;
               seq_value = sobj->host_seq_hist[idx].value;
               break;
            }
         }
      }
      simple_mtx_unlock(&device->host_seq_mtx);

      if (src == NULL || value > seq_value)
         return VK_HOST_SEQ_UNKNOWN;

      if (vk_device_query_host_seq(device, src, seq) != VK_HOST_SEQ_PASSED)
         return VK_HOST_SEQ_UNKNOWN;

      simple_mtx_lock(&device->host_seq_mtx);
      if (!(vk_sync_get_flags(sync) & VK_SYNC_IS_SHARED) &&
          sobj->host_seq_src != NULL)
         sobj->host_seq_seen = MAX2(sobj->host_seq_seen, seq_value);
      simple_mtx_unlock(&device->host_seq_mtx);
      return VK_HOST_SEQ_PASSED;
   }

   if (!vk_device_has_host_seq(device) ||
       !vk_sync_type_is_drm_syncobj(sync->type) ||
       (flags & VK_SYNC_IS_SHARED))
      return VK_HOST_SEQ_UNKNOWN;

   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   simple_mtx_lock(&device->host_seq_mtx);
   const void *src = sobj->host_seq_src;
   uint32_t seq = sobj->host_seq;
   simple_mtx_unlock(&device->host_seq_mtx);

   if (src == NULL)
      return VK_HOST_SEQ_UNKNOWN;

   if (device->host_seq_status != NULL)
      return device->host_seq_status(device, src, seq);
   return device->host_seq_passed(device, src, seq) ?
          VK_HOST_SEQ_PASSED : VK_HOST_SEQ_UNKNOWN;
}

bool
vk_drm_syncobj_host_seq_is_signaled(struct vk_device *device,
                                    struct vk_sync *sync,
                                    uint64_t value)
{
   return vk_drm_syncobj_host_seq_query_sync(device, sync, value) ==
          VK_HOST_SEQ_PASSED;
}

static VkResult
vk_drm_syncobj_get_value(struct vk_device *device,
                         struct vk_sync *sync,
                         uint64_t *value)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   int err = device->sync->query(device->sync, &sobj->syncobj, value, 1, 0);
   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_QUERY failed: %m");
   }

   /* A host wait or an earlier query may already have seen a point through
    * the host sequence before the kernel signaled the syncobj; never report
    * less than that.
    */
   if (vk_device_has_host_seq(device) &&
       !(vk_sync_get_flags(sync) & VK_SYNC_IS_SHARED)) {
      simple_mtx_lock(&device->host_seq_mtx);
      if (sobj->host_seq_src != NULL) {
         for (uint8_t h = sobj->host_seq_hist_count; h > 0; h--) {
            uint8_t idx = (sobj->host_seq_hist_head + h - 1) %
                          VK_DRM_SYNCOBJ_HOST_SEQ_HIST;
            const struct vk_drm_syncobj_host_seq_entry *e =
               &sobj->host_seq_hist[idx];
            if (e->value <= sobj->host_seq_seen)
               break;
            if (vk_device_query_host_seq(device, e->src, e->seq) ==
                VK_HOST_SEQ_PASSED) {
               sobj->host_seq_seen = e->value;
               break;
            }
         }
      }
      *value = MAX2(*value, sobj->host_seq_seen);
      simple_mtx_unlock(&device->host_seq_mtx);
   }

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_reset(struct vk_device *device,
                     struct vk_sync *sync)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   vk_drm_syncobj_clear_host_seq(device, sobj);

   int err = device->sync->reset(device->sync, &sobj->syncobj, 1);
   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_RESET failed: %m");
   }

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_reset_many(struct vk_device *device,
                          uint32_t sync_count,
                          struct vk_sync *const *syncs)
{
   if (sync_count == 0)
      return VK_SUCCESS;

   STACK_ARRAY(uint32_t, handles, sync_count);

   for (uint32_t i = 0; i < sync_count; i++) {
      struct vk_drm_syncobj *sobj = to_drm_syncobj(syncs[i]);
      vk_drm_syncobj_clear_host_seq(device, sobj);
      handles[i] = sobj->syncobj;
   }

   int err = device->sync->reset(device->sync, handles, sync_count);

   STACK_ARRAY_FINISH(handles);

   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_RESET failed: %m");
   }

   return VK_SUCCESS;
}

static VkResult
sync_has_sync_file(struct vk_device *device, struct vk_sync *sync)
{
   uint32_t handle = to_drm_syncobj(sync)->syncobj;

   int fd = -1;
   int err = device->sync->export_sync_file(device->sync, handle, &fd);
   if (!err) {
      close(fd);
      return VK_SUCCESS;
   }

   /* On the off chance the sync_file export repeatedly fails for some
    * unexpected reason, we want to ensure this function will return success
    * eventually.  Do a zero-time syncobj wait if the export failed.
    */
   err = device->sync->wait(device->sync, &handle, 1, 0 /* timeout */,
                            DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
                            NULL /* first_signaled */);
   if (!err) {
      return VK_SUCCESS;
   } else if (errno == ETIME) {
      return VK_TIMEOUT;
   } else {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_WAIT failed: %m");
   }
}

static VkResult
spin_wait_for_sync_file(struct vk_device *device,
                        uint32_t wait_count,
                        const struct vk_sync_wait *waits,
                        enum vk_sync_wait_flags wait_flags,
                        uint64_t abs_timeout_ns)
{
   if (wait_flags & VK_SYNC_WAIT_ANY) {
      while (1) {
         for (uint32_t i = 0; i < wait_count; i++) {
            VkResult result = sync_has_sync_file(device, waits[i].sync);
            if (result != VK_TIMEOUT)
               return result;
         }

         if (os_time_get_nano() >= abs_timeout_ns)
            return VK_TIMEOUT;

         sched_yield();
      }
   } else {
      for (uint32_t i = 0; i < wait_count; i++) {
         while (1) {
            VkResult result = sync_has_sync_file(device, waits[i].sync);
            if (result == VK_SUCCESS)
               break; /* Break out of the inner while */

            if (result != VK_TIMEOUT)
               return result;

            if (os_time_get_nano() >= abs_timeout_ns)
               return VK_TIMEOUT;

            sched_yield();
         }
      }
   }

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_wait_many(struct vk_device *device,
                         uint32_t wait_count,
                         const struct vk_sync_wait *waits,
                         enum vk_sync_wait_flags wait_flags,
                         uint64_t abs_timeout_ns)
{
   if (vk_device_is_lost(device))
      return VK_ERROR_DEVICE_LOST;

   if (vk_device_has_host_seq(device) &&
       !(wait_flags & VK_SYNC_WAIT_PENDING)) {
      VkResult hs_res = vk_drm_syncobj_host_seq_wait(device, wait_count, waits,
                                                     wait_flags, abs_timeout_ns);
      if (hs_res == VK_SUCCESS || hs_res == VK_TIMEOUT)
         return hs_res;
   }

   if ((wait_flags & VK_SYNC_WAIT_PENDING) &&
       !(waits[0].sync->type->features & VK_SYNC_FEATURE_TIMELINE)) {
      /* Sadly, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE was never implemented
       * for drivers that don't support timelines.  Instead, we have to spin
       * on DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE until it succeeds.
       */
      return spin_wait_for_sync_file(device, wait_count, waits,
                                     wait_flags, abs_timeout_ns);
   }

   /* Syncobj timeouts are signed */
   abs_timeout_ns = MIN2(abs_timeout_ns, (uint64_t)INT64_MAX);

   STACK_ARRAY(uint32_t, handles, wait_count);
   STACK_ARRAY(uint64_t, wait_values, wait_count);

   uint32_t j = 0;
   bool has_timeline = false;
   for (uint32_t i = 0; i < wait_count; i++) {
      /* The syncobj API doesn't like wait values of 0 but it's safe to skip
       * them because a wait for 0 is a no-op.
       */
      if (vk_sync_get_flags(waits[i].sync) & VK_SYNC_IS_TIMELINE) {
         if (waits[i].wait_value == 0)
            continue;

         has_timeline = true;
      }

      handles[j] = to_drm_syncobj(waits[i].sync)->syncobj;
      wait_values[j] = waits[i].wait_value;
      j++;
   }
   assert(j <= wait_count);
   wait_count = j;

   uint32_t syncobj_wait_flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
   if (!(wait_flags & VK_SYNC_WAIT_ANY))
      syncobj_wait_flags |= DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;

   int err = 0;
   VkResult result = VK_SUCCESS;
   if (wait_count == 0) {
      err = 0;
   } else {
      const uint64_t poll_budget_ns =
         (uint64_t)device->sync_wait_poll_us * 1000;
      uint64_t poll_deadline_ns = 0;
      if (poll_budget_ns &&
          os_time_get_nano() >=
          p_atomic_read(&device->sync_poll_miss_expire_ns))
         poll_deadline_ns = MIN2(os_time_get_nano() + poll_budget_ns,
                                 abs_timeout_ns);
      while (wait_count > 0) {
         const bool poll =
            poll_deadline_ns && os_time_get_nano() < poll_deadline_ns;
         uint64_t timeout_ns = poll ? 0 : abs_timeout_ns;
         if (wait_flags & VK_SYNC_WAIT_PENDING) {
            if (vk_device_is_lost(device)) {
               result = VK_ERROR_DEVICE_LOST;
               break;
            }
            if (!poll) {
               timeout_ns = MIN2(abs_timeout_ns,
                  os_time_get_absolute_timeout(100000000));
            }
            err = device->sync->timeline_wait(device->sync, handles, wait_values,
                                              wait_count, timeout_ns,
                                              syncobj_wait_flags |
                                              DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE,
                                              NULL /* first_signaled */);
         } else if (has_timeline) {
            err = device->sync->timeline_wait(device->sync, handles, wait_values,
                                              wait_count, timeout_ns,
                                              syncobj_wait_flags,
                                              NULL /* first_signaled */);
         } else {
            err = device->sync->wait(device->sync, handles,
                                     wait_count, timeout_ns,
                                     syncobj_wait_flags,
                                     NULL /* first_signaled */);
         }
         if (err == 0) {
            if (poll) {
               p_atomic_set(&device->sync_poll_misses, 0);
               p_atomic_set(&device->sync_poll_miss_expire_ns, 0);
            }
            break;
         }
         if (!poll) {
            if (!(wait_flags & VK_SYNC_WAIT_PENDING) || errno != ETIME ||
                timeout_ns == abs_timeout_ns)
               break;
            continue;
         }
         if (errno != ETIME)
            break;
         if (os_time_get_nano() >= poll_deadline_ns) {
            const uint32_t misses =
               (uint32_t)p_atomic_inc_return(&device->sync_poll_misses);
            const uint64_t backoff_ns =
               poll_budget_ns << MIN2(misses, 10);
            p_atomic_set(&device->sync_poll_miss_expire_ns,
                         os_time_get_nano() + backoff_ns);
         }
      }
   }

   STACK_ARRAY_FINISH(handles);
   STACK_ARRAY_FINISH(wait_values);

   if (result != VK_SUCCESS)
      return result;

   if (err && errno == ETIME) {
      return VK_TIMEOUT;
   } else if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_WAIT failed: %m");
   }

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_import_opaque_fd(struct vk_device *device,
                                struct vk_sync *sync,
                                int fd)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   uint32_t new_handle;
   int err = device->sync->fd_to_handle(device->sync, fd, &new_handle);
   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE failed: %m");
   }

   err = device->sync->destroy(device->sync, sobj->syncobj);
   assert(!err);

   sobj->syncobj = new_handle;
   vk_drm_syncobj_clear_host_seq(device, sobj);

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_export_opaque_fd(struct vk_device *device,
                                struct vk_sync *sync,
                                int *fd)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   vk_drm_syncobj_clear_host_seq(device, sobj);

   int err = device->sync->handle_to_fd(device->sync, sobj->syncobj, fd);
   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD failed: %m");
   }

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_import_sync_file(struct vk_device *device,
                                struct vk_sync *sync,
                                int sync_file)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   vk_drm_syncobj_clear_host_seq(device, sobj);

   int err = device->sync->import_sync_file(device->sync, sobj->syncobj, sync_file);
   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE failed: %m");
   }

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_export_sync_file(struct vk_device *device,
                                struct vk_sync *sync,
                                int *sync_file)
{
   struct vk_drm_syncobj *sobj = to_drm_syncobj(sync);

   vk_drm_syncobj_clear_host_seq(device, sobj);

   int err = device->sync->export_sync_file(device->sync, sobj->syncobj, sync_file);
   if (err) {
      return vk_errorf(device, VK_ERROR_UNKNOWN,
                       "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD failed: %m");
   }

   return VK_SUCCESS;
}

static VkResult
vk_drm_syncobj_move(struct vk_device *device,
                    struct vk_sync *dst,
                    struct vk_sync *src)
{
   struct vk_drm_syncobj *dst_sobj = to_drm_syncobj(dst);
   struct vk_drm_syncobj *src_sobj = to_drm_syncobj(src);
   VkResult result;

   /* The payload moves; neither record describes it any more */
   vk_drm_syncobj_clear_host_seq(device, dst_sobj);
   vk_drm_syncobj_clear_host_seq(device, src_sobj);

   if (!(vk_sync_get_flags(dst) & VK_SYNC_IS_SHARED) &&
       !(vk_sync_get_flags(src) & VK_SYNC_IS_SHARED)) {
      result = vk_drm_syncobj_reset(device, dst);
      if (unlikely(result != VK_SUCCESS))
         return result;

      SWAP(dst_sobj->syncobj, src_sobj->syncobj);

      return VK_SUCCESS;
   } else {
      int fd;
      result = vk_drm_syncobj_export_sync_file(device, src, &fd);
      if (result != VK_SUCCESS)
         return result;

      result = vk_drm_syncobj_import_sync_file(device, dst, fd);
      if (fd >= 0)
         close(fd);
      if (result != VK_SUCCESS)
         return result;

      return vk_drm_syncobj_reset(device, src);
   }
}

static VkResult
vk_drm_copy_sync_file_payloads(struct vk_device *device,
                               uint32_t wait_count,
                               const struct vk_sync_wait *waits,
                               uint32_t signal_count,
                               const struct vk_sync_signal *signals)
{
   VkResult result = VK_SUCCESS;
   int merged = -1;

   for (uint32_t i = 0; i < wait_count; i++) {
      assert(!(vk_sync_get_flags(waits[i].sync) & VK_SYNC_IS_TIMELINE));
      assert(waits[i].wait_value == 0);

      int wait_fd = -1;
      result = vk_drm_syncobj_export_sync_file(device, waits[i].sync, &wait_fd);
      if (result != VK_SUCCESS)
         goto fail;

      /* -1 means it's already signaled, so nothing to merge. */
      if (wait_fd == -1)
         continue;

      if (merged == -1) {
         merged = wait_fd;
      } else {
         int ret = sync_merge("vk_drm_syncobj", merged, wait_fd);
         close(wait_fd);
         if (ret < 0) {
            result = vk_errorf(device, VK_ERROR_UNKNOWN,
                               "SYNC_IOC_MERGE failed: %m");
            goto fail;
         }
         close(merged);
         merged = ret;
      }
   }

   /* merged == -1 could either mean that we had no waits or it could mean
    * that they were all already complete.  In either case there's nothing to
    * wait on so we can  just signal everything.
    */
   if (merged == -1)
      return vk_drm_syncobj_signal_many(device, signal_count, signals);

   for (uint32_t i = 0; i < signal_count; i++) {
      assert(!(vk_sync_get_flags(signals[i].sync) & VK_SYNC_IS_TIMELINE));
      assert(signals[i].signal_value == 0);

      result = vk_drm_syncobj_import_sync_file(device, signals[i].sync, merged);
      if (result != VK_SUCCESS)
         goto fail;
   }

fail:
   if (merged >= 0)
      close(merged);

   return result;
}

static VkResult
vk_drm_syncobj_transfer_payloads(struct vk_device *device,
                                 uint32_t wait_count,
                                 const struct vk_sync_wait *waits,
                                 uint32_t signal_count,
                                 const struct vk_sync_signal *signals)
{
   if (wait_count == 1) {
      /* If we only have one wait, we can transfer directly into each of the
       * signal syncs.
       */
      struct vk_drm_syncobj *wait_sobj = to_drm_syncobj(waits[0].sync);
      const uint64_t wait_value = waits[0].wait_value;

      for (uint32_t i = 0; i < signal_count; i++) {
         struct vk_drm_syncobj *signal_sobj = to_drm_syncobj(signals[i].sync);
         const uint64_t signal_value = signals[i].signal_value;

         /* It's possible that we're waiting and signaling the same syncobj */
         if (signal_sobj == wait_sobj) {
            if (vk_sync_get_flags(&wait_sobj->base) & VK_SYNC_IS_TIMELINE) {
               /* We have to be signaling a higher value */
               assert(signal_value > wait_value);
            } else {
               /* Don't copy into ourself */
               continue;
            }
         }

         if (!(vk_sync_get_flags(&signal_sobj->base) & VK_SYNC_IS_TIMELINE))
            vk_drm_syncobj_clear_host_seq(device, signal_sobj);

         int err = device->sync->transfer(device->sync,
                                          signal_sobj->syncobj, signal_value,
                                          wait_sobj->syncobj, wait_value, 0);
         if (err) {
            return vk_errorf(device, VK_ERROR_UNKNOWN,
                             "DRM_IOCTL_SYNCOBJ_TRANSFER failed: %m");
         }
      }

      return VK_SUCCESS;
   } else {
      /* This is the annoying case where we have to do an actual many-to-many
       * transfer.  This requires us to go through an intermediary syncobj.
       *
       * We'll build up tmp_syncobj as a timeline and then transfer from it
       * as a binary.  The behavior of dma_fence_chain in the kernel is that
       * waiting on a whole chain waits on everything.
       */
      uint32_t tmp_syncobj;
      int err = device->sync->create(device->sync, 0, &tmp_syncobj);
      if (err) {
         return vk_errorf(device, VK_ERROR_UNKNOWN,
                          "DRM_IOCTL_SYNCOBJ_CREATE failed: %m");
      }

      for (uint32_t i = 0; i < wait_count; i++) {
         struct vk_drm_syncobj *wait_sobj = to_drm_syncobj(waits[i].sync);
         const uint64_t wait_value = waits[i].wait_value;

         err = device->sync->transfer(device->sync, tmp_syncobj, i + 1,
                                      wait_sobj->syncobj, wait_value, 0);
         if (err) {
            err = device->sync->destroy(device->sync, tmp_syncobj);
            assert(err == 0);
            return vk_errorf(device, VK_ERROR_UNKNOWN,
                             "DRM_IOCTL_SYNCOBJ_TRANSFER failed: %m");
         }
      }

      for (uint32_t i = 0; i < signal_count; i++) {
         struct vk_drm_syncobj *signal_sobj = to_drm_syncobj(signals[i].sync);
         const uint64_t signal_value = signals[i].signal_value;

         if (!(vk_sync_get_flags(&signal_sobj->base) & VK_SYNC_IS_TIMELINE))
            vk_drm_syncobj_clear_host_seq(device, signal_sobj);

         int err = device->sync->transfer(device->sync,
                                          signal_sobj->syncobj, signal_value,
                                          tmp_syncobj, 0, 0);
         if (err) {
            err = device->sync->destroy(device->sync, tmp_syncobj);
            assert(err == 0);
            return vk_errorf(device, VK_ERROR_UNKNOWN,
                             "DRM_IOCTL_SYNCOBJ_TRANSFER failed: %m");
         }
      }

      err = device->sync->destroy(device->sync, tmp_syncobj);
      assert(err == 0);

      return VK_SUCCESS;
   }
}

static bool
vk_device_has_timeline_syncobj(struct vk_device *device)
{
   /* This is annoyingly complex but nothing compared to calling an ioctl. */
   for (const struct vk_sync_type *const *t =
        device->physical->supported_sync_types; *t; t++) {
      if (vk_sync_type_is_drm_syncobj(*t) &&
          ((*t)->features & VK_SYNC_FEATURE_TIMELINE))
         return true;
   }
   return false;
}

VkResult
vk_drm_syncobj_copy_payloads(struct vk_device *device,
                             uint32_t wait_count,
                             const struct vk_sync_wait *waits,
                             uint32_t signal_count,
                             const struct vk_sync_signal *signals)
{
   /* First check if there's even anything to signal */
   if (signal_count == 0)
      return VK_SUCCESS;

   /* If there's nothing to wait on, just signal everything */
   if (wait_count == 0)
      return vk_drm_syncobj_signal_many(device, signal_count, signals);

   if (vk_device_has_timeline_syncobj(device)) {
      return vk_drm_syncobj_transfer_payloads(device, wait_count, waits,
                                              signal_count, signals);
   } else {
      return vk_drm_copy_sync_file_payloads(device, wait_count, waits,
                                            signal_count, signals);
   }
}

struct vk_sync_type
vk_drm_syncobj_get_type_from_provider(struct util_sync_provider *sync)
{
   uint32_t syncobj = 0;
   int err = sync->create(sync, DRM_SYNCOBJ_CREATE_SIGNALED, &syncobj);
   if (err < 0)
      return (struct vk_sync_type) { .features = 0 };

   struct vk_sync_type type = {
      .size = sizeof(struct vk_drm_syncobj),
      .features = VK_SYNC_FEATURE_BINARY |
                  VK_SYNC_FEATURE_GPU_WAIT |
                  VK_SYNC_FEATURE_GPU_MULTI_WAIT |
                  VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_CPU_SIGNAL |
                  VK_SYNC_FEATURE_WAIT_PENDING,
      .init = vk_drm_syncobj_init,
      .finish = vk_drm_syncobj_finish,
      .signal = vk_drm_syncobj_signal,
      .signal_many = vk_drm_syncobj_signal_many,
      .reset = vk_drm_syncobj_reset,
      .reset_many = vk_drm_syncobj_reset_many,
      .move = vk_drm_syncobj_move,
      .import_opaque_fd = vk_drm_syncobj_import_opaque_fd,
      .export_opaque_fd = vk_drm_syncobj_export_opaque_fd,
      .import_sync_file = vk_drm_syncobj_import_sync_file,
      .export_sync_file = vk_drm_syncobj_export_sync_file,
   };

   err = sync->wait(sync, &syncobj, 1, 0,
                    DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                    NULL /* first_signaled */);
   if (err == 0) {
      type.wait_many = vk_drm_syncobj_wait_many;
      type.features |= VK_SYNC_FEATURE_CPU_WAIT |
                       VK_SYNC_FEATURE_WAIT_ANY;
   }

   if (sync->timeline_wait) {
      type.get_value = vk_drm_syncobj_get_value;
      type.features |= VK_SYNC_FEATURE_TIMELINE;
   }

   err = sync->destroy(sync, syncobj);
   assert(err == 0);

   return type;
}

struct vk_sync_type
vk_drm_syncobj_get_type(int drm_fd)
{
   struct util_sync_provider *sync = util_sync_provider_drm(drm_fd);
   struct vk_sync_type ret = vk_drm_syncobj_get_type_from_provider(sync);
   sync->finalize(sync);
   return ret;
}
