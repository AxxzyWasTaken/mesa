/* SPDX-License-Identifier: MIT
 * Sparse mapping changes must follow completion, not merely submission, of
 * their input semaphores. Exercise the real bind path with an in-memory device.
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <xf86drm.h>
#include "c11/threads.h"
#include "util/simple_mtx.h"
#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_sync.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static int entered, complete, expire, binds;
static int bind_entered, bind_release, bind_fail_errno;
static bool wait_error;

static int timeline_wait_calls;
static uint32_t timeline_wait_last_handle;
static uint64_t timeline_wait_last_point;
static int64_t timeline_wait_last_timeout;
static int timeline_wait_results[4];
static unsigned timeline_wait_result_count;
static struct vk_device *timeline_wait_lose_after_first;

__typeof__(drmSyncobjTimelineWait) __wrap_drmSyncobjTimelineWait;
int
__wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   CHECK(num_handles == 1);
   CHECK(flags == DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT);
   const unsigned idx = (unsigned)p_atomic_inc_return(&timeline_wait_calls) - 1;
   timeline_wait_last_handle = handles[0];
   timeline_wait_last_point = points[0];
   timeline_wait_last_timeout = timeout_nsec;

   if (idx == 0 && timeline_wait_lose_after_first)
      p_atomic_set(&timeline_wait_lose_after_first->_lost.lost, 1);

   CHECK(idx < timeline_wait_result_count);
   const int r = timeline_wait_results[idx];
   if (r < 0) {
      errno = -r;
      return -1;
   }
   return r;
}

/* Flags change under `lock` and are broadcast on `cond`. */
static mtx_t lock;
static cnd_t cond;

static void
set(int *flag)
{
   mtx_lock(&lock);
   p_atomic_set(flag, 1);
   cnd_broadcast(&cond);
   mtx_unlock(&lock);
}

static void
await(int *flag)
{
   mtx_lock(&lock);
   while (!p_atomic_read(flag))
      CHECK(cnd_wait(&cond, &lock) == thrd_success);
   mtx_unlock(&lock);
}

static VkResult
sync_init(struct vk_device *dev, struct vk_sync *sync, uint64_t value)
{
   return VK_SUCCESS;
}

static void
sync_finish(struct vk_device *dev, struct vk_sync *sync)
{
}

static VkResult
sync_signal(struct vk_device *dev, struct vk_sync *sync, uint64_t value)
{
   return VK_SUCCESS;
}

static VkResult
sync_get_value(struct vk_device *dev, struct vk_sync *sync, uint64_t *value)
{
   *value = p_atomic_read(&complete) ? 7 : 0;
   return VK_SUCCESS;
}

static VkResult
sync_wait(struct vk_device *dev, struct vk_sync *sync, uint64_t value,
          enum vk_sync_wait_flags flags, uint64_t timeout)
{
   /* The signal operation is already submitted, but has not completed. */
   if (flags & VK_SYNC_WAIT_PENDING)
      return VK_SUCCESS;

   CHECK(value == 7);
   /* Each wait is bounded so that device loss can end it. */
   CHECK(timeout != UINT64_MAX);
   set(&entered);
   if (wait_error)
      return VK_ERROR_UNKNOWN;

   /* The test decides when the bounded wait times out (`expire`), so the
    * timeout path runs exactly when the test asks for it, whatever the clock
    * says. */
   VkResult result;
   mtx_lock(&lock);
   while (!p_atomic_read(&complete) && !p_atomic_read(&expire))
      CHECK(cnd_wait(&cond, &lock) == thrd_success);
   if (p_atomic_read(&complete)) {
      result = VK_SUCCESS;
   } else {
      p_atomic_set(&expire, 0);
      result = VK_TIMEOUT;
   }
   mtx_unlock(&lock);
   return result;
}

static const struct vk_sync_type sync_type = {
   .size = sizeof(struct vk_sync),
   .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = sync_init,
   .finish = sync_finish,
   .signal = sync_signal,
   .get_value = sync_get_value,
   .wait = sync_wait,
};

static int
bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
        uint32_t count)
{
   CHECK(p_atomic_read(&complete));
   CHECK(count == 2);
   CHECK(ops[0].handle == 42 && ops[1].handle == 42);
   CHECK(ops[0].addr == 0x10000 && ops[0].range == 0x4000);
   CHECK(ops[1].addr == ops[0].addr + dev->sparse_ro_offset);
   p_atomic_inc(&binds);
   return 0;
}

struct fixture {
   struct hk_device *dev;
   struct vk_queue_submit submit;
   VkResult result;
};

static int
submit(void *data)
{
   struct fixture *f = data;
   f->result = hk_queue_submit_bind_sparse_memory(f->dev, &f->submit);
   return 0;
}

static void
run(unsigned mode)
{
   struct fixture f = {.dev = calloc(1, sizeof(struct hk_device))};
   CHECK(f.dev);
   struct vk_device *dev = &f.dev->vk;
   vk_object_base_init(dev, &dev->base, VK_OBJECT_TYPE_DEVICE);
   dev->_lost.reported = true;
   f.dev->dev.chip = mode == 4    ? AGX_CHIP_G17P
                     : mode == 5  ? AGX_CHIP_G15S
                     : mode == 6  ? AGX_CHIP_G16G
                     : mode == 7  ? AGX_CHIP_G15G
                     : mode == 8  ? AGX_CHIP_G18G
                     : mode == 9  ? AGX_CHIP_G15C
                     : mode == 10 ? AGX_CHIP_G13G
                     : mode == 11 ? AGX_CHIP_G13X
                     : mode == 12 ? AGX_CHIP_G14G
                     : mode == 13 ? AGX_CHIP_G14X
                     : mode == 14 ? AGX_CHIP_G13G
                     : mode == 15 ? AGX_CHIP_G14G
                                  : AGX_CHIP_G17C;
   f.dev->dev.ops.bo_bind = bo_bind;
   f.dev->dev.sparse_ro_offset = 1ull << 38;
   struct agx_va va = {.addr = 0x10000};
   struct hk_buffer buffer = {.va = &va};
   struct agx_bo bo = {.uapi_handle = 42};
   struct hk_device_memory memory = {.bo = &bo};
   simple_mtx_init(&memory.shader_reach.lock, mtx_plain);
   vk_object_base_init(dev, &buffer.vk.base, VK_OBJECT_TYPE_BUFFER);
   vk_object_base_init(dev, &memory.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   VkSparseMemoryBind bind = {.size = 0x4000,
                              .memory = hk_device_memory_to_handle(&memory)};
   VkSparseBufferMemoryBindInfo info = {.buffer = hk_buffer_to_handle(&buffer),
                                        .bindCount = 1,
                                        .pBinds = &bind};
   struct vk_sync sync;
   CHECK(vk_sync_init(dev, &sync, &sync_type, VK_SYNC_IS_TIMELINE, 0) ==
         VK_SUCCESS);
   struct vk_sync_wait wait = {.sync = &sync, .wait_value = 7};
   f.submit.wait_count = 1;
   f.submit.waits = &wait;
   f.submit.buffer_bind_count = 1;
   f.submit.buffer_binds = &info;
   entered = expire = binds = 0;
   complete = mode == 3;
   wait_error = mode == 2;
   CHECK(vk_sync_wait(dev, &sync, 7, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
   thrd_t thread;
   CHECK(thrd_create(&thread, submit, &f) == thrd_success);
   await(&entered);
   const bool lose_on_wait = mode == 1 || mode == 14 || mode == 15;
   if (mode < 2 || mode >= 4) {
      /* The bind thread is inside the completion wait, and the wait cannot
       * return until this thread lets it: nothing may be bound yet. */
      CHECK(!p_atomic_read(&binds));
      if (!lose_on_wait) {
         set(&complete);
      } else {
         /* Lose the device, then end the bounded wait in progress: the bind
          * must notice the loss instead of waiting again. */
         p_atomic_set(&dev->_lost.lost, 1);
         set(&expire);
      }
   }
   CHECK(thrd_join(thread, NULL) == thrd_success);
   CHECK(f.result == (lose_on_wait ? VK_ERROR_DEVICE_LOST
                      : mode == 2  ? VK_ERROR_UNKNOWN
                                   : VK_SUCCESS));
   CHECK(p_atomic_read(&binds) == (!lose_on_wait && mode != 2));
   /* Only a bind that reached VM_BIND aliases the allocation here.
    * Even a different page can no longer rely on VA-only clear tracking.
    */
   CHECK(hk_device_memory_writes_are_recorded(&memory, 0x4000, 0x8000, false) ==
         !p_atomic_read(&binds));
   simple_mtx_destroy(&memory.shader_reach.lock);
   vk_sync_finish(dev, &sync);
   vk_object_base_finish(&memory.vk.base);
   vk_object_base_finish(&buffer.vk.base);
   vk_object_base_finish(&dev->base);
   free(f.dev);
   printf("sparse wait mode=%u: PASS\n", mode);
}

struct wait_lock_fixture {
   struct hk_device *dev;
   struct hk_queue *real;
   struct vk_queue_submit submit;
   VkResult result;
};

static int
wait_under_backing_lock(void *data)
{
   struct wait_lock_fixture *f = data;
   /* Match vk_queue_submit_final(): hold real_queue->lock across driver_submit. */
   simple_mtx_lock(&f->real->vk.lock);
   f->result =
      hk_queue_wait_sparse_bind_inputs_for_submit(f->dev, f->real, &f->submit);
   simple_mtx_assert_locked(&f->real->vk.lock);
   simple_mtx_unlock(&f->real->vk.lock);
   return 0;
}

/* Verify that waiting for sparse-bind input completion releases the shared
 * backing queue's lock across every architecture so sibling logical queues
 * sharing that kernel queue (such as Async Compute sharing a compute/copy
 * kernel queue with Copy) can submit concurrently, while still re-acquiring
 * the lock on every exit path and preserving serialization when
 * internally_synchronized or AGX_DBG_1QUEUE is active. */
static void
run_shared_lock_case(enum agx_chip chip, unsigned case_id)
{
   struct hk_device *hk_dev = calloc(1, sizeof(*hk_dev));
   struct hk_queue *real = calloc(1, sizeof(*real));
   struct hk_queue *alias = calloc(1, sizeof(*alias));
   CHECK(hk_dev && real && alias);
   struct vk_device *dev = &hk_dev->vk;
   vk_object_base_init(dev, &dev->base, VK_OBJECT_TYPE_DEVICE);
   dev->alloc = *vk_default_allocator();
   dev->submit_mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;
   dev->timeline_mode = VK_DEVICE_TIMELINE_MODE_NATIVE;
   dev->_lost.reported = true;
   CHECK(vk_device_queue_list_init(dev) == VK_SUCCESS);
   hk_dev->dev.chip = chip;
   if (case_id == 3)
      hk_dev->dev.debug = AGX_DBG_1QUEUE;

   const VkDeviceQueueCreateInfo real_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .flags = case_id == 2
                  ? VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR
                  : 0,
      .queueFamilyIndex = 1,
      .queueCount = 2,
   };
   const VkDeviceQueueCreateInfo alias_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .flags = real_ci.flags,
      .queueFamilyIndex = 1,
      .queueCount = 2,
   };
   CHECK(vk_queue_init(&real->vk, dev, &real_ci, 0) == VK_SUCCESS);
   CHECK(vk_queue_init(&alias->vk, dev, &alias_ci, 1) == VK_SUCCESS);
   vk_queue_set_emulated(&alias->vk, &real->vk);

   struct vk_sync sync;
   CHECK(vk_sync_init(dev, &sync, &sync_type, VK_SYNC_IS_TIMELINE, 0) ==
         VK_SUCCESS);
   struct vk_sync_wait wait = {.sync = &sync, .wait_value = 7};
   struct wait_lock_fixture f = {
      .dev = hk_dev,
      .real = real,
      .submit = {
         .wait_count = 1,
         .waits = &wait,
         .buffer_bind_count = 1,
      },
   };
   entered = complete = expire = binds = 0;
   wait_error = false;

   thrd_t thread;
   CHECK(thrd_create(&thread, wait_under_backing_lock, &f) == thrd_success);
   await(&entered);

   if (case_id == 0 || case_id == 1) {
      /* Normal shared backing queue: a sibling logical queue must be able to
       * acquire real->vk.lock immediately while this sparse bind waits. */
      simple_mtx_lock(&real->vk.lock);
      simple_mtx_unlock(&real->vk.lock);
      if (case_id == 0) {
         set(&complete);
      } else {
         p_atomic_set(&dev->_lost.lost, 1);
         set(&expire);
      }
   } else {
      /* Internally synchronized or AGX_DBG_1QUEUE: backing lock stays held. */
      CHECK(p_atomic_read(&real->vk.lock.val) != 0);
      set(&complete);
   }

   CHECK(thrd_join(thread, NULL) == thrd_success);
   CHECK(f.result == (case_id == 1 ? VK_ERROR_DEVICE_LOST : VK_SUCCESS));
   /* Lock must be cleanly unlocked after wait_under_backing_lock returns. */
   simple_mtx_lock(&real->vk.lock);
   simple_mtx_unlock(&real->vk.lock);

   vk_sync_finish(dev, &sync);
   vk_queue_finish(&alias->vk);
   vk_queue_finish(&real->vk);
   vk_device_queue_list_finish(dev);
   vk_object_base_finish(&dev->base);
   free(alias);
   free(real);
   free(hk_dev);
}

static int
bo_bind_blocking(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                 uint32_t count)
{
   CHECK(count == 2);
   set(&bind_entered);
   await(&bind_release);
   if (bind_fail_errno) {
      errno = bind_fail_errno;
      return -1;
   }
   p_atomic_inc(&binds);
   return 0;
}

struct bind_lock_fixture {
   struct hk_device *dev;
   struct hk_queue *real;
   struct vk_queue_submit submit;
   VkResult result;
   bool inputs_waited;
   bool bound_done;
   bool sstt_updated;
};

static int
bind_under_backing_lock(void *data)
{
   struct bind_lock_fixture *f = data;
   /* Match vk_queue_submit_final(): hold real_queue->lock across driver_submit. */
   simple_mtx_lock(&f->real->vk.lock);
   f->result = hk_queue_bind_sparse_for_submit(
      f->dev, f->real, &f->submit, &f->inputs_waited, &f->bound_done,
      &f->sstt_updated);
   simple_mtx_assert_locked(&f->real->vk.lock);
   simple_mtx_unlock(&f->real->vk.lock);
   return 0;
}

/* Verify that hk_queue_bind_sparse_for_submit() releases real_queue->lock
 * across BOTH the input completion wait and the synchronous VM_BIND ioctl
 * batch when distinct logical queues share a backing kernel queue, while
 * preserving serialization for internally_synchronized / AGX_DBG_1QUEUE. */
static void
run_shared_bind_lock_case(enum agx_chip chip, unsigned case_id)
{
   struct hk_instance *inst = calloc(1, sizeof(*inst));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *hk_dev = calloc(1, sizeof(*hk_dev));
   struct hk_queue *real = calloc(1, sizeof(*real));
   struct hk_queue *alias = calloc(1, sizeof(*alias));
   CHECK(inst && pdev && hk_dev && real && alias);
   inst->vk.base.client_visible = true;
   list_inithead(&inst->vk.debug_utils.callbacks);
   list_inithead(&inst->vk.debug_report.callbacks);
   pdev->vk.instance = &inst->vk;
   struct vk_device *dev = &hk_dev->vk;
   dev->physical = &pdev->vk;
   vk_object_base_init(dev, &dev->base, VK_OBJECT_TYPE_DEVICE);
   dev->alloc = *vk_default_allocator();
   dev->submit_mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;
   dev->timeline_mode = VK_DEVICE_TIMELINE_MODE_NATIVE;
   dev->_lost.reported = true;
   CHECK(vk_device_queue_list_init(dev) == VK_SUCCESS);
   hk_dev->dev.chip = chip;
   hk_dev->dev.ops.bo_bind = bo_bind_blocking;
   hk_dev->dev.sparse_ro_offset = 1ull << 38;
   if (case_id == 4)
      hk_dev->dev.debug = AGX_DBG_1QUEUE;

   const VkDeviceQueueCreateInfo real_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .flags = case_id == 3
                  ? VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR
                  : 0,
      .queueFamilyIndex = 1,
      .queueCount = 2,
   };
   const VkDeviceQueueCreateInfo alias_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .flags = real_ci.flags,
      .queueFamilyIndex = 1,
      .queueCount = 2,
   };
   CHECK(vk_queue_init(&real->vk, dev, &real_ci, 0) == VK_SUCCESS);
   CHECK(vk_queue_init(&alias->vk, dev, &alias_ci, 1) == VK_SUCCESS);
   vk_queue_set_emulated(&alias->vk, &real->vk);

   struct agx_va va = {.addr = 0x10000};
   struct hk_buffer buffer = {.va = &va};
   struct agx_bo bo = {.uapi_handle = 42};
   struct hk_device_memory memory = {.bo = &bo};
   simple_mtx_init(&memory.shader_reach.lock, mtx_plain);
   vk_object_base_init(dev, &buffer.vk.base, VK_OBJECT_TYPE_BUFFER);
   vk_object_base_init(dev, &memory.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   VkSparseMemoryBind bind = {
      .size = 0x4000,
      .memory = hk_device_memory_to_handle(&memory),
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buffer),
      .bindCount = 1,
      .pBinds = &bind,
   };

   struct vk_sync sync;
   CHECK(vk_sync_init(dev, &sync, &sync_type, VK_SYNC_IS_TIMELINE, 0) ==
         VK_SUCCESS);
   struct vk_sync_wait wait = {.sync = &sync, .wait_value = 7};
   const bool with_wait = (case_id == 1 || case_id == 3 || case_id == 4);
   struct bind_lock_fixture f = {
      .dev = hk_dev,
      .real = real,
      .submit = {
         .wait_count = with_wait ? 1 : 0,
         .waits = with_wait ? &wait : NULL,
         .buffer_bind_count = 1,
         .buffer_binds = &info,
      },
   };
   entered = complete = expire = binds = 0;
   bind_entered = bind_release = 0;
   bind_fail_errno = (case_id == 2) ? ENOMEM : 0;
   wait_error = false;

   thrd_t thread;
   CHECK(thrd_create(&thread, bind_under_backing_lock, &f) == thrd_success);

   if (case_id == 0 || case_id == 1 || case_id == 2) {
      if (with_wait) {
         await(&entered);
         /* Sibling logical queue acquires real->vk.lock during input wait. */
         simple_mtx_lock(&real->vk.lock);
         simple_mtx_unlock(&real->vk.lock);
         set(&complete);
      }
      await(&bind_entered);
      /* Sibling logical queue MUST also acquire real->vk.lock immediately
       * while the VM_BIND ioctl batch is executing. */
      simple_mtx_lock(&real->vk.lock);
      simple_mtx_unlock(&real->vk.lock);
      set(&bind_release);
      CHECK(thrd_join(thread, NULL) == thrd_success);
      if (case_id == 2) {
         CHECK(f.result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
         CHECK(!f.bound_done);
         CHECK(p_atomic_read(&binds) == 0);
      } else {
         CHECK(f.result == VK_SUCCESS);
         CHECK(f.inputs_waited);
         CHECK(f.bound_done);
         CHECK(p_atomic_read(&binds) == 1);
      }
   } else {
      /* internally_synchronized or AGX_DBG_1QUEUE: backing lock stays held
       * across the wait, and VM_BIND is deferred to queue_submit(). */
      await(&entered);
      CHECK(p_atomic_read(&real->vk.lock.val) != 0);
      set(&complete);
      CHECK(thrd_join(thread, NULL) == thrd_success);
      CHECK(f.result == VK_SUCCESS);
      CHECK(f.inputs_waited);
      CHECK(!f.bound_done);
      CHECK(p_atomic_read(&binds) == 0);
   }

   /* Lock must be cleanly unlocked after bind_under_backing_lock returns. */
   simple_mtx_lock(&real->vk.lock);
   simple_mtx_unlock(&real->vk.lock);

   simple_mtx_destroy(&memory.shader_reach.lock);
   vk_sync_finish(dev, &sync);
   vk_object_base_finish(&memory.vk.base);
   vk_object_base_finish(&buffer.vk.base);
   vk_queue_finish(&alias->vk);
   vk_queue_finish(&real->vk);
   vk_device_queue_list_finish(dev);
   vk_object_base_finish(&dev->base);
   free(alias);
   free(real);
   free(hk_dev);
   free(pdev);
   free(inst);
}

static void
test_wait_sparse_bind_inputs(void)
{
   struct hk_device *hdev = calloc(1, sizeof(struct hk_device));
   CHECK(hdev);
   struct vk_device *dev = &hdev->vk;
   vk_object_base_init(dev, &dev->base, VK_OBJECT_TYPE_DEVICE);
   dev->_lost.reported = true;
   CHECK(vk_device_queue_list_init(dev) == VK_SUCCESS);

   const VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 2,
   };
   struct hk_queue *real = calloc(1, sizeof(struct hk_queue));
   struct hk_queue *alias = calloc(1, sizeof(struct hk_queue));
   CHECK(real && alias);
   CHECK(vk_queue_init(&real->vk, dev, &qinfo, 0) == VK_SUCCESS);
   CHECK(vk_queue_init(&alias->vk, dev, &qinfo, 1) == VK_SUCCESS);
   vk_queue_set_emulated(&alias->vk, &real->vk);

   /* 1. No pending sparse_wait_point -> fast success without any ioctl. */
   p_atomic_set(&timeline_wait_calls, 0);
   timeline_wait_result_count = 0;
   timeline_wait_lose_after_first = NULL;
   CHECK(hk_queue_wait_sparse_bind_inputs(&real->vk, 0) == VK_SUCCESS);
   CHECK(hk_queue_wait_sparse_bind_inputs(&alias->vk, 0) == VK_SUCCESS);
   CHECK(p_atomic_read(&timeline_wait_calls) == 0);

   /* 2. Pending sparse_wait_point on backing queue: zero-timeout probe sees
    * ETIME -> VK_TIMEOUT and 0 -> VK_SUCCESS on both real and emulated queues. */
   real->drm.sparse_wait_syncobj = 99;
   real->drm.sparse_wait_point = 12;

   p_atomic_set(&timeline_wait_calls, 0);
   timeline_wait_results[0] = -ETIME;
   timeline_wait_result_count = 1;
   CHECK(hk_queue_wait_sparse_bind_inputs(&alias->vk, 0) == VK_TIMEOUT);
   CHECK(p_atomic_read(&timeline_wait_calls) == 1);
   CHECK(timeline_wait_last_handle == 99 && timeline_wait_last_point == 12);
   CHECK(timeline_wait_last_timeout == 0);

   p_atomic_set(&timeline_wait_calls, 0);
   timeline_wait_results[0] = 0;
   timeline_wait_result_count = 1;
   CHECK(hk_queue_wait_sparse_bind_inputs(&alias->vk, 0) == VK_SUCCESS);
   CHECK(p_atomic_read(&timeline_wait_calls) == 1);

   /* 3. Blocking wait (UINT64_MAX) retries EINTR and bounded ETIME slices. */
   p_atomic_set(&timeline_wait_calls, 0);
   timeline_wait_results[0] = -EINTR;
   timeline_wait_results[1] = -ETIME;
   timeline_wait_results[2] = 0;
   timeline_wait_result_count = 3;
   CHECK(hk_queue_wait_sparse_bind_inputs(&real->vk, UINT64_MAX) == VK_SUCCESS);
   CHECK(p_atomic_read(&timeline_wait_calls) == 3);
   CHECK(timeline_wait_last_timeout > 0 && timeline_wait_last_timeout < INT64_MAX);

   /* 4. Blocking wait notices device loss between bounded slices. */
   p_atomic_set(&timeline_wait_calls, 0);
   timeline_wait_results[0] = -ETIME;
   timeline_wait_result_count = 1;
   timeline_wait_lose_after_first = dev;
   CHECK(hk_queue_wait_sparse_bind_inputs(&alias->vk, UINT64_MAX) ==
         VK_ERROR_DEVICE_LOST);
   CHECK(p_atomic_read(&timeline_wait_calls) == 1);
   timeline_wait_lose_after_first = NULL;

   /* 5. Unexpected ioctl error marks queue lost. */
   p_atomic_set(&dev->_lost.lost, 0);
   p_atomic_set(&timeline_wait_calls, 0);
   timeline_wait_results[0] = -EIO;
   timeline_wait_result_count = 1;
   CHECK(hk_queue_wait_sparse_bind_inputs(&real->vk, 0) == VK_ERROR_DEVICE_LOST);
   CHECK(vk_device_is_lost_no_report(dev));

   vk_queue_finish(&alias->vk);
   vk_queue_finish(&real->vk);
   vk_device_queue_list_finish(dev);
   vk_object_base_finish(&dev->base);
   free(alias);
   free(real);
   free(hdev);
   printf("wait_sparse_bind_inputs: PASS\n");
}

int
main(void)
{
   CHECK(mtx_init(&lock, mtx_plain) == thrd_success);
   CHECK(cnd_init(&cond) == thrd_success);
   for (unsigned mode = 0; mode < 16; mode++)
      run(mode);
   const enum agx_chip lock_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(lock_chips); i++) {
      for (unsigned case_id = 0; case_id < 4; case_id++)
         run_shared_lock_case(lock_chips[i], case_id);
      for (unsigned case_id = 0; case_id < 5; case_id++)
         run_shared_bind_lock_case(lock_chips[i], case_id);
   }
   puts("shared-queue sparse wait & VM_BIND lock release: PASS");
   test_wait_sparse_bind_inputs();
   cnd_destroy(&cond);
   mtx_destroy(&lock);
   return 0;
}
