/* SPDX-License-Identifier: MIT
 * Exercise error-path teardown after retryable VK_ERROR_OUT_OF_DEVICE_MEMORY
 * when another queue still holds a parked deferred or threaded wait-before-
 * signal submission on a non-lost device.
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "c11/threads.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_fence.h"
#include "vk_semaphore.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static mtx_t lock;
static cnd_t cond;
static int wait_entered;
static int submit_entered;
static int submit_release;
static int submit_finished;
static int submit_calls;
static int oom_once;
static int cmd_pool_quiesce_calls;
static int cmd_buf_quiesce_calls;

bool __real_vk_queue_quiesce_pending_cmd_pool(struct vk_queue *queue,
                                              const struct vk_command_pool *pool);
bool __wrap_vk_queue_quiesce_pending_cmd_pool(struct vk_queue *queue,
                                              const struct vk_command_pool *pool);
bool __real_vk_queue_quiesce_pending_cmd_buffer(
   struct vk_queue *queue, const struct vk_command_buffer *cmd);
bool __wrap_vk_queue_quiesce_pending_cmd_buffer(
   struct vk_queue *queue, const struct vk_command_buffer *cmd);

bool
__wrap_vk_queue_quiesce_pending_cmd_pool(struct vk_queue *queue,
                                         const struct vk_command_pool *pool)
{
   p_atomic_inc(&cmd_pool_quiesce_calls);
   return __real_vk_queue_quiesce_pending_cmd_pool(queue, pool);
}

bool
__wrap_vk_queue_quiesce_pending_cmd_buffer(struct vk_queue *queue,
                                           const struct vk_command_buffer *cmd)
{
   p_atomic_inc(&cmd_buf_quiesce_calls);
   return __real_vk_queue_quiesce_pending_cmd_buffer(queue, cmd);
}

struct test_sync {
   struct vk_sync base;
   uint64_t value;
   unsigned marker;
};

static void
set_flag(int *flag)
{
   mtx_lock(&lock);
   p_atomic_set(flag, 1);
   cnd_broadcast(&cond);
   mtx_unlock(&lock);
}

static void
await_flag(int *flag)
{
   mtx_lock(&lock);
   while (!p_atomic_read(flag))
      CHECK(cnd_wait(&cond, &lock) == thrd_success);
   mtx_unlock(&lock);
}

static VkResult
sync_init(struct vk_device *dev, struct vk_sync *sync, uint64_t initial_value)
{
   struct test_sync *ts = (struct test_sync *)sync;
   ts->value = initial_value;
   ts->marker = 0x51a7c0deu;
   return VK_SUCCESS;
}

static void
sync_finish(struct vk_device *dev, struct vk_sync *sync)
{
   struct test_sync *ts = (struct test_sync *)sync;
   ts->marker = 0xdeadbeefu;
}

static VkResult
sync_signal(struct vk_device *dev, struct vk_sync *sync, uint64_t value)
{
   struct test_sync *ts = (struct test_sync *)sync;
   CHECK(ts->marker == 0x51a7c0deu);
   if (sync->flags & VK_SYNC_IS_TIMELINE) {
      uint64_t cur = p_atomic_read(&ts->value);
      while (value > cur) {
         uint64_t prev = p_atomic_cmpxchg(&ts->value, cur, value);
         if (prev == cur)
            break;
         cur = prev;
      }
   } else {
      p_atomic_set(&ts->value, 1);
   }
   return VK_SUCCESS;
}

static VkResult
sync_reset(struct vk_device *dev, struct vk_sync *sync)
{
   struct test_sync *ts = (struct test_sync *)sync;
   CHECK(ts->marker == 0x51a7c0deu);
   p_atomic_set(&ts->value, 0);
   return VK_SUCCESS;
}

static VkResult
sync_get_value(struct vk_device *dev, struct vk_sync *sync, uint64_t *value)
{
   struct test_sync *ts = (struct test_sync *)sync;
   CHECK(ts->marker == 0x51a7c0deu);
   *value = p_atomic_read(&ts->value);
   return VK_SUCCESS;
}

static VkResult
sync_wait_many(struct vk_device *dev, uint32_t wait_count,
               const struct vk_sync_wait *waits, enum vk_sync_wait_flags flags,
               uint64_t abs_timeout_ns)
{
   for (uint32_t i = 0; i < wait_count; i++) {
      struct test_sync *ts = (struct test_sync *)waits[i].sync;
      CHECK(ts->marker == 0x51a7c0deu);
      uint64_t cur = p_atomic_read(&ts->value);
      bool done = (waits[i].sync->flags & VK_SYNC_IS_TIMELINE)
                     ? (cur >= waits[i].wait_value)
                     : (cur != 0);
      if (!done) {
         if (abs_timeout_ns != 0) {
            set_flag(&wait_entered);
            const struct timespec ts_sleep = {.tv_nsec = 2000000};
            thrd_sleep(&ts_sleep, NULL);
         }
         return VK_TIMEOUT;
      }
   }
   return VK_SUCCESS;
}

static const struct vk_sync_type sync_type = {
   .size = sizeof(struct test_sync),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL | VK_SYNC_FEATURE_WAIT_PENDING,
   .init = sync_init,
   .finish = sync_finish,
   .signal = sync_signal,
   .reset = sync_reset,
   .get_value = sync_get_value,
   .wait_many = sync_wait_many,
};

static VkResult
driver_submit_oom_or_ok(struct vk_queue *q, struct vk_queue_submit *s)
{
   p_atomic_inc(&submit_calls);
   if (p_atomic_xchg(&oom_once, 0))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   for (uint32_t i = 0; i < s->signal_count; i++) {
      if (s->signals[i].sync != NULL) {
         CHECK(vk_sync_signal(q->base.device, s->signals[i].sync,
                              s->signals[i].signal_value) == VK_SUCCESS);
      }
   }
   return VK_SUCCESS;
}

static VkResult
driver_submit_gated(struct vk_queue *q, struct vk_queue_submit *s)
{
   p_atomic_inc(&submit_calls);
   for (uint32_t i = 0; i < s->signal_count; i++) {
      if (s->signals[i].sync != NULL) {
         CHECK(vk_sync_signal(q->base.device, s->signals[i].sync,
                              s->signals[i].signal_value) == VK_SUCCESS);
      }
   }
   set_flag(&submit_entered);
   await_flag(&submit_release);
   p_atomic_set(&submit_finished, 1);
   return VK_SUCCESS;
}

struct env {
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   struct hk_queue qA;
   struct hk_queue qB;
   struct vk_semaphore *sem;
   struct vk_fence *fence;
};

static void
env_init(struct env *e, enum vk_queue_submit_mode submit_mode)
{
   memset(e, 0, sizeof(*e));
   e->pdev = calloc(1, sizeof(*e->pdev));
   e->dev = calloc(1, sizeof(*e->dev));
   CHECK(e->pdev && e->dev);

   static const struct vk_sync_type *const sync_types[] = {
      &sync_type,
      NULL,
   };
   e->pdev->vk.supported_sync_types = sync_types;

   struct vk_device *vk_dev = &e->dev->vk;
   vk_object_base_init(vk_dev, &vk_dev->base, VK_OBJECT_TYPE_DEVICE);
   vk_dev->alloc = *vk_default_allocator();
   vk_dev->physical = &e->pdev->vk;
   vk_dev->_lost.reported = true;
   vk_dev->submit_mode = submit_mode;
   vk_dev->timeline_mode = VK_DEVICE_TIMELINE_MODE_ASSISTED;
   vk_dev->command_buffer_ops = &hk_cmd_buffer_ops;
   vk_dev->dispatch_table.QueueWaitIdle = hk_QueueWaitIdle;
   vk_dev->dispatch_table.DestroySemaphore = hk_DestroySemaphore;
   vk_dev->dispatch_table.DestroyFence = hk_DestroyFence;
   CHECK(vk_device_queue_list_init(vk_dev) == VK_SUCCESS);

   e->dev->dev.fd = -1;
   e->dev->dev.chip = AGX_CHIP_G15C;
   hk_device_init_cmd_bos(e->dev);

   VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 2,
   };
   CHECK(vk_queue_init(&e->qA.vk, vk_dev, &qi, 0) == VK_SUCCESS);
   CHECK(vk_queue_init(&e->qB.vk, vk_dev, &qi, 1) == VK_SUCCESS);
   e->qA.vk.driver_submit = driver_submit_oom_or_ok;
   e->qB.vk.driver_submit = driver_submit_oom_or_ok;

   VkSemaphoreTypeCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = 0,
   };
   VkSemaphoreCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &tci,
   };
   VkSemaphore sem_h = VK_NULL_HANDLE;
   CHECK(vk_common_CreateSemaphore(hk_device_to_handle(e->dev), &sci, NULL,
                                   &sem_h) == VK_SUCCESS);
   e->sem = vk_semaphore_from_handle(sem_h);

   VkFenceCreateInfo fci = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence_h = VK_NULL_HANDLE;
   CHECK(vk_common_CreateFence(hk_device_to_handle(e->dev), &fci, NULL,
                               &fence_h) == VK_SUCCESS);
   e->fence = vk_fence_from_handle(fence_h);
}

static void
env_finish(struct env *e)
{
   if (e->sem) {
      hk_DestroySemaphore(hk_device_to_handle(e->dev),
                          vk_semaphore_to_handle(e->sem), NULL);
      e->sem = NULL;
   }
   if (e->fence) {
      hk_DestroyFence(hk_device_to_handle(e->dev),
                      vk_fence_to_handle(e->fence), NULL);
      e->fence = NULL;
   }
   vk_queue_finish(&e->qB.vk);
   vk_queue_finish(&e->qA.vk);
   hk_device_finish_cmd_bos(e->dev);
   vk_device_queue_list_finish(&e->dev->vk);
   vk_object_base_finish(&e->dev->vk.base);
   free(e->dev);
   free(e->pdev);
}

/* Case 1: Queue B parks an inline deferred wait-before-signal on private
 * timeline semaphore S; Queue A then returns retryable OUT_OF_DEVICE_MEMORY
 * (device is NOT lost). Error-path teardown destroys S and then calls
 * vkDeviceWaitIdle() + queue/device teardown. Must not UAF S or assert. */
static void
test_deferred_oom_semaphore_destroy_then_wait_idle(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND);
   wait_entered = submit_calls = 0;

   VkSemaphoreSubmitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 wait_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &wait_submit,
                                VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(e.qB.vk.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE);
   CHECK(p_atomic_read(&e.qB.vk.submit.deferred_count) == 1);

   /* Signaling queue hits retryable OOM (device stays non-lost). */
   p_atomic_set(&oom_once, 1);
   VkSemaphoreSubmitInfo sig_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 sig_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qA.vk), 1, &sig_submit,
                                VK_NULL_HANDLE) ==
         VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   /* Error-path teardown destroys S, then DeviceWaitIdle + queue teardown. */
   hk_DestroySemaphore(hk_device_to_handle(e.dev),
                       vk_semaphore_to_handle(e.sem), NULL);
   e.sem = NULL;

   VkResult idle_res = hk_DeviceWaitIdle(hk_device_to_handle(e.dev));
   CHECK(idle_res == VK_ERROR_DEVICE_LOST);
   CHECK(vk_queue_is_empty(&e.qB.vk));

   env_finish(&e);
   printf("deferred_oom_semaphore_destroy_then_wait_idle: PASS\n");
}

/* Case 2: Same retryable OOM unwind when Queue B has escalated to THREADED
 * mode and its submit worker is actively polling S. */
static void
test_threaded_oom_semaphore_destroy(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND);
   wait_entered = submit_calls = 0;

   VkSemaphoreSubmitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 wait_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &wait_submit,
                                VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(vk_queue_enable_submit_thread(&e.qB.vk) == VK_SUCCESS);
   await_flag(&wait_entered);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   /* Destroy S while qB worker is actively polling it. */
   hk_DestroySemaphore(hk_device_to_handle(e.dev),
                       vk_semaphore_to_handle(e.sem), NULL);
   e.sem = NULL;
   CHECK(vk_queue_is_empty(&e.qB.vk));
   CHECK(vk_device_is_lost_no_report(&e.dev->vk));

   env_finish(&e);
   printf("threaded_oom_semaphore_destroy: PASS\n");
}

/* Case 3: Command pool destruction while a parked wait-before-signal
 * submission still holds a command buffer from that pool on a non-lost device.
 */
static void
test_deferred_oom_cmd_pool_destroy(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND);
   wait_entered = submit_calls = 0;

   VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0,
   };
   VkCommandPool pool_h = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(hk_device_to_handle(e.dev), &pci, NULL,
                              &pool_h) == VK_SUCCESS);

   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool_h,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb_h = VK_NULL_HANDLE;
   CHECK(vk_common_AllocateCommandBuffers(hk_device_to_handle(e.dev), &cbai,
                                          &cb_h) == VK_SUCCESS);

   VkSemaphoreSubmitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkCommandBufferSubmitInfo cb_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cb_h,
   };
   VkSubmitInfo2 wait_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_info,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cb_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &wait_submit,
                                VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(p_atomic_read(&e.qB.vk.submit.deferred_count) == 1);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   /* Unwind destroys command pool first while S is still alive. */
   hk_DestroyCommandPool(hk_device_to_handle(e.dev), pool_h, NULL);
   CHECK(vk_queue_is_empty(&e.qB.vk));
   CHECK(vk_device_is_lost_no_report(&e.dev->vk));

   env_finish(&e);
   printf("deferred_oom_cmd_pool_destroy: PASS\n");
}

/* Case 4: Direct queue/device teardown while a parked deferred submission is
 * still queued on a non-lost device (without destroying S beforehand). */
static void
test_direct_finish_with_parked_deferred(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND);
   wait_entered = submit_calls = 0;

   VkSemaphoreSubmitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 wait_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &wait_submit,
                                vk_fence_to_handle(e.fence)) == VK_SUCCESS);
   CHECK(p_atomic_read(&e.qB.vk.submit.deferred_count) == 1);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   /* Tear down queues directly while S and fence are still alive. */
   vk_queue_finish(&e.qB.vk);
   vk_queue_finish(&e.qA.vk);
   CHECK(p_atomic_read(&e.dev->vk.deferred_submit_count) == 0);

   hk_DestroySemaphore(hk_device_to_handle(e.dev),
                       vk_semaphore_to_handle(e.sem), NULL);
   hk_DestroyFence(hk_device_to_handle(e.dev),
                   vk_fence_to_handle(e.fence), NULL);
   hk_device_finish_cmd_bos(e.dev);
   vk_device_queue_list_finish(&e.dev->vk);
   vk_object_base_finish(&e.dev->vk.base);
   free(e.dev);
   free(e.pdev);
   printf("direct_finish_with_parked_deferred: PASS\n");
}

/* Case 5: vk_queue_stop_submissions on a THREADED queue blocked on an
 * unsatisfied wait exits cleanly instead of hanging vkDestroyDevice. */
static void
test_stop_submissions_threaded_unsatisfied(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND);
   wait_entered = submit_calls = 0;

   VkSemaphoreSubmitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 wait_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &wait_submit,
                                VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(vk_queue_enable_submit_thread(&e.qB.vk) == VK_SUCCESS);
   await_flag(&wait_entered);

   vk_queue_stop_submissions(&e.qB.vk);
   CHECK(e.qB.vk.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE);
   CHECK(vk_queue_is_empty(&e.qB.vk));

   env_finish(&e);
   printf("stop_submissions_threaded_unsatisfied: PASS\n");
}

struct stop_args {
   struct vk_queue *queue;
   int done;
};

static int
stop_thread_fn(void *data)
{
   struct stop_args *args = data;
   vk_queue_stop_submissions(args->queue);
   p_atomic_set(&args->done, 1);
   return 0;
}

/* Case 6: vk_queue_stop_submissions waits for an in-flight driver_submit to
 * finish before returning, without falsely losing a healthy device. */
static void
test_stop_submissions_joins_inflight_driver_submit(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED);
   submit_entered = submit_release = submit_finished = submit_calls = 0;
   e.qB.vk.driver_submit = driver_submit_gated;

   VkSubmitInfo2 submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &submit,
                                VK_NULL_HANDLE) == VK_SUCCESS);
   await_flag(&submit_entered);

   struct stop_args args = {.queue = &e.qB.vk, .done = 0};
   thrd_t thr;
   CHECK(thrd_create(&thr, stop_thread_fn, &args) == thrd_success);

   const struct timespec delay = {.tv_nsec = 80000000};
   thrd_sleep(&delay, NULL);
   CHECK(!p_atomic_read(&args.done));
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   set_flag(&submit_release);
   CHECK(thrd_join(thr, NULL) == thrd_success);
   CHECK(p_atomic_read(&submit_finished) == 1);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));
   CHECK(e.qB.vk.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE);

   env_finish(&e);
   printf("stop_submissions_joins_inflight_driver_submit: PASS\n");
}

/* Case 7 (negative): Destroying an unrelated semaphore while Queue B holds a
 * parked wait-before-signal on S must NOT disturb Queue B or lose the device.
 */
static void
test_unrelated_semaphore_destroy_preserves_parked_submit(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND);
   wait_entered = submit_calls = 0;

   VkSemaphoreTypeCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = 0,
   };
   VkSemaphoreCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &tci,
   };
   VkSemaphore other_sem = VK_NULL_HANDLE;
   CHECK(vk_common_CreateSemaphore(hk_device_to_handle(e.dev), &sci, NULL,
                                   &other_sem) == VK_SUCCESS);

   VkSemaphoreSubmitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 wait_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &wait_submit,
                                VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(p_atomic_read(&e.qB.vk.submit.deferred_count) == 1);

   /* Destroy unrelated semaphore: must not touch qB or lose the device. */
   hk_DestroySemaphore(hk_device_to_handle(e.dev), other_sem, NULL);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));
   CHECK(p_atomic_read(&e.qB.vk.submit.deferred_count) == 1);

   /* Now signal S on qA: qB flushes cleanly! */
   VkSemaphoreSubmitInfo sig_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkSubmitInfo2 sig_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qA.vk), 1, &sig_submit,
                                VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));
   CHECK(p_atomic_read(&e.qB.vk.submit.deferred_count) == 0);
   CHECK(p_atomic_read(&submit_calls) == 2);

   env_finish(&e);
   printf("unrelated_semaphore_destroy_preserves_parked_submit: PASS\n");
}

/* Case 8: Mock/partial devices that zero-initialize struct hk_device without
 * initializing dev->vk.queues must safely no-op in quiesce helpers. */
static void
test_uninitialized_queue_list_safe(void)
{
   struct hk_device dev = {0};
   hk_device_quiesce_lost_submissions(&dev);
   hk_device_quiesce_sync_submissions(&dev, NULL, NULL);
   hk_device_quiesce_cmd_pool_submissions(&dev, NULL);
   hk_device_quiesce_cmd_buffer_submissions(&dev, NULL);
   hk_device_quiesce_buffer_submissions(&dev, VK_NULL_HANDLE);
   hk_device_quiesce_image_submissions(&dev, VK_NULL_HANDLE);
   hk_device_quiesce_memory_submissions(&dev, VK_NULL_HANDLE);
   p_atomic_set(&dev.vk._lost.lost, 1);
   hk_device_quiesce_lost_submissions(&dev);
   hk_device_quiesce_sync_submissions(&dev, NULL, NULL);
   printf("uninitialized_queue_list_safe: PASS\n");
}

/* Case 9: Threaded queue Q completes signalling the fence for pool A while its
 * submitted entry is still at the head of Q's submit list (head_waits_completed
 * == 1). The app observes the fence, destroys pool A (freeing cbA), and then
 * destroys an unrelated pool B. Quiesce must skip the already-submitted head
 * before calling match(), so cbA->pool is never dereferenced. */
static void
test_submitted_head_freed_cmd_pool_no_uaf(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND);
   wait_entered = submit_entered = submit_release = submit_finished = 0;
   submit_calls = 0;

   CHECK(vk_queue_enable_submit_thread(&e.qA.vk) == VK_SUCCESS);
   e.qA.vk.driver_submit = driver_submit_gated;

   VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = 0,
   };
   VkCommandPool poolA = VK_NULL_HANDLE, poolB = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(hk_device_to_handle(e.dev), &pci, NULL,
                              &poolA) == VK_SUCCESS);
   CHECK(hk_CreateCommandPool(hk_device_to_handle(e.dev), &pci, NULL,
                              &poolB) == VK_SUCCESS);

   VkCommandBufferAllocateInfo cbaiA = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = poolA,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cbA = VK_NULL_HANDLE;
   CHECK(vk_common_AllocateCommandBuffers(hk_device_to_handle(e.dev), &cbaiA,
                                          &cbA) == VK_SUCCESS);

   VkCommandBufferSubmitInfo cb_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cbA,
   };
   VkSubmitInfo2 sig_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cb_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qA.vk), 1, &sig_submit,
                                vk_fence_to_handle(e.fence)) == VK_SUCCESS);

   await_flag(&submit_entered);
   CHECK(p_atomic_read(&e.qA.vk.submit.head_waits_completed) == 1);

   /* Legal: fence is signalled, destroy pool A (frees cbA). */
   VkFence f_h = vk_fence_to_handle(e.fence);
   CHECK(vk_common_WaitForFences(hk_device_to_handle(e.dev), 1, &f_h, VK_TRUE,
                                 UINT64_MAX) == VK_SUCCESS);
   hk_DestroyCommandPool(hk_device_to_handle(e.dev), poolA, NULL);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   /* Destroy unrelated pool B while qA's completed head still points to freed
    * cbA: must skip submitted head without dereferencing cbA->pool. */
   hk_DestroyCommandPool(hk_device_to_handle(e.dev), poolB, NULL);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   set_flag(&submit_release);
   env_finish(&e);
   CHECK(p_atomic_read(&submit_finished) == 1);
   printf("submitted_head_freed_cmd_pool_no_uaf: PASS\n");
}

/* Case 10: Pool destruction and RELEASE_RESOURCES pool reset perform one
 * pool-wide quiesce across device queues without repeating per-buffer scans in
 * hk_destroy_cmd_buffer(), while preserving parked-submission protection and
 * per-buffer quiesce for individual resets/trims. */
static void
test_cmd_pool_destroy_and_reset_quiesce_once(void)
{
   struct env e;
   env_init(&e, VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND);
   e.dev->vk.dispatch_table.AllocateCommandBuffers =
      vk_common_AllocateCommandBuffers;
   wait_entered = submit_calls = 0;

   VkDevice dev_h = hk_device_to_handle(e.dev);
   CHECK(vk_queue_enable_submit_thread(&e.qB.vk) == VK_SUCCESS);

   VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   VkCommandPool other_pool = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(dev_h, &pci, NULL, &other_pool) == VK_SUCCESS);
   VkCommandBufferAllocateInfo other_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = other_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer other_cb = VK_NULL_HANDLE;
   CHECK(vk_common_AllocateCommandBuffers(dev_h, &other_ai, &other_cb) ==
         VK_SUCCESS);

   /* Park an unrelated submission on threaded qB so every quiesce scans qB. */
   VkSemaphoreSubmitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(e.sem),
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   VkCommandBufferSubmitInfo other_cbsi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = other_cb,
   };
   VkSubmitInfo2 park_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_info,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &other_cbsi,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &park_submit,
                                VK_NULL_HANDLE) == VK_SUCCESS);
   await_flag(&wait_entered);

   VkCommandPool pool = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(dev_h, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cbs[16];
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = ARRAY_SIZE(cbs),
   };
   CHECK(vk_common_AllocateCommandBuffers(dev_h, &cbai, cbs) == VK_SUCCESS);

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   for (uint32_t i = 0; i < ARRAY_SIZE(cbs); i++) {
      CHECK(hk_BeginCommandBuffer(cbs[i], &bi) == VK_SUCCESS);
      CHECK(hk_EndCommandBuffer(cbs[i]) == VK_SUCCESS);
   }

   /* Recycle half into free_command_buffers, leaving 8 live + 8 recycled. */
   vk_common_FreeCommandBuffers(dev_h, pool, 8, &cbs[8]);

   p_atomic_set(&cmd_pool_quiesce_calls, 0);
   p_atomic_set(&cmd_buf_quiesce_calls, 0);
   CHECK(hk_ResetCommandPool(dev_h, pool,
                             VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&cmd_pool_quiesce_calls) == 2);
   CHECK(p_atomic_read(&cmd_buf_quiesce_calls) == 0);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   /* After pool reset returns, individual reset and trim still quiesce per CB. */
   CHECK(hk_BeginCommandBuffer(cbs[0], &bi) == VK_SUCCESS);
   CHECK(hk_EndCommandBuffer(cbs[0]) == VK_SUCCESS);
   p_atomic_set(&cmd_pool_quiesce_calls, 0);
   p_atomic_set(&cmd_buf_quiesce_calls, 0);
   CHECK(vk_common_ResetCommandBuffer(cbs[0], 0) == VK_SUCCESS);
   CHECK(p_atomic_read(&cmd_pool_quiesce_calls) == 0);
   CHECK(p_atomic_read(&cmd_buf_quiesce_calls) == 2);

   vk_common_FreeCommandBuffers(dev_h, pool, 1, &cbs[0]);
   p_atomic_set(&cmd_pool_quiesce_calls, 0);
   p_atomic_set(&cmd_buf_quiesce_calls, 0);
   hk_TrimCommandPool(dev_h, pool, 0);
   CHECK(p_atomic_read(&cmd_pool_quiesce_calls) == 0);
   CHECK(p_atomic_read(&cmd_buf_quiesce_calls) == 2);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   /* Pool destroy with both live and recycled CBs scans once, not N+1 times. */
   VkCommandBuffer extra[8];
   VkCommandBufferAllocateInfo extra_ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = ARRAY_SIZE(extra),
   };
   CHECK(vk_common_AllocateCommandBuffers(dev_h, &extra_ai, extra) ==
         VK_SUCCESS);
   vk_common_FreeCommandBuffers(dev_h, pool, 4, &extra[4]);

   p_atomic_set(&cmd_pool_quiesce_calls, 0);
   p_atomic_set(&cmd_buf_quiesce_calls, 0);
   hk_DestroyCommandPool(dev_h, pool, NULL);
   CHECK(p_atomic_read(&cmd_pool_quiesce_calls) == 2);
   CHECK(p_atomic_read(&cmd_buf_quiesce_calls) == 0);
   CHECK(!vk_device_is_lost_no_report(&e.dev->vk));

   /* Parked submission referencing one CB in a multi-CB pool is still quiesced
    * and drained by the single pool-wide check before any CB is freed. */
   VkCommandPool pool2 = VK_NULL_HANDLE;
   CHECK(hk_CreateCommandPool(dev_h, &pci, NULL, &pool2) == VK_SUCCESS);
   VkCommandBuffer cbs2[8];
   VkCommandBufferAllocateInfo cbai2 = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool2,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = ARRAY_SIZE(cbs2),
   };
   CHECK(vk_common_AllocateCommandBuffers(dev_h, &cbai2, cbs2) == VK_SUCCESS);
   VkCommandBufferSubmitInfo cbs2_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cbs2[5],
   };
   VkSubmitInfo2 parked2 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cbs2_info,
   };
   CHECK(vk_common_QueueSubmit2(vk_queue_to_handle(&e.qB.vk), 1, &parked2,
                                VK_NULL_HANDLE) == VK_SUCCESS);

   p_atomic_set(&cmd_pool_quiesce_calls, 0);
   p_atomic_set(&cmd_buf_quiesce_calls, 0);
   hk_DestroyCommandPool(dev_h, pool2, NULL);
   CHECK(p_atomic_read(&cmd_pool_quiesce_calls) == 2);
   CHECK(p_atomic_read(&cmd_buf_quiesce_calls) == 0);
   CHECK(vk_device_is_lost_no_report(&e.dev->vk));
   mtx_lock(&e.qB.vk.submit.mutex);
   CHECK(list_is_empty(&e.qB.vk.submit.submits));
   mtx_unlock(&e.qB.vk.submit.mutex);

   hk_DestroyCommandPool(dev_h, other_pool, NULL);
   env_finish(&e);
   printf("cmd_pool_destroy_and_reset_quiesce_once: PASS\n");
}

int
main(void)
{
   CHECK(mtx_init(&lock, mtx_plain) == thrd_success);
   CHECK(cnd_init(&cond) == thrd_success);

   test_deferred_oom_semaphore_destroy_then_wait_idle();
   test_threaded_oom_semaphore_destroy();
   test_deferred_oom_cmd_pool_destroy();
   test_direct_finish_with_parked_deferred();
   test_stop_submissions_threaded_unsatisfied();
   test_stop_submissions_joins_inflight_driver_submit();
   test_unrelated_semaphore_destroy_preserves_parked_submit();
   test_uninitialized_queue_list_safe();
   test_submitted_head_freed_cmd_pool_no_uaf();
   test_cmd_pool_destroy_and_reset_quiesce_once();

   cnd_destroy(&cond);
   mtx_destroy(&lock);
   return 0;
}
