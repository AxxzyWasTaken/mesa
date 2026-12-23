/* SPDX-License-Identifier: MIT */
/* The runtime merges the batches of one vkQueueSubmit2 call. A batch that
 * waits for a timeline value without a pending signal must stay separate from
 * the command buffers before it: the host may signal the value only after it
 * has seen them run. Other waits must still merge.
 */
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "util/os_time.h"

#include <stdio.h>
#include <stdlib.h>

struct test_sync {
   struct vk_sync base;
   uint64_t value;
};

/* Command buffers of each driver submission, in order. */
static uint32_t cmd_counts[8];
static int submit_calls;

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "%s\n", message);
      exit(EXIT_FAILURE);
   }
}

static void
wait_for_submits(int target, const char *message)
{
   const int64_t deadline = os_time_get_nano() + 5 * ONE_SECOND_IN_NS;
   while (p_atomic_read(&submit_calls) < target) {
      require(os_time_get_nano() < deadline, message);
      const struct timespec delay = { .tv_nsec = 1000000 };
      thrd_sleep(&delay, NULL);
   }
}

static VkResult
test_submit(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   const int call = p_atomic_read(&submit_calls);
   require(call < (int)ARRAY_SIZE(cmd_counts), "too many driver submissions");
   p_atomic_set(&cmd_counts[call], submit->command_buffer_count);
   p_atomic_inc(&submit_calls);
   return VK_SUCCESS;
}

static VkResult
test_init(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   p_atomic_set(&((struct test_sync *)sync)->value, value);
   return VK_SUCCESS;
}

static void
test_finish(struct vk_device *device, struct vk_sync *sync)
{
}

static VkResult
test_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   const bool timeline = vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE;
   p_atomic_set(&((struct test_sync *)sync)->value, timeline ? value : 1);
   return VK_SUCCESS;
}

static VkResult
test_get_value(struct vk_device *device, struct vk_sync *sync, uint64_t *value)
{
   *value = p_atomic_read(&((struct test_sync *)sync)->value);
   return VK_SUCCESS;
}

static VkResult
test_reset(struct vk_device *device, struct vk_sync *sync)
{
   p_atomic_set(&((struct test_sync *)sync)->value, 0);
   return VK_SUCCESS;
}

static VkResult
test_move(struct vk_device *device, struct vk_sync *dst, struct vk_sync *src)
{
   const uint64_t value = p_atomic_read(&((struct test_sync *)src)->value);
   p_atomic_set(&((struct test_sync *)dst)->value, value);
   return test_reset(device, src);
}

static VkResult
test_wait(struct vk_device *device, struct vk_sync *sync, uint64_t value,
          enum vk_sync_wait_flags flags, uint64_t abs_timeout_ns)
{
   const bool timeline = vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE;
   const uint64_t target = timeline ? value : 1;
   while (p_atomic_read(&((struct test_sync *)sync)->value) < target) {
      if ((uint64_t)os_time_get_nano() >= abs_timeout_ns)
         return VK_TIMEOUT;
      const struct timespec delay = { .tv_nsec = 1000000 };
      thrd_sleep(&delay, NULL);
   }
   return VK_SUCCESS;
}

static struct vk_semaphore *
create_sem(struct vk_device *device, const struct vk_sync_type *type,
           VkSemaphoreType sem_type, enum vk_sync_flags flags, uint64_t value)
{
   struct vk_semaphore *sem =
      calloc(1, offsetof(struct vk_semaphore, permanent) + type->size);
   require(sem != NULL, "semaphore allocation failed");
   vk_object_base_init(device, &sem->base, VK_OBJECT_TYPE_SEMAPHORE);
   sem->type = sem_type;
   require(vk_sync_init(device, &sem->permanent, type, flags, value) ==
              VK_SUCCESS,
           "sync initialization failed");
   return sem;
}

static void
destroy_sem(struct vk_device *device, struct vk_semaphore *sem)
{
   vk_sync_finish(device, &sem->permanent);
   vk_object_base_finish(&sem->base);
   free(sem);
}

static void
host_signal(struct vk_device *device, struct vk_semaphore *sem, uint64_t value)
{
   const VkSemaphoreSignalInfo info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(sem),
      .value = value,
   };
   require(vk_common_SignalSemaphore(vk_device_to_handle(device), &info) ==
              VK_SUCCESS,
           "host signal failed");
}

/* Submit two batches in one call. Both have a command buffer, or only the
 * second one if first_waits is set. The second one waits for `value`, the
 * first one for `value - 1` if first_waits is set and for nothing otherwise.
 */
static void
submit_pair(struct vk_queue *queue, struct vk_command_buffer *cmd,
            struct vk_semaphore *sem, uint64_t value, bool first_waits)
{
   const VkCommandBufferSubmitInfo buffer = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = vk_command_buffer_to_handle(cmd),
   };
   const VkSemaphoreSubmitInfo waits[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(sem),
         .value = first_waits ? value - 1 : 0,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(sem),
         .value = value,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      },
   };
   const VkSubmitInfo2 submits[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .waitSemaphoreInfoCount = first_waits ? 1 : 0,
         .pWaitSemaphoreInfos = &waits[0],
         .commandBufferInfoCount = first_waits ? 0 : 1,
         .pCommandBufferInfos = &buffer,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .waitSemaphoreInfoCount = 1,
         .pWaitSemaphoreInfos = &waits[1],
         .commandBufferInfoCount = 1,
         .pCommandBufferInfos = &buffer,
      },
   };
   require(vk_common_QueueSubmit2(vk_queue_to_handle(queue), ARRAY_SIZE(submits),
                                  submits, VK_NULL_HANDLE) == VK_SUCCESS,
           "vkQueueSubmit2 failed");
}

static void
run(const char *name, bool native, enum vk_sync_flags sharing)
{
   /* A native timeline hands unsignaled waits to the driver and need not
    * support WAIT_PENDING.
    */
   const struct vk_sync_type type = {
      .size = sizeof(struct test_sync),
      .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
                  VK_SYNC_FEATURE_CPU_RESET | VK_SYNC_FEATURE_CPU_SIGNAL |
                  (native ? VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL :
                            VK_SYNC_FEATURE_WAIT_PENDING),
      .init = test_init,
      .finish = test_finish,
      .signal = test_signal,
      .get_value = test_get_value,
      .reset = test_reset,
      .move = test_move,
      .wait = test_wait,
   };
   const struct vk_sync_type *const sync_types[] = { &type, NULL };
   struct vk_physical_device physical = {
      .supported_sync_types = sync_types,
   };
   struct vk_device device = {
      .alloc = *vk_default_allocator(),
      .physical = &physical,
      .submit_mode = native ? VK_QUEUE_SUBMIT_MODE_IMMEDIATE :
                              VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND,
      .timeline_mode = native ? VK_DEVICE_TIMELINE_MODE_NATIVE :
                                VK_DEVICE_TIMELINE_MODE_ASSISTED,
   };
   vk_object_base_init(NULL, &device.base, VK_OBJECT_TYPE_DEVICE);
   device._lost.reported = true;
   require(vk_device_queue_list_init(&device) == VK_SUCCESS,
           "queue list initialization failed");
   struct vk_queue queue;
   const VkDeviceQueueCreateInfo create = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
   };
   require(vk_queue_init(&queue, &device, &create, 0) == VK_SUCCESS,
           "queue initialization failed");
   queue.driver_submit = test_submit;

   struct vk_command_pool pool = { .queue_family_index = 0 };
   struct vk_command_buffer *cmd = calloc(1, sizeof(*cmd));
   require(cmd != NULL, "command buffer allocation failed");
   vk_object_base_init(&device, &cmd->base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->pool = &pool;
   cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;

   struct vk_semaphore *timeline =
      create_sem(&device, &type, VK_SEMAPHORE_TYPE_TIMELINE,
                 VK_SYNC_IS_TIMELINE | sharing, 0);
   struct vk_semaphore *binary =
      create_sem(&device, &type, VK_SEMAPHORE_TYPE_BINARY, 0, 1);

   p_atomic_set(&submit_calls, 0);

   /* Nobody has signaled the value: the first batch must run without it. */
   submit_pair(&queue, cmd, timeline, 1, false);
   wait_for_submits(1, "the second batch's wait holds the first batch");
   require(p_atomic_read(&cmd_counts[0]) == 1,
           "batches were merged across an unresolved timeline wait");
   require(native || p_atomic_read(&submit_calls) == 1,
           "the second batch did not wait for the host");
   host_signal(&device, timeline, 1);
   wait_for_submits(2, "the second batch did not run after the host signal");
   require(p_atomic_read(&cmd_counts[1]) == 1,
           "the second batch lost its command buffer");

   /* The same wait is resolved now. */
   submit_pair(&queue, cmd, timeline, 1, false);
   wait_for_submits(3, "batches with a resolved timeline wait did not run");
   require(p_atomic_read(&cmd_counts[2]) == 2,
           "a resolved timeline wait prevented the merge");

   submit_pair(&queue, cmd, binary, 0, false);
   wait_for_submits(4, "batches with a binary wait did not run");
   require(p_atomic_read(&cmd_counts[3]) == 2,
           "a binary wait prevented the merge");

   /* A first batch that only waits has nothing to run early. */
   submit_pair(&queue, cmd, timeline, 2, true);
   host_signal(&device, timeline, 2);
   wait_for_submits(5, "batches behind a wait-only batch did not run");
   require(p_atomic_read(&cmd_counts[4]) == 1,
           "a wait-only batch was not merged");

   vk_queue_finish(&queue);
   require(p_atomic_read(&submit_calls) == 5, "unexpected driver submission");
   destroy_sem(&device, binary);
   destroy_sem(&device, timeline);
   vk_object_base_finish(&cmd->base);
   free(cmd);
   vk_device_queue_list_finish(&device);
   vk_object_base_finish(&device.base);
   printf("%s: PASS\n", name);
}

int
main(void)
{
   run("private timeline, parked inline", false, 0);
   run("shareable timeline, submit thread", false, VK_SYNC_IS_SHAREABLE);
   run("native timeline", true, 0);
   return EXIT_SUCCESS;
}
