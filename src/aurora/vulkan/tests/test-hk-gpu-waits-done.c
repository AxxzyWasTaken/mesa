/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "hk_device.h"
#include "hk_gpu_waits.h"
#include "hk_physical_device.h"
#include "hk_queue.h"

static unsigned checks = 0;
static unsigned failures = 0;

#define T(name, cond)                                                          \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s (%s:%d)\n", (name), __FILE__, __LINE__);    \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static VkResult mock_wait_result = VK_SUCCESS;
static uint64_t mock_get_value = 0;
static struct hk_queue *mock_wait_submit_queue;
static uint64_t mock_wait_submit_point;
static VkResult mock_opaque_fd_result = VK_SUCCESS;
static VkResult mock_forward_result;

static const struct hk_sync_done_tag *
find_done_tag(const struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i) {
      if (gw->done_tags[i].sync == sync)
         return &gw->done_tags[i];
   }
   return NULL;
}

static bool
has_done_tag(const struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   return find_done_tag(gw, sync) != NULL;
}

static const struct hk_gpu_wait_timeline *
find_timeline(const struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i) {
      if (gw->timelines[i].sync == sync)
         return &gw->timelines[i];
   }
   return NULL;
}

static void
publish_completion_ordered(struct hk_device *dev, struct hk_queue *queue,
                           uint64_t point, unsigned ordered, uint32_t count,
                           const struct vk_sync_signal *signals)
{
   const uint64_t token = hk_gpu_waits_begin_submit(dev, count, signals);
   hk_gpu_waits_end_submit(dev, queue, token, count, signals, VK_SUCCESS,
                           ordered, point);
}

static void
publish_completion(struct hk_device *dev, struct hk_queue *queue,
                   uint64_t point, uint32_t count,
                   const struct vk_sync_signal *signals)
{
   publish_completion_ordered(dev, queue, point, HK_GPU_WAITS_ORDERED_ALL,
                              count, signals);
}

static const struct hk_gpu_wait_tag *
find_wait_tag(const struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_GPU_WAIT_TAGS; ++i) {
      if (gw->tags[i].sync == sync)
         return &gw->tags[i];
   }
   return NULL;
}

static unsigned
count_reservations(const struct hk_gpu_waits *gw)
{
   unsigned n = 0;
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i)
      n += gw->reserved[i].sync != NULL;
   return n;
}

struct thread_gate {
   mtx_t mutex;
   cnd_t ready;
   bool entered;
};

static void
thread_gate_init(struct thread_gate *gate)
{
   gate->entered = false;
   if (mtx_init(&gate->mutex, mtx_plain) != thrd_success ||
       cnd_init(&gate->ready) != thrd_success)
      abort();
}

static void
thread_gate_enter(struct thread_gate *gate)
{
   mtx_lock(&gate->mutex);
   gate->entered = true;
   cnd_signal(&gate->ready);
   mtx_unlock(&gate->mutex);
}

static void
thread_gate_wait(struct thread_gate *gate)
{
   mtx_lock(&gate->mutex);
   while (!gate->entered)
      cnd_wait(&gate->ready, &gate->mutex);
   mtx_unlock(&gate->mutex);
}

static void
thread_gate_finish(struct thread_gate *gate)
{
   cnd_destroy(&gate->ready);
   mtx_destroy(&gate->mutex);
}

static struct thread_gate *mock_wait_gate;
static struct thread_gate *mock_export_gate;
static struct thread_gate *mock_export_entered;

static VkResult
mock_init(struct vk_device *vk, struct vk_sync *sync, uint64_t initial_value)
{
   return VK_SUCCESS;
}

static void
mock_finish(struct vk_device *vk, struct vk_sync *sync)
{
}

static VkResult
mock_signal(struct vk_device *vk, struct vk_sync *sync, uint64_t value)
{
   struct hk_device *dev = container_of(vk, struct hk_device, vk);
   simple_mtx_assert_locked(&dev->gpu_waits.lock);
   T("completion tag cleared before base signal",
     !has_done_tag(&dev->gpu_waits, sync));
   return VK_SUCCESS;
}

static VkResult
mock_signal_many(struct vk_device *vk, uint32_t count,
                 const struct vk_sync_signal *signals)
{
   return VK_SUCCESS;
}

static VkResult
mock_reset(struct vk_device *vk, struct vk_sync *sync)
{
   struct hk_device *dev = container_of(vk, struct hk_device, vk);
   simple_mtx_assert_locked(&dev->gpu_waits.lock);
   T("completion tag cleared before base reset",
     !has_done_tag(&dev->gpu_waits, sync));
   return VK_SUCCESS;
}

static VkResult
mock_reset_many(struct vk_device *vk, uint32_t count,
                struct vk_sync *const *syncs)
{
   return VK_SUCCESS;
}

static VkResult
mock_move(struct vk_device *vk, struct vk_sync *dst, struct vk_sync *src)
{
   return VK_SUCCESS;
}

static VkResult
mock_wait(struct vk_device *vk, struct vk_sync *sync, uint64_t wait_value,
          enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   if (mock_wait_submit_queue) {
      struct hk_device *dev = container_of(vk, struct hk_device, vk);
      const struct vk_sync_signal signal = {.sync = sync, .signal_value = wait_value};
      publish_completion(dev, mock_wait_submit_queue,
                                   mock_wait_submit_point, 1, &signal);
   }
   if (mock_wait_gate)
      thread_gate_enter(mock_wait_gate);
   return mock_wait_result;
}

static VkResult
mock_wait_many(struct vk_device *vk, uint32_t wait_count,
               const struct vk_sync_wait *waits,
               enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   if (wait_count)
      return mock_wait(vk, waits[0].sync, waits[0].wait_value, wait_flags,
                       abs_timeout_ns);
   return mock_wait_result;
}

static VkResult
mock_get_value_fn(struct vk_device *vk, struct vk_sync *sync, uint64_t *value)
{
   *value = mock_get_value;
   return mock_wait_result;
}

static VkResult
mock_import_fd(struct vk_device *vk, struct vk_sync *sync, int fd)
{
   return VK_SUCCESS;
}

static VkResult
mock_export_fd(struct vk_device *vk, struct vk_sync *sync, int *fd)
{
   *fd = -1;
   return VK_SUCCESS;
}

static VkResult
mock_import_opaque_fd(struct vk_device *vk, struct vk_sync *sync, int fd)
{
   struct hk_device *dev = container_of(vk, struct hk_device, vk);
   simple_mtx_assert_locked(&dev->gpu_waits.lock);
   const struct hk_sync_done_tag *tag = find_done_tag(&dev->gpu_waits, sync);
   T("active completion tag cleared before base opaque import",
     !tag || (tag->is_timeline && tag->multi_queue && !tag->hist_count));
   return mock_opaque_fd_result;
}

static VkResult
mock_export_opaque_fd(struct vk_device *vk, struct vk_sync *sync, int *fd)
{
   struct hk_device *dev = container_of(vk, struct hk_device, vk);
   simple_mtx_assert_locked(&dev->gpu_waits.lock);
   const struct hk_sync_done_tag *tag = find_done_tag(&dev->gpu_waits, sync);
   T("active completion tag cleared before base opaque export",
     !tag || (tag->is_timeline && tag->multi_queue && !tag->hist_count));
   if (mock_export_gate) {
      thread_gate_enter(mock_export_entered);
      thread_gate_wait(mock_export_gate);
   }
   *fd = -1;
   return mock_opaque_fd_result;
}

struct test_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_queue q1;
   struct hk_queue q2;
};

static struct test_fixture *
new_fixture(void)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   if (!f)
      abort();

   f->pdev.syncobj_base_type = (struct vk_sync_type){
      .size = sizeof(struct vk_sync),
      .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_WAIT_ANY |
                  VK_SYNC_FEATURE_WAIT_PENDING | VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_CPU_SIGNAL,
      .init = mock_init,
      .finish = mock_finish,
      .signal = mock_signal,
      .signal_many = mock_signal_many,
      .reset = mock_reset,
      .reset_many = mock_reset_many,
      .move = mock_move,
      .wait = mock_wait,
      .wait_many = mock_wait_many,
      .get_value = mock_get_value_fn,
      .import_opaque_fd = mock_import_opaque_fd,
      .export_opaque_fd = mock_export_opaque_fd,
      .import_sync_file = mock_import_fd,
      .export_sync_file = mock_export_fd,
   };
   f->pdev.syncobj_sync_type = f->pdev.syncobj_base_type;
   hk_gpu_waits_wrap_type(&f->pdev.syncobj_sync_type,
                          &f->pdev.syncobj_base_type);

   f->dev.vk.physical = &f->pdev.vk;
   f->dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   hk_gpu_waits_init(&f->dev);

   f->q1.drm.signalled_value = 1;
   f->q2.drm.signalled_value = 1;
   return f;
}

static void
free_fixture(struct test_fixture *f)
{
   hk_gpu_waits_finish(&f->dev);
   free(f);
}

static void
init_timeline_sync(struct test_fixture *f, struct vk_sync *sync,
                   uint64_t initial_value)
{
   memset(sync, 0, sizeof(*sync));
   sync->type = &f->pdev.syncobj_sync_type;
   sync->flags = VK_SYNC_IS_TIMELINE;
   T("timeline init succeeds",
     sync->type->init(&f->dev.vk, sync, initial_value) == VK_SUCCESS);
}

static void
test_wait_payload_replacement(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct vk_sync binary = {.type = t};
   const struct vk_sync_signal signal = {.sync = &binary};
   const struct vk_sync_wait wait = {.sync = &binary};

   publish_completion(&f->dev, &f->q1, 2, 1, &signal);
   mock_wait_submit_queue = &f->q1;
   mock_wait_submit_point = 3;
   T("binary wait ignores a payload replaced during the wait",
     t->wait(&f->dev.vk, &binary, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 1);

   mock_wait_submit_point = 4;
   T("binary wait_many ignores a payload replaced during the wait",
     t->wait_many(&f->dev.vk, 1, &wait, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 1);
   mock_wait_submit_queue = NULL;
   T("a later wait can observe the replacement payload",
     t->wait(&f->dev.vk, &binary, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 4);

   struct vk_sync timeline;
   init_timeline_sync(f, &timeline, 0);
   mock_wait_submit_queue = &f->q1;
   mock_wait_submit_point = 5;
   T("timeline wait-before-signal observes the matching value",
     t->wait(&f->dev.vk, &timeline, 7, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 5);
   mock_wait_submit_queue = NULL;
   free_fixture(f);
}

static void
test_eviction_before_second_queue(bool reuse_queue)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct hk_gpu_waits *gw = &f->dev.gpu_waits;
   struct vk_sync timeline;
   init_timeline_sync(f, &timeline, 0);
   struct vk_sync_signal sig = {.sync = &timeline, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 2, 1, &sig);

   struct vk_sync binary[HK_SYNC_DONE_TAGS];
   for (unsigned i = 0; i < ARRAY_SIZE(binary); ++i) {
      binary[i] = (struct vk_sync){.type = t};
      const struct vk_sync_signal signal = {.sync = &binary[i]};
      publish_completion(&f->dev, &f->q1, 3 + i, 1, &signal);
   }
   T("binary signals evict the timeline tag while only one queue is known",
     gw->done_timeline_evicted && !gw->done_timeline_disabled &&
     !has_done_tag(gw, &timeline));

   struct vk_sync live;
   init_timeline_sync(f, &live, 0);
   const struct vk_sync_signal live_signal = {.sync = &live, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 40, 1, &live_signal);
   T("a new timeline tag can still be tracked on the original queue",
     has_done_tag(gw, &live));

   if (reuse_queue) {
      hk_gpu_waits_clear_queue(&f->dev, &f->q1);
      T("teardown clears the original queue pointer and disables tracking",
        !gw->done_timeline_queue && gw->done_timeline_multi_queue_seen &&
        gw->done_timeline_disabled);
   }
   struct hk_queue *next_queue = reuse_queue ? &f->q1 : &f->q2;
   sig.signal_value = 2;
   publish_completion(&f->dev, next_queue, 41, 1, &sig);
   T("a second queue after eviction disables tracking and drops live tags",
     gw->done_timeline_disabled && !has_done_tag(gw, &timeline) &&
     !has_done_tag(gw, &live));
   T("timeline wait after eviction and a queue change does not advance",
     t->wait(&f->dev.vk, &timeline, 2, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&next_queue->drm.signalled_value) == 1);

   free_fixture(f);
}

static VkResult
mock_forward_signals(struct hk_device *dev, struct hk_queue *queue,
                     struct vk_queue_submit *submit)
{
   struct vk_sync *sync = submit->signals[0].sync;
   T("forward sees no completion tag of the binary payload it replaces",
     !has_done_tag(&dev->gpu_waits, sync));
   return mock_forward_result;
}

static void
test_submit_signal_failure(void)
{
   struct test_fixture *f = new_fixture();
   struct vk_sync binary = {.type = &f->pdev.syncobj_sync_type};
   struct vk_sync_signal signal = {.sync = &binary};
   struct vk_queue_submit submit = {.signal_count = 1, .signals = &signal};

   publish_completion(&f->dev, &f->q1, 2, 1, &signal);
   mock_forward_result = VK_ERROR_UNKNOWN;
   T("forwarding an error fence preserves the failed submit result",
     hk_queue_finish_submit_signals(&f->dev, &f->q1, &submit, 0,
                                     VK_ERROR_DEVICE_LOST,
                                     HK_GPU_WAITS_ORDERED_ALL, 3,
                                     mock_forward_signals) == VK_ERROR_DEVICE_LOST);
   T("waiting on the forwarded error fence does not advance completion",
     binary.type->wait(&f->dev.vk, &binary, 0, VK_SYNC_WAIT_COMPLETE, 0) ==
        VK_SUCCESS && p_atomic_read(&f->q1.drm.signalled_value) == 1);

   publish_completion(&f->dev, &f->q1, 3, 1, &signal);
   T("a failed transfer propagates its error and removes completion tags",
     hk_queue_finish_submit_signals(&f->dev, &f->q1, &submit, 0, VK_SUCCESS,
                                     HK_GPU_WAITS_ORDERED_ALL, 4,
                                     mock_forward_signals) ==
        VK_ERROR_UNKNOWN &&
     !has_done_tag(&f->dev.gpu_waits, &binary));

   free_fixture(f);
}

struct binary_wait_race {
   struct thread_gate gate;
   struct vk_device *dev;
   struct vk_sync *sync;
   bool many;
   VkResult result;
};

static int
wait_on_old_payload(void *data)
{
   struct binary_wait_race *race = data;
   const struct vk_sync_type *type = race->sync->type;
   if (race->many) {
      const struct vk_sync_wait wait = {.sync = race->sync};
      race->result = type->wait_many(race->dev, 1, &wait,
                                     VK_SYNC_WAIT_COMPLETE, 0);
   } else {
      race->result = type->wait(race->dev, race->sync, 0,
                                VK_SYNC_WAIT_COMPLETE, 0);
   }
   return 0;
}

static struct binary_wait_race *mock_install_race;
static thrd_t mock_install_waiter;

static VkResult
mock_install_signal(struct hk_device *dev, struct hk_queue *queue,
                    struct vk_queue_submit *submit)
{
   T("the new binary point is unpublished before the fence is installed",
     p_atomic_read(&dev->gpu_waits.done_seq) == 1);
   T("the replaced binary payload has no completion tag during installation",
     !has_done_tag(&dev->gpu_waits, submit->signals[0].sync));
   if (thrd_create(&mock_install_waiter, wait_on_old_payload,
                   mock_install_race) != thrd_success)
      abort();
   thread_gate_wait(&mock_install_race->gate);
   /* The waiter observes its wait while the fence is being installed: the
    * tracker lock is not held across the installation. */
   thrd_join(mock_install_waiter, NULL);
   T("a wait that completes during installation credits nothing",
     p_atomic_read(&queue->drm.signalled_value) == 1);
   return VK_SUCCESS;
}

static void
test_wait_during_install(bool forward)
{
   struct test_fixture *f = new_fixture();
   struct vk_sync binary = {.type = &f->pdev.syncobj_sync_type};
   struct vk_sync_signal signal = {.sync = &binary};
   struct vk_queue_submit submit = {.signal_count = 1, .signals = &signal};
   struct binary_wait_race race = {
      .dev = &f->dev.vk,
      .sync = &binary,
      .many = forward,
   };
   thread_gate_init(&race.gate);
   mock_wait_gate = &race.gate;
   mock_install_race = &race;
   publish_completion(&f->dev, &f->q1, 1, 1, &signal);

   VkResult result = VK_SUCCESS;
   uint64_t token = 0;
   if (!forward) {
      token = hk_gpu_waits_begin_submit(&f->dev, 1, &signal);
      result = mock_install_signal(&f->dev, &f->q1, &submit);
   }
   result = hk_queue_finish_submit_signals(
      &f->dev, &f->q1, &submit, token, result, HK_GPU_WAITS_ORDERED_ALL, 2,
      forward ? mock_install_signal : NULL);
   mock_wait_gate = NULL;
   mock_install_race = NULL;
   thread_gate_finish(&race.gate);

   T("wait on the old binary payload cannot credit the new point",
     result == VK_SUCCESS && race.result == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 1);
   T("a wait after fence installation credits the new binary point",
     binary.type->wait(&f->dev.vk, &binary, 0, VK_SYNC_WAIT_COMPLETE, 0) ==
        VK_SUCCESS && p_atomic_read(&f->q1.drm.signalled_value) == 2);
   free_fixture(f);
}

static void
test_multi_queue_teardown(void)
{
   struct test_fixture *f = new_fixture();
   struct vk_sync timeline;
   init_timeline_sync(f, &timeline, 0);
   struct vk_sync_signal signal = {.sync = &timeline, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 2, 1, &signal);
   signal.signal_value = 2;
   publish_completion(&f->dev, &f->q2, 2, 1, &signal);
   hk_gpu_waits_clear_queue(&f->dev, &f->q1);
   T("queue teardown keeps multi-queue provenance without disabling tracking",
     has_done_tag(&f->dev.gpu_waits, &timeline) &&
     !f->dev.gpu_waits.done_timeline_disabled);

   signal.signal_value = 3;
   publish_completion(&f->dev, &f->q2, 3, 1, &signal);
   T("the remaining queue cannot regain eligibility for the timeline",
     timeline.type->wait(&f->dev.vk, &timeline, 3, VK_SYNC_WAIT_COMPLETE, 0) ==
        VK_SUCCESS && p_atomic_read(&f->q2.drm.signalled_value) == 1);

   struct vk_sync another;
   init_timeline_sync(f, &another, 0);
   signal.sync = &another;
   signal.signal_value = 1;
   publish_completion(&f->dev, &f->q2, 4, 1, &signal);
   T("the remaining queue can still track an independent timeline",
     another.type->wait(&f->dev.vk, &another, 1, VK_SYNC_WAIT_COMPLETE, 0) ==
        VK_SUCCESS && p_atomic_read(&f->q2.drm.signalled_value) == 4);
   free_fixture(f);
}

static void
test_untracked_timeline_producer(void)
{
   struct test_fixture *f = new_fixture();
   struct vk_sync timeline;
   init_timeline_sync(f, &timeline, 0);
   struct vk_sync_signal signal = {.sync = &timeline, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 2, 1, &signal);

   signal.signal_value = 2;
   publish_completion(&f->dev, &f->q2, 0, 1, &signal);
   const struct vk_sync_wait wait = {.sync = &timeline, .wait_value = 2};
   T("a signal without a queue prefix still disqualifies a second producer",
     timeline.type->wait_many(&f->dev.vk, 1, &wait, VK_SYNC_WAIT_COMPLETE, 0) ==
        VK_SUCCESS && p_atomic_read(&f->q1.drm.signalled_value) == 1);
   free_fixture(f);
}

struct export_race {
   struct thread_gate gate;
   struct test_fixture *fixture;
   struct vk_sync *sync;
   VkResult result;
};

static int
export_payload(void *data)
{
   struct export_race *race = data;
   int fd;
   race->result = race->sync->type->export_opaque_fd(&race->fixture->dev.vk,
                                                    race->sync, &fd);
   return 0;
}

static void
test_opaque_fd_export_interleaved(void)
{
   struct test_fixture *f = new_fixture();
   struct vk_sync binary = {
      .type = &f->pdev.syncobj_sync_type,
      .flags = VK_SYNC_IS_SHAREABLE,
   };
   struct export_race race = {.fixture = f, .sync = &binary};
   struct thread_gate entered;
   thread_gate_init(&race.gate);
   thread_gate_init(&entered);
   mock_export_gate = &race.gate;
   mock_export_entered = &entered;
   mock_opaque_fd_result = VK_SUCCESS;

   struct vk_sync_signal signal = {.sync = &binary};
   f->q1.sync.submitted[HK_SYNC_CDM] = 7;
   publish_completion(&f->dev, &f->q1, 2, 1, &signal);
   uint64_t floor[HK_SYNC_NUM_SQ] = {0};
   T("an unshared binary can supply a same-queue prefix",
     hk_gpu_waits_take(&f->dev, &f->q1, &binary, 0, floor) &&
     floor[HK_SYNC_CDM] == 7);
   publish_completion(&f->dev, &f->q1, 2, 1, &signal);

   thrd_t exporter;
   if (thrd_create(&exporter, export_payload, &race) != thrd_success)
      abort();
   thread_gate_wait(&entered);
   thread_gate_enter(&race.gate);
   const bool taken = hk_gpu_waits_take(&f->dev, &f->q1, &binary, 0, floor);
   publish_completion(&f->dev, &f->q1, 3, 1, &signal);
   thrd_join(exporter, NULL);

   T("take racing opaque export cannot use the exported prefix",
     race.result == VK_SUCCESS && !taken);
   T("submitting after opaque export cannot restore either tag",
     !hk_gpu_waits_take(&f->dev, &f->q1, &binary, 0, floor) &&
     !has_done_tag(&f->dev.gpu_waits, &binary));

   mock_export_gate = NULL;
   mock_export_entered = NULL;
   thread_gate_finish(&entered);
   thread_gate_finish(&race.gate);
   free_fixture(f);
}

static void
test_completed_binary_wait(void)
{
   struct test_fixture *f = new_fixture();
   struct vk_sync binary = {.type = &f->pdev.syncobj_sync_type};
   const struct vk_sync_signal signal = {.sync = &binary};
   uint64_t floor[HK_SYNC_NUM_SQ] = {0};

   publish_completion(&f->dev, &f->q1, 10, 1, &signal);
   hk_queue_note_signalled(&f->q1, 9);
   T("a cross-queue wait still needs an input sync before completion",
     !hk_gpu_waits_take(&f->dev, &f->q2, &binary, 0, floor) &&
     !has_done_tag(&f->dev.gpu_waits, &binary));

   publish_completion(&f->dev, &f->q1, 10, 1, &signal);
   hk_queue_note_signalled(&f->q1, 10);
   T("a completed cross-queue wait imports no ordinals",
     hk_gpu_waits_take(&f->dev, &f->q2, &binary, 0, floor) &&
     !floor[HK_SYNC_VDM] && !floor[HK_SYNC_CDM]);
   T("completion applies only to the consumed payload",
     !hk_gpu_waits_take(&f->dev, &f->q2, &binary, 0, floor));

   publish_completion(&f->dev, &f->q1, 10, 1, &signal);
   T("a wait-only submit can consume a completed payload",
     hk_gpu_waits_take(&f->dev, NULL, &binary, 0, NULL));

   publish_completion(&f->dev, &f->q1, 10, 1, &signal);
   const uint64_t token = hk_gpu_waits_begin_submit(&f->dev, 1, &signal);
   T("an in-flight replacement invalidates the previous proof",
     !hk_gpu_waits_take(&f->dev, NULL, &binary, 0, NULL));
   hk_gpu_waits_end_submit(&f->dev, &f->q2, token, 1, &signal, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 20);
   T("a replacement consumed before publication cannot leave a proof",
     !has_done_tag(&f->dev.gpu_waits, &binary));

   struct vk_sync shared = {
      .type = binary.type,
      .flags = VK_SYNC_IS_SHARED | VK_SYNC_IS_SHAREABLE,
   };
   const struct vk_sync_signal shared_signal = {.sync = &shared};
   publish_completion(&f->dev, &f->q1, 10, 1, &shared_signal);
   T("shared payloads always use DRM",
     !hk_gpu_waits_take(&f->dev, NULL, &shared, 0, NULL));
   free_fixture(f);
}

static void
test_completed_timeline_wait(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct vk_sync tl;
   init_timeline_sync(f, &tl, 0);
   uint64_t floor[HK_SYNC_NUM_SQ] = {0};

   /* Timeline value 0 is always satisfied on private non-virtio timelines. */
   T("private timeline wait on value 0 is elided before any signal",
     hk_gpu_waits_take(&f->dev, NULL, &tl, 0, NULL));
   T("private timeline wait on value 1 still needs DRM before any signal",
     !hk_gpu_waits_take(&f->dev, NULL, &tl, 1, NULL));

   /* Coalesced run: values 1..4 at queue points 11..14, then a gap to value 8
    * at queue point 20. */
   f->q1.sync.submitted[HK_SYNC_CDM] = 40;
   for (uint64_t v = 1; v <= 4; ++v) {
      const struct vk_sync_signal s = {.sync = &tl, .signal_value = v};
      publish_completion(&f->dev, &f->q1, 10 + v, 1, &s);
   }
   f->q1.sync.submitted[HK_SYNC_CDM] = 80;
   const struct vk_sync_signal s8 = {.sync = &tl, .signal_value = 8};
   publish_completion(&f->dev, &f->q1, 20, 1, &s8);

   /* Before point 12 completes, cross-queue wait on value 2 needs DRM, while
    * same-queue wait falls back to exact prior ordinals. */
   hk_queue_note_signalled(&f->q1, 11);
   T("cross-queue timeline wait on 1 is elided at point 11",
     hk_gpu_waits_take(&f->dev, &f->q2, &tl, 1, floor) &&
     !floor[HK_SYNC_VDM] && !floor[HK_SYNC_CDM]);
   T("wait-only timeline wait on 1 is elided at point 11",
     hk_gpu_waits_take(&f->dev, NULL, &tl, 1, NULL));
   T("timeline completion proof is reusable and not consumed",
     hk_gpu_waits_take(&f->dev, &f->q2, &tl, 1, floor) &&
     has_done_tag(&f->dev.gpu_waits, &tl));
   T("same-queue completed timeline wait imports no ordinals",
     hk_gpu_waits_take(&f->dev, &f->q1, &tl, 1, floor) &&
     !floor[HK_SYNC_VDM] && !floor[HK_SYNC_CDM]);
   T("cross-queue timeline wait on 2 still needs DRM at point 11",
     !hk_gpu_waits_take(&f->dev, &f->q2, &tl, 2, floor));
   T("same-queue uncompleted timeline wait still lowers to ordinals",
     hk_gpu_waits_take(&f->dev, &f->q1, &tl, 2, floor) &&
     floor[HK_SYNC_CDM] == 40);

   /* Advance to point 13: values 1..3 elided; value 4 and gap value 6 not yet. */
   memset(floor, 0, sizeof(floor));
   hk_queue_note_signalled(&f->q1, 13);
   T("coalesced run midpoint value 3 is elided at point 13",
     hk_gpu_waits_take(&f->dev, &f->q2, &tl, 3, floor) &&
     !floor[HK_SYNC_CDM]);
   T("coalesced run end value 4 still needs DRM at point 13",
     !hk_gpu_waits_take(&f->dev, &f->q2, &tl, 4, floor));
   T("gap value 6 still needs DRM before point 20",
     !hk_gpu_waits_take(&f->dev, &f->q2, &tl, 6, floor));

   /* Advance to point 20: gap value 6 and value 8 are elided; value 9 is not. */
   hk_queue_note_signalled(&f->q1, 20);
   T("gap value 6 is elided once later signal 8 at point 20 completes",
     hk_gpu_waits_take(&f->dev, &f->q2, &tl, 6, floor) &&
     !floor[HK_SYNC_CDM]);
   T("value 8 is elided at point 20 even when exact-prior lowering is off",
     (f->dev.gpu_waits.enabled = false,
      hk_gpu_waits_take(&f->dev, &f->q1, &tl, 8, floor)) &&
     !floor[HK_SYNC_CDM]);
   f->dev.gpu_waits.enabled = true;
   T("value above every published signal still needs DRM",
     !hk_gpu_waits_take(&f->dev, &f->q2, &tl, 9, floor));

   /* Virtio must never elide timeline waits via completion tracking. */
   f->dev.dev.is_virtio = true;
   T("virtio never elides completed timeline waits",
     !hk_gpu_waits_take(&f->dev, &f->q2, &tl, 8, floor) &&
     !hk_gpu_waits_take(&f->dev, NULL, &tl, 0, NULL));
   f->dev.dev.is_virtio = false;

   /* Shared timelines always use DRM (including value 0). */
   struct vk_sync shared_tl;
   init_timeline_sync(f, &shared_tl, 0);
   vk_sync_add_flags(&shared_tl, VK_SYNC_IS_SHARED | VK_SYNC_IS_SHAREABLE);
   const struct vk_sync_signal shared_s = {.sync = &shared_tl, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 21, 1, &shared_s);
   hk_queue_note_signalled(&f->q1, 21);
   T("shared timeline never elides waits via completion proof",
     !hk_gpu_waits_take(&f->dev, NULL, &shared_tl, 1, NULL) &&
     !hk_gpu_waits_take(&f->dev, NULL, &shared_tl, 0, NULL));

   /* Multi-queue timeline permanently disqualifies completion elision. */
   struct vk_sync mq_tl;
   init_timeline_sync(f, &mq_tl, 0);
   const struct vk_sync_signal mq1 = {.sync = &mq_tl, .signal_value = 1};
   const struct vk_sync_signal mq2 = {.sync = &mq_tl, .signal_value = 2};
   publish_completion(&f->dev, &f->q1, 22, 1, &mq1);
   hk_queue_note_signalled(&f->q1, 22);
   T("single-queue timeline elides before second producer",
     hk_gpu_waits_take(&f->dev, NULL, &mq_tl, 1, NULL));
   publish_completion(&f->dev, &f->q2, 23, 1, &mq2);
   hk_queue_note_signalled(&f->q2, 23);
   T("multi-queue timeline never elides waits via completion proof",
     !hk_gpu_waits_take(&f->dev, NULL, &mq_tl, 1, NULL) &&
     !hk_gpu_waits_take(&f->dev, NULL, &mq_tl, 2, NULL));

   /* Host signal invalidates the completion tag. */
   struct vk_sync host_tl;
   init_timeline_sync(f, &host_tl, 0);
   const struct vk_sync_signal hs = {.sync = &host_tl, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 24, 1, &hs);
   hk_queue_note_signalled(&f->q1, 24);
   T("host signal invalidates timeline completion proof",
     t->signal(&f->dev.vk, &host_tl, 2) == VK_SUCCESS &&
     !hk_gpu_waits_take(&f->dev, NULL, &host_tl, 1, NULL));

   /* A zero queue_point clears earlier runs and records no completion proof. */
   struct vk_sync zero_pt_tl;
   init_timeline_sync(f, &zero_pt_tl, 0);
   const struct vk_sync_signal zp1 = {.sync = &zero_pt_tl, .signal_value = 1};
   const struct vk_sync_signal zp2 = {.sync = &zero_pt_tl, .signal_value = 2};
   publish_completion(&f->dev, &f->q1, 25, 1, &zp1);
   hk_queue_note_signalled(&f->q1, 25);
   publish_completion(&f->dev, &f->q1, 0, 1, &zp2);
   T("zero queue_point clears prior timeline completion runs",
     !hk_gpu_waits_take(&f->dev, NULL, &zero_pt_tl, 1, NULL) &&
     !hk_gpu_waits_take(&f->dev, NULL, &zero_pt_tl, 2, NULL));

   /* Queue teardown drops the timeline completion tag. */
   hk_gpu_waits_clear_queue(&f->dev, &f->q1);
   T("clear_queue invalidates timeline completion proof",
     !hk_gpu_waits_take(&f->dev, NULL, &tl, 8, NULL));

   /* Global timeline disable blocks completion elision including value 0. */
   struct vk_sync dis_tl;
   init_timeline_sync(f, &dis_tl, 0);
   const struct vk_sync_signal ds = {.sync = &dis_tl, .signal_value = 1};
   publish_completion(&f->dev, &f->q2, 30, 1, &ds);
   hk_queue_note_signalled(&f->q2, 30);
   T("timeline elides before global timeline disable",
     hk_gpu_waits_take(&f->dev, NULL, &dis_tl, 1, NULL));
   f->dev.gpu_waits.done_timeline_disabled = true;
   T("done_timeline_disabled blocks timeline completion elision",
     !hk_gpu_waits_take(&f->dev, NULL, &dis_tl, 1, NULL) &&
     !hk_gpu_waits_take(&f->dev, NULL, &dis_tl, 0, NULL));

   free_fixture(f);
}

static void
test_batched_forget_helpers(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct vk_sync b1 = {.type = t};
   struct vk_sync b2 = {.type = t};
   struct vk_sync tl1, tl2;
   init_timeline_sync(f, &tl1, 0);
   init_timeline_sync(f, &tl2, 0);

   f->q1.sync.submitted[HK_SYNC_CDM] = 15;
   const struct vk_sync_signal sigs[3] = {
      {.sync = &b1, .signal_value = 0},
      {.sync = &b2, .signal_value = 0},
      {.sync = &tl1, .signal_value = 1},
   };
   publish_completion(&f->dev, &f->q1, 10, 3, sigs);
   hk_queue_note_signalled(&f->q1, 10);

   /* Batched forget_waits skips timelines and consumes all binaries. */
   const struct vk_sync_wait mixed_waits[3] = {
      {.sync = &tl1, .wait_value = 1},
      {.sync = &b1, .wait_value = 0},
      {.sync = &b2, .wait_value = 0},
   };
   hk_gpu_waits_forget_waits(&f->dev, 3, mixed_waits);
   T("batched forget_waits consumes every binary tag",
     !has_done_tag(&f->dev.gpu_waits, &b1) &&
     !has_done_tag(&f->dev.gpu_waits, &b2) &&
     !find_wait_tag(&f->dev.gpu_waits, &b1) &&
     !find_wait_tag(&f->dev.gpu_waits, &b2));
   T("batched forget_waits preserves timeline completion and ordinal records",
     has_done_tag(&f->dev.gpu_waits, &tl1) &&
     hk_gpu_waits_take(&f->dev, NULL, &tl1, 1, NULL));

   /* Timeline-only forget_waits is a zero-lock no-op. */
   const struct vk_sync_wait tl_only = {.sync = &tl1, .wait_value = 1};
   hk_gpu_waits_forget_waits(&f->dev, 1, &tl_only);
   T("timeline-only forget_waits leaves timeline untouched",
     has_done_tag(&f->dev.gpu_waits, &tl1));

   /* Batched forget_signals forgets multiple binary and timeline records. */
   const struct vk_sync_signal s_tl2 = {.sync = &tl2, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 11, 2, sigs);
   publish_completion(&f->dev, &f->q1, 12, 1, &s_tl2);
   const struct vk_sync_signal forget_sigs[3] = {
      {.sync = &b1, .signal_value = 0},
      {.sync = &b2, .signal_value = 0},
      {.sync = &tl1, .signal_value = 2},
   };
   hk_gpu_waits_forget_signals(&f->dev, 3, forget_sigs);
   T("batched forget_signals clears all target records while leaving others",
     !has_done_tag(&f->dev.gpu_waits, &b1) &&
     !has_done_tag(&f->dev.gpu_waits, &b2) &&
     !has_done_tag(&f->dev.gpu_waits, &tl1) &&
     has_done_tag(&f->dev.gpu_waits, &tl2));

   /* Batched forget_destroyed drops permanent and temporary syncs together. */
   publish_completion(&f->dev, &f->q1, 13, 1, &sigs[0]);
   hk_gpu_waits_forget_destroyed(&f->dev, &tl2, &b1);
   T("batched forget_destroyed removes both timeline and binary entries",
     !find_timeline(&f->dev.gpu_waits, &tl2) &&
     !has_done_tag(&f->dev.gpu_waits, &tl2) &&
     !has_done_tag(&f->dev.gpu_waits, &b1) &&
     !find_wait_tag(&f->dev.gpu_waits, &b1));

   free_fixture(f);
}

static void
test_opaque_fd_sharing(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct hk_gpu_waits *gw = &f->dev.gpu_waits;
   struct vk_sync exported = {.type = t, .flags = VK_SYNC_IS_SHAREABLE};
   struct vk_sync imported = {.type = t};
   const struct vk_sync_signal export_signal = {.sync = &exported};
   const struct vk_sync_signal import_signal = {.sync = &imported};
   int fd;

   mock_opaque_fd_result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
   publish_completion(&f->dev, &f->q1, 2, 1, &export_signal);
   T("failed opaque export leaves the payload unshared",
     t->export_opaque_fd(&f->dev.vk, &exported, &fd) == mock_opaque_fd_result &&
     !(exported.flags & VK_SYNC_IS_SHARED));
   T("a binary wait after failed opaque export cannot use the old point",
     t->wait(&f->dev.vk, &exported, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 1);
   publish_completion(&f->dev, &f->q1, 2, 1, &import_signal);
   T("failed opaque import leaves the payload unshared",
     t->import_opaque_fd(&f->dev.vk, &imported, -1) == mock_opaque_fd_result &&
     !(imported.flags & (VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED)));
   T("a binary wait after failed opaque import cannot use the old point",
     t->wait(&f->dev.vk, &imported, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 1);

   mock_opaque_fd_result = VK_SUCCESS;
   publish_completion(&f->dev, &f->q1, 3, 1, &export_signal);
   T("the export callback publishes sharing before returning to the runtime",
     t->export_opaque_fd(&f->dev.vk, &exported, &fd) == VK_SUCCESS &&
     (exported.flags & VK_SYNC_IS_SHARED));
   publish_completion(&f->dev, &f->q1, 3, 1, &import_signal);
   const enum vk_sync_flags shared = VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED;
   T("the import callback publishes sharing before returning to the runtime",
     t->import_opaque_fd(&f->dev.vk, &imported, -1) == VK_SUCCESS &&
     (imported.flags & shared) == shared);
   publish_completion(&f->dev, &f->q1, 4, 1, &export_signal);
   publish_completion(&f->dev, &f->q1, 4, 1, &import_signal);
   T("opaque exported and imported payloads cannot be tracked again",
     !has_done_tag(gw, &exported) && !has_done_tag(gw, &imported));
   T("waiting on a shared payload does not advance completion",
     t->wait(&f->dev.vk, &exported, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     t->wait(&f->dev.vk, &imported, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 1);

   free_fixture(f);
}

static void
test_timeline_opaque_fd_failure(bool importing, bool after_teardown)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct vk_sync timeline;
   init_timeline_sync(f, &timeline, 0);
   timeline.flags |= VK_SYNC_IS_SHAREABLE;
   struct vk_sync_signal signal = {.sync = &timeline, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 2, 1, &signal);
   if (after_teardown) {
      signal.signal_value++;
      publish_completion(&f->dev, &f->q2, 2, 1, &signal);
      hk_gpu_waits_clear_queue(&f->dev, &f->q1);
   }

   int fd = -1;
   mock_opaque_fd_result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
   VkResult result = importing ? t->import_opaque_fd(&f->dev.vk, &timeline, fd)
                               : t->export_opaque_fd(&f->dev.vk, &timeline, &fd);
   T("failed opaque FD operation leaves the timeline unshared",
     result == VK_ERROR_INVALID_EXTERNAL_HANDLE &&
     !(vk_sync_get_flags(&timeline) & VK_SYNC_IS_SHARED));
   mock_opaque_fd_result = VK_SUCCESS;

   signal.signal_value++;
   publish_completion(&f->dev, &f->q2, 3, 1, &signal);
   T(importing ? "a second producer cannot gain credit after failed opaque import"
               : "a second producer cannot gain credit after failed opaque export",
     t->wait(&f->dev.vk, &timeline, signal.signal_value, VK_SYNC_WAIT_COMPLETE,
             0) == VK_SUCCESS &&
     p_atomic_read(&f->q2.drm.signalled_value) == 1);
   free_fixture(f);
}

static void
test_multi_queue_eviction(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct hk_gpu_waits *gw = &f->dev.gpu_waits;
   struct vk_sync timeline[HK_SYNC_DONE_TAGS + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(timeline); ++i)
      init_timeline_sync(f, &timeline[i], 0);

   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i) {
      struct hk_queue *q = i == 1 ? &f->q2 : &f->q1;
      const struct vk_sync_signal signal = {
         .sync = &timeline[i], .signal_value = 1,
      };
      publish_completion(&f->dev, q, 2 + i, 1, &signal);
   }

   T("two queues track distinct timeline payloads before eviction",
     gw->done_timeline_multi_queue_seen && !gw->done_timeline_disabled &&
     t->wait(&f->dev.vk, &timeline[0], 1, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     t->wait(&f->dev.vk, &timeline[1], 1, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 2 &&
     p_atomic_read(&f->q2.drm.signalled_value) == 3);

   /* The evicted entry was recorded by only one queue. Losing even that
    * history is unsafe once a second queue has submitted timeline signals. */
   struct vk_sync *last = &timeline[HK_SYNC_DONE_TAGS];
   const struct vk_sync_signal overflow = {.sync = last, .signal_value = 1};
   publish_completion(&f->dev, &f->q1, 100, 1, &overflow);
   T("multi-queue eviction disables timeline tracking", gw->done_timeline_disabled);
   for (unsigned i = 0; i < ARRAY_SIZE(timeline); ++i)
      T("timeline eviction clears all timeline tags",
        !has_done_tag(gw, &timeline[i]));

   const struct vk_sync_signal later = {
      .sync = &timeline[0], .signal_value = 2,
   };
   publish_completion(&f->dev, &f->q2, 101, 1, &later);
   T("timeline completions after eviction do not advance either queue",
     !has_done_tag(gw, &timeline[0]) &&
     t->wait(&f->dev.vk, &timeline[0], 2, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     t->wait(&f->dev.vk, last, 1, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 2 &&
     p_atomic_read(&f->q2.drm.signalled_value) == 3);

   struct vk_sync binary = {.type = t};
   const struct vk_sync_signal signal = {.sync = &binary};
   publish_completion(&f->dev, &f->q1, 102, 1, &signal);
   T("binary completion advances the queue after timeline tracking is disabled",
     t->wait(&f->dev.vk, &binary, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 102);

   free_fixture(f);
}

static void
test_single_queue_eviction(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct hk_gpu_waits *gw = &f->dev.gpu_waits;
   struct vk_sync timeline[2 * HK_SYNC_DONE_TAGS + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(timeline); ++i) {
      init_timeline_sync(f, &timeline[i], 0);
      const struct vk_sync_signal signal = {
         .sync = &timeline[i], .signal_value = 1,
      };
      publish_completion(&f->dev, &f->q1, 2 + i, 1, &signal);
   }

   T("single-queue timeline eviction keeps tracking enabled",
     !gw->done_timeline_multi_queue_seen && !gw->done_timeline_disabled &&
     !has_done_tag(gw, &timeline[0]));
   T("single queue advances from a timeline tag recorded after eviction",
     t->wait(&f->dev.vk, &timeline[ARRAY_SIZE(timeline) - 1], 1,
             VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == ARRAY_SIZE(timeline) + 1);

   free_fixture(f);
}

static void
test_timeline_completion_runs(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct vk_sync tl;
   init_timeline_sync(f, &tl, 0);
   struct vk_sync_signal signal = {.sync = &tl};

   for (unsigned i = 0; i < 64; ++i) {
      signal.signal_value = 10 + i;
      publish_completion(&f->dev, &f->q1, 100 + i, 1, &signal);
   }
   T("a value before the run credits nothing",
     t->wait(&f->dev.vk, &tl, 9, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     f->q1.drm.signalled_value == 1);
   for (unsigned i = 0; i < 64; ++i) {
      T("a deep wait credits exactly the matching queue submission",
        t->wait(&f->dev.vk, &tl, 10 + i, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        f->q1.drm.signalled_value == 100 + i);
   }

   signal.signal_value = 80;
   publish_completion(&f->dev, &f->q1, 164, 1, &signal);
   T("a hole in semaphore values does not interpolate",
     t->wait(&f->dev.vk, &tl, 79, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     f->q1.drm.signalled_value == 163);
   signal.signal_value = 81;
   publish_completion(&f->dev, &f->q1, 200, 1, &signal);
   T("a gap in queue points does not interpolate",
     t->wait(&f->dev.vk, &tl, 80, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     f->q1.drm.signalled_value == 164);

   signal.signal_value = UINT64_MAX - 1;
   publish_completion(&f->dev, &f->q1, UINT64_MAX - 1, 1, &signal);
   signal.signal_value = UINT64_MAX;
   publish_completion(&f->dev, &f->q1, UINT64_MAX, 1, &signal);
   T("a run ending at UINT64_MAX credits its first point",
     t->wait(&f->dev.vk, &tl, UINT64_MAX - 1, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     f->q1.drm.signalled_value == UINT64_MAX - 1);
   free_fixture(f);
}

/* Two queues signal one binary semaphore back to back, and the first
 * submission's end runs after the second one's (its submit thread was
 * descheduled after the ioctl installed the payload). This is the order of
 * a threaded submit:
 *   S1 on q1 signals x: begin, ioctl installs payload P1 ... (preempted)
 *   S2 on q2 waits x (consumes P1) and signals x: begin, ioctl installs P2, end
 *   S1's end runs now
 *   S3 on q1 waits x, whose payload is P2 from q2.
 * S3 must not take q1's ordinals as the floor: q1 never signalled P2. With
 * move, the runtime moves each wait's payload to a temporary first. */
static void
test_binary_publication_reversal(bool move)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct vk_sync x = {.type = t};
   struct vk_sync temp2 = {.type = t};
   struct vk_sync temp3 = {.type = t};
   const struct vk_sync_signal sig = {.sync = &x};
   uint64_t floor[HK_SYNC_NUM_SQ] = {0};

   f->q1.sync.submitted[0] = 10;
   f->q2.sync.submitted[0] = 20;

   const uint64_t s1 = hk_gpu_waits_begin_submit(&f->dev, 1, &sig);
   /* S1 ioctl installs P1 on x; S1's thread stops here. */
   if (move)
      T("reversal: move x to S2's wait temporary",
        t->move(&f->dev.vk, &temp2, &x) == VK_SUCCESS);
   (void)hk_gpu_waits_take(&f->dev, &f->q2, move ? &temp2 : &x, 0, floor);
   const uint64_t s2 = hk_gpu_waits_begin_submit(&f->dev, 1, &sig);
   /* S2 ioctl installs P2 on x. */
   hk_gpu_waits_end_submit(&f->dev, &f->q2, s2, 1, &sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 5);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, s1, 1, &sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 3);
   T("reversal: no reservation outlives its end",
     !count_reservations(&f->dev.gpu_waits));

   const struct hk_sync_done_tag *dtag = find_done_tag(&f->dev.gpu_waits, &x);
   T("reversal: x's completion record names q2, which signalled it last",
     dtag && dtag->queue == &f->q2 && dtag->binary_point == 5);

   memset(floor, 0, sizeof(floor));
   if (move)
      T("reversal: move x to S3's wait temporary",
        t->move(&f->dev.vk, &temp3, &x) == VK_SUCCESS);
   const bool taken =
      hk_gpu_waits_take(&f->dev, &f->q1, move ? &temp3 : &x, 0, floor);
   T("reversal: q1 does not take its own ordinals for a payload q2 signalled",
     !taken && floor[0] == 0);
   if (taken)
      fprintf(stderr, "  q1 took floor[0]=%llu for x signalled last on q2\n",
              (unsigned long long)floor[0]);
   free_fixture(f);
}

struct paused_submit {
   struct test_fixture *fixture;
   const struct vk_sync_signal *signal;
   struct thread_gate reserved;
   struct thread_gate resume;
};

static int
submit_with_paused_install(void *data)
{
   struct paused_submit *submit = data;
   struct test_fixture *f = submit->fixture;
   uint64_t token = hk_gpu_waits_begin_submit(&f->dev, 1, submit->signal);
   thread_gate_enter(&submit->reserved);
   thread_gate_wait(&submit->resume);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, token, 1, submit->signal,
                           VK_SUCCESS, HK_GPU_WAITS_ORDERED_ALL, 2);
   return 0;
}

static void
test_concurrent_submits_and_observers(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *type = &f->pdev.syncobj_sync_type;
   struct vk_sync binary = {.type = type};
   struct vk_sync timeline;
   init_timeline_sync(f, &timeline, 0);
   const struct vk_sync_signal signal = {.sync = &binary};

   f->q1.sync.submitted[HK_SYNC_VDM] = 7;
   f->q2.sync.submitted[HK_SYNC_VDM] = 9;
   for (uint64_t point = 3; point < 131; ++point) {
      struct paused_submit submit = {.fixture = f, .signal = &signal};
      thread_gate_init(&submit.reserved);
      thread_gate_init(&submit.resume);
      thrd_t installer;
      if (thrd_create(&installer, submit_with_paused_install, &submit) !=
          thrd_success)
         abort();
      thread_gate_wait(&submit.reserved);

      uint64_t floor[HK_SYNC_NUM_SQ] = {0};
      T("host wait cannot credit a signal before publication",
        type->wait(&f->dev.vk, &binary, 0, VK_SYNC_WAIT_COMPLETE, 0) ==
           VK_SUCCESS && p_atomic_read(&f->q1.drm.signalled_value) == 1);
      T("a sibling submit falls back to the kernel for an unpublished wait",
        !hk_gpu_waits_take(&f->dev, &f->q2, &binary, 0, floor) &&
           floor[HK_SYNC_VDM] == 0);

      const struct vk_sync_signal sibling_signals[] = {
         signal,
         {.sync = &timeline, .signal_value = point},
      };
      publish_completion(&f->dev, &f->q2, point, ARRAY_SIZE(sibling_signals),
                          sibling_signals);
      mock_get_value = point;
      uint64_t value = 0;
      T("counter query on another queue progresses during installation",
        type->get_value(&f->dev.vk, &timeline, &value) == VK_SUCCESS &&
           value == point && p_atomic_read(&f->q2.drm.signalled_value) == point);
      thread_gate_enter(&submit.resume);
      thrd_join(installer, NULL);
      thread_gate_finish(&submit.resume);
      thread_gate_finish(&submit.reserved);

      const struct hk_gpu_wait_tag *tag =
         find_wait_tag(&f->dev.gpu_waits, &binary);
      const struct hk_sync_done_tag *done =
         find_done_tag(&f->dev.gpu_waits, &binary);
      T("late publication cannot replace the sibling's binary payload",
        tag && tag->queue == &f->q2 && tag->submitted[HK_SYNC_VDM] == 9 &&
           done && done->queue == &f->q2 && done->binary_point == point &&
           hk_gpu_waits_take(&f->dev, &f->q2, &binary, 0, floor) &&
           floor[HK_SYNC_VDM] == 0 && !count_reservations(&f->dev.gpu_waits));
   }
   mock_get_value = 0;
   free_fixture(f);
}

/* The application waits on a fence (or semaphore) and destroys it before the
 * submit thread that signalled it reaches end: in threaded submit the GPU can
 * finish as soon as the ioctl installed the payload. end must not read the
 * freed vk_sync, nor publish records over a new one at the same address. */
static void
test_destroy_before_end(bool timeline, bool reuse)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct hk_gpu_waits *gw = &f->dev.gpu_waits;
   struct vk_sync *sync = calloc(1, sizeof(*sync));
   if (!sync)
      abort();
   sync->type = t;
   sync->flags = timeline ? VK_SYNC_IS_TIMELINE : 0;
   T("destroy: initial vk_sync init succeeds",
     t->init(&f->dev.vk, sync, 0) == VK_SUCCESS);
   const struct vk_sync_signal sig = {.sync = sync, .signal_value = 1};
   f->q1.sync.submitted[0] = 10;

   const uint64_t token = hk_gpu_waits_begin_submit(&f->dev, 1, &sig);
   /* The ioctl installs the payload, the GPU finishes, the application's
    * wait returns, and hk_DestroyFence/hk_DestroySemaphore frees it. */
   T("destroy: the application's wait succeeds",
     t->wait(&f->dev.vk, sync, 1, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS);
   hk_gpu_waits_forget_destroyed(&f->dev, sync, NULL);
   /* Freed: reading its type in end would fault. */
   memset(sync, 0, sizeof(*sync));
   if (reuse) {
      sync->type = t;
      T("destroy: a new vk_sync is initialized at the freed address",
        t->init(&f->dev.vk, sync, 0) == VK_SUCCESS);
   }
   hk_gpu_waits_end_submit(&f->dev, &f->q1, token, 1, &sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 3);
   T("destroy: end publishes no record for a destroyed sync",
     !find_wait_tag(gw, sync) && !has_done_tag(gw, sync) &&
     !count_reservations(gw));
   if (reuse) {
      uint64_t floor[HK_SYNC_NUM_SQ] = {0};
      T("destroy: the new vk_sync takes no floor of the old submission",
        !hk_gpu_waits_take(&f->dev, &f->q1, sync, 0, floor) && floor[0] == 0);
      T("destroy: a wait on the new vk_sync credits nothing",
        t->wait(&f->dev.vk, sync, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 1);
   }
   free(sync);
   free_fixture(f);
}

/* Threaded submit moves a binary wait's payload to a temporary in
 * vkQueueSubmit, which can run before the signalling submission's end. The
 * record follows the payload, so a wait on the same queue still takes the
 * floor instead of the kernel wait; a wait that takes the payload first
 * leaves nothing to publish. */
static void
test_move_before_end(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct hk_gpu_waits *gw = &f->dev.gpu_waits;
   struct vk_sync x = {.type = t};
   struct vk_sync temp = {.type = t};
   const struct vk_sync_signal sig = {.sync = &x};
   uint64_t floor[HK_SYNC_NUM_SQ] = {0};
   f->q1.sync.submitted[0] = 10;

   uint64_t token = hk_gpu_waits_begin_submit(&f->dev, 1, &sig);
   T("move: x moves to the wait's temporary before end",
     t->move(&f->dev.vk, &temp, &x) == VK_SUCCESS);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, token, 1, &sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 3);
   T("move: end publishes to the temporary that holds the payload",
     find_wait_tag(gw, &temp) && !find_wait_tag(gw, &x) &&
     has_done_tag(gw, &temp) && !has_done_tag(gw, &x));
   T("move: a wait on the same queue takes the signaller's floor",
     hk_gpu_waits_take(&f->dev, &f->q1, &temp, 0, floor) && floor[0] == 10);

   memset(floor, 0, sizeof(floor));
   token = hk_gpu_waits_begin_submit(&f->dev, 1, &sig);
   T("move: x moves to the wait's temporary again",
     t->move(&f->dev.vk, &temp, &x) == VK_SUCCESS);
   T("move: a wait on another queue takes nothing",
     !hk_gpu_waits_take(&f->dev, &f->q2, &temp, 0, floor));
   hk_gpu_waits_end_submit(&f->dev, &f->q1, token, 1, &sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 4);
   T("move: a payload taken before end gets no record",
     !find_wait_tag(gw, &temp) && !find_wait_tag(gw, &x) &&
     !has_done_tag(gw, &temp) && !has_done_tag(gw, &x) &&
     !count_reservations(gw));
   free_fixture(f);
}

/* Two queues signal one timeline and their ends run in reverse order: the
 * second queue is still seen, so no wait credits either queue. */
static void
test_timeline_reversed_ends(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct vk_sync tl;
   init_timeline_sync(f, &tl, 0);
   const struct vk_sync_signal s1 = {.sync = &tl, .signal_value = 1};
   const struct vk_sync_signal s2 = {.sync = &tl, .signal_value = 2};

   const uint64_t t1 = hk_gpu_waits_begin_submit(&f->dev, 1, &s1);
   const uint64_t t2 = hk_gpu_waits_begin_submit(&f->dev, 1, &s2);
   hk_gpu_waits_end_submit(&f->dev, &f->q2, t2, 1, &s2, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 5);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, t1, 1, &s1, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 3);
   const struct hk_sync_done_tag *dtag = find_done_tag(&f->dev.gpu_waits, &tl);
   T("timeline ends reversed: both queues are recorded",
     dtag && dtag->multi_queue && !count_reservations(&f->dev.gpu_waits));
   T("timeline ends reversed: a wait credits neither queue",
     t->wait(&f->dev.vk, &tl, 2, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
     p_atomic_read(&f->q1.drm.signalled_value) == 1 &&
     p_atomic_read(&f->q2.drm.signalled_value) == 1);
   free_fixture(f);
}

/* More signals between begin and end than reservation slots: the oldest
 * loses its publication. A lost timeline publication could hide a second
 * queue, so timeline tracking stops; a lost binary one only loses a record. */
static void
test_reservation_overflow(bool timeline)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct hk_gpu_waits *gw = &f->dev.gpu_waits;
   struct vk_sync syncs[HK_GPU_WAIT_RESERVATIONS + 1];
   struct vk_sync_signal sigs[ARRAY_SIZE(syncs)];
   uint64_t tokens[ARRAY_SIZE(syncs)];
   for (unsigned i = 0; i < ARRAY_SIZE(syncs); ++i) {
      syncs[i] = (struct vk_sync){
         .type = t,
         .flags = timeline ? VK_SYNC_IS_TIMELINE : 0,
      };
      if (timeline)
         init_timeline_sync(f, &syncs[i], 0);
      sigs[i] = (struct vk_sync_signal){.sync = &syncs[i], .signal_value = 1};
      tokens[i] = hk_gpu_waits_begin_submit(&f->dev, 1, &sigs[i]);
   }
   T("overflow: a timeline eviction stops timeline tracking",
     gw->done_timeline_disabled == timeline);
   for (unsigned i = 0; i < ARRAY_SIZE(syncs); ++i)
      hk_gpu_waits_end_submit(&f->dev, &f->q1, tokens[i], 1, &sigs[i],
                              VK_SUCCESS, HK_GPU_WAITS_ORDERED_ALL, 10 + i);
   T("overflow: the evicted signal publishes nothing",
     !has_done_tag(gw, &syncs[0]) && !find_wait_tag(gw, &syncs[0]) &&
     !count_reservations(gw));
   T("overflow: binary signals still publish",
     timeline || has_done_tag(gw, &syncs[ARRAY_SIZE(syncs) - 1]));
   free_fixture(f);
}

/* Timeline completion tracking must enforce strict monotonic provenance:
 * signals at or below initial_value (including 0), non-increasing or repeated
 * signals, signals after host vkSignalSemaphore / invalidation, lower
 * signals after a queue_point==0 submission, evicted/untracked timelines,
 * forgotten untracked timelines, and decreasing queue points must never
 * advance signalled_value prematurely; meanwhile single-queue submits without
 * HK_GPU_WAITS_ORDERED_TIMELINE must keep completion tracking active. */
static void
test_timeline_done_monotonic_and_provenance(bool exact_prior)
{
   struct test_fixture *f = new_fixture();
   if (!exact_prior) {
      f->dev.dev.params.features = 0;
      hk_gpu_waits_finish(&f->dev);
      hk_gpu_waits_init(&f->dev);
   }
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;
   struct hk_gpu_waits *gw = &f->dev.gpu_waits;

   /* Signal value 0 is always already satisfied at creation. */
   {
      struct vk_sync tl;
      init_timeline_sync(f, &tl, 0);
      const struct vk_sync_signal sig0 = {.sync = &tl, .signal_value = 0};
      publish_completion(&f->dev, &f->q1, 5, 1, &sig0);
      mock_get_value = 0;
      uint64_t val = 1;
      T("signal value 0 never advances signalled_value via get_value",
        t->get_value(&f->dev.vk, &tl, &val) == VK_SUCCESS && val == 0 &&
        p_atomic_read(&f->q1.drm.signalled_value) == 1);
      T("signal value 0 never advances signalled_value via wait",
        t->wait(&f->dev.vk, &tl, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 1);
   }

   /* Signals at or below non-zero initial_value are already satisfied on the
    * host before the GPU job executes. */
   {
      struct vk_sync tl_eq, tl_lt, tl_gt;
      init_timeline_sync(f, &tl_eq, 10);
      init_timeline_sync(f, &tl_lt, 10);
      init_timeline_sync(f, &tl_gt, 10);

      const struct vk_sync_signal s_eq = {.sync = &tl_eq, .signal_value = 10};
      const struct vk_sync_signal s_lt = {.sync = &tl_lt, .signal_value = 8};
      publish_completion(&f->dev, &f->q1, 6, 1, &s_eq);
      publish_completion(&f->dev, &f->q1, 7, 1, &s_lt);
      mock_get_value = 10;
      uint64_t val = 0;
      T("signal equal to initial_value does not advance signalled_value",
        t->get_value(&f->dev.vk, &tl_eq, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_eq, 10, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 1);
      T("signal below initial_value does not advance signalled_value",
        t->get_value(&f->dev.vk, &tl_lt, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_lt, 8, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 1);

      const struct vk_sync_signal s_gt = {.sync = &tl_gt, .signal_value = 11};
      publish_completion(&f->dev, &f->q1, 4, 1, &s_gt);
      T("signal strictly above initial_value still advances signalled_value",
        t->wait(&f->dev.vk, &tl_gt, 11, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 4);
   }

   /* Decreasing or repeated GPU signal values on the same queue must not let
    * the earlier submission's completion credit the later in-flight point. */
   {
      struct vk_sync tl_dec, tl_dup;
      init_timeline_sync(f, &tl_dec, 0);
      init_timeline_sync(f, &tl_dup, 0);

      const struct vk_sync_signal d1 = {.sync = &tl_dec, .signal_value = 10};
      const struct vk_sync_signal d2 = {.sync = &tl_dec, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 8, 1, &d1);
      publish_completion(&f->dev, &f->q1, 9, 1, &d2);
      mock_get_value = 10;
      uint64_t val = 0;
      T("decreasing GPU signal cannot credit later submission on earlier value",
        t->get_value(&f->dev.vk, &tl_dec, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_dec, 10, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 4);

      const struct vk_sync_signal r1 = {.sync = &tl_dup, .signal_value = 10};
      const struct vk_sync_signal r2 = {.sync = &tl_dup, .signal_value = 10};
      publish_completion(&f->dev, &f->q1, 10, 1, &r1);
      publish_completion(&f->dev, &f->q1, 11, 1, &r2);
      T("repeated GPU signal cannot credit later submission on earlier value",
        t->get_value(&f->dev.vk, &tl_dup, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_dup, 10, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 4);
   }

   /* Host signal / signal_many / forget_signals permanently disqualify the
    * timeline so a subsequent GPU submit at or below the host value cannot
    * prematurely advance signalled_value. */
   {
      struct vk_sync tl_host, tl_many, tl_forget;
      init_timeline_sync(f, &tl_host, 0);
      init_timeline_sync(f, &tl_many, 0);
      init_timeline_sync(f, &tl_forget, 0);

      T("host signal succeeds on tracked timeline",
        t->signal(&f->dev.vk, &tl_host, 10) == VK_SUCCESS);
      const struct vk_sync_signal after_host = {.sync = &tl_host, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 12, 1, &after_host);
      mock_get_value = 10;
      uint64_t val = 0;
      T("GPU signal after host signal cannot advance signalled_value",
        t->get_value(&f->dev.vk, &tl_host, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_host, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 4);

      const struct vk_sync_signal hmany = {.sync = &tl_many, .signal_value = 10};
      T("host signal_many succeeds on tracked timeline",
        t->signal_many(&f->dev.vk, 1, &hmany) == VK_SUCCESS);
      const struct vk_sync_signal after_many = {.sync = &tl_many, .signal_value = 6};
      publish_completion(&f->dev, &f->q1, 13, 1, &after_many);
      T("GPU signal after host signal_many cannot advance signalled_value",
        t->wait(&f->dev.vk, &tl_many, 6, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 4);

      const struct vk_sync_signal f1 = {.sync = &tl_forget, .signal_value = 10};
      publish_completion(&f->dev, &f->q1, 14, 1, &f1);
      hk_gpu_waits_forget_signals(&f->dev, 1, &f1);
      const struct vk_sync_signal f2 = {.sync = &tl_forget, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 15, 1, &f2);
      T("GPU signal after forget_signals cannot restart timeline provenance",
        t->wait(&f->dev.vk, &tl_forget, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 4);
   }

   /* A queue_point==0 submission clears prior runs without losing the signal
    * watermark: a later lower value is disqualified while a strictly higher
    * value still tracks cleanly. */
   {
      struct vk_sync tl_zero_bad, tl_zero_ok;
      init_timeline_sync(f, &tl_zero_bad, 0);
      init_timeline_sync(f, &tl_zero_ok, 0);

      const struct vk_sync_signal zb1 = {.sync = &tl_zero_bad, .signal_value = 10};
      const struct vk_sync_signal zb2 = {.sync = &tl_zero_bad, .signal_value = 15};
      const struct vk_sync_signal zb3 = {.sync = &tl_zero_bad, .signal_value = 12};
      publish_completion(&f->dev, &f->q1, 16, 1, &zb1);
      publish_completion(&f->dev, &f->q1, 0, 1, &zb2);
      publish_completion(&f->dev, &f->q1, 17, 1, &zb3);
      mock_get_value = 15;
      uint64_t val = 0;
      T("lower signal after queue_point==0 jump cannot advance signalled_value",
        t->get_value(&f->dev.vk, &tl_zero_bad, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_zero_bad, 12, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 4);

      const struct vk_sync_signal zo1 = {.sync = &tl_zero_ok, .signal_value = 10};
      const struct vk_sync_signal zo2 = {.sync = &tl_zero_ok, .signal_value = 15};
      const struct vk_sync_signal zo3 = {.sync = &tl_zero_ok, .signal_value = 20};
      publish_completion(&f->dev, &f->q1, 18, 1, &zo1);
      publish_completion(&f->dev, &f->q1, 0, 1, &zo2);
      publish_completion(&f->dev, &f->q1, 19, 1, &zo3);
      T("strictly higher signal after queue_point==0 still advances signalled_value",
        t->wait(&f->dev.vk, &tl_zero_ok, 20, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 19);
   }

   /* Single-queue submits without HK_GPU_WAITS_ORDERED_TIMELINE (ordered == 0,
    * e.g. sibling cumulative submits or empty submits without exact_prior)
    * disqualify ordinal lowering (tl->foreign) but must NOT disqualify or
    * disable timeline completion tracking, while still enforcing strict
    * monotonic watermarks. */
   {
      struct vk_sync tl_unord;
      init_timeline_sync(f, &tl_unord, 0);
      f->q1.sync.submitted[HK_SYNC_CDM] = 42;

      const struct vk_sync_signal u1 = {.sync = &tl_unord, .signal_value = 10};
      const struct vk_sync_signal u2 = {.sync = &tl_unord, .signal_value = 11};
      const struct vk_sync_signal u3 = {.sync = &tl_unord, .signal_value = 12};
      const struct vk_sync_signal u_bad = {.sync = &tl_unord, .signal_value = 10};

      publish_completion_ordered(&f->dev, &f->q1, 30, 0, 1, &u1);
      uint64_t floor[HK_SYNC_NUM_SQ] = {0};
      T("ordered==0 submit disqualifies ordinal lowering",
        !hk_gpu_waits_take(&f->dev, &f->q1, &tl_unord, 10, floor));
      T("ordered==0 first signal still advances signalled_value",
        t->wait(&f->dev.vk, &tl_unord, 10, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 30);

      publish_completion_ordered(&f->dev, &f->q1, 31, 0, 1, &u2);
      T("ordered==0 second signal still advances signalled_value",
        !gw->done_timeline_disabled &&
        t->wait(&f->dev.vk, &tl_unord, 11, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 31);

      publish_completion(&f->dev, &f->q1, 32, 1, &u3);
      T("subsequent ordered signal after ordered==0 still advances signalled_value",
        !gw->done_timeline_disabled &&
        t->wait(&f->dev.vk, &tl_unord, 12, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 32);

      publish_completion_ordered(&f->dev, &f->q1, 33, 0, 1, &u_bad);
      mock_get_value = 12;
      uint64_t val = 0;
      T("non-monotonic signal after ordered==0 submits is still disqualified",
        t->get_value(&f->dev.vk, &tl_unord, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_unord, 10, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 32);
   }

   /* Decreasing queue_point (0 < queue_point < run->last_point) must
    * permanently disqualify tl->done_foreign regardless of gw->enabled. */
   {
      struct vk_sync tl_qdec;
      init_timeline_sync(f, &tl_qdec, 0);
      const struct vk_sync_signal q1 = {.sync = &tl_qdec, .signal_value = 10};
      const struct vk_sync_signal q2 = {.sync = &tl_qdec, .signal_value = 11};
      const struct vk_sync_signal q3 = {.sync = &tl_qdec, .signal_value = 12};
      publish_completion(&f->dev, &f->q1, 36, 1, &q1);
      publish_completion(&f->dev, &f->q1, 35, 1, &q2);
      const struct hk_gpu_wait_timeline *tl_slot = find_timeline(gw, &tl_qdec);
      T("decreasing queue_point marks tl->done_foreign regardless of gw->enabled",
        tl_slot && tl_slot->done_foreign);
      mock_get_value = 11;
      uint64_t val = 0;
      T("decreasing queue_point cannot advance signalled_value",
        t->get_value(&f->dev.vk, &tl_qdec, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_qdec, 11, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 32);
      publish_completion(&f->dev, &f->q1, 37, 1, &q3);
      T("timeline stays disqualified after decreasing queue_point",
        t->wait(&f->dev.vk, &tl_qdec, 12, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 32);
   }

   /* Moving a timeline payload must not carry a timeline completion tag to
    * dst and must disqualify both src and dst. */
   {
      struct vk_sync tl_src, tl_dst;
      init_timeline_sync(f, &tl_src, 0);
      init_timeline_sync(f, &tl_dst, 0);
      const struct vk_sync_signal ms1 = {.sync = &tl_src, .signal_value = 10};
      publish_completion(&f->dev, &f->q1, 38, 1, &ms1);
      T("timeline move succeeds", t->move(&f->dev.vk, &tl_dst, &tl_src) == VK_SUCCESS);
      T("timeline move does not carry completion tag to dst",
        !has_done_tag(gw, &tl_src) && !has_done_tag(gw, &tl_dst));
      const struct vk_sync_signal md1 = {.sync = &tl_dst, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 39, 1, &md1);
      T("timeline dst cannot track after move",
        t->wait(&f->dev.vk, &tl_dst, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 32);
   }

   /* Untracked (uninitialized) timeline: host signal or gw_forget_locked()
    * (forget_signals / reset / sync_file import+export) must never let a
    * subsequent GPU signal prematurely advance signalled_value. */
   {
      struct vk_sync raw_host = {.type = t, .flags = VK_SYNC_IS_TIMELINE};
      T("host signal succeeds on untracked timeline",
        t->signal(&f->dev.vk, &raw_host, 10) == VK_SUCCESS);
      const struct vk_sync_signal after = {.sync = &raw_host, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 40, 1, &after);
      T("GPU signal after host signal on untracked timeline cannot advance",
        t->wait(&f->dev.vk, &raw_host, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 32);

      struct vk_sync raw_forget = {.type = t, .flags = VK_SYNC_IS_TIMELINE};
      const struct vk_sync_signal rf1 = {.sync = &raw_forget, .signal_value = 10};
      const struct vk_sync_signal rf2 = {.sync = &raw_forget, .signal_value = 5};
      hk_gpu_waits_forget_signals(&f->dev, 1, &rf1);
      T("reset succeeds on untracked timeline",
        t->reset(&f->dev.vk, &raw_forget) == VK_SUCCESS);
      int fd = -1;
      T("sync_file import/export succeed on untracked timeline",
        t->import_sync_file(&f->dev.vk, &raw_forget, 3) == VK_SUCCESS &&
        t->export_sync_file(&f->dev.vk, &raw_forget, &fd) == VK_SUCCESS);
      publish_completion(&f->dev, &f->q1, 41, 1, &rf2);
      mock_get_value = 10;
      uint64_t val = 0;
      T("gw_forget_locked with tl==NULL cannot allow lower GPU signal to advance",
        t->get_value(&f->dev.vk, &raw_forget, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &raw_forget, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 32);
   }

   /* >128 timelines + eviction + lower signal (and gw_forget_locked after
    * eviction): evicting either a GPU-signalled timeline or an untouched
    * initial_value==0 timeline must never allow a subsequent lower signal to
    * prematurely advance signalled_value, while surviving tracked timelines
    * and freshly destroyed+reinitialized timelines continue tracking cleanly. */
   {
      struct vk_sync tl_victim, tl_untouched, tl_ev_forget, tl_unord_evict;
      init_timeline_sync(f, &tl_victim, 0);
      init_timeline_sync(f, &tl_untouched, 0);
      init_timeline_sync(f, &tl_ev_forget, 0);
      init_timeline_sync(f, &tl_unord_evict, 0);

      const struct vk_sync_signal v1 = {.sync = &tl_victim, .signal_value = 10};
      publish_completion(&f->dev, &f->q1, 45, 1, &v1);
      T("victim advances signalled_value before >128 eviction",
        t->wait(&f->dev.vk, &tl_victim, 10, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 45);

      const struct vk_sync_signal ef1 = {.sync = &tl_ev_forget, .signal_value = 10};
      publish_completion(&f->dev, &f->q1, 46, 1, &ef1);

      const struct vk_sync_signal ue1 = {.sync = &tl_unord_evict, .signal_value = 10};
      publish_completion_ordered(&f->dev, &f->q1, 47, 0, 1, &ue1);

      struct vk_sync *fill = calloc(HK_GPU_WAIT_TIMELINES, sizeof(*fill));
      if (!fill)
         abort();
      for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i)
         init_timeline_sync(f, &fill[i], 0);

      T("creating 128 new timelines evicts earlier slots without disabling tracking",
        !gw->done_timeline_disabled &&
        !find_timeline(gw, &tl_victim) && !has_done_tag(gw, &tl_victim) &&
        !find_timeline(gw, &tl_untouched) &&
        !find_timeline(gw, &tl_ev_forget) && !has_done_tag(gw, &tl_ev_forget) &&
        !find_timeline(gw, &tl_unord_evict) && !has_done_tag(gw, &tl_unord_evict));

      const struct vk_sync_signal v_low = {.sync = &tl_victim, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 50, 1, &v_low);
      mock_get_value = 10;
      uint64_t val = 0;
      T("lower GPU signal on evicted signalled timeline cannot advance signalled_value",
        !has_done_tag(gw, &tl_victim) &&
        t->get_value(&f->dev.vk, &tl_victim, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_victim, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 45);

      /* Untouched evicted timeline signalled to 10, done_tags churned by binary
       * signals, then signalled to 5: must never advance signalled_value. */
      const struct vk_sync_signal ut10 = {.sync = &tl_untouched, .signal_value = 10};
      publish_completion(&f->dev, &f->q1, 51, 1, &ut10);
      struct vk_sync bin_churn[HK_SYNC_DONE_TAGS];
      for (unsigned i = 0; i < ARRAY_SIZE(bin_churn); ++i) {
         bin_churn[i] = (struct vk_sync){.type = t};
         const struct vk_sync_signal bs = {.sync = &bin_churn[i]};
         publish_completion(&f->dev, &f->q1, 52 + i, 1, &bs);
      }
      const struct vk_sync_signal ut5 = {.sync = &tl_untouched, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 90, 1, &ut5);
      T("evicted untouched timeline cannot start a trusted run or advance on lower value",
        !has_done_tag(gw, &tl_untouched) &&
        t->get_value(&f->dev.vk, &tl_untouched, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_untouched, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 45);

      /* gw_forget_locked() after eviction (tl == NULL) + lower signal. */
      hk_gpu_waits_forget_signals(&f->dev, 1, &ef1);
      const struct vk_sync_signal ef_low = {.sync = &tl_ev_forget, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 91, 1, &ef_low);
      T("forget_signals on evicted timeline (tl==NULL) blocks lower GPU signal",
        !has_done_tag(gw, &tl_ev_forget) &&
        t->get_value(&f->dev.vk, &tl_ev_forget, &val) == VK_SUCCESS &&
        t->wait(&f->dev.vk, &tl_ev_forget, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 45);

      /* Surviving tracked timeline still advances signalled_value cleanly. */
      const struct vk_sync_signal surv = {
         .sync = &fill[HK_GPU_WAIT_TIMELINES - 1],
         .signal_value = 1,
      };
      publish_completion(&f->dev, &f->q1, 95, 1, &surv);
      T("surviving timeline still advances signalled_value after >128 eviction",
        t->wait(&f->dev.vk, &fill[HK_GPU_WAIT_TIMELINES - 1], 1,
                VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 95);

      /* gw_drop() (destroy + re-init) stays clean and tracks new signals. */
      hk_gpu_waits_forget_destroyed(&f->dev, &tl_ev_forget, NULL);
      init_timeline_sync(f, &tl_ev_forget, 0);
      const struct vk_sync_signal reinit = {.sync = &tl_ev_forget, .signal_value = 1};
      publish_completion(&f->dev, &f->q1, 96, 1, &reinit);
      T("destroy + re-init stays clean and advances signalled_value",
        !gw->done_timeline_disabled &&
        t->wait(&f->dev.vk, &tl_ev_forget, 1, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 96);

      free(fill);
   }

   mock_get_value = 0;
   free_fixture(f);
}

int
main(void)
{
   struct test_fixture *f = new_fixture();
   const struct vk_sync_type *t = &f->pdev.syncobj_sync_type;

   T("wrap preserves finish pointer",
     t->finish == f->pdev.syncobj_base_type.finish);
   T("gpu_waits done_enabled active", f->dev.gpu_waits.done_enabled);

   /* Timeline semaphore depth-2 pipelining via wait_many + get_value. */
   {
      struct vk_sync tl;
      init_timeline_sync(f, &tl, 0);
      struct vk_sync_signal sig1 = {.sync = &tl, .signal_value = 1};
      struct vk_sync_signal sig2 = {.sync = &tl, .signal_value = 2};
      struct vk_sync_signal sig3 = {.sync = &tl, .signal_value = 3};
      publish_completion(&f->dev, &f->q1, 2, 1, &sig1);
      publish_completion(&f->dev, &f->q1, 3, 1, &sig2);
      publish_completion(&f->dev, &f->q1, 4, 1, &sig3);

      /* WAIT_PENDING must not advance signalled_value. */
      struct vk_sync_wait w1 = {.sync = &tl, .wait_value = 2};
      mock_wait_result = VK_SUCCESS;
      T("wait pending returns success",
        t->wait_many(&f->dev.vk, 1, &w1, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
      T("wait pending does not advance signalled_value",
        p_atomic_read(&f->q1.drm.signalled_value) == 1);

      /* Timeout must not advance signalled_value. */
      mock_wait_result = VK_TIMEOUT;
      T("wait timeout returns timeout",
        t->wait_many(&f->dev.vk, 1, &w1, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
      T("wait timeout does not advance signalled_value",
        p_atomic_read(&f->q1.drm.signalled_value) == 1);

      /* Single-wait WAIT_ANY with VK_SUCCESS propagates exact point. */
      mock_wait_result = VK_SUCCESS;
      T("wait single WAIT_ANY succeeds",
        t->wait_many(&f->dev.vk, 1, &w1, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS);
      T("wait_many advances signalled_value to point 3 for sem=2",
        p_atomic_read(&f->q1.drm.signalled_value) == 3);

      /* get_value advances signalled_value to point 4 for value=3. */
      uint64_t val = 0;
      mock_get_value = 3;
      T("get_value succeeds", t->get_value(&f->dev.vk, &tl, &val) == VK_SUCCESS);
      T("get_value advances signalled_value to point 4",
        p_atomic_read(&f->q1.drm.signalled_value) == 4);

      /* Multi-wait with WAIT_ANY must NOT propagate. */
      struct vk_sync_signal sig4 = {.sync = &tl, .signal_value = 4};
      publish_completion(&f->dev, &f->q1, 5, 1, &sig4);
      struct vk_sync other = {.type = t, .flags = 0};
      struct vk_sync_wait w_any[2] = {
         {.sync = &tl, .wait_value = 4},
         {.sync = &other, .wait_value = 0},
      };
      T("multi WAIT_ANY succeeds",
        t->wait_many(&f->dev.vk, 2, w_any, VK_SYNC_WAIT_ANY, 0) == VK_SUCCESS);
      T("multi WAIT_ANY does not advance signalled_value",
        p_atomic_read(&f->q1.drm.signalled_value) == 4);

      /* Host signal invalidates completion tag so waiting does not advance. */
      struct vk_sync_signal sig5 = {.sync = &tl, .signal_value = 5};
      publish_completion(&f->dev, &f->q1, 6, 1, &sig5);
      T("timeline tag present before host signal",
        has_done_tag(&f->dev.gpu_waits, &tl));
      T("host signal succeeds", t->signal(&f->dev.vk, &tl, 5) == VK_SUCCESS);
      T("wait after host signal succeeds",
        t->wait(&f->dev.vk, &tl, 5, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS);
      T("host signal prevents stale propagation",
        p_atomic_read(&f->q1.drm.signalled_value) == 4);
   }

   /* Multi-queue timeline semaphore permanently disables propagation. */
   {
      struct vk_sync tl_mq;
      init_timeline_sync(f, &tl_mq, 0);
      f->q1.drm.signalled_value = 10;
      f->q2.drm.signalled_value = 10;
      struct vk_sync_signal s1 = {.sync = &tl_mq, .signal_value = 1};
      struct vk_sync_signal s2 = {.sync = &tl_mq, .signal_value = 2};
      publish_completion(&f->dev, &f->q1, 11, 1, &s1);
      publish_completion(&f->dev, &f->q2, 12, 1, &s2);
      T("multi-queue wait succeeds",
        t->wait(&f->dev.vk, &tl_mq, 2, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS);
      T("multi-queue timeline does not advance q1 or q2",
        p_atomic_read(&f->q1.drm.signalled_value) == 10 &&
        p_atomic_read(&f->q2.drm.signalled_value) == 10);
   }

   /* Binary fence propagation, move transfer, reset invalidation, shared skip. */
   {
      struct vk_sync fence_src = {.type = t, .flags = 0};
      struct vk_sync fence_dst = {.type = t, .flags = 0};
      struct vk_sync fence_shared = {.type = t, .flags = VK_SYNC_IS_SHARED};

      f->q1.drm.signalled_value = 20;
      struct vk_sync_signal sb = {.sync = &fence_src, .signal_value = 0};
      publish_completion(&f->dev, &f->q1, 25, 1, &sb);
      T("move carries binary completion tag",
        t->move(&f->dev.vk, &fence_dst, &fence_src) == VK_SUCCESS);
      T("wait on moved dst advances signalled_value",
        t->wait(&f->dev.vk, &fence_dst, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 25);

      publish_completion(&f->dev, &f->q1, 28, 1, &sb);
      T("binary tag present before host reset",
        has_done_tag(&f->dev.gpu_waits, &fence_src));
      T("reset invalidates binary completion tag",
        t->reset(&f->dev.vk, &fence_src) == VK_SUCCESS);
      T("wait after reset does not advance signalled_value",
        t->wait(&f->dev.vk, &fence_src, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 25);

      struct vk_sync_signal ssh = {.sync = &fence_shared, .signal_value = 0};
      publish_completion(&f->dev, &f->q1, 30, 1, &ssh);
      T("shared sync never advances signalled_value",
        t->wait(&f->dev.vk, &fence_shared, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 25);

      /* Queue destruction drops all tags referencing the queue. */
      publish_completion(&f->dev, &f->q1, 35, 1, &sb);
      hk_gpu_waits_clear_queue(&f->dev, &f->q1);
      T("clear_queue drops pending tag",
        t->wait(&f->dev.vk, &fence_src, 0, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS &&
        p_atomic_read(&f->q1.drm.signalled_value) == 25);
   }

   free_fixture(f);
   test_multi_queue_eviction();
   test_single_queue_eviction();
   test_wait_payload_replacement();
   test_timeline_completion_runs();
   test_wait_during_install(false);
   test_wait_during_install(true);
   test_concurrent_submits_and_observers();
   test_binary_publication_reversal(false);
   test_binary_publication_reversal(true);
   test_destroy_before_end(false, false);
   test_destroy_before_end(false, true);
   test_destroy_before_end(true, false);
   test_destroy_before_end(true, true);
   test_move_before_end();
   test_timeline_reversed_ends();
   test_reservation_overflow(false);
   test_reservation_overflow(true);
   test_multi_queue_teardown();
   test_untracked_timeline_producer();
   test_eviction_before_second_queue(false);
   test_eviction_before_second_queue(true);
   test_submit_signal_failure();
   test_completed_binary_wait();
   test_completed_timeline_wait();
   test_batched_forget_helpers();
   test_opaque_fd_sharing();
   test_opaque_fd_export_interleaved();
   test_timeline_opaque_fd_failure(false, false);
   test_timeline_opaque_fd_failure(true, false);
   test_timeline_opaque_fd_failure(false, true);
   test_timeline_opaque_fd_failure(true, true);
   test_timeline_done_monotonic_and_provenance(true);
   test_timeline_done_monotonic_and_provenance(false);
   printf("RESULT checks=%u failures=%u\n", checks, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
