/*
 * SPDX-License-Identifier: MIT
 */

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include <gtest/gtest.h>

#include "util/u_queue.h"

namespace {

struct blocked_job {
   std::promise<void> started;
   std::promise<void> release;
};

static void
block_worker(void *data, void *, int)
{
   auto *job = static_cast<blocked_job *>(data);
   auto released = job->release.get_future();
   job->started.set_value();
   released.wait();
}

struct counted_job {
   std::atomic<unsigned> executed{0};
   std::atomic<unsigned> cleaned{0};
};

static void
count_execute(void *data, void *, int)
{
   static_cast<counted_job *>(data)->executed++;
}

static void
count_cleanup(void *data, void *, int)
{
   static_cast<counted_job *>(data)->cleaned++;
}

TEST(UtilQueue, DropFullRing)
{
   struct util_queue queue = {};
   ASSERT_TRUE(util_queue_init(&queue, "test_drop", 2, 1, 0, nullptr));

   blocked_job blocker;
   auto started = blocker.started.get_future();
   util_queue_add_job(&queue, &blocker, nullptr, block_worker, nullptr, 0);
   started.wait();

   counted_job jobs[2];
   struct util_queue_fence fences[2];
   for (unsigned i = 0; i < 2; ++i) {
      util_queue_fence_init(&fences[i]);
      util_queue_add_job(&queue, &jobs[i], &fences[i], count_execute,
                         count_cleanup, 0);
   }

   /* With the only worker blocked, both slots are occupied and the ring
    * pointers coincide at a nonzero index. Cancellation must not wait for
    * this worker. Release it even on failure so the test never hangs.
    */
   std::promise<void> dropped;
   auto done = dropped.get_future();
   std::thread dropper([&] {
      util_queue_drop_job(&queue, &fences[1]);
      dropped.set_value();
   });
   EXPECT_EQ(done.wait_for(std::chrono::seconds(5)), std::future_status::ready);
   blocker.release.set_value();
   dropper.join();
   util_queue_finish(&queue);

   EXPECT_EQ(jobs[0].executed.load(), 1u);
   EXPECT_EQ(jobs[0].cleaned.load(), 1u);
   EXPECT_EQ(jobs[1].executed.load(), 0u);
   EXPECT_EQ(jobs[1].cleaned.load(), 1u);
   util_queue_fence_destroy(&fences[0]);
   util_queue_fence_destroy(&fences[1]);
   util_queue_destroy(&queue);
}

static void
wait_for_shutdown(void *data, void *global, int)
{
   auto *started = static_cast<std::promise<void> *>(data);
   auto *queue = static_cast<struct util_queue *>(global);
   started->set_value();
   for (;;) {
      mtx_lock(&queue->lock);
      bool stopping = queue->num_threads == 0;
      mtx_unlock(&queue->lock);
      if (stopping)
         return;
      std::this_thread::yield();
   }
}

TEST(UtilQueue, DestroyFullRing)
{
   struct util_queue queue = {};
   ASSERT_TRUE(util_queue_init(&queue, "test_destroy", 2, 1, 0, &queue));

   std::promise<void> started;
   auto ready = started.get_future();
   util_queue_add_job(&queue, &started, nullptr, wait_for_shutdown, nullptr, 0);
   ready.wait();

   counted_job jobs[2];
   struct util_queue_fence fences[2];
   for (unsigned i = 0; i < 2; ++i) {
      util_queue_fence_init(&fences[i]);
      util_queue_add_job(&queue, &jobs[i], &fences[i], count_execute,
                         nullptr, 0);
   }
   util_queue_destroy(&queue);

   for (unsigned i = 0; i < 2; ++i) {
      EXPECT_EQ(jobs[i].executed.load(), 0u);
      const bool signalled = util_queue_fence_is_signalled(&fences[i]);
      EXPECT_TRUE(signalled);
      /* Do not trip fence_destroy's assertion on the broken baseline. */
      if (!signalled)
         util_queue_fence_signal(&fences[i]);
      util_queue_fence_destroy(&fences[i]);
   }
}

} // namespace
