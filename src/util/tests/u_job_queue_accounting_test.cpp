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

struct accounting_blocker {
   std::promise<void> started;
   std::promise<void> release;
};

static void
accounting_block(void *data, void *, int)
{
   auto *blocker = static_cast<accounting_blocker *>(data);
   auto release = blocker->release.get_future();
   blocker->started.set_value();
   release.wait();
}

static void
accounting_execute(void *data, void *, int)
{
   ++*static_cast<std::atomic<unsigned> *>(data);
}

TEST(UtilQueueAccounting, CancelledBytesDoNotPreventResize)
{
   struct util_queue queue = {};
   ASSERT_TRUE(util_queue_init(&queue, "test_account", 2, 1,
                              UTIL_QUEUE_INIT_RESIZE_IF_FULL, nullptr));

   accounting_blocker blocker;
   auto started = blocker.started.get_future();
   util_queue_add_job(&queue, &blocker, nullptr, accounting_block, nullptr, 0);
   started.wait();

   std::atomic<unsigned> executed[3] = {{0}, {0}, {0}};
   struct util_queue_fence cancelled;
   util_queue_fence_init(&cancelled);

   /* Only charge a byte count; don't allocate that much memory. Cancel
    * before the queue becomes full, so the test does not rely on full-ring
    * cancellation.
    */
   const size_t budget = 256u * 1024u * 1024u;
   util_queue_add_job(&queue, &executed[0], &cancelled, accounting_execute,
                     nullptr, budget);
   util_queue_drop_job(&queue, &cancelled);
   util_queue_fence_destroy(&cancelled);

   mtx_lock(&queue.lock);
   EXPECT_EQ(queue.total_jobs_size, 0u);
   mtx_unlock(&queue.lock);

   util_queue_add_job(&queue, &executed[1], nullptr, accounting_execute,
                     nullptr, 1);

   /* The ring is now full, including the cancelled slot. Its live memory
    * charge is one byte. Adding another small job must resize instead of
    * blocking on the sole worker.
    */
   std::promise<void> enqueued;
   auto done = enqueued.get_future();
   std::thread producer([&] {
      util_queue_add_job(&queue, &executed[2], nullptr, accounting_execute,
                         nullptr, 1);
      enqueued.set_value();
   });
   EXPECT_EQ(done.wait_for(std::chrono::seconds(5)), std::future_status::ready);
   mtx_lock(&queue.lock);
   EXPECT_GT(queue.max_jobs, 2);
   mtx_unlock(&queue.lock);

   /* Release even on the broken baseline so the test can finish. */
   blocker.release.set_value();
   producer.join();
   util_queue_finish(&queue);
   EXPECT_EQ(executed[0].load(), 0u);
   EXPECT_EQ(executed[1].load(), 1u);
   EXPECT_EQ(executed[2].load(), 1u);
   mtx_lock(&queue.lock);
   EXPECT_EQ(queue.total_jobs_size, 0u);
   mtx_unlock(&queue.lock);
   util_queue_destroy(&queue);
}

} // namespace
