/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * vkGetQueryPoolResults() while a render's counts are still on their way to
 * memory (run under the no-op DRM shim, one run per chip).
 *
 * The compute launch that marks a query available can run before the render
 * that counted has written its counts back. The test plays the GPU: it marks
 * the queries of a submission that has not completed, with the counts still
 * 0, and only stores the counts when the submission completes. An available
 * result has to be the final one.
 *
 * An occlusion query within one render can instead be marked by the kernel
 * when the render retires, with a timestamp. The counts are in memory by
 * then, so its result needs no completed submission, and a read that waits
 * for the query ends there. It also ends as soon as the submission completes,
 * not only at its next look, and leaves no file descriptor behind.
 *
 * Another thread can submit while a read waits. The test stops the read at
 * each of its looks at shared memory in turn, and submits there.
 *
 * The kernel can refuse a submission, or the driver can take it back to submit
 * it in another way. The query then belongs to the submission before it again,
 * also for a read that already waits for the one that never came, and also if
 * other work of that queue used its timeline point and completed.
 */
#include "c11/threads.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

/* Compile the query code into the test, to see its looks at shared memory, its
 * stores and its sleeps, and to end its spins early. */
static void before_look(const volatile void *address);
static void after_store(const volatile void *address);
static void before_sleep(void);
static int64_t spin_clock(void);

#pragma push_macro("p_atomic_read")
#pragma push_macro("p_atomic_set")
#undef p_atomic_read
#undef p_atomic_set
#define p_atomic_read(v)                                                       \
   ({                                                                          \
      before_look(v);                                                          \
      __atomic_load_n((v), __ATOMIC_ACQUIRE);                                  \
   })
#define p_atomic_set(v, value)                                                 \
   ({                                                                          \
      __atomic_store_n((v), (value), __ATOMIC_RELEASE);                        \
      after_store(v);                                                          \
   })
#define os_time_get_nano spin_clock
#define thrd_sleep(duration, remaining)                                        \
   (before_sleep(), thrd_sleep(duration, remaining))
#include "../hk_query_pool.c"
#undef thrd_sleep
#undef os_time_get_nano
#pragma pop_macro("p_atomic_set")
#pragma pop_macro("p_atomic_read")

#undef NDEBUG
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static struct hk_queue *queue;
static VkDevice device;
static VkCommandPool pool;
static VkImage target;
static VkDeviceMemory target_memory;
static VkImageView target_view;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define COUNT 4096
#define QUERIES 2
#define RETIRED UINT64_C(123456789)

/* The submission under test: whether it still runs, the point it signals (it
 * and all later ones are pending), how often the driver looked whether it is
 * done, and the counts that reach memory when it completes. */
static bool running;
static uint64_t running_point;
static unsigned looks;
static uint64_t *counts;
static unsigned nr_counts;

/* How often this thread asked the kernel for a timeline point. */
static _Thread_local unsigned waits;

/* The mark of a query whose render retires while the read waits. */
static uint64_t *retiring;

/* What happens while a read waits. */
enum event {
   /* The query was marked before. */
   NOTHING,
   /* The render retires, and the submission runs on. */
   RETIRES,
   /* The submission completes while the read sleeps: as such, after signal
    * handlers interrupted sleeps, or on a kernel without eventfd support. */
   COMPLETES,
   INTERRUPTED,
   NO_EVENTFD,
   /* The device is lost. */
   LOST,
};
static const char *const event_names[] = {
   "running",
   "retiring",
   "completing",
   "completing, interrupted",
   "completing, no eventfd",
   "lost",
};
static enum event event;

/* The sleep during which the submission completes. Sleeps are at their longest
 * by then. */
#define LAST_SLEEP 8

/* The mark of a query whose submission completes while the read waits, how
 * often the read slept, whether the submission ended the last sleep, and the
 * kernel's reference to the eventfd that it signals. */
static uint64_t *completing;
static unsigned sleeps;
static bool woken;
static int done_fd = -1;

static void
complete(void)
{
   for (unsigned i = 0; i < nr_counts; ++i)
      counts[i] = COUNT;
   running = false;
   if (completing)
      p_atomic_set(completing, 1);
   if (done_fd >= 0) {
      const uint64_t one = 1;
      CHECK(write(done_fd, &one, sizeof(one)) == sizeof(one));
      close(done_fd);
      done_fd = -1;
   }
}

static unsigned
open_fds(void)
{
   DIR *dir = opendir("/proc/self/fd");
   CHECK(dir);
   const int dir_fd = dirfd(dir);
   unsigned count = 0;
   struct dirent *ent;
   while ((ent = readdir(dir))) {
      if (ent->d_name[0] == '.')
         continue;
      char link[64];
      char target[256];
      snprintf(link, sizeof(link), "/proc/self/fd/%s", ent->d_name);
      ssize_t n = readlink(link, target, sizeof(target) - 1);
      if (n < 0) {
         /* Transient fd closed concurrently by another thread. */
         if (errno == ENOENT)
            continue;
         count++;
         continue;
      }
      target[n] = '\0';
      /* Ignore opendir()'s own fd and transient /proc/<pid>/.../status reads
       * performed asynchronously by util_queue worker threads during startup
       * (util_thread_has_no_seccomp()). */
      if (atoi(ent->d_name) == dir_fd || strncmp(target, "/proc/", 6) == 0)
         continue;
      count++;
   }
   closedir(dir);
   return count;
}

static int
retire(void *data)
{
   os_time_sleep(5000);
   p_atomic_set(retiring, RETIRED);
   return 0;
}

/* The read that a submission of another thread overlaps: it stops before its
 * look number `at`, until the submission is there and the GPU marked the
 * query. */
static struct {
   bool armed;
   unsigned at, looks, sleeps;
   int64_t skipped_ns;
   struct hk_query_pool *pool;
   VkCommandBuffer cb;
   /* Whether the render retires, instead of a store marking the query. */
   bool retires;
   /* Whether the read saw no submission and did not look at the mark since,
    * and whether it was stopped like that. */
   bool saw_none, between;
   /* Whether the read was stopped, and looked at the mark since. */
   bool stopped, saw_mark;
} overlap;

/* Reads that start while a submission replaces the one of a query, one after
 * each store that does it. */
static struct replaced_read {
   thrd_t thread;
   unsigned looks;
   bool returned, available;
} replaced[8];
static unsigned nr_replaced;
static struct hk_query_pool *replaced_pool;
static _Thread_local struct replaced_read *replaced_self;

/* A submission that the kernel never gets, so nothing signals its point: how
 * often a read looked whether it is done, and the read's eventfd for it. With a
 * command buffer, it is forgotten at look REFUSED_LOOK, and then submitted for
 * good if it is a retry. If the point is reused, other work of the queue has
 * used it and completed by the end of that look. */
#define REFUSED_LOOK 3
static struct {
   struct hk_queue *queue;
   uint64_t point;
   VkCommandBuffer cb;
   bool retry, reused;
   unsigned looks;
   int fd;
} refused;

/* The same for check_reused(), where the read finds the point reached. */
static struct {
   /* The driver knows that the point was reached and does not ask for it. This
    * happens after the read looked up the submission. */
   bool known;
   /* How many submissions are refused like that, one after the other. */
   unsigned left;
} reused;

static void submit(VkCommandBuffer cb);

static bool
is_refused(uint32_t handle, uint64_t point)
{
   return refused.queue && handle == refused.queue->drm.syncobj &&
          point == refused.point;
}

static int submit_overlapping(void *data);
static int read_replaced(void *data);

/* The kernel refuses the submission, and other work of its queue uses the point
 * and completes. The application may submit it again, at the next point. */
static void
reuse_point(void)
{
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(refused.cb);
   CHECK(reused.left);
   hk_query_forget_submit(cmd, refused.queue, refused.point);
   if (--reused.left)
      hk_query_note_submit(cmd, refused.queue, ++refused.point);
}

static void
before_look(const volatile void *address)
{
   if (replaced_self)
      p_atomic_inc(&replaced_self->looks);
   if (reused.known && reused.left &&
       address == &refused.queue->drm.signalled_value) {
      const uint64_t point = refused.point;
      reuse_point();
      __atomic_store_n(&refused.queue->drm.signalled_value, point,
                       __ATOMIC_RELEASE);
   }
   const bool mark = overlap.pool && address == overlap.pool->bo_map;
   if (overlap.stopped)
      overlap.saw_mark |= mark;
   if (!overlap.armed)
      return;

   struct hk_oq_submit *s = &overlap.pool->oq_submit[0];
   if (overlap.looks++ == overlap.at) {
      overlap.armed = false;
      overlap.between = mark && overlap.saw_none;
      thrd_t thread;
      CHECK(thrd_create(&thread, submit_overlapping, NULL) == thrd_success);
      thrd_join(thread, NULL);
      overlap.stopped = true;
      overlap.saw_mark = mark;
   } else if (address == &s->point) {
      overlap.saw_none = !s->point;
   } else if (mark) {
      overlap.saw_none = false;
   }
}

static void
after_store(const volatile void *address)
{
   if (!replaced_pool || (address != &replaced_pool->oq_submit[0].point &&
                          address != &replaced_pool->oq_submit[0].queue))
      return;

   CHECK(nr_replaced < ARRAY_SIZE(replaced));
   struct replaced_read *r = &replaced[nr_replaced++];
   *r = (struct replaced_read){0};
   CHECK(thrd_create(&r->thread, read_replaced, r) == thrd_success);
   /* It returns, or keeps looking until the submission is replaced. */
   while (!p_atomic_read(&r->returned) && p_atomic_read(&r->looks) < 1000)
      thrd_yield();
}

static void
before_sleep(void)
{
   if (overlap.armed)
      overlap.sleeps++;
}

/* Spins end when they first look at the clock: a waiting read then always
 * takes the same looks. */
static int64_t
spin_clock(void)
{
   if (overlap.armed)
      overlap.skipped_ns += 20000;
   return os_time_get_nano() + overlap.skipped_ns;
}

int __real_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                                  unsigned num_handles, int64_t timeout_nsec,
                                  unsigned flags, uint32_t *first_signaled);
int __wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                                  unsigned num_handles, int64_t timeout_nsec,
                                  unsigned flags, uint32_t *first_signaled);
int
__wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   waits++;
   if (num_handles == 1 && is_refused(handles[0], points[0])) {
      const unsigned look = p_atomic_inc_return(&refused.looks);
      if (reused.left) {
         reuse_point();
         return 0;
      }
      if (look == REFUSED_LOOK && refused.cb) {
         hk_query_forget_submit(hk_cmd_buffer_from_handle(refused.cb),
                                refused.queue, refused.point);
         if (refused.retry)
            submit(refused.cb);
         if (refused.reused)
            return 0;
      }
      /* Give up on a read that waits for it forever. */
      return look < 1000 ? -ETIME : 0;
   }
   if (running && num_handles == 1 && handles[0] == queue->drm.syncobj &&
       points[0] >= running_point) {
      if (!timeout_nsec) {
         looks++;
         if (event == LOST && looks == LAST_SLEEP)
            return -ENODEV;
         /* Give up on a read that does not sleep in ppoll(). */
         if (completing && looks == 1000)
            complete();
         return -ETIME;
      }
      /* The submission outlasts any wait that starts before the render
       * retires, but not one that starts later. */
      if (retiring && !p_atomic_read(retiring)) {
         os_time_sleep(MAX2(timeout_nsec - os_time_get_nano(), 0) / 1000);
         return -ETIME;
      }
      complete();
   }
   return __real_drmSyncobjTimelineWait(fd, handles, points, num_handles,
                                        timeout_nsec, flags, first_signaled);
}

int __wrap_drmSyncobjEventfd(int fd, uint32_t handle, uint64_t point, int ev_fd,
                             uint32_t flags);
int
__wrap_drmSyncobjEventfd(int fd, uint32_t handle, uint64_t point, int ev_fd,
                         uint32_t flags)
{
   if (is_refused(handle, point)) {
      CHECK(refused.fd < 0);
      refused.fd = fcntl(ev_fd, F_DUPFD_CLOEXEC, 0);
      CHECK(refused.fd >= 0);
      return 0;
   }
   /* Completion is what counts, not that the kernel has the submission. */
   CHECK(running && handle == queue->drm.syncobj && point >= running_point);
   CHECK(!flags);
   if (event == NO_EVENTFD) {
      errno = EOPNOTSUPP;
      return -1;
   }
   CHECK(done_fd < 0);
   done_fd = fcntl(ev_fd, F_DUPFD_CLOEXEC, 0);
   CHECK(done_fd >= 0);
   return 0;
}

int __real_ppoll(struct pollfd *fds, nfds_t nfds,
                 const struct timespec *timeout, const sigset_t *sigmask);
int __wrap_ppoll(struct pollfd *fds, nfds_t nfds,
                 const struct timespec *timeout, const sigset_t *sigmask);
int
__wrap_ppoll(struct pollfd *fds, nfds_t nfds, const struct timespec *timeout,
             const sigset_t *sigmask)
{
   CHECK(nfds == 1 && timeout && !timeout->tv_sec &&
         timeout->tv_nsec <= 250000);
   CHECK((fds[0].fd < 0) == (event == NO_EVENTFD));
   sleeps++;
   if (event == INTERRUPTED && sleeps < LAST_SLEEP) {
      errno = EINTR;
      return -1;
   }
   if (!completing || sleeps != LAST_SLEEP)
      return __real_ppoll(fds, nfds, timeout, sigmask);

   complete();
   if (event == NO_EVENTFD)
      return __real_ppoll(fds, nfds, timeout, sigmask);

   /* Only the submission ends this sleep in time. */
   const int ret =
      __real_ppoll(fds, nfds, &(struct timespec){.tv_sec = 5}, sigmask);
   woken = ret == 1 && fds[0].revents == POLLIN;
   return ret;
}

struct query_case {
   const char *name;
   VkQueryType type;
   VkQueryPipelineStatisticFlags stats;
   /* Counted by the render itself, not by compute work around it. */
   bool render;
   /* The query spans two renders, or can be marked by a retiring one. */
   bool spans, retires;
};

#define STAT(name) VK_QUERY_PIPELINE_STATISTIC_##name

static const struct query_case cases[] = {
   {"fragment invocations", VK_QUERY_TYPE_PIPELINE_STATISTICS,
    STAT(FRAGMENT_SHADER_INVOCATIONS_BIT), .render = true},
   {"fragment and vertex", VK_QUERY_TYPE_PIPELINE_STATISTICS,
    STAT(FRAGMENT_SHADER_INVOCATIONS_BIT) | STAT(VERTEX_SHADER_INVOCATIONS_BIT),
    .render = true},
   {"mesh invocations", VK_QUERY_TYPE_PIPELINE_STATISTICS,
    STAT(MESH_SHADER_INVOCATIONS_BIT_EXT), .render = true},
   {"mesh primitives", VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT,
    .render = true},
   {"occlusion, two renders", VK_QUERY_TYPE_OCCLUSION, .render = true,
    .spans = true},
   {"occlusion, one render", VK_QUERY_TYPE_OCCLUSION, .render = true,
    .retires = true},
   {"vertex invocations", VK_QUERY_TYPE_PIPELINE_STATISTICS,
    STAT(VERTEX_SHADER_INVOCATIONS_BIT)},
   {"compute invocations", VK_QUERY_TYPE_PIPELINE_STATISTICS,
    STAT(COMPUTE_SHADER_INVOCATIONS_BIT)},
   {"primitives generated", VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT},
};

/* A render that draws: the driver turns an empty one into compute work. */
static void
render(VkCommandBuffer cb)
{
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = target_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {64, 64},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   const VkClearAttachment clear = {VK_IMAGE_ASPECT_COLOR_BIT};
   const VkClearRect rect = {.rect = {{8, 8}, {16, 16}}, .layerCount = 1};
   PROC(CmdBeginRendering)(cb, &info);
   PROC(CmdClearAttachments)(cb, 1, &clear, 1, &rect);
   PROC(CmdEndRendering)(cb);
}

/* Query 0 of the pool as the CPU reads it: whether it is available, and its
 * reports added up. */
static bool
read_query(VkQueryPool pool, unsigned reports, VkQueryResultFlags flags,
           uint64_t *sum)
{
   uint64_t data[8] = {0};
   CHECK(reports < ARRAY_SIZE(data));
   const VkResult result = PROC(GetQueryPoolResults)(
      device, pool, 0, 1, sizeof(data), data, sizeof(data),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | flags);
   CHECK(result == VK_SUCCESS || result == VK_NOT_READY);
   CHECK((result == VK_SUCCESS) == (data[reports] != 0));

   *sum = 0;
   for (unsigned i = 0; i < reports; ++i)
      *sum += data[i];
   return result == VK_SUCCESS;
}

static void
submit(VkCommandBuffer cb)
{
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   CHECK(PROC(QueueSubmit)(vk_queue_to_handle(&queue->vk), 1, &submit,
                           VK_NULL_HANDLE) == VK_SUCCESS);
}

static VkQueryPool
create_pool(const struct query_case *c)
{
   const VkQueryPoolCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = c->type,
      .queryCount = QUERIES,
      .pipelineStatistics = c->stats,
   };
   VkQueryPool handle;
   CHECK(PROC(CreateQueryPool)(device, &info, NULL, &handle) == VK_SUCCESS);
   PROC(ResetQueryPool)(device, handle, 0, QUERIES);
   return handle;
}

/* Count query 0 of the pool, after a reset if it was used before. */
static VkCommandBuffer
record(const struct query_case *c, VkQueryPool handle, bool reset)
{
   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   if (reset)
      PROC(CmdResetQueryPool)(cb, handle, 0, 1);
   if (c->type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT)
      PROC(CmdBeginQueryIndexedEXT)(cb, handle, 0, 0, 0);
   else
      PROC(CmdBeginQuery)(cb, handle, 0, 0);
   render(cb);
   if (c->spans)
      render(cb);
   if (c->type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT)
      PROC(CmdEndQueryIndexedEXT)(cb, handle, 0, 0);
   else
      PROC(CmdEndQuery)(cb, handle, 0);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

/* Submit c, let the GPU mark it available, and read it with flags. What e says
 * happens while the read waits. */
static bool
check(const struct query_case *c, VkQueryResultFlags flags, enum event e)
{
   VkQueryPool handle = create_pool(c);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   VkCommandBuffer cb = record(c, handle, false);

   running = true;
   running_point = 0;
   submit(cb);
   CHECK(running);

   /* An occlusion pool keeps its counts elsewhere, and only for draws: there
    * the test looks at the availability alone. */
   const bool occlusion = c->type == VK_QUERY_TYPE_OCCLUSION;
   const unsigned reports = c->stats ? util_bitcount(c->stats) : 1;
   counts = occlusion ? NULL : (void *)((char *)q->bo_map + q->query_start);
   nr_counts = occlusion ? 0 : reports;
   const uint64_t final = occlusion ? 0 : (uint64_t)reports * COUNT;

   const bool retired = c->retires && q->avail_shift;

   /* The counts of compute work, and on AGX2 also those of a render, are in
    * memory before the mark is: a read takes them at once. */
   const bool early =
      !c->render || retired || !agx_chip_agx3_path(dev->dev.chip);
   for (unsigned i = 0; early && i < nr_counts; ++i)
      counts[i] = COUNT;
   thrd_t thread;
   const unsigned fds = open_fds();
   const int64_t start_ns = os_time_get_nano();
   event = e;
   looks = 0;
   sleeps = 0;
   woken = false;
   if (e == RETIRES) {
      CHECK(retired);
      retiring = q->bo_map;
      CHECK(thrd_create(&thread, retire, NULL) == thrd_success);
   } else if (e != NOTHING) {
      CHECK(retired);
      completing = q->bo_map;
   } else if (q->avail_shift) {
      p_atomic_set((uint64_t *)q->bo_map, retired ? RETIRED : 1);
   } else {
      p_atomic_set((uint32_t *)q->bo_map, 1);
   }

   uint64_t sum;
   waits = 0;
   bool available = read_query(handle, reports, flags, &sum);
   bool ok;
   if (completing)
      ok = available && !running && sum == final && sleeps == LAST_SLEEP &&
           woken == (e != NO_EVENTFD);
   else if (early)
      ok = available && running && sum == final;
   else if (flags & VK_QUERY_RESULT_WAIT_BIT)
      ok = available && !running && sum == final;
   else
      ok = !available && running;
   /* One question to the kernel answers a read of a marked query. */
   if (e == NOTHING && waits != (early ? 0 : 1)) {
      printf("FAIL %-24s asked the kernel %u times\n", c->name, waits);
      ok = false;
   }
   completing = NULL;
   if (e == RETIRES) {
      /* It sleeps while it waits, soon for 250 us at a time. */
      ok &= looks <= 10 + (os_time_get_nano() - start_ns) / 250000;
      thrd_join(thread, NULL);
      retiring = NULL;
   }
   printf("%s %-24s %-5s while %s: %s, count %llu\n", ok ? "ok  " : "FAIL",
          c->name, flags & VK_QUERY_RESULT_WAIT_BIT ? "wait" : "poll",
          e == RETIRES && !running ? "retiring, then done" : event_names[e],
          available ? "available" : "not ready", (unsigned long long)sum);

   /* Every result is there once the submission completed. */
   complete();
   available = read_query(handle, reports, 0, &sum);
   if (!available || sum != final) {
      printf("FAIL %-24s completed: %s, count %llu\n", c->name,
             available ? "available" : "not ready", (unsigned long long)sum);
      ok = false;
   }
   if (open_fds() != fds) {
      printf("FAIL %-24s left %d file descriptors\n", c->name,
             (int)(open_fds() - fds));
      ok = false;
   }

   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyQueryPool)(device, handle, NULL);
   return ok;
}

/* The other thread: submit, and let the GPU mark the query while the
 * submission runs. The counts are there only if the render retired. */
static int
submit_overlapping(void *data)
{
   struct hk_query_pool *q = overlap.pool;
   CHECK(!q->oq_submit[0].point);
   running = true;
   running_point = queue->drm.timeline_value + 1;
   submit(overlap.cb);
   CHECK(running && q->oq_submit[0].point >= running_point);

   for (unsigned i = 0; i < nr_counts; ++i)
      counts[i] = overlap.retires ? COUNT : 0;
   if (q->avail_shift)
      p_atomic_set((uint64_t *)q->bo_map, overlap.retires ? RETIRED : 1);
   else
      p_atomic_set((uint32_t *)q->bo_map, 1);
   return 0;
}

/* Wait for a query that another thread submits during the read, once at each
 * look that the read takes until then. If a store marks the query, the read
 * returns the counts, so only once the submission completed. If its render
 * retires, the read returns them while the submission runs on, and without a
 * look at it.
 *
 * An idle M5 does not wait for a query that nothing submitted ends
 * (hk_query_wait_for_available()). There the read may also find the query not
 * ready, but only if its last look at the mark came before the submission.
 *
 * With spin_only, call the spin at the start of such a read by itself. It does
 * not wait for the submission, so it must not say that the query is done. */
static bool
check_overlapping(const struct query_case *c, bool retires, bool spin_only)
{
   VkQueryPool handle = create_pool(c);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   CHECK(q->oq_submit && (q->avail_shift || !(retires || spin_only)));
   VkCommandBuffer cb = record(c, handle, false);

   if (c->type == VK_QUERY_TYPE_OCCLUSION)
      CHECK(hk_ensure_occlusion_query(dev, q, 0) == VK_SUCCESS);
   counts = (uint64_t *)hk_query_report_map(dev, q, 0);
   nr_counts = c->stats ? util_bitcount(c->stats) : 1;
   const uint64_t final = (uint64_t)nr_counts * COUNT;

   const bool gives_up = !spin_only && agx_chip_hal300_path(dev->dev.chip);

   /* Once a read sleeps between its looks, it only repeats them. */
   unsigned stops = 0, between = 0, missed = 0, wrong = 0;
   bool sleeping = false;
   while (!sleeping) {
      PROC(ResetQueryPool)(device, handle, 0, QUERIES);
      event = NOTHING;
      looks = 0;
      memset(&overlap, 0, sizeof(overlap));
      overlap.at = stops;
      overlap.pool = q;
      overlap.cb = cb;
      overlap.retires = retires;
      overlap.armed = true;

      uint64_t sum = 0;
      bool available;
      if (spin_only)
         available = hk_oq_spin_until_retired(dev, q, 0);
      else
         available =
            read_query(handle, nr_counts, VK_QUERY_RESULT_WAIT_BIT, &sum);
      overlap.pool = NULL;

      /* It was over before that look. */
      if (overlap.armed) {
         overlap.armed = false;
         CHECK(!available && (spin_only || gives_up));
         break;
      }

      const bool miss = gives_up && !overlap.saw_mark;
      bool ok;
      if (spin_only || miss)
         ok = !available && running;
      else if (retires)
         ok = available && sum == final && running && !looks;
      else
         ok = available && sum == final && !running;
      if (!ok && !wrong++)
         printf("FAIL %-24s stopped at look %u%s: %s, count %llu, %s\n",
                c->name, stops, overlap.between ? " after no submission" : "",
                available ? "available" : "not ready", (unsigned long long)sum,
                running ? "running" : "completed");
      stops++;
      between += overlap.between;
      missed += miss;
      sleeping = overlap.sleeps >= 3;

      complete();
      CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   }

   /* The spin looks at the mark first, so only the read has such a stop. */
   const bool ok = !wrong && stops - missed > 16 && (spin_only || between);
   printf("%s %-24s %-5s submitted during it, %s: %u stops, %u after no "
          "submission, %u too late, %u wrong\n",
          ok ? "ok  " : "FAIL", c->name, spin_only ? "spin" : "wait",
          retires ? "retired" : "stored", stops, between, missed, wrong);

   nr_counts = 0;
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   PROC(DestroyQueryPool)(device, handle, NULL);
   return ok;
}

static int
read_replaced(void *data)
{
   struct replaced_read *r = data;
   replaced_self = r;
   uint64_t sum;
   r->available =
      read_query(hk_query_pool_to_handle(replaced_pool), 1, 0, &sum);
   p_atomic_set(&r->returned, true);
   return 0;
}

/* A submission resets and ends a query again while an earlier one that ended
 * it still runs, with its mark set. Whatever a read finds in between, neither
 * is complete. */
static bool
check_replaced(void)
{
   const struct query_case *c = &cases[0];
   VkQueryPool handle = create_pool(c);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   VkCommandBuffer cbs[2] = {record(c, handle, false), record(c, handle, true)};

   counts = (uint64_t *)hk_query_report_map(dev, q, 0);
   nr_counts = 1;
   event = NOTHING;
   running = true;
   running_point = queue->drm.timeline_value + 1;
   submit(cbs[0]);
   p_atomic_set((uint32_t *)q->bo_map, 1);

   nr_replaced = 0;
   replaced_pool = q;
   submit(cbs[1]);
   for (unsigned i = 0; i < nr_replaced; ++i)
      thrd_join(replaced[i].thread, NULL);
   replaced_pool = NULL;

   bool ok = nr_replaced && running;
   for (unsigned i = 0; i < nr_replaced; ++i)
      ok &= !replaced[i].available;
   printf("%s submission replaced: %u reads, available", ok ? "ok  " : "FAIL",
          nr_replaced);
   for (unsigned i = 0; i < nr_replaced; ++i)
      printf(" %u", replaced[i].available);
   printf("\n");

   complete();
   uint64_t sum;
   if (!read_query(handle, 1, 0, &sum) || sum != COUNT) {
      printf("FAIL submission replaced: not ready once completed\n");
      ok = false;
   }
   nr_counts = 0;
   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 2, cbs);
   PROC(DestroyQueryPool)(device, handle, NULL);
   return ok;
}

/* The submission that check_forgotten() and check_refused() note, but never
 * make: on the queue of the others, at a point that they do not get to, or on
 * another queue. */
static void
refuse_on(struct hk_queue *other)
{
   refused.queue = other ? other : queue;
   refused.point = queue->drm.timeline_value + 100;
   refused.cb = VK_NULL_HANDLE;
   refused.retry = false;
   refused.reused = false;
   refused.looks = 0;
   refused.fd = -1;
}

static struct hk_queue *
create_other_queue(void)
{
   struct hk_queue *other = calloc(1, sizeof(*other));
   CHECK(other);
   other->drm.syncobj = UINT32_MAX;
   return other;
}

/* The kernel refuses a submission that ends a query again, in two command
 * buffers, while an earlier one that ended it still runs, with its mark set.
 * Whatever a read finds in between, the query is not complete, and afterwards
 * it belongs to the earlier submission. */
static bool
check_forgotten(bool other_queue)
{
   const struct query_case *c = &cases[0];
   VkQueryPool handle = create_pool(c);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   VkCommandBuffer cbs[3] = {record(c, handle, false), record(c, handle, true),
                             record(c, handle, true)};

   counts = (uint64_t *)hk_query_report_map(dev, q, 0);
   nr_counts = 1;
   event = NOTHING;
   running = true;
   running_point = queue->drm.timeline_value + 1;
   submit(cbs[0]);
   p_atomic_set((uint32_t *)q->bo_map, 1);
   const struct hk_oq_submit first = q->oq_submit[0];
   CHECK(first.queue == queue && first.point >= running_point);

   struct hk_queue *other = other_queue ? create_other_queue() : NULL;
   refuse_on(other);
   nr_replaced = 0;
   replaced_pool = q;
   for (unsigned i = 1; i < ARRAY_SIZE(cbs); ++i)
      hk_query_note_submit(hk_cmd_buffer_from_handle(cbs[i]), refused.queue,
                           refused.point);
   CHECK(q->oq_submit[0].queue == refused.queue &&
         q->oq_submit[0].point == refused.point);
   const unsigned noted = nr_replaced;
   for (unsigned i = 1; i < ARRAY_SIZE(cbs); ++i)
      hk_query_forget_submit(hk_cmd_buffer_from_handle(cbs[i]), refused.queue,
                             refused.point);
   for (unsigned i = 0; i < nr_replaced; ++i)
      thrd_join(replaced[i].thread, NULL);
   replaced_pool = NULL;

   bool ok = noted && nr_replaced > noted && running;
   for (unsigned i = 0; i < nr_replaced; ++i)
      ok &= !replaced[i].available;
   const bool restored = q->oq_submit[0].queue == first.queue &&
                         q->oq_submit[0].point == first.point;
   uint64_t sum;
   const bool early = read_query(handle, 1, 0, &sum);
   ok &= restored && !early;
   printf("%s submission refused, %s queue: %u reads, available",
          ok ? "ok  " : "FAIL", other_queue ? "other" : "same", nr_replaced);
   for (unsigned i = 0; i < nr_replaced; ++i)
      printf(" %u", replaced[i].available);
   printf(", then %u, earlier one %s\n", early, restored ? "back" : "lost");

   complete();
   if (!read_query(handle, 1, 0, &sum) || sum != COUNT) {
      printf("FAIL submission refused: not ready once completed\n");
      ok = false;
   }
   nr_counts = 0;
   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);

   /* After a host reset there is no earlier submission to go back to. */
   PROC(ResetQueryPool)(device, handle, 0, QUERIES);
   hk_query_note_submit(hk_cmd_buffer_from_handle(cbs[1]), refused.queue,
                        refused.point);
   hk_query_forget_submit(hk_cmd_buffer_from_handle(cbs[1]), refused.queue,
                          refused.point);
   if (q->oq_submit[0].point) {
      printf("FAIL submission refused after a reset: still noted\n");
      ok = false;
   }

   refused.queue = NULL;
   PROC(FreeCommandBuffers)(device, pool, ARRAY_SIZE(cbs), cbs);
   PROC(DestroyQueryPool)(device, handle, NULL);
   free(other);
   return ok;
}

/* A read waits for a submission that is then refused. It goes on to wait for
 * the retry, or else for the earlier submission that ended the query, and
 * returns its counts. A query that a render can mark keeps the read asleep
 * until then: only the submission that it waits for now may wake it.
 *
 * With point_reused, the wait for the refused submission succeeds, because
 * other work of its queue completed at that point. The points of one queue
 * complete in order, so that work can only overtake submissions of another
 * queue. */
static bool
check_refused(const struct query_case *c, bool earlier, bool retry,
              bool other_queue, bool point_reused)
{
   CHECK(earlier || retry);
   CHECK(other_queue || !point_reused);
   VkQueryPool handle = create_pool(c);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   VkCommandBuffer cbs[2] = {record(c, handle, false),
                             record(c, handle, earlier)};

   const bool occlusion = c->type == VK_QUERY_TYPE_OCCLUSION;
   CHECK(!occlusion || q->avail_shift);
   counts = occlusion ? NULL : (uint64_t *)hk_query_report_map(dev, q, 0);
   nr_counts = occlusion ? 0 : 1;

   running = true;
   running_point = queue->drm.timeline_value + 1;
   if (earlier)
      submit(cbs[0]);

   struct hk_queue *other = other_queue ? create_other_queue() : NULL;
   refuse_on(other);
   refused.cb = cbs[1];
   refused.retry = retry;
   refused.reused = point_reused;
   hk_query_note_submit(hk_cmd_buffer_from_handle(cbs[1]), refused.queue,
                        refused.point);

   const unsigned fds = open_fds();
   event = occlusion ? COMPLETES : NOTHING;
   looks = 0;
   sleeps = 0;
   woken = false;
   if (occlusion)
      completing = q->bo_map;
   else
      p_atomic_set((uint32_t *)q->bo_map, 1);

   uint64_t sum;
   const bool available = read_query(handle, 1, VK_QUERY_RESULT_WAIT_BIT, &sum);
   completing = NULL;
   if (refused.fd >= 0)
      close(refused.fd);

   bool ok = available && !running && sum == (occlusion ? 0 : COUNT) &&
             refused.looks == REFUSED_LOOK;
   if (occlusion)
      ok &= woken && sleeps == LAST_SLEEP;
   printf("%s %-24s wait while refused, %s queue, %s%s%s: %s, count %llu, "
          "%u looks at it\n",
          ok ? "ok  " : "FAIL", c->name, other_queue ? "other" : "same",
          earlier ? "after another" : "first", retry ? ", retried" : "",
          point_reused ? ", point reused" : "",
          available ? "available" : "not ready", (unsigned long long)sum,
          refused.looks);
   if (!retry && open_fds() != fds) {
      printf("FAIL %-24s left %d file descriptors\n", c->name,
             (int)(open_fds() - fds));
      ok = false;
   }

   refused.queue = NULL;
   if (running)
      complete();
   nr_counts = 0;
   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, ARRAY_SIZE(cbs), cbs);
   PROC(DestroyQueryPool)(device, handle, NULL);
   free(other);
   return ok;
}

/* A read finds the point of a submission reached, but by other work: the kernel
 * refused the submission, up to three times in a row, and the earlier one that
 * ended the query still runs. A read that waits returns the counts of that one,
 * and a read that does not wait finds the query not ready. The driver learns
 * that the point was reached from the kernel, or knows it already. It asks the
 * kernel once for each point that it does not know, and once for the earlier
 * submission.
 *
 * With spin_only, call the spin at the start of a read that waits by itself. */
static bool
check_reused(const struct query_case *c, bool wait, bool known,
             unsigned refusals, bool spin_only)
{
   VkQueryPool handle = create_pool(c);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   VkCommandBuffer cbs[2] = {record(c, handle, false), record(c, handle, true)};

   if (c->type == VK_QUERY_TYPE_OCCLUSION)
      CHECK(hk_ensure_occlusion_query(dev, q, 0) == VK_SUCCESS);
   counts = (uint64_t *)hk_query_report_map(dev, q, 0);
   nr_counts = 1;
   counts[0] = 0;
   event = NOTHING;
   running = true;
   running_point = queue->drm.timeline_value + 1;
   submit(cbs[0]);
   if (q->avail_shift)
      p_atomic_set((uint64_t *)q->bo_map, 1);
   else
      p_atomic_set((uint32_t *)q->bo_map, 1);

   struct hk_queue *other = create_other_queue();
   refuse_on(other);
   refused.cb = cbs[1];
   hk_query_note_submit(hk_cmd_buffer_from_handle(cbs[1]), refused.queue,
                        refused.point);
   reused.left = refusals;
   reused.known = known;

   waits = 0;
   uint64_t sum = 0;
   const bool available =
      spin_only
         ? hk_oq_spin_until_retired(dev, q, 0)
         : read_query(handle, 1, wait ? VK_QUERY_RESULT_WAIT_BIT : 0, &sum);
   const unsigned asked = waits;

   bool ok = !reused.left;
   if (wait && !spin_only)
      ok &= available && !running && sum == COUNT;
   else
      ok &= !available && running;
   ok &= asked == (spin_only ? 0 : 1 + (known ? 0 : refusals));
   printf("%s %-24s %-5s point %s reached by other work, %u refused: %s, "
          "count %llu, asked %u times\n",
          ok ? "ok  " : "FAIL", c->name,
          spin_only ? "spin"
          : wait    ? "wait"
                    : "poll",
          known ? "known to be" : "found", refusals,
          available ? "available" : "not ready", (unsigned long long)sum,
          asked);

   memset(&reused, 0, sizeof(reused));
   refused.queue = NULL;
   if (running)
      complete();
   if (!read_query(handle, 1, 0, &sum) || sum != COUNT) {
      printf("FAIL %-24s point reused: not ready once completed\n", c->name);
      ok = false;
   }
   nr_counts = 0;
   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, ARRAY_SIZE(cbs), cbs);
   PROC(DestroyQueryPool)(device, handle, NULL);
   free(other);
   return ok;
}

/* Read queries of three submissions at once, the first of which is done: each
 * gets its own answer, but the driver looks at the pending ones only once. */
static bool
check_several(void)
{
   enum { SUBMISSIONS = 3, COUNTED = 4 };
   /* The submission that ends each query. */
   static const unsigned ends[COUNTED] = {1, 1, 0, 2};
   const VkQueryPoolCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
      .queryCount = COUNTED,
      .pipelineStatistics = STAT(FRAGMENT_SHADER_INVOCATIONS_BIT),
   };
   VkQueryPool handle;
   CHECK(PROC(CreateQueryPool)(device, &info, NULL, &handle) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   PROC(ResetQueryPool)(device, handle, 0, COUNTED);

   nr_counts = 0;

   VkCommandBuffer cbs[SUBMISSIONS];
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = SUBMISSIONS,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, cbs) == VK_SUCCESS);
   for (unsigned s = 0; s < SUBMISSIONS; ++s) {
      const VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      CHECK(PROC(BeginCommandBuffer)(cbs[s], &bi) == VK_SUCCESS);
      for (unsigned i = 0; i < COUNTED; ++i) {
         if (ends[i] != s)
            continue;
         PROC(CmdBeginQuery)(cbs[s], handle, i, 0);
         render(cbs[s]);
         PROC(CmdEndQuery)(cbs[s], handle, i);
      }
      CHECK(PROC(EndCommandBuffer)(cbs[s]) == VK_SUCCESS);
      running = s > 0;
      running_point = 0;
      submit(cbs[s]);
      CHECK(running == (s > 0));
   }

   const bool tracked = agx_chip_agx3_path(dev->dev.chip);
   CHECK(tracked == !!q->oq_submit);
   running_point = tracked ? q->oq_submit[0].point : 0;
   for (unsigned i = 0; i < COUNTED; ++i)
      p_atomic_set((uint32_t *)q->bo_map + i, 1);

   looks = 0;
   uint64_t data[COUNTED][2];
   const VkResult result = PROC(GetQueryPoolResults)(
      device, handle, 0, COUNTED, sizeof(data), data, sizeof(data[0]),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   bool ok = result == (tracked ? VK_NOT_READY : VK_SUCCESS) &&
             looks == (tracked ? 1 : 0);
   for (unsigned i = 0; i < COUNTED; ++i)
      ok &= data[i][1] == (!tracked || ends[i] == 0);
   printf("%s several submissions: available %u %u %u %u, %u looks\n",
          ok ? "ok  " : "FAIL", (unsigned)data[0][1], (unsigned)data[1][1],
          (unsigned)data[2][1], (unsigned)data[3][1], looks);

   complete();
   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, SUBMISSIONS, cbs);
   PROC(DestroyQueryPool)(device, handle, NULL);
   return ok;
}

/* A read that waits when the device is lost ends and closes its eventfd. The
 * device is gone afterwards. */
static bool
check_lost(void)
{
   const VkQueryPoolCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_OCCLUSION,
      .queryCount = 1,
   };
   VkQueryPool handle;
   CHECK(PROC(CreateQueryPool)(device, &info, NULL, &handle) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   PROC(ResetQueryPool)(device, handle, 0, 1);
   CHECK(q->oq_submit && q->avail_shift);

   const unsigned fds = open_fds();
   nr_counts = 0;
   running = true;
   running_point = UINT64_MAX / 2;
   q->oq_submit[0] =
      (struct hk_oq_submit){.queue = queue, .point = running_point};
   event = LOST;
   looks = 0;
   sleeps = 0;
   uint64_t data = 0;
   const VkResult result = PROC(GetQueryPoolResults)(
      device, handle, 0, 1, sizeof(data), &data, sizeof(data),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   const bool registered = done_fd >= 0;
   complete();
   const bool ok = result == VK_ERROR_DEVICE_LOST && registered &&
                   sleeps == LAST_SLEEP - 1 && open_fds() == fds;
   printf("%s wait while %s: %d, %u sleeps\n", ok ? "ok  " : "FAIL",
          event_names[event], result, sleeps);
   PROC(DestroyQueryPool)(device, handle, NULL);
   return ok;
}

static void
create_target(void)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &target) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, target, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &target_memory) ==
         VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, target, target_memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = target,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = info.format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &target_view) == VK_SUCCESS);
}

int
main(void)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
      .transformFeedback = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &xfb,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .hostQueryReset = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .pipelineStatisticsQuery = VK_TRUE,
   };
   const char *extension = VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &extension,
      .pEnabledFeatures = &features,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   VkQueue vk_queue;
   PROC(GetDeviceQueue)(device, 0, 0, &vk_queue);
   queue = container_of(vk_queue_from_handle(vk_queue), struct hk_queue, vk);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);

   create_target();

   printf("%s\n", agx_chip_name(dev->dev.chip));
   bool ok = true;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      ok &= check(&cases[i], 0, NOTHING);
      ok &= check(&cases[i], VK_QUERY_RESULT_WAIT_BIT, NOTHING);
      if (!cases[i].retires || !hk_oq_render_stamps_supported(&dev->dev))
         continue;
      for (enum event e = RETIRES; e <= NO_EVENTFD; ++e)
         ok &= check(&cases[i], VK_QUERY_RESULT_WAIT_BIT, e);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      if (!cases[i].render || !agx_chip_agx3_path(dev->dev.chip))
         continue;
      ok &= check_overlapping(&cases[i], false, false);
      if (cases[i].type == VK_QUERY_TYPE_OCCLUSION &&
          hk_oq_render_stamps_supported(&dev->dev))
         ok &= check_overlapping(&cases[i], false, true);
      if (cases[i].retires && hk_oq_render_stamps_supported(&dev->dev))
         ok &= check_overlapping(&cases[i], true, false);
   }
   if (agx_chip_agx3_path(dev->dev.chip)) {
      ok &= check_replaced();
      for (unsigned refusals = 1; refusals <= 3; refusals += 2) {
         for (int known = 0; known <= 1; ++known) {
            ok &= check_reused(&cases[0], false, known, refusals, false);
            ok &= check_reused(&cases[0], true, known, refusals, false);
         }
         for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
            if (cases[i].type == VK_QUERY_TYPE_OCCLUSION &&
                hk_oq_render_stamps_supported(&dev->dev))
               ok &= check_reused(&cases[i], true, true, refusals, true);
         }
      }
      /* The other queue first: a read that gives up on the refused point makes
       * the driver take every earlier point of that queue for complete. */
      for (int other = 1; other >= 0; --other) {
         ok &= check_forgotten(other);
         for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
            if (i &&
                !(cases[i].retires && hk_oq_render_stamps_supported(&dev->dev)))
               continue;
            for (int reuse = 0; reuse <= other; ++reuse) {
               ok &= check_refused(&cases[i], true, false, other, reuse);
               ok &= check_refused(&cases[i], false, true, other, reuse);
               ok &= check_refused(&cases[i], true, true, other, reuse);
            }
         }
      }
   }
   ok &= check_several();
   if (hk_oq_render_stamps_supported(&dev->dev))
      ok &= check_lost();

   PROC(DestroyImageView)(device, target_view, NULL);
   PROC(DestroyImage)(device, target, NULL);
   PROC(FreeMemory)(device, target_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return !ok;
}
