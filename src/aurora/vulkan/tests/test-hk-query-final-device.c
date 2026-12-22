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
 */
#include "c11/threads.h"
#include "util/os_time.h"
#include "hk_device.h"
#include "hk_query_oq.h"
#include "hk_query_pool.h"
#include "hk_queue.h"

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
   unsigned count = 0;
   while (readdir(dir))
      count++;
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

/* Submit c, let the GPU mark it available, and read it with flags. What e says
 * happens while the read waits. */
static bool
check(const struct query_case *c, VkQueryResultFlags flags, enum event e)
{
   const VkQueryPoolCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = c->type,
      .queryCount = QUERIES,
      .pipelineStatistics = c->stats,
   };
   VkQueryPool handle;
   CHECK(PROC(CreateQueryPool)(device, &info, NULL, &handle) == VK_SUCCESS);
   VK_FROM_HANDLE(hk_query_pool, q, handle);
   PROC(ResetQueryPool)(device, handle, 0, QUERIES);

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
