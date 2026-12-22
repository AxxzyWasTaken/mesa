/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * vkGetEventStatus() while what a render wrote is still on its way to memory
 * (run under the no-op DRM shim, one run per chip).
 *
 * The compute command that sets an event can run before the render ahead of it
 * has written its data back. The test plays the GPU: it sets the event of a
 * submission that has not completed, with the value the command buffer
 * recorded. The host may take the event as set only once the submission of the
 * render has completed, and has to take it at once where no render is ahead of
 * it.
 *
 * An event within the reach of one stream can instead be set by the kernel
 * when the stream retires, with a timestamp. What a retired render wrote is in
 * memory, so that needs no completed submission.
 *
 * Setting an event that is set has no effect: a later set neither hides the
 * render ahead of the first, nor makes the event look reset again.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_event.h"
#include "hk_query_oq.h"
#include "hk_queue.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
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
static struct hk_queue *queue, *second_queue;
static VkDevice device;
static VkCommandPool pool;
/* The command buffers of the case. */
static VkCommandBuffer cbs[64];
static unsigned nr_cbs;
static VkImage target;
static VkDeviceMemory target_memory, buffer_memory;
static VkImageView target_view;
static VkBuffer buffer;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static const char *case_name;
static bool failed;

/* The kernel: the points of the queue timelines the GPU has reached, whether
 * it refuses submissions, and whether it can set events with a timestamp. */
static uint64_t completed = UINT64_MAX, second_completed = UINT64_MAX;
static bool refusing, stamps;

static uint64_t *
reached_by(uint32_t syncobj)
{
   if (queue && syncobj == queue->drm.syncobj)
      return &completed;
   if (second_queue && syncobj == second_queue->drm.syncobj)
      return &second_completed;
   return NULL;
}

/* The shim gives every syncobj the same handle. */
int __wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle);
int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   static uint32_t last;
   *handle = p_atomic_inc_return(&last);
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
   uint64_t *const reached = num_handles == 1 ? reached_by(handles[0]) : NULL;
   if (reached && points[0] > *reached) {
      if (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE ? refusing
                                                        : !timeout_nsec)
         return -ETIME;
      if (!(flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE))
         *reached = points[0];
   }
   return __real_drmSyncobjTimelineWait(fd, handles, points, num_handles,
                                        timeout_nsec, flags, first_signaled);
}

int __real_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                           uint32_t count);
int __wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                           uint32_t count);
int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t count)
{
   const int ret = __real_drmSyncobjQuery(fd, handles, points, count);
   for (uint32_t i = 0; !ret && i < count; ++i) {
      /* The shim leaves the points alone. */
      const uint64_t *const reached = reached_by(handles[i]);
      if (reached) {
         const struct hk_queue *q =
            reached == &completed ? queue : second_queue;
         points[i] = MIN2(q->drm.timeline_value, *reached);
      }
   }
   return ret;
}

static int
refuse_submit(struct agx_device *device, struct drm_asahi_submit *submit,
              struct agx_submit_virt *virt)
{
   errno = ENOMEM;
   return -1;
}

/* How many syncobjs the kernel holds the latest submission for. */
static int (*real_submit)(struct agx_device *, struct drm_asahi_submit *,
                          struct agx_submit_virt *);
static unsigned held_for;

static int
note_submit(struct agx_device *device, struct drm_asahi_submit *submit,
            struct agx_submit_virt *virt)
{
   held_for = submit->in_sync_count;
   return real_submit(device, submit, virt);
}

/* The event under test, and how the command buffer sets it. */
static VkEvent event;
static struct hk_event *ev;
static enum { STORE, RENDER_RETIRES, COMPUTE_RETIRES } how;
static unsigned stores;
static uint32_t store_value;
static uint64_t store_word;

void __real_hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address,
                           uint32_t value, bool after_gfx);
void __wrap_hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address,
                           uint32_t value, bool after_gfx);
void
__wrap_hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address,
                      uint32_t value, bool after_gfx)
{
   if (ev && address == ev->addr) {
      stores++;
      store_value = value;
      store_word = value;
   }
   __real_hk_queue_write(cmd, address, value, after_gfx);
}

void __real_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **target, uint64_t address,
                                   uint64_t size, uint32_t value);
void __wrap_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **target, uint64_t address,
                                   uint64_t size, uint32_t value);
void
__wrap_hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                              uint64_t address, uint64_t size, uint32_t value)
{
   if (ev && address == ev->addr) {
      stores++;
      store_value = value;
      store_word = value | (uint64_t)value << 32;
   }
   __real_hk_g17p_meta_fill_addr(cmd, target, address, size, value);
}

/* What the GPU writes for the set just recorded. */
struct gpu_set {
   __typeof__(how) how;
   uint64_t word;
};

static struct gpu_set
last_set(void)
{
   return (struct gpu_set){how, store_word};
}

static void
gpu_runs(struct gpu_set set)
{
   static uint64_t clock = 123456789;
   p_atomic_set(ev->status, set.how == STORE ? set.word : ++clock);
}

/* The GPU sets the event. */
static void
gpu_sets_event(void)
{
   gpu_runs(last_set());
}

static void
gpu_resets_event(void)
{
   p_atomic_set(ev->status, 0);
}

/* The status of the event, alone on a page. */
static uint64_t *status_page;
static size_t page_size;

/* What the GPU does while the host reads the event: a set, or a reset if
 * NULL. */
static const struct gpu_set *meanwhile;
static volatile sig_atomic_t gpu_waits;

static void
gpu_goes_on(void)
{
   gpu_waits = false;
   if (mprotect(status_page, page_size, PROT_READ | PROT_WRITE))
      abort();
   if (meanwhile)
      gpu_runs(*meanwhile);
   else
      gpu_resets_event();
}

/* The driver is about to replace the status it has read. */
static void
status_written(int sig, siginfo_t *info, void *context)
{
   const uintptr_t offset =
      (uintptr_t)info->si_addr - (uintptr_t)status_page;
   if (gpu_waits && offset < page_size)
      gpu_goes_on();
   else
      signal(sig, SIG_DFL);
}

static void
create_status_page(void)
{
   page_size = sysconf(_SC_PAGESIZE);
   status_page = mmap(NULL, page_size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   CHECK(status_page != MAP_FAILED);
   struct sigaction action = {
      .sa_sigaction = status_written,
      .sa_flags = SA_SIGINFO,
   };
   sigemptyset(&action.sa_mask);
   CHECK(!sigaction(SIGSEGV, &action, NULL));
}

/* The host reads the event. The GPU writes the status right before the driver
 * does, or once the host is done if the driver does not. */
static VkResult
read_meanwhile(const struct gpu_set *set)
{
   meanwhile = set;
   CHECK(!mprotect(status_page, page_size, PROT_READ));
   gpu_waits = true;
   const VkResult status = PROC(GetEventStatus)(device, event);
   if (gpu_waits)
      gpu_goes_on();
   return status;
}

static void
begin_case(const char *name)
{
   case_name = name;
   completed = queue->drm.timeline_value;
   if (second_queue)
      second_completed = second_queue->drm.timeline_value;
   const VkEventCreateInfo info = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
   CHECK(PROC(CreateEvent)(device, &info, NULL, &event) == VK_SUCCESS);
   ev = hk_event_from_handle(event);
   *status_page = 0;
   ev->status = status_page;
}

static void
end_case(void)
{
   completed = second_completed = UINT64_MAX;
   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, nr_cbs, cbs);
   nr_cbs = 0;
   PROC(DestroyEvent)(device, event, NULL);
   ev = NULL;
}

static void
check_status(const char *when, VkResult status, bool set)
{
   CHECK(status == VK_EVENT_SET || status == VK_EVENT_RESET);
   const bool ok = (status == VK_EVENT_SET) == set;
   static const char *const by[] = {"a store", "a retiring render",
                                    "a retiring compute command"};
   printf("%s %-40s %-28s set by %s: %s\n", ok ? "ok  " : "FAIL", case_name,
          when, by[how], status == VK_EVENT_SET ? "set" : "reset");
   failed |= !ok;
}

/* What the host reads now. */
static void
expect(const char *when, bool set)
{
   check_status(when, PROC(GetEventStatus)(device, event), set);
}

/* Whether the host sees an event that follows a render at once: AGX2 has
 * written the data back by then, and so has a retired render. */
static bool
final_after(struct gpu_set set)
{
   return !agx_chip_agx3_path(dev->dev.chip) || set.how == RENDER_RETIRES;
}

static bool
final_when_set(void)
{
   return final_after(last_set());
}

static VkCommandBufferUsageFlags usage;

static VkCommandBuffer
begin(VkCommandBufferLevel level)
{
   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = level,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   CHECK(nr_cbs < ARRAY_SIZE(cbs));
   cbs[nr_cbs++] = cb;
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
   };
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = usage,
      .pInheritanceInfo = &inheritance,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   return cb;
}

static VkCommandBuffer
primary(void)
{
   return begin(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
}

static VkResult
try_submit(unsigned count, const VkCommandBuffer *cbs)
{
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = count,
      .pCommandBuffers = cbs,
   };
   return PROC(QueueSubmit)(vk_queue_to_handle(&queue->vk), 1, &submit,
                            VK_NULL_HANDLE);
}

/* Submit, and return the point that completes the submission. The GPU has not
 * reached it: nothing waited for it. */
static uint64_t
submit(unsigned count, const VkCommandBuffer *cbs)
{
   const uint64_t before = queue->drm.timeline_value;
   CHECK(try_submit(count, cbs) == VK_SUCCESS);
   CHECK(queue->drm.timeline_value > before && completed <= before);
   return queue->drm.timeline_value;
}

static uint64_t
end_and_submit(VkCommandBuffer cb)
{
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return submit(1, &cb);
}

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

#define FRAGMENT                                                               \
   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
#define COPY    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
#define COMPUTE                                                                \
   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
#define HOST    VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT
#define ALL                                                                    \
   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,                                       \
      VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT

static VkMemoryBarrier2
dependency(VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
           VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   return (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
}

static void
barrier(VkCommandBuffer cb, VkMemoryBarrier2 b)
{
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &b,
   };
   PROC(CmdPipelineBarrier2)(cb, &dep);
}

static void
fill(VkCommandBuffer cb)
{
   PROC(CmdFillBuffer)(cb, buffer, 0, VK_WHOLE_SIZE, 1);
}

/* Note what sets the event a primary command buffer has just recorded. */
static void
note_how(VkCommandBuffer cb)
{
   if (stores) {
      CHECK(store_value);
      how = STORE;
      return;
   }

   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const struct hk_cs *cdm =
      cmd->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM];
   how = cdm && cdm->timestamp.end.handle == ev->ts_handle ? COMPUTE_RETIRES
                                                           : RENDER_RETIRES;
}

static void
set_event(VkCommandBuffer cb, VkMemoryBarrier2 b)
{
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &b,
   };
   stores = 0;
   PROC(CmdSetEvent2)(cb, event, &dep);
   if (hk_cmd_buffer_from_handle(cb)->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      note_how(cb);
}

static void
reset_event(VkCommandBuffer cb)
{
   PROC(CmdResetEvent2)(cb, event, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
}

/* A render whose writes a barrier makes available to the host, and a set. */
static struct gpu_set
render_and_set(VkCommandBuffer cb)
{
   render(cb);
   barrier(cb, dependency(FRAGMENT, HOST));
   set_event(cb, dependency(ALL, HOST));
   return last_set();
}

/* The event of a submission that is alone in flight. */
static void
check_alone(uint64_t point, bool after_render)
{
   const bool early = !after_render || final_when_set();
   expect("before the GPU sets it", false);
   gpu_sets_event();
   expect("while the submission runs", early);
   completed = point;
   expect("once it completed", true);
   CHECK(PROC(ResetEvent)(device, event) == VK_SUCCESS);
   expect("after a reset", false);
}

/* The report of #3631: a fragment shader wrote, a barrier made that available
 * to the host, and an event follows. */
static void
render_then_barrier(void)
{
   begin_case("render, barrier, event");
   VkCommandBuffer cb = primary();
   render(cb);
   barrier(cb, dependency(FRAGMENT, HOST));
   set_event(cb, dependency(ALL, HOST));
   check_alone(end_and_submit(cb), true);

   /* The same commands again. */
   case_name = "the same, submitted again";
   check_alone(submit(1, &cb), true);
   end_case();
}

static void
render_then_event(void)
{
   begin_case("render, event with the barrier");
   VkCommandBuffer cb = primary();
   render(cb);
   set_event(cb, dependency(FRAGMENT, HOST));
   check_alone(end_and_submit(cb), true);
   end_case();
}

/* Nothing here makes the data available to the host, so the event may be set
 * by the retiring render. */
static void
render_then_device_event(void)
{
   begin_case("render, event for the device");
   VkCommandBuffer cb = primary();
   render(cb);
   set_event(cb, dependency(ALL, ALL));
   CHECK(how == (stamps ? RENDER_RETIRES : STORE));
   check_alone(end_and_submit(cb), true);
   end_case();
}

static void
render_then_copy(void)
{
   begin_case("render, copy, event");
   VkCommandBuffer cb = primary();
   render(cb);
   barrier(cb, dependency(FRAGMENT, COPY));
   fill(cb);
   barrier(cb, dependency(COPY, HOST));
   set_event(cb, dependency(COPY, HOST));
   check_alone(end_and_submit(cb), true);
   end_case();

   /* The copy is closed when the event follows, so that it can carry it. */
   begin_case("render, copy command, event");
   cb = primary();
   render(cb);
   barrier(cb, dependency(FRAGMENT, COPY));
   fill(cb);
   hk_cmd_buffer_end_compute(hk_cmd_buffer_from_handle(cb));
   set_event(cb, dependency(ALL, ALL));
   CHECK(how == (stamps ? COMPUTE_RETIRES : STORE));
   check_alone(end_and_submit(cb), true);
   end_case();
}

static void
render_in_secondary(void)
{
   begin_case("secondary command buffer");
   VkCommandBuffer secondary = begin(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
   render(secondary);
   barrier(secondary, dependency(FRAGMENT, HOST));
   set_event(secondary, dependency(ALL, HOST));
   CHECK(PROC(EndCommandBuffer)(secondary) == VK_SUCCESS);
   VkCommandBuffer cb = primary();
   stores = 0;
   PROC(CmdExecuteCommands)(cb, 1, &secondary);
   note_how(cb);
   check_alone(end_and_submit(cb), true);
   end_case();
}

static void
render_in_earlier_command_buffer(void)
{
   begin_case("render in an earlier command buffer");
   VkCommandBuffer cb[2] = {primary(), primary()};
   render(cb[0]);
   barrier(cb[0], dependency(FRAGMENT, HOST));
   set_event(cb[1], dependency(ALL, HOST));
   CHECK(PROC(EndCommandBuffer)(cb[0]) == VK_SUCCESS);
   CHECK(PROC(EndCommandBuffer)(cb[1]) == VK_SUCCESS);
   check_alone(submit(2, cb), true);
   end_case();

   begin_case("chain through an earlier command buffer");
   cb[0] = primary();
   cb[1] = primary();
   render(cb[0]);
   barrier(cb[0], dependency(FRAGMENT, COMPUTE));
   set_event(cb[1], dependency(COMPUTE, HOST));
   CHECK(PROC(EndCommandBuffer)(cb[0]) == VK_SUCCESS);
   CHECK(PROC(EndCommandBuffer)(cb[1]) == VK_SUCCESS);
   check_alone(submit(2, cb), true);
   end_case();
}

/* The render is in an earlier submission: only that one has to complete. */
static void
check_earlier(uint64_t render_point, VkCommandBuffer cb, bool after_render)
{
   const uint64_t point = end_and_submit(cb);
   expect("before the GPU sets it", false);
   gpu_sets_event();
   expect("while both submissions run", !after_render || final_when_set());
   completed = render_point;
   expect("while its submission runs", true);
   completed = point;
   expect("once it completed", true);
}

static void
render_in_earlier_submission(void)
{
   begin_case("render in an earlier submission");
   VkCommandBuffer cb = primary();
   render(cb);
   barrier(cb, dependency(FRAGMENT, HOST));
   uint64_t point = end_and_submit(cb);
   cb = primary();
   set_event(cb, dependency(ALL, HOST));
   check_earlier(point, cb, true);
   end_case();

   begin_case("chain through an earlier submission");
   cb = primary();
   render(cb);
   barrier(cb, dependency(FRAGMENT, COMPUTE));
   point = end_and_submit(cb);
   cb = primary();
   set_event(cb, dependency(COMPUTE, HOST));
   check_earlier(point, cb, true);
   end_case();

   begin_case("chain to an earlier submission");
   cb = primary();
   render(cb);
   point = end_and_submit(cb);
   cb = primary();
   barrier(cb, dependency(FRAGMENT, COMPUTE));
   set_event(cb, dependency(COMPUTE, HOST));
   check_earlier(point, cb, true);
   end_case();
}

/* No render is ahead of these: the host takes them at once. A queue without
 * exact priors cannot tell for compute work behind an earlier submission. */
static void
no_render(void)
{
   begin_case("copy, event");
   VkCommandBuffer cb = primary();
   fill(cb);
   barrier(cb, dependency(COPY, HOST));
   set_event(cb, dependency(COPY, HOST));
   check_alone(end_and_submit(cb), false);
   end_case();

   begin_case("event, render");
   cb = primary();
   set_event(cb, dependency(ALL, HOST));
   render(cb);
   check_alone(end_and_submit(cb), false);
   end_case();

   begin_case("event, render in a later command buffer");
   VkCommandBuffer both[2] = {primary(), primary()};
   set_event(both[0], dependency(ALL, HOST));
   render(both[1]);
   CHECK(PROC(EndCommandBuffer)(both[0]) == VK_SUCCESS);
   CHECK(PROC(EndCommandBuffer)(both[1]) == VK_SUCCESS);
   check_alone(submit(2, both), false);
   end_case();

   begin_case("compute, unrelated render");
   cb = primary();
   render(cb);
   const uint64_t point = end_and_submit(cb);
   cb = primary();
   set_event(cb, dependency(COMPUTE, HOST));
   check_earlier(point, cb, !queue->sync.exact_prior);
   end_case();
}

static void
set_by_host(void)
{
   begin_case("event set by the host");
   VkCommandBuffer cb = primary();
   render(cb);
   set_event(cb, dependency(ALL, HOST));
   const uint64_t point = end_and_submit(cb);
   CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
   expect("while the submission runs", true);
   CHECK(PROC(ResetEvent)(device, event) == VK_SUCCESS);
   expect("after a reset", false);
   gpu_sets_event();
   expect("and set by the GPU", final_when_set());
   completed = point;
   expect("once it completed", true);
   end_case();
}

/* Submit a command buffer that the kernel refuses. */
static void
refuse(VkCommandBuffer cb)
{
   const uint64_t features = dev->dev.params.features;
   const __typeof__(dev->dev.ops) ops = dev->dev.ops;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;
   dev->dev.ops.submit = refuse_submit;
   refusing = true;
   CHECK(try_submit(1, &cb) == VK_ERROR_OUT_OF_HOST_MEMORY);
   refusing = false;
   dev->dev.ops = ops;
   dev->dev.params.features = features;
}

static VkSemaphore
create_semaphore(bool timeline)
{
   const VkSemaphoreTypeCreateInfo type = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   const VkSemaphoreCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = timeline ? &type : NULL,
   };
   VkSemaphore semaphore;
   CHECK(PROC(CreateSemaphore)(device, &info, NULL, &semaphore) == VK_SUCCESS);
   return semaphore;
}

/* Submit a command buffer that waits for one semaphore and signals another, and
 * end it if that is still to be done. */
static uint64_t
submit_with(struct hk_queue *q, VkCommandBuffer cb, VkSemaphore wait,
            VkPipelineStageFlags2 wait_stage, VkSemaphore signal)
{
   if (hk_cmd_buffer_from_handle(cb)->vk.state ==
       MESA_VK_COMMAND_BUFFER_STATE_RECORDING)
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   const VkSemaphoreSubmitInfo waits = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = wait,
      .value = 1,
      .stageMask = wait_stage,
   };
   const VkSemaphoreSubmitInfo signals = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = signal,
      .value = 1,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   const VkCommandBufferSubmitInfo cbs = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cb,
   };
   const VkSubmitInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = wait != VK_NULL_HANDLE,
      .pWaitSemaphoreInfos = &waits,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cbs,
      .signalSemaphoreInfoCount = signal != VK_NULL_HANDLE,
      .pSignalSemaphoreInfos = &signals,
   };
   const uint64_t before = q->drm.timeline_value;
   real_submit = dev->dev.ops.submit;
   dev->dev.ops.submit = note_submit;
   CHECK(PROC(QueueSubmit2)(vk_queue_to_handle(&q->vk), 1, &info,
                            VK_NULL_HANDLE) == VK_SUCCESS);
   dev->dev.ops.submit = real_submit;
   CHECK(q->drm.timeline_value > before);
   return q->drm.timeline_value;
}

static void
wait_event(VkCommandBuffer cb, VkEvent awaited, VkMemoryBarrier2 b)
{
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &b,
   };
   PROC(CmdWaitEvents2)(cb, 1, &awaited, &dep);
}

#define HOST_WRITE VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT

static void
wait_for_host(VkCommandBuffer cb, VkEvent answer)
{
   wait_event(cb, answer, dependency(HOST_WRITE, ALL));
}

/* A command buffer that waits for an event and then copies. Where the GPU does
 * not poll for events, the wait alone would leave the submission empty. */
static VkCommandBuffer
wait_and_copy(VkEvent awaited, VkMemoryBarrier2 b)
{
   VkCommandBuffer cb = primary();
   wait_event(cb, awaited, b);
   fill(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

/* A command buffer that can be in flight more than once, where all its sets
 * write the same. */
static VkCommandBuffer
reset_and_set(bool with_render, struct gpu_set *set)
{
   usage = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   VkCommandBuffer cb = primary();
   usage = 0;
   reset_event(cb);
   if (with_render)
      render(cb);
   set_event(cb, dependency(ALL, HOST));
   *set = last_set();
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

static void
gpu_resets_and_sets(struct gpu_set set)
{
   gpu_resets_event();
   gpu_runs(set);
}

/* On chips whose GPU polls for it, the host may set an event that a submission
 * already waits for, and see to an earlier event of the submission first. So
 * it has to see that one while the submission runs. */
static void
host_answers(VkEvent answer)
{
   const bool polls = hk_chip_event_wait_polls(dev->dev.chip);

   for (unsigned later = 0; later < 2; ++later) {
      begin_case(later ? "wait for the host in the next buffer"
                       : "render, event, wait for the host");
      VkCommandBuffer cb[2] = {primary(), primary()};
      render_and_set(cb[0]);
      wait_for_host(cb[later], answer);
      CHECK(PROC(EndCommandBuffer)(cb[0]) == VK_SUCCESS);
      CHECK(PROC(EndCommandBuffer)(cb[1]) == VK_SUCCESS);
      uint64_t point = submit(2, cb);
      expect("before the GPU sets it", false);
      gpu_sets_event();
      expect("while the GPU waits for the host", polls || final_when_set());
      completed = point;
      expect("once it completed", true);
      end_case();
   }

   /* The GPU is past the wait when it sets this one. */
   begin_case("wait for the host, render, event");
   VkCommandBuffer cb = primary();
   wait_for_host(cb, answer);
   render_and_set(cb);
   check_alone(end_and_submit(cb), true);
   end_case();
}

/* A render, a copy that waits for it, and a set the kernel can make when the
 * copy retires: two such sets write the same without sharing a buffer. */
static struct gpu_set
copy_and_set(VkCommandBuffer cb)
{
   render(cb);
   barrier(cb, dependency(FRAGMENT, COPY));
   fill(cb);
   hk_cmd_buffer_end_compute(hk_cmd_buffer_from_handle(cb));
   set_event(cb, dependency(ALL, ALL));
   CHECK(how == (stamps ? COMPUTE_RETIRES : STORE));
   return last_set();
}

/* A set behind the wait writes what the one ahead of it wrote. It can only run
 * once the host has seen that one, so it must not hold it back. */
static void
host_answers_between(VkEvent answer)
{
   const bool polls = hk_chip_event_wait_polls(dev->dev.chip);

   for (unsigned apart = 0; apart < 2; ++apart) {
      begin_case(apart ? "same buffer around a waiting submission"
                       : "same buffer around a wait for the host");
      struct gpu_set set;
      const VkCommandBuffer cb = reset_and_set(true, &set);
      const VkCommandBuffer wait =
         wait_and_copy(answer, dependency(HOST_WRITE, ALL));
      uint64_t first = 0, last;
      if (apart) {
         first = submit(1, &cb);
         submit(1, &wait);
         last = submit(1, &cb);
      } else {
         last = submit(3, (const VkCommandBuffer[]){cb, wait, cb});
      }
      gpu_resets_and_sets(set);
      if (apart) {
         expect("while the first submission runs", final_after(set));
         completed = first;
      }
      expect("while the GPU waits for the host", polls || final_after(set));
      gpu_resets_event();
      expect("after the reset", false);
      gpu_runs(set);
      expect("after the second set", final_after(set));
      completed = last;
      expect("once all completed", true);
      end_case();
   }

   begin_case("timestamps around a wait for the host");
   VkCommandBuffer cb = primary();
   struct gpu_set sets[2];
   for (unsigned i = 0; i < 2; ++i) {
      if (i) {
         wait_for_host(cb, answer);
         reset_event(cb);
      }
      sets[i] = copy_and_set(cb);
   }
   const uint64_t point = end_and_submit(cb);
   gpu_runs(sets[0]);
   expect("while the GPU waits for the host", polls || final_after(sets[0]));
   gpu_resets_event();
   expect("after the reset", false);
   gpu_runs(sets[1]);
   expect("after the second set", final_after(sets[1]));
   completed = point;
   expect("once it completed", true);
   end_case();

   /* Once the submission that waits has completed, the second set does not
    * need the host any more. */
   begin_case("same buffer, the host has answered");
   struct gpu_set set;
   VkCommandBuffer twice = reset_and_set(true, &set);
   VkCommandBuffer wait = wait_and_copy(answer, dependency(HOST_WRITE, ALL));
   submit(1, &twice);
   const uint64_t answered = submit(1, &wait);
   uint64_t last = submit(1, &twice);
   gpu_resets_and_sets(set);
   completed = answered;
   gpu_resets_and_sets(set);
   expect("after the second set", final_after(set));
   completed = last;
   expect("once all completed", true);
   end_case();

   /* The host reads what the first set wrote until the second could have, too.
    * That does not make the second one past. */
   begin_case("same buffer behind renders");
   twice = reset_and_set(false, &set);
   const uint64_t set_once = submit(1, &twice);
   cb = primary();
   render(cb);
   const uint64_t rendered = end_and_submit(cb);
   submit(1, &twice);
   wait = primary();
   wait_for_host(wait, answer);
   render(wait);
   end_and_submit(wait);
   last = submit(1, &twice);
   gpu_resets_and_sets(set);
   completed = set_once;
   expect("while the render runs", final_after(set));
   completed = rendered;
   expect("once the render completed", polls || final_after(set));
   gpu_resets_and_sets(set);
   expect("while the GPU waits for the host", polls || final_after(set));
   completed = last;
   expect("once all completed", true);
   end_case();

   /* A wait the kernel refused is ahead of nothing. */
   if (!agx_chip_agx3_path(dev->dev.chip))
      return;
   begin_case("same buffer around a refused wait");
   twice = reset_and_set(true, &set);
   wait = wait_and_copy(answer, dependency(HOST_WRITE, ALL));
   const uint64_t first = submit(1, &twice);
   refuse(wait);
   CHECK(queue->drm.timeline_value == first);
   last = submit(1, &twice);
   gpu_resets_and_sets(set);
   completed = first;
   gpu_resets_and_sets(set);
   expect("after the second set", final_after(set));
   completed = last;
   expect("once both completed", true);
   end_case();
}

/* The same with two queues: the second set is on the other one, or behind a
 * semaphore that the other one signals. */
static void
host_answers_second_queue(VkEvent answer)
{
   if (!second_queue)
      return;

   const bool polls = hk_chip_event_wait_polls(dev->dev.chip);
   for (unsigned back = 0; back < 2; ++back) {
      begin_case(back ? "same buffer around a wait on queue 2"
                      : "same buffer behind a wait on queue 2");
      const VkSemaphore semaphore = create_semaphore(false);
      const VkSemaphore answered = create_semaphore(false);
      struct gpu_set set;
      const VkCommandBuffer cb = reset_and_set(true, &set);
      const VkCommandBuffer wait =
         wait_and_copy(answer, dependency(HOST_WRITE, ALL));
      const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      const uint64_t first =
         submit_with(queue, cb, VK_NULL_HANDLE, 0, semaphore);
      submit_with(second_queue, wait, semaphore, all,
                  back ? answered : VK_NULL_HANDLE);
      if (back)
         submit_with(queue, cb, answered, all, VK_NULL_HANDLE);
      else
         submit_with(second_queue, cb, VK_NULL_HANDLE, 0, VK_NULL_HANDLE);
      gpu_resets_and_sets(set);
      expect("while its submission runs", final_after(set));
      completed = first;
      expect("while queue 2 waits for the host", polls || final_after(set));
      end_case();
      PROC(DestroySemaphore)(device, semaphore, NULL);
      PROC(DestroySemaphore)(device, answered, NULL);
   }
}

/* Sets of one event for two queues: the same command buffer twice, or two. */
static void
sets_for_two_queues(bool two_buffers, bool with_reset, VkCommandBuffer cb[2],
                    struct gpu_set sets[2])
{
   usage = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   for (unsigned i = 0; i < 2; ++i) {
      if (i && !two_buffers) {
         cb[1] = cb[0];
         sets[1] = sets[0];
         break;
      }
      cb[i] = primary();
      if (with_reset)
         reset_event(cb[i]);
      sets[i] = two_buffers ? copy_and_set(cb[i]) : render_and_set(cb[i]);
      CHECK(PROC(EndCommandBuffer)(cb[i]) == VK_SUCCESS);
   }
   usage = 0;
}

/* Two queues set the event and nothing resets it. Once one of them completed,
 * the host knows that the event is set, whatever the other queue is at. */
static void
set_by_two_queues(void)
{
   if (!second_queue)
      return;

   static const char *const names[2][2] = {
      {"same buffer, busy queue first", "same buffer, busy queue last"},
      {"two buffers, busy queue first", "two buffers, busy queue last"},
   };
   for (unsigned i = 0; i < 8; ++i) {
      const bool busy_last = i & 1, two_buffers = i & 2, both_ran = i & 4;
      begin_case(names[two_buffers][busy_last]);
      VkCommandBuffer cb[2];
      struct gpu_set sets[2];
      sets_for_two_queues(two_buffers, false, cb, sets);
      uint64_t busy = 0;
      if (!busy_last)
         busy = submit_with(queue, cb[0], VK_NULL_HANDLE, 0, VK_NULL_HANDLE);
      const uint64_t point =
         submit_with(second_queue, cb[1], VK_NULL_HANDLE, 0, VK_NULL_HANDLE);
      if (busy_last)
         busy = submit_with(queue, cb[0], VK_NULL_HANDLE, 0, VK_NULL_HANDLE);
      gpu_runs(sets[1]);
      if (!both_ran)
         expect("while both queues run", final_after(sets[1]));
      else
         gpu_runs(sets[0]);
      second_completed = point;
      expect(
         both_ran ? "queue 2 completed, both set it" : "once queue 2 completed",
         true);
      if (!both_ran) {
         gpu_runs(sets[0]);
         expect("after the set of queue 1", true);
      }
      completed = busy;
      expect("once both completed", true);
      end_case();
   }
}

/* A semaphore has one queue reset and set the event behind the other. That the
 * first has completed says nothing about the render of the second. */
static void
set_behind_other_queue(void)
{
   if (!second_queue)
      return;

   for (unsigned i = 0; i < 4; ++i) {
      const bool back = i & 1, two_buffers = i & 2;
      begin_case(back ? "queue 1 resets and sets behind queue 2"
                      : "queue 2 resets and sets behind queue 1");
      struct hk_queue *const q[2] = {back ? second_queue : queue,
                                     back ? queue : second_queue};
      uint64_t *const reached[2] = {back ? &second_completed : &completed,
                                    back ? &completed : &second_completed};
      const VkSemaphore semaphore = create_semaphore(false);
      VkCommandBuffer cb[2];
      struct gpu_set sets[2];
      sets_for_two_queues(two_buffers, true, cb, sets);
      const uint64_t first =
         submit_with(q[0], cb[0], VK_NULL_HANDLE, 0, semaphore);
      const uint64_t last =
         submit_with(q[1], cb[1], semaphore,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_NULL_HANDLE);
      gpu_resets_and_sets(sets[0]);
      expect("while the first runs", final_after(sets[0]));
      *reached[0] = first;
      gpu_resets_and_sets(sets[1]);
      expect("after the second set", final_after(sets[1]));
      *reached[1] = last;
      expect("once both completed", true);
      end_case();
      PROC(DestroySemaphore)(device, semaphore, NULL);
   }
}

/* Queue 2 resets and sets the event, and the host then answers a wait that has
 * queue 1 do the same. Which queue was submitted to first says nothing about
 * which of them wrote the status. */
static void
host_answers_first_queue(VkEvent answer)
{
   if (!second_queue)
      return;

   const bool polls = hk_chip_event_wait_polls(dev->dev.chip);
   static const char *const names[2][2] = {
      {"wait on queue 1, then queue 2", "queue 2, then a wait on queue 1"},
      {"waiting submission, then queue 2",
       "queue 2, then a waiting submission"},
   };
   for (unsigned i = 0; i < 8; ++i) {
      const bool wait_last = i & 1, apart = i & 2, two_buffers = i & 4;
      begin_case(names[apart][wait_last]);
      VkCommandBuffer cb[2];
      struct gpu_set sets[2];
      sets_for_two_queues(two_buffers, true, cb, sets);
      const VkCommandBuffer wait =
         wait_and_copy(answer, dependency(HOST_WRITE, ALL));
      uint64_t point = 0, answered = 0, last = 0;
      for (unsigned turn = 0; turn < 2; ++turn) {
         if (turn != wait_last) {
            point = submit_with(second_queue, cb[1], VK_NULL_HANDLE, 0,
                                VK_NULL_HANDLE);
         } else if (apart) {
            answered = submit(1, &wait);
            last = submit(1, &cb[0]);
         } else {
            last = submit(2, (const VkCommandBuffer[]){wait, cb[0]});
         }
      }
      gpu_resets_and_sets(sets[1]);
      second_completed = point;
      /* A store of its own tells the set apart. */
      const bool known =
         polls || final_after(sets[1]) || (two_buffers && sets[1].how == STORE);
      expect("while queue 1 waits for the host", known);
      expect("read again", known);
      if (apart)
         completed = answered;
      gpu_resets_event();
      expect("after the reset of queue 1", false);
      gpu_runs(sets[0]);
      if (apart)
         expect("while the render of queue 1 runs", final_after(sets[0]));
      completed = last;
      expect("once both completed", true);
      end_case();
   }

   /* The set of queue 1 writes what that of queue 2 wrote. Taking it for run
    * then would leave nothing that says so once it has. */
   begin_case("queue 2 between two waits of queue 1");
   struct gpu_set set;
   const VkCommandBuffer cb = reset_and_set(true, &set);
   const VkCommandBuffer waits[2] = {
      wait_and_copy(answer, dependency(HOST_WRITE, ALL)),
      wait_and_copy(answer, dependency(HOST_WRITE, ALL)),
   };
   submit(3, (const VkCommandBuffer[]){waits[0], cb, waits[1]});
   const uint64_t point =
      submit_with(second_queue, cb, VK_NULL_HANDLE, 0, VK_NULL_HANDLE);
   const uint64_t last = submit(1, &cb);
   gpu_resets_and_sets(set);
   expect("while queue 1 waits for the host", polls || final_after(set));
   second_completed = point;
   gpu_resets_event();
   expect("after the reset of queue 1", false);
   gpu_runs(set);
   expect("while queue 1 waits again", polls || final_after(set));
   completed = last;
   expect("once all completed", true);
   end_case();
}

/* An event waited for with source stages on the device is one the GPU sets. The
 * host has nothing to answer, and sees the event once it is final, also where
 * the GPU polls for it. */
static void
wait_for_device(void)
{
   for (unsigned later = 0; later < 2; ++later) {
      begin_case(later ? "wait for the event in the next buffer"
                       : "render, event, wait for the event");
      VkCommandBuffer cb[2] = {primary(), primary()};
      render_and_set(cb[0]);
      wait_event(cb[later], event, dependency(ALL, HOST));
      CHECK(PROC(EndCommandBuffer)(cb[0]) == VK_SUCCESS);
      CHECK(PROC(EndCommandBuffer)(cb[1]) == VK_SUCCESS);
      check_alone(submit(2, cb), true);
      end_case();
   }

   begin_case("same buffer around a wait for the event");
   struct gpu_set set;
   const VkCommandBuffer cb = reset_and_set(true, &set);
   const VkCommandBuffer wait = wait_and_copy(event, dependency(ALL, HOST));
   const uint64_t first = submit(1, &cb);
   submit(1, &wait);
   const uint64_t last = submit(1, &cb);
   gpu_resets_and_sets(set);
   expect("while the first submission runs", final_after(set));
   completed = first;
   gpu_resets_and_sets(set);
   expect("after the second set", final_after(set));
   completed = last;
   expect("once all completed", true);
   end_case();
}

/* A submission the kernel refuses never completes: the host does not wait for
 * it, and sees an earlier set of the event once that one completed. */
static void
refused(void)
{
   /* On AGX2 the host takes an event as it is, whatever was submitted. */
   if (!agx_chip_agx3_path(dev->dev.chip))
      return;

   begin_case("a later submission is refused");
   VkCommandBuffer cb[2] = {primary(), primary()};
   struct gpu_set sets[2];
   for (unsigned i = 0; i < 2; ++i) {
      render(cb[i]);
      barrier(cb[i], dependency(FRAGMENT, HOST));
      set_event(cb[i], dependency(ALL, HOST));
      sets[i] = last_set();
      CHECK(PROC(EndCommandBuffer)(cb[i]) == VK_SUCCESS);
   }
   const uint64_t point = submit(1, &cb[0]);

   refuse(cb[1]);
   CHECK(queue->drm.timeline_value == point && completed < point);

   gpu_runs(sets[0]);
   expect("while the submission runs", final_after(sets[0]));
   completed = point;
   expect("once it completed", true);
   end_case();
}

/* A set after another one, with less in its first scope. */
static void
set_again_with_less(void)
{
   begin_case("set again, one command buffer");
   VkCommandBuffer cb = primary();
   const struct gpu_set first = render_and_set(cb);
   set_event(cb, dependency(COMPUTE, HOST));
   const struct gpu_set second = last_set();
   uint64_t point = end_and_submit(cb);
   expect("before the GPU sets it", false);
   gpu_runs(first);
   expect("after the first set", final_after(first));
   gpu_runs(second);
   expect("after the second set", final_after(first));
   completed = point;
   expect("once it completed", true);
   end_case();

   for (unsigned polled = 0; polled < 2; ++polled) {
      begin_case(polled ? "set again, next submission, polled"
                        : "set again, next submission");
      cb = primary();
      const struct gpu_set one = render_and_set(cb);
      point = end_and_submit(cb);
      cb = primary();
      set_event(cb, dependency(COMPUTE, HOST));
      const struct gpu_set two = last_set();
      end_and_submit(cb);
      gpu_runs(one);
      if (polled)
         expect("after the first set", final_after(one));
      gpu_runs(two);
      expect("after the second set", final_after(one));
      completed = point;
      expect("once the render completed", true);
      end_case();
   }
}

/* Another queue sets it again, once the first set and its render are done. */
static void
set_again_on_second_queue(void)
{
   if (!second_queue)
      return;

   begin_case("set again, second queue");
   VkSemaphore semaphore = create_semaphore(false);
   VkCommandBuffer cb = primary();
   const struct gpu_set first = render_and_set(cb);
   const uint64_t point = submit_with(queue, cb, VK_NULL_HANDLE, 0, semaphore);
   cb = primary();
   set_event(cb, dependency(ALL, HOST));
   const struct gpu_set second = last_set();
   const uint64_t second_point =
      submit_with(second_queue, cb, semaphore,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_NULL_HANDLE);
   gpu_runs(first);
   expect("after the first set", final_after(first));
   completed = point;
   expect("once the render completed", true);
   gpu_runs(second);
   expect("after the second set", true);
   second_completed = second_point;
   expect("once both completed", true);
   end_case();
   PROC(DestroySemaphore)(device, semaphore, NULL);
}

/* Compute work waits for the render of an earlier submission through a
 * semaphore: of its own submission, or of one between the two. */
static void
wait_for_semaphore(bool timeline, bool between)
{
   static const char *const names[2][2] = {
      {"semaphore", "semaphore, one submission before"},
      {"timeline semaphore", "timeline semaphore, one submission before"},
   };
   begin_case(names[timeline][between]);
   VkSemaphore semaphore = create_semaphore(timeline);
   VkCommandBuffer cb = primary();
   render(cb);
   const uint64_t render_point =
      submit_with(queue, cb, VK_NULL_HANDLE, 0, semaphore);
   if (between) {
      cb = primary();
      fill(cb);
      submit_with(queue, cb, semaphore, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  VK_NULL_HANDLE);
   }
   const unsigned between_held_for = held_for;
   cb = primary();
   set_event(cb, dependency(COMPUTE, HOST));
   const uint64_t point =
      submit_with(queue, cb, between ? VK_NULL_HANDLE : semaphore,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_NULL_HANDLE);

   /* With exact priors the driver has the firmware wait. Otherwise the kernel
    * does not start the submission before the render completed. */
   const bool held = between ? between_held_for : held_for;
   CHECK(held == !queue->sync.exact_prior);
   expect("before the GPU sets it", false);
   if (!held) {
      gpu_sets_event();
      expect("while the render runs", final_when_set());
   }
   completed = render_point;
   gpu_sets_event();
   expect("once the render completed", true);
   completed = point;
   expect("once it completed", true);
   end_case();
   PROC(DestroySemaphore)(device, semaphore, NULL);
}

/* An event stays set until it is reset, whatever sets it again. */
static void
stays_set(void)
{
   begin_case("set, submitted again");
   VkCommandBuffer cb = primary();
   struct gpu_set set = render_and_set(cb);
   uint64_t point = end_and_submit(cb);
   gpu_runs(set);
   completed = point;
   expect("once it completed", true);
   point = submit(1, &cb);
   expect("before the GPU sets it again", true);
   gpu_runs(set);
   expect("while the submission runs", true);
   completed = point;
   expect("once it completed", true);
   end_case();

   /* The application knows from a fence that the event is set. */
   begin_case("set, submitted again, not polled");
   cb = primary();
   set = render_and_set(cb);
   point = end_and_submit(cb);
   gpu_runs(set);
   completed = point;
   submit(1, &cb);
   gpu_runs(set);
   expect("while the submission runs", true);
   end_case();

   begin_case("set by two submissions in flight");
   cb = primary();
   set = render_and_set(cb);
   point = end_and_submit(cb);
   cb = primary();
   const struct gpu_set again = render_and_set(cb);
   end_and_submit(cb);
   gpu_runs(set);
   completed = point;
   gpu_runs(again);
   expect("once the first completed", true);
   end_case();

   begin_case("set by the host, then the GPU");
   cb = primary();
   set = render_and_set(cb);
   CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
   end_and_submit(cb);
   expect("before the GPU sets it again", true);
   gpu_runs(set);
   expect("while the submission runs", true);
   end_case();

   begin_case("set by the host meanwhile");
   cb = primary();
   set = render_and_set(cb);
   end_and_submit(cb);
   CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
   gpu_runs(set);
   expect("while the submission runs", true);
   end_case();
}

/* A reset ends all that. What an earlier submission set stays set until the
 * GPU gets to the reset, however long that takes. */
static void
reset_between(void)
{
   for (unsigned polled = 0; polled < 2; ++polled) {
      begin_case(polled ? "set, reset, set, polled" : "set, reset, set");
      VkCommandBuffer cb = primary();
      struct gpu_set set = render_and_set(cb);
      uint64_t point = end_and_submit(cb);
      cb = primary();
      reset_event(cb);
      struct gpu_set again = render_and_set(cb);
      const uint64_t last = end_and_submit(cb);
      gpu_runs(set);
      if (polled)
         expect("after the first set", final_after(set));
      completed = point;
      expect("once the first completed", true);
      gpu_resets_event();
      if (polled)
         expect("after the reset", false);
      gpu_runs(again);
      expect("after the second set", final_after(again));
      completed = last;
      expect("once both completed", true);
      end_case();

      /* Both submissions write the same. */
      begin_case(polled ? "reset and set, submitted again, polled"
                        : "reset and set, submitted again");
      cb = primary();
      reset_event(cb);
      set = render_and_set(cb);
      point = end_and_submit(cb);
      gpu_resets_event();
      gpu_runs(set);
      completed = point;
      if (polled)
         expect("once it completed", true);
      point = submit(1, &cb);
      if (polled)
         expect("before the GPU resets it", true);
      gpu_resets_event();
      gpu_runs(set);
      expect("after the second set", final_after(set));
      completed = point;
      expect("once both completed", true);
      end_case();
   }

   /* Both in flight at once: when the first has completed, the status can be
    * from either. */
   begin_case("reset and set, twice in flight");
   usage = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   VkCommandBuffer twice = primary();
   usage = 0;
   reset_event(twice);
   const struct gpu_set same = render_and_set(twice);
   const uint64_t once = end_and_submit(twice);
   const uint64_t both = submit(1, &twice);
   gpu_resets_event();
   gpu_runs(same);
   completed = once;
   gpu_resets_event();
   gpu_runs(same);
   expect("after the second set", final_after(same));
   completed = both;
   expect("once both completed", true);
   end_case();

   /* The host sets the event once it knows of the reset, and the GPU again
    * later: it stays set. */
   for (unsigned seen = 0; seen < 2; ++seen) {
      begin_case(seen ? "set by the host after it saw a reset"
                      : "set by the host after a reset completed");
      VkCommandBuffer cb = primary();
      const struct gpu_set first = render_and_set(cb);
      uint64_t point = end_and_submit(cb);
      gpu_runs(first);
      completed = point;
      expect("once the first completed", true);
      cb = primary();
      reset_event(cb);
      point = end_and_submit(cb);
      cb = primary();
      const struct gpu_set again = render_and_set(cb);
      const uint64_t last = end_and_submit(cb);
      gpu_resets_event();
      if (seen)
         expect("after the reset", false);
      else
         completed = point;
      CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
      expect("after the host set it", true);
      gpu_runs(again);
      expect("after the GPU set it again", true);
      completed = last;
      expect("once all completed", true);
      end_case();
   }

   /* The same with a reset that is past when the GPU sets the event. */
   begin_case("set by the GPU, the host and the GPU");
   VkCommandBuffer cb = primary();
   reset_event(cb);
   uint64_t point = end_and_submit(cb);
   cb = primary();
   struct gpu_set set = render_and_set(cb);
   end_and_submit(cb);
   cb = primary();
   const struct gpu_set again = render_and_set(cb);
   end_and_submit(cb);
   gpu_resets_event();
   completed = point;
   gpu_runs(set);
   expect("after the first set", final_after(set));
   CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
   gpu_runs(again);
   expect("after the GPU set it again", true);
   end_case();

   begin_case("set, reset by the host, set");
   cb = primary();
   set = render_and_set(cb);
   point = end_and_submit(cb);
   gpu_runs(set);
   CHECK(PROC(ResetEvent)(device, event) == VK_SUCCESS);
   cb = primary();
   set = render_and_set(cb);
   const uint64_t last = end_and_submit(cb);
   completed = point;
   expect("once the first completed", false);
   gpu_runs(set);
   expect("after the second set", final_after(set));
   completed = last;
   expect("once both completed", true);
   end_case();
}

/* The reset of a submission the kernel refused never comes. */
static void
refused_reset(void)
{
   if (!agx_chip_agx3_path(dev->dev.chip))
      return;

   begin_case("a submission with a reset is refused");
   VkCommandBuffer cb = primary();
   const struct gpu_set set = render_and_set(cb);
   const uint64_t point = end_and_submit(cb);
   cb = primary();
   reset_event(cb);
   render_and_set(cb);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   refuse(cb);
   CHECK(queue->drm.timeline_value == point && completed < point);

   cb = primary();
   const struct gpu_set again = render_and_set(cb);
   end_and_submit(cb);
   gpu_runs(set);
   completed = point;
   gpu_runs(again);
   expect("set again, first completed", true);
   end_case();
}

/* The GPU writes the status after the driver has read it and before it writes
 * it back. vkResetEvent came with both sets in flight, so only what the driver
 * notes says which of them counts. */
static void
written_meanwhile(void)
{
   begin_case("set again while the host reads it");
   VkCommandBuffer cb = primary();
   set_event(cb, dependency(COMPUTE, HOST));
   const struct gpu_set first = last_set();
   end_and_submit(cb);
   cb = primary();
   const struct gpu_set second = render_and_set(cb);
   uint64_t point = end_and_submit(cb);
   CHECK(PROC(ResetEvent)(device, event) == VK_SUCCESS);
   gpu_runs(first);
   check_status("after the first set", read_meanwhile(&second), true);
   expect("after the second set", true);
   completed = point;
   expect("once both completed", true);
   end_case();

   begin_case("reset while the host reads it");
   cb = primary();
   set_event(cb, dependency(COMPUTE, HOST));
   const struct gpu_set before = last_set();
   end_and_submit(cb);
   cb = primary();
   reset_event(cb);
   const struct gpu_set after = render_and_set(cb);
   point = end_and_submit(cb);
   CHECK(PROC(ResetEvent)(device, event) == VK_SUCCESS);
   gpu_runs(before);
   check_status("after the first set", read_meanwhile(NULL), true);
   expect("after the reset", false);
   gpu_runs(after);
   expect("after the second set", final_after(after));
   completed = point;
   expect("once both completed", true);
   end_case();
}

static uint32_t seed;

static unsigned
rnd(unsigned n)
{
   seed = seed * 1664525u + 1013904223u;
   return (seed >> 9) % n;
}

/*
 * Random sets and resets by the GPU and the host against what Vulkan says.
 *
 * The GPU here runs one operation after the other in submission order. One
 * that follows an operation of the other queue comes after a semaphore, so
 * after that submission completed.
 */
static bool
random_program(unsigned program)
{
   enum { MAX_STEPS = 48 };
   struct {
      unsigned q;
      bool set;
      struct gpu_set by;
      uint64_t point;
      /* The point of the last render in the first scope of a set. */
      uint64_t render;
   } steps[MAX_STEPS];
   struct hk_queue *const queues[] = {queue, second_queue};
   uint64_t *const reached[] = {&completed, &second_completed};
   const unsigned nr_queues = second_queue && program % 2 ? 2 : 1;
   uint64_t last_render[2] = {0, 0};
   unsigned nr = 0, ran = 0;

   /* The event: whether it is set, by which operation (-1 for the host), and
    * whether the host has seen that. */
   bool set = false, seen = false;
   int by = -1;
   /* The operations that had run when the host saw it set, -1 if it did not,
    * and those the host knows to have run because it saw a reset since. */
   int ran_when_seen = -1;
   unsigned known = 0;
   /* The host reset it with operations in flight: whether one of them came
    * before or after is open. */
   bool raced = false;

   bool ok = true;
   seed = program * 2654435761u + 11;
   begin_case("random program");
   for (unsigned i = 0; i < 40; ++i) {
      bool in_flight = false, reset_in_flight = false, unsure = false;
      for (unsigned s = 0; s < nr; ++s) {
         const bool done = s < ran && steps[s].point <= *reached[steps[s].q];
         in_flight |= !done;
         reset_in_flight |= !done && !steps[s].set && s >= known;
         /* Timestamps do not tell a set before it from one after it. */
         unsure |= stamps && !done && !steps[s].set;
      }
      raced &= in_flight;

      /* Whether the GPU can run the next operation, and whether it does. */
      const bool can_run = ran < nr &&
                           (!ran || steps[ran].q == steps[ran - 1].q ||
                            *reached[steps[ran - 1].q] >= steps[ran - 1].point);
      bool runs = false;

      const unsigned action = rnd(16);
      if (action < 3 && nr + 3 <= MAX_STEPS) {
         const unsigned q = rnd(nr_queues), first = nr;
         VkCommandBuffer cb = primary();
         bool rendered = false;
         for (unsigned ops = 1 + rnd(3); ops; --ops) {
            if (rnd(2)) {
               render(cb);
               barrier(cb, dependency(FRAGMENT, HOST));
               rendered = true;
            }
            steps[nr].q = q;
            steps[nr].set = rnd(3) != 0;
            steps[nr].render = 0;
            if (!steps[nr].set) {
               reset_event(cb);
            } else if (rnd(2)) {
               set_event(cb, dependency(ALL, HOST));
               steps[nr].render = rendered ? UINT64_MAX : last_render[q];
            } else {
               set_event(cb, dependency(COMPUTE, HOST));
            }
            steps[nr++].by = last_set();
         }
         const uint64_t point =
            submit_with(queues[q], cb, VK_NULL_HANDLE, 0, VK_NULL_HANDLE);
         for (unsigned s = first; s < nr; ++s) {
            steps[s].point = point;
            if (steps[s].render == UINT64_MAX)
               steps[s].render = point;
            if (steps[s].by.how == RENDER_RETIRES)
               steps[s].render = 0;
         }
         if (rendered)
            last_render[q] = point;
      } else if (action < 9 && ran < nr) {
         runs = can_run;
         if (runs && steps[ran].set)
            gpu_runs(steps[ran].by);
         else if (runs)
            gpu_resets_event();
      } else if (action < 11) {
         /* The first submission still running that has nothing left to run. */
         for (unsigned s = 0; s < ran; ++s) {
            if (steps[s].point <= *reached[steps[s].q])
               continue;
            if (ran == nr || steps[ran].point != steps[s].point ||
                steps[ran].q != steps[s].q)
               *reached[steps[s].q] = steps[s].point;
            break;
         }
      } else if (action == 11 && !reset_in_flight) {
         CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
         set = true;
         by = -1;
      } else if (action == 12) {
         CHECK(PROC(ResetEvent)(device, event) == VK_SUCCESS);
         set = seen = false;
         ran_when_seen = -1;
         raced |= in_flight;
      } else if (action > 12) {
         runs = can_run && rnd(2);
         const VkResult status =
            runs ? read_meanwhile(steps[ran].set ? &steps[ran].by : NULL)
                 : PROC(GetEventStatus)(device, event);
         const bool is_final =
            by < 0 || steps[by].render <= *reached[steps[by].q];
         const bool is_done =
            by < 0 || steps[by].point <= *reached[steps[by].q];
         /* The host takes an event of AGX2 as it is. */
         const bool as_is = !agx_chip_agx3_path(dev->dev.chip);
         const char *wrong = NULL;
         if (status == VK_EVENT_SET) {
            if (!set)
               wrong = "set, but it is reset";
            else if (!as_is && !is_final)
               wrong = "set while the render runs";
            seen = true;
            ran_when_seen = ran;
         } else if (!set) {
            /* What else but the first reset since. With two queues, the driver
             * does not know the order. */
            if (ran_when_seen >= 0 && nr_queues == 1) {
               known = ran_when_seen;
               while (steps[known++].set)
                  assert(known < ran);
            }
            ran_when_seen = -1;
         } else {
            if (as_is)
               wrong = "reset, but it is set";
            else if (seen && !unsure)
               wrong = "reset again without a reset";
            else if (is_done && !raced && !unsure)
               wrong = "reset once the submission completed";
            else if (!in_flight)
               wrong = "reset with nothing in flight";
         }
         if (wrong) {
            printf("FAIL random program %u, step %u: %s\n", program, i, wrong);
            ok = false;
            break;
         }
      }

      if (runs && !steps[ran].set) {
         set = seen = false;
      } else if (runs && !set) {
         set = true;
         by = ran;
      }
      ran += runs;
   }
   end_case();
   return ok;
}

static void
random_programs(void)
{
   const unsigned count = 1500;
   unsigned bad = 0;
   for (unsigned i = 0; i < count && bad < 5; ++i)
      bad += !random_program(i);
   if (!bad)
      printf("ok   %u random programs\n", count);
   failed |= bad;
}

static uint32_t
memory_type(uint32_t bits)
{
   return ffs(bits) - 1;
}

static void
create_resources(void)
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
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(req.memoryTypeBits),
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

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   CHECK(PROC(CreateBuffer)(device, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   PROC(GetBufferMemoryRequirements)(device, buffer, &req);
   mai.allocationSize = req.size;
   mai.memoryTypeIndex = memory_type(req.memoryTypeBits);
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &buffer_memory) ==
         VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(device, buffer, buffer_memory, 0) == VK_SUCCESS);
}

/* Run every case. Returns whether the kernel of the chip can set events with a
 * timestamp once it lets compute commands do without the publication of one. */
static bool
run(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, bool with_stamps)
{
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >= VK_SUCCESS &&
         count == 1);

   uint32_t family_count = 1;
   VkQueueFamilyProperties family;
   IPROC(GetPhysicalDeviceQueueFamilyProperties)(pdev, &family_count, &family);
   const unsigned nr_queues = MIN2(family.queueCount, 2);

   const float priorities[] = {1.0f, 1.0f};
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = nr_queues,
      .pQueuePriorities = priorities,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .timelineSemaphore = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = (void *)&f12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   const bool supported = hk_oq_render_stamps_supported(&dev->dev);
   if (with_stamps)
      dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   stamps = supported && (dev->dev.params.features &
                          DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS);
   VkQueue vk_queue;
   PROC(GetDeviceQueue)(device, 0, 0, &vk_queue);
   queue = container_of(vk_queue_from_handle(vk_queue), struct hk_queue, vk);
   if (nr_queues > 1) {
      PROC(GetDeviceQueue)(device, 0, 1, &vk_queue);
      second_queue =
         container_of(vk_queue_from_handle(vk_queue), struct hk_queue, vk);
   }
   CHECK(second_queue ||
         !(dev->dev.params.features & DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES));

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) == VK_SUCCESS);
   create_resources();

   printf("%s, %s retirement timestamps\n", agx_chip_name(dev->dev.chip),
          stamps ? "with" : "without");
   render_then_barrier();
   render_then_event();
   render_then_device_event();
   render_then_copy();
   render_in_secondary();
   render_in_earlier_command_buffer();
   render_in_earlier_submission();
   no_render();
   set_by_host();
   const VkEventCreateInfo event_info = {
      .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
   };
   VkEvent answer;
   CHECK(PROC(CreateEvent)(device, &event_info, NULL, &answer) == VK_SUCCESS);
   host_answers(answer);
   host_answers_between(answer);
   host_answers_second_queue(answer);
   host_answers_first_queue(answer);
   PROC(DestroyEvent)(device, answer, NULL);
   wait_for_device();
   refused();
   set_again_with_less();
   set_again_on_second_queue();
   set_by_two_queues();
   set_behind_other_queue();
   for (unsigned i = 0; i < 4; ++i)
      wait_for_semaphore(i & 1, i & 2);
   stays_set();
   reset_between();
   refused_reset();
   written_meanwhile();
   random_programs();

   PROC(DestroyBuffer)(device, buffer, NULL);
   PROC(FreeMemory)(device, buffer_memory, NULL);
   PROC(DestroyImageView)(device, target_view, NULL);
   PROC(DestroyImage)(device, target, NULL);
   PROC(FreeMemory)(device, target_memory, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   queue = second_queue = NULL;
   IPROC(DestroyDevice)(device, NULL);
   return supported;
}

int
main(void)
{
   create_status_page();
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
   if (run(gipa, instance, false))
      run(gipa, instance, true);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
