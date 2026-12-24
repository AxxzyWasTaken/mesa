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
 * The same goes for a compute command ahead of the one that sets the event,
 * unless it ends with the flush that makes its writes visible to the CPU. The
 * test looks for that flush in the recorded streams.
 *
 * An event within the reach of one stream can instead be set by the kernel
 * when the stream retires, with a timestamp. What a retired render wrote is in
 * memory, so that needs no completed submission.
 *
 * Setting an event that is set has no effect: a later set neither hides the
 * render ahead of the first, nor makes the event look reset again.
 *
 * To reset the event, the GPU clears its status and then counts the reset in
 * the word behind it. A reset that has yet to run changes nothing, whatever is
 * in flight behind it.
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
/* The number of the stream with the store, UINT32_MAX if there is none. */
static uint32_t store_seq;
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

/* The count of a reset, and how many stores to the status were ahead of it. */
static unsigned counts, stores_ahead_of_count;

void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   uint64_t address = 0;
   if (data_size == sizeof(address))
      memcpy(&address, data, sizeof(address));
   if (ev && address == ev->addr + sizeof(uint64_t)) {
      counts++;
      stores_ahead_of_count = stores;
   }
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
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
   p_atomic_set(&ev->status[0], set.how == STORE ? set.word : ++clock);
}

/* The GPU sets the event. */
static void
gpu_sets_event(void)
{
   gpu_runs(last_set());
}

/* The GPU resets the event (hk_event_count_reset()). */
static void
gpu_clears_event(void)
{
   p_atomic_set(&ev->status[0], 0);
}

static void
gpu_counts_reset(void)
{
   p_atomic_inc((uint32_t *)&ev->status[1]);
}

static void
gpu_resets_event(void)
{
   gpu_clears_event();
   gpu_counts_reset();
}

/* The status of the event ends one page, and the count of its resets starts
 * the next one. */
static char *pages;
static size_t page_size;

/* What the GPU does while the host reads the event. */
static struct {
   enum gpu_step { SETS, CLEARS, COUNTS, RESETS } step;
   struct gpu_set set;
} meanwhile;
static volatile sig_atomic_t gpu_waits;

static void
gpu_goes_on(void)
{
   gpu_waits = false;
   if (mprotect(pages, 2 * page_size, PROT_READ | PROT_WRITE))
      abort();
   if (meanwhile.step == SETS)
      gpu_runs(meanwhile.set);
   if (meanwhile.step == CLEARS || meanwhile.step == RESETS)
      gpu_clears_event();
   if (meanwhile.step == COUNTS || meanwhile.step == RESETS)
      gpu_counts_reset();
}

/* The driver is about to read the status: it gets the one from before the GPU
 * goes on. Next it is about to look at the count again. */
static void
status_read(int sig, siginfo_t *info, void *context)
{
   const uintptr_t offset = (uintptr_t)info->si_addr - (uintptr_t)pages;
   if (gpu_waits && offset < page_size) {
      if (mprotect(pages, page_size, PROT_READ | PROT_WRITE) ||
          mprotect(pages + page_size, page_size, PROT_NONE))
         abort();
   } else if (gpu_waits && offset < 2 * page_size) {
      gpu_goes_on();
   } else {
      signal(sig, SIG_DFL);
   }
}

static void
create_status_pages(void)
{
   page_size = sysconf(_SC_PAGESIZE);
   pages = mmap(NULL, 2 * page_size, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   CHECK(pages != MAP_FAILED);
   struct sigaction action = {
      .sa_sigaction = status_read,
      .sa_flags = SA_SIGINFO,
   };
   sigemptyset(&action.sa_mask);
   CHECK(!sigaction(SIGSEGV, &action, NULL));
}

/* The host reads the event. The GPU goes on right after the driver has read the
 * status, or once the host is done if the driver does not look at the count
 * after that. */
static VkResult
read_meanwhile(enum gpu_step step, struct gpu_set set)
{
   meanwhile.step = step;
   meanwhile.set = set;
   CHECK(!mprotect(pages, page_size, PROT_NONE));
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
   ev->status = (uint64_t *)(pages + page_size) - 1;
   ev->status[0] = ev->status[1] = 0;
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
#define SHADERS                                                                \
   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |                                    \
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,                                 \
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT
#define NOTHING VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE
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
   const struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      note_how(cb);
      const struct hk_cs *cs = cmd->current_cs.cs;
      store_seq = how == STORE && cs ? cs->sync.seq : UINT32_MAX;
   }
}

/* How many compute commands of a command buffer that has ended keep what they
 * wrote from the CPU until the kernel has retired them, of those ahead of the
 * stream `before`. Only a flush at the end of the command itself changes that,
 * the one that hk_cdm_publish_flush() records: a flush in a later command does
 * not reach these writes (#3724). The CPU sees what AGX2 wrote. */
static unsigned
count_unpublished(VkCommandBuffer cb, uint32_t before)
{
   if (!agx_chip_agx3_path(dev->dev.chip))
      return 0;

   uint8_t flush[AGX3_CDM_BARRIER_SIZE];
   CHECK(hk_cdm_pack_visibility_flush(dev, true, flush));
   unsigned count = 0;
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type != HK_CS_CDM || !cs->stats.cmds || cs->sync.seq >= before)
         continue;
      const uint8_t *const last = (const uint8_t *)cs->current -
                                  AGX3_CDM_STREAM_TERMINATE_SIZE -
                                  sizeof(flush);
      count += memcmp(last, flush, sizeof(flush)) != 0;
   }
   return count;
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

/* The report of #3724: a copy, then something that ends its compute command,
 * and an event behind a barrier that makes the data available to the host. */
static void
copy_before_render(void)
{
   for (unsigned again = 0; again < 2; ++again) {
      begin_case(again ? "copy, render, copy, event" : "copy, render, event");
      VkCommandBuffer cb = primary();
      fill(cb);
      barrier(cb, dependency(COPY, SHADERS));
      render(cb);
      if (again) {
         barrier(cb, dependency(COPY, COPY));
         fill(cb);
      }
      barrier(cb, dependency(COPY, HOST));
      set_event(cb, dependency(COPY, COPY));
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      const unsigned left = count_unpublished(cb, store_seq);
      check_alone(submit(1, &cb), how == STORE && left);

      /* The driver can still give the copy its flush here, so that the host
       * need not wait. */
      if (how == STORE && hk_cdm_flush_recorded(dev)) {
         printf("%s %-40s %u commands without the flush\n",
                left ? "FAIL" : "ok  ", case_name, left);
         failed |= left != 0;
      }
      end_case();
   }

   /* No dependency names the host, which has no use for the flush then. */
   begin_case("copy, render, event for the device");
   VkCommandBuffer cb = primary();
   fill(cb);
   barrier(cb, dependency(COPY, SHADERS));
   hk_cmd_buffer_end_compute(hk_cmd_buffer_from_handle(cb));
   render(cb);
   set_event(cb, dependency(COPY, COMPUTE));
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   const unsigned left = count_unpublished(cb, store_seq);
   check_alone(submit(1, &cb), how == STORE && left);
   if (hk_cdm_memory_scope_form(dev) && !hk_cdm_visible_completion(dev) &&
       !hk_cdm_alias_scope(dev) && !dev->host_alias.dynamic) {
      printf("%s %-40s %u commands without the flush\n", left ? "ok  " : "FAIL",
             case_name, left);
      failed |= !left;
   }
   end_case();
}

/* The copy is in an earlier command buffer, or in an earlier submission: then
 * only that one has to complete. The barrier to the host is in the same command
 * buffer as the copy, or as the event. */
static void
copy_in_earlier_command_buffer(void)
{
   static const char *const names[2][2] = {
      {"copy in an earlier command buffer", "copy and barrier in an earlier one"},
      {"copy in an earlier submission", "copy and barrier in an earlier submit"},
   };
   for (unsigned i = 0; i < 4; ++i) {
      const bool with_copy = i & 1, apart = i & 2;
      begin_case(names[apart][with_copy]);
      const VkCommandBuffer cb[2] = {primary(), primary()};
      fill(cb[0]);
      if (with_copy)
         barrier(cb[0], dependency(COPY, HOST));
      else
         barrier(cb[0], dependency(COPY, SHADERS));
      CHECK(PROC(EndCommandBuffer)(cb[0]) == VK_SUCCESS);
      const uint64_t copied = apart ? submit(1, cb) : 0;

      if (!with_copy)
         barrier(cb[1], dependency(COPY, HOST));
      set_event(cb[1], dependency(COPY, COPY));
      CHECK(PROC(EndCommandBuffer)(cb[1]) == VK_SUCCESS);
      const uint64_t point = apart ? submit(1, &cb[1]) : submit(2, cb);

      const bool early = how != STORE || !count_unpublished(cb[0], UINT32_MAX);
      expect("before the GPU sets it", false);
      gpu_sets_event();
      expect("while the copy may be in a cache", early);
      if (apart) {
         completed = copied;
         expect("once the copy completed", true);
      }
      completed = point;
      expect("once it completed", true);
      end_case();
   }
}

/* The event says nothing about these copies: the host takes it at once. */
static void
copy_out_of_scope(void)
{
   begin_case("event, copy in a later command buffer");
   VkCommandBuffer cb[2] = {primary(), primary()};
   set_event(cb[0], dependency(ALL, HOST));
   fill(cb[1]);
   CHECK(PROC(EndCommandBuffer)(cb[0]) == VK_SUCCESS);
   CHECK(PROC(EndCommandBuffer)(cb[1]) == VK_SUCCESS);
   check_alone(submit(2, cb), false);
   end_case();

   begin_case("copy, event with no first scope");
   cb[0] = primary();
   cb[1] = primary();
   fill(cb[0]);
   set_event(cb[1], dependency(NOTHING, NOTHING));
   CHECK(PROC(EndCommandBuffer)(cb[0]) == VK_SUCCESS);
   CHECK(PROC(EndCommandBuffer)(cb[1]) == VK_SUCCESS);
   check_alone(submit(2, cb), false);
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

/* A command buffer that waits for an event and then copies. The wait alone
 * would leave the submission empty. */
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

/* The host sets an event before it submits the wait for it
 * (VUID-vkSetEvent-event-09543), so no submission depends on what the host does
 * later. A wait changes nothing about when the host sees another event of the
 * submission. */
static void
host_answers(VkEvent answer)
{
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
      expect("while the submission runs", final_when_set());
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

/* A set behind the wait writes what the one ahead of it wrote. It does not need
 * the host to run, so the host sees either only once it is final. */
static void
host_answers_between(VkEvent answer)
{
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
      expect(apart ? "once the first completed" : "while the submission runs",
             apart || final_after(set));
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
   expect("while the submission runs", final_after(sets[0]));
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

   /* The host reads what the first set wrote. That does not make the second
    * one, which writes the same, past. */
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
   expect("while the render runs", true);
   completed = rendered;
   expect("once the render completed", true);
   gpu_resets_and_sets(set);
   expect("while the GPU waits for the host", true);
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
      expect("while queue 2 waits for the host", true);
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

/* Queue 2 resets and sets the event, and then queue 1 does the same behind a
 * wait. Which queue was submitted to first says nothing about which of them
 * wrote the status. */
static void
host_answers_first_queue(VkEvent answer)
{
   if (!second_queue)
      return;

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
      expect("while queue 1 waits for the host", true);
      expect("read again", true);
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
}

/* An event waited for with source stages on the device is one the GPU sets. The
 * host has nothing to answer, and sees the event once it is final. */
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

/* Whether to refuse a command buffer with a render and an event. On AGX2 the
 * host takes an event as it is, whatever was submitted. For a kernel that takes
 * one command at a time the driver splits the command buffer, and then it has no
 * way to take it back (queue_submit_looped()). */
static bool
can_refuse(void)
{
   return agx_chip_agx3_path(dev->dev.chip) &&
          dev->dev.params.max_commands_per_submission != 1;
}

/* A submission the kernel refuses never completes: the host does not wait for
 * it, and sees an earlier set of the event once that one completed. */
static void
refused(void)
{
   if (!can_refuse())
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
   uint64_t ahead = submit_with(queue, cb, VK_NULL_HANDLE, 0, semaphore);
   if (between) {
      cb = primary();
      fill(cb);
      ahead = submit_with(queue, cb, semaphore,
                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_NULL_HANDLE);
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
   completed = ahead;
   gpu_sets_event();
   expect("once the work ahead completed", true);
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

/* The GPU does to the event what the test plays: it counts a reset behind the
 * last store that clears the status. Nothing asks for the count on AGX2. */
static void
reset_is_counted(void)
{
   begin_case("reset");
   VkCommandBuffer cb = primary();
   stores = counts = 0;
   reset_event(cb);
   const bool counted = counts == 1 && stores_ahead_of_count == stores;
   const bool ok = stores && !store_value &&
                   (agx_chip_agx3_path(dev->dev.chip) ? counted : !counts);
   printf("%s %-40s %u stores, %u counts\n", ok ? "ok  " : "FAIL", case_name,
          stores, counts);
   failed |= !ok;
   end_and_submit(cb);
   end_case();
}

/* The event is set, and a submission behind the first resets it. Until the GPU
 * gets there the event stays set, also with a later set in flight that writes
 * the same: the same command buffer once more, or a timestamp. */
static void
set_around_reset(void)
{
   static const char *const names[2][2] = {
      {"same buffer around a reset", "same buffer around, reset on queue 2"},
      {"two buffers around a reset", "two buffers around, reset on queue 2"},
   };
   for (unsigned i = 0; i < 16; ++i) {
      const bool two_buffers = i & 1, polled = i & 2, seen = i & 4;
      const bool apart = i & 8;
      if (apart && !second_queue)
         break;

      begin_case(names[two_buffers][apart]);
      VkCommandBuffer cb[2];
      struct gpu_set sets[2];
      sets_for_two_queues(two_buffers, false, cb, sets);
      VkCommandBuffer reset = primary();
      fill(reset);
      reset_event(reset);

      const VkSemaphore semaphore = create_semaphore(false);
      struct hk_queue *const later = apart ? second_queue : queue;
      uint64_t *const later_reached = apart ? &second_completed : &completed;
      const uint64_t first = submit_with(queue, cb[0], VK_NULL_HANDLE, 0,
                                         apart ? semaphore : VK_NULL_HANDLE);
      submit_with(later, reset, apart ? semaphore : VK_NULL_HANDLE,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_NULL_HANDLE);
      const uint64_t last =
         submit_with(later, cb[1], VK_NULL_HANDLE, 0, VK_NULL_HANDLE);

      expect("before the GPU sets it", false);
      gpu_runs(sets[0]);
      if (polled)
         expect("while the first submission runs", final_after(sets[0]));
      completed = first;
      expect("the first completed, no reset yet", true);
      expect("read again", true);
      if (seen) {
         gpu_clears_event();
         expect("the reset has cleared it", false);
         gpu_counts_reset();
         expect("after the reset", false);
      } else {
         gpu_resets_event();
      }
      gpu_runs(sets[1]);
      expect("after the second set", final_after(sets[1]));
      *later_reached = last;
      expect("once all completed", true);
      end_case();
      PROC(DestroySemaphore)(device, semaphore, NULL);
   }
}

/* Another event tells the host that a reset has run. It may set the event then,
 * which stays set whatever the GPU sets behind that. */
static void
set_by_host_behind_reset(void)
{
   const VkEventCreateInfo info = {.sType =
                                      VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
   VkEvent other;
   CHECK(PROC(CreateEvent)(device, &info, NULL, &other) == VK_SUCCESS);
   for (unsigned i = 0; i < 4; ++i) {
      const bool with_stamp = i & 1, was_set = i & 2;
      begin_case(was_set ? "set, reset, another event, host, set"
                         : "reset, another event, host, set");
      VkCommandBuffer cb = primary();
      if (was_set) {
         set_event(cb, dependency(COMPUTE, HOST));
         const struct gpu_set before = last_set();
         end_and_submit(cb);
         gpu_runs(before);
         expect("after the first set", true);
         cb = primary();
      }
      reset_event(cb);
      const VkMemoryBarrier2 b = dependency(COMPUTE, HOST);
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &b,
      };
      PROC(CmdSetEvent2)(cb, other, &dep);
      const struct gpu_set set =
         with_stamp ? copy_and_set(cb) : render_and_set(cb);
      const uint64_t point = end_and_submit(cb);
      gpu_resets_event();
      CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
      expect("after the host set it", true);
      gpu_runs(set);
      expect("after the GPU set it again", true);
      completed = point;
      expect("once it completed", true);
      end_case();
   }
   PROC(DestroyEvent)(device, other, NULL);

   /* The host reads the reset before the GPU has counted it. */
   begin_case("set by the host ahead of the count");
   VkCommandBuffer cb = primary();
   set_event(cb, dependency(COMPUTE, HOST));
   const struct gpu_set set = last_set();
   end_and_submit(cb);
   cb = primary();
   reset_event(cb);
   const struct gpu_set again = render_and_set(cb);
   end_and_submit(cb);
   gpu_runs(set);
   expect("after the first set", true);
   gpu_clears_event();
   expect("the reset has cleared it", false);
   CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
   gpu_counts_reset();
   expect("after the host set it", true);
   gpu_runs(again);
   expect("after the GPU set it again", true);
   end_case();
}

/* The reset of a submission the kernel refused never comes. */
static void
refused_reset(void)
{
   if (!can_refuse())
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

/* The GPU goes on while the driver reads the event. vkResetEvent came with all
 * of it in flight, so only what the driver notes says which set counts. */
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
   check_status("after the first set", read_meanwhile(SETS, second), true);
   expect("after the second set", true);
   completed = point;
   expect("once both completed", true);
   end_case();

   for (unsigned apart = 0; apart < 2; ++apart) {
      begin_case(apart ? "cleared while the host reads it"
                       : "reset while the host reads it");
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
      /* The event may be read as set or as reset here. */
      read_meanwhile(apart ? CLEARS : RESETS, before);
      expect("after the reset", false);
      if (apart) {
         read_meanwhile(COUNTS, before);
         expect("after the count", false);
      }
      gpu_runs(after);
      expect("after the second set", final_after(after));
      completed = point;
      expect("once both completed", true);
      end_case();
   }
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
 * after that submission completed. A command buffer can be submitted again
 * while it is in flight.
 */
#define MAX_STEPS 48

static struct {
   /* The operations submitted so far, and how many of them have run. */
   struct step {
      unsigned q;
      bool set;
      struct gpu_set by;
      uint64_t point;
      /* The point of the last work in the first scope of a set whose writes the
       * CPU does not see before that. */
      uint64_t ahead;
   } steps[MAX_STEPS];
   unsigned nr, ran;
   /* The next one, a reset, has cleared the status but not counted itself. */
   bool counting;

   /* The event: whether it is set, by which operation (-1 for the host), and
    * whether the host has seen that. */
   bool set, seen;
   int by;
   /* The host reset it with operations in flight: whether one of them came
    * before or after is open. */
   bool raced;
} prog;

static bool
step_reached(const struct step *step, uint64_t point)
{
   return point <= (step->q ? second_completed : completed);
}

static bool
step_completed(unsigned s)
{
   return s < prog.ran && step_reached(&prog.steps[s], prog.steps[s].point);
}

/* Why the host must not read the event as set or as reset now. */
static const char *
wrong_to_read(bool set, bool in_flight)
{
   /* The host takes an event of AGX2 as it is. */
   const bool as_is = !agx_chip_agx3_path(dev->dev.chip);
   const struct step *by = prog.by < 0 ? NULL : &prog.steps[prog.by];
   if (set) {
      if (!prog.set)
         return "set, but it is reset";
      if (!as_is && by && !step_reached(by, by->ahead))
         return "set while work ahead of it runs";
   } else if (prog.set) {
      if (as_is)
         return "reset, but it is set";
      if (prog.seen)
         return "reset again without a reset";
      if (!prog.raced && (!by || step_reached(by, by->point)))
         return "reset once the submission completed";
      if (!in_flight)
         return "reset with nothing in flight";
   }
   return NULL;
}

/* The next thing the GPU does, and what that makes of the event. */
static enum gpu_step
next_gpu_step(void)
{
   const struct step *step = &prog.steps[prog.ran];
   return prog.counting ? COUNTS : step->set ? SETS : CLEARS;
}

static void
note_gpu_step(enum gpu_step step)
{
   if (step == CLEARS) {
      prog.set = prog.seen = false;
      prog.counting = true;
      return;
   }
   if (step == SETS && !prog.set) {
      prog.set = true;
      prog.by = prog.ran;
   }
   prog.counting = false;
   prog.ran++;
}

/* A command buffer with up to three operations. */
struct random_buffer {
   VkCommandBuffer cb;
   bool rendered;
   /* A compute command keeps its writes from the CPU. */
   bool unpublished;
   unsigned nr;
   struct {
      bool set;
      struct gpu_set by;
      uint32_t store_seq;
      /* What the first scope of a set holds: anything, a render of the command
       * buffer itself, and such a compute command of it. */
      bool all, render, unpublished;
   } ops[3];
};

static struct random_buffer
random_buffer(void)
{
   usage = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   struct random_buffer buffer = {.cb = primary(), .nr = 1 + rnd(3)};
   usage = 0;
   for (unsigned i = 0; i < buffer.nr; ++i) {
      if (rnd(2)) {
         render(buffer.cb);
         barrier(buffer.cb, dependency(FRAGMENT, HOST));
         buffer.rendered = true;
      }
      if (rnd(3) == 0) {
         fill(buffer.cb);
         if (rnd(2))
            barrier(buffer.cb, dependency(COPY, HOST));
         if (rnd(2))
            hk_cmd_buffer_end_compute(hk_cmd_buffer_from_handle(buffer.cb));
      }
      buffer.ops[i].set = rnd(3) != 0;
      buffer.ops[i].all = rnd(3) != 0;
      buffer.ops[i].render = buffer.rendered;
      if (!buffer.ops[i].set) {
         reset_event(buffer.cb);
         continue;
      }
      if (!buffer.ops[i].all) {
         set_event(buffer.cb, dependency(COMPUTE, HOST));
      } else if (rnd(2)) {
         set_event(buffer.cb, dependency(ALL, HOST));
      } else {
         /* The kernel can make this one, once a render or a copy retires. */
         if (rnd(2)) {
            barrier(buffer.cb, dependency(FRAGMENT, COPY));
            fill(buffer.cb);
            hk_cmd_buffer_end_compute(hk_cmd_buffer_from_handle(buffer.cb));
         }
         set_event(buffer.cb, dependency(ALL, ALL));
      }
      buffer.ops[i].by = last_set();
      buffer.ops[i].store_seq = store_seq;
   }
   CHECK(PROC(EndCommandBuffer)(buffer.cb) == VK_SUCCESS);
   buffer.unpublished = count_unpublished(buffer.cb, UINT32_MAX);
   for (unsigned i = 0; i < buffer.nr; ++i) {
      if (buffer.ops[i].set)
         buffer.ops[i].unpublished =
            count_unpublished(buffer.cb, buffer.ops[i].store_seq);
   }
   return buffer;
}

static bool
random_program(unsigned program)
{
   struct random_buffer buffers[MAX_STEPS];
   unsigned nr_buffers = 0;
   const unsigned nr_queues = second_queue && program % 2 ? 2 : 1;
   uint64_t last_render[2] = {0, 0}, last_unpublished[2] = {0, 0};

   /* The operations that had run when the host saw the event set, -1 if it did
    * not, and those the host knows to have run: it saw a reset since, or
    * another event told it. */
   int ran_when_seen = -1;
   unsigned known = 0;

   bool ok = true;
   seed = program * 2654435761u + 11;
   memset(&prog, 0, sizeof(prog));
   prog.by = -1;
   begin_case("random program");
   for (unsigned i = 0; i < 40; ++i) {
      bool in_flight = false, reset_in_flight = false;
      for (unsigned s = 0; s < prog.nr; ++s) {
         in_flight |= !step_completed(s);
         reset_in_flight |=
            !step_completed(s) && !prog.steps[s].set && s >= known;
      }
      prog.raced &= in_flight;

      const struct step *next = &prog.steps[prog.ran];
      const bool can_run =
         prog.ran < prog.nr &&
         (!prog.ran || next->q == next[-1].q || step_completed(prog.ran - 1));

      const unsigned action = rnd(17);
      if (action < 3 && prog.nr + 3 <= MAX_STEPS) {
         const unsigned q = rnd(nr_queues);
         const bool again = nr_buffers && rnd(2);
         const unsigned b = again ? rnd(nr_buffers) : nr_buffers++;
         if (!again)
            buffers[b] = random_buffer();
         const struct random_buffer *buffer = &buffers[b];
         const uint64_t point =
            submit_with(q ? second_queue : queue, buffer->cb, VK_NULL_HANDLE, 0,
                        VK_NULL_HANDLE);
         for (unsigned o = 0; o < buffer->nr; ++o) {
            struct step step = {
               .q = q,
               .set = buffer->ops[o].set,
               .by = buffer->ops[o].by,
               .point = point,
            };
            if (buffer->ops[o].all && step.by.how != RENDER_RETIRES)
               step.ahead = buffer->ops[o].render ? point : last_render[q];
            /* A command that the kernel retires has the earlier ones retired
             * as well. */
            if (buffer->ops[o].all && step.by.how == STORE) {
               step.ahead = MAX2(step.ahead, buffer->ops[o].unpublished
                                                ? point
                                                : last_unpublished[q]);
            }
            prog.steps[prog.nr++] = step;
         }
         if (buffer->rendered)
            last_render[q] = point;
         if (buffer->unpublished)
            last_unpublished[q] = point;
      } else if (action < 9 && can_run) {
         const enum gpu_step step = next_gpu_step();
         if (step == SETS)
            gpu_runs(next->by);
         else if (step == CLEARS)
            gpu_clears_event();
         else
            gpu_counts_reset();
         note_gpu_step(step);
      } else if (action == 9 || action == 10) {
         /* The first submission still running that has nothing left to run. */
         for (unsigned s = 0; s < prog.ran; ++s) {
            const struct step *step = &prog.steps[s];
            if (step_completed(s))
               continue;
            if (prog.ran == prog.nr || next->point != step->point ||
                next->q != step->q)
               *(step->q ? &second_completed : &completed) = step->point;
            break;
         }
      } else if (action == 11 && !reset_in_flight) {
         CHECK(PROC(SetEvent)(device, event) == VK_SUCCESS);
         prog.set = prog.seen = true;
         prog.by = -1;
         ran_when_seen = prog.ran + prog.counting;
      } else if (action == 12) {
         CHECK(PROC(ResetEvent)(device, event) == VK_SUCCESS);
         prog.set = prog.seen = false;
         prog.raced |= in_flight;
         ran_when_seen = -1;
      } else if (action == 13) {
         /* Another event that the GPU sets next. */
         known = MAX2(known, prog.ran);
      } else if (action > 13) {
         /* The GPU can go on meanwhile: then either is right. */
         const char *wrong[2];
         for (unsigned set = 0; set < 2; ++set)
            wrong[set] = wrong_to_read(set, in_flight);
         const unsigned begun = prog.ran + prog.counting;
         bool was_reset = !prog.set;
         VkResult status;
         if (can_run && rnd(2)) {
            const enum gpu_step step = next_gpu_step();
            status = read_meanwhile(step, next->by);
            note_gpu_step(step);
            was_reset |= !prog.set;
            for (unsigned set = 0; set < 2; ++set) {
               if (wrong[set])
                  wrong[set] = wrong_to_read(set, in_flight);
            }
         } else {
            status = PROC(GetEventStatus)(device, event);
         }
         CHECK(status == VK_EVENT_SET || status == VK_EVENT_RESET);
         const bool set = status == VK_EVENT_SET;
         if (wrong[set]) {
            printf("FAIL random program %u, step %u: %s\n", program, i,
                   wrong[set]);
            ok = false;
            break;
         }
         if (set) {
            prog.seen = prog.set;
            ran_when_seen = begun;
         } else if (was_reset) {
            /* What else but the first reset since. */
            if (ran_when_seen >= 0) {
               unsigned reset = ran_when_seen;
               while (prog.steps[reset].set)
                  reset++;
               assert(reset < prog.ran + prog.counting);
               known = MAX2(known, reset + 1);
            }
            ran_when_seen = -1;
         }
      }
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
   copy_before_render();
   copy_in_earlier_command_buffer();
   copy_out_of_scope();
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
   reset_is_counted();
   set_around_reset();
   set_by_host_behind_reset();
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
   create_status_pages();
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
