/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Geometry heap slots shared by several graphics queues. The device has one
 * ring of slots, so submissions on two queues can use the same one. Each must
 * wait on the GPU for the last user of its slots on another queue, and only
 * for that. The real submit callback runs against a fake kernel that applies
 * the kernel's rules for input syncs.
 */
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include "aurora/lib/agx_bo.h"
#include "drm-uapi/asahi_drm.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "util/bitscan.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_drm_syncobj.h"
#include "vk_queue.h"
#include "vk_sync.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

#define NUM_QUEUES 4
#define FIRST_POINT 10
#define EXTERNAL_SYNCOBJ 900

#define EXACT       DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS
#define PER_COMMAND DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS
#define IQ          DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES
#define VISIBLE     DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION
#define REFUSAL     DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED

int __wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle);
int __wrap_drmSyncobjDestroy(int fd, uint32_t handle);
int __wrap_drmSyncobjTimelineSignal(int fd, const uint32_t *handles,
                                    uint64_t *points, uint32_t handle_count);
int __wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                                  unsigned num_handles, int64_t timeout_nsec,
                                  unsigned flags, uint32_t *first_signaled);
int __wrap_drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                              uint32_t src_handle, uint64_t src_point,
                              uint32_t flags);
int __wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                           uint32_t handle_count);
int __wrap_drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                            uint32_t handle_count, uint32_t flags);
int __wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                          int64_t timeout_nsec, unsigned flags,
                          uint32_t *first_signaled);

/* The fake kernel: per queue, the points submitted and completed, and per
 * slot, the submission that used it last. */
static struct {
   pthread_mutex_t lock;
   uint32_t next_syncobj;
   uint32_t handle[NUM_QUEUES];
   uint64_t submitted[NUM_QUEUES];
   uint64_t completed[NUM_QUEUES];
   struct {
      int queue;
      uint64_t point;
   } user[HK_HEAP_SLOTS];
   int err;
   unsigned submits;
   unsigned cross_queue_waits;
} kernel = {.lock = PTHREAD_MUTEX_INITIALIZER};

/* What the calling thread is submitting, and what the kernel saw of it. */
static _Thread_local uint8_t submit_slots;
static _Thread_local struct {
   unsigned ioctls;
   unsigned queue_waits;
   uint64_t wait_point[NUM_QUEUES];
   unsigned commands;
   uint16_t vdm_barrier[8];
} last;

static int
queue_of_syncobj(uint32_t handle)
{
   for (unsigned q = 0; q < NUM_QUEUES; ++q) {
      if (kernel.handle[q] && kernel.handle[q] == handle)
         return q;
   }
   return -1;
}

int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   *handle = p_atomic_inc_return(&kernel.next_syncobj);
   return 0;
}

int
__wrap_drmSyncobjDestroy(int fd, uint32_t handle)
{
   return 0;
}

int
__wrap_drmSyncobjTimelineSignal(int fd, const uint32_t *handles,
                                uint64_t *points, uint32_t handle_count)
{
   return 0;
}

int
__wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   return -ETIME;
}

int
__wrap_drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                          uint32_t src_handle, uint64_t src_point,
                          uint32_t flags)
{
   return 0;
}

int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t handle_count)
{
   for (uint32_t i = 0; i < handle_count; ++i) {
      const int q = queue_of_syncobj(handles[i]);
      points[i] = q >= 0 ? p_atomic_read(&kernel.completed[q]) : 0;
   }
   return 0;
}

int
__wrap_drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                        uint32_t handle_count, uint32_t flags)
{
   return __wrap_drmSyncobjQuery(fd, handles, points, handle_count);
}

int
__wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                      int64_t timeout_nsec, unsigned flags,
                      uint32_t *first_signaled)
{
   return -ETIME;
}

static int
fake_ioctl(struct agx_device *dev, unsigned request, void *arg)
{
   CHECK(_IOC_NR(request) == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_DESTROY);
   return 0;
}

static int
fake_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
            struct agx_submit_virt *virt)
{
   const struct drm_asahi_sync *syncs =
      (const void *)(uintptr_t)submit->syncs;
   const unsigned self = submit->queue_id - 1;
   CHECK(self < NUM_QUEUES);

   /* Let another thread in between the driver's choice of waits and this
    * submission. */
   sched_yield();

   pthread_mutex_lock(&kernel.lock);
   if (kernel.err) {
      errno = kernel.err;
      pthread_mutex_unlock(&kernel.lock);
      return -1;
   }

   memset(&last.wait_point, 0, sizeof(last.wait_point));
   last.queue_waits = 0;
   for (unsigned i = 0; i < submit->in_sync_count; ++i) {
      const int q = queue_of_syncobj(syncs[i].handle);
      if (q < 0)
         continue;
      /* The kernel refuses a point nothing submitted yet, and two points of
       * one timeline. */
      CHECK(syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
      CHECK(syncs[i].timeline_value <= kernel.submitted[q]);
      CHECK(last.wait_point[q] == 0);
      last.wait_point[q] = syncs[i].timeline_value;
      last.queue_waits++;
      kernel.cross_queue_waits++;
   }

   /* No slot may still be in use by another queue. */
   u_foreach_bit(s, submit_slots) {
      const int q = kernel.user[s].queue;
      if (q < 0 || q == self ||
          kernel.completed[q] >= kernel.user[s].point)
         continue;
      if (last.wait_point[q] < kernel.user[s].point) {
         fprintf(stderr,
                 "queue %u uses heap slot %u while queue %d still does\n",
                 self, s, q);
         abort();
      }
   }

   uint64_t point = 0;
   for (unsigned i = 0; i < submit->out_sync_count; ++i) {
      const struct drm_asahi_sync *out = &syncs[submit->in_sync_count + i];
      if (queue_of_syncobj(out->handle) == (int)self)
         point = out->timeline_value;
   }
   if (point) {
      CHECK(point > kernel.submitted[self]);
      kernel.submitted[self] = point;
      u_foreach_bit(s, submit_slots) {
         kernel.user[s].queue = self;
         kernel.user[s].point = point;
      }
   }

   last.commands = 0;
   const uint8_t *cmdbuf = (const void *)(uintptr_t)submit->cmdbuf;
   for (uint32_t at = 0; at < submit->cmdbuf_size;) {
      const struct drm_asahi_cmd_header *h = (const void *)(cmdbuf + at);
      if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         CHECK(last.commands < ARRAY_SIZE(last.vdm_barrier));
         last.vdm_barrier[last.commands++] = h->vdm_barrier;
      }
      at += sizeof(*h) + h->size;
   }
   last.ioctls++;
   kernel.submits++;
   pthread_mutex_unlock(&kernel.lock);
   return 0;
}

struct fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo bo;
   struct agx_va va;
   struct vk_command_pool pool;
   struct hk_queue *queue[NUM_QUEUES];
   unsigned num_queues;
};

struct cmd {
   struct hk_cmd_buffer cmd;
   struct hk_cs cs[3];
   uint8_t slots;
};

static void
fixture_init(struct fixture *f, enum agx_chip chip, uint64_t features,
             unsigned num_queues)
{
   memset(f, 0, sizeof(*f));
   kernel.next_syncobj = 0;
   kernel.err = 0;
   kernel.submits = 0;
   kernel.cross_queue_waits = 0;
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      kernel.user[s].queue = -1;
   memset(kernel.handle, 0, sizeof(kernel.handle));

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.queue_family_count = 1;
   f->pdev.queue_families[0] = (struct hk_queue_family){
      .queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                     VK_QUEUE_TRANSFER_BIT,
      .queue_count = HK_ADVERTISED_QUEUES,
   };
   f->pdev.queue_limits.max_queues = 58;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   list_inithead(&f->dev.vk.queues);
   f->dev.dev.chip = chip;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = UINT64_C(0x10000000);
   f->va = (struct agx_va){.addr = UINT64_C(0x40000000), .size_B = 4096};
   f->bo = (struct agx_bo){
      .dev = &f->dev.dev,
      .va = &f->va,
      .size = 4096,
      .refcnt = 1,
   };
   f->dev.occlusion_queries.bo = &f->bo;
   f->dev.gen1_rq_ift = &f->bo;
   f->dev.dev.params.features = features | IQ;
   f->dev.dev.params.max_commands_per_submission = 64;
   f->dev.dev.params.max_attachments = 16;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.dev.params.num_cores_per_cluster = 10;
   f->dev.dev.ops.simple_ioctl = fake_ioctl;
   f->dev.dev.ops.submit = fake_submit;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.gpu_waits.lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

   const float priorities[NUM_QUEUES] = {0.5f, 0.5f, 0.5f, 0.5f};
   const VkDeviceQueueCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = num_queues,
      .pQueuePriorities = priorities,
   };
   f->num_queues = num_queues;
   for (unsigned q = 0; q < num_queues; ++q) {
      CHECK(hk_queue_init(&f->dev, &info, q) == VK_SUCCESS);
      f->queue[q] = container_of(
         list_last_entry(&f->dev.vk.queues, struct vk_queue, link),
         struct hk_queue, vk);
      CHECK(!vk_queue_is_emulated(&f->queue[q]->vk));
      /* Start with an admitted kernel queue whose work has completed. */
      f->queue[q]->drm.id = q + 1;
      f->queue[q]->drm.timeline_value = FIRST_POINT;
      f->queue[q]->drm.signalled_value = FIRST_POINT;
      kernel.handle[q] = f->queue[q]->drm.syncobj;
      kernel.submitted[q] = FIRST_POINT;
      kernel.completed[q] = FIRST_POINT;
   }
   f->dev.heap_slot_reuse_enabled = hk_device_has_single_heap_queue(&f->dev);
   CHECK(f->dev.heap_slot_reuse_enabled == (num_queues == 1));
}

static void
fixture_finish(struct fixture *f)
{
   CHECK(!vk_device_is_lost_no_report(&f->dev.vk));
   for (unsigned q = 0; q < f->num_queues; ++q)
      hk_queue_finish(&f->dev, f->queue[q]);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.cmd_pending_lock);
   simple_mtx_destroy(&f->dev.gpu_waits.lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->inst.vk.base);
}

/* A recording with one render per slot in slots, or one render that does not
 * use the heap if there is none. */
static void
cmd_init(struct fixture *f, struct cmd *c, uint8_t slots,
         VkCommandBufferUsageFlags usage)
{
   memset(c, 0, sizeof(*c));
   vk_object_base_init(&f->dev.vk, &c->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   c->cmd.vk.pool = &f->pool;
   c->cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   c->cmd.usage_flags = usage;
   list_inithead(&c->cmd.control_streams);
   list_inithead(&c->cmd.vdm_allocations);
   list_inithead(&c->cmd.alias_link);
   list_inithead(&c->cmd.uploader.main.bos);
   c->slots = slots;

   unsigned left = slots;
   unsigned n = 0;
   do {
      CHECK(n < ARRAY_SIZE(c->cs));
      struct hk_cs *cs = &c->cs[n];
      cs->cmd = &c->cmd;
      cs->type = HK_CS_VDM;
      cs->addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x10000) * ++n;
      cs->stats.cmds = 1;
      cs->sync.kind = HK_SYNC_GFX;
      cs->sync.seq = n;
      if (left)
         cs->sync.heap_slot = u_bit_scan(&left) + 1;
      list_addtail(&cs->node, &c->cmd.control_streams);
   } while (left);
}

static VkResult
submit_waiting(struct fixture *f, unsigned q, struct cmd *const *cmds,
               unsigned count, struct vk_sync_wait *wait)
{
   struct vk_command_buffer *list[4];
   CHECK(count <= ARRAY_SIZE(list));
   submit_slots = 0;
   for (unsigned i = 0; i < count; ++i) {
      list[i] = &cmds[i]->cmd.vk;
      submit_slots |= cmds[i]->slots;
   }
   struct vk_queue_submit submit = {
      .command_buffer_count = count,
      .command_buffers = list,
      .wait_count = wait ? 1 : 0,
      .waits = wait,
   };
   memset(&last, 0, sizeof(last));
   return f->queue[q]->vk.driver_submit(&f->queue[q]->vk, &submit);
}

static void
submit(struct fixture *f, unsigned q, struct cmd *c)
{
   CHECK(submit_waiting(f, q, &c, 1, NULL) == VK_SUCCESS);
   CHECK(last.ioctls == 1);
}

static void
complete(unsigned q)
{
   p_atomic_set(&kernel.completed[q], kernel.submitted[q]);
}

static struct fixture f;

/* One simultaneous-use command buffer pending on two queues. */
static void
test_simultaneous_use(enum agx_chip chip, uint64_t features, bool summary)
{
   static struct cmd c;
   fixture_init(&f, chip, features, 2);
   cmd_init(&f, &c, BITFIELD_BIT(2),
            VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
   if (summary)
      hk_cmd_buffer_finalize_submit_flags(&c.cmd);

   submit(&f, 0, &c);
   CHECK(last.queue_waits == 0);
   submit(&f, 1, &c);
   CHECK(last.queue_waits == 1 && last.wait_point[0] == FIRST_POINT + 1);
   submit(&f, 0, &c);
   CHECK(last.queue_waits == 1 && last.wait_point[1] == FIRST_POINT + 1);

   /* The queue orders its own uses of the slot. */
   submit(&f, 0, &c);
   CHECK(last.queue_waits == 0);

   /* Only the last user is waited for. */
   submit(&f, 1, &c);
   CHECK(last.queue_waits == 1 && last.wait_point[0] == FIRST_POINT + 3);

   vk_object_base_finish(&c.cmd.vk.base);
   fixture_finish(&f);
}

/* Different recordings, in the order the ring hands out slots. */
static void
test_ring_wraps(void)
{
   static struct cmd c[HK_HEAP_SLOTS + 1];
   fixture_init(&f, AGX_CHIP_G16G, EXACT | PER_COMMAND, 2);
   for (unsigned i = 0; i < ARRAY_SIZE(c); ++i)
      cmd_init(&f, &c[i], BITFIELD_BIT(i % HK_HEAP_SLOTS), 0);

   for (unsigned i = 0; i < HK_HEAP_SLOTS; ++i) {
      submit(&f, i & 1, &c[i]);
      CHECK(last.queue_waits == 0);
   }
   submit(&f, 1, &c[HK_HEAP_SLOTS]);
   CHECK(last.queue_waits == 1 && last.wait_point[0] == FIRST_POINT + 1);

   for (unsigned i = 0; i < ARRAY_SIZE(c); ++i)
      vk_object_base_finish(&c[i].cmd.vk.base);
   fixture_finish(&f);
}

/* No wait for one queue, a completed user, another slot, or work off the
 * heap. */
static void
test_no_needless_waits(void)
{
   static struct cmd a, b, plain;

   fixture_init(&f, AGX_CHIP_G17S, EXACT | PER_COMMAND, 1);
   cmd_init(&f, &a, BITFIELD_BIT(0), 0);
   for (unsigned i = 0; i < 3; ++i)
      submit(&f, 0, &a);
   CHECK(kernel.submits == 3 && kernel.cross_queue_waits == 0);
   vk_object_base_finish(&a.cmd.vk.base);
   fixture_finish(&f);

   fixture_init(&f, AGX_CHIP_G17S, EXACT | PER_COMMAND, 2);
   cmd_init(&f, &a, BITFIELD_BIT(0), 0);
   cmd_init(&f, &b, BITFIELD_BIT(1), 0);
   cmd_init(&f, &plain, 0, 0);
   submit(&f, 0, &a);
   submit(&f, 1, &b);
   submit(&f, 1, &plain);
   complete(0);
   submit(&f, 1, &a);
   CHECK(kernel.submits == 4 && kernel.cross_queue_waits == 0);

   vk_object_base_finish(&a.cmd.vk.base);
   vk_object_base_finish(&b.cmd.vk.base);
   vk_object_base_finish(&plain.cmd.vk.base);
   fixture_finish(&f);
}

/* A batch waits once per queue, for the latest use of any of its slots. */
static void
test_batch(void)
{
   static struct cmd c[4];
   fixture_init(&f, AGX_CHIP_G17S, EXACT | PER_COMMAND, 3);
   cmd_init(&f, &c[0], BITFIELD_BIT(1), 0);
   cmd_init(&f, &c[1], BITFIELD_BIT(3) | BITFIELD_BIT(7), 0);
   cmd_init(&f, &c[2], BITFIELD_BIT(5), 0);
   cmd_init(&f, &c[3], BITFIELD_BIT(6), 0);

   submit(&f, 0, &c[1]);
   submit(&f, 0, &c[0]);
   submit(&f, 0, &c[3]);
   submit(&f, 1, &c[2]);

   struct cmd *const batch[] = {&c[0], &c[1], &c[2]};
   CHECK(submit_waiting(&f, 2, batch, 3, NULL) == VK_SUCCESS);
   CHECK(last.queue_waits == 2);
   CHECK(last.wait_point[0] == FIRST_POINT + 2);
   CHECK(last.wait_point[1] == FIRST_POINT + 1);

   /* The batch is now the last user of each of its slots, and of no other. */
   submit(&f, 1, &c[1]);
   CHECK(last.queue_waits == 1 && last.wait_point[2] == FIRST_POINT + 1);
   submit(&f, 1, &c[3]);
   CHECK(last.queue_waits == 1 && last.wait_point[0] == FIRST_POINT + 3);

   for (unsigned i = 0; i < ARRAY_SIZE(c); ++i)
      vk_object_base_finish(&c[i].cmd.vk.base);
   fixture_finish(&f);
}

/* Without per-command input syncs only the first command waits, so the others
 * must follow it. */
static void
test_first_command_chain(void)
{
   static struct cmd a, b;
   fixture_init(&f, AGX_CHIP_G16G, EXACT, 2);
   cmd_init(&f, &a, BITFIELD_BIT(4), 0);
   cmd_init(&f, &b, 0, 0);

   struct cmd *const batch[] = {&b, &a};
   CHECK(submit_waiting(&f, 0, batch, 2, NULL) == VK_SUCCESS);
   CHECK(last.queue_waits == 0 && last.commands == 2);
   CHECK(last.vdm_barrier[1] == DRM_ASAHI_BARRIER_NONE);
   CHECK(submit_waiting(&f, 1, batch, 2, NULL) == VK_SUCCESS);
   CHECK(last.queue_waits == 1 && last.commands == 2);
   CHECK(last.vdm_barrier[1] == 1);

   vk_object_base_finish(&a.cmd.vk.base);
   vk_object_base_finish(&b.cmd.vk.base);
   fixture_finish(&f);
}

/* A submission the kernel refuses never used its slots and leaves them
 * unlocked. */
static void
test_refused_submission(void)
{
   static struct cmd a;
   fixture_init(&f, AGX_CHIP_G17S, EXACT | PER_COMMAND | REFUSAL, 2);
   cmd_init(&f, &a, BITFIELD_BIT(0), 0);

   kernel.err = ENOMEM;
   struct cmd *const one[] = {&a};
   CHECK(submit_waiting(&f, 0, one, 1, NULL) == VK_ERROR_OUT_OF_HOST_MEMORY);
   kernel.err = 0;
   submit(&f, 1, &a);
   CHECK(last.queue_waits == 0);
   submit(&f, 0, &a);
   CHECK(last.queue_waits == 1 && last.wait_point[1] == FIRST_POINT + 1);

   vk_object_base_finish(&a.cmd.vk.base);
   fixture_finish(&f);
}

/* The packed-atomics guard waits on the same timelines, which a submission
 * may name only once. */
static void
test_packed_atomics_share_wait(void)
{
   static struct cmd a;
   fixture_init(&f, AGX_CHIP_G17S, EXACT | PER_COMMAND, 2);
   u_rwlock_init(&f.dev.pack_atomics_lock);
   f.dev.pack_atomics_lock_init = true;
   cmd_init(&f, &a, BITFIELD_BIT(0), 0);

   submit(&f, 0, &a);
   submit(&f, 0, &a);
   f.queue[0]->drm.packed_atomic_point = FIRST_POINT + 1;
   f.dev.packed_atomics_live = 1;
   submit(&f, 1, &a);
   CHECK(last.queue_waits == 1 && last.wait_point[0] == FIRST_POINT + 2);

   vk_object_base_finish(&a.cmd.vk.base);
   u_rwlock_destroy(&f.dev.pack_atomics_lock);
   fixture_finish(&f);
}

/* Work behind another queue's external wait is not device-internal. */
static void
test_external_wait_carries_over(void)
{
   static const struct vk_sync_type type = {
      .size = sizeof(struct vk_drm_syncobj),
      .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT |
                  VK_SYNC_FEATURE_CPU_WAIT,
      .finish = vk_drm_syncobj_finish,
   };
   static struct cmd a, b;
   struct vk_drm_syncobj external = {
      .base.type = &type,
      .syncobj = EXTERNAL_SYNCOBJ,
   };
   struct vk_sync_wait wait = {
      .sync = &external.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   fixture_init(&f, AGX_CHIP_G17S, EXACT | PER_COMMAND, 3);
   cmd_init(&f, &a, BITFIELD_BIT(0), 0);
   cmd_init(&f, &b, BITFIELD_BIT(1), 0);

   struct cmd *const one[] = {&a};
   CHECK(submit_waiting(&f, 0, one, 1, &wait) == VK_SUCCESS);
   CHECK(f.queue[0]->drm.external_wait_point == FIRST_POINT + 1);
   submit(&f, 1, &a);
   CHECK(last.queue_waits == 1);
   CHECK(f.queue[1]->drm.external_wait_point == FIRST_POINT + 1);

   /* Also through a slot the queue used behind that work. */
   submit(&f, 1, &b);
   submit(&f, 2, &b);
   CHECK(last.queue_waits == 1);
   CHECK(f.queue[2]->drm.external_wait_point == FIRST_POINT + 1);

   /* Not once that work has completed. */
   for (unsigned q = 0; q < 3; ++q)
      complete(q);
   submit(&f, 0, &b);
   submit(&f, 1, &b);
   CHECK(last.queue_waits == 1);
   CHECK(f.queue[1]->drm.external_wait_point <= kernel.completed[1]);

   vk_object_base_finish(&a.cmd.vk.base);
   vk_object_base_finish(&b.cmd.vk.base);
   fixture_finish(&f);
}

#define THREAD_SUBMITS 2000

static struct cmd shared_cmd;

static void *
submit_thread(void *arg)
{
   const unsigned q = (uintptr_t)arg;
   struct cmd *own = calloc(3, sizeof(*own));
   CHECK(own);
   cmd_init(&f, &own[0], BITFIELD_BIT(0), 0);
   cmd_init(&f, &own[1], BITFIELD_BIT(1) | BITFIELD_BIT(6), 0);
   cmd_init(&f, &own[2], BITFIELD_BIT(6) | BITFIELD_BIT(0), 0);

   for (unsigned i = 0; i < THREAD_SUBMITS; ++i) {
      if (i % 4 == 3)
         submit(&f, q, &shared_cmd);
      else
         submit(&f, q, &own[(i + q) % 3]);
      if (i % 16 == 15) {
         pthread_mutex_lock(&kernel.lock);
         complete(q);
         pthread_mutex_unlock(&kernel.lock);
      }
   }

   for (unsigned i = 0; i < 3; ++i)
      vk_object_base_finish(&own[i].cmd.vk.base);
   free(own);
   return NULL;
}

/* Threads submitting to their own queues at once. */
static void
test_concurrent_submits(void)
{
   fixture_init(&f, AGX_CHIP_G17S, EXACT | PER_COMMAND, NUM_QUEUES);
   cmd_init(&f, &shared_cmd, BITFIELD_BIT(1),
            VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);

   pthread_t threads[NUM_QUEUES];
   for (unsigned q = 0; q < NUM_QUEUES; ++q)
      CHECK(!pthread_create(&threads[q], NULL, submit_thread,
                            (void *)(uintptr_t)q));
   for (unsigned q = 0; q < NUM_QUEUES; ++q)
      CHECK(!pthread_join(threads[q], NULL));
   CHECK(kernel.submits == NUM_QUEUES * THREAD_SUBMITS);
   CHECK(kernel.cross_queue_waits > 0);

   vk_object_base_finish(&shared_cmd.cmd.vk.base);
   fixture_finish(&f);
}

int
main(int argc, char **argv)
{
   const struct {
      const char *name;
      enum agx_chip chip;
      uint64_t features;
   } devices[] = {
      {"m3", AGX_CHIP_G15G, EXACT | PER_COMMAND},
      {"m4", AGX_CHIP_G16G, EXACT | PER_COMMAND},
      {"m4-legacy", AGX_CHIP_G16G, EXACT},
      {"m5", AGX_CHIP_G17S, EXACT | PER_COMMAND | VISIBLE},
   };
   const struct {
      const char *name;
      void (*run)(void);
   } cases[] = {
      {"ring", test_ring_wraps},
      {"needless", test_no_needless_waits},
      {"batch", test_batch},
      {"chain", test_first_command_chain},
      {"refused", test_refused_submission},
      {"atomics", test_packed_atomics_share_wait},
      {"external", test_external_wait_carries_over},
      {"threads", test_concurrent_submits},
   };
   const char *only = argc > 1 ? argv[1] : NULL;
   unsigned ran = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(devices); ++i) {
      if (only && strcmp(only, devices[i].name))
         continue;
      test_simultaneous_use(devices[i].chip, devices[i].features, false);
      test_simultaneous_use(devices[i].chip, devices[i].features, true);
      printf("simultaneous use on two queues (%s): PASS\n", devices[i].name);
      ran++;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      if (only && strcmp(only, cases[i].name))
         continue;
      cases[i].run();
      printf("%s: PASS\n", cases[i].name);
      ran++;
   }
   CHECK(ran > 0);
   return 0;
}
