/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify which semaphore waits make a submission compile and patch in every
 * lazy shader twin (hk_submit_forces_full_lazy_twins() and hk_queue_submit()):
 *
 *  1. A wait the kernel already has a fence for does not, on timeline and
 *     binary syncobjs, private or shared, and neither do later submissions
 *     while it is unsignalled.
 *  2. A wait the kernel has no fence for does, also next to one it has a fence
 *     for, and so does every wait that cannot be probed.
 *  3. A materialized wait that is unsignalled still counts as external for
 *     signal purity, host query resets and draw-input proofs.
 *  4. A submission on another queue that finds a fence of a submission with a
 *     host dependency before that submission returns sees the dependency.
 *
 * The syncobj mocks follow drm_syncobj.c: a wait for a missing fence is
 * -EINVAL without WAIT_FOR_SUBMIT or WAIT_AVAILABLE, and only the timeline
 * ioctl takes WAIT_AVAILABLE. Failed checks are counted, not fatal, so that a
 * run shows all of them.
 */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include "aurora/lib/agx_bo.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/drm.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_draw_coverage.h"
#include "hk_entrypoints.h"
#include "hk_gpu_waits.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_drm_syncobj.h"
#include "vk_queue.h"
#include "vk_sync.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static unsigned failures;

#define EXPECT(x)                                                              \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #x);          \
         failures++;                                                           \
      }                                                                        \
   } while (0)

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned alignment,
                                    enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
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
VkResult __wrap_hk_submit_patch_lazy_twin_sites(
   struct hk_device *dev, struct vk_command_buffer *const *cmds, unsigned count,
   bool force_full);

static struct {
   struct agx_bo bo;
   struct agx_va va;
} fake_bos[16];
static unsigned num_fake_bos;

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   (void)alignment;
   (void)label;
   CHECK(num_fake_bos < ARRAY_SIZE(fake_bos));
   unsigned i = num_fake_bos++;
   size = ALIGN_POT(MAX2(size, 4096), 4096);
   void *map = NULL;
   CHECK(posix_memalign(&map, 4096, size) == 0);
   memset(map, 0, size);
   fake_bos[i].va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)(i + 1) * UINT64_C(0x100000),
      .size_B = size,
   };
   fake_bos[i].bo = (struct agx_bo){
      .dev = dev,
      .va = &fake_bos[i].va,
      .size = size,
      ._map = map,
      .flags = flags,
      .refcnt = 1,
   };
   return &fake_bos[i].bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;
   CHECK(bo->dev == dev && bo->refcnt > 0);
   if (--bo->refcnt == 0) {
      free(bo->_map);
      bo->_map = NULL;
   }
}

/* A syncobj holds the fences up to point available of a timeline, or one
 * binary fence. */
struct mock_syncobj {
   uint64_t available;
   uint64_t signalled;
   bool has_fence;
   bool fence_signalled;
};

static struct mock_syncobj syncobjs[256];
static uint32_t next_syncobj;

/* Zero-timeout WAIT_AVAILABLE calls, the last one's point, and an error for
 * them to return. Also count query/wait/transfer calls to verify single-pass
 * wait classification and cover-consumer gating. */
static unsigned probe_calls;
static uint64_t probe_point;
static int probe_error;
static unsigned query_calls;
static unsigned wait_calls;
static unsigned transfer_calls;

static struct mock_syncobj *
get_syncobj(uint32_t handle)
{
   CHECK(handle > 0 && handle < next_syncobj);
   return &syncobjs[handle];
}

static bool
point_available(const struct mock_syncobj *s, uint64_t point)
{
   return point ? s->available >= point : (s->has_fence || s->available > 0);
}

static bool
point_signalled(const struct mock_syncobj *s, uint64_t point)
{
   return point ? s->signalled >= point : s->fence_signalled;
}

static uint32_t
new_syncobj(void)
{
   CHECK(next_syncobj < ARRAY_SIZE(syncobjs));
   return next_syncobj++;
}

static void
publish_point(uint32_t handle, uint64_t point)
{
   struct mock_syncobj *s = get_syncobj(handle);
   s->available = MAX2(s->available, point);
}

static void
signal_point(uint32_t handle, uint64_t point)
{
   publish_point(handle, point);
   struct mock_syncobj *s = get_syncobj(handle);
   s->signalled = MAX2(s->signalled, point);
}

int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   (void)fd;
   *handle = new_syncobj();
   if (flags & DRM_SYNCOBJ_CREATE_SIGNALED) {
      syncobjs[*handle].has_fence = true;
      syncobjs[*handle].fence_signalled = true;
   }
   return 0;
}

int
__wrap_drmSyncobjDestroy(int fd, uint32_t handle)
{
   (void)fd;
   (void)handle;
   return 0;
}

int
__wrap_drmSyncobjTimelineSignal(int fd, const uint32_t *handles,
                                uint64_t *points, uint32_t handle_count)
{
   (void)fd;
   for (uint32_t i = 0; i < handle_count; i++)
      signal_point(handles[i], points[i]);
   return 0;
}

/* libdrm returns -errno and leaves errno set. */
static int
fail(int err)
{
   errno = err;
   return -err;
}

static int
mock_wait(uint32_t *handles, const uint64_t *points, unsigned count,
          unsigned flags)
{
   const bool available = flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
   bool all = true;
   for (unsigned i = 0; i < count; i++) {
      const struct mock_syncobj *s = get_syncobj(handles[i]);
      const uint64_t point = points ? points[i] : 0;
      if (!point_available(s, point) &&
          !(flags & (DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT |
                     DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE)))
         return fail(EINVAL);
      all &= available ? point_available(s, point) : point_signalled(s, point);
   }
   return all ? 0 : fail(ETIME);
}

int
__wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   (void)fd;
   (void)first_signaled;
   if (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) {
      /* The submission must never sleep here. */
      EXPECT(timeout_nsec == 0);
      probe_calls++;
      probe_point = points[0];
      if (probe_error)
         return probe_error;
   }
   return mock_wait(handles, points, num_handles, flags);
}

int
__wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                      int64_t timeout_nsec, unsigned flags,
                      uint32_t *first_signaled)
{
   (void)fd;
   (void)timeout_nsec;
   (void)first_signaled;
   wait_calls++;
   if (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE)
      return fail(EINVAL);
   return mock_wait(handles, NULL, num_handles, flags);
}

int
__wrap_drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                          uint32_t src_handle, uint64_t src_point,
                          uint32_t flags)
{
   (void)fd;
   (void)flags;
   transfer_calls++;
   const struct mock_syncobj src = *get_syncobj(src_handle);
   if (!point_available(&src, src_point))
      return fail(EINVAL);
   publish_point(dst_handle, dst_point);
   if (point_signalled(&src, src_point))
      signal_point(dst_handle, dst_point);
   return 0;
}

int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t handle_count)
{
   (void)fd;
   query_calls++;
   for (uint32_t i = 0; i < handle_count; i++)
      points[i] = get_syncobj(handles[i])->signalled;
   return 0;
}

int
__wrap_drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                        uint32_t handle_count, uint32_t flags)
{
   (void)flags;
   return __wrap_drmSyncobjQuery(fd, handles, points, handle_count);
}

/* Calls of hk_submit_patch_lazy_twin_sites() that compile every twin. */
static unsigned forced_patches;

VkResult
__wrap_hk_submit_patch_lazy_twin_sites(struct hk_device *dev,
                                       struct vk_command_buffer *const *cmds,
                                       unsigned count, bool force_full)
{
   (void)dev;
   (void)cmds;
   (void)count;
   forced_patches += force_full;
   return VK_SUCCESS;
}

static void *VKAPI_CALL
test_vk_alloc(void *user_data, size_t size, size_t alignment,
              VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   return malloc(size);
}

static void *VKAPI_CALL
test_vk_realloc(void *user_data, void *original, size_t size, size_t alignment,
                VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   return realloc(original, size);
}

static void VKAPI_CALL
test_vk_free(void *user_data, void *memory)
{
   (void)user_data;
   free(memory);
}

static const VkAllocationCallbacks test_allocator = {
   .pfnAllocation = test_vk_alloc,
   .pfnReallocation = test_vk_realloc,
   .pfnFree = test_vk_free,
};

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo oq_bo;
   struct agx_va oq_va;
   struct hk_queue *queue;
   /* Another queue of the device that only asks about waits. */
   struct hk_queue other;
};

static struct test_fixture *submitting;
static struct hk_queue *submitting_queue;
static unsigned submit_count;
static int submit_errno;
/* What the last submission let its checks assume, seen from the ioctl. */
static bool seen_cover_ready, seen_clear_ready, seen_known_internal;
/* Runs in the ioctl, once the kernel has published the submission's fences. */
static void (*on_published)(struct test_fixture *f);

static int
mock_ioctl(struct agx_device *dev, unsigned request, void *arg)
{
   (void)dev;
   const unsigned nr = _IOC_NR(request);
   if (nr == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_CREATE) {
      struct drm_asahi_queue_create *qc = arg;
      qc->queue_id = 50;
      return 0;
   }
   if (nr == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_DESTROY)
      return 0;
   fprintf(stderr, "unexpected ioctl 0x%x\n", request);
   abort();
}

static int
mock_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
            struct agx_submit_virt *virt)
{
   (void)dev;
   (void)virt;
   struct hk_queue *q = submitting_queue ? submitting_queue : submitting->queue;
   submit_count++;
   seen_cover_ready = q->cover_inputs_ready;
   seen_clear_ready = q->clear_bindings_ready;
   seen_known_internal = q->waits_known_internal_active;
   if (submit_errno) {
      errno = submit_errno;
      return -1;
   }

   const struct drm_asahi_sync *syncs =
      (const void *)(uintptr_t)submit->syncs;
   for (unsigned i = 0; i < submit->out_sync_count; i++) {
      const struct drm_asahi_sync *out = &syncs[submit->in_sync_count + i];
      if (out->sync_type == DRM_ASAHI_SYNC_SYNCOBJ)
         get_syncobj(out->handle)->has_fence = true;
      else
         publish_point(out->handle, out->timeline_value);
   }
   if (on_published)
      on_published(submitting);
   return 0;
}

static const struct vk_sync_type fake_syncobj_type = {
   .size = sizeof(struct vk_drm_syncobj),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_WAIT_ANY,
   .finish = vk_drm_syncobj_finish,
};

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   memset(syncobjs, 0, sizeof(syncobjs));
   next_syncobj = 1;
   num_fake_bos = 0;
   probe_calls = 0;
   probe_point = 0;
   probe_error = 0;
   query_calls = 0;
   wait_calls = 0;
   transfer_calls = 0;
   forced_patches = 0;
   submit_count = 0;
   submit_errno = 0;
   on_published = NULL;
   submitting = f;

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.base.client_visible = true;
   f->inst.vk.alloc = test_allocator;
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.base.client_visible = true;
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17C;
   f->pdev.dev.fd = -1;
   f->pdev.queue_family_count = 1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.base.client_visible = true;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = test_allocator;
   f->dev.vk.submit_mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;
   list_inithead(&f->dev.vk.queues);
   f->dev.dev.chip = AGX_CHIP_G17C;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = UINT64_C(0x10000000);
   f->oq_va = (struct agx_va){.addr = UINT64_C(0x40000000), .size_B = 4096};
   f->oq_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->oq_va, .size = 4096, .refcnt = 1,
   };
   f->dev.occlusion_queries.bo = &f->oq_bo;
   f->dev.gen1_rq_ift = &f->oq_bo;
   f->dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                                DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                                DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                                DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;
   f->dev.dev.params.max_commands_per_submission = 64;
   f->dev.dev.params.max_attachments = 16;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.dev.params.num_cores_per_cluster = 10;
   f->dev.dev.ops.simple_ioctl = mock_ioctl;
   f->dev.dev.ops.submit = mock_submit;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.gpu_waits.lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

   const float prio = 0.5f;
   const VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   CHECK(hk_queue_init(&f->dev, &qi, 0) == VK_SUCCESS);
   f->queue = container_of(
      list_first_entry(&f->dev.vk.queues, struct vk_queue, link),
      struct hk_queue, vk);
   f->queue->drm.id = 7;
   f->queue->drm.timeline_value = 10;
   f->queue->drm.signalled_value = 10;
   signal_point(f->queue->drm.syncobj, 10);
}

static void
fixture_finish(struct test_fixture *f)
{
   hk_queue_finish(&f->dev, f->queue);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.cmd_pending_lock);
   simple_mtx_destroy(&f->dev.gpu_waits.lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->inst.vk.base);
}

static struct vk_sync_wait
init_wait(struct vk_drm_syncobj *s, enum vk_sync_flags flags, uint64_t value)
{
   memset(s, 0, sizeof(*s));
   s->base.type = &fake_syncobj_type;
   s->base.flags = flags;
   s->syncobj = new_syncobj();
   return (struct vk_sync_wait){
      .sync = &s->base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .wait_value = value,
   };
}

/* What a submission with these waits on the given queue would do. */
struct verdict {
   bool forced;
   bool external;
};

static struct verdict
ask_queue(struct test_fixture *f, struct hk_queue *queue, unsigned count,
          struct vk_sync_wait *waits)
{
   struct vk_queue_submit submit = {.wait_count = count, .waits = waits};
   bool host = true;
   struct verdict v = {.external = true};
   v.forced = hk_submit_forces_full_lazy_twins(&f->dev, queue, &submit, &host,
                                               &v.external);
   EXPECT(!host);
   EXPECT(hk_submit_has_external_wait(&f->dev, &submit) == v.external);
   return v;
}

static struct verdict
ask(struct test_fixture *f, unsigned count, struct vk_sync_wait *waits)
{
   return ask_queue(f, f->queue, count, waits);
}

static const enum vk_sync_flags sharing[] = {
   0,
   VK_SYNC_IS_SHAREABLE,
   VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED,
};

static void
test_timeline_waits(void)
{
   struct test_fixture f;
   fixture_init(&f);

   for (unsigned i = 0; i < ARRAY_SIZE(sharing); i++) {
      struct vk_drm_syncobj s;
      struct vk_sync_wait wait =
         init_wait(&s, VK_SYNC_IS_TIMELINE | sharing[i], 5);

      /* No fence, then only one for an earlier point. */
      struct verdict v = ask(&f, 1, &wait);
      EXPECT(v.forced && v.external);
      signal_point(s.syncobj, 3);
      publish_point(s.syncobj, 4);
      v = ask(&f, 1, &wait);
      EXPECT(v.forced && v.external);

      /* The work that signals it is submitted, but unfinished. */
      publish_point(s.syncobj, 5);
      probe_calls = 0;
      v = ask(&f, 1, &wait);
      EXPECT(!v.forced);
      EXPECT(v.external);
      EXPECT(probe_calls == 1 && probe_point == 5);

      signal_point(s.syncobj, 5);
      v = ask(&f, 1, &wait);
      EXPECT(!v.forced && !v.external);

      /* A later point covers it. */
      wait.wait_value = 6;
      publish_point(s.syncobj, 9);
      v = ask(&f, 1, &wait);
      EXPECT(!v.forced);
      EXPECT(v.external);

      /* Point 0 is always reached, with or without a fence. */
      struct vk_drm_syncobj zero;
      wait = init_wait(&zero, VK_SYNC_IS_TIMELINE | sharing[i], 0);
      v = ask(&f, 1, &wait);
      EXPECT(!v.forced && !v.external);
   }

   fixture_finish(&f);
}

static void
test_binary_waits(void)
{
   struct test_fixture f;
   fixture_init(&f);

   for (unsigned i = 0; i < ARRAY_SIZE(sharing); i++) {
      struct vk_drm_syncobj s;
      /* The value of a binary wait means nothing. */
      struct vk_sync_wait wait = init_wait(&s, sharing[i], i ? 77 : 0);

      struct verdict v = ask(&f, 1, &wait);
      EXPECT(v.forced && v.external);

      /* Also what an imported sync file looks like. */
      syncobjs[s.syncobj].has_fence = true;
      probe_calls = 0;
      v = ask(&f, 1, &wait);
      EXPECT(!v.forced);
      EXPECT(v.external);
      EXPECT(probe_calls == 1 && probe_point == 0);

      syncobjs[s.syncobj].fence_signalled = true;
      v = ask(&f, 1, &wait);
      EXPECT(!v.forced && !v.external);
   }

   fixture_finish(&f);
}

static void
test_mixed_waits(void)
{
   struct test_fixture f;
   fixture_init(&f);

   struct vk_drm_syncobj s[4];
   struct vk_sync_wait ready_tl = init_wait(&s[0], VK_SYNC_IS_TIMELINE, 5);
   struct vk_sync_wait ready_bin = init_wait(&s[1], 0, 0);
   struct vk_sync_wait missing_tl = init_wait(&s[2], VK_SYNC_IS_TIMELINE, 5);
   struct vk_sync_wait missing_bin = init_wait(&s[3], 0, 0);
   publish_point(s[0].syncobj, 5);
   syncobjs[s[1].syncobj].has_fence = true;

   struct vk_sync_wait ready[] = {ready_tl, ready_bin};
   struct verdict v = ask(&f, 2, ready);
   EXPECT(!v.forced);
   EXPECT(v.external);

   struct vk_sync_wait mixed[][3] = {
      {ready_tl, ready_bin, missing_tl},
      {missing_tl, ready_tl, ready_bin},
      {ready_tl, missing_bin, ready_bin},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(mixed); i++) {
      v = ask(&f, 3, mixed[i]);
      EXPECT(v.forced && v.external);
   }

   /* A signalled wait hides neither kind. */
   signal_point(s[0].syncobj, 5);
   struct vk_sync_wait done_ready[] = {ready_tl, ready_bin};
   v = ask(&f, 2, done_ready);
   EXPECT(!v.forced);
   EXPECT(v.external);
   struct vk_sync_wait done_missing[] = {ready_tl, missing_bin};
   v = ask(&f, 2, done_missing);
   EXPECT(v.forced && v.external);

   v = ask(&f, 0, NULL);
   EXPECT(!v.forced && !v.external);

   fixture_finish(&f);
}

static void
test_unknown_waits(void)
{
   struct test_fixture f;
   fixture_init(&f);

   /* The fences exist, but the kernel does not say so. */
   struct vk_drm_syncobj s[2];
   struct vk_sync_wait waits[] = {
      init_wait(&s[0], VK_SYNC_IS_TIMELINE, 5),
      init_wait(&s[1], 0, 0),
   };
   publish_point(s[0].syncobj, 5);
   syncobjs[s[1].syncobj].has_fence = true;
   const int errors[] = {-ETIME, -EINVAL, -EOPNOTSUPP, -ENOENT, -ENOMEM, -1};
   for (unsigned i = 0; i < ARRAY_SIZE(errors); i++) {
      probe_error = errors[i];
      for (unsigned j = 0; j < ARRAY_SIZE(waits); j++) {
         struct verdict v = ask(&f, 1, &waits[j]);
         EXPECT(v.forced && v.external);
      }
   }
   probe_error = 0;

   /* Not a DRM syncobj: there is nothing to probe. */
   const struct vk_sync_type other_type = {
      .size = sizeof(struct vk_sync),
      .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_CPU_WAIT,
   };
   struct vk_sync other = {.type = &other_type, .flags = VK_SYNC_IS_TIMELINE};
   struct vk_sync_wait wait = {.sync = &other, .wait_value = 1};
   probe_calls = 0;
   struct verdict v = ask(&f, 1, &wait);
   EXPECT(v.forced && v.external);
   EXPECT(probe_calls == 0);

   fixture_finish(&f);
}

struct recording {
   struct vk_command_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   struct vk_command_buffer *cmds[1];
};

static void
init_recording(struct test_fixture *f, struct recording *r)
{
   memset(r, 0, sizeof(*r));
   vk_object_base_init(&f->dev.vk, &r->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   r->cmd.vk.pool = &r->pool;
   r->cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   list_inithead(&r->cmd.control_streams);
   list_inithead(&r->cmd.vdm_allocations);
   list_inithead(&r->cmd.alias_link);
   list_inithead(&r->cmd.uploader.main.bos);
   r->cs.cmd = &r->cmd;
   r->cs.type = HK_CS_VDM;
   r->cs.addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x10000);
   r->cs.stats.cmds = 1;
   r->cs.sync.kind = HK_SYNC_GFX;
   list_addtail(&r->cs.node, &r->cmd.control_streams);
   r->cmds[0] = &r->cmd.vk;
}

static VkResult
submit_recording_on(struct hk_queue *q, struct recording *r, unsigned count,
                    struct vk_sync_wait *waits)
{
   struct vk_queue_submit submit = {
      .command_buffer_count = r ? 1 : 0,
      .command_buffers = r ? r->cmds : NULL,
      .wait_count = count,
      .waits = waits,
   };
   forced_patches = 0;
   submitting_queue = q;
   VkResult res = q->vk.driver_submit(&q->vk, &submit);
   submitting_queue = NULL;
   return res;
}

static VkResult
submit_recording(struct test_fixture *f, struct recording *r, unsigned count,
                 struct vk_sync_wait *waits)
{
   return submit_recording_on(f->queue, r, count, waits);
}

/* The GPU finishes everything on the queue. */
static void
retire_queue(struct test_fixture *f)
{
   signal_point(f->queue->drm.syncobj, f->queue->drm.timeline_value);
}

static void
test_submit_materialized_wait(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct recording r;
   init_recording(&f, &r);

   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(forced_patches == 0);
   EXPECT(seen_cover_ready && seen_known_internal);

   struct vk_drm_syncobj s;
   struct vk_sync_wait wait = init_wait(
      &s, VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED, 5);
   publish_point(s.syncobj, 5);
   CHECK(submit_recording(&f, &r, 1, &wait) == VK_SUCCESS);
   CHECK(submit_count == 2);
   EXPECT(forced_patches == 0);

   /* The wait is external all the same: what signals it can still write
    * memory, and this submission's signals depend on it. */
   EXPECT(!seen_cover_ready);
   EXPECT(!seen_known_internal);
   EXPECT(f.queue->drm.external_wait_point == f.queue->drm.timeline_value);
   EXPECT(hk_queue_has_pending_external_wait(&f.dev, f.queue));

   /* Nor do later submissions compile twins while it is unsignalled, on this
    * queue or another, but their draw inputs are not ready either. */
   EXPECT(!hk_device_has_pending_external_wait(&f.dev, f.queue));
   EXPECT(!ask_queue(&f, &f.other, 0, NULL).forced);
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(forced_patches == 0);
   EXPECT(!seen_cover_ready);

   signal_point(s.syncobj, 5);
   retire_queue(&f);
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(forced_patches == 0);
   EXPECT(seen_cover_ready);

   vk_object_base_finish(&r.cmd.vk.base);
   fixture_finish(&f);
}

static void
test_submit_materialized_empty_wait(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct recording r;
   init_recording(&f, &r);

   struct vk_drm_syncobj s;
   struct vk_sync_wait wait = init_wait(&s, VK_SYNC_IS_TIMELINE, 5);
   publish_point(s.syncobj, 5);
   CHECK(submit_recording(&f, NULL, 1, &wait) == VK_SUCCESS);
   CHECK(submit_count == 0);
   EXPECT(forced_patches == 0);
   EXPECT(f.queue->drm.empty_wait_external_point == 1);
   EXPECT(!hk_device_has_pending_external_wait(&f.dev, f.queue));

   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(forced_patches == 0);
   EXPECT(!seen_cover_ready);

   signal_point(s.syncobj, 5);
   signal_point(f.queue->drm.empty_wait_syncobj, 1);
   retire_queue(&f);
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(seen_cover_ready);

   vk_object_base_finish(&r.cmd.vk.base);
   fixture_finish(&f);
}

/* A wait for what the submission being made signals, which the kernel has just
 * published. That submission has not returned to the driver yet. */
static struct vk_sync_wait racing_wait;
static struct verdict racing_verdict;

static void
race_from_other_queue(struct test_fixture *f)
{
   publish_point(vk_sync_as_drm_syncobj(racing_wait.sync)->syncobj,
                 racing_wait.wait_value);
   racing_verdict = ask_queue(f, &f->other, 1, &racing_wait);
}

static void
test_submit_unmaterialized_wait(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct recording r;
   init_recording(&f, &r);

   struct vk_drm_syncobj s, out;
   struct vk_sync_wait wait = init_wait(&s, VK_SYNC_IS_TIMELINE, 5);
   racing_wait = init_wait(&out, VK_SYNC_IS_TIMELINE, 3);
   on_published = race_from_other_queue;
   CHECK(submit_recording(&f, &r, 1, &wait) == VK_SUCCESS);
   on_published = NULL;
   CHECK(submit_count == 1);
   EXPECT(forced_patches == 1);
   EXPECT(!seen_cover_ready && !seen_known_internal);
   EXPECT(racing_verdict.forced);

   /* Later submissions on every queue do too, until this one completes. */
   EXPECT(f.queue->drm.pending_external_wait_point ==
          f.queue->drm.timeline_value);
   EXPECT(ask_queue(&f, &f.other, 0, NULL).forced);
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(forced_patches == 1);

   signal_point(s.syncobj, 5);
   retire_queue(&f);
   EXPECT(!ask_queue(&f, &f.other, 0, NULL).forced);
   EXPECT(f.queue->drm.pending_external_wait_point == 0);
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(forced_patches == 0);
   EXPECT(seen_cover_ready);

   vk_object_base_finish(&r.cmd.vk.base);
   fixture_finish(&f);
}

static void
test_submit_host_event_wait(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct recording r;
   init_recording(&f, &r);
   r.cmd.state.alias_host_wait = true;

   /* The host may set the event after both submissions, so a submission that
    * waits for this one depends on the host although its wait is
    * materialized. */
   struct vk_drm_syncobj out;
   racing_wait = init_wait(&out, VK_SYNC_IS_TIMELINE, 3);
   on_published = race_from_other_queue;
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   on_published = NULL;
   EXPECT(forced_patches == 1);
   EXPECT(racing_verdict.forced);

   const uint64_t point = f.queue->drm.timeline_value;
   EXPECT(f.queue->drm.pending_host_wait_point == point);
   EXPECT(ask_queue(&f, &f.other, 1, &racing_wait).forced);

   /* A submission the kernel refuses leaves the earlier point. */
   submit_errno = ENOMEM;
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_ERROR_OUT_OF_HOST_MEMORY);
   submit_errno = 0;
   EXPECT(f.queue->drm.timeline_value == point);
   EXPECT(f.queue->drm.pending_host_wait_point == point);
   EXPECT(ask_queue(&f, &f.other, 0, NULL).forced);

   retire_queue(&f);
   EXPECT(!ask_queue(&f, &f.other, 1, &racing_wait).forced);
   EXPECT(f.queue->drm.pending_host_wait_point == 0);

   vk_object_base_finish(&r.cmd.vk.base);
   fixture_finish(&f);
}

static void
test_submit_wait_classification_single_pass_and_cache(void)
{
   struct test_fixture f;
   fixture_init(&f);
   f.dev.host_qreset_enabled = true;
   f.queue->drm.ext_wait_syncobj = new_syncobj();

   struct recording r;
   init_recording(&f, &r);
   hk_cmd_buffer_finalize_submit_flags(&r.cmd);

   /* 4 mixed waits: start all signalled (pure-internal), then exercise 2
    * signalled + 2 materialized unsignalled external waits on both regular
    * and empty submissions. */
   struct vk_drm_syncobj s[4];
   struct vk_sync_wait waits[4] = {
      init_wait(&s[0], VK_SYNC_IS_TIMELINE, 2),
      init_wait(&s[1], VK_SYNC_IS_TIMELINE, 4),
      init_wait(&s[2], VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE, 7),
      init_wait(&s[3], VK_SYNC_IS_SHAREABLE, 0),
   };
   signal_point(s[0].syncobj, 2);
   signal_point(s[1].syncobj, 5);
   signal_point(s[2].syncobj, 7);
   syncobjs[s[3].syncobj].has_fence = true;
   syncobjs[s[3].syncobj].fence_signalled = true;

   /* Pure-internal mixed waits must classify in 1 batched timeline query + 1
    * binary wait check and emit zero WAIT_AVAILABLE probes. */
   query_calls = 0;
   wait_calls = 0;
   probe_calls = 0;
   CHECK(submit_recording(&f, &r, ARRAY_SIZE(waits), waits) == VK_SUCCESS);
   EXPECT(forced_patches == 0);
   EXPECT(seen_known_internal);
   EXPECT(query_calls == 1);
   EXPECT(wait_calls == 1);
   EXPECT(probe_calls == 0);

   /* Switch waits 2 and 3 to materialized unsignalled external waits. */
   struct vk_drm_syncobj ext_tl, ext_bin;
   waits[2] = init_wait(&ext_tl, VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE, 7);
   waits[3] = init_wait(&ext_bin, VK_SYNC_IS_SHAREABLE, 0);
   publish_point(ext_tl.syncobj, 7);
   syncobjs[ext_bin.syncobj].has_fence = true;

   /* Regular recording submit: classify once (1 batched query for all 3
    * timelines, 1 binary wait check, 1 batched WAIT_AVAILABLE probe for only
    * the 2 external waits), and reuse the cached per-wait mask inside
    * waits_gpu_internal and hk_queue_track_external_waits without re-probing. */
   retire_queue(&f);
   f.queue->drm.signalled_value = f.queue->drm.timeline_value;
   query_calls = 0;
   wait_calls = 0;
   probe_calls = 0;
   transfer_calls = 0;
   CHECK(submit_recording(&f, &r, ARRAY_SIZE(waits), waits) == VK_SUCCESS);
   EXPECT(forced_patches == 0);
   EXPECT(!seen_known_internal);
   EXPECT(query_calls == 1);
   EXPECT(wait_calls == 1);
   EXPECT(probe_calls == 1);
   /* Only the 2 external waits (indices 2 and 3) are transferred to
    * ext_wait_syncobj; indices 0 and 1 were skipped via waits_internal_mask. */
   EXPECT(transfer_calls == 2);
   EXPECT(f.queue->drm.ext_wait_value == 2);

   /* Empty submit with the same mixed waits must also classify once and reuse
    * the per-wait mask inside queue_submit_empty(). */
   query_calls = 0;
   wait_calls = 0;
   probe_calls = 0;
   CHECK(submit_recording(&f, NULL, ARRAY_SIZE(waits), waits) == VK_SUCCESS);
   EXPECT(forced_patches == 0);
   EXPECT(query_calls == 1);
   EXPECT(wait_calls == 1);
   EXPECT(probe_calls == 1);
   EXPECT(f.queue->drm.empty_wait_external_point == 4);

   vk_object_base_finish(&r.cmd.vk.base);
   fixture_finish(&f);
}

static void
test_cover_consumers_gates_unsignalled_wait_scan(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct recording r;
   init_recording(&f, &r);
   hk_cmd_buffer_finalize_submit_flags(&r.cmd);
   EXPECT((r.cmd.submit_flags & HK_CMD_SUBMIT_HAS_COVER_CONSUMERS) == 0);

   /* Arm an unsignalled materialized external wait on f.queue. */
   struct vk_drm_syncobj s;
   struct vk_sync_wait wait =
      init_wait(&s, VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE, 5);
   publish_point(s.syncobj, 5);
   CHECK(submit_recording(&f, &r, 1, &wait) == VK_SUCCESS);
   EXPECT(f.queue->drm.unsignalled_wait_point == f.queue->drm.timeline_value);

   /* A finalized CB without cover consumers must skip
    * hk_device_has_unsignalled_wait() completely (0 drmSyncobjQuery ioctls). */
   query_calls = 0;
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(query_calls == 0);
   EXPECT(!seen_cover_ready);

   /* Adding a cover draw sets HK_CMD_SUBMIT_HAS_COVER_CONSUMERS, so
    * hk_device_has_unsignalled_wait() runs and keeps cover_inputs_ready false
    * while the external wait is pending, then true once retired. Mark the
    * synthetic CS as a continued pass so hk_cover_cs_applies_ordered() does
    * not dereference absent cover-draw vertex buffers once ready. */
   r.cs.cover_draw.depth = true;
   r.cs.m5_continued_pass = true;
   hk_cmd_buffer_finalize_submit_flags(&r.cmd);
   EXPECT((r.cmd.submit_flags & HK_CMD_SUBMIT_HAS_COVER_CONSUMERS) != 0);

   query_calls = 0;
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(query_calls > 0);
   EXPECT(!seen_cover_ready);

   signal_point(s.syncobj, 5);
   retire_queue(&f);
   CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
   EXPECT(seen_cover_ready);

   vk_object_base_finish(&r.cmd.vk.base);
   fixture_finish(&f);
}

/* A sparse bind on another queue can run before a clear through a wait
 * whose signal has not been submitted yet. Check both clear consumers
 * without cover draws and before the first sparse resource is created.
 */
static void
test_sparse_clear_wait(void)
{
   for (unsigned depth = 0; depth < 2; ++depth) {
      struct test_fixture f;
      fixture_init(&f);
      f.dev.vk.enabled_features.sparseBinding = true;

      struct recording r;
      init_recording(&f, &r);
      struct hk_cclear_pass pass = {0};
      if (depth)
         r.cmd.zclear.has_passes = true;
      else
         r.cmd.cclear.passes = &pass;
      hk_cmd_buffer_finalize_submit_flags(&r.cmd);
      EXPECT(!(r.cmd.submit_flags & HK_CMD_SUBMIT_HAS_COVER_CONSUMERS));

      CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
      EXPECT(seen_clear_ready && !seen_cover_ready);

      struct vk_drm_syncobj s;
      struct vk_sync_wait wait = init_wait(&s, VK_SYNC_IS_TIMELINE, 5);
      CHECK(submit_recording(&f, &r, 1, &wait) == VK_SUCCESS);
      EXPECT(!seen_clear_ready);
      CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
      EXPECT(!seen_clear_ready);

      signal_point(s.syncobj, 5);
      retire_queue(&f);
      CHECK(submit_recording(&f, &r, 0, NULL) == VK_SUCCESS);
      EXPECT(seen_clear_ready && !seen_cover_ready);

      vk_object_base_finish(&r.cmd.vk.base);
      fixture_finish(&f);
   }
}

static void
test_agx2_sparse_sites_unmaterialized_wait(void)
{
   struct test_fixture f;
   fixture_init(&f);
   f.pdev.dev.chip = AGX_CHIP_G13G;
   f.dev.dev.chip = AGX_CHIP_G13G;
   u_rwlock_init(&f.dev.host_alias.patch_lock);

   const uint32_t weak_word =
      AGX_CDM_BARRIER_SSBO_WORD | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
   const uint32_t full_word =
      AGX_CDM_BARRIER_FULL_WORD | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);

   uint32_t stream_word = weak_word;
   struct hk_sparse_site site = {
      .word = &stream_word,
      .value = full_word,
   };
   struct recording r;
   init_recording(&f, &r);
   r.cs.type = HK_CS_CDM;
   r.cs.sync.kind = HK_SYNC_COMPUTE;
   r.cmd.sparse_sites.data = &site;
   r.cmd.sparse_sites.size = sizeof(site);
   r.cmd.sparse_sites.capacity = sizeof(site);
   hk_cmd_buffer_finalize_submit_flags(&r.cmd);
   EXPECT((r.cmd.submit_flags & HK_CMD_SUBMIT_HAS_SPARSE_SITES) != 0);

   /* 1. Materialized external wait with may_alias_memory=true must NOT force
    *    an eager full-word upgrade while va_alias_resources == 0. */
   f.dev.may_alias_memory = true;
   struct vk_drm_syncobj mat;
   struct vk_sync_wait mat_wait =
      init_wait(&mat, VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE, 3);
   publish_point(mat.syncobj, 3);
   CHECK(submit_recording(&f, &r, 1, &mat_wait) == VK_SUCCESS);
   EXPECT(stream_word == weak_word);
   EXPECT(p_atomic_read(&r.cmd.sparse_patched) == 0);
   signal_point(mat.syncobj, 3);
   retire_queue(&f);

   /* 2. Unmaterialized wait with may_alias_memory=false must NOT upgrade. */
   f.dev.may_alias_memory = false;
   struct vk_drm_syncobj unmat_no_alias;
   struct vk_sync_wait unmat_wait0 =
      init_wait(&unmat_no_alias, VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE, 4);
   CHECK(submit_recording(&f, &r, 1, &unmat_wait0) == VK_SUCCESS);
   EXPECT(stream_word == weak_word);
   EXPECT(p_atomic_read(&r.cmd.sparse_patched) == 0);
   publish_point(unmat_no_alias.syncobj, 4);
   signal_point(unmat_no_alias.syncobj, 4);
   retire_queue(&f);

   /* 3. Unmaterialized wait with may_alias_memory=true MUST patch sparse_sites
    *    to 0xfffff so a VA-aliasing resource created before host signal sees
    *    full barriers. */
   f.dev.may_alias_memory = true;
   struct vk_drm_syncobj unmat_alias;
   struct vk_sync_wait unmat_wait1 =
      init_wait(&unmat_alias, VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE, 5);
   CHECK(submit_recording(&f, &r, 1, &unmat_wait1) == VK_SUCCESS);
   EXPECT(stream_word == full_word);
   EXPECT(p_atomic_read(&r.cmd.sparse_patched) == 1);
   EXPECT(!f.queue->force_full_agx2_barriers);

   u_rwlock_destroy(&f.dev.host_alias.patch_lock);
   vk_object_base_finish(&r.cmd.vk.base);
   fixture_finish(&f);
}

static VkResult
dummy_sync_init(struct vk_device *device, struct vk_sync *sync,
                uint64_t initial_value)
{
   (void)device;
   (void)sync;
   (void)initial_value;
   return VK_SUCCESS;
}

static VkResult
dummy_sync_signal(struct vk_device *device, struct vk_sync *sync,
                  uint64_t value)
{
   (void)device;
   (void)sync;
   (void)value;
   return VK_SUCCESS;
}

static void
test_cross_queue_non_gpu_wait_isolation(void)
{
   struct test_fixture f;
   fixture_init(&f);
   f.dev.vk.enabled_features.sparseBinding = true;
   f.dev.host_qreset_enabled = true;
   f.queue->drm.ext_wait_syncobj = new_syncobj();

   /* Add a second independent queue to f.dev.vk.queues (distinct priority class
    * so hk_queue_share() gives it its own driver_submit). */
   const VkDeviceQueueGlobalPriorityCreateInfoKHR low_prio = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
      .globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR,
   };
   const float prios[2] = {0.5f, 0.5f};
   const VkDeviceQueueCreateInfo qi2 = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .pNext = &low_prio,
      .queueFamilyIndex = 0,
      .queueCount = 2,
      .pQueuePriorities = prios,
   };
   CHECK(hk_queue_init(&f.dev, &qi2, 1) == VK_SUCCESS);
   struct hk_queue *q2 = container_of(
      list_last_entry(&f.dev.vk.queues, struct vk_queue, link),
      struct hk_queue, vk);
   CHECK(q2 != f.queue && q2->vk.driver_submit != NULL);
   q2->drm.id = 8;
   q2->drm.timeline_value = 20;
   q2->drm.signalled_value = 20;
   signal_point(q2->drm.syncobj, 20);
   q2->drm.ext_wait_syncobj = new_syncobj();

   /* Register a private timeline semaphore as pure GPU-internal via the real
    * hk_gpu_waits lifecycle so we can test q2 with vs without a GPU-internal
    * wait. */
   f.pdev.syncobj_base_type = fake_syncobj_type;
   f.pdev.syncobj_base_type.init = dummy_sync_init;
   f.pdev.syncobj_base_type.signal = dummy_sync_signal;
   struct vk_sync_type wrapped_syncobj_type = f.pdev.syncobj_base_type;
   hk_gpu_waits_wrap_type(&wrapped_syncobj_type, &f.pdev.syncobj_base_type);
   f.dev.gpu_waits.enabled = true;
   f.dev.gpu_waits.done_enabled = true;

   struct vk_drm_syncobj s_gpu;
   struct vk_sync_wait wait_gpu = init_wait(&s_gpu, VK_SYNC_IS_TIMELINE, 1);
   s_gpu.base.type = &wrapped_syncobj_type;
   CHECK(wrapped_syncobj_type.init(&f.dev.vk, &s_gpu.base, 0) == VK_SUCCESS);
   const struct vk_sync_signal sig_gpu = {
      .sync = &s_gpu.base,
      .signal_value = 1,
   };
   const uint64_t tok = hk_gpu_waits_begin_submit(&f.dev, 1, &sig_gpu);
   hk_gpu_waits_end_submit(&f.dev, q2, tok, 1, &sig_gpu, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_TIMELINE |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           q2->drm.timeline_value);
   publish_point(s_gpu.syncobj, 1);

   struct recording r1, r_cov;
   init_recording(&f, &r1);
   hk_cmd_buffer_finalize_submit_flags(&r1.cmd);

   init_recording(&f, &r_cov);
   struct hk_cclear_pass pass = {0};
   r_cov.cs.cover_draw.depth = true;
   r_cov.cs.m5_continued_pass = true;
   r_cov.cmd.cclear.passes = &pass;
   hk_cmd_buffer_finalize_submit_flags(&r_cov.cmd);
   EXPECT((r_cov.cmd.submit_flags & HK_CMD_SUBMIT_HAS_COVER_CONSUMERS) != 0);
   EXPECT((r_cov.cmd.submit_flags & HK_CMD_SUBMIT_HAS_CCLEAR) != 0);

   /* (A) Materialized external wait on q1 tracked by ext_wait_syncobj:
    *  - q2 with no waits stays isolated (cover & clear ready).
    *  - q2 with a pure GPU-internal wait (independent of q1's external wait)
    *    ALSO stays isolated because any semaphore signalled by a queue with an
    *    unsignalled external wait is tainted out of GPU_SUBMITTED!
    *  - q1 itself blocks both cover/clear AND pure_gpu_internal while
    *    ext_wait_syncobj is unsignalled, then unblocks BOTH once
    *    ext_wait_syncobj signals BEFORE q1's GPU timeline retires! */
   struct vk_drm_syncobj s_mat;
   struct vk_sync_wait w_mat =
      init_wait(&s_mat, VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE, 5);
   publish_point(s_mat.syncobj, 5);
   CHECK(submit_recording_on(f.queue, &r1, 1, &w_mat) == VK_SUCCESS);
   EXPECT(f.queue->drm.unsignalled_ext_wait_point == 1);
   EXPECT(f.queue->drm.unsignalled_uncovered_wait_point == 0);
   EXPECT(hk_queue_has_pending_external_wait_for_pure_gpu(&f.dev, f.queue));

   CHECK(submit_recording_on(q2, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);

   CHECK(submit_recording_on(q2, &r_cov, 1, &wait_gpu) == VK_SUCCESS);
   EXPECT(seen_known_internal);
   EXPECT(seen_cover_ready && seen_clear_ready);

   /* Negative cross-queue taint check: a semaphore signalled by q1 while q1
    * has an unsignalled external wait is NOT marked PURE_GPU_INTERNAL, so q2
    * waiting on it MUST be classified as external and stay blocked! */
   struct vk_drm_syncobj s_tainted;
   struct vk_sync_wait w_tainted =
      init_wait(&s_tainted, VK_SYNC_IS_TIMELINE, 1);
   s_tainted.base.type = &wrapped_syncobj_type;
   CHECK(wrapped_syncobj_type.init(&f.dev.vk, &s_tainted.base, 0) == VK_SUCCESS);
   const struct vk_sync_signal sig_tainted = {
      .sync = &s_tainted.base,
      .signal_value = 1,
   };
   hk_gpu_waits_taint_signals(&f.dev, 1, &sig_tainted);
   const uint64_t tok_t = hk_gpu_waits_begin_submit(&f.dev, 1, &sig_tainted);
   hk_gpu_waits_end_submit(&f.dev, f.queue, tok_t, 1, &sig_tainted, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_TIMELINE,
                           f.queue->drm.timeline_value);
   publish_point(s_tainted.syncobj, 1);
   CHECK(submit_recording_on(q2, &r_cov, 1, &w_tainted) == VK_SUCCESS);
   EXPECT(!seen_known_internal);
   EXPECT(!seen_cover_ready && !seen_clear_ready);
   /* Signal q2's tainted wait so subsequent isolated q2 checks start clean. */
   signal_point(s_tainted.syncobj, 1);
   signal_point(q2->drm.ext_wait_syncobj, 1);
   q2->drm.signalled_value = q2->drm.timeline_value;
   signal_point(q2->drm.syncobj, q2->drm.timeline_value);

   CHECK(submit_recording_on(f.queue, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(!seen_cover_ready && !seen_clear_ready);

   /* External wait signals while q1's GPU timeline is still in flight:
    * both pure_gpu_internal and cover/clear unblock on q1 immediately, while
    * hk_queue_has_pending_external_wait() still reports the in-flight GPU work. */
   signal_point(s_mat.syncobj, 5);
   signal_point(f.queue->drm.ext_wait_syncobj, 1);
   EXPECT(!hk_queue_has_pending_external_wait_for_pure_gpu(&f.dev, f.queue));
   EXPECT(hk_queue_has_pending_external_wait(&f.dev, f.queue));

   CHECK(submit_recording_on(q2, &r_cov, 1, &wait_gpu) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);

   CHECK(submit_recording_on(f.queue, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);
   retire_queue(&f);

   /* (B) Uncovered materialized external wait on q1 (ext_wait_syncobj == 0):
    * q1 stays blocked (and pure_gpu_internal stays tainted) until q1's GPU
    * timeline retires; q2 with unrelated wait_gpu stays isolated. */
   f.queue->drm.ext_wait_syncobj = 0;
   struct vk_drm_syncobj s_uncov;
   struct vk_sync_wait w_uncov =
      init_wait(&s_uncov, VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHAREABLE, 7);
   publish_point(s_uncov.syncobj, 7);
   CHECK(submit_recording_on(f.queue, &r1, 1, &w_uncov) == VK_SUCCESS);
   EXPECT(f.queue->drm.unsignalled_uncovered_wait_point ==
          f.queue->drm.timeline_value);
   EXPECT(hk_queue_has_pending_external_wait_for_pure_gpu(&f.dev, f.queue));

   CHECK(submit_recording_on(q2, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);

   CHECK(submit_recording_on(q2, &r_cov, 1, &wait_gpu) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);

   CHECK(submit_recording_on(f.queue, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(!seen_cover_ready && !seen_clear_ready);

   signal_point(s_uncov.syncobj, 7);
   retire_queue(&f);
   EXPECT(!hk_queue_has_pending_external_wait_for_pure_gpu(&f.dev, f.queue));
   CHECK(submit_recording_on(q2, &r_cov, 1, &wait_gpu) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);
   CHECK(submit_recording_on(f.queue, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);

   /* (C) Unmaterialized external wait & host event wait on q1:
    * q1 stays tainted for pure_gpu_internal (so any signal from q1 cannot be
    * classified GPU_SUBMITTED); q2 with unrelated wait_gpu stays isolated. */
   struct vk_drm_syncobj s_unmat;
   struct vk_sync_wait w_unmat = init_wait(&s_unmat, VK_SYNC_IS_TIMELINE, 9);
   CHECK(submit_recording_on(f.queue, &r1, 1, &w_unmat) == VK_SUCCESS);
   EXPECT(hk_queue_has_pending_external_wait_for_pure_gpu(&f.dev, f.queue));
   CHECK(submit_recording_on(q2, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);
   CHECK(submit_recording_on(q2, &r_cov, 1, &wait_gpu) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);
   CHECK(submit_recording_on(f.queue, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(!seen_cover_ready && !seen_clear_ready);
   signal_point(s_unmat.syncobj, 9);
   retire_queue(&f);
   EXPECT(!hk_queue_has_pending_external_wait_for_pure_gpu(&f.dev, f.queue));

   struct recording r1_ev;
   init_recording(&f, &r1_ev);
   r1_ev.cmd.state.alias_host_wait = true;
   hk_cmd_buffer_finalize_submit_flags(&r1_ev.cmd);
   CHECK(submit_recording_on(f.queue, &r1_ev, 0, NULL) == VK_SUCCESS);
   EXPECT(hk_queue_has_pending_external_wait_for_pure_gpu(&f.dev, f.queue));
   CHECK(submit_recording_on(q2, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);
   CHECK(submit_recording_on(q2, &r_cov, 1, &wait_gpu) == VK_SUCCESS);
   EXPECT(seen_cover_ready && seen_clear_ready);
   CHECK(submit_recording_on(f.queue, &r_cov, 0, NULL) == VK_SUCCESS);
   EXPECT(!seen_cover_ready && !seen_clear_ready);
   retire_queue(&f);
   EXPECT(!hk_queue_has_pending_external_wait_for_pure_gpu(&f.dev, f.queue));

   vk_object_base_finish(&r1_ev.cmd.vk.base);
   vk_object_base_finish(&r_cov.cmd.vk.base);
   vk_object_base_finish(&r1.cmd.vk.base);
   hk_queue_finish(&f.dev, q2);
   fixture_finish(&f);
}

static void
test_cover_prepare_inline_update_exemption(void)
{
   struct test_fixture f;
   fixture_init(&f);

   uint8_t src_bytes[512];
   uint8_t inline_bytes[64];
   for (unsigned i = 0; i < sizeof(src_bytes); ++i)
      src_bytes[i] = (uint8_t)(0x40 + i);
   for (unsigned i = 0; i < sizeof(inline_bytes); ++i)
      inline_bytes[i] = (uint8_t)(0xa0 + i);

   struct agx_va dst_va = {.addr = UINT64_C(0x50000000), .size_B = 65536};
   struct agx_bo dst_bo = {
      .dev = &f.dev.dev, .va = &dst_va, .size = 65536, .refcnt = 1,
   };
   struct hk_device_memory dst_mem = {0};
   dst_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   dst_mem.vk.size = 65536;
   dst_mem.bo = &dst_bo;
   dst_mem.cover_private = true;
   dst_mem.cover_size = 65536;
   dst_mem.cover_notes = true;
   simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);

   struct agx_va src_va = {.addr = UINT64_C(0x60000000), .size_B = 65536};
   struct agx_bo src_bo = {
      .dev = &f.dev.dev,
      .va = &src_va,
      .size = 65536,
      ._map = src_bytes,
      .refcnt = 1,
   };
   struct hk_device_memory src_mem = {0};
   src_mem.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   src_mem.vk.size = 65536;
   src_mem.bo = &src_bo;
   src_mem.copy_map = src_bytes;
   src_mem.cover_size = 65536;
   simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);

   struct hk_buffer dst_buf = {0};
   dst_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   dst_buf.vk.size = 65536;
   dst_buf.vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
   dst_buf.vk.device_address = dst_va.addr;
   dst_buf.va_bind_mem = &dst_mem;
   dst_buf.va_bind_lo = 0;
   dst_buf.va_bind_tracked = true;

   struct hk_buffer src_buf = {0};
   src_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   src_buf.vk.size = 512;
   src_buf.vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
   src_buf.vk.device_address = src_va.addr;
   src_buf.va_bind_mem = &src_mem;
   src_buf.va_bind_lo = 0;
   src_buf.va_bind_tracked = true;

   struct recording r;
   init_recording(&f, &r);
   r.cmd.vk.base.device = &f.dev.vk;
   r.cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   util_dynarray_init(&r.cmd.cover_copies, NULL);

   /* Record inline vkCmdUpdateBuffer at [0, 64), a small (48 B <= 256 B)
    * memory-backed copy at [128, 176), and a large (320 B > 256 B)
    * memory-backed copy at [512, 832). */
   hk_cover_note_update(&r.cmd, &dst_buf, 0, sizeof(inline_bytes),
                        inline_bytes);
   const VkBufferCopy2 region128 = {
      .srcOffset = 0,
      .dstOffset = 128,
      .size = 48,
   };
   hk_cover_note_copy(&r.cmd, &src_buf, &dst_buf, &region128);
   const VkBufferCopy2 region512 = {
      .srcOffset = 0,
      .dstOffset = 512,
      .size = 320,
   };
   hk_cover_note_copy(&r.cmd, &src_buf, &dst_buf, &region512);
   CHECK(util_dynarray_num_elements(&r.cmd.cover_copies,
                                    struct hk_cover_copy) == 3);

   /* With inputs_ready == false (unsignalled external wait):
    *  - inline update [0, 64) MUST still publish cleanly;
    *  - large copy [512, 832) MUST fail with "dependency" and poison;
    *  - small cover_private copy [128, 176) MUST leave its shadow unpublished
    *    (failing draw resolution closed!) WITHOUT poisoning cover_writes, so a
    *    later ordered clean full-overwrite upload can recover. */
   struct hk_cover_shadow *pending = NULL;
   struct hk_cover_shadow *claimed = NULL;
   hk_cover_prepare_copies(&r.cmd, 0, false, &pending, &claimed, f.queue);
   CHECK(pending != NULL);
   EXPECT(pending->offset == 0 && pending->size == sizeof(inline_bytes));
   EXPECT(pending->submit_next == NULL);
   EXPECT(memcmp(pending->data, inline_bytes, sizeof(inline_bytes)) == 0);

   hk_cover_finish_copies(pending, claimed, true, 11);

   const struct hk_cover_input in_inline = {&dst_mem, 0, sizeof(inline_bytes)};
   EXPECT(hk_cover_input_miss(in_inline) == NULL);
   struct hk_cover_order order = {.queue = f.queue};
   uint32_t avail = 0;
   const char *why = NULL;
   struct hk_cover_shadow *ref = NULL;
   const uint8_t *resolved =
      hk_cover_resolve_ref(in_inline, &avail, order, &why, true, &ref);
   EXPECT(why == NULL && resolved != NULL && avail == sizeof(inline_bytes));
   if (resolved && avail == sizeof(inline_bytes))
      EXPECT(memcmp(resolved, inline_bytes, sizeof(inline_bytes)) == 0);
   if (ref)
      hk_cover_shadow_unref(ref);

   const struct hk_cover_input in_large = {&dst_mem, 512, 320};
   EXPECT(hk_cover_input_miss(in_large) != NULL);
   struct hk_cover_copy_note note = hk_cover_copy_detail(&dst_mem, 512, 320);
   EXPECT(note.reason != NULL && !strcmp(note.reason, "dependency"));

   /* Small 48 B range [128, 176) is NOT permanently poisoned, yet MUST fail
    * closed when resolved (no stale or unready bytes visible!). */
   const struct hk_cover_input in_small = {&dst_mem, 128, 48};
   EXPECT(hk_cover_input_miss(in_small) == NULL);
   avail = 0;
   why = NULL;
   ref = NULL;
   resolved = hk_cover_resolve_ref(in_small, &avail, order, &why, false, &ref);
   EXPECT(resolved == NULL && ref == NULL);

   /* Recovery: subsequent ordered same-queue 48 B full overwrite with
    * inputs_ready == true cleanly replaces the unpublished shadow and
    * resolves the fresh bytes. */
   struct recording r_rec;
   init_recording(&f, &r_rec);
   r_rec.cmd.vk.base.device = &f.dev.vk;
   r_rec.cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   util_dynarray_init(&r_rec.cmd.cover_copies, NULL);
   const VkBufferCopy2 region128_rec = {
      .srcOffset = 32,
      .dstOffset = 128,
      .size = 48,
   };
   hk_cover_note_copy(&r_rec.cmd, &src_buf, &dst_buf, &region128_rec);
   pending = NULL;
   claimed = NULL;
   hk_cover_prepare_copies(&r_rec.cmd, 0, true, &pending, &claimed, f.queue);
   CHECK(pending != NULL);
   EXPECT(pending->offset == 128 && pending->size == 48);
   hk_cover_finish_copies(pending, claimed, true, 12);

   avail = 0;
   why = NULL;
   ref = NULL;
   resolved = hk_cover_resolve_ref(in_small, &avail, order, &why, false, &ref);
   EXPECT(why == NULL && resolved != NULL && avail == 48);
   if (resolved && avail == 48)
      EXPECT(memcmp(resolved, src_bytes + 32, 48) == 0);
   if (ref)
      hk_cover_shadow_unref(ref);

   /* Negative cross-queue race check: another queue overwriting [128, 176)
    * while f.queue's writer_point=12 is NOT retired MUST permanently poison
    * with "cross_queue" (even for <= 256 B with inputs_ready == false)! */
   struct hk_queue fake_other_q = {0};
   struct recording r_xqueue;
   init_recording(&f, &r_xqueue);
   r_xqueue.cmd.vk.base.device = &f.dev.vk;
   r_xqueue.cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   util_dynarray_init(&r_xqueue.cmd.cover_copies, NULL);
   hk_cover_note_copy(&r_xqueue.cmd, &src_buf, &dst_buf, &region128_rec);
   pending = NULL;
   claimed = NULL;
   hk_cover_prepare_copies(&r_xqueue.cmd, 0, false, &pending, &claimed,
                           &fake_other_q);
   EXPECT(pending == NULL);
   hk_cover_finish_copies(pending, claimed, true, 1);
   EXPECT(hk_cover_input_miss(in_small) != NULL);
   note = hk_cover_copy_detail(&dst_mem, 128, 48);
   EXPECT(note.reason != NULL && !strcmp(note.reason, "cross_queue"));

   /* Contrast: when inputs_ready == true, a memory-backed copy at [256, 320)
    * publishes and resolves cleanly. */
   struct recording r2;
   init_recording(&f, &r2);
   r2.cmd.vk.base.device = &f.dev.vk;
   r2.cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   util_dynarray_init(&r2.cmd.cover_copies, NULL);
   const VkBufferCopy2 region256 = {
      .srcOffset = 16,
      .dstOffset = 256,
      .size = 64,
   };
   hk_cover_note_copy(&r2.cmd, &src_buf, &dst_buf, &region256);
   pending = NULL;
   claimed = NULL;
   hk_cover_prepare_copies(&r2.cmd, 0, true, &pending, &claimed, f.queue);
   CHECK(pending != NULL);
   EXPECT(pending->offset == 256 && pending->size == 64);
   hk_cover_finish_copies(pending, claimed, true, 13);

   const struct hk_cover_input in_copy_ok = {&dst_mem, 256, 64};
   avail = 0;
   why = NULL;
   ref = NULL;
   resolved = hk_cover_resolve_ref(in_copy_ok, &avail, order, &why, true, &ref);
   EXPECT(why == NULL && resolved != NULL && avail == 64);
   if (resolved && avail == 64)
      EXPECT(memcmp(resolved, src_bytes + 16, 64) == 0);
   if (ref)
      hk_cover_shadow_unref(ref);

   /* Cleanup shadows & dynarrays cleanly. */
   util_dynarray_foreach(&r.cmd.cover_copies, struct hk_cover_copy, copy)
      hk_cover_shadow_unref(copy->shadow);
   util_dynarray_fini(&r.cmd.cover_copies);
   util_dynarray_foreach(&r_rec.cmd.cover_copies, struct hk_cover_copy, copy)
      hk_cover_shadow_unref(copy->shadow);
   util_dynarray_fini(&r_rec.cmd.cover_copies);
   util_dynarray_foreach(&r_xqueue.cmd.cover_copies, struct hk_cover_copy, copy)
      hk_cover_shadow_unref(copy->shadow);
   util_dynarray_fini(&r_xqueue.cmd.cover_copies);
   util_dynarray_foreach(&r2.cmd.cover_copies, struct hk_cover_copy, copy)
      hk_cover_shadow_unref(copy->shadow);
   util_dynarray_fini(&r2.cmd.cover_copies);
   while (dst_mem.cover_shadows) {
      struct hk_cover_shadow *s = dst_mem.cover_shadows;
      dst_mem.cover_shadows = s->next;
      hk_cover_shadow_unref(s);
   }
   util_dynarray_fini(&dst_mem.cover_writes);
   util_dynarray_fini(&dst_mem.cover_retired_ranges);
   simple_mtx_destroy(&dst_mem.shader_reach.lock);
   simple_mtx_destroy(&src_mem.shader_reach.lock);
   vk_object_base_finish(&r_xqueue.cmd.vk.base);
   vk_object_base_finish(&r_rec.cmd.vk.base);
   vk_object_base_finish(&r2.cmd.vk.base);
   vk_object_base_finish(&r.cmd.vk.base);
   fixture_finish(&f);
}

static void
test_cross_queue_ext_wait_feedback_and_shadow(void)
{
   struct test_fixture f;
   fixture_init(&f);
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES;
   f.dev.host_qreset_enabled = true;
   f.queue->drm.ext_wait_syncobj = new_syncobj();

   /* Wrap the mock DRM syncobj type so hk_gpu_waits tracks private timelines. */
   f.pdev.syncobj_base_type = fake_syncobj_type;
   f.pdev.syncobj_base_type.init = dummy_sync_init;
   f.pdev.syncobj_base_type.signal = dummy_sync_signal;
   struct vk_sync_type wrapped_type = f.pdev.syncobj_base_type;
   hk_gpu_waits_wrap_type(&wrapped_type, &f.pdev.syncobj_base_type);
   f.pdev.syncobj_sync_type = wrapped_type;
   f.dev.gpu_waits.enabled = true;
   f.dev.gpu_waits.done_enabled = true;

   /* Create a 2nd independent queue (copy/upload queue) with a distinct
    * priority class so hk_queue_share() gives it its own driver_submit. */
   const VkDeviceQueueGlobalPriorityCreateInfoKHR low_prio = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
      .globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR,
   };
   const float prios[2] = {0.5f, 0.5f};
   const VkDeviceQueueCreateInfo qi2 = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .pNext = &low_prio,
      .queueFamilyIndex = 0,
      .queueCount = 2,
      .pQueuePriorities = prios,
   };
   CHECK(hk_queue_init(&f.dev, &qi2, 1) == VK_SUCCESS);
   struct hk_queue *q_copy = container_of(
      list_last_entry(&f.dev.vk.queues, struct vk_queue, link),
      struct hk_queue, vk);
   CHECK(q_copy != f.queue && q_copy->vk.driver_submit != NULL);
   q_copy->drm.id = 8;
   q_copy->drm.timeline_value = 20;
   q_copy->drm.signalled_value = 20;
   signal_point(q_copy->drm.syncobj, 20);
   q_copy->drm.ext_wait_syncobj = new_syncobj();
   CHECK(f.queue->drm.ext_wait_syncobj != 0 && q_copy->drm.ext_wait_syncobj != 0);

   struct vk_drm_syncobj tl_gfx, tl_copy, wsi_acq;
   struct vk_sync_wait w_wsi = init_wait(&wsi_acq, VK_SYNC_IS_SHAREABLE, 0);
   syncobjs[wsi_acq.syncobj].has_fence = true;

   struct vk_sync_wait w_tl_gfx = init_wait(&tl_gfx, VK_SYNC_IS_TIMELINE, 1);
   tl_gfx.base.type = &wrapped_type;
   CHECK(wrapped_type.init(&f.dev.vk, &tl_gfx.base, 0) == VK_SUCCESS);

   struct vk_sync_wait w_tl_copy = init_wait(&tl_copy, VK_SYNC_IS_TIMELINE, 1);
   tl_copy.base.type = &wrapped_type;
   CHECK(wrapped_type.init(&f.dev.vk, &tl_copy.base, 0) == VK_SUCCESS);

   struct recording r_work, r_cov;
   init_recording(&f, &r_work);
   hk_cmd_buffer_finalize_submit_flags(&r_work.cmd);
   init_recording(&f, &r_cov);
   r_cov.cs.cover_draw.depth = true;
   r_cov.cs.m5_continued_pass = true;
   hk_cmd_buffer_finalize_submit_flags(&r_cov.cmd);

   /* 1. q_gfx submits present blit waiting on unsignalled materialized
    *    wsi_acq and signalling tl_gfx = 1. */
   {
      struct vk_sync_signal sig_gfx = {.sync = &tl_gfx.base, .signal_value = 1};
      struct vk_queue_submit sub = {
         .command_buffer_count = 1,
         .command_buffers = r_work.cmds,
         .wait_count = 1,
         .waits = &w_wsi,
         .signal_count = 1,
         .signals = &sig_gfx,
      };
      submitting_queue = f.queue;
      CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub) == VK_SUCCESS);
      submitting_queue = NULL;
   }
   uint32_t ext_so = 0;
   uint64_t ext_pt = 0;
   EXPECT(hk_gpu_waits_get_ext_wait_source(&f.dev, &tl_gfx.base, 1, &ext_so,
                                           &ext_pt));
   EXPECT(ext_so == f.queue->drm.ext_wait_syncobj && ext_pt == 1);

   /* 2. q_copy submits waiting on tl_gfx = 1 BEFORE wsi_acq signals,
    *    signalling tl_copy = 1. Transitive ext-wait tracking MUST transfer
    *    q_gfx's wait-only syncobj (NOT tl_gfx's GPU timeline!) onto q_copy's
    *    ext_wait_syncobj and back tl_copy = 1 by q_copy->drm.ext_wait_syncobj. */
   {
      struct vk_sync_signal sig_copy = {.sync = &tl_copy.base, .signal_value = 1};
      struct vk_queue_submit sub = {
         .command_buffer_count = 1,
         .command_buffers = r_cov.cmds,
         .wait_count = 1,
         .waits = &w_tl_gfx,
         .signal_count = 1,
         .signals = &sig_copy,
      };
      submitting_queue = q_copy;
      CHECK(q_copy->vk.driver_submit(&q_copy->vk, &sub) == VK_SUCCESS);
      submitting_queue = NULL;
   }
   EXPECT(!seen_cover_ready);
   EXPECT(q_copy->drm.unsignalled_ext_wait_point == 1);
   EXPECT(q_copy->drm.unsignalled_uncovered_wait_point == 0);
   ext_so = 0;
   ext_pt = 0;
   EXPECT(hk_gpu_waits_get_ext_wait_source(&f.dev, &tl_copy.base, 1, &ext_so,
                                           &ext_pt));
   EXPECT(ext_so == q_copy->drm.ext_wait_syncobj && ext_pt == 1);

   /* 3. wsi_acq signals while BOTH q_gfx and q_copy GPU timelines are still
    *    unretired on GPU: both ext_wait_syncobj points signal, IMMEDIATELY
    *    breaking the cross-queue taint feedback loop! */
   syncobjs[wsi_acq.syncobj].fence_signalled = true;
   signal_point(f.queue->drm.ext_wait_syncobj, 1);
   signal_point(q_copy->drm.ext_wait_syncobj, 1);
   EXPECT(hk_gpu_waits_is_gpu_submitted(&f.dev, &tl_gfx.base, 1));
   EXPECT(hk_gpu_waits_is_gpu_submitted(&f.dev, &tl_copy.base, 1));

   /* 4. Next frame: q_copy submits waiting on tl_gfx = 1 (still unretired on
    *    GPU!) and signals tl_copy = 2 -> cover_inputs_ready MUST be TRUE! */
   {
      struct vk_sync_signal sig_copy2 = {.sync = &tl_copy.base, .signal_value = 2};
      struct vk_queue_submit sub = {
         .command_buffer_count = 1,
         .command_buffers = r_cov.cmds,
         .wait_count = 1,
         .waits = &w_tl_gfx,
         .signal_count = 1,
         .signals = &sig_copy2,
      };
      submitting_queue = q_copy;
      CHECK(q_copy->vk.driver_submit(&q_copy->vk, &sub) == VK_SUCCESS);
      submitting_queue = NULL;
   }
   EXPECT(seen_known_internal);
   EXPECT(seen_cover_ready);
   const uint64_t q_copy_pt2 = q_copy->drm.timeline_value;

   /* 5. q_gfx submits depth pass waiting on tl_copy = 2 (VERTEX_INPUT_BIT)
    *    while q_copy is STILL unretired on GPU -> cover_inputs_ready == TRUE
    *    and collect_ordered_points yields (q_copy, draw_point == q_copy_pt2). */
   w_tl_copy.wait_value = 2;
   w_tl_copy.stage_mask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
   struct hk_cover_wait_points collected = {0};
   hk_gpu_waits_collect_ordered_points(&f.dev, 1, &w_tl_copy, &collected);
   EXPECT(collected.count == 1 && collected.entries[0].queue == q_copy &&
          collected.entries[0].draw_point == q_copy_pt2 &&
          collected.entries[0].copy_point == 0);
   CHECK(submit_recording_on(f.queue, &r_cov, 1, &w_tl_copy) == VK_SUCCESS);
   EXPECT(seen_known_internal);
   EXPECT(seen_cover_ready);

   /* 6. Negative check: an uncovered external wait on q_gfx (ext_wait_syncobj
    *    == 0) signalling tl_gfx = 2 MUST keep q_copy blocked until tl_gfx = 2
    *    itself retires on GPU. */
   f.queue->drm.ext_wait_syncobj = 0;
   struct vk_drm_syncobj uncov_bin;
   struct vk_sync_wait w_uncov = init_wait(&uncov_bin, VK_SYNC_IS_SHAREABLE, 0);
   syncobjs[uncov_bin.syncobj].has_fence = true;
   {
      struct vk_sync_signal sig_gfx2 = {.sync = &tl_gfx.base, .signal_value = 2};
      struct vk_queue_submit sub = {
         .command_buffer_count = 1,
         .command_buffers = r_work.cmds,
         .wait_count = 1,
         .waits = &w_uncov,
         .signal_count = 1,
         .signals = &sig_gfx2,
      };
      submitting_queue = f.queue;
      CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub) == VK_SUCCESS);
      submitting_queue = NULL;
   }
   w_tl_gfx.wait_value = 2;
   EXPECT(!hk_gpu_waits_get_ext_wait_source(&f.dev, &tl_gfx.base, 2, &ext_so,
                                            &ext_pt));
   CHECK(submit_recording_on(q_copy, &r_cov, 1, &w_tl_gfx) == VK_SUCCESS);
   EXPECT(!seen_known_internal);
   EXPECT(!seen_cover_ready);

   vk_object_base_finish(&r_cov.cmd.vk.base);
   vk_object_base_finish(&r_work.cmd.vk.base);
   hk_queue_finish(&f.dev, q_copy);
   fixture_finish(&f);
}

int
main(void)
{
   static const struct {
      const char *name;
      void (*run)(void);
   } tests[] = {
      {"timeline waits", test_timeline_waits},
      {"binary waits", test_binary_waits},
      {"mixed waits", test_mixed_waits},
      {"unknown waits", test_unknown_waits},
      {"submit with a materialized wait", test_submit_materialized_wait},
      {"empty submit with a materialized wait",
       test_submit_materialized_empty_wait},
      {"submit with an unmaterialized wait", test_submit_unmaterialized_wait},
      {"submit with a host event wait", test_submit_host_event_wait},
      {"single-pass wait classification and cache",
       test_submit_wait_classification_single_pass_and_cache},
      {"cover consumers gate unsignalled wait scan",
       test_cover_consumers_gates_unsignalled_wait_scan},
      {"sparse clear wait", test_sparse_clear_wait},
      {"agx2 sparse_sites unmaterialized wait",
       test_agx2_sparse_sites_unmaterialized_wait},
      {"cross-queue non-GPU wait isolation",
       test_cross_queue_non_gpu_wait_isolation},
      {"cover prepare inline update exemption",
       test_cover_prepare_inline_update_exemption},
      {"cross-queue ext-wait feedback and shadow",
       test_cross_queue_ext_wait_feedback_and_shadow},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(tests); i++) {
      const unsigned before = failures;
      tests[i].run();
      printf("%s: %s\n", tests[i].name, failures == before ? "PASS" : "FAIL");
      fflush(stdout);
   }
   return failures ? 1 : 0;
}
