/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that queue_submit_recordings() reserves its sync storage during
 * preflight (before DRM queue replacement or synchronization state changes)
 * so host OOM on >28 waits stays retryable, and that split submissions reuse
 * that storage for per-chunk pinned completion syncobjs without allocating.
 *
 * The same recorded submissions show what a compute command without a launch
 * carries on G18, whose kernel can refuse one that does not describe itself.
 */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include "c11/threads.h"

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device_aurora.h"
#include "drm-uapi/asahi_drm.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_gpu_waits.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_pack.h"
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
         fail_all_mallocs = false;                                             \
         fail_malloc_size = 0;                                                 \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

void *__real_malloc(size_t size);
void *__wrap_malloc(size_t size);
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

static size_t fail_malloc_size;
static unsigned fail_malloc_hits;
static bool fail_all_mallocs;
static unsigned fail_all_malloc_hits;

void *
__wrap_malloc(size_t size)
{
   if (fail_all_mallocs) {
      fail_all_malloc_hits++;
      return NULL;
   }
   if (fail_malloc_size && size == fail_malloc_size) {
      fail_malloc_hits++;
      return NULL;
   }
   return __real_malloc(size);
}

static struct {
   struct agx_bo bo;
   struct agx_va va;
} fake_bos[32];
static unsigned num_fake_bos;
static uint64_t fake_next_va;
static bool fail_bo_create;
static unsigned fail_bo_create_hits;

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   (void)label;
   if (fail_bo_create) {
      fail_bo_create_hits++;
      return NULL;
   }
   CHECK(num_fake_bos < ARRAY_SIZE(fake_bos));
   unsigned i = num_fake_bos++;
   size = ALIGN_POT(MAX2(size, 4096), 4096);
   const uint64_t align = MAX2((uint64_t)alignment, UINT64_C(0x100000));
   if (!fake_next_va)
      fake_next_va = dev->shader_base + UINT64_C(0x100000);
   uint64_t addr = ALIGN_POT(fake_next_va, align);
   fake_next_va = addr + ALIGN_POT(size, UINT64_C(0x100000));
   void *map = NULL;
   CHECK(posix_memalign(&map, 4096, size) == 0);
   memset(map, 0, size);
   fake_bos[i].va = (struct agx_va){
      .addr = addr,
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

static uint32_t next_syncobj = 1000;
static unsigned syncobj_creates;
static unsigned syncobj_destroys;
static unsigned arm_oom_at_syncobj_create;
static bool fail_next_syncobj_create;
static uint32_t created_syncobjs[16];
static unsigned created_syncobj_count;

int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   (void)fd;
   (void)flags;
   if (fail_next_syncobj_create) {
      fail_next_syncobj_create = false;
      return -ENOMEM;
   }
   uint32_t h = next_syncobj++;
   *handle = h;
   syncobj_creates++;
   if (created_syncobj_count < ARRAY_SIZE(created_syncobjs))
      created_syncobjs[created_syncobj_count++] = h;
   if (arm_oom_at_syncobj_create && syncobj_creates == arm_oom_at_syncobj_create)
      fail_all_mallocs = true;
   return 0;
}

int
__wrap_drmSyncobjDestroy(int fd, uint32_t handle)
{
   (void)fd;
   (void)handle;
   syncobj_destroys++;
   return 0;
}

int
__wrap_drmSyncobjTimelineSignal(int fd, const uint32_t *handles,
                                uint64_t *points, uint32_t handle_count)
{
   (void)fd;
   (void)handles;
   (void)points;
   (void)handle_count;
   return 0;
}

static int mock_timeline_wait_ret;
static unsigned timeline_wait_calls;
static uint32_t last_timeline_wait_handle;
static uint64_t last_timeline_wait_point;
static int (*mock_timeline_wait_hook)(uint32_t handle, uint64_t point,
                                      unsigned flags, void *ctx);
static void *mock_timeline_wait_ctx;

int
__wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   (void)fd;
   (void)timeout_nsec;
   (void)first_signaled;
   timeline_wait_calls++;
   if (num_handles > 0) {
      if (handles)
         last_timeline_wait_handle = handles[0];
      if (points)
         last_timeline_wait_point = points[0];
   }
   if (mock_timeline_wait_hook && num_handles > 0 && handles && points)
      return mock_timeline_wait_hook(handles[0], points[0], flags,
                                     mock_timeline_wait_ctx);
   return mock_timeline_wait_ret;
}

struct recorded_transfer {
   uint32_t dst_handle;
   uint64_t dst_point;
   uint32_t src_handle;
   uint64_t src_point;
};
static struct recorded_transfer recorded_transfers[32];
static unsigned recorded_transfer_count;

int
__wrap_drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                          uint32_t src_handle, uint64_t src_point,
                          uint32_t flags)
{
   (void)fd;
   (void)flags;
   if (recorded_transfer_count < ARRAY_SIZE(recorded_transfers)) {
      recorded_transfers[recorded_transfer_count++] =
         (struct recorded_transfer){
            .dst_handle = dst_handle,
            .dst_point = dst_point,
            .src_handle = src_handle,
            .src_point = src_point,
         };
   }
   return 0;
}

static uint64_t mock_syncobj_query_point;
static uint32_t mock_syncobj_query_alt_handle;
static uint64_t mock_syncobj_query_alt_point;

int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t handle_count)
{
   (void)fd;
   for (uint32_t i = 0; i < handle_count; i++) {
      if (mock_syncobj_query_alt_handle &&
          handles[i] == mock_syncobj_query_alt_handle)
         points[i] = mock_syncobj_query_alt_point;
      else
         points[i] = mock_syncobj_query_point;
   }
   return 0;
}

int
__wrap_drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                        uint32_t handle_count, uint32_t flags)
{
   (void)fd;
   (void)flags;
   for (uint32_t i = 0; i < handle_count; i++) {
      if (mock_syncobj_query_alt_handle &&
          handles[i] == mock_syncobj_query_alt_handle)
         points[i] = mock_syncobj_query_alt_point;
      else
         points[i] = mock_syncobj_query_point;
   }
   return 0;
}

int
__wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                      int64_t timeout_nsec, unsigned flags,
                      uint32_t *first_signaled)
{
   (void)fd;
   (void)handles;
   (void)num_handles;
   (void)timeout_nsec;
   (void)flags;
   (void)first_signaled;
   return -ETIME;
}

static void *VKAPI_CALL
test_vk_alloc(void *user_data, size_t size, size_t alignment,
              VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   return __real_malloc(size);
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

struct recorded_submit {
   uint32_t queue_id;
   uint32_t in_sync_count;
   uint32_t out_sync_count;
   uint32_t cmdbuf_size;
   uint8_t cmdbuf[1024];
   struct drm_asahi_sync syncs[64];
};

static struct recorded_submit recorded[16];
static unsigned recorded_count;
static unsigned bo_bind_calls;
static unsigned queue_create_calls;
static unsigned queue_destroy_calls;
static uint32_t next_queue_id = 50;
static int mock_submit_err;

static int
mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   bo_bind_calls++;
   return 0;
}

static int
mock_ioctl(struct agx_device *dev, unsigned request, void *arg)
{
   (void)dev;
   const unsigned nr = _IOC_NR(request);
   if (nr == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_CREATE) {
      queue_create_calls++;
      ((struct drm_asahi_queue_create *)arg)->queue_id = next_queue_id++;
      return 0;
   }
   if (nr == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_DESTROY) {
      queue_destroy_calls++;
      return 0;
   }
   CHECK(false && "unexpected drm ioctl");
   return -EINVAL;
}

/* Insert an internal command buffer before the application one. Exercise
 * the real queue submission, completion and reset paths with different
 * application and effective command lists, without constructing an image. */
static struct hk_cmd_buffer *prep_cmd;

VkResult __real_hk_g17p_storage_submit_prepare(
   struct hk_device *, struct hk_queue *, struct vk_queue_submit *,
   struct hk_g17p_storage_submit_ctx *, struct vk_queue_submit **);
VkResult __wrap_hk_g17p_storage_submit_prepare(
   struct hk_device *, struct hk_queue *, struct vk_queue_submit *,
   struct hk_g17p_storage_submit_ctx *, struct vk_queue_submit **);

VkResult
__wrap_hk_g17p_storage_submit_prepare(
   struct hk_device *dev, struct hk_queue *queue, struct vk_queue_submit *submit,
   struct hk_g17p_storage_submit_ctx *ctx, struct vk_queue_submit **effective)
{
   VkResult result = __real_hk_g17p_storage_submit_prepare(
      dev, queue, submit, ctx, effective);
   if (result != VK_SUCCESS || !prep_cmd)
      return result;

   CHECK(*effective == submit && submit->command_buffer_count == 1);
   ctx->inline_cbs[0] = &prep_cmd->vk;
   ctx->inline_cbs[1] = submit->command_buffers[0];
   ctx->effective_storage = *submit;
   ctx->effective_storage.command_buffers = ctx->inline_cbs;
   ctx->effective_storage.command_buffer_count = 2;
   *effective = &ctx->effective_storage;
   return VK_SUCCESS;
}

static struct hk_cmd_buffer *rerecord;
static struct hk_cmd_bo replacement;

/* The completion signal may reach a client before the submit ioctl
 * returns to the worker. Re-record the same handle in that interval. */
static int
rerecord_after_signal(void *data)
{
   struct hk_cmd_buffer *cmd = data;
   VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   hk_cmd_buffer_ops.reset(&cmd->vk, 0);
   CHECK(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(cmd), &info) ==
         VK_SUCCESS);
   list_addtail(&replacement.link, &cmd->uploader.main.bos);
   return 0;
}

static int
mock_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
            struct agx_submit_virt *virt)
{
   (void)dev;
   (void)virt;
   if (mock_submit_err) {
      errno = mock_submit_err;
      return -1;
   }
   CHECK(recorded_count < ARRAY_SIZE(recorded));
   struct recorded_submit *r = &recorded[recorded_count++];
   memset(r, 0, sizeof(*r));
   r->queue_id = submit->queue_id;
   r->in_sync_count = submit->in_sync_count;
   r->out_sync_count = submit->out_sync_count;
   r->cmdbuf_size = submit->cmdbuf_size;
   if (submit->cmdbuf_size <= sizeof(r->cmdbuf)) {
      memcpy(r->cmdbuf, (const void *)(uintptr_t)submit->cmdbuf,
             submit->cmdbuf_size);
   }
   const unsigned total = submit->in_sync_count + submit->out_sync_count;
   CHECK(total <= ARRAY_SIZE(r->syncs));
   if (total) {
      memcpy(r->syncs, (const void *)(uintptr_t)submit->syncs,
             total * sizeof(struct drm_asahi_sync));
   }
   if (rerecord) {
      thrd_t client;
      CHECK(thrd_create(&client, rerecord_after_signal, rerecord) ==
            thrd_success);
      CHECK(thrd_join(client, NULL) == thrd_success);
   }
   return 0;
}

static const struct vk_sync_type fake_syncobj_type = {
   .size = sizeof(struct vk_drm_syncobj),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .finish = vk_drm_syncobj_finish,
};

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo oq_bo;
   struct agx_va oq_va;
   struct hk_queue *queue;
};

static void
fixture_init_opts(struct test_fixture *f, enum agx_chip chip, uint64_t features,
                  bool sparse_binding, struct agx_aurora_v2_state *aurora_v2)
{
   memset(f, 0, sizeof(*f));
   num_fake_bos = 0;
   fake_next_va = 0;
   fail_bo_create = false;
   fail_bo_create_hits = 0;
   timeline_wait_calls = 0;
   last_timeline_wait_handle = 0;
   last_timeline_wait_point = 0;
   mock_timeline_wait_hook = NULL;
   mock_timeline_wait_ctx = NULL;
   recorded_transfer_count = 0;
   mock_syncobj_query_point = 0;
   mock_syncobj_query_alt_handle = 0;
   mock_syncobj_query_alt_point = 0;
   recorded_count = 0;
   bo_bind_calls = 0;
   queue_create_calls = 0;
   queue_destroy_calls = 0;
   next_queue_id = 50;
   next_syncobj = 1000;
   syncobj_creates = 0;
   syncobj_destroys = 0;
   created_syncobj_count = 0;
   arm_oom_at_syncobj_create = 0;
   fail_malloc_size = 0;
   fail_malloc_hits = 0;
   fail_all_mallocs = false;
   fail_all_malloc_hits = 0;

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = test_allocator;
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.queue_family_count = 1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = test_allocator;
   f->dev.vk.enabled_features.sparseBinding = sparse_binding;
   list_inithead(&f->dev.vk.queues);
   f->dev.dev.chip = chip;
   f->dev.dev.fd = -1;
   f->dev.dev.aurora_v2 = aurora_v2;
   f->dev.dev.shader_base = UINT64_C(0x10000000);
   f->oq_va = (struct agx_va){.addr = UINT64_C(0x40000000), .size_B = 4096};
   f->oq_bo = (struct agx_bo){.dev = &f->dev.dev, .va = &f->oq_va, .size = 4096, .refcnt = 1};
   f->dev.occlusion_queries.bo = &f->oq_bo;
   f->dev.gen1_rq_ift = &f->oq_bo;
   f->dev.dev.params.features = features;
   f->dev.dev.params.max_commands_per_submission = 64;
   f->dev.dev.params.max_attachments = 16;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.dev.params.num_cores_per_cluster = 10;
   f->dev.dev.ops.simple_ioctl = mock_ioctl;
   f->dev.dev.ops.submit = mock_submit;
   f->dev.dev.ops.bo_bind = mock_bo_bind;
   f->dev.dev.debug = 0;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.gpu_waits.lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

   float prio = 0.5f;
   VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   CHECK(hk_queue_init(&f->dev, &qi, 0) == VK_SUCCESS);
   f->queue = container_of(list_first_entry(&f->dev.vk.queues, struct vk_queue,
                                            link),
                           struct hk_queue, vk);
   /* Queue starts with an already-admitted kernel queue. */
   f->queue->drm.id = 7;
   f->queue->drm.render_rq = 0;
   f->queue->drm.timeline_value = 10;
   f->queue->sync.submitted[HK_SYNC_VDM] = 5;
   f->queue->sync.submitted[HK_SYNC_CDM] = 3;
   f->queue->gpu_wait_generation = 4;
}

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, uint64_t features)
{
   fixture_init_opts(f, chip, features, false, NULL);
}

static void
fixture_finish(struct test_fixture *f)
{
   fail_all_mallocs = false;
   fail_malloc_size = 0;
   hk_queue_finish(&f->dev, f->queue);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.cmd_pending_lock);
   simple_mtx_destroy(&f->dev.gpu_waits.lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->inst.vk.base);
}

static void
init_vdm_cmd(struct hk_device *dev, struct vk_command_pool *pool,
             struct hk_cmd_buffer *cmd, struct hk_cs *cs, bool frag_rq)
{
   memset(cmd, 0, sizeof(*cmd));
   memset(cs, 0, sizeof(*cs));
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = pool;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   list_inithead(&cmd->control_streams);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->alias_link);
   list_inithead(&cmd->uploader.main.bos);
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x10000);
   cs->stats.cmds = 1;
   cs->gen1_native_fragment_rq = frag_rq;
   cs->sync.kind = HK_SYNC_GFX;
   list_addtail(&cs->node, &cmd->control_streams);
}

static void
init_packable_cdm_cmd(struct hk_device *dev, struct vk_command_pool *pool,
                      struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                      uint8_t *stream_buf, size_t stream_buf_size)
{
   memset(cmd, 0, sizeof(*cmd));
   memset(cs, 0, sizeof(*cs));
   memset(stream_buf, 0, stream_buf_size);
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = pool;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   list_inithead(&cmd->control_streams);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->alias_link);
   list_inithead(&cmd->uploader.main.bos);

   uint8_t terminate[HK_PACK_CDM_TERMINATE_MAX];
   const size_t terminate_size =
      hk_pack_cdm_terminate(dev->dev.chip, terminate);
   CHECK(terminate_size > 0 && terminate_size <= sizeof(terminate));
   const size_t body = 64;
   CHECK(body + terminate_size + HK_CS_SPACE_PADDING <= stream_buf_size);
   memcpy(stream_buf + body, terminate, terminate_size);

   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->addr = UINT64_C(0x30000000);
   cs->start = stream_buf;
   cs->current = stream_buf + body + terminate_size;
   cs->end = (uint8_t *)cs->current + HK_CS_SPACE_PADDING;
   if (agx_chip_g17_m5(dev->dev.chip)) {
      cs->visible_completion = true;
      cs->strong_flush_end = cs->memory_flush_end = stream_buf + body;
   } else {
      cs->weak_barrier_end = stream_buf + body;
   }
   cs->stats.cmds = 1;
   cs->stats.calls = 1;
   cs->pack_dispatches = 1;
   cs->pack_threads = 64;
   cs->pack_static_work = 64 * 16;
   cs->sync.kind = HK_SYNC_COMPUTE;
   list_addtail(&cs->node, &cmd->control_streams);
}

static void
test_preflight_sync_oom_preserves_retryable_state(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS);
   /* Enable render ray-query queue replacement so we prove the sync-array
    * allocation happens BEFORE hk_queue_ensure_drm_for_submit() can replace
    * the kernel queue or reset queue->sync ordering state. */
   f.dev.gen1_native_rq = true;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   init_vdm_cmd(&f.dev, &pool, &cmd, &cs, true);

   /* 29 waits + 0 signals -> sync_cap = 29 + 0 + 4 = 33 > 32 (heap path). */
   enum { WAIT_COUNT = 29 };
   struct vk_drm_syncobj wait_syncobjs[WAIT_COUNT];
   struct vk_sync_wait waits[WAIT_COUNT];
   for (unsigned i = 0; i < WAIT_COUNT; i++) {
      memset(&wait_syncobjs[i], 0, sizeof(wait_syncobjs[i]));
      wait_syncobjs[i].base.type = &fake_syncobj_type;
      wait_syncobjs[i].syncobj = 200 + i;
      waits[i] = (struct vk_sync_wait){
         .sync = &wait_syncobjs[i].base,
         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }

   struct vk_command_buffer *cmds[1] = {&cmd.vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cmds,
      .wait_count = WAIT_COUNT,
      .waits = waits,
      .signal_count = 0,
      .signals = NULL,
   };

   /* Inject OOM specifically on the 33-entry sync heap allocation. */
   fail_malloc_size = (WAIT_COUNT + 4) * sizeof(struct drm_asahi_sync);
   VkResult res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   CHECK(fail_malloc_hits == 1);
   CHECK(res == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));

   /* Neither DRM queue replacement nor sync/timeline state may have changed. */
   CHECK(queue_create_calls == 0);
   CHECK(queue_destroy_calls == 0);
   CHECK(recorded_count == 0);
   CHECK(f.queue->drm.id == 7);
   CHECK(f.queue->drm.render_rq == 0);
   CHECK(f.queue->drm.timeline_value == 10);
   CHECK(f.queue->sync.submitted[HK_SYNC_VDM] == 5);
   CHECK(f.queue->sync.submitted[HK_SYNC_CDM] == 3);
   CHECK(f.queue->gpu_wait_generation == 4);

   /* Clearing OOM lets the exact same submission retry and succeed cleanly. */
   fail_malloc_size = 0;
   res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   CHECK(res == VK_SUCCESS);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
   CHECK(queue_destroy_calls == 1);
   CHECK(queue_create_calls == 1);
   CHECK(f.queue->drm.id == 50);
   CHECK(f.queue->drm.render_rq == HK_RENDER_RQ_FRAGMENT);
   CHECK(f.queue->drm.timeline_value == 11);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].queue_id == 50);
   /* 1 own-timeline wait for replaced queue (point 10) + 29 app waits. */
   CHECK(recorded[0].in_sync_count == WAIT_COUNT + 1);
   CHECK(recorded[0].syncs[0].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
   CHECK(recorded[0].syncs[0].handle == f.queue->drm.syncobj);
   CHECK(recorded[0].syncs[0].timeline_value == 10);
   for (unsigned i = 0; i < WAIT_COUNT; i++) {
      CHECK(recorded[0].syncs[1 + i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(recorded[0].syncs[1 + i].handle == 200 + i);
   }
   CHECK(recorded[0].out_sync_count == 1);
   CHECK(recorded[0].syncs[WAIT_COUNT + 1].handle == f.queue->drm.syncobj);
   CHECK(recorded[0].syncs[WAIT_COUNT + 1].timeline_value == 11);

   vk_object_base_finish(&cmd.vk.base);
   fixture_finish(&f);
   printf("preflight sync OOM (29 waits, 0 signals): PASS\n");
}

static void
run_split_submit_case(const char *name, enum agx_chip chip, uint64_t features,
                      bool expect_per_cmd_in, bool expect_chunk_timelines)
{
   struct test_fixture f;
   fixture_init(&f, chip, features);
   /* Force 1 command per ioctl so a 3-command submission splits into 3 chunks
    * through queue_submit_looped() with pending != NULL. */
   f.dev.submit_batch_size = 1;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cb[4];
   struct hk_cs cs[4];
   uint8_t cdm_buf[2][4096];
   /* CB0 + CB1 pack into 1 packed compute command (allocating a packet BO in
    * extra_bos so hk_cmd_pending_begin pins it across all 3 chunks); CB2 and
    * CB3 are VDM commands, yielding 3 total commands -> 3 chunks. */
   init_packable_cdm_cmd(&f.dev, &pool, &cb[0], &cs[0], cdm_buf[0],
                         sizeof(cdm_buf[0]));
   init_packable_cdm_cmd(&f.dev, &pool, &cb[1], &cs[1], cdm_buf[1],
                         sizeof(cdm_buf[1]));
   init_vdm_cmd(&f.dev, &pool, &cb[2], &cs[2], false);
   init_vdm_cmd(&f.dev, &pool, &cb[3], &cs[3], false);

   enum { WAIT_COUNT = 29, SIGNAL_COUNT = 2 };
   struct vk_drm_syncobj wait_syncobjs[WAIT_COUNT];
   struct vk_sync_wait waits[WAIT_COUNT];
   for (unsigned i = 0; i < WAIT_COUNT; i++) {
      memset(&wait_syncobjs[i], 0, sizeof(wait_syncobjs[i]));
      wait_syncobjs[i].base.type = &fake_syncobj_type;
      wait_syncobjs[i].syncobj = 200 + i;
      waits[i] = (struct vk_sync_wait){
         .sync = &wait_syncobjs[i].base,
         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }
   struct vk_drm_syncobj sig_syncobjs[SIGNAL_COUNT];
   struct vk_sync_signal signals[SIGNAL_COUNT];
   for (unsigned i = 0; i < SIGNAL_COUNT; i++) {
      memset(&sig_syncobjs[i], 0, sizeof(sig_syncobjs[i]));
      sig_syncobjs[i].base.type = &fake_syncobj_type;
      sig_syncobjs[i].syncobj = 300 + i;
      signals[i] = (struct vk_sync_signal){
         .sync = &sig_syncobjs[i].base,
         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }

   struct vk_command_buffer *cmds[4] = {&cb[0].vk, &cb[1].vk, &cb[2].vk,
                                        &cb[3].vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 4,
      .command_buffers = cmds,
      .wait_count = WAIT_COUNT,
      .waits = waits,
      .signal_count = SIGNAL_COUNT,
      .signals = signals,
   };

   /* hk_queue_init() created 1 syncobj (queue->drm.syncobj). Next 3 creates
    * are the 3 chunk completion syncobjs in hk_cmd_pending_begin(). Right
    * after the 3rd chunk syncobj is created, forbid ALL mallocs for the
    * entire duration of command emission and all 3 split submit ioctls! */
   const unsigned pre_creates = syncobj_creates;
   arm_oom_at_syncobj_create = pre_creates + 3;

   VkResult res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   fail_all_mallocs = false;
   arm_oom_at_syncobj_create = 0;

   CHECK(res == VK_SUCCESS);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
   CHECK(fail_all_malloc_hits == 0);
   CHECK(syncobj_creates == pre_creates + 3);
   CHECK(recorded_count == 3);

   const uint32_t pending_handles[3] = {
      created_syncobjs[pre_creates + 0],
      created_syncobjs[pre_creates + 1],
      created_syncobjs[pre_creates + 2],
   };

   const unsigned expected_kernel_signals =
      expect_chunk_timelines ? 0 : SIGNAL_COUNT;

   for (unsigned c = 0; c < 3; c++) {
      const bool first = c == 0;
      const bool last = c == 2;
      const bool has_in = first || expect_per_cmd_in;
      const bool has_out = last || expect_chunk_timelines;
      const struct recorded_submit *r = &recorded[c];

      const unsigned exp_in = has_in ? WAIT_COUNT : 0;
      const unsigned exp_out =
         (has_out ? expected_kernel_signals + 1 : 0) + 1;
      CHECK(r->in_sync_count == exp_in);
      CHECK(r->out_sync_count == exp_out);

      for (unsigned i = 0; i < exp_in; i++) {
         CHECK(r->syncs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
         CHECK(r->syncs[i].handle == 200 + i);
      }

      unsigned out_off = exp_in;
      if (has_out) {
         for (unsigned i = 0; i < expected_kernel_signals; i++) {
            CHECK(r->syncs[out_off + i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
            CHECK(r->syncs[out_off + i].handle == 300 + i);
         }
         const struct drm_asahi_sync *qsig =
            &r->syncs[out_off + expected_kernel_signals];
         CHECK(qsig->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
         CHECK(qsig->handle == f.queue->drm.syncobj);
         CHECK(qsig->timeline_value ==
               (expect_chunk_timelines ? 10 + 1 + c : 11));
         out_off += expected_kernel_signals + 1;
      }

      const struct drm_asahi_sync *psig = &r->syncs[out_off];
      CHECK(psig->sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(psig->handle == pending_handles[c]);
   }

   CHECK(f.queue->drm.timeline_value == (expect_chunk_timelines ? 13 : 11));

   for (unsigned i = 0; i < 4; i++)
      vk_object_base_finish(&cb[i].vk.base);
   fixture_finish(&f);
   printf("split submit sync reuse (%s): PASS\n", name);
}

static void
test_submit_refusal_restores_sync_state(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17S,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                   DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED);

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cb;
   struct hk_cs cs;
   init_vdm_cmd(&f.dev, &pool, &cb, &cs, false);

   struct vk_command_buffer *cmd = &cb.vk;
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = &cmd,
   };

   /* First submit succeeds so sync rings and ordinals are non-empty. */
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &submit) == VK_SUCCESS);
   CHECK(f.queue->sync.undo == NULL);
   CHECK(f.queue->sync.submitted[HK_SYNC_VDM] == 6);
   CHECK(f.queue->drm.timeline_value == 11);

   struct hk_sync_queue before;
   memcpy(&before, &f.queue->sync, sizeof(before));

   /* Refused submit (ENOMEM) with SUBMIT_REFUSAL_UNTOUCHED rolls back
    * queue->sync byte-for-byte without losing the device. */
   mock_submit_err = ENOMEM;
   mock_timeline_wait_ret = -ETIME;
   VkResult res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   mock_submit_err = 0;
   mock_timeline_wait_ret = 0;

   CHECK(res == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
   CHECK(f.queue->sync.undo == NULL);
   CHECK(f.queue->drm.timeline_value == 11);
   CHECK(memcmp(&f.queue->sync, &before, sizeof(before)) == 0);

   /* Retry succeeds and advances ordinals cleanly from the restored state. */
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &submit) == VK_SUCCESS);
   CHECK(f.queue->sync.undo == NULL);
   CHECK(f.queue->sync.submitted[HK_SYNC_VDM] == 7);
   CHECK(f.queue->drm.timeline_value == 12);

   vk_object_base_finish(&cb.vk.base);
   fixture_finish(&f);
   printf("submit refusal restores sync state: PASS\n");
}

static VkResult
fake_check_status(struct vk_device *vk_dev)
{
   return vk_device_is_lost_no_report(vk_dev) ? VK_ERROR_DEVICE_LOST
                                              : VK_SUCCESS;
}

static void
test_preflight_scratch_oom_preserves_retryable_state(bool use_summary)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G13G,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS);
   f.dev.dev.params.num_clusters_total = 1;
   f.dev.dev.params.num_cores_per_cluster = 1;
   f.dev.dev.params.core_masks[0] = 1;
   f.dev.dev.debug = AGX_DBG_SYNC;
   f.dev.vk.check_status = fake_check_status;

   struct agx_precompiled_shader helper = {.ptr = UINT64_C(0x2000)};
   f.dev.bg_eot.precomp[LIBAGX_HELPER] = &helper;

   simple_mtx_init(&f.dev.scratch.lock, mtx_plain);
   agx_scratch_init(&f.dev.dev, &f.dev.scratch.vs);
   agx_scratch_init(&f.dev.dev, &f.dev.scratch.fs);
   agx_scratch_init(&f.dev.dev, &f.dev.scratch.cs);
   f.dev.scratch.vs.defer_free = true;
   f.dev.scratch.fs.defer_free = true;
   f.dev.scratch.cs.defer_free = true;

   /* Populate all three AGX2 scratch stages, then idle-trim them away so the
    * next spilling submission must re-materialize during preflight. */
   CHECK(hk_device_alloc_scratch(&f.dev, MESA_SHADER_VERTEX, 8));
   CHECK(hk_device_alloc_scratch(&f.dev, MESA_SHADER_FRAGMENT, 8));
   CHECK(hk_device_alloc_scratch(&f.dev, MESA_SHADER_COMPUTE, 8));
   CHECK(hk_device_trim_scratch_idle(&f.dev, 1, 0) > 0);
   CHECK(!f.dev.scratch.vs.buf && !f.dev.scratch.fs.buf && !f.dev.scratch.cs.buf);

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer vdm_cmd, cdm_cmd;
   struct hk_cs vdm_cs, cdm_cs;
   uint8_t cdm_buf[8192];
   init_vdm_cmd(&f.dev, &pool, &vdm_cmd, &vdm_cs, false);
   init_packable_cdm_cmd(&f.dev, &pool, &cdm_cmd, &cdm_cs, cdm_buf, sizeof(cdm_buf));
   vdm_cs.cr.zls_width = 64;
   vdm_cs.cr.zls_height = 64;
   vdm_cs.scratch.vs.main = true;
   vdm_cs.scratch.fs.main = true;
   cdm_cs.scratch.cs.main = true;
   if (use_summary) {
      hk_cmd_buffer_finalize_submit_flags(&vdm_cmd);
      hk_cmd_buffer_finalize_submit_flags(&cdm_cmd);
      CHECK((vdm_cmd.submit_flags & HK_CMD_SUBMIT_FLAGS_VALID) != 0);
      CHECK(vdm_cmd.submit_summary.has_vs_scratch);
      CHECK(vdm_cmd.submit_summary.has_fs_scratch);
      CHECK((cdm_cmd.submit_flags & HK_CMD_SUBMIT_FLAGS_VALID) != 0);
      CHECK(cdm_cmd.submit_summary.has_cs_scratch);
   }

   struct vk_command_buffer *cmds[2] = {&vdm_cmd.vk, &cdm_cmd.vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 2,
      .command_buffers = cmds,
   };

   /* Inject BO allocation OOM during preflight scratch re-materialization. */
   fail_bo_create = true;
   VkResult res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   CHECK(fail_bo_create_hits > 0);
   CHECK(res == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));

   /* Queue, timeline, and sync state must remain untouched; under AGX_DBG_SYNC
    * the wait must target the already-submitted point (10), never 11. */
   CHECK(recorded_count == 0);
   CHECK(queue_create_calls == 0);
   CHECK(queue_destroy_calls == 0);
   CHECK(f.queue->drm.timeline_value == 10);
   CHECK(timeline_wait_calls == 1);
   CHECK(last_timeline_wait_point == 10);
   CHECK(f.queue->sync.submitted[HK_SYNC_VDM] == 5);
   CHECK(f.queue->sync.submitted[HK_SYNC_CDM] == 3);
   CHECK(f.queue->gpu_wait_generation == 4);

   /* Clearing OOM lets the exact same submission retry cleanly. */
   fail_bo_create = false;
   res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   CHECK(res == VK_SUCCESS);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
   CHECK(f.dev.scratch.vs.buf != NULL);
   CHECK(f.dev.scratch.fs.buf != NULL);
   CHECK(f.dev.scratch.cs.buf != NULL);
   CHECK(recorded_count == 1);
   CHECK(f.queue->drm.timeline_value == 11);
   CHECK(last_timeline_wait_point == 11);

   vk_object_base_finish(&cdm_cmd.vk.base);
   vk_object_base_finish(&vdm_cmd.vk.base);
   agx_scratch_fini(&f.dev.scratch.vs);
   agx_scratch_fini(&f.dev.scratch.fs);
   agx_scratch_fini(&f.dev.scratch.cs);
   simple_mtx_destroy(&f.dev.scratch.lock);
   fixture_finish(&f);
   printf("preflight scratch OOM (%s): PASS\n",
          use_summary ? "summary" : "stream-walk");
}

/* The only hardware command of a recorded submission, which must be compute. */
static const struct drm_asahi_cmd_header *
only_compute_command(const struct recorded_submit *r)
{
   const struct drm_asahi_cmd_header *found = NULL;
   CHECK(r->cmdbuf_size <= sizeof(r->cmdbuf));
   for (size_t at = 0; at < r->cmdbuf_size;) {
      const struct drm_asahi_cmd_header *h = (const void *)(r->cmdbuf + at);
      CHECK(h->cmd_type != DRM_ASAHI_CMD_RENDER);
      if (h->cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         CHECK(!found);
         found = h;
      }
      at += sizeof(*h) + h->size;
   }
   CHECK(found);
   return found;
}

static const struct drm_asahi_cmd_header *
only_render_command(const struct recorded_submit *r)
{
   const struct drm_asahi_cmd_header *found = NULL;
   CHECK(r->cmdbuf_size <= sizeof(r->cmdbuf));
   for (size_t at = 0; at < r->cmdbuf_size;) {
      const struct drm_asahi_cmd_header *h = (const void *)(r->cmdbuf + at);
      CHECK(h->cmd_type != DRM_ASAHI_CMD_COMPUTE);
      if (h->cmd_type == DRM_ASAHI_CMD_RENDER) {
         CHECK(!found);
         found = h;
      }
      at += sizeof(*h) + h->size;
   }
   CHECK(found);
   return found;
}

enum no_launch_command {
   /* The flush queue_submit_recordings() appends for a command buffer that
    * holds only a barrier to host reads. */
   DEFERRED_HOST_FLUSH,
   /* A recorded stream that holds only a flush. */
   RECORDED_FLUSH,
   /* A recorded stream with a launch whose resources are not known. */
   UNDESCRIBED_LAUNCH,
};

/* After a small resource-described dispatch the G18 kernel keeps a pool
 * smaller than the one it assumes for a compute command without a
 * description, and refuses such a command with ENOTSUPP. */
static void
run_no_launch_case(const char *name, enum no_launch_command which,
                   uint64_t extra_features, bool described)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G18G,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS | extra_features);

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   uint8_t stream[64 + HK_PACK_CDM_TERMINATE_MAX + HK_CS_SPACE_PADDING];
   init_packable_cdm_cmd(&f.dev, &pool, &cmd, &cs, stream, sizeof(stream));
   if (which == DEFERRED_HOST_FLUSH) {
      list_inithead(&cmd.control_streams);
      cmd.sync.host_flush_kinds = HK_SYNC_COMPUTE;
      /* The queue's latest compute work, which the flush has to follow. */
      f.queue->sync.last_absolute[ffs(HK_SYNC_COMPUTE) - 1][HK_SYNC_CDM] =
         f.queue->sync.submitted[HK_SYNC_CDM];
   } else if (which == RECORDED_FLUSH) {
      cs.stats.cmds = cs.stats.calls = 0;
      cs.stats.flushes = 1;
      cs.pack_dispatches = 0;
      cs.pack_threads = cs.pack_static_work = 0;
   }

   struct vk_command_buffer *cmds[1] = {&cmd.vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cmds,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &submit) == VK_SUCCESS);
   CHECK(recorded_count == 1);

   const struct drm_asahi_cmd_header *h = only_compute_command(&recorded[0]);
   const struct drm_asahi_cmd_compute_with_prior *base = (const void *)(h + 1);
   CHECK(!!(base->legacy.flags & DRM_ASAHI_COMPUTE_G18_RESOURCES) ==
         described);
   CHECK(base->legacy.cdm_ctrl_stream_end > base->legacy.cdm_ctrl_stream_base);
   if (which == DEFERRED_HOST_FLUSH) {
      /* It still waits for the three compute commands before it. */
      CHECK(base->legacy.cdm_ctrl_stream_base ==
            f.queue->host_flush_bo->va->addr);
      CHECK(base->prior_cdm == 3 && base->prior_vdm == 0);
   }
   if (described) {
      const struct drm_asahi_cmd_compute_g18 *g18 = (const void *)(h + 1);
      const struct drm_asahi_g18_compute_resources least = {
         .version = 2,
         .flags = 1,
         .registers_16 = 1,
         .local_size = {1, 1, 1},
      };
      CHECK(h->size == sizeof(*g18));
      CHECK(!memcmp(&g18->resources, &least, sizeof(least)));
   } else {
      CHECK(h->size == sizeof(*base));
   }

   vk_object_base_finish(&cmd.vk.base);
   fixture_finish(&f);
   printf("no-launch command (%s): PASS\n", name);
}

static void
test_no_launch_commands_describe_g18_resources(void)
{
   const uint64_t res = DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;

   run_no_launch_case("host flush, no feature", DEFERRED_HOST_FLUSH, 0, false);
   run_no_launch_case("host flush", DEFERRED_HOST_FLUSH, res, true);
   run_no_launch_case("recorded flush, no feature", RECORDED_FLUSH, 0, false);
   run_no_launch_case("recorded flush", RECORDED_FLUSH, res, true);
   /* A launch must not claim the demand of a command without one. */
   run_no_launch_case("undescribed launch", UNDESCRIBED_LAUNCH, res, false);
}

static void
run_sparse_sstt_flush_case(const char *name, enum agx_chip chip,
                           uint64_t extra_features, bool with_progress_timeline)
{
   struct agx_aurora_v2_state v2;
   memset(&v2, 0, sizeof(v2));
   if (with_progress_timeline) {
      v2.info.feat_compat = DRM_AURORA_FEAT_QUEUE_PROGRESS_TIMELINE;
      simple_mtx_init(&v2.queues_lock, mtx_plain);
   }

   struct test_fixture f;
   fixture_init_opts(
      &f, chip,
      DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
         DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
         DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
         DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
         DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS | extra_features,
      true, with_progress_timeline ? &v2 : NULL);
   f.dev.vk.check_status = fake_check_status;
   CHECK(f.queue->g17p_sstt_flush_bo != NULL);

   struct agx_bo sparse_fill = {.dev = &f.dev.dev, .uapi_handle = 0xfeed};
   struct agx_bo zero_bo = {.dev = &f.dev.dev, .uapi_handle = 0xbeef};
   struct agx_bo backing_bo1 = {.dev = &f.dev.dev, .uapi_handle = 0x101};
   struct agx_bo backing_bo2 = {.dev = &f.dev.dev, .uapi_handle = 0x102};
   f.dev.sparse_fill = &sparse_fill;
   f.dev.dev.zero_bo = &zero_bo;

   struct hk_device_memory mem1 = {.bo = &backing_bo1};
   struct hk_device_memory mem2 = {.bo = &backing_bo2};
   simple_mtx_init(&mem1.shader_reach.lock, mtx_plain);
   simple_mtx_init(&mem2.shader_reach.lock, mtx_plain);
   vk_object_base_init(&f.dev.vk, &mem1.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   vk_object_base_init(&f.dev.vk, &mem2.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);

   struct hk_image image;
   memset(&image, 0, sizeof(image));
   vk_object_base_init(&f.dev.vk, &image.vk.base, VK_OBJECT_TYPE_IMAGE);
   image.vk.format = VK_FORMAT_R32_UINT;
   image.plane_count = 1;
   struct ail_layout *layout = &image.planes[0].layout;
   *layout = (struct ail_layout){
      .width_px = 512,
      .height_px = 256,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32_UINT,
   };
   ail_make_miptree(layout);
   struct agx_va img_va = {.addr = UINT64_C(0x50000000), .size_B = layout->size_B};
   image.planes[0].va = &img_va;
   void *sstt_map = calloc(1, layout->sparse_table_size_B);
   CHECK(sstt_map != NULL);
   struct agx_bo map_bo = {
      .dev = &f.dev.dev,
      ._map = sstt_map,
      .size = layout->sparse_table_size_B,
   };
   image.planes[0].sparse_map = &map_bo;
   const struct ail_tile tile = layout->tilesize_el[0];

   struct vk_drm_syncobj sig_syncobj;
   memset(&sig_syncobj, 0, sizeof(sig_syncobj));
   sig_syncobj.base.type = &fake_syncobj_type;
   sig_syncobj.syncobj = 444;
   struct vk_sync_signal sig = {
      .sync = &sig_syncobj.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };

   /* 0. Unbinding an already-unmapped tile (0 -> 0) and 0-extent binds must
    *    skip flush_sstt completely (no GPU submit emitted). */
   VkSparseImageMemoryBind noop_unbind = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT},
      .extent = {tile.width_el, tile.height_el, 1},
      .memory = VK_NULL_HANDLE,
   };
   VkSparseImageMemoryBindInfo noop_info = {
      .image = hk_image_to_handle(&image),
      .bindCount = 1,
      .pBinds = &noop_unbind,
   };
   struct vk_queue_submit noop_submit = {
      .image_bind_count = 1,
      .image_binds = &noop_info,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &noop_submit) == VK_SUCCESS);
   CHECK(recorded_count == 0);

   VkSparseImageMemoryBind empty_bind = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT},
      .extent = {0, 0, 0},
      .memory = hk_device_memory_to_handle(&mem1),
   };
   noop_info.pBinds = &empty_bind;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &noop_submit) == VK_SUCCESS);
   CHECK(recorded_count == 0);

   /* Seed an unrelated pending empty-wait from an earlier vkQueueSubmit() to
    * verify flush_sstt does not wait on it. */
   f.queue->drm.empty_wait_point = 7;

   /* 1. Map tile (0 -> 1) with an output signal while prior VDM=5 and CDM=3
    *    are in flight: flush_sstt must use BARRIER_NONE, prior_vdm=0,
    *    prior_cdm=0, NO_QUERY_ACCESS, non-cumulative out_syncs, and must NOT
    *    advance ta_cdm_cover or wait on empty_wait_syncobj. */
   VkSparseImageMemoryBind map_bind = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT},
      .extent = {tile.width_el, tile.height_el, 1},
      .memory = hk_device_memory_to_handle(&mem1),
   };
   VkSparseImageMemoryBindInfo map_info = {
      .image = hk_image_to_handle(&image),
      .bindCount = 1,
      .pBinds = &map_bind,
   };
   struct vk_queue_submit map_submit = {
      .image_bind_count = 1,
      .image_binds = &map_info,
      .signal_count = 1,
      .signals = &sig,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &map_submit) == VK_SUCCESS);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].in_sync_count == 0);
   CHECK(recorded[0].out_sync_count == 2);
   /* API signal attached directly; queue timeline stays non-cumulative so
    * drm_aurora does not join the API signal with prior renders. */
   CHECK(recorded[0].syncs[0].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
   CHECK(recorded[0].syncs[0].handle == 444);
   CHECK(recorded[0].syncs[1].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
   CHECK(recorded[0].syncs[1].handle == f.queue->drm.syncobj);
   CHECK(recorded[0].syncs[1].timeline_value == 11);

   const struct drm_asahi_cmd_header *h0 = only_compute_command(&recorded[0]);
   const struct drm_asahi_cmd_compute_with_prior *c0 = (const void *)(h0 + 1);
   CHECK(h0->vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(h0->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK((c0->legacy.flags & DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS) != 0);
   CHECK(c0->legacy.cdm_ctrl_stream_base == f.queue->g17p_sstt_flush_bo->va->addr);
   CHECK(c0->prior_vdm == 0);
   CHECK(c0->prior_cdm == 0);
   if (hk_queue_g18_describes_no_launch(&f.dev.dev)) {
      CHECK((c0->legacy.flags & DRM_ASAHI_COMPUTE_G18_RESOURCES) != 0);
      CHECK(h0->size == sizeof(struct drm_asahi_cmd_compute_g18));
   } else {
      CHECK(h0->size == sizeof(*c0));
   }
   CHECK(f.queue->sync.ta_cdm_cover == 0);
   CHECK(f.queue->sync.ta_cdm_cover_at == 0);
   CHECK(f.queue->sync.submitted[HK_SYNC_CDM] == 4);
   CHECK(f.queue->sync.last_absolute[ffs(HK_SYNC_GFX) - 1][HK_SYNC_CDM] == 4);
   CHECK(f.queue->drm.last_sstt_flush_cdm_ord == 4);
   CHECK(f.queue->drm.last_sstt_flush_point == 11);
   if (with_progress_timeline)
      CHECK(p_atomic_read(&f.queue->drm.non_kick_timeline_point) == 11);

   /* 2. Submit an unrelated compute command (advancing CDM ordinal to 5), then
    *    remap the same tile to a different backing BO (1 -> 1) while flush #1
    *    is still in flight: flush #2 must still emit and wait ONLY on flush #1
    *    (prior_cdm == 4, NOT 5), with prior_vdm == 0. */
   f.queue->drm.empty_wait_point = 0;
   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cdm_cmd;
   struct hk_cs cdm_cs;
   uint8_t cdm_buf[4096];
   init_packable_cdm_cmd(&f.dev, &pool, &cdm_cmd, &cdm_cs, cdm_buf,
                         sizeof(cdm_buf));
   struct vk_command_buffer *cmd_ptr = &cdm_cmd.vk;
   struct vk_queue_submit cdm_submit = {
      .command_buffer_count = 1,
      .command_buffers = &cmd_ptr,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &cdm_submit) == VK_SUCCESS);
   CHECK(recorded_count == 2);
   CHECK(f.queue->sync.submitted[HK_SYNC_CDM] == 5);

   map_bind.memory = hk_device_memory_to_handle(&mem2);
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &map_submit) == VK_SUCCESS);
   CHECK(recorded_count == 3);
   const struct drm_asahi_cmd_header *h2 = only_compute_command(&recorded[2]);
   const struct drm_asahi_cmd_compute_with_prior *c2 = (const void *)(h2 + 1);
   CHECK(h2->vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(h2->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK((c2->legacy.flags & DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS) != 0);
   CHECK(c2->prior_vdm == 0);
   CHECK(c2->prior_cdm == 4);
   CHECK(f.queue->drm.last_sstt_flush_cdm_ord == 6);
   CHECK(f.queue->drm.last_sstt_flush_point == 13);

   /* 3. Once the queue completes past last_sstt_flush_point, unbinding the
    *    mapped tile (1 -> 0) emits flush #3 with prior_cdm == 0 (retired
    *    prior pruned cleanly), and a subsequent redundant unbind (0 -> 0)
    *    skips flush_sstt again. */
   mock_syncobj_query_point = 13;
   map_bind.memory = VK_NULL_HANDLE;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &map_submit) == VK_SUCCESS);
   CHECK(recorded_count == 4);
   const struct drm_asahi_cmd_header *h3 = only_compute_command(&recorded[3]);
   const struct drm_asahi_cmd_compute_with_prior *c3 = (const void *)(h3 + 1);
   CHECK(h3->vdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(h3->cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   CHECK(c3->prior_vdm == 0);
   CHECK(c3->prior_cdm == 0);
   CHECK(f.queue->drm.last_sstt_flush_cdm_ord == 7);
   CHECK(f.queue->drm.last_sstt_flush_point == 14);

   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &noop_submit) == VK_SUCCESS);
   CHECK(recorded_count == 4);

   vk_object_base_finish(&cdm_cmd.vk.base);
   vk_object_base_finish(&image.vk.base);
   vk_object_base_finish(&mem2.vk.base);
   vk_object_base_finish(&mem1.vk.base);
   simple_mtx_destroy(&mem2.shader_reach.lock);
   simple_mtx_destroy(&mem1.shader_reach.lock);
   free(sstt_map);
   if (with_progress_timeline)
      simple_mtx_destroy(&v2.queues_lock);
   fixture_finish(&f);
   printf("sparse SSTT flush (%s): PASS\n", name);
}

static void
test_sparse_sstt_flush_non_serializing(void)
{
   run_sparse_sstt_flush_case("M5/G17S aurora progress", AGX_CHIP_G17S, 0, true);
   run_sparse_sstt_flush_case("G17P", AGX_CHIP_G17P, 0, false);
   run_sparse_sstt_flush_case("G18G described", AGX_CHIP_G18G,
                              DRM_ASAHI_FEATURE_SOFT_FAULTS |
                                 DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
                              true);
}

static VkResult
gw_stub_init(struct vk_device *dev, struct vk_sync *sync, uint64_t val)
{
   (void)dev;
   (void)sync;
   (void)val;
   return VK_SUCCESS;
}

static VkResult
gw_stub_signal(struct vk_device *dev, struct vk_sync *sync, uint64_t val)
{
   (void)dev;
   (void)sync;
   (void)val;
   return VK_SUCCESS;
}

static VkResult
gw_stub_signal_many(struct vk_device *dev, uint32_t count,
                    const struct vk_sync_signal *signals)
{
   (void)dev;
   (void)count;
   (void)signals;
   return VK_SUCCESS;
}

static VkResult
gw_stub_reset(struct vk_device *dev, struct vk_sync *sync)
{
   (void)dev;
   (void)sync;
   return VK_SUCCESS;
}

static VkResult
gw_stub_reset_many(struct vk_device *dev, uint32_t count,
                   struct vk_sync *const *syncs)
{
   (void)dev;
   (void)count;
   (void)syncs;
   return VK_SUCCESS;
}

static VkResult
gw_stub_move(struct vk_device *dev, struct vk_sync *dst, struct vk_sync *src)
{
   (void)dev;
   (void)dst;
   (void)src;
   return VK_SUCCESS;
}

static VkResult
gw_stub_wait(struct vk_device *dev, struct vk_sync *sync, uint64_t val,
             enum vk_sync_wait_flags flags, uint64_t timeout)
{
   (void)dev;
   (void)sync;
   (void)val;
   (void)flags;
   (void)timeout;
   return VK_SUCCESS;
}

static VkResult
gw_stub_wait_many(struct vk_device *dev, uint32_t count,
                  const struct vk_sync_wait *waits,
                  enum vk_sync_wait_flags flags, uint64_t timeout)
{
   (void)dev;
   (void)count;
   (void)waits;
   (void)flags;
   (void)timeout;
   return VK_SUCCESS;
}

static VkResult
gw_stub_get_value(struct vk_device *dev, struct vk_sync *sync, uint64_t *val)
{
   (void)dev;
   (void)sync;
   *val = 0;
   return VK_SUCCESS;
}

static VkResult
gw_stub_fd(struct vk_device *dev, struct vk_sync *sync, int fd)
{
   (void)dev;
   (void)sync;
   (void)fd;
   return VK_SUCCESS;
}

static VkResult
gw_stub_export_fd(struct vk_device *dev, struct vk_sync *sync, int *fd)
{
   (void)dev;
   (void)sync;
   *fd = -1;
   return VK_SUCCESS;
}

static void
fixture_enable_gpu_waits(struct test_fixture *f)
{
   f->pdev.syncobj_base_type = (struct vk_sync_type){
      .size = sizeof(struct vk_drm_syncobj),
      .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_GPU_MULTI_WAIT |
                  VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_WAIT_ANY |
                  VK_SYNC_FEATURE_WAIT_PENDING | VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_CPU_SIGNAL,
      .init = gw_stub_init,
      .finish = vk_drm_syncobj_finish,
      .signal = gw_stub_signal,
      .signal_many = gw_stub_signal_many,
      .reset = gw_stub_reset,
      .reset_many = gw_stub_reset_many,
      .move = gw_stub_move,
      .wait = gw_stub_wait,
      .wait_many = gw_stub_wait_many,
      .get_value = gw_stub_get_value,
      .import_opaque_fd = gw_stub_fd,
      .export_opaque_fd = gw_stub_export_fd,
      .import_sync_file = gw_stub_fd,
      .export_sync_file = gw_stub_export_fd,
   };
   f->pdev.syncobj_sync_type = f->pdev.syncobj_base_type;
   hk_gpu_waits_wrap_type(&f->pdev.syncobj_sync_type,
                          &f->pdev.syncobj_base_type);
   simple_mtx_destroy(&f->dev.gpu_waits.lock);
   hk_gpu_waits_init(&f->dev);
}

static void
init_wrapped_syncobj(struct test_fixture *f, struct vk_drm_syncobj *s,
                     uint32_t handle, bool timeline)
{
   memset(s, 0, sizeof(*s));
   s->base.type = &f->pdev.syncobj_sync_type;
   s->base.flags = timeline ? VK_SYNC_IS_TIMELINE : 0;
   s->syncobj = handle;
   CHECK(s->base.type->init(&f->dev.vk, &s->base, 0) == VK_SUCCESS);
}

/* H1 end-to-end: same-queue binary and timeline semaphore waits lowered by
 * hk_gpu_waits must preserve ordering across subsequent submissions (including
 * cross-engine compute), keep last_tail_point anchored to the producer (not
 * the waiting submit), preserve the completed-wait fast path, respect sibling
 * routing, and roll back cleanly on kernel submission refusal. */
static void
run_h1_cross_submission_case(bool timeline)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                   DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                   DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                   DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS |
                   DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED);
   fixture_enable_gpu_waits(&f);
   f.queue->drm.signalled_value = 10;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer vdm1, vdm2, cdm3;
   struct hk_cs cs1, cs2, cs3;
   uint8_t cdm_buf[4096];
   init_vdm_cmd(&f.dev, &pool, &vdm1, &cs1, false);
   hk_sync_note_memory_write(&vdm1, &cs1);
   init_vdm_cmd(&f.dev, &pool, &vdm2, &cs2, false);
   init_packable_cdm_cmd(&f.dev, &pool, &cdm3, &cs3, cdm_buf, sizeof(cdm_buf));

   struct vk_drm_syncobj sem;
   init_wrapped_syncobj(&f, &sem, 501, timeline);

   /* 1. Sub 1 (point 11): render writing SSBO (VDM ord 6) + signal sem. */
   struct vk_command_buffer *cmd1 = &vdm1.vk;
   struct vk_sync_signal sig1 = {
      .sync = &sem.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .signal_value = timeline ? 1 : 0,
   };
   struct vk_queue_submit sub1 = {
      .command_buffer_count = 1,
      .command_buffers = &cmd1,
      .signal_count = 1,
      .signals = &sig1,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub1) == VK_SUCCESS);
   CHECK(recorded_count == 1);
   CHECK(f.queue->sync.submitted[HK_SYNC_VDM] == 6);
   CHECK(f.queue->drm.timeline_value == 11);

   /* 2. Sub 2 (point 12): unrelated render (VDM ord 7) waiting on sem at
    *    ALL_COMMANDS. Wait lowers GPU-side (in_sync_count == 0) and sets
    *    last_tail_point to producer point 11 (NOT Sub 2's point 12). */
   struct vk_command_buffer *cmd2 = &vdm2.vk;
   struct vk_sync_wait wait2 = {
      .sync = &sem.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .wait_value = timeline ? 1 : 0,
   };
   struct vk_queue_submit sub2 = {
      .command_buffer_count = 1,
      .command_buffers = &cmd2,
      .wait_count = 1,
      .waits = &wait2,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub2) == VK_SUCCESS);
   CHECK(recorded_count == 2);
   CHECK(recorded[1].in_sync_count == 0);
   CHECK(f.queue->drm.timeline_value == 12);
   CHECK(f.queue->drm.last_tail_point == 11);

   /* 3. Sub 3 (point 13): independent compute dispatch reading SSBO with no
    *    extra dependency MUST still wait on Sub 1's VDM ordinal 6. */
   struct vk_command_buffer *cmd3 = &cdm3.vk;
   struct vk_queue_submit sub3 = {
      .command_buffer_count = 1,
      .command_buffers = &cmd3,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub3) == VK_SUCCESS);
   CHECK(recorded_count == 3);
   CHECK(recorded[2].in_sync_count == 0);
   const struct drm_asahi_cmd_header *h3 = only_compute_command(&recorded[2]);
   const struct drm_asahi_cmd_compute_with_prior *c3 = (const void *)(h3 + 1);
   CHECK(c3->prior_vdm == 6);

   /* 4. Once Sub 1 (point 11) retires, Sub 4 compute dispatch prunes to 0. */
   f.queue->drm.signalled_value = 11;
   mock_syncobj_query_point = 11;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub3) == VK_SUCCESS);
   CHECK(recorded_count == 4);
   const struct drm_asahi_cmd_header *h4 = only_compute_command(&recorded[3]);
   const struct drm_asahi_cmd_compute_with_prior *c4 = (const void *)(h4 + 1);
   CHECK(c4->prior_vdm == 0);

   /* 5. Completed-wait fast path: signal sem at point 15, complete point 15
    *    before waiting -> Sub 2 elides wait with no tail or last_tail_point
    *    bump, and Sub 3 compute sees prior_vdm == 0. */
   f.queue->drm.last_tail_point = 0;
   sig1.signal_value = timeline ? 2 : 0;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub1) == VK_SUCCESS);
   const uint64_t prod_pt = f.queue->drm.timeline_value;
   f.queue->drm.signalled_value = prod_pt;
   mock_syncobj_query_point = prod_pt;
   wait2.wait_value = timeline ? 2 : 0;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub2) == VK_SUCCESS);
   CHECK(recorded[recorded_count - 1].in_sync_count == 0);
   CHECK(f.queue->drm.last_tail_point == 0);
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub3) == VK_SUCCESS);
   const struct drm_asahi_cmd_header *h_done =
      only_compute_command(&recorded[recorded_count - 1]);
   const struct drm_asahi_cmd_compute_with_prior *c_done =
      (const void *)(h_done + 1);
   CHECK(c_done->prior_vdm == 0);

   /* 6. Refusal rollback: ENOMEM on Sub 2 (lowering a wait on Sub 1) restores
    *    queue->sync and wait_floor_render_point byte-for-byte so an independent
    *    Sub 3 compute dispatch is not poisoned. */
   sig1.signal_value = timeline ? 3 : 0;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub1) == VK_SUCCESS);
   struct hk_sync_queue sync_before;
   memcpy(&sync_before, &f.queue->sync, sizeof(sync_before));
   const uint64_t wfrp_before = f.queue->drm.wait_floor_render_point;
   wait2.wait_value = timeline ? 3 : 0;
   mock_submit_err = ENOMEM;
   mock_timeline_wait_ret = -ETIME;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub2) ==
         VK_ERROR_OUT_OF_HOST_MEMORY);
   mock_submit_err = 0;
   mock_timeline_wait_ret = 0;
   CHECK(memcmp(&f.queue->sync, &sync_before, sizeof(sync_before)) == 0);
   CHECK(f.queue->drm.wait_floor_render_point == wfrp_before);

   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub3) == VK_SUCCESS);
   const struct drm_asahi_cmd_header *h_rb =
      only_compute_command(&recorded[recorded_count - 1]);
   const struct drm_asahi_cmd_compute_with_prior *c_rb =
      (const void *)(h_rb + 1);
   CHECK(c_rb->prior_vdm == 0);

   vk_object_base_finish(&cdm3.vk.base);
   vk_object_base_finish(&vdm2.vk.base);
   vk_object_base_finish(&vdm1.vk.base);
   fixture_finish(&f);
   printf("H1 lowered %s semaphore cross-submission ordering: PASS\n",
          timeline ? "timeline" : "binary");
}

static void
test_h1_sibling_queue_interaction(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                   DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                   DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                   DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS);
   fixture_enable_gpu_waits(&f);
   CHECK(f.queue->sib.count == 3);
   /* Keep enough work in flight so hk_sibling_deep() allows sibling routing. */
   f.queue->drm.signalled_value = 5;
   mock_syncobj_query_point = 5;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer vdm1, vdm2, big_cdm;
   struct hk_cs cs1, cs2, cs_big;
   uint8_t cdm_buf[4096];
   init_vdm_cmd(&f.dev, &pool, &vdm1, &cs1, false);
   init_vdm_cmd(&f.dev, &pool, &vdm2, &cs2, false);
   init_packable_cdm_cmd(&f.dev, &pool, &big_cdm, &cs_big, cdm_buf,
                         sizeof(cdm_buf));
   cs_big.pack_threads = 262144;

   struct vk_drm_syncobj tl;
   init_wrapped_syncobj(&f, &tl, 510, true);

   struct vk_command_buffer *cmd1 = &vdm1.vk;
   struct vk_command_buffer *cmd2 = &vdm2.vk;
   struct vk_command_buffer *cmd_big = &big_cdm.vk;

   /* Case A: ALL_COMMANDS wait keeps Sub 3 large compute on primary queue with
    * prior_vdm == Sub 1's VDM ordinal (cannot escape to a sibling). */
   struct vk_sync_signal sig1 = {
      .sync = &tl.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .signal_value = 1,
   };
   struct vk_queue_submit sub1 = {
      .command_buffer_count = 1,
      .command_buffers = &cmd1,
      .signal_count = 1,
      .signals = &sig1,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub1) == VK_SUCCESS);
   const uint64_t vdm1_ord = f.queue->sync.submitted[HK_SYNC_VDM];

   struct vk_sync_wait wait_all = {
      .sync = &tl.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .wait_value = 1,
   };
   struct vk_queue_submit sub2 = {
      .command_buffer_count = 1,
      .command_buffers = &cmd2,
      .wait_count = 1,
      .waits = &wait_all,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub2) == VK_SUCCESS);

   struct vk_queue_submit sub_big = {
      .command_buffer_count = 1,
      .command_buffers = &cmd_big,
   };
   f.queue->sib.next = 1;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub_big) == VK_SUCCESS);
   const struct recorded_submit *r_all = &recorded[recorded_count - 1];
   CHECK(r_all->queue_id == 7);
   const struct drm_asahi_cmd_header *h_all = only_compute_command(r_all);
   const struct drm_asahi_cmd_compute_with_prior *c_all =
      (const void *)(h_all + 1);
   CHECK(c_all->prior_vdm == vdm1_ord);

   /* Retire Case A so Case B starts clean. */
   f.queue->drm.signalled_value = f.queue->drm.timeline_value;
   mock_syncobj_query_point = f.queue->drm.timeline_value;
   /* Advance 2 submits without completing so hk_sibling_deep() is true. */
   sig1.signal_value = 2;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub1) == VK_SUCCESS);
   const uint64_t vdm_frag_ord = f.queue->sync.submitted[HK_SYNC_VDM];
   wait_all.stage_mask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   wait_all.wait_value = 2;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub2) == VK_SUCCESS);

   /* Case B: FRAGMENT_SHADER-only wait lets an independent large compute
    * dispatch run on a sibling queue (queue_id != 7, prior_vdm == 0), while a
    * following render stays on primary, waits on sib.last_point, and keeps the
    * remapped fragment VDM prior. */
   f.queue->sib.next = 1;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub_big) == VK_SUCCESS);
   const struct recorded_submit *r_sib = &recorded[recorded_count - 1];
   CHECK(r_sib->queue_id != 7);
   CHECK(f.queue->sib.used);
   const uint64_t sib_pt = f.queue->sib.last_point;
   const struct drm_asahi_cmd_header *h_sib = only_compute_command(r_sib);
   const struct drm_asahi_cmd_compute_with_prior *c_sib =
      (const void *)(h_sib + 1);
   CHECK(c_sib->prior_vdm == 0);

   struct vk_queue_submit sub_render = {
      .command_buffer_count = 1,
      .command_buffers = &cmd2,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &sub_render) == VK_SUCCESS);
   const struct recorded_submit *r_remapped = &recorded[recorded_count - 1];
   CHECK(r_remapped->queue_id == 7);
   CHECK(r_remapped->in_sync_count == 1);
   CHECK(r_remapped->syncs[0].handle == f.queue->drm.syncobj);
   CHECK(r_remapped->syncs[0].timeline_value == sib_pt);
   const struct drm_asahi_cmd_header *hr = only_render_command(r_remapped);
   const struct drm_asahi_cmd_render_with_prior *cr = (const void *)(hr + 1);
   CHECK(cr->prior_vdm > 0 && cr->prior_vdm <= vdm_frag_ord);

   vk_object_base_finish(&big_cdm.vk.base);
   vk_object_base_finish(&vdm2.vk.base);
   vk_object_base_finish(&vdm1.vk.base);
   fixture_finish(&f);
   printf("H1 sibling queue interaction: PASS\n");
}

struct h2_wait_ctx {
   struct hk_device *dev;
   uint32_t expected_handle;
   uint64_t expected_point;
   unsigned seen_waits;
   unsigned bo_binds_before_wait;
   unsigned submits_before_wait;
   bool lose_device_on_wait;
};

static int
h2_sparse_wait_hook(uint32_t handle, uint64_t point, unsigned flags, void *ctx)
{
   struct h2_wait_ctx *c = ctx;
   if (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE)
      return 0;
   if (handle == c->expected_handle && point == c->expected_point) {
      c->seen_waits++;
      c->bo_binds_before_wait = bo_bind_calls;
      c->submits_before_wait = recorded_count;
      if (c->lose_device_on_wait) {
         p_atomic_set(&c->dev->vk._lost.lost, 1);
         errno = ETIME;
         return -1;
      }
   }
   return 0;
}

/* H2 end-to-end: a 2-batch vkQueueBindSparse() where batch 0 has no binds
 * (waits on a pending foreign semaphore W and signals semaphore T) and batch 1
 * maps a sparse image tile (flush_sstt) + carries the final fence F must never
 * signal F (or run bo_bind) before W / T complete, while never pulling an
 * unrelated prior vkQueueSubmit() render into T or flush_sstt. */
static void
test_h2_sparse_multibatch_fence_ordering(void)
{
   struct test_fixture f;
   fixture_init_opts(&f, AGX_CHIP_G17S,
                     DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                        DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                        DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                        DRM_ASAHI_FEATURE_CUMULATIVE_SIGNALS |
                        DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS,
                     true, NULL);
   f.dev.vk.check_status = fake_check_status;
   f.queue->drm.signalled_value = 1;
   /* Prior render at queue point 10 is still running; sparse_wait_syncobj
    * (lazily created as next_syncobj) stays at 0 (pending) until waited on. */
   mock_syncobj_query_point = 1;
   mock_syncobj_query_alt_handle = next_syncobj;
   mock_syncobj_query_alt_point = 0;

   struct agx_bo sparse_fill = {.dev = &f.dev.dev, .uapi_handle = 0xfeed};
   struct agx_bo zero_bo = {.dev = &f.dev.dev, .uapi_handle = 0xbeef};
   struct agx_bo backing_bo1 = {.dev = &f.dev.dev, .uapi_handle = 0x201};
   struct agx_bo backing_bo2 = {.dev = &f.dev.dev, .uapi_handle = 0x202};
   f.dev.sparse_fill = &sparse_fill;
   f.dev.dev.zero_bo = &zero_bo;

   struct hk_device_memory mem1 = {.bo = &backing_bo1};
   struct hk_device_memory mem2 = {.bo = &backing_bo2};
   simple_mtx_init(&mem1.shader_reach.lock, mtx_plain);
   simple_mtx_init(&mem2.shader_reach.lock, mtx_plain);
   vk_object_base_init(&f.dev.vk, &mem1.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   vk_object_base_init(&f.dev.vk, &mem2.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);

   struct hk_image image;
   memset(&image, 0, sizeof(image));
   vk_object_base_init(&f.dev.vk, &image.vk.base, VK_OBJECT_TYPE_IMAGE);
   image.vk.format = VK_FORMAT_R32_UINT;
   image.plane_count = 1;
   struct ail_layout *layout = &image.planes[0].layout;
   *layout = (struct ail_layout){
      .width_px = 512,
      .height_px = 256,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32_UINT,
   };
   ail_make_miptree(layout);
   struct agx_va img_va = {.addr = UINT64_C(0x50000000),
                           .size_B = layout->size_B};
   image.planes[0].va = &img_va;
   void *sstt_map = calloc(1, layout->sparse_table_size_B);
   CHECK(sstt_map != NULL);
   struct agx_bo map_bo = {
      .dev = &f.dev.dev,
      ._map = sstt_map,
      .size = layout->sparse_table_size_B,
   };
   image.planes[0].sparse_map = &map_bo;
   const struct ail_tile tile = layout->tilesize_el[0];

   struct agx_va buf_va = {.addr = UINT64_C(0x60000000), .size_B = 0x10000};
   struct hk_buffer buffer;
   memset(&buffer, 0, sizeof(buffer));
   vk_object_base_init(&f.dev.vk, &buffer.vk.base, VK_OBJECT_TYPE_BUFFER);
   buffer.va = &buf_va;

   struct vk_drm_syncobj wait_w, sig_t, fence_f;
   memset(&wait_w, 0, sizeof(wait_w));
   memset(&sig_t, 0, sizeof(sig_t));
   memset(&fence_f, 0, sizeof(fence_f));
   wait_w.base.type = sig_t.base.type = fence_f.base.type = &fake_syncobj_type;
   wait_w.syncobj = 601;
   sig_t.syncobj = 602;
   fence_f.syncobj = 603;

   struct vk_sync_wait w = {
      .sync = &wait_w.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   struct vk_sync_signal t_sig = {
      .sync = &sig_t.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   struct vk_sync_signal f_sig = {
      .sync = &fence_f.base,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };

   /* Case 1: No prior SSTT flush, unrelated render at point 10 still running.
    * Batch 0 (empty sparse: wait W, signal T) transfers W -> sparse_wait_syncobj@1
    * and signals T from sparse_wait_syncobj@1 without touching queue->drm.syncobj.
    * Batch 1 (image map -> flush_sstt, signal F) waits on sparse_wait_syncobj@1
    * BEFORE bo_bind() and submits flush_sstt with in_sync_count == 0. */
   struct vk_queue_submit batch0 = {
      .wait_count = 1,
      .waits = &w,
      .signal_count = 1,
      .signals = &t_sig,
      .is_bind_sparse = true,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &batch0) == VK_SUCCESS);
   CHECK(recorded_count == 0);
   CHECK(f.queue->drm.sparse_wait_syncobj != 0);
   CHECK(f.queue->drm.sparse_wait_point == 1);
   CHECK(f.queue->drm.empty_wait_point == 0);
   CHECK(f.queue->drm.timeline_value == 10);
   CHECK(recorded_transfer_count == 2);
   CHECK(recorded_transfers[0].dst_handle == f.queue->drm.sparse_wait_syncobj &&
         recorded_transfers[0].dst_point == 1 &&
         recorded_transfers[0].src_handle == 601);
   CHECK(recorded_transfers[1].dst_handle == 602 &&
         recorded_transfers[1].src_handle == f.queue->drm.sparse_wait_syncobj &&
         recorded_transfers[1].src_point == 1);

   VkSparseImageMemoryBind map_bind = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT},
      .extent = {tile.width_el, tile.height_el, 1},
      .memory = hk_device_memory_to_handle(&mem1),
   };
   VkSparseImageMemoryBindInfo map_info = {
      .image = hk_image_to_handle(&image),
      .bindCount = 1,
      .pBinds = &map_bind,
   };
   struct vk_queue_submit batch1 = {
      .image_bind_count = 1,
      .image_binds = &map_info,
      .signal_count = 1,
      .signals = &f_sig,
      .is_bind_sparse = true,
   };
   struct h2_wait_ctx wctx = {
      .dev = &f.dev,
      .expected_handle = f.queue->drm.sparse_wait_syncobj,
      .expected_point = 1,
   };
   mock_timeline_wait_hook = h2_sparse_wait_hook;
   mock_timeline_wait_ctx = &wctx;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &batch1) == VK_SUCCESS);
   mock_timeline_wait_hook = NULL;
   CHECK(wctx.seen_waits == 1);
   CHECK(wctx.bo_binds_before_wait == 0);
   CHECK(wctx.submits_before_wait == 0);
   CHECK(bo_bind_calls == 1);
   CHECK(f.queue->drm.sparse_wait_point == 0);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].in_sync_count == 0);
   CHECK(recorded[0].out_sync_count == 2);
   CHECK(recorded[0].syncs[0].handle == 603);
   CHECK(f.queue->drm.last_sstt_flush_point == 11);

   /* Case 2: Previous SSTT flush (point 11) is STILL pending when another
    * 2-batch sparse call arrives. Batch 0 folds sparse_wait_syncobj@2 into
    * queue->drm.syncobj@12, sets sparse_signal_point=12, and signals T from
    * point 12. Batch 1 waits on sparse_wait_syncobj@2 before bo_bind() AND
    * attaches queue->drm.syncobj@12 as an in_sync on flush_sstt so F cannot
    * signal ahead of T. */
   recorded_transfer_count = 0;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &batch0) == VK_SUCCESS);
   CHECK(f.queue->drm.sparse_wait_point == 2);
   CHECK(f.queue->drm.timeline_value == 12);
   CHECK(f.queue->drm.sparse_signal_point == 12);
   CHECK(recorded_transfer_count == 3);
   CHECK(recorded_transfers[1].dst_handle == f.queue->drm.syncobj &&
         recorded_transfers[1].dst_point == 12 &&
         recorded_transfers[1].src_handle == f.queue->drm.sparse_wait_syncobj &&
         recorded_transfers[1].src_point == 2);
   CHECK(recorded_transfers[2].dst_handle == 602 &&
         recorded_transfers[2].src_handle == f.queue->drm.syncobj &&
         recorded_transfers[2].src_point == 12);

   map_bind.memory = hk_device_memory_to_handle(&mem2);
   memset(&wctx, 0, sizeof(wctx));
   wctx.dev = &f.dev;
   wctx.expected_handle = f.queue->drm.sparse_wait_syncobj;
   wctx.expected_point = 2;
   mock_timeline_wait_hook = h2_sparse_wait_hook;
   mock_timeline_wait_ctx = &wctx;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &batch1) == VK_SUCCESS);
   mock_timeline_wait_hook = NULL;
   CHECK(wctx.seen_waits == 1);
   CHECK(wctx.bo_binds_before_wait == 1);
   CHECK(bo_bind_calls == 2);
   CHECK(recorded_count == 2);
   CHECK(recorded[1].in_sync_count == 1);
   CHECK(recorded[1].syncs[0].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
   CHECK(recorded[1].syncs[0].handle == f.queue->drm.syncobj);
   CHECK(recorded[1].syncs[0].timeline_value == 12);
   CHECK(recorded[1].syncs[1].handle == 603);
   CHECK(f.queue->drm.sparse_signal_point == 0);

   /* Case 3: Once SSTT flush (13) retires, a buffer-bind batch signaling T
    * while a new unrelated render (timeline_value=20) is running signals T
    * immediately from bootstrap point 1 without pulling point 20. */
   f.queue->drm.signalled_value = 13;
   mock_syncobj_query_point = 13;
   f.queue->drm.timeline_value = 20;
   recorded_transfer_count = 0;
   VkSparseMemoryBind buf_bind = {
      .size = 0x4000,
      .memory = hk_device_memory_to_handle(&mem1),
   };
   VkSparseBufferMemoryBindInfo buf_info = {
      .buffer = hk_buffer_to_handle(&buffer),
      .bindCount = 1,
      .pBinds = &buf_bind,
   };
   struct vk_queue_submit buf_batch = {
      .buffer_bind_count = 1,
      .buffer_binds = &buf_info,
      .signal_count = 1,
      .signals = &t_sig,
      .is_bind_sparse = true,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &buf_batch) == VK_SUCCESS);
   CHECK(bo_bind_calls == 3);
   CHECK(recorded_transfer_count == 1);
   CHECK(recorded_transfers[0].dst_handle == 602 &&
         recorded_transfers[0].src_handle == f.queue->drm.syncobj &&
         recorded_transfers[0].src_point == 1);

   /* Case 3b: Earlier flush_sstt@21 retires while an unrelated render@22
    * (behind which Batch 0 signaled T, recording sparse_signal_point=22) is
    * still running. A following empty sparse batch signaling F must still
    * order F behind queue->drm.syncobj@22 rather than immediate point 1. */
   f.queue->drm.last_sstt_flush_point = 21;
   f.queue->drm.timeline_value = 22;
   f.queue->drm.signalled_value = 20;
   mock_syncobj_query_point = 20;
   recorded_transfer_count = 0;
   struct vk_queue_submit empty_sig_t = {
      .signal_count = 1,
      .signals = &t_sig,
      .is_bind_sparse = true,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &empty_sig_t) == VK_SUCCESS);
   CHECK(f.queue->drm.sparse_signal_point == 22);
   CHECK(recorded_transfer_count == 1);
   CHECK(recorded_transfers[0].dst_handle == 602 &&
         recorded_transfers[0].src_handle == f.queue->drm.syncobj &&
         recorded_transfers[0].src_point == 22);

   /* Retire flush_sstt@21 while render@22 (and T) remain pending. */
   f.queue->drm.signalled_value = 21;
   mock_syncobj_query_point = 21;
   recorded_transfer_count = 0;
   struct vk_queue_submit empty_sig_f = {
      .signal_count = 1,
      .signals = &f_sig,
      .is_bind_sparse = true,
   };
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &empty_sig_f) == VK_SUCCESS);
   CHECK(f.queue->drm.last_sstt_flush_point == 0);
   CHECK(f.queue->drm.sparse_signal_point == 22);
   CHECK(recorded_transfer_count == 1);
   CHECK(recorded_transfers[0].dst_handle == 603 &&
         recorded_transfers[0].src_handle == f.queue->drm.syncobj &&
         recorded_transfers[0].src_point == 22);

   /* Once render@22 completes, sparse_signal_point clears too. */
   f.queue->drm.signalled_value = 22;
   mock_syncobj_query_point = 22;
   recorded_transfer_count = 0;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &empty_sig_f) == VK_SUCCESS);
   CHECK(f.queue->drm.sparse_signal_point == 0);
   CHECK(recorded_transfer_count == 1);
   CHECK(recorded_transfers[0].dst_handle == 603 &&
         recorded_transfers[0].src_handle == f.queue->drm.syncobj &&
         recorded_transfers[0].src_point == 1);

   /* Case 4: Device loss while Batch 1 waits on sparse_wait_syncobj cancels
    * before bo_bind() or flush_sstt. */
   f.dev.vk._lost.reported = true;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &batch0) == VK_SUCCESS);
   CHECK(f.queue->drm.sparse_wait_point == 3);
   memset(&wctx, 0, sizeof(wctx));
   wctx.dev = &f.dev;
   wctx.expected_handle = f.queue->drm.sparse_wait_syncobj;
   wctx.expected_point = 3;
   wctx.lose_device_on_wait = true;
   mock_timeline_wait_hook = h2_sparse_wait_hook;
   mock_timeline_wait_ctx = &wctx;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &batch1) ==
         VK_ERROR_DEVICE_LOST);
   mock_timeline_wait_hook = NULL;
   CHECK(wctx.seen_waits == 1);
   CHECK(bo_bind_calls == 3);
   CHECK(recorded_count == 2);

   vk_object_base_finish(&buffer.vk.base);
   vk_object_base_finish(&image.vk.base);
   vk_object_base_finish(&mem2.vk.base);
   vk_object_base_finish(&mem1.vk.base);
   simple_mtx_destroy(&mem2.shader_reach.lock);
   simple_mtx_destroy(&mem1.shader_reach.lock);
   free(sstt_map);
   fixture_finish(&f);
   printf("H2 sparse multi-batch fence ordering: PASS\n");
}

/* Observe the real publication boundary before the reaper can see a
 * sibling point. The primary progress page cannot certify that point. */
static bool expect_sibling;

void __real_hk_cmd_pending_end(struct hk_device *, struct hk_cmd_pending *,
                               struct hk_queue *, VkResult);
void __wrap_hk_cmd_pending_end(struct hk_device *, struct hk_cmd_pending *,
                               struct hk_queue *, VkResult);

void
__wrap_hk_cmd_pending_end(struct hk_device *dev, struct hk_cmd_pending *p,
                          struct hk_queue *queue, VkResult result)
{
   if (expect_sibling) {
      CHECK(p && result == VK_SUCCESS);
      CHECK(recorded_count == 1 && recorded[0].queue_id == queue->sib.id[1]);
      CHECK(p_atomic_read(&queue->sib.used));
      expect_sibling = false;
   }
   __real_hk_cmd_pending_end(dev, p, queue, result);
}

enum retire_path { PRIMARY, SIBLING, PIN_OOM };

static void
test_retire_at_submit(enum retire_path path, bool overlap, bool splice)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G16G, DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS);
   int32_t vm_ok = 0;
   f.dev.vm_status_mirror.word = &vm_ok;
   VkCommandPoolCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VkCommandPool handle;
   CHECK(hk_CreateCommandPool(hk_device_to_handle(&f.dev), &ci, NULL,
                              &handle) == VK_SUCCESS);
   struct hk_cmd_pool *pool = hk_cmd_pool_from_handle(handle);
   struct vk_command_buffer *vk;
   CHECK(hk_cmd_buffer_ops.create(&pool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = (struct hk_cmd_buffer *)vk;
   VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(cmd), &info) == VK_SUCCESS);
   struct hk_cmd_bo original = {0};
   list_addtail(&original.link, &cmd->uploader.main.bos);
   uint8_t root[4096] = {0};
   struct hk_cs *cs = hk_cs_create_at(cmd, false, (struct agx_ptr){
      .gpu = 0x200000,
      .cpu = root,
   });
   CHECK(cs);
   cs->cmd = cmd;
   cs->type = path == SIBLING ? HK_CS_CDM : HK_CS_VDM;
   cs->addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x10000);
   cs->stats.cmds = 1;
   cs->sync.kind = path == SIBLING ? HK_SYNC_COMPUTE : HK_SYNC_GFX;
   if (path == SIBLING) {
      f.queue->sib.count = 2;
      f.queue->sib.next = 1;
      f.queue->sib.id[1] = 8;
      expect_sibling = true;
   }
   list_addtail(&cs->node, &cmd->control_streams);
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_PENDING;
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = &vk,
   };
   struct hk_cmd_bo internal = {0};
   if (splice) {
      struct vk_command_buffer *prep;
      CHECK(hk_cmd_buffer_ops.create(&pool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                     &prep) == VK_SUCCESS);
      prep_cmd = (struct hk_cmd_buffer *)prep;
      CHECK(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(prep_cmd), &info) ==
            VK_SUCCESS);
      list_addtail(&internal.link, &prep_cmd->uploader.main.bos);
      prep_cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_PENDING;
   }
   fail_next_syncobj_create = path == PIN_OOM;
   rerecord = overlap ? cmd : NULL;
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &submit) == VK_SUCCESS);
   rerecord = NULL;
   if (splice) {
      CHECK(!prep_cmd->retire_tracked);
      CHECK(prep_cmd->uploader.main.bos.next == &internal.link);
      list_del(&internal.link);
      prep_cmd = NULL;
   }
   CHECK(!expect_sibling && !fail_next_syncobj_create);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].out_sync_count == (path == PIN_OOM ? 1 : 2));
   hk_queue_note_signalled(f.queue, f.queue->drm.timeline_value);
   hk_cmd_pending_reap(&f.dev);
   hk_recycle_completed(pool);
   CHECK(cmd->g17p_pristine == (!overlap && path != PIN_OOM));
   if (path == PIN_OOM) {
      CHECK(!cmd->retire_tracked && !pool->num_free_bos[HK_CMD_BO_MAIN]);
      CHECK(cmd->uploader.main.bos.next == &original.link);
      hk_cmd_buffer_ops.reset(vk, 0);
   }
   if (overlap) {
      CHECK(cmd->vk.state == MESA_VK_COMMAND_BUFFER_STATE_RECORDING);
      CHECK(cmd->uploader.main.bos.next == &replacement.link);
      list_del(&replacement.link);
   }
   struct hk_cmd_bo *out;
   CHECK(pool->num_free_bos[HK_CMD_BO_MAIN] == 1);
   CHECK(hk_cmd_pool_alloc_bo(pool, HK_CMD_BO_MAIN, &out) == VK_SUCCESS);
   CHECK(out == &original);
   hk_DestroyCommandPool(hk_device_to_handle(&f.dev), handle, NULL);
   fixture_finish(&f);
}

int
main(void)
{
   test_retire_at_submit(PRIMARY, false, false);
   test_retire_at_submit(PRIMARY, true, false);
   test_retire_at_submit(PRIMARY, false, true);
   test_retire_at_submit(PRIMARY, true, true);
   test_retire_at_submit(PIN_OOM, false, false);
   test_retire_at_submit(SIBLING, false, false);
   test_preflight_sync_oom_preserves_retryable_state();
   test_preflight_scratch_oom_preserves_retryable_state(false);
   test_preflight_scratch_oom_preserves_retryable_state(true);
   test_submit_refusal_restores_sync_state();
   test_no_launch_commands_describe_g18_resources();
   test_sparse_sstt_flush_non_serializing();
   run_h1_cross_submission_case(false);
   run_h1_cross_submission_case(true);
   test_h1_sibling_queue_interaction();
   test_h2_sparse_multibatch_fence_ordering();

   /* 1. Legacy split: chunk 0 (in only -> save/restore out[0]),
    *    chunk 1 (neither in nor out -> pending only),
    *    chunk 2 (out only -> restored out[0..] + pending). */
   run_split_submit_case("legacy", AGX_CHIP_G16G,
                         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS,
                         false, false);

   /* 2. Per-command input syncs without chunk timelines:
    *    chunks 0 & 1 (in only -> save/restore out[0]),
    *    chunk 2 (in + restored out[0..] + pending). */
   run_split_submit_case("per-cmd-in", AGX_CHIP_G16G,
                         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                            DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS,
                         true, false);

   /* 3. Chunk timelines (M5 / G17S with cumulative signals + per-command
    *    input syncs): all 3 chunks carry waits + per-chunk timeline point +
    *    per-chunk pending syncobj. */
   run_split_submit_case("chunk-timelines", AGX_CHIP_G17S,
                         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                            DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                            DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                            DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION,
                         true, true);

   printf("hk_submit_sync_oom: all tests passed\n");
   return 0;
}
