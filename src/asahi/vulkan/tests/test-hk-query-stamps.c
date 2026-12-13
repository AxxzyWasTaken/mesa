/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_sync.h"
#include "asahi/libagx/query.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

#define MOCK_SYNCOBJ_MAX 128u
static uint64_t mock_syncobj_points[MOCK_SYNCOBJ_MAX];
static bool mock_syncobj_binary_signalled[MOCK_SYNCOBJ_MAX];
static unsigned mock_syncobj_calls[MOCK_SYNCOBJ_MAX];
static unsigned mock_syncobj_total_calls;

struct mock_syncobj_transfer {
   uint32_t dst_handle;
   uint64_t dst_point;
   uint32_t src_handle;
   uint64_t src_point;
};
static struct mock_syncobj_transfer mock_transfers[32];
static unsigned mock_transfer_count;

int
drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                uint32_t handle_count)
{
   (void)fd;
   for (uint32_t i = 0; i < handle_count; ++i) {
      mock_syncobj_total_calls++;
      if (handles[i] == 0 || handles[i] >= MOCK_SYNCOBJ_MAX)
         return -1;
      mock_syncobj_calls[handles[i]]++;
      points[i] = mock_syncobj_points[handles[i]];
   }
   return 0;
}

int
drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
               int64_t timeout_nsec, unsigned flags,
               uint32_t *first_signaled)
{
   (void)fd;
   (void)timeout_nsec;
   (void)flags;
   for (unsigned i = 0; i < num_handles; ++i) {
      if (handles[i] == 0 || handles[i] >= MOCK_SYNCOBJ_MAX)
         return -EINVAL;
      if (!mock_syncobj_binary_signalled[handles[i]])
         return -ETIME;
   }
   if (first_signaled)
      *first_signaled = 0;
   return 0;
}

int
drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                   uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
   (void)fd;
   (void)flags;
   if (mock_transfer_count < ARRAY_SIZE(mock_transfers)) {
      mock_transfers[mock_transfer_count++] = (struct mock_syncobj_transfer){
         .dst_handle = dst_handle,
         .dst_point = dst_point,
         .src_handle = src_handle,
         .src_point = src_point,
      };
   }
   return 0;
}

static void
reset_mock_syncobj(void)
{
   memset(mock_syncobj_points, 0, sizeof(mock_syncobj_points));
   memset(mock_syncobj_binary_signalled, 0,
          sizeof(mock_syncobj_binary_signalled));
   memset(mock_syncobj_calls, 0, sizeof(mock_syncobj_calls));
   mock_syncobj_total_calls = 0;
   mock_transfer_count = 0;
}

static void
init_fake_queue(struct hk_queue *queue, uint32_t syncobj, uint64_t signalled)
{
   memset(queue, 0, sizeof(*queue));
   queue->drm.syncobj = syncobj;
   queue->drm.signalled_value = signalled;
}

static void
init_cdm_cs(struct hk_cs *cs)
{
   memset(cs, 0, sizeof(*cs));
   cs->type = HK_CS_CDM;
}

static void
init_vdm_cs(struct hk_cs *cs)
{
   memset(cs, 0, sizeof(*cs));
   cs->type = HK_CS_VDM;
}

struct query_test_env {
   struct vk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
};

static void
query_test_env_init(struct query_test_env *env, enum agx_chip chip)
{
   memset(env, 0, sizeof(*env));
   env->inst.base.type = VK_OBJECT_TYPE_INSTANCE;
   env->inst.base.client_visible = true;
   list_inithead(&env->inst.debug_utils.callbacks);
   mtx_init(&env->inst.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&env->inst.debug_report.callbacks);
   mtx_init(&env->inst.debug_report.callbacks_mutex, mtx_plain);
   env->pdev.vk.instance = &env->inst;
   env->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   env->dev.vk.base.device = &env->dev.vk;
   env->dev.vk.physical = &env->pdev.vk;
   env->dev.vk.alloc = *vk_default_allocator();
   list_inithead(&env->dev.vk.queues);
   env->dev.dev.fd = -1;
   env->dev.dev.chip = chip;
}

static void
query_test_env_fini(struct query_test_env *env)
{
   mtx_destroy(&env->inst.debug_report.callbacks_mutex);
   mtx_destroy(&env->inst.debug_utils.callbacks_mutex);
}

static void
check_results_bounds(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* 2-query XFB pool (2 u64 reports per query): 8B avail + 32B reports = 40B. */
   alignas(8) uint8_t pool_mem[64];
   memset(pool_mem, 0, sizeof(pool_mem));
   uint32_t *avail = (uint32_t *)pool_mem;
   avail[0] = 1;
   avail[1] = 1;
   uint64_t *reports = (uint64_t *)(pool_mem + 8);
   reports[0] = 11;
   reports[1] = 22;
   reports[2] = 33;
   reports[3] = 44;

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
   pool.vk.query_count = 2;
   pool.query_start = 8;
   pool.query_stride = 16;
   pool.bo_map = pool_mem;

   /* Valid read of both queries succeeds and returns expected values. */
   uint64_t ok_out[4] = {0};
   assert(hk_GetQueryPoolResults(
             hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
             0, 2, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT) ==
          VK_SUCCESS);
   assert(ok_out[0] == 11 && ok_out[1] == 22 &&
          ok_out[2] == 33 && ok_out[3] == 44);

   /* Undersized dataSize (< 16-byte tuple) must fail without overwriting tail. */
   uint8_t small_out[32];
   memset(small_out, 0xaa, sizeof(small_out));
   VkResult res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, 8, small_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);
   for (unsigned i = 0; i < sizeof(small_out); ++i)
      assert(small_out[i] == 0xaa);

   /* Stride pushing second query past dataSize (and 64-bit stride wraparound). */
   memset(small_out, 0xbb, sizeof(small_out));
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 2, 24, small_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);
   for (unsigned i = 0; i < sizeof(small_out); ++i)
      assert(small_out[i] == 0xbb);

   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 2, sizeof(small_out), small_out, (UINT64_MAX / 2) + 8,
      VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* Out-of-bounds query range and 32-bit firstQuery + queryCount wraparound. */
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      2, 1, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      UINT32_MAX, 2, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* NULL pData with nonzero queryCount must fail cleanly instead of crashing. */
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, 16, NULL, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   /* Unmapped pool (bo_map == NULL) must fail cleanly instead of deref NULL. */
   pool.bo_map = NULL;
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool),
      0, 1, sizeof(ok_out), ok_out, 16, VK_QUERY_RESULT_64_BIT);
   assert(res != VK_SUCCESS && res != VK_NOT_READY);

   query_test_env_fini(&env);
}

static void
check_reset_oob(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* 2-query timestamp pool: 16B reports followed by 16B canary. */
   alignas(8) uint8_t pool_mem[32];
   memset(pool_mem, 0xcc, sizeof(pool_mem));

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 2;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo_map = pool_mem;

   /* Out-of-bounds and wrapping resets must be rejected without touching canaries. */
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 2, 1);
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 1, 2);
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), UINT32_MAX, 2);
   for (unsigned i = 0; i < sizeof(pool_mem); ++i)
      assert(pool_mem[i] == 0xcc);

   /* Valid reset updates only [0, 16) and preserves canary [16, 32). */
   hk_ResetQueryPool(hk_device_to_handle(&env.dev),
                     hk_query_pool_to_handle(&pool), 0, 2);
   for (unsigned i = 0; i < 16; ++i)
      assert(pool_mem[i] == 0xff);
   for (unsigned i = 16; i < 32; ++i)
      assert(pool_mem[i] == 0xcc);

   query_test_env_fini(&env);
}

static void
check_begin_indexed_oob(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   struct agx_va fake_va = {.addr = 0x100000};
   struct agx_bo fake_bo;
   memset(&fake_bo, 0, sizeof(fake_bo));
   fake_bo.va = &fake_va;

   struct hk_query_pool xfb_pool;
   memset(&xfb_pool, 0, sizeof(xfb_pool));
   xfb_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   xfb_pool.vk.query_type = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
   xfb_pool.vk.query_count = 2;
   xfb_pool.query_start = 8;
   xfb_pool.query_stride = 16;
   xfb_pool.bo = &fake_bo;

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   const uint64_t canary = UINT64_C(0xdeadbeefcafebabe);
   cmd->state.gfx.prims_generated_query[0] = canary;

   /* Stream index 4 is out of bounds for xfb_query[4] and would overwrite
    * prims_generated_query[0] immediately after it in hk_graphics_state. */
   hk_CmdBeginQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&xfb_pool), 0, 0, 4);
   assert(cmd->state.gfx.prims_generated_query[0] == canary);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds query index must also fail cleanly with command buffer error. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdBeginQueryIndexedEXT(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&xfb_pool), 2, 0, 0);
   assert(cmd->state.gfx.xfb_query[0] == 0);
   assert(vk_command_buffer_has_error(&cmd->vk));

   free(cmd);
   query_test_env_fini(&env);
}

static void
check_copy_agx2_bounds(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G13G);

   /* Unsupported queryType at creation must return an error, not UNREACHABLE(). */
   VkQueryPool bad_pool = VK_NULL_HANDLE;
   VkQueryPoolCreateInfo bad_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = (VkQueryType)999,
      .queryCount = 1,
   };
   assert(hk_CreateQueryPool(hk_device_to_handle(&env.dev), &bad_ci, NULL,
                             &bad_pool) == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(bad_pool == VK_NULL_HANDLE);

   struct agx_va fake_va = {.addr = 0x200000};
   struct agx_bo fake_bo;
   memset(&fake_bo, 0, sizeof(fake_bo));
   fake_bo.va = &fake_va;

   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 2;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo = &fake_bo;

   struct hk_buffer dst_buf;
   memset(&dst_buf, 0, sizeof(dst_buf));
   dst_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   dst_buf.vk.size = 16;
   dst_buf.vk.device_address = 0x300000;

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;

   /* Destination span (dstOffset=8 + 2*8 = 24 > 16) on AGX2 must set cmd error
    * before touching any control stream. */
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&pool), 0, 2,
                              hk_buffer_to_handle(&dst_buf), 8, 8,
                              VK_QUERY_RESULT_64_BIT);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds query range on AGX2 copy must set cmd error. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdCopyQueryPoolResults(hk_cmd_buffer_to_handle(cmd),
                              hk_query_pool_to_handle(&pool), 2, 1,
                              hk_buffer_to_handle(&dst_buf), 0, 8,
                              VK_QUERY_RESULT_64_BIT);
   assert(vk_command_buffer_has_error(&cmd->vk));

   /* Out-of-bounds AGX2 GPU reset must set cmd error before acquiring a CS. */
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &env.dev.vk;
   hk_CmdResetQueryPool(hk_cmd_buffer_to_handle(cmd),
                        hk_query_pool_to_handle(&pool), 2, 1);
   assert(vk_command_buffer_has_error(&cmd->vk));

   free(cmd);
   query_test_env_fini(&env);
}

static void
check_victim_not_ready(void)
{
   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17S);

   uint64_t slot = LIBAGX_QUERY_UNAVAILABLE;
   struct hk_query_pool pool;
   memset(&pool, 0, sizeof(pool));
   pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool.vk.query_count = 1;
   pool.query_start = 0;
   pool.query_stride = 8;
   pool.bo_map = &slot;

   /* On M5 with all queues idle, an unavailable query fails as a recovery
    * victim (*never = true). Without VK_QUERY_RESULT_PARTIAL_BIT,
    * vkGetQueryPoolResults must return VK_NOT_READY, not VK_SUCCESS. */
   uint64_t out[2] = {0x5555555555555555ull, 0x5555555555555555ull};
   VkResult res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool), 0, 1,
      sizeof(out), out, sizeof(out),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_NOT_READY);
   assert(out[0] == 0 && out[1] == 0);

   /* With VK_QUERY_RESULT_PARTIAL_BIT explicitly requested, VK_SUCCESS is kept. */
   out[0] = out[1] = 0x5555555555555555ull;
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool), 0, 1,
      sizeof(out), out, sizeof(out),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_PARTIAL_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_SUCCESS);
   assert(out[0] == 0 && out[1] == 0);

   /* Multi-query range: query 0 is a recovery victim (status = VK_NOT_READY),
    * followed by query 1 which waits via oq_submit / wait_for_available and
    * becomes ready (available = true). Loop-accumulated VK_NOT_READY must not
    * be overwritten by VK_SUCCESS from query 1's wait path. */
   uint64_t slots[2] = {LIBAGX_QUERY_UNAVAILABLE, 0x1234ull};
   struct hk_oq_submit oq_sub[2] = {0};
   struct hk_query_pool pool2;
   memset(&pool2, 0, sizeof(pool2));
   pool2.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   pool2.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   pool2.vk.query_count = 2;
   pool2.query_start = 0;
   pool2.query_stride = 8;
   pool2.bo_map = slots;
   pool2.oq_submit = oq_sub;

   uint64_t out2[4] = {0x55, 0x55, 0x55, 0x55};
   res = hk_GetQueryPoolResults(
      hk_device_to_handle(&env.dev), hk_query_pool_to_handle(&pool2), 0, 2,
      sizeof(out2), out2, sizeof(uint64_t) * 2,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   assert(res == VK_NOT_READY);
   assert(out2[0] == 0 && out2[1] == 0);
   assert(out2[2] == 0x1234ull && out2[3] == 1);

   query_test_env_fini(&env);
}

static void
init_pure_ts_qreset_cmd(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_device *dev, struct hk_query_pool *pool,
                        uint32_t first_query, uint32_t query_count)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);

   init_cdm_cs(cs);
   cs->cmd = cmd;
   cs->sync.kind = HK_SYNC_QRESET;
   cs->query_access = true;
   cs->stats.cmds = 1;
   cs->stats.calls = 0;
   cs->stats.query_reset_dispatches = 1;
   cs->stats.query_reset_queries = query_count;
   list_addtail(&cs->node, &cmd->control_streams);

   cmd->sync.has_gpu_query_reset = true;
   cmd->ts_qreset_inline[0] = (struct hk_ts_query_reset){
      .pool = pool,
      .first_query = first_query,
      .query_count = query_count,
   };
   cmd->ts_qreset_inline_count = 1;
}

static VkResult
mock_sync_init(struct vk_device *vk, struct vk_sync *sync,
               uint64_t initial_value)
{
   struct vk_drm_syncobj *so = container_of(sync, struct vk_drm_syncobj, base);
   if (sync->flags & VK_SYNC_IS_TIMELINE)
      mock_syncobj_points[so->syncobj] = initial_value;
   else
      mock_syncobj_binary_signalled[so->syncobj] = initial_value != 0;
   return VK_SUCCESS;
}

static VkResult
mock_sync_signal(struct vk_device *vk, struct vk_sync *sync, uint64_t value)
{
   struct vk_drm_syncobj *so = container_of(sync, struct vk_drm_syncobj, base);
   if (sync->flags & VK_SYNC_IS_TIMELINE)
      mock_syncobj_points[so->syncobj] = value;
   else
      mock_syncobj_binary_signalled[so->syncobj] = true;
   return VK_SUCCESS;
}

static VkResult
mock_sync_reset(struct vk_device *vk, struct vk_sync *sync)
{
   struct vk_drm_syncobj *so = container_of(sync, struct vk_drm_syncobj, base);
   mock_syncobj_binary_signalled[so->syncobj] = false;
   return VK_SUCCESS;
}

static void
check_host_qreset_elision(void)
{
   static const struct vk_sync_type base_sync_type = {
      .size = sizeof(struct vk_drm_syncobj),
      .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
                  VK_SYNC_FEATURE_CPU_SIGNAL | VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_WAIT_ANY,
      .init = mock_sync_init,
      .finish = vk_drm_syncobj_finish,
      .signal = mock_sync_signal,
      .reset = mock_sync_reset,
   };

   struct query_test_env env;
   query_test_env_init(&env, AGX_CHIP_G17S);
   env.dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
                                 DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   env.pdev.syncobj_base_type = base_sync_type;
   env.pdev.syncobj_sync_type = base_sync_type;
   hk_gpu_waits_wrap_type(&env.pdev.syncobj_sync_type,
                          &env.pdev.syncobj_base_type);
   hk_query_stamps_init(&env.dev);
   hk_gpu_waits_init(&env.dev);

   reset_mock_syncobj();
   struct hk_queue q1, q2;
   init_fake_queue(&q1, 1, 10);
   q1.drm.timeline_value = 15;
   q1.drm.empty_wait_syncobj = 3;
   init_fake_queue(&q2, 2, 20);
   q2.drm.timeline_value = 25;
   q2.drm.empty_wait_syncobj = 4;
   mock_syncobj_points[1] = 10;
   mock_syncobj_points[2] = 20;

   alignas(8) uint64_t ts_slots[4] = {0x1111, 0x2222, 0x3333, 0x4444};
   struct hk_query_pool ts_pool;
   memset(&ts_pool, 0, sizeof(ts_pool));
   ts_pool.vk.base.type = VK_OBJECT_TYPE_QUERY_POOL;
   ts_pool.vk.query_type = VK_QUERY_TYPE_TIMESTAMP;
   ts_pool.vk.query_count = 4;
   ts_pool.query_start = 0;
   ts_pool.query_stride = sizeof(uint64_t);
   ts_pool.handle = 42;
   ts_pool.bo_map = ts_slots;

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   struct hk_cs cs;
   init_pure_ts_qreset_cmd(cmd, &cs, &env.dev, &ts_pool, 1, 2);
   assert(hk_cmd_is_pure_ts_qreset(cmd));

   /* 1. Idle pool, no waits -> host-zeroes [1..3) and elides GPU kick. */
   struct vk_command_buffer *cbs[1] = {&cmd->vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   unsigned elided = 0;
   bool untouched = true;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1 && !untouched);
   assert(ts_slots[0] == 0x1111);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE);
   assert(ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);
   assert(ts_slots[3] == 0x4444);

   /* 2. Pending GPU timestamp write on same range -> falls back to GPU (WAW). */
   ts_slots[1] = 0xaaaa;
   ts_slots[2] = 0xbbbb;
   struct hk_cs stamp_prod;
   init_cdm_cs(&stamp_prod);
   stamp_prod.timestamp.end = (struct agx_timestamp_req){
      .handle = 42,
      .offset_B = 2 * sizeof(uint64_t),
   };
   hk_query_stamps_note_cs(&env.dev, &q2, 22, &stamp_prod);

   enum hk_host_qreset_conflict reason = HK_HOST_QRESET_OK;
   assert(hk_query_stamps_host_reset_conflict(
      &env.dev, cmd->ts_qreset_inline, 1, &reason));
   assert(reason == HK_HOST_QRESET_CONFLICT_STAMP);

   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xaaaa && ts_slots[2] == 0xbbbb);

   /* Disjoint timestamp reset [0..1) on same pool still elides cleanly. */
   struct hk_cmd_buffer *cmd0 = calloc(1, sizeof(*cmd0));
   assert(cmd0);
   struct hk_cs cs0;
   init_pure_ts_qreset_cmd(cmd0, &cs0, &env.dev, &ts_pool, 0, 1);
   struct vk_command_buffer *cbs0[1] = {&cmd0->vk};
   struct vk_queue_submit submit0 = {
      .command_buffer_count = 1,
      .command_buffers = cbs0,
   };
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit0, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[0] == LIBAGX_QUERY_UNAVAILABLE);
   assert(ts_slots[1] == 0xaaaa && ts_slots[2] == 0xbbbb);

   /* Once q2 retires point 22 (via drmSyncobjQuery), [1..3) elides again. */
   mock_syncobj_points[2] = 22;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   /* 3. Pending GPU copy reading same range -> falls back to GPU (WAR). */
   ts_slots[1] = 0xcccc;
   ts_slots[2] = 0xdddd;
   struct hk_cs copy_cs;
   init_cdm_cs(&copy_cs);
   copy_cs.query_access = true;
   hk_cs_note_query_range(&copy_cs, 42, 1 * sizeof(uint64_t), sizeof(uint64_t));
   hk_query_stamps_note_cs(&env.dev, &q1, 14, &copy_cs);
   util_dynarray_fini(&copy_cs.query_access_ranges);

   reason = HK_HOST_QRESET_OK;
   assert(hk_query_stamps_host_reset_conflict(
      &env.dev, cmd->ts_qreset_inline, 1, &reason));
   assert(reason == HK_HOST_QRESET_CONFLICT_GPU_ACCESS);

   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q2, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcccc && ts_slots[2] == 0xdddd);

   /* Disjoint range [3..4) is not blocked by GPU copy of [1..2). */
   struct hk_cs cs3;
   init_pure_ts_qreset_cmd(cmd0, &cs3, &env.dev, &ts_pool, 3, 1);
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q2, &submit0, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[3] == LIBAGX_QUERY_UNAVAILABLE);

   /* Untracked GPU query access fails closed until its queue point retires. */
   mock_syncobj_points[1] = 14;
   struct hk_cs untracked_cs;
   init_cdm_cs(&untracked_cs);
   untracked_cs.query_access = true;
   untracked_cs.query_access_untracked = true;
   hk_query_stamps_note_cs(&env.dev, &q1, 15, &untracked_cs);

   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcccc);

   mock_syncobj_points[1] = 15;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   /* 4. Pending wait semaphores -> falls back to GPU reset. */
   struct vk_drm_syncobj bin_wait = {
      .base = {.type = &env.pdev.syncobj_sync_type, .flags = 0},
      .syncobj = 50,
   };
   struct vk_drm_syncobj tl_wait = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 51,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &bin_wait.base, 0) ==
          VK_SUCCESS);
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &tl_wait.base, 0) ==
          VK_SUCCESS);
   struct vk_sync_wait waits[2] = {
      {.sync = &bin_wait.base, .wait_value = 0},
      {.sync = &tl_wait.base, .wait_value = 7},
   };
   submit.wait_count = 1;
   submit.waits = &waits[0];
   ts_slots[1] = 0x5555;
   mock_syncobj_binary_signalled[50] = false;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x5555);

   /* Timeline wait below wait_value (never GPU-submitted) -> falls back. */
   submit.waits = &waits[1];
   mock_syncobj_points[51] = 6;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x5555);

   /* Earlier empty_wait_external_point pending on queue -> falls back. */
   submit.wait_count = 0;
   submit.waits = NULL;
   q1.drm.empty_wait_point = 3;
   q1.drm.empty_wait_external_point = 3;
   mock_syncobj_points[3] = 2;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x5555);
   mock_syncobj_points[3] = 3;

   /* Earlier external_wait_point pending on queue -> falls back until retired. */
   q1.drm.external_wait_point = 16;
   mock_syncobj_points[1] = 15;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x5555);
   mock_syncobj_points[1] = 16;

   /* Both waits already signalled on host -> elides cleanly. */
   mock_syncobj_binary_signalled[50] = true;
   mock_syncobj_points[51] = 7;
   submit.wait_count = 2;
   submit.waits = waits;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE);
   /* Drain mock empty_wait_point created by queue_submit_empty(). */
   mock_syncobj_points[3] = q1.drm.empty_wait_point;
   submit.wait_count = 0;
   submit.waits = NULL;

   /* 5. Non-timestamp query pools (occlusion, pipeline-stats) & mixed CBs ->
    * fall back to GPU reset. */
   struct hk_query_pool oq_pool = ts_pool;
   oq_pool.vk.query_type = VK_QUERY_TYPE_OCCLUSION;
   struct hk_cs oq_cs;
   init_pure_ts_qreset_cmd(cmd0, &oq_cs, &env.dev, &oq_pool, 0, 1);
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit0, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);

   struct hk_query_pool ps_pool = ts_pool;
   ps_pool.vk.query_type = VK_QUERY_TYPE_PIPELINE_STATISTICS;
   init_pure_ts_qreset_cmd(cmd0, &oq_cs, &env.dev, &ps_pool, 0, 1);
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));

   /* Mixed CBs (attached timestamp, barrier tail, events, user dispatch). */
   init_pure_ts_qreset_cmd(cmd0, &oq_cs, &env.dev, &ts_pool, 0, 1);
   oq_cs.timestamp.end.handle = 42;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   oq_cs.timestamp.end.handle = 0;
   cmd0->sync.req[0][HK_SYNC_CDM].prior = HK_SYNC_COMPUTE;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   cmd0->sync.req[0][HK_SYNC_CDM].prior = 0;
   cmd0->state.uses_events = true;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));
   cmd0->state.uses_events = false;
   oq_cs.stats.calls = 1;
   assert(!hk_cmd_is_pure_ts_qreset(cmd0));

   /* 6. Submit with signal semaphore and VkFence (binary + timeline) ->
    * host-zeroes and forwards queue->drm.syncobj@timeline_value to both. */
   struct vk_drm_syncobj sig_fence = {
      .base = {.type = &env.pdev.syncobj_sync_type, .flags = 0},
      .syncobj = 60,
   };
   struct vk_drm_syncobj sig_tl = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 61,
   };
   struct vk_sync_signal signals[2] = {
      {.sync = &sig_fence.base, .signal_value = 0},
      {.sync = &sig_tl.base, .signal_value = 99},
   };
   submit.signal_count = 2;
   submit.signals = signals;
   ts_slots[1] = 0x7777;
   ts_slots[2] = 0x8888;
   mock_transfer_count = 0;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);
   assert(mock_transfer_count == 2);
   assert(mock_transfers[0].dst_handle == 60 &&
          mock_transfers[0].dst_point == 0 &&
          mock_transfers[0].src_handle == q1.drm.syncobj &&
          mock_transfers[0].src_point == q1.drm.timeline_value);
   assert(mock_transfers[1].dst_handle == 61 &&
          mock_transfers[1].dst_point == 99 &&
          mock_transfers[1].src_handle == q1.drm.syncobj &&
          mock_transfers[1].src_point == q1.drm.timeline_value);

   /* 7. Leading-prefix elision in a multi-CB submission: [reset, compute]
    * elides prefix=1 (host-zeroes without signalling prematurely so remaining
    * compute CB still runs and carries signals), while [compute, reset] never
    * elides the trailing reset ahead of the compute CB. */
   struct hk_cmd_buffer *comp_cmd = calloc(1, sizeof(*comp_cmd));
   assert(comp_cmd);
   struct hk_cs comp_cs;
   init_pure_ts_qreset_cmd(comp_cmd, &comp_cs, &env.dev, &ts_pool, 0, 1);
   comp_cs.sync.kind = HK_SYNC_COMPUTE;
   comp_cs.stats.calls = 1;
   comp_cmd->ts_qreset_inline_count = 0;
   assert(!hk_cmd_is_pure_ts_qreset(comp_cmd));

   struct vk_command_buffer *prefix_cbs[2] = {&cmd->vk, &comp_cmd->vk};
   struct vk_queue_submit prefix_submit = {
      .command_buffer_count = 2,
      .command_buffers = prefix_cbs,
      .signal_count = 2,
      .signals = signals,
   };
   ts_slots[1] = 0x9999;
   ts_slots[2] = 0x8888;
   mock_transfer_count = 0;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);
   /* Signals must NOT be forwarded when trailing CBs remain for GPU submit. */
   assert(mock_transfer_count == 0);

   struct vk_command_buffer *trailing_cbs[2] = {&comp_cmd->vk, &cmd->vk};
   struct vk_queue_submit trailing_submit = {
      .command_buffer_count = 2,
      .command_buffers = trailing_cbs,
   };
   ts_slots[1] = 0x1234;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &trailing_submit,
                                         &elided, &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0x1234);

   /* 8. Pending GPU-submitted device-internal timeline wait (same-queue AND
    * cross-queue) elides on an idle range while still blocking on WAW/WAR
    * conflicts, host signals, tainted signals, shared syncs, and uses_events. */
   struct vk_drm_syncobj gpu_tl = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 70,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &gpu_tl.base, 0) ==
          VK_SUCCESS);
   mock_syncobj_points[70] = 0;

   /* Pure GPU submit on q1 signals (gpu_tl, 10). */
   struct vk_sync_signal gpu_tl_sig = {.sync = &gpu_tl.base, .signal_value = 10};
   uint64_t tok = hk_gpu_waits_begin_submit(&env.dev, 1, &gpu_tl_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &gpu_tl_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           17);
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 10));
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 11));

   /* Second queue q2 also signals (gpu_tl, 12): single-queue ordinal lowering
    * disqualifies it (foreign), yet multi-queue GPU provenance stays valid. */
   gpu_tl_sig.signal_value = 12;
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &gpu_tl_sig);
   hk_gpu_waits_end_submit(&env.dev, &q2, tok, 1, &gpu_tl_sig, VK_SUCCESS,
                           HK_GPU_WAITS_PURE_GPU_INTERNAL, 26);
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 12));

   /* Leading-prefix [reset, compute] waiting on pending (gpu_tl, 12) elides! */
   struct vk_sync_wait gpu_tl_wait = {.sync = &gpu_tl.base, .wait_value = 12};
   prefix_submit.wait_count = 1;
   prefix_submit.waits = &gpu_tl_wait;
   ts_slots[1] = 0xfeed;
   ts_slots[2] = 0xbeef;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   /* Same pending (gpu_tl, 12) wait when q2 has an in-flight stamp write on
    * [1..3) MUST still fall back (WAW safe!). */
   ts_slots[1] = 0xcafe;
   ts_slots[2] = 0xbabe;
   hk_query_stamps_note_cs(&env.dev, &q2, 26, &stamp_prod);
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcafe && ts_slots[2] == 0xbabe);
   mock_syncobj_points[2] = 26;

   /* In-flight uses_events untracked access blocks host-zero until retired. */
   hk_query_stamps_note_untracked_access(&env.dev, &q2, 27);
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcafe);
   mock_syncobj_points[2] = 27;

   /* Host vkSignalSemaphore clears prior gpu_only_value (unsignalled 14 fails),
    * while a later pure GPU signal of 15 recovers cleanly on the same timeline
    * (and unsignalled 16 still fails). */
   assert(env.pdev.syncobj_sync_type.signal(&env.dev.vk, &gpu_tl.base, 13) ==
          VK_SUCCESS);
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 12));
   gpu_tl_wait.wait_value = 14;
   elided = 99;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 0);
   assert(ts_slots[1] == 0xcafe);

   gpu_tl_sig.signal_value = 15;
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &gpu_tl_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &gpu_tl_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           18);
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 15));
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_tl.base, 16));
   gpu_tl_wait.wait_value = 15;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   /* Transient taint via hk_gpu_waits_taint_signals (external wait in causal
    * cone at point 5) blocks both 5 and a later pure GPU signal 6 while
    * point 5 is still pending, then recovers once point 5 retires on host. */
   struct vk_drm_syncobj tainted_tl = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = 71,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &tainted_tl.base, 0) ==
          VK_SUCCESS);
   mock_syncobj_points[71] = 0;
   struct vk_sync_signal tainted_sig = {
      .sync = &tainted_tl.base,
      .signal_value = 5,
   };
   hk_gpu_waits_taint_signals(&env.dev, 1, &tainted_sig);
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &tainted_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &tainted_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 19);
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &tainted_tl.base, 5));

   tainted_sig.signal_value = 6;
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &tainted_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &tainted_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           20);
   /* Still blocked while external-wait point 5 hasn't retired on host. */
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &tainted_tl.base, 6));
   /* Once point 5 reaches host, pure GPU signal 6 is cleanly accepted! */
   mock_syncobj_points[71] = 5;
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &tainted_tl.base, 6));
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &tainted_tl.base, 7));

   /* Shared timeline never counts as device-internal GPU-submitted. */
   struct vk_drm_syncobj shared_tl = {
      .base = {.type = &env.pdev.syncobj_sync_type,
               .flags = VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHARED},
      .syncobj = 72,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &shared_tl.base, 0) ==
          VK_SUCCESS);
   struct vk_sync_signal shared_sig = {
      .sync = &shared_tl.base,
      .signal_value = 5,
   };
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &shared_sig);
   hk_gpu_waits_end_submit(&env.dev, &q1, tok, 1, &shared_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           20);
   assert(!hk_gpu_waits_is_gpu_submitted(&env.dev, &shared_tl.base, 5));

   /* Pure GPU-submitted binary semaphore wait also elides on idle pool. */
   struct vk_drm_syncobj gpu_bin = {
      .base = {.type = &env.pdev.syncobj_sync_type, .flags = 0},
      .syncobj = 73,
   };
   assert(env.pdev.syncobj_sync_type.init(&env.dev.vk, &gpu_bin.base, 0) ==
          VK_SUCCESS);
   mock_syncobj_binary_signalled[73] = false;
   struct vk_sync_signal gpu_bin_sig = {.sync = &gpu_bin.base, .signal_value = 0};
   tok = hk_gpu_waits_begin_submit(&env.dev, 1, &gpu_bin_sig);
   hk_gpu_waits_end_submit(&env.dev, &q2, tok, 1, &gpu_bin_sig, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL |
                              HK_GPU_WAITS_PURE_GPU_INTERNAL,
                           28);
   assert(hk_gpu_waits_is_gpu_submitted(&env.dev, &gpu_bin.base, 0));
   struct vk_sync_wait gpu_bin_wait = {.sync = &gpu_bin.base, .wait_value = 0};
   prefix_submit.waits = &gpu_bin_wait;
   ts_slots[1] = 0x4242;
   ts_slots[2] = 0x4343;
   elided = 0;
   assert(hk_queue_try_host_reset_submit(&env.dev, &q1, &prefix_submit, &elided,
                                         &untouched) == VK_SUCCESS);
   assert(elided == 1);
   assert(ts_slots[1] == LIBAGX_QUERY_UNAVAILABLE &&
          ts_slots[2] == LIBAGX_QUERY_UNAVAILABLE);

   free(comp_cmd);
   free(cmd0);
   free(cmd);
   hk_gpu_waits_finish(&env.dev);
   hk_query_stamps_finish(&env.dev);
   query_test_env_fini(&env);
}

static struct hk_cmd_buffer *
alloc_test_cmdbuf(struct hk_device *dev)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   return cmd;
}

static void
check_pre_gfx_no_forward_wait(void)
{
   struct hk_device dev = {0};

   /* 1. No prior render: kept in-pass barrier leaves gfx in pass_req, and
    *    pre_gfx (seq = gfx - 1) must not record a forward wait on gfx. */
   {
      struct hk_cmd_buffer *cb_pre = alloc_test_cmdbuf(&dev);
      cb_pre->sync.next_seq = 4;
      hk_sync_begin_rendering(cb_pre, false);

      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb_pre;
      list_addtail(&gfx_cs.node, &cb_pre->control_streams);
      cb_pre->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb_pre, &gfx_cs, &cb_pre->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 6);
      assert(!gfx_cs.m5_ordered);

      /* Kept in-pass barrier puts gfx (seq 6) into pass_req[HK_SYNC_GFX]. */
      hk_sync_pass_barrier(cb_pre, HK_SYNC_GFX, HK_SYNC_GFX);

      /* Subsequent draw opens pre_gfx (seq = gfx->sync.seq - 1 = 5). */
      struct hk_cs pre_cs;
      init_cdm_cs(&pre_cs);
      pre_cs.cmd = cb_pre;
      list_addtail(&pre_cs.node, &gfx_cs.node);
      cb_pre->current_cs.pre_gfx = &pre_cs;
      hk_sync_stream_created(cb_pre, &pre_cs, &cb_pre->current_cs.pre_gfx,
                             true);
      assert(pre_cs.sync.seq == 5);
      /* pre_gfx (seq 5) must not wait on gfx (seq 6). */
      assert(pre_cs.sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(pre_cs.sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      /* gfx (seq 6) waits on pre_gfx (seq 5). */
      assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre_cs);
      free(cb_pre);
   }

   /* 2. Prior render before this pass: clamping drops only the impossible
    *    forward wait on gfx (seq 6) and preserves the dependency on the
    *    latest VDM stream strictly before pre_gfx (prev_gfx, seq 2). */
   {
      struct hk_cmd_buffer *cb_pre = alloc_test_cmdbuf(&dev);
      hk_sync_begin_rendering(cb_pre, false);

      struct hk_cs prev_gfx;
      init_vdm_cs(&prev_gfx);
      prev_gfx.cmd = cb_pre;
      list_addtail(&prev_gfx.node, &cb_pre->control_streams);
      cb_pre->current_cs.gfx = &prev_gfx;
      hk_sync_stream_created(cb_pre, &prev_gfx, &cb_pre->current_cs.gfx,
                             false);
      assert(prev_gfx.sync.seq == 2);
      cb_pre->current_cs.gfx = NULL;
      hk_sync_end_rendering(cb_pre, false);

      hk_sync_barrier(cb_pre, HK_SYNC_GFX, HK_SYNC_GFX);

      hk_sync_begin_rendering(cb_pre, false);
      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb_pre;
      list_addtail(&gfx_cs.node, &cb_pre->control_streams);
      cb_pre->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb_pre, &gfx_cs, &cb_pre->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 4);
      assert(!gfx_cs.m5_ordered);

      hk_sync_pass_barrier(cb_pre, HK_SYNC_GFX, HK_SYNC_GFX);

      struct hk_cs pre_cs;
      init_cdm_cs(&pre_cs);
      pre_cs.cmd = cb_pre;
      list_addtail(&pre_cs.node, &gfx_cs.node);
      cb_pre->current_cs.pre_gfx = &pre_cs;
      hk_sync_stream_created(cb_pre, &pre_cs, &cb_pre->current_cs.pre_gfx,
                             true);
      assert(pre_cs.sync.seq == 3);
      assert(pre_cs.sync.dep[HK_SYNC_VDM].cut == &prev_gfx);
      assert(pre_cs.sync.dep_ta[HK_SYNC_VDM].cut == &prev_gfx);
      assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre_cs);
      free(cb_pre);
   }
}

static void
check_pre_gfx_rotated_order(void)
{
   struct hk_device dev = {0};

   /* 1. Rotated pre_gfx streams for the same non-m5_ordered render share
    *    sync.seq and are ordered by sync.pre_seq. A dependency recorded on
    *    pre1 via hk_sync_after_stream() must be retained by pre2 while still
    *    clamping the forward wait on gfx. */
   {
      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&dev);
      cb->sync.next_seq = 4;
      hk_sync_begin_rendering(cb, false);

      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb;
      list_addtail(&gfx_cs.node, &cb->control_streams);
      cb->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb, &gfx_cs, &cb->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 6);
      assert(!gfx_cs.m5_ordered);

      hk_sync_pass_barrier(cb, HK_SYNC_GFX, HK_SYNC_GFX);

      struct hk_cs pre1;
      init_cdm_cs(&pre1);
      pre1.cmd = cb;
      list_addtail(&pre1.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre1;
      hk_sync_stream_created(cb, &pre1, &cb->current_cs.pre_gfx, true);
      assert(pre1.sync.seq == 5 && pre1.sync.pre_seq == 1);
      assert(pre1.sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre1);

      hk_sync_after_stream(cb, &pre1, HK_SYNC_GFX);

      /* Rotate pre_gfx (e.g. g18_dispatch_sealed) for the same render. */
      struct hk_cs pre2;
      init_cdm_cs(&pre2);
      pre2.cmd = cb;
      list_addtail(&pre2.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre2;
      hk_sync_stream_created(cb, &pre2, &cb->current_cs.pre_gfx, true);
      assert(pre2.sync.seq == 5 && pre2.sync.pre_seq == 2);
      assert(pre2.sync.dep[HK_SYNC_CDM].cut == &pre1);
      assert(pre2.sync.dep_ta[HK_SYNC_CDM].cut == &pre1);
      assert(pre2.sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(pre2.sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre2);
      free(cb);
   }

   /* 2. latest_before() and st->internal clamping compare (sync.seq, pre_seq):
    *    clamping a later CDM cut falls back to the latest earlier pre_gfx
    *    (pre2, not pre1 or an earlier CDM stream), and an st->internal cut on
    *    an earlier pre_gfx is preserved without mutating st->internal. */
   {
      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&dev);

      struct hk_cs early_cdm;
      init_cdm_cs(&early_cdm);
      early_cdm.cmd = cb;
      list_addtail(&early_cdm.node, &cb->control_streams);
      cb->current_cs.cs = &early_cdm;
      hk_sync_stream_created(cb, &early_cdm, &cb->current_cs.cs, true);
      assert(early_cdm.sync.seq == 1);
      cb->current_cs.cs = NULL;

      hk_sync_begin_rendering(cb, false);

      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb;
      list_addtail(&gfx_cs.node, &cb->control_streams);
      cb->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb, &gfx_cs, &cb->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 3);

      struct hk_cs pre1;
      init_cdm_cs(&pre1);
      pre1.cmd = cb;
      list_addtail(&pre1.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre1;
      hk_sync_stream_created(cb, &pre1, &cb->current_cs.pre_gfx, true);
      assert(pre1.sync.seq == 2 && pre1.sync.pre_seq == 1);

      struct hk_cs pre2;
      init_cdm_cs(&pre2);
      pre2.cmd = cb;
      list_addtail(&pre2.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre2;
      hk_sync_stream_created(cb, &pre2, &cb->current_cs.pre_gfx, true);
      assert(pre2.sync.seq == 2 && pre2.sync.pre_seq == 2);

      struct hk_cs post_cs;
      init_cdm_cs(&post_cs);
      post_cs.cmd = cb;
      list_addtail(&post_cs.node, &cb->control_streams);
      cb->current_cs.post_gfx = &post_cs;
      hk_sync_stream_created(cb, &post_cs, &cb->current_cs.post_gfx, true);
      assert(post_cs.sync.seq == 4);

      cb->sync.internal_active = true;
      cb->sync.internal[HK_SYNC_VDM].cut = &gfx_cs;
      cb->sync.internal[HK_SYNC_CDM].cut = &post_cs;

      struct hk_cs pre3;
      init_cdm_cs(&pre3);
      pre3.cmd = cb;
      list_addtail(&pre3.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre3;
      hk_sync_stream_created(cb, &pre3, &cb->current_cs.pre_gfx, true);
      assert(pre3.sync.seq == 2 && pre3.sync.pre_seq == 3);
      assert(pre3.sync.dep[HK_SYNC_CDM].cut == &pre2);
      assert(pre3.sync.dep[HK_SYNC_VDM].cut == NULL);
      assert(cb->sync.internal[HK_SYNC_CDM].cut == &post_cs);
      assert(cb->sync.internal[HK_SYNC_VDM].cut == &gfx_cs);

      cb->sync.internal[HK_SYNC_CDM].cut = &pre2;

      struct hk_cs pre4;
      init_cdm_cs(&pre4);
      pre4.cmd = cb;
      list_addtail(&pre4.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre4;
      hk_sync_stream_created(cb, &pre4, &cb->current_cs.pre_gfx, true);
      assert(pre4.sync.seq == 2 && pre4.sync.pre_seq == 4);
      assert(pre4.sync.dep[HK_SYNC_CDM].cut == &pre2);
      assert(pre4.sync.dep[HK_SYNC_VDM].cut == NULL);
      free(cb);
   }

   /* 3. hk_sync_order_xfer() compares (sync.seq, pre_seq): an earlier pre_gfx
    *    orders a later pre_gfx on the same render, while a later pre_gfx does
    *    not create a forward wait on an earlier one. */
   {
      struct hk_cmd_buffer *cb = alloc_test_cmdbuf(&dev);
      cb->sync.next_seq = 4;
      hk_sync_begin_rendering(cb, false);

      struct hk_cs gfx_cs;
      init_vdm_cs(&gfx_cs);
      gfx_cs.cmd = cb;
      list_addtail(&gfx_cs.node, &cb->control_streams);
      cb->current_cs.gfx = &gfx_cs;
      hk_sync_stream_created(cb, &gfx_cs, &cb->current_cs.gfx, false);
      assert(gfx_cs.sync.seq == 6);

      struct hk_cs pre1;
      init_cdm_cs(&pre1);
      pre1.cmd = cb;
      list_addtail(&pre1.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre1;
      hk_sync_stream_created(cb, &pre1, &cb->current_cs.pre_gfx, true);
      assert(pre1.sync.seq == 5 && pre1.sync.pre_seq == 1);

      struct hk_cs pre2;
      init_cdm_cs(&pre2);
      pre2.cmd = cb;
      list_addtail(&pre2.node, &gfx_cs.node);
      cb->current_cs.pre_gfx = &pre2;
      hk_sync_stream_created(cb, &pre2, &cb->current_cs.pre_gfx, true);
      assert(pre2.sync.seq == 5 && pre2.sync.pre_seq == 2);
      assert(pre2.sync.dep[HK_SYNC_CDM].cut == NULL);

      hk_sync_order_xfer(cb, &pre1);
      assert(pre2.sync.dep[HK_SYNC_CDM].cut == &pre1);
      assert(pre2.sync.dep_ta[HK_SYNC_CDM].cut == &pre1);

      cb->current_cs.pre_gfx = &pre1;
      hk_sync_order_xfer(cb, &pre2);
      assert(pre1.sync.dep[HK_SYNC_CDM].cut == NULL);
      assert(pre1.sync.dep_ta[HK_SYNC_CDM].cut == NULL);
      free(cb);
   }
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (strcmp(argv[1], "--check-results-bounds") == 0) {
         check_results_bounds();
      } else if (strcmp(argv[1], "--check-reset-oob") == 0) {
         check_reset_oob();
      } else if (strcmp(argv[1], "--check-begin-indexed-oob") == 0) {
         check_begin_indexed_oob();
      } else if (strcmp(argv[1], "--check-copy-agx2-bounds") == 0) {
         check_copy_agx2_bounds();
      } else if (strcmp(argv[1], "--check-victim-not-ready") == 0) {
         check_victim_not_ready();
      } else if (strcmp(argv[1], "--check-host-qreset-elision") == 0) {
         check_host_qreset_elision();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      return 0;
   }
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.dev.fd = -1;
   dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   hk_query_stamps_init(&dev);

   struct hk_queue q1, q2;
   reset_mock_syncobj();
   init_fake_queue(&q1, 1, 10);
   init_fake_queue(&q2, 2, 20);
   mock_syncobj_points[1] = 10;
   mock_syncobj_points[2] = 20;

   /* Feature-gated off: note_cs is a no-op and conflict fails closed. */
   struct hk_device dev_off;
   memset(&dev_off, 0, sizeof(dev_off));
   dev_off.dev.fd = -1;
   hk_query_stamps_init(&dev_off);
   struct hk_cs prod_off;
   init_cdm_cs(&prod_off);
   prod_off.timestamp.end = (struct agx_timestamp_req){ .handle = 7, .offset_B = 16 };
   hk_query_stamps_note_cs(&dev_off, &q1, 11, &prod_off);
   assert(dev_off.query_stamps.pending.size == 0);
   struct hk_cs cons_off;
   init_cdm_cs(&cons_off);
   assert(hk_query_stamps_conflict(&dev_off, &q1, 12, &cons_off));
   hk_query_stamps_finish(&dev_off);

   /* Pending CDM end timestamp on handle 7, offset 16 (bytes [16, 24)), point 11. */
   struct hk_cs prod_cdm;
   init_cdm_cs(&prod_cdm);
   prod_cdm.timestamp.end = (struct agx_timestamp_req){
      .handle = 7,
      .offset_B = 16,
   };
   hk_query_stamps_note_cs(&dev, &q1, 11, &prod_cdm);

   /* Pending VDM oq_stamp on handle 8, offset 32 (bytes [32, 40)), point 21. */
   struct hk_cs prod_vdm;
   init_vdm_cs(&prod_vdm);
   prod_vdm.oq_stamp[2] = (struct agx_timestamp_req){
      .handle = 8,
      .offset_B = 32,
   };
   hk_query_stamps_note_cs(&dev, &q2, 21, &prod_vdm);

   /* Disjoint range on same handle -> no conflict. */
   struct hk_cs cons;
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 7, 0, 16);
   hk_cs_note_query_range(&cons, 7, 24, 16);
   /* Recorded words decide the flag only: query_access stays "copy or
    * reset" for its other users (sibling kicks, packing). */
   assert(!cons.query_access);
   assert(!cons.query_access_untracked);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* A copy of an unbound pool (handle 0) records no word: no conflict. */
   init_cdm_cs(&cons);
   cons.query_access = true;
   hk_cs_note_query_range(&cons, 0, 0, 0);
   assert(!cons.query_access_ranges.size && !cons.query_access_untracked);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Overlapping range on handle 7 -> conflict while point 11 > signalled 10.
    * Checking from the same in-progress submission (point 11) must return
    * conflict without issuing any drmSyncobjQuery ioctl. */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 7, 8, 16);
   mock_syncobj_total_calls = 0;
   assert(hk_query_stamps_conflict(&dev, &q1, 11, &cons));
   assert(mock_syncobj_total_calls == 0);
   assert(hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   assert(mock_syncobj_calls[1] == 1);

   /* Once q1 advances past point 11, the pending entry retires and clears. */
   p_atomic_set(&q1.drm.signalled_value, 11);
   assert(!hk_query_stamps_conflict(&dev, &q1, 12, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Overlapping VDM oq_stamp on handle 8 -> conflict until unbound or cleared. */
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 8, 32, 8);
   assert(hk_query_stamps_conflict(&dev, &q2, 22, &cons));

   /* Unbinding handle 8 removes its pending entries. */
   hk_query_stamps_unbind(&dev, 8);
   assert(!hk_query_stamps_conflict(&dev, &q2, 22, &cons));

   /* Re-add handle 8 on q2 and clear q2. */
   hk_query_stamps_note_cs(&dev, &q2, 22, &prod_vdm);
   assert(hk_query_stamps_conflict(&dev, &q2, 23, &cons));
   hk_query_stamps_clear_queue(&dev, &q2);
   assert(!hk_query_stamps_conflict(&dev, &q2, 23, &cons));

   /* Untracked access always fails closed. */
   cons.query_access_untracked = true;
   assert(hk_query_stamps_conflict(&dev, &q2, 23, &cons));
   util_dynarray_fini(&cons.query_access_ranges);

   /* Merging CDM streams preserves query_access_ranges and untracked flag. */
   struct hk_cs a, b;
   init_cdm_cs(&a);
   init_cdm_cs(&b);
   uint8_t dummy_a[4096] = {0}, dummy_b[64] = {0};
   a.start = a.current = dummy_a;
   a.end = dummy_a + sizeof(dummy_a);
   b.start = dummy_b;
   b.current = dummy_b + 16;
   b.end = dummy_b + sizeof(dummy_b);
   hk_query_stamps_note_cs(&dev, &q2, 23, &prod_vdm);
   hk_cs_note_query_range(&b, 8, 32, 8);
   hk_cs_merge_cdm_until(&a, &b, b.current);
   assert(!a.query_access);
   assert(!a.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &a));
   util_dynarray_fini(&a.query_access_ranges);
   util_dynarray_fini(&b.query_access_ranges);
   util_dynarray_fini(&a.compute_resources);
   util_dynarray_fini(&b.compute_resources);

   /* Merging an untracked CDM stream propagates query_access_untracked. */
   init_cdm_cs(&a);
   init_cdm_cs(&b);
   a.start = a.current = dummy_a;
   a.end = dummy_a + sizeof(dummy_a);
   b.start = dummy_b;
   b.current = dummy_b + 16;
   b.end = dummy_b + sizeof(dummy_b);
   b.query_access = true;
   b.query_access_untracked = true;
   hk_cs_merge_cdm_until(&a, &b, b.current);
   assert(a.query_access);
   assert(a.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &a));
   util_dynarray_fini(&a.query_access_ranges);
   util_dynarray_fini(&b.query_access_ranges);
   util_dynarray_fini(&a.compute_resources);
   util_dynarray_fini(&b.compute_resources);

   /* Fallback bound occlusion store (imm_write_query_ranges without oq_stamps)
    * records its range even with 64-bit offsets above 4 GiB. */
   init_cdm_cs(&cons);
   hk_cs_note_imm_write_query_range(&cons, 8, 32, 8);
   hk_cs_note_imm_write_query_range(&cons, 9, UINT64_C(0x100000020), 8);
   util_dynarray_foreach(&cons.imm_write_query_ranges,
                         struct hk_query_access_range, r) {
      hk_cs_note_query_range(&cons, r->handle, r->start_B, r->end_B - r->start_B);
   }
   assert(!cons.query_access_untracked);
   assert(hk_query_stamps_conflict(&dev, &q2, 24, &cons));
   util_dynarray_fini(&cons.imm_write_query_ranges);
   util_dynarray_fini(&cons.query_access_ranges);

   /* Large burst of distinct pending stamps grows the hash index cleanly,
    * deduplicates repeat updates in place, and shrinks cleanly on unbind. */
   for (unsigned k = 0; k < 2048; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 100,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 100, &p);
   }
   const size_t after_burst = dev.query_stamps.pending.size;
   assert(dev.query_stamps.slot_cap >= 4096);
   assert(dev.query_stamps.prune_threshold >= 2048);
   for (unsigned k = 0; k < 2048; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 100,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 101, &p);
   }
   assert(dev.query_stamps.pending.size == after_burst);
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 100, 2047 * 8, 8);
   assert(hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   p_atomic_set(&q1.drm.signalled_value, 100);
   assert(hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   p_atomic_set(&q1.drm.signalled_value, 101);
   assert(!hk_query_stamps_conflict(&dev, &q1, 102, &cons));
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 100);

   /* More than 32 distinct queues exercise heap growth in the per-call
    * queried-queue cache: retire 2 overlapping stamps per queue across 40
    * queues via drmSyncobjQuery and verify exactly 1 ioctl per queue. */
   reset_mock_syncobj();
   struct hk_queue many_queues[40];
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q) {
      const uint32_t handle = 10u + q;
      init_fake_queue(&many_queues[q], handle, 5);
      mock_syncobj_points[handle] = 5;
      for (unsigned k = 0; k < 2; ++k) {
         struct hk_cs p;
         init_cdm_cs(&p);
         p.timestamp.end = (struct agx_timestamp_req){
            .handle = 200,
            .offset_B = (q * 2 + k) * 8,
         };
         hk_query_stamps_note_cs(&dev, &many_queues[q], 6, &p);
      }
   }
   /* Now advance the mock kernel timeline on all 40 queues without updating
    * cached signalled_value, so the conflict check must query all 40 queues,
    * growing hk_query_queue_set past its 32-queue inline buffer. */
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q) {
      const uint32_t handle = 10u + q;
      mock_syncobj_points[handle] = 6;
      mock_syncobj_calls[handle] = 0;
   }
   mock_syncobj_total_calls = 0;
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 200, 0, ARRAY_SIZE(many_queues) * 16);
   assert(!hk_query_stamps_conflict(&dev, &many_queues[0], 7, &cons));
   assert(mock_syncobj_total_calls == ARRAY_SIZE(many_queues));
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q)
      assert(mock_syncobj_calls[10u + q] == 1);
   util_dynarray_fini(&cons.query_access_ranges);
   for (unsigned q = 0; q < ARRAY_SIZE(many_queues); ++q)
      hk_query_stamps_clear_queue(&dev, &many_queues[q]);

   /* Conflict scan budget: a retired stamp followed by > 4096 live stamps
    * fails closed in O(1) bounded time without retiring in place or rebuilding
    * the hash index under the lock. Keep point 199 unsignalled while inserting
    * all stamps so insertion-time pruning cannot remove it before the checks. */
   p_atomic_set(&q1.drm.signalled_value, 198);
   mock_syncobj_points[1] = 198;
   const size_t base_budget_size = dev.query_stamps.pending.size;
   {
      struct hk_cs retired;
      init_cdm_cs(&retired);
      retired.timestamp.end = (struct agx_timestamp_req){
         .handle = 300,
         .offset_B = 0,
      };
      hk_query_stamps_note_cs(&dev, &q1, 199, &retired);
   }
   const size_t entry_size = dev.query_stamps.pending.size - base_budget_size;
   assert(entry_size > 0);
   for (unsigned k = 1; k <= 4200; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 300,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 200, &p);
   }
   const size_t before_budget_check = dev.query_stamps.pending.size;
   assert(before_budget_check == base_budget_size + 4201 * entry_size);
   p_atomic_set(&q1.drm.signalled_value, 199);
   mock_syncobj_points[1] = 199;
   uint32_t *const slot_index_before = dev.query_stamps.slot_index;
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 300, 0, 8);
   assert(hk_query_stamps_conflict(&dev, &q1, 201, &cons));
   assert(dev.query_stamps.pending.size == before_budget_check);
   assert(dev.query_stamps.slot_index == slot_index_before);
   util_dynarray_fini(&cons.query_access_ranges);
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 301, 0, 8);
   assert(hk_query_stamps_conflict(&dev, &q1, 201, &cons));
   assert(dev.query_stamps.pending.size == before_budget_check);
   assert(dev.query_stamps.slot_index == slot_index_before);
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 300);

   /* Fixed-size query pool reuse: once a startup burst populates > 4096 slots
    * and those stamps retire, reusing existing slots (in-place updates with no
    * new insertions) must amortize-prune the retired entries so subsequent
    * disjoint conflict checks do not stay wedged above the 4096 scan budget. */
   p_atomic_set(&q1.drm.signalled_value, 209);
   mock_syncobj_points[1] = 209;
   for (unsigned k = 0; k < 4200; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 302,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 210, &p);
   }
   assert(dev.query_stamps.pending_count >= 4200);
   p_atomic_set(&q1.drm.signalled_value, 210);
   mock_syncobj_points[1] = 210;
   for (unsigned k = 0; k < 512; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 302,
         .offset_B = (k % 32) * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 211, &p);
   }
   assert(dev.query_stamps.pending_count <= 32 + 16);
   init_cdm_cs(&cons);
   hk_cs_note_query_range(&cons, 302, 40 * 8, 8);
   assert(!hk_query_stamps_conflict(&dev, &q1, 212, &cons));
   util_dynarray_fini(&cons.query_access_ranges);
   hk_query_stamps_unbind(&dev, 302);

   /* Capped prune_threshold: after a 2500-stamp burst, prune_threshold stays
    * bounded (count + 512) instead of doubling to 5000, so retired entries
    * prune well before accumulating past HK_QUERY_STAMPS_CONFLICT_BUDGET. */
   p_atomic_set(&q1.drm.signalled_value, 219);
   mock_syncobj_points[1] = 219;
   for (unsigned k = 0; k < 2500; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 303,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 220, &p);
   }
   assert(dev.query_stamps.prune_threshold <= 3100);
   p_atomic_set(&q1.drm.signalled_value, 220);
   mock_syncobj_points[1] = 220;
   for (unsigned k = 2500; k < 3100; ++k) {
      struct hk_cs p;
      init_cdm_cs(&p);
      p.timestamp.end = (struct agx_timestamp_req){
         .handle = 303,
         .offset_B = k * 8,
      };
      hk_query_stamps_note_cs(&dev, &q1, 221, &p);
   }
   assert(dev.query_stamps.pending_count <= 600 + 16);
   hk_query_stamps_unbind(&dev, 303);

   /* Oversized timestamp pool (> 4 GiB) is rejected at creation time rather
    * than failing recording with VK_ERROR_FEATURE_NOT_PRESENT. */
   struct vk_instance dummy_inst;
   struct vk_physical_device dummy_phys;
   memset(&dummy_inst, 0, sizeof(dummy_inst));
   memset(&dummy_phys, 0, sizeof(dummy_phys));
   dummy_inst.base.type = VK_OBJECT_TYPE_INSTANCE;
   dummy_inst.base.client_visible = true;
   list_inithead(&dummy_inst.debug_utils.callbacks);
   mtx_init(&dummy_inst.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&dummy_inst.debug_report.callbacks);
   mtx_init(&dummy_inst.debug_report.callbacks_mutex, mtx_plain);
   dummy_phys.instance = &dummy_inst;
   dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev.vk.base.device = &dev.vk;
   dev.vk.physical = &dummy_phys;
   dev.vk.alloc = *vk_default_allocator();
   VkQueryPool huge_pool = VK_NULL_HANDLE;
   VkQueryPoolCreateInfo huge_ci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 0x30000000u,
   };
   assert(hk_CreateQueryPool(hk_device_to_handle(&dev), &huge_ci, NULL,
                             &huge_pool) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(huge_pool == VK_NULL_HANDLE);
   mtx_destroy(&dummy_inst.debug_report.callbacks_mutex);
   mtx_destroy(&dummy_inst.debug_utils.callbacks_mutex);

   /* Dispatched immediate writes must drain imm_write_query_ranges and
    * imm_write_query_untracked after promoting them into query_access_*,
    * so a later non-query immediate write that rotates to another stream
    * does not inherit stale already-dispatched query ranges or untracked state. */
   {
      struct hk_cmd_buffer *imm_cmd = calloc(1, sizeof(*imm_cmd));
      assert(imm_cmd);
      imm_cmd->vk.base.device = &dev.vk;

      struct hk_cs imm_a, imm_b, imm_c;
      init_cdm_cs(&imm_a);
      init_cdm_cs(&imm_b);
      init_cdm_cs(&imm_c);
      imm_a.sync.seq = 1;
      imm_b.sync.seq = 2;
      imm_c.sync.seq = 3;
      hk_drm_attachment_set_init(&imm_a.compute_attachments);
      hk_drm_attachment_set_init(&imm_b.compute_attachments);
      hk_drm_attachment_set_init(&imm_c.compute_attachments);

      struct util_dynarray writes = UTIL_DYNARRAY_INIT;
      struct libagx_imm_write w = {
         .address = 0x100000,
         .value = 1,
      };
      util_dynarray_append(&writes, w);

      /* Same-stream dispatch promotes the query range and clears pending
       * imm_write_query_ranges so a later rotation stays query-free. */
      hk_cs_note_imm_write_query_range(&imm_a, 8, 32, 8);
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_a, &writes);
      assert(imm_a.query_access_ranges.size > 0);
      assert(hk_query_stamps_conflict(&dev, &q2, 24, &imm_a));
      assert(imm_a.imm_write_query_ranges.size == 0);
      assert(!imm_a.imm_write_query_untracked);

      /* Later non-query write rotating imm_a -> imm_b must not copy imm_a's
       * already-dispatched query range onto imm_b. */
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_b, &writes);
      assert(imm_b.query_access_ranges.size == 0);
      assert(!imm_b.query_access_untracked);
      assert(!hk_query_stamps_conflict(&dev, &q2, 24, &imm_b));
      assert(imm_b.imm_write_query_ranges.size == 0);
      assert(!imm_b.imm_write_query_untracked);

      /* Untracked imm_write_query_untracked dispatched across a rotation
       * imm_a -> imm_b must drain on imm_b too so a further rotation to imm_c
       * does not mark imm_c untracked. */
      imm_a.imm_write_query_untracked = true;
      hk_finish_dispatched_imm_writes(imm_cmd, &imm_a, &imm_b, &writes);
      assert(!imm_a.imm_write_query_untracked);
      assert(imm_b.query_access_untracked);
      assert(!imm_b.imm_write_query_untracked);

      hk_finish_dispatched_imm_writes(imm_cmd, &imm_b, &imm_c, &writes);
      assert(!imm_c.query_access_untracked);
      assert(!imm_c.imm_write_query_untracked);
      assert(!hk_query_stamps_conflict(&dev, &q2, 24, &imm_c));

      util_dynarray_fini(&writes);
      util_dynarray_fini(&imm_a.query_access_ranges);
      util_dynarray_fini(&imm_a.imm_write_query_ranges);
      util_dynarray_fini(&imm_b.query_access_ranges);
      util_dynarray_fini(&imm_b.imm_write_query_ranges);
      util_dynarray_fini(&imm_c.query_access_ranges);
      util_dynarray_fini(&imm_c.imm_write_query_ranges);
      free(imm_cmd);
   }

   /* Query-access CDM stream isolation helpers: user compute dispatches must
    * not piggyback onto a query-access CDM stream, and bound query meta
    * operations must close a query-free user compute stream while keeping
    * back-to-back query meta commands coalesced. */
   {
      struct hk_cmd_buffer *qcmd = calloc(1, sizeof(*qcmd));
      assert(qcmd);
      qcmd->vk.base.device = &dev.vk;
      list_inithead(&qcmd->control_streams);

      uint32_t qcs_buf[64];
      struct hk_cs qcs;
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.stats.calls = 1;
      qcmd->current_cs.cs = &qcs;

      assert(!hk_cs_has_query_access(NULL));
      assert(!hk_cs_has_query_access(&qcs));

      /* Query-free stream is left open by hk_cmd_split_query_access_cs(). */
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);

      /* Bound query meta splits a query-free user compute stream when
       * NO_QUERY_ACCESS is supported, unless pool_handle == 0 or pin_cs. */
      dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_compute_before_query_access(qcmd, 0);
      assert(qcmd->current_cs.cs == &qcs);

      qcmd->sync.pin_cs = true;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->sync.pin_cs = false;

      qcs.stats.calls = 0;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      qcs.stats.calls = 1;
      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == NULL);

      /* Already query-access stream stays coalesced across back-to-back query
       * meta commands, and is split when a user compute dispatch arrives. */
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.stats.calls = 1;
      hk_cs_note_query_range(&qcs, 8, 32, 8);
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;

      hk_cmd_split_compute_before_query_access(qcmd, 8);
      assert(qcmd->current_cs.cs == &qcs);

      qcmd->in_meta = true;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->in_meta = false;

      qcmd->sync.pin_cs = true;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      qcmd->sync.pin_cs = false;

      dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == &qcs);
      dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      /* Untracked and pending imm_write query access also trigger splitting. */
      util_dynarray_fini(&qcs.query_access_ranges);
      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.query_access_untracked = true;
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      hk_cs_note_imm_write_query_range(&qcs, 8, 32, 8);
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);
      util_dynarray_fini(&qcs.imm_write_query_ranges);

      init_cdm_cs(&qcs);
      qcs.current = qcs_buf;
      qcs.end = qcs_buf + ARRAY_SIZE(qcs_buf);
      qcs.stats.cmds = 1;
      qcs.imm_write_query_untracked = true;
      assert(hk_cs_has_query_access(&qcs));
      qcmd->current_cs.cs = &qcs;
      hk_cmd_split_query_access_cs(qcmd);
      assert(qcmd->current_cs.cs == NULL);

      free(qcmd);
   }

   hk_query_stamps_finish(&dev);
   check_results_bounds();
   check_reset_oob();
   check_begin_indexed_oob();
   check_copy_agx2_bounds();
   check_victim_not_ready();
   check_host_qreset_elision();
   check_pre_gfx_no_forward_wait();
   check_pre_gfx_rotated_order();
   puts("hk_query_stamps: ok");
   return 0;
}
