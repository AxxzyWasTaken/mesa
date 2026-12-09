/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "asahi/libagx/query.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/u_debug.h"

#define MOCK_SYNCOBJ_MAX 128u
static uint64_t mock_syncobj_points[MOCK_SYNCOBJ_MAX];
static unsigned mock_syncobj_calls[MOCK_SYNCOBJ_MAX];
static unsigned mock_syncobj_total_calls;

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

static void
reset_mock_syncobj(void)
{
   memset(mock_syncobj_points, 0, sizeof(mock_syncobj_points));
   memset(mock_syncobj_calls, 0, sizeof(mock_syncobj_calls));
   mock_syncobj_total_calls = 0;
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
   struct vk_physical_device phys;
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
   env->phys.instance = &env->inst;
   env->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   env->dev.vk.base.device = &env->dev.vk;
   env->dev.vk.physical = &env->phys;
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
   hk_sync_stream_created(cb_pre, &pre_cs, &cb_pre->current_cs.pre_gfx, true);
   assert(pre_cs.sync.seq == 5);
   /* pre_gfx (seq 5) must not wait on gfx (seq 6). */
   assert(pre_cs.sync.dep[HK_SYNC_VDM].cut == NULL);
   assert(pre_cs.sync.dep_ta[HK_SYNC_VDM].cut == NULL);
   /* gfx (seq 6) waits on pre_gfx (seq 5). */
   assert(gfx_cs.sync.dep[HK_SYNC_CDM].cut == &pre_cs);
   free(cb_pre);
}

static void
init_qcopy_test_cs(struct hk_cs *cs, struct hk_cmd_buffer *cmd,
                   uint32_t pool_handle, uint32_t start_B, uint32_t size_B,
                   uint64_t dst_va, uint64_t dst_size, bool dst_gpu_readable)
{
   init_cdm_cs(cs);
   hk_drm_attachment_set_init(&cs->compute_attachments);
   cs->cmd = cmd;
   cs->sync.kind = HK_SYNC_ALL;
   cs->stats.cmds = 1;
   cs->stats.query_copy_dispatches = 1;
   cs->query_access = true;
   cs->query_copy_dst_gpu_readable = dst_gpu_readable;
   if (pool_handle)
      hk_cs_note_query_range(cs, pool_handle, start_B, size_B);
   if (dst_size)
      hk_drm_attachment_set_add(&cs->compute_attachments, dst_va, dst_size);
   list_addtail(&cs->node, &cmd->control_streams);
}


static void
init_host_qcopy_test_cs(struct hk_cs *cs, struct hk_cmd_buffer *cmd,
                        const struct hk_host_qcopy_op *op, uint32_t alias_gen,
                        bool dst_gpu_readable)
{
   init_qcopy_test_cs(cs, cmd, op->pool_handle, (uint32_t)op->pool_offset,
                      (uint32_t)(op->query_count * op->pool_stride), op->dst_va,
                      op->dst_size, dst_gpu_readable);
   cs->query_copy_alias_gen_valid = !dst_gpu_readable;
   cs->query_copy_alias_gen = alias_gen;
   cs->host_qcopies = UTIL_DYNARRAY_INIT;
   util_dynarray_append(&cs->host_qcopies, *op);
}

static void
check_host_qcopy(void)
{
   /* 1. Device/env eligibility: works on G17P regardless of
    * DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL; respects AURORA_HK_HOST_QCOPY=0,
    * AGX_DBG_SYNC, is_virtio, and native AGX3 chip gating. */
   struct agx_device adev = {
      .chip = AGX_CHIP_G17P,
      .params.features = UINT64_C(0x3597a6809dc07),
      .params.max_commands_per_submission = 64,
   };
   assert(!(adev.params.features & DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL));
   assert(hk_queue_host_qcopy_supported(&adev, true));
   assert(!hk_queue_host_qcopy_supported(&adev, false));

   adev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
   assert(hk_queue_host_qcopy_supported(&adev, true));

   adev.is_virtio = true;
   assert(!hk_queue_host_qcopy_supported(&adev, true));
   adev.is_virtio = false;

   adev.debug = AGX_DBG_SYNC;
   assert(!hk_queue_host_qcopy_supported(&adev, true));
   adev.debug = 0;

   adev.chip = AGX_CHIP_G13G;
   assert(!hk_queue_host_qcopy_supported(&adev, true));
   adev.chip = AGX_CHIP_G17P;

   /* Verify AURORA_HK_HOST_QCOPY=0 env-var parsing cleanly disables. */
   assert(setenv("AURORA_HK_HOST_QCOPY", "0", 1) == 0);
   assert(!debug_get_bool_option("AURORA_HK_HOST_QCOPY", true));
   assert(!hk_queue_host_qcopy_supported(
      &adev, debug_get_bool_option("AURORA_HK_HOST_QCOPY", true)));
   assert(unsetenv("AURORA_HK_HOST_QCOPY") == 0);
   assert(debug_get_bool_option("AURORA_HK_HOST_QCOPY", true));

   /* 2. Exact CPU formatting for 32-bit, 64-bit, WITH_AVAILABILITY_BIT,
    * unavailable slots (with/without PARTIAL_BIT), and custom strides. */
   alignas(8) uint64_t ts_pool[6] = {
      UINT64_C(0x1122334455667788),
      UINT64_C(0x99aabbccddeeff01),
      LIBAGX_QUERY_UNAVAILABLE,
      UINT64_C(0x00000001deadbeef),
      UINT64_C(0x00000002cafebabe),
      UINT64_C(0x0000000301020304),
   };

   /* 2a. 64-bit with custom stride (24 bytes): canary bytes in padding stay intact. */
   {
      alignas(8) uint8_t dst[24 * 3];
      memset(dst, 0xaa, sizeof(dst));
      struct hk_host_qcopy_op op = {
         .pool_map = ts_pool,
         .pool_offset = 0,
         .pool_stride = sizeof(uint64_t),
         .pool_handle = 7,
         .first_query = 0,
         .query_count = 3,
         .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
         .dst_map = dst,
         .dst_stride = 24,
         .dst_va = 0x50000,
         .dst_size = sizeof(dst),
      };
      hk_host_qcopy_execute_ops(NULL, &op, 1);

      uint64_t q0_val, q0_avail, q1_val, q1_avail, q2_val, q2_avail;
      memcpy(&q0_val, dst + 0, 8);
      memcpy(&q0_avail, dst + 8, 8);
      memcpy(&q1_val, dst + 24, 8);
      memcpy(&q1_avail, dst + 32, 8);
      memcpy(&q2_val, dst + 48, 8);
      memcpy(&q2_avail, dst + 56, 8);
      assert(q0_val == ts_pool[0] && q0_avail == 1);
      assert(q1_val == ts_pool[1] && q1_avail == 1);
      /* Query 2 is unavailable without PARTIAL_BIT: result slot untouched (0xaa...), avail = 0. */
      assert(q2_val == UINT64_C(0xaaaaaaaaaaaaaaaa) && q2_avail == 0);
      /* Padding bytes [16..24), [40..48), [64..72) untouched. */
      for (unsigned g = 0; g < 3; ++g) {
         for (unsigned b = 16; b < 24; ++b)
            assert(dst[g * 24 + b] == 0xaa);
      }
   }

   /* 2b. 32-bit with availability + custom 16-byte stride + PARTIAL_BIT. */
   {
      alignas(8) uint8_t dst[16 * 3];
      memset(dst, 0x55, sizeof(dst));
      struct hk_host_qcopy_op op = {
         .pool_map = ts_pool,
         .pool_offset = 2 * sizeof(uint64_t),
         .pool_stride = sizeof(uint64_t),
         .pool_handle = 7,
         .first_query = 2,
         .query_count = 3,
         .flags = VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                  VK_QUERY_RESULT_PARTIAL_BIT,
         .dst_map = dst,
         .dst_stride = 16,
         .dst_va = 0x51000,
         .dst_size = sizeof(dst),
      };
      hk_host_qcopy_execute_ops(NULL, &op, 1);

      uint32_t v0, a0, v1, a1, v2, a2;
      memcpy(&v0, dst + 0, 4);
      memcpy(&a0, dst + 4, 4);
      memcpy(&v1, dst + 16, 4);
      memcpy(&a1, dst + 20, 4);
      memcpy(&v2, dst + 32, 4);
      memcpy(&a2, dst + 36, 4);
      /* Query 2 unavailable with PARTIAL_BIT writes low 32 bits + avail = 0. */
      assert(v0 == (uint32_t)LIBAGX_QUERY_UNAVAILABLE && a0 == 0);
      assert(v1 == 0xdeadbeefu && a1 == 1);
      assert(v2 == 0xcafebabeu && a2 == 1);
      for (unsigned g = 0; g < 3; ++g) {
         for (unsigned b = 8; b < 16; ++b)
            assert(dst[g * 16 + b] == 0x55);
      }
   }

   /* 2c. Plain 32-bit without availability (compact 4-byte stride). */
   {
      uint32_t dst[3] = {0, 0, 0};
      struct hk_host_qcopy_op op = {
         .pool_map = ts_pool,
         .pool_offset = 3 * sizeof(uint64_t),
         .pool_stride = sizeof(uint64_t),
         .pool_handle = 7,
         .first_query = 3,
         .query_count = 3,
         .flags = 0,
         .dst_map = dst,
         .dst_stride = sizeof(uint32_t),
         .dst_va = 0x52000,
         .dst_size = sizeof(dst),
      };
      hk_host_qcopy_execute_ops(NULL, &op, 1);
      assert(dst[0] == 0xdeadbeefu && dst[1] == 0xcafebabeu &&
             dst[2] == 0x01020304u);
   }

   /* 3. Stream eligibility & same-submit hazard selection (tail, mid-submit,
    * mixed-CB, WAR reset/timestamp fallback, WAW dst fallback, events). */
   struct hk_device dev = {0};
   dev.dev = adev;
   dev.dev.fd = -1;
   dev.host_qcopy_enabled = true;

   alignas(8) uint64_t dummy_dst[8] = {0};
   struct hk_host_qcopy_op base_op = {
      .pool_map = ts_pool,
      .pool_offset = 16,
      .pool_stride = 8,
      .pool_handle = 7,
      .first_query = 2,
      .query_count = 2,
      .flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
      .dst_map = dummy_dst,
      .dst_stride = 8,
      .dst_va = 0x60000,
      .dst_size = 16,
   };

   struct hk_cmd_buffer *cb_work = alloc_test_cmdbuf(&dev);
   struct hk_cs work_cs;
   init_cdm_cs(&work_cs);
   work_cs.cmd = cb_work;
   work_cs.sync.kind = HK_SYNC_COMPUTE;
   work_cs.stats.cmds = 1;
   work_cs.stats.calls = 1;
   work_cs.timestamp.end.handle = 7;
   work_cs.timestamp.end.offset_B = 16;
   list_addtail(&work_cs.node, &cb_work->control_streams);

   struct hk_cmd_buffer *cb_hcopy = alloc_test_cmdbuf(&dev);
   struct hk_cs hcopy_cs;
   init_host_qcopy_test_cs(&hcopy_cs, cb_hcopy, &base_op, 5, false);

   /* Pure host-qcopy check: valid vs dst_gpu_readable vs stale alias_gen vs
    * non-timestamp (empty host_qcopies) vs mixed stream. */
   assert(hk_cs_is_pure_host_qcopy(&hcopy_cs, 5));
   assert(!hk_cs_is_pure_host_qcopy(&hcopy_cs, 6));
   hcopy_cs.query_copy_dst_gpu_readable = true;
   assert(!hk_cs_is_pure_host_qcopy(&hcopy_cs, 5));
   hcopy_cs.query_copy_dst_gpu_readable = false;
   hcopy_cs.stats.cmds = 2; /* 2 cmds but only 1 host_qcopy_op */
   assert(!hk_cs_is_pure_host_qcopy(&hcopy_cs, 5));
   hcopy_cs.stats.cmds = 1;

   struct hk_cmd_buffer *cb_non_ts = alloc_test_cmdbuf(&dev);
   struct hk_cs non_ts_cs;
   init_qcopy_test_cs(&non_ts_cs, cb_non_ts, 0, 0, 0, 0x61000, 16, false);
   non_ts_cs.query_copy_alias_gen_valid = true;
   non_ts_cs.query_copy_alias_gen = 5;
   assert(!hk_cs_is_pure_host_qcopy(&non_ts_cs, 5));

   /* 3a. Tail host-qcopy stripped cleanly. */
   bool strip_mask[8];
   unsigned op_cnt = 0;
   struct hk_cmd_buffer *sub_tail[] = {cb_work, cb_hcopy};
   assert(hk_host_qcopy_select_streams(sub_tail, 2, 5, strip_mask, 2, &op_cnt) ==
          1);
   assert(!strip_mask[0] && strip_mask[1] && op_cnt == 1);

   /* 3b. Mid-submit host-qcopy followed by disjoint compute work -> stripped! */
   struct hk_cmd_buffer *cb_after = alloc_test_cmdbuf(&dev);
   struct hk_cs after_cs;
   init_cdm_cs(&after_cs);
   after_cs.cmd = cb_after;
   after_cs.sync.kind = HK_SYNC_COMPUTE;
   after_cs.stats.cmds = 1;
   after_cs.stats.calls = 1;
   list_addtail(&after_cs.node, &cb_after->control_streams);

   struct hk_cmd_buffer *sub_mid[] = {cb_work, cb_hcopy, cb_after};
   assert(hk_host_qcopy_select_streams(sub_mid, 3, 5, strip_mask, 3, &op_cnt) ==
          1);
   assert(!strip_mask[0] && strip_mask[1] && !strip_mask[2] && op_cnt == 1);

   /* 3c. Same-submit WAR hazard: later reset overlaps pool [16, 32) -> fallback to GPU. */
   uint8_t fb_reasons[8];
   after_cs.query_access = true;
   hk_cs_note_query_range(&after_cs, 7, 24, 8);
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 0);
   assert(!strip_mask[1] && op_cnt == 0 &&
          fb_reasons[1] == HK_HOST_QCOPY_FB_SAME_WAR);
   /* Disjoint reset [32, 48) -> stripped again! */
   util_dynarray_clear(&after_cs.query_access_ranges);
   hk_cs_note_query_range(&after_cs, 7, 32, 16);
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 1);
   assert(strip_mask[1] && op_cnt == 1 &&
          fb_reasons[1] == HK_HOST_QCOPY_FB_NONE);
   util_dynarray_fini(&after_cs.query_access_ranges);
   after_cs.query_access = false;

   /* 3d. Same-submit WAW hazard:
    * - Normal GPU VRAM HK_SYNC_XFER with incomplete/empty compute_attachments
    *   must NOT conflict (cannot write a TRANSFER_DST-only host-qcopy dst).
    * - Explicit qcopy_dst_writes overlapping dst VA -> fallback (SAME_WAW); disjoint -> stripped.
    * - Pending imm_writes overlapping dst VA -> fallback (SAME_WAW); disjoint -> stripped.
    * - qcopy_dst_write_untracked -> fallback (SAME_WAW). */
   after_cs.sync.kind = HK_SYNC_XFER;
   hk_drm_attachment_set_init(&after_cs.compute_attachments);
   after_cs.compute_attachments.complete = false;
   after_cs.compute_attachments.count = 0;
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 1);
   assert(strip_mask[1] && op_cnt == 1);

   hk_cs_note_qcopy_dst_write(&after_cs, 0x60008, 16);
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 0);
   assert(fb_reasons[1] == HK_HOST_QCOPY_FB_SAME_WAW);
   util_dynarray_clear(&after_cs.qcopy_dst_writes);
   hk_cs_note_qcopy_dst_write(&after_cs, 0x70000, 16);
   assert(hk_host_qcopy_select_streams(sub_mid, 3, 5, strip_mask, 3, &op_cnt) ==
          1);
   util_dynarray_clear(&after_cs.qcopy_dst_writes);
   after_cs.qcopy_dst_write_untracked = true;
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 0);
   assert(fb_reasons[1] == HK_HOST_QCOPY_FB_SAME_WAW);
   after_cs.qcopy_dst_write_untracked = false;

   after_cs.imm_writes = UTIL_DYNARRAY_INIT;
   struct libagx_imm_write imm_hit = {.address = 0x60004, .value = 1};
   util_dynarray_append(&after_cs.imm_writes, imm_hit);
   assert(hk_host_qcopy_select_streams_ex(sub_mid, 3, 5, strip_mask, fb_reasons,
                                          3, &op_cnt) == 0);
   assert(fb_reasons[1] == HK_HOST_QCOPY_FB_SAME_WAW);
   util_dynarray_clear(&after_cs.imm_writes);
   struct libagx_imm_write imm_miss = {.address = 0x70004, .value = 1};
   util_dynarray_append(&after_cs.imm_writes, imm_miss);
   assert(hk_host_qcopy_select_streams(sub_mid, 3, 5, strip_mask, 3, &op_cnt) ==
          1);
   util_dynarray_fini(&after_cs.imm_writes);
   after_cs.sync.kind = HK_SYNC_COMPUTE;

   /* 3e. Two consecutive stripped host-qcopies writing the same dst VA -> both stripped
    * (FIFO host worker preserves order). */
   struct hk_cmd_buffer *cb_hcopy2 = alloc_test_cmdbuf(&dev);
   struct hk_cs hcopy2_cs;
   init_host_qcopy_test_cs(&hcopy2_cs, cb_hcopy2, &base_op, 5, false);
   hk_cs_note_qcopy_dst_write(&hcopy2_cs, base_op.dst_va, base_op.dst_size);
   struct hk_cmd_buffer *sub_two[] = {cb_work, cb_hcopy, cb_hcopy2};
   assert(hk_host_qcopy_select_streams(sub_two, 3, 5, strip_mask, 3, &op_cnt) ==
          2);
   assert(!strip_mask[0] && strip_mask[1] && strip_mask[2] && op_cnt == 2);

   /* 3f. Events anywhere in submit disable stripping. */
   cb_after->state.uses_events = true;
   assert(hk_host_qcopy_select_streams(sub_mid, 3, 5, strip_mask, 3, &op_cnt) ==
          0);
   cb_after->state.uses_events = false;

   /* 4. Cross-submit conflict tracking (hk_host_qcopy_ops_conflict & mask). */
   struct hk_cmd_buffer *next_arr[] = {cb_after};
   assert(!hk_host_qcopy_ops_conflict(&base_op, 1, 5, 5, next_arr, 1));
   /* Late alias_gen bump -> ALIAS conflict. */
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 6, next_arr, 1, NULL,
                                          0) == HK_HOST_QCOPY_CONFLICT_ALIAS);
   /* Events -> EVENTS conflict. */
   cb_after->state.uses_events = true;
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == HK_HOST_QCOPY_CONFLICT_EVENTS);
   cb_after->state.uses_events = false;
   /* WAR via overlapping timestamp -> WAR_TS conflict; disjoint -> no conflict. */
   after_cs.timestamp.start.handle = 7;
   after_cs.timestamp.start.offset_B = 16;
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == HK_HOST_QCOPY_CONFLICT_WAR_TS);
   after_cs.timestamp.start.offset_B = 32;
   assert(!hk_host_qcopy_ops_conflict(&base_op, 1, 5, 5, next_arr, 1));
   after_cs.timestamp.start.handle = 0;
   /* WAR via overlapping reset -> WAR_QA conflict. */
   after_cs.query_access = true;
   hk_cs_note_query_range(&after_cs, 7, 24, 8);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == HK_HOST_QCOPY_CONFLICT_WAR_QA);
   util_dynarray_fini(&after_cs.query_access_ranges);
   after_cs.query_access = false;
   /* Incomplete/empty compute_attachments HK_SYNC_XFER -> NO conflict! */
   after_cs.sync.kind = HK_SYNC_XFER;
   hk_drm_attachment_set_init(&after_cs.compute_attachments);
   after_cs.compute_attachments.complete = false;
   after_cs.compute_attachments.count = 0;
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == 0);
   /* WAW via overlapping qcopy_dst_writes -> WAW_DST_RANGE; untracked ->
    * WAW_DST_UNTRACKED; pending imm_writes -> WAW_DST_IMM; disjoint -> 0. */
   hk_cs_note_qcopy_dst_write(&after_cs, 0x60000, 8);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) ==
          HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE);
   util_dynarray_clear(&after_cs.qcopy_dst_writes);
   hk_cs_note_qcopy_dst_write(&after_cs, 0x80000, 8);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) == 0);
   util_dynarray_clear(&after_cs.qcopy_dst_writes);
   after_cs.qcopy_dst_write_untracked = true;
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) ==
          HK_HOST_QCOPY_CONFLICT_WAW_DST_UNTRACKED);
   after_cs.qcopy_dst_write_untracked = false;
   after_cs.imm_writes = UTIL_DYNARRAY_INIT;
   util_dynarray_append(&after_cs.imm_writes, imm_hit);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, next_arr, 1, NULL,
                                          0) ==
          HK_HOST_QCOPY_CONFLICT_WAW_DST_IMM);
   util_dynarray_fini(&after_cs.imm_writes);
   util_dynarray_fini(&after_cs.qcopy_dst_writes);
   after_cs.sync.kind = HK_SYNC_COMPUTE;

   /* Same-queue stripped FIFO bypass: hcopy2_cs writes the same dst_va, so
    * cross-queue (skip_mask=NULL) conflicts with WAW_DST_RANGE, while same-queue
    * stripped (skip_mask={true}) bypasses the CPU wait cleanly. */
   struct hk_cmd_buffer *fifo_arr[] = {cb_hcopy2};
   const bool fifo_skip[1] = {true};
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, fifo_arr, 1, NULL,
                                          0) ==
          HK_HOST_QCOPY_CONFLICT_WAW_DST_RANGE);
   assert(hk_host_qcopy_ops_conflict_mask(&base_op, 1, 5, 5, fifo_arr, 1,
                                          fifo_skip, 1) == 0);

   /* 4b. Full-array qcopy_dst_writes coalescing + hk_buffer alias checks. */
   {
      struct hk_cs coal_cs;
      init_cdm_cs(&coal_cs);
      /* 200 alternating adjacent writes to 2 disjoint buffers must coalesce
       * into 2 ranges without overflowing to qcopy_dst_write_untracked. */
      for (unsigned k = 0; k < 200; ++k) {
         hk_cs_note_qcopy_dst_write(&coal_cs, 0x100000 + (uint64_t)k * 8, 8);
         hk_cs_note_qcopy_dst_write(&coal_cs, 0x200000 + (uint64_t)k * 8, 8);
      }
      assert(!coal_cs.qcopy_dst_write_untracked);
      assert(util_dynarray_num_elements(&coal_cs.qcopy_dst_writes,
                                        struct hk_qcopy_dst_write) == 2);
      /* Bridging range merges two disjoint entries into one. */
      util_dynarray_clear(&coal_cs.qcopy_dst_writes);
      hk_cs_note_qcopy_dst_write(&coal_cs, 0x300000, 16);
      hk_cs_note_qcopy_dst_write(&coal_cs, 0x300020, 16);
      assert(util_dynarray_num_elements(&coal_cs.qcopy_dst_writes,
                                        struct hk_qcopy_dst_write) == 2);
      hk_cs_note_qcopy_dst_write(&coal_cs, 0x300010, 16);
      assert(util_dynarray_num_elements(&coal_cs.qcopy_dst_writes,
                                        struct hk_qcopy_dst_write) == 1);
      const struct hk_qcopy_dst_write *w0 = util_dynarray_element(
         &coal_cs.qcopy_dst_writes, struct hk_qcopy_dst_write, 0);
      assert(w0->lo == 0x300000 && w0->hi == 0x300030);
      /* More than HK_QCOPY_DST_WRITES_MAX disjoint ranges falls back safely. */
      util_dynarray_clear(&coal_cs.qcopy_dst_writes);
      for (unsigned k = 0; k <= HK_QCOPY_DST_WRITES_MAX; ++k)
         hk_cs_note_qcopy_dst_write(&coal_cs, 0x400000 + (uint64_t)k * 64, 8);
      assert(coal_cs.qcopy_dst_write_untracked);
      util_dynarray_fini(&coal_cs.qcopy_dst_writes);

      /* Upload/staging memory with no TRANSFER_DST-only binding never aliases
       * host-qcopy destinations; late GPU-readable bind invalidates safety. */
      struct hk_device_memory mem = {0};
      struct hk_buffer buf = {
         .qcopy_dst_mem = &mem,
         .qcopy_dst_mem_safe = true,
      };
      assert(!hk_buffer_may_alias_qcopy_dst(&buf));
      mem.has_qcopy_dst_binding = true;
      assert(hk_buffer_may_alias_qcopy_dst(&buf));
      assert(hk_buffer_qcopy_dst_mem_is_safe(&buf));
      mem.has_gpu_readable_binding = true;
      assert(!hk_buffer_qcopy_dst_mem_is_safe(&buf));
      struct hk_buffer raw_buf = {.raw_addr_wrapper = true};
      assert(hk_buffer_may_alias_qcopy_dst(&raw_buf));
   }

   /* 4c. Exact CopyImageToBuffer2 per-region byte extent calculation. */
   {
      struct hk_image img = {0};
      uint64_t sz = 0;

      /* 2D RGBA8 tightly packed 16x8 -> 512 B. */
      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img.vk.array_layers = 4;
      VkBufferImageCopy2 r = {
         .bufferOffset = 0,
         .bufferRowLength = 0,
         .bufferImageHeight = 0,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {16, 8, 1},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 512);

      /* 2D RGBA8 with bufferRowLength=32 -> 7*128 + 64 = 960 B. */
      r.bufferRowLength = 32;
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 960);

      /* 2D array (3 layers) with rowLength=32, imageHeight=16 -> 2*2048 + 960 = 5056 B. */
      r.bufferImageHeight = 16;
      r.imageSubresource.layerCount = 3;
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 5056);

      /* 3D R32F 4x4x3 tightly packed -> 192 B. */
      img.vk.image_type = VK_IMAGE_TYPE_3D;
      img.vk.format = VK_FORMAT_R32_SFLOAT;
      img.vk.array_layers = 1;
      r = (VkBufferImageCopy2){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {4, 4, 3},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 192);

      /* Compressed BC7 2D 6x6 -> 2x2 blocks * 16 B = 64 B. */
      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.format = VK_FORMAT_BC7_UNORM_BLOCK;
      r = (VkBufferImageCopy2){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {6, 6, 1},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 64);

      /* D32_SFLOAT_S8_UINT depth (4 B/px) vs stencil (1 B/px) on 8x4. */
      img.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      r = (VkBufferImageCopy2){
         .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
         .imageExtent = {8, 4, 1},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 128);
      r.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 32);

      /* 1D array 16x1x4 RGBA8 -> 256 B. */
      img.vk.image_type = VK_IMAGE_TYPE_1D;
      img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      img.vk.array_layers = 4;
      r = (VkBufferImageCopy2){
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 4},
         .imageExtent = {16, 1, 1},
      };
      assert(hk_copy_image_to_buffer_region_size(&img, &r, &sz) && sz == 256);

      /* Overflow returns false so caller falls back safely. */
      img.vk.image_type = VK_IMAGE_TYPE_3D;
      img.vk.format = VK_FORMAT_R32G32B32A32_UINT;
      img.vk.array_layers = 1;
      r = (VkBufferImageCopy2){
         .bufferRowLength = UINT32_MAX,
         .bufferImageHeight = UINT32_MAX,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {UINT32_MAX, UINT32_MAX, UINT32_MAX},
      };
      assert(!hk_copy_image_to_buffer_region_size(&img, &r, &sz));
   }

   /* 5. hk_sync_strip_host_qcopies ordinal remapping & transitive VDM dep:
    * [vdm0, stripped_cdm1(dep vdm0 + prior_cdm=4), kept_cdm2(dep cdm1)]. */
   {
      struct hk_sync_queue sq = {0};
      sq.exact_prior = true;
      sq.submitted[HK_SYNC_VDM] = 10 + 1;
      sq.submitted[HK_SYNC_CDM] = 20 + 2;
      sq.last_absolute[0][HK_SYNC_CDM] = 21; /* pointed to stripped_cdm1 */
      sq.last_absolute[0][HK_SYNC_VDM] = 0;

      struct hk_cmd_buffer *cb_seq = alloc_test_cmdbuf(&dev);
      struct hk_cs s_vdm, s_cdm1, s_cdm2;
      init_vdm_cs(&s_vdm);
      init_cdm_cs(&s_cdm1);
      init_cdm_cs(&s_cdm2);
      list_addtail(&s_vdm.node, &cb_seq->control_streams);
      list_addtail(&s_cdm1.node, &cb_seq->control_streams);
      list_addtail(&s_cdm2.node, &cb_seq->control_streams);

      struct hk_sync_resolved res[3] = {
         [0] = {
            .barrier = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE},
         },
         [1] = {
            .barrier = {1, DRM_ASAHI_BARRIER_NONE}, /* depends on vdm0 */
            .prior = {0, 4},                        /* and earlier CDM ord 4 */
         },
         [2] = {
            .barrier = {DRM_ASAHI_BARRIER_NONE, 1}, /* depends on cdm1 */
            .prior = {0, 0},
         },
      };
      bool s_mask[3] = {false, true, false};
      const uint64_t base[HK_SYNC_NUM_SQ] = {10, 20};
      uint32_t cdm_cnt = 2;
      struct hk_cmd_buffer *seq_cmds[] = {cb_seq};

      assert(hk_sync_strip_host_qcopies(&sq, seq_cmds, 1, false, base, &cdm_cnt,
                                        res, 3, s_mask) == 1);
      assert(cdm_cnt == 1);
      assert(sq.submitted[HK_SYNC_CDM] == 21);
      /* kept_cdm2 must NOT get barrier == 0 on exact_prior; inherits prior=4
       * and transitive VDM dep barrier[VDM] == 1 (vdm0)! */
      assert(res[2].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      assert(res[2].prior[HK_SYNC_CDM] == 4);
      assert(res[2].barrier[HK_SYNC_VDM] == 1);
      /* Queue last_absolute[0] remapped CDM 21 -> 4 and raised VDM -> 11. */
      assert(sq.last_absolute[0][HK_SYNC_CDM] == 4);
      assert(sq.last_absolute[0][HK_SYNC_VDM] == 11);
      free(cb_seq);
   }

   util_dynarray_fini(&hcopy_cs.query_access_ranges);
   util_dynarray_fini(&hcopy_cs.host_qcopies);
   util_dynarray_fini(&hcopy_cs.qcopy_dst_writes);
   util_dynarray_fini(&hcopy2_cs.query_access_ranges);
   util_dynarray_fini(&hcopy2_cs.host_qcopies);
   util_dynarray_fini(&hcopy2_cs.qcopy_dst_writes);
   util_dynarray_fini(&non_ts_cs.query_access_ranges);
   util_dynarray_fini(&non_ts_cs.qcopy_dst_writes);
   free(cb_work);
   free(cb_hcopy);
   free(cb_hcopy2);
   free(cb_non_ts);
   free(cb_after);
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
   check_pre_gfx_no_forward_wait();
   check_host_qcopy();
   puts("hk_query_stamps: ok");
   return 0;
}
