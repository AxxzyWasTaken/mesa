/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_chip.h"
#include "drm-uapi/drm_fourcc.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_agx3b_compression.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_shader.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "util/u_atomic.h"
#include "vk_cmd_enqueue_entrypoints.h"

/* Wrapped libdrm syncobj entrypoints for unit-testing hk_cmd_pending pooling. */
static uint32_t next_fake_syncobj = 100;
static unsigned fake_syncobj_creates = 0;
static unsigned fake_syncobj_destroys = 0;

int __wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle);
int __wrap_drmSyncobjDestroy(int fd, uint32_t handle);
void __wrap_hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd);
void __real_hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd);
void __wrap_hk_fs2cs_before_state_change_slow(struct hk_cmd_buffer *cmd);
void __real_hk_fs2cs_before_state_change_slow(struct hk_cmd_buffer *cmd);
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);
void __real_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

static bool wrap_fs2cs_flush_intercept;
static unsigned wrap_fs2cs_flush_calls;
static unsigned wrap_fs2cs_state_change_calls;
static bool wrap_fs2cs_flush_saw_vs[8];
static bool wrap_fs2cs_flush_saw_cond_active[8];
static bool wrap_fs2cs_flush_saw_pass_merge_valid[8];
static uint32_t wrap_fs2cs_flush_saw_push0[8];

static bool wrap_precomp_intercept;
static bool wrap_precomp_jmp_active;
static jmp_buf wrap_precomp_jmp;
static unsigned wrap_precomp_calls;
static enum libagx_program wrap_precomp_last_prog;
static bool wrap_precomp_saw_pending;
static bool wrap_precomp_saw_cs_open;
static unsigned wrap_precomp_saw_flush_calls;

void
__wrap_hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd)
{
   if (wrap_fs2cs_flush_intercept) {
      assert(cmd->state.fs2cs.pending);
      assert(wrap_fs2cs_flush_calls < ARRAY_SIZE(wrap_fs2cs_flush_saw_vs));
      wrap_fs2cs_flush_saw_vs[wrap_fs2cs_flush_calls] =
         cmd->state.gfx.shaders[MESA_SHADER_VERTEX] != NULL;
      wrap_fs2cs_flush_saw_cond_active[wrap_fs2cs_flush_calls] =
         cmd->state.conditional.active;
      wrap_fs2cs_flush_saw_pass_merge_valid[wrap_fs2cs_flush_calls] =
         cmd->pass_merge.valid;
      memcpy(&wrap_fs2cs_flush_saw_push0[wrap_fs2cs_flush_calls],
             cmd->state.gfx.descriptors.root.push, sizeof(uint32_t));
      wrap_fs2cs_flush_calls++;
      cmd->state.fs2cs.pending = false;
      return;
   }
   __real_hk_fs2cs_flush_pending_slow(cmd);
}

void
__wrap_hk_fs2cs_before_state_change_slow(struct hk_cmd_buffer *cmd)
{
   if (wrap_fs2cs_flush_intercept) {
      wrap_fs2cs_state_change_calls++;
      if (!cmd->state.fs2cs.pending)
         return;
      if (!cmd->state.fs2cs.multidraw_eligible ||
          cmd->state.fs2cs.holds_secondary_state ||
          cmd->state.fs2cs.draw_count == 0 ||
          cmd->state.fs2cs.draw_count > HK_FS2CS_MAX_DRAWS) {
         __wrap_hk_fs2cs_flush_pending_slow(cmd);
         return;
      }
   }
   __real_hk_fs2cs_before_state_change_slow(cmd);
}

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   if (wrap_precomp_intercept) {
      wrap_precomp_calls++;
      wrap_precomp_last_prog = idx;
      wrap_precomp_saw_pending = cmd->state.fs2cs.pending;
      wrap_precomp_saw_cs_open = cmd->current_cs.cs != NULL;
      wrap_precomp_saw_flush_calls = wrap_fs2cs_flush_calls;
      if (wrap_precomp_jmp_active) {
         wrap_precomp_jmp_active = false;
         longjmp(wrap_precomp_jmp, 1);
      }
      return;
   }
   __real_hk_dispatch_precomp(cmd, grid, barrier, idx, data, data_size);
}

int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   (void)fd;
   (void)flags;
   fake_syncobj_creates++;
   *handle = next_fake_syncobj++;
   return 0;
}

int
__wrap_drmSyncobjDestroy(int fd, uint32_t handle)
{
   (void)fd;
   (void)handle;
   fake_syncobj_destroys++;
   return 0;
}

static unsigned alloc_count;
static unsigned free_count;

static void *VKAPI_CALL
test_alloc(void *user_data, size_t size, size_t alignment,
           VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   alloc_count++;
   return malloc(size);
}

static void *VKAPI_CALL
test_realloc(void *user_data, void *original, size_t size, size_t alignment,
             VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   alloc_count++;
   return realloc(original, size);
}

static void VKAPI_CALL
test_free(void *user_data, void *memory)
{
   (void)user_data;
   if (memory)
      free_count++;
   free(memory);
}

static const VkAllocationCallbacks test_allocator = {
   .pfnAllocation = test_alloc,
   .pfnReallocation = test_realloc,
   .pfnFree = test_free,
};

static void
init_mock_device(struct hk_instance *inst, struct hk_physical_device *pdev,
                 struct hk_device *dev, enum agx_chip chip, bool is_virtio)
{
   memset(inst, 0, sizeof(*inst));
   memset(pdev, 0, sizeof(*pdev));
   memset(dev, 0, sizeof(*dev));

   vk_object_base_init(NULL, &inst->vk.base, VK_OBJECT_TYPE_INSTANCE);
   inst->vk.alloc = test_allocator;
   list_inithead(&inst->vk.debug_utils.callbacks);
   list_inithead(&inst->vk.debug_utils.instance_callbacks);
   mtx_init(&inst->vk.debug_utils.callbacks_mutex, mtx_plain);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &inst->vk;
   pdev->dev.chip = chip;
   pdev->dev.is_virtio = is_virtio;
   pdev->dev.fd = -1;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.framebufferColorSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   pdev->vk.properties.framebufferDepthSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   pdev->vk.properties.framebufferStencilSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;

   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = test_allocator;
   dev->dev.chip = chip;
   dev->dev.is_virtio = is_virtio;
   dev->dev.fd = -1;
   simple_mtx_init(&dev->dev.bo_map_lock, mtx_plain);
   hk_cmd_pending_init(dev);
}

static void
finish_mock_device(struct hk_device *dev)
{
   hk_cmd_pending_finish(dev);
   simple_mtx_destroy(&dev->cmd_pending_lock);
   simple_mtx_destroy(&dev->dev.bo_map_lock);
}

static void
init_mock_pool(struct hk_cmd_pool *pool, struct hk_device *dev)
{
   memset(pool, 0, sizeof(*pool));
   pool->vk.base.device = &dev->vk;
   pool->vk.alloc = test_allocator;
   list_inithead(&pool->dirty_cmds);
   list_inithead(&pool->completed);
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&pool->free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&pool->free_spans[t][b]);
   }
   for (unsigned b = 0; b < HK_CMD_LARGE_BUCKETS; ++b)
      list_inithead(&pool->free_large_bos[b]);
   list_inithead(&pool->free_ioto_spans);
   list_inithead(&pool->free_vdm_spans);
   list_inithead(&pool->free_cs);
}

static void
test_cmd_pool_lifo_and_caps(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   static const enum agx_chip chips[] = {
      AGX_CHIP_G14G, AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      init_mock_device(&inst, &pdev, &dev, chips[c], false);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_USC) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_USC) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      finish_mock_device(&dev);

      init_mock_device(&inst, &pdev, &dev, chips[c], true);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_USC) ==
             HK_CMD_POOL_BO_MAX);
      finish_mock_device(&dev);
   }

   /* Verify LIFO order in hk_cmd_pool_free_bo_list() / hk_cmd_pool_alloc_bo(). */
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);
   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);

   struct agx_bo backing_a = { .refcnt = 2 };
   struct agx_bo backing_b = { .refcnt = 2 };
   struct hk_cmd_bo *bo_a = calloc(1, sizeof(*bo_a));
   struct hk_cmd_bo *bo_b = calloc(1, sizeof(*bo_b));
   assert(bo_a && bo_b);
   bo_a->bo = &backing_a;
   bo_b->bo = &backing_b;

   struct list_head bos;
   list_inithead(&bos);
   list_addtail(&bo_a->link, &bos);
   list_addtail(&bo_b->link, &bos);
   hk_cmd_pool_free_bo_list(&pool, HK_CMD_BO_ROOT, &bos);
   assert(list_is_empty(&bos));
   assert(pool.num_free_bos[HK_CMD_BO_ROOT] == 2);

   struct hk_cmd_bo *first = NULL, *second = NULL;
   assert(hk_cmd_pool_alloc_bo(&pool, HK_CMD_BO_ROOT, &first) == VK_SUCCESS);
   assert(hk_cmd_pool_alloc_bo(&pool, HK_CMD_BO_ROOT, &second) == VK_SUCCESS);
   /* bo_b was freed last, so LIFO hands bo_b back first. */
   assert(first == bo_b);
   assert(second == bo_a);
   assert(pool.num_free_bos[HK_CMD_BO_ROOT] == 0);

   free(bo_a);
   free(bo_b);
   finish_mock_device(&dev);
}

static void
test_cmd_pool_multipool_sharing_and_bounds(void)
{
   /* Few-pool workloads keep full lock-free per-pool caps. */
   for (uint32_t n = 1; n <= HK_CMD_POOL_SCALE_THRESHOLD; ++n) {
      assert(hk_cmd_pool_scaled_max(HK_G17P_CMD_POOL_MAIN_BO_MAX, n) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_scaled_max(HK_CMD_POOL_BO_MAX, n) ==
             HK_CMD_POOL_BO_MAX);
   }

   /* BO and span caps share the same curve, including on virtio (32). */
   assert(hk_cmd_pool_scaled_max(256, 5) == 204);
   assert(hk_cmd_pool_scaled_max(32, 5) == 25);
   assert(hk_cmd_pool_scaled_max(256, 8) == 128);
   assert(hk_cmd_pool_scaled_max(256, 32) == 32);
   assert(hk_cmd_pool_scaled_max(32, 128) == 1);
   assert(hk_cmd_pool_scaled_max(32, 129) == 0);
   assert(hk_cmd_pool_scaled_max(256, 1024) == 1);
   assert(hk_cmd_pool_scaled_max(256, 1025) == 0);

   /* Sub-allocated span caches retain a small floor (>= 8) under high pool
    * counts so active pools do not bounce spans through global slab locks. */
   assert(hk_cmd_pool_scaled_span_max(256, 1) == 256);
   assert(hk_cmd_pool_scaled_span_max(256, 8) == 128);
   assert(hk_cmd_pool_scaled_span_max(256, 128) == 8);
   assert(hk_cmd_pool_scaled_span_max(256, 1025) == 8);
   assert(hk_cmd_pool_scaled_span_max(32, 129) == 8);
   assert(hk_cmd_pool_scaled_span_max(4, 100) == 4);

   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
   hk_device_init_cmd_bos(&dev);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_CMD_DEVICE_MAIN_BO_MAX);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
          HK_CMD_DEVICE_ROOT_BO_MAX);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_USC) ==
          HK_CMD_DEVICE_USC_BO_MAX);

   struct hk_cmd_pool pool_a, pool_b;
   init_mock_pool(&pool_a, &dev);
   init_mock_pool(&pool_b, &dev);
   dev.num_cmd_pools = 1;

   /* Pool A caches 4 BOs while num_cmd_pools <= threshold. */
   struct agx_bo backings[16];
   struct list_head bos;
   list_inithead(&bos);
   for (unsigned i = 0; i < 4; ++i) {
      backings[i] = (struct agx_bo){ .refcnt = 2 };
      struct hk_cmd_bo *bo = calloc(1, sizeof(*bo));
      assert(bo);
      bo->bo = &backings[i];
      list_addtail(&bo->link, &bos);
   }
   hk_cmd_pool_free_bo_list(&pool_a, HK_CMD_BO_MAIN, &bos);
   assert(pool_a.num_free_bos[HK_CMD_BO_MAIN] == 4);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 0);

   /* When pool count grows high, freeing on Pool A trims its local cache and
    * moves all idle standalone BOs into the shared device cache. */
   dev.num_cmd_pools = 1025;
   backings[4] = (struct agx_bo){ .refcnt = 2 };
   struct hk_cmd_bo *bo_extra = calloc(1, sizeof(*bo_extra));
   assert(bo_extra);
   bo_extra->bo = &backings[4];
   list_addtail(&bo_extra->link, &bos);
   hk_cmd_pool_free_bo_list(&pool_a, HK_CMD_BO_MAIN, &bos);
   assert(pool_a.num_free_bos[HK_CMD_BO_MAIN] == 0);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 5);

   /* Pool B reuses the hottest warm BO directly from the shared device cache. */
   struct hk_cmd_bo *reused = NULL;
   assert(hk_cmd_pool_alloc_bo(&pool_b, HK_CMD_BO_MAIN, &reused) == VK_SUCCESS);
   assert(reused == bo_extra);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 4);
   struct hk_cmd_bo *second = NULL;
   assert(hk_cmd_pool_alloc_bo(&pool_b, HK_CMD_BO_MAIN, &second) == VK_SUCCESS);
   assert(second->bo == &backings[3]);
   list_addtail(&second->link, &bos);
   list_addtail(&reused->link, &bos);
   hk_cmd_pool_free_bo_list(&pool_b, HK_CMD_BO_MAIN, &bos);
   assert(pool_b.num_free_bos[HK_CMD_BO_MAIN] == 0);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 5);

   /* CreateCommandPool / DestroyCommandPool track num_cmd_pools and drain
    * dev->cmd_bos when the last live pool is destroyed (and TrimCommandPool
    * drains it immediately). */
   dev.num_cmd_pools = 0;
   VkCommandPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool cp1 = VK_NULL_HANDLE, cp2 = VK_NULL_HANDLE;
   assert(hk_CreateCommandPool(hk_device_to_handle(&dev), &pool_ci, NULL,
                               &cp1) == VK_SUCCESS);
   assert(hk_CreateCommandPool(hk_device_to_handle(&dev), &pool_ci, NULL,
                               &cp2) == VK_SUCCESS);
   assert(p_atomic_read(&dev.num_cmd_pools) == 2);
   hk_DestroyCommandPool(hk_device_to_handle(&dev), cp1, NULL);
   assert(p_atomic_read(&dev.num_cmd_pools) == 1);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 5);
   hk_DestroyCommandPool(hk_device_to_handle(&dev), cp2, NULL);
   assert(p_atomic_read(&dev.num_cmd_pools) == 0);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 0);
   for (unsigned i = 0; i < 5; ++i)
      assert(backings[i].refcnt == 1);

   /* vkTrimCommandPool drains the shared device cache as well as the pool. */
   assert(hk_CreateCommandPool(hk_device_to_handle(&dev), &pool_ci, NULL,
                               &cp1) == VK_SUCCESS);
   dev.num_cmd_pools = 1025;
   backings[5] = (struct agx_bo){ .refcnt = 2 };
   struct hk_cmd_bo *bo_trim = calloc(1, sizeof(*bo_trim));
   assert(bo_trim);
   bo_trim->bo = &backings[5];
   list_addtail(&bo_trim->link, &bos);
   hk_cmd_pool_free_bo_list(&pool_b, HK_CMD_BO_MAIN, &bos);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 1);
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev), cp1, 0) == VK_SUCCESS);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 1);
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev), cp1,
                              VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) ==
          VK_SUCCESS);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 0);
   assert(backings[5].refcnt == 1);

   backings[6] = (struct agx_bo){ .refcnt = 2 };
   bo_trim = calloc(1, sizeof(*bo_trim));
   assert(bo_trim);
   bo_trim->bo = &backings[6];
   list_addtail(&bo_trim->link, &bos);
   hk_cmd_pool_free_bo_list(&pool_b, HK_CMD_BO_MAIN, &bos);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 1);
   hk_TrimCommandPool(hk_device_to_handle(&dev), cp1, 0);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 0);
   assert(backings[6].refcnt == 1);
   dev.num_cmd_pools = 1;
   hk_DestroyCommandPool(hk_device_to_handle(&dev), cp1, NULL);

   /* Pushing past the device-wide USC cap destroys the overflow BOs. */
   dev.num_cmd_pools = 1025;
   const unsigned usc_total = HK_CMD_DEVICE_USC_BO_MAX + 5;
   struct agx_bo *usc_backings = calloc(usc_total, sizeof(*usc_backings));
   assert(usc_backings);
   for (unsigned i = 0; i < usc_total; ++i) {
      usc_backings[i].refcnt = 2;
      struct hk_cmd_bo *bo = calloc(1, sizeof(*bo));
      assert(bo);
      bo->bo = &usc_backings[i];
      list_addtail(&bo->link, &bos);
   }
   hk_cmd_pool_free_bo_list(&pool_b, HK_CMD_BO_USC, &bos);
   assert(pool_b.num_free_bos[HK_CMD_BO_USC] == 0);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_USC] == HK_CMD_DEVICE_USC_BO_MAX);
   /* When admission is limited, evict the five oldest BOs. */
   for (unsigned i = 0; i < usc_total; ++i)
      assert(usc_backings[i].refcnt == (i < 5 ? 1 : 2));

   /* Device teardown destroys every remaining cached BO. */
   hk_device_finish_cmd_bos(&dev);
   for (unsigned i = 0; i < usc_total; ++i)
      assert(usc_backings[i].refcnt == 1);
   free(usc_backings);
   finish_mock_device(&dev);

   /* Virtio keeps the device-wide BO cache disabled. */
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, true);
   hk_device_init_cmd_bos(&dev);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) == 0);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) == 0);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_USC) == 0);
   hk_device_finish_cmd_bos(&dev);
   finish_mock_device(&dev);

   /* RAM-scaled caps on <= 8 GiB and <= 16 GiB native devices keep idle
    * dev->cmd_bos and per-pool BO caches proportional to system memory. */
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
   dev.dev.total_ram_B = 8ull * 1024 * 1024 * 1024;
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_CMD_DEVICE_MAIN_BO_MAX / 4u);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
          HK_CMD_DEVICE_ROOT_BO_MAX / 4u);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_USC) ==
          HK_CMD_DEVICE_USC_BO_MAX / 4u);
   assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX / 4u);
   assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX / 4u);
   assert(hk_cmd_pool_ioto_span_cache_max(&dev.dev) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX / 4u);
   assert(hk_cmd_pool_vdm_span_cache_max(&dev.dev) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX / 4u);
   assert(hk_cmd_pool_reset_warm_bo_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_BO_MAX);
   assert(hk_cmd_pool_reset_warm_small_span_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_SMALL_SPAN_MAX);
   assert(hk_cmd_pool_reset_warm_stream_span_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_STREAM_SPAN_MAX);
   dev.dev.total_ram_B = 16ull * 1024 * 1024 * 1024;
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_CMD_DEVICE_MAIN_BO_MAX / 2u);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
          HK_CMD_DEVICE_ROOT_BO_MAX / 2u);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_USC) ==
          HK_CMD_DEVICE_USC_BO_MAX / 2u);
   assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX / 2u);
   assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX / 2u);
   assert(hk_cmd_pool_ioto_span_cache_max(&dev.dev) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX / 2u);
   assert(hk_cmd_pool_vdm_span_cache_max(&dev.dev) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX / 2u);
   assert(hk_cmd_pool_reset_warm_bo_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_BO_MAX);
   assert(hk_cmd_pool_reset_warm_small_span_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_SMALL_SPAN_MAX);
   assert(hk_cmd_pool_reset_warm_stream_span_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_STREAM_SPAN_MAX);
   dev.dev.total_ram_B = 32ull * 1024 * 1024 * 1024;
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_CMD_DEVICE_MAIN_BO_MAX);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
          HK_CMD_DEVICE_ROOT_BO_MAX);
   assert(hk_cmd_device_bo_cache_max(&dev.dev, HK_CMD_BO_USC) ==
          HK_CMD_DEVICE_USC_BO_MAX);
   assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX);
   assert(hk_cmd_pool_ioto_span_cache_max(&dev.dev) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX);
   assert(hk_cmd_pool_vdm_span_cache_max(&dev.dev) ==
          HK_G17P_CMD_POOL_MAIN_BO_MAX);
   assert(hk_cmd_pool_reset_warm_bo_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_BO_MAX_HIGH_RAM);
   assert(hk_cmd_pool_reset_warm_small_span_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_SMALL_SPAN_MAX_HIGH_RAM);
   assert(hk_cmd_pool_reset_warm_stream_span_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_STREAM_SPAN_MAX_HIGH_RAM);
   finish_mock_device(&dev);

   /* hk_ResetCommandPool(pool, 0) trims peak-frame local BO caches down to the
    * RAM-scaled warm watermark, retaining the hottest LIFO-head BOs locally and
    * returning trimmed excess whole BOs to dev->cmd_bos (destroying overflow
    * past the RAM-scaled device cache limit). */
   const uint64_t ram_tiers[2] = {
      16ull * 1024 * 1024 * 1024,
      36ull * 1024 * 1024 * 1024,
   };
   for (unsigned tier = 0; tier < 2; ++tier) {
      init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
      dev.dev.total_ram_B = ram_tiers[tier];
      hk_device_init_cmd_bos(&dev);
      dev.num_cmd_pools = 1;
      struct hk_cmd_pool warm_pool;
      init_mock_pool(&warm_pool, &dev);
      vk_object_base_init(&dev.vk, &warm_pool.vk.base,
                          VK_OBJECT_TYPE_COMMAND_POOL);
      list_inithead(&warm_pool.vk.command_buffers);
      list_inithead(&warm_pool.vk.free_command_buffers[0]);
      list_inithead(&warm_pool.vk.free_command_buffers[1]);

      const unsigned warm_max = hk_cmd_pool_reset_warm_bo_max(&dev.dev);
      const unsigned excess = 8;
      const unsigned spike = warm_max + excess;
      struct agx_bo *spike_backings = calloc(spike, sizeof(*spike_backings));
      assert(spike_backings);
      list_inithead(&bos);
      for (unsigned i = 0; i < spike; ++i) {
         spike_backings[i].refcnt = 2;
         struct hk_cmd_bo *bo = calloc(1, sizeof(*bo));
         assert(bo);
         bo->bo = &spike_backings[i];
         list_addtail(&bo->link, &bos);
      }
      hk_cmd_pool_free_bo_list(&warm_pool, HK_CMD_BO_MAIN, &bos);
      assert(warm_pool.num_free_bos[HK_CMD_BO_MAIN] == spike);

      assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                                 hk_cmd_pool_to_handle(&warm_pool), 0) ==
             VK_SUCCESS);
      assert(warm_pool.num_free_bos[HK_CMD_BO_MAIN] == warm_max);
      /* Excess whole BOs were returned to dev->cmd_bos instead of destroyed. */
      assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == excess);
      for (unsigned i = 0; i < spike; ++i)
         assert(spike_backings[i].refcnt == 2);

      /* Re-allocating after reset hits the recycled dev->cmd_bos entries
       * hottest-first once the local pool cache is drained. */
      struct hk_cmd_bo *popped = NULL;
      for (unsigned i = 0; i < warm_max; ++i) {
         assert(hk_cmd_pool_alloc_bo(&warm_pool, HK_CMD_BO_MAIN, &popped) ==
                VK_SUCCESS);
         assert(popped->bo == &spike_backings[spike - 1 - i]);
         list_addtail(&popped->link, &bos);
      }
      assert(hk_cmd_pool_alloc_bo(&warm_pool, HK_CMD_BO_MAIN, &popped) ==
             VK_SUCCESS);
      assert(popped->bo == &spike_backings[excess - 1]);
      assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == excess - 1);
      list_addtail(&popped->link, &bos);
      hk_cmd_pool_free_bo_list(&warm_pool, HK_CMD_BO_MAIN, &bos);

      hk_TrimCommandPool(hk_device_to_handle(&dev),
                         hk_cmd_pool_to_handle(&warm_pool), 0);
      assert(warm_pool.num_free_bos[HK_CMD_BO_MAIN] == 0);
      assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 0);
      for (unsigned i = 0; i < spike; ++i)
         assert(spike_backings[i].refcnt == 1);
      free(spike_backings);
      vk_object_base_finish(&warm_pool.vk.base);
      hk_device_finish_cmd_bos(&dev);
      finish_mock_device(&dev);
   }

   /* Virtio keeps tight reset warm caps and destroys excess BOs immediately
    * since dev->cmd_bos is disabled on virtio. */
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, true);
   dev.dev.total_ram_B = 64ull * 1024 * 1024 * 1024;
   hk_device_init_cmd_bos(&dev);
   dev.num_cmd_pools = 1;
   assert(hk_cmd_pool_reset_warm_bo_max(&dev.dev) ==
          HK_CMD_POOL_RESET_WARM_BO_MAX);
   struct hk_cmd_pool virtio_pool;
   init_mock_pool(&virtio_pool, &dev);
   vk_object_base_init(&dev.vk, &virtio_pool.vk.base,
                       VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&virtio_pool.vk.command_buffers);
   list_inithead(&virtio_pool.vk.free_command_buffers[0]);
   list_inithead(&virtio_pool.vk.free_command_buffers[1]);
   const unsigned v_spike = HK_CMD_POOL_RESET_WARM_BO_MAX + 4;
   struct agx_bo *v_backings = calloc(v_spike, sizeof(*v_backings));
   assert(v_backings);
   list_inithead(&bos);
   for (unsigned i = 0; i < v_spike; ++i) {
      v_backings[i].refcnt = 2;
      struct hk_cmd_bo *bo = calloc(1, sizeof(*bo));
      assert(bo);
      bo->bo = &v_backings[i];
      list_addtail(&bo->link, &bos);
   }
   hk_cmd_pool_free_bo_list(&virtio_pool, HK_CMD_BO_MAIN, &bos);
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&virtio_pool), 0) ==
          VK_SUCCESS);
   assert(virtio_pool.num_free_bos[HK_CMD_BO_MAIN] ==
          HK_CMD_POOL_RESET_WARM_BO_MAX);
   assert(dev.cmd_bos.num_free_bos[HK_CMD_BO_MAIN] == 0);
   for (unsigned i = 0; i < v_spike; ++i)
      assert(v_backings[i].refcnt == (i < 4 ? 1 : 2));
   hk_TrimCommandPool(hk_device_to_handle(&dev),
                      hk_cmd_pool_to_handle(&virtio_pool), 0);
   for (unsigned i = 0; i < v_spike; ++i)
      assert(v_backings[i].refcnt == 1);
   free(v_backings);
   vk_object_base_finish(&virtio_pool.vk.base);
   hk_device_finish_cmd_bos(&dev);
   finish_mock_device(&dev);
}

static void
test_hk_cs_warm_dynarrays(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);

   struct hk_cmd_buffer cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;

   uint8_t root_buf[4096];
   struct agx_ptr root = { .gpu = 0x100000, .cpu = root_buf };
   struct hk_cs *cs = hk_cs_create_at(&cmd, false, root);
   assert(cs != NULL);

   /* Populate all 8 dynarrays with small payloads. */
   uint32_t dummy = 0xdeadbeef;
   util_dynarray_append(&cs->compute_resources, dummy);
   util_dynarray_append(&cs->render_resources, dummy);
   util_dynarray_append(&cs->imm_writes, dummy);
   util_dynarray_append(&cs->imm_write_query_ranges, dummy);
   util_dynarray_append(&cs->oq_stamps, dummy);
   util_dynarray_append(&cs->query_access_ranges, dummy);
   util_dynarray_append(&cs->scissor, dummy);
   util_dynarray_append(&cs->depth_bias, dummy);

   void *p_cr = cs->compute_resources.data;
   void *p_rr = cs->render_resources.data;
   void *p_iw = cs->imm_writes.data;
   void *p_iq = cs->imm_write_query_ranges.data;
   void *p_oq = cs->oq_stamps.data;
   void *p_qa = cs->query_access_ranges.data;
   void *p_sc = cs->scissor.data;
   void *p_db = cs->depth_bias.data;
   assert(p_cr && p_rr && p_iw && p_iq && p_oq && p_qa && p_sc && p_db);

   hk_cs_recycle(&pool, cs);
   assert(pool.num_free_cs == 1);

   struct hk_cs *cs2 = hk_cs_create_at(&cmd, true, root);
   assert(cs2 == cs);
   assert(pool.num_free_cs == 0);
   assert(cs2->compute_resources.size == 0 && cs2->compute_resources.data == p_cr);
   assert(cs2->render_resources.size == 0 && cs2->render_resources.data == p_rr);
   assert(cs2->imm_writes.size == 0 && cs2->imm_writes.data == p_iw);
   assert(cs2->imm_write_query_ranges.size == 0 &&
          cs2->imm_write_query_ranges.data == p_iq);
   assert(cs2->oq_stamps.size == 0 && cs2->oq_stamps.data == p_oq);
   assert(cs2->query_access_ranges.size == 0 &&
          cs2->query_access_ranges.data == p_qa);
   assert(cs2->scissor.size == 0 && cs2->scissor.data == p_sc);
   assert(cs2->depth_bias.size == 0 && cs2->depth_bias.data == p_db);

   /* Oversized (> 64 KiB) dynarray must be freed on recycle so huge one-shot
    * passes do not pin memory in the pool cache. */
   assert(util_dynarray_ensure_cap(&cs2->render_resources,
                                   HK_CS_DYNARRAY_MAX_RETAIN + 4096));
   hk_cs_recycle(&pool, cs2);
   struct hk_cs *cs3 = hk_cs_create_at(&cmd, false, root);
   assert(cs3 == cs2);
   assert(cs3->render_resources.data == NULL &&
          cs3->render_resources.capacity == 0);
   assert(cs3->compute_resources.data == p_cr);

   hk_cs_destroy(cs3);

   /* Verify hk_cs_recycle() caches up to HK_CMD_POOL_CS_CACHE_MAX streams
    * (with warm dynarrays) and destroys any overflow beyond the cap. */
   enum { EXTRA_CS = 8 };
   const unsigned total_cs = HK_CMD_POOL_CS_CACHE_MAX + EXTRA_CS;
   struct hk_cs **batch = calloc(total_cs, sizeof(*batch));
   void **saved_rr = calloc(total_cs, sizeof(*saved_rr));
   assert(batch && saved_rr);

   for (unsigned i = 0; i < total_cs; ++i) {
      batch[i] = hk_cs_create_at(&cmd, false, root);
      assert(batch[i] != NULL);
      util_dynarray_append(&batch[i]->render_resources, dummy);
      saved_rr[i] = batch[i]->render_resources.data;
      assert(saved_rr[i] != NULL);
   }
   assert(pool.num_free_cs == 0);

   for (unsigned i = 0; i < total_cs; ++i)
      hk_cs_recycle(&pool, batch[i]);
   assert(pool.num_free_cs == HK_CMD_POOL_CS_CACHE_MAX);

   /* Re-acquire all HK_CMD_POOL_CS_CACHE_MAX cached streams in LIFO order and
    * verify every single one retains its warm render_resources allocation. */
   struct hk_cs **reused_batch = calloc(HK_CMD_POOL_CS_CACHE_MAX,
                                        sizeof(*reused_batch));
   assert(reused_batch != NULL);
   for (unsigned i = 0; i < HK_CMD_POOL_CS_CACHE_MAX; ++i) {
      const unsigned expect_idx = HK_CMD_POOL_CS_CACHE_MAX - 1 - i;
      struct hk_cs *reused = hk_cs_create_at(&cmd, false, root);
      assert(reused == batch[expect_idx]);
      assert(reused->render_resources.size == 0);
      assert(reused->render_resources.data == saved_rr[expect_idx]);
      reused_batch[i] = reused;
   }
   assert(pool.num_free_cs == 0);
   assert(list_is_empty(&pool.free_cs));

   for (unsigned i = 0; i < HK_CMD_POOL_CS_CACHE_MAX; ++i)
      hk_cs_recycle(&pool, reused_batch[i]);
   assert(pool.num_free_cs == HK_CMD_POOL_CS_CACHE_MAX);

   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);
   hk_TrimCommandPool(hk_device_to_handle(&dev), hk_cmd_pool_to_handle(&pool), 0);
   assert(pool.num_free_cs == 0);
   assert(list_is_empty(&pool.free_cs));

   free(reused_batch);
   free(saved_rr);
   free(batch);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_cmd_buffer_pristine_and_release_bos(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_cmd = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_cmd) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   /* Freshly created command buffer must already be marked pristine. */
   assert(cmd->g17p_pristine);

   /* Idle release_bos must not touch recent_retained_bos when no BOs retained. */
   struct agx_bo sentinel = {0};
   cmd->recent_retained_bos[0] = &sentinel;
   hk_cmd_buffer_release_bos(cmd, &dev.dev);
   assert(cmd->recent_retained_bos[0] == &sentinel);
   cmd->recent_retained_bos[0] = NULL;

   /* Small recordings (<= HK_RETAINED_INLINE_MAX unique BOs) stay inline in
    * recent_retained_bos[] without allocating retained_set. */
   struct agx_bo bos[HK_RETAINED_INLINE_MAX + 2];
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      bos[i] = (struct agx_bo){ .refcnt = 2 };

   for (unsigned i = 0; i < HK_RETAINED_INLINE_MAX; ++i) {
      hk_cmd_buffer_retain_bo(cmd, &bos[i]);
      hk_cmd_buffer_retain_bo(cmd, &bos[i]); /* duplicate ignored */
      assert(cmd->retained_inline_count == i + 1);
      assert(cmd->retained_set_count == 0);
      assert(cmd->retained_set == NULL);
      assert(p_atomic_read(&bos[i].refcnt) == 3);
   }
   hk_cmd_buffer_release_bos(cmd, &dev.dev);
   assert(cmd->retained_inline_count == 0);
   assert(cmd->retained_set_count == 0);
   assert(cmd->retained_set == NULL);
   for (unsigned i = 0; i < HK_RETAINED_INLINE_MAX; ++i)
      assert(p_atomic_read(&bos[i].refcnt) == 2);

   /* Exceeding HK_RETAINED_INLINE_MAX migrates all inline entries into
    * retained_set and clears both tables on release. */
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      hk_cmd_buffer_retain_bo(cmd, &bos[i]);
   assert(cmd->retained_inline_count == 0);
   assert(cmd->retained_set != NULL);
   assert(cmd->retained_set_count == ARRAY_SIZE(bos));
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i) {
      hk_cmd_buffer_retain_bo(cmd, &bos[i]); /* hash/cache dedup */
      assert(p_atomic_read(&bos[i].refcnt) == 3);
   }
   hk_cmd_buffer_release_bos(cmd, &dev.dev);
   assert(cmd->retained_inline_count == 0);
   assert(cmd->retained_set_count == 0);
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      assert(p_atomic_read(&bos[i].refcnt) == 2);
   for (unsigned i = 0; i < ARRAY_SIZE(cmd->recent_retained_bos); ++i)
      assert(cmd->recent_retained_bos[i] == NULL);

   /* After release, a small recording uses inline mode again without zeroing
    * retained_set. */
   hk_cmd_buffer_retain_bo(cmd, &bos[0]);
   assert(cmd->retained_inline_count == 1);
   assert(cmd->retained_set_count == 0);
   hk_cmd_buffer_release_bos(cmd, &dev.dev);
   assert(cmd->retained_inline_count == 0);
   assert(p_atomic_read(&bos[0].refcnt) == 2);

   /* Push descriptor set pool recycling & dirty_size tracking: seed a push
    * set on the cmdbuf, reset it (which recycles into pool.free_push_sets),
    * then verify hk_TrimCommandPool frees cached push sets cleanly. */
   struct hk_push_descriptor_set *push =
      vk_zalloc(&pool.vk.alloc, sizeof(*push), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   assert(push != NULL);
   push->size = 128;
   push->dirty_size = 256;
   memset(push->data, 0xab, 256);
   cmd->g17p_pristine = false;
   cmd->used_gfx = true;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->state.gfx.descriptors.push[0] = push;
   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(cmd->state.gfx.descriptors.push[0] == NULL);
   assert(pool.num_free_push_sets == 1);
   assert(pool.free_push_sets[0] == push);
   assert(cmd->g17p_pristine);

   hk_TrimCommandPool(hk_device_to_handle(&dev), hk_cmd_pool_to_handle(&pool), 0);
   assert(pool.num_free_push_sets == 0);

   hk_cmd_buffer_ops.destroy(vk_cmd);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_reset_command_pool_and_pristine_skip(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_pristine = NULL;
   struct vk_command_buffer *vk_recorded = NULL;
   struct vk_command_buffer *vk_secondary = NULL;
   struct vk_command_buffer *vk_freed = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_pristine) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_recorded) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_secondary) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_freed) == VK_SUCCESS);

   /* Move vk_freed onto pool's recycled free_command_buffers list to verify
    * VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT trims it cleanly. */
   list_del(&vk_freed->pool_link);
   list_add(&vk_freed->pool_link,
            &pool.vk.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_PRIMARY]);

   struct hk_cmd_buffer *pristine =
      container_of(vk_pristine, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *recorded =
      container_of(vk_recorded, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *secondary =
      container_of(vk_secondary, struct hk_cmd_buffer, vk);

   /* 1. Direct hk_cmd_buffer_ops.reset(..., 0) must early-out on an already
    * pristine INITIAL buffer without running the reset/memset body. */
   assert(pristine->g17p_pristine);
   assert(pristine->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   pristine->render_pack.head_epoch = 0x1234;
   hk_cmd_buffer_ops.reset(&pristine->vk, 0);
   assert(pristine->render_pack.head_epoch == 0x1234);
   assert(pristine->g17p_pristine);

   /* 2. Seed recorded primary buffer with 12 control streams + push set +
    * dirty state, and begin secondary buffer so both sit on pool.dirty_cmds. */
   uint8_t root_buf[4096];
   struct agx_ptr root = { .gpu = 0x200000, .cpu = root_buf };
   uint32_t dummy = 0x12345678;

   VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(recorded),
                                &begin_info) == VK_SUCCESS);
   recorded->used_gfx = true;
   recorded->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   recorded->geom_index_count = 42;
   recorded->render_pack.head_epoch = 0x5678;
   for (unsigned i = 0; i < 12; ++i) {
      struct hk_cs *cs = hk_cs_create_at(recorded, (i & 1) != 0, root);
      assert(cs != NULL);
      util_dynarray_append(&cs->render_resources, dummy);
      list_addtail(&cs->node, &recorded->control_streams);
   }
   struct hk_push_descriptor_set *push =
      vk_zalloc(&pool.vk.alloc, sizeof(*push), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   assert(push != NULL);
   recorded->state.gfx.descriptors.push[0] = push;

   VkCommandBufferInheritanceConditionalRenderingInfoEXT sec_cond = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT,
      .conditionalRenderingEnable = VK_TRUE,
   };
   VkCommandBufferInheritanceInfo sec_inh_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &sec_cond,
   };
   VkCommandBufferBeginInfo sec_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &sec_inh_info,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(secondary),
                                &sec_begin) == VK_SUCCESS);
   assert(list_length(&pool.dirty_cmds) == 2);

   /* 3. hk_ResetCommandPool(dev, pool, 0): skips pristine, resets recorded &
    * secondary, recycles all 12 control streams and push set into pool. */
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&pool), 0) == VK_SUCCESS);
   assert(pristine->render_pack.head_epoch == 0x1234);
   assert(pristine->g17p_pristine);

   assert(recorded->g17p_pristine);
   assert(recorded->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(recorded->geom_index_count == 0);
   assert(recorded->render_pack.head_epoch == 0);
   assert(recorded->state.gfx.descriptors.push[0] == NULL);
   assert(list_is_empty(&recorded->control_streams));
   assert(pool.num_free_cs == 12);
   assert(pool.num_free_push_sets == 1);

   assert(secondary->g17p_pristine);
   assert(secondary->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(secondary->usage_flags == 0);
   assert(!secondary->state.conditional.inherited);
   assert(!list_is_empty(
      &pool.vk.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_PRIMARY]));

   /* 4. Second hk_ResetCommandPool(..., 0) skips all pristine buffers and
    * preserves the pool's warm caches. */
   recorded->render_pack.head_epoch = 0xfeed;
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&pool), 0) == VK_SUCCESS);
   assert(pristine->render_pack.head_epoch == 0x1234);
   assert(recorded->render_pack.head_epoch == 0xfeed);
   assert(pool.num_free_cs == 12);
   assert(pool.num_free_push_sets == 1);

   /* 5. Re-record recorded buffer with 4 recycled streams, then reset with
    * VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT: resets buffers AND releases
    * all cached CS, push sets, and recycled free command buffers. */
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(recorded),
                                &begin_info) == VK_SUCCESS);
   recorded->used_gfx = true;
   recorded->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   for (unsigned i = 0; i < 4; ++i) {
      struct hk_cs *cs = hk_cs_create_at(recorded, false, root);
      assert(cs != NULL);
      list_addtail(&cs->node, &recorded->control_streams);
   }
   assert(pool.num_free_cs == 8);

   assert(hk_ResetCommandPool(
             hk_device_to_handle(&dev), hk_cmd_pool_to_handle(&pool),
             VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
   assert(pristine->render_pack.head_epoch == 0);
   assert(pristine->g17p_pristine);
   assert(recorded->render_pack.head_epoch == 0);
   assert(recorded->g17p_pristine);
   assert(recorded->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(list_is_empty(&recorded->control_streams));
   assert(pool.num_free_cs == 0);
   assert(list_is_empty(&pool.free_cs));
   assert(pool.num_free_push_sets == 0);
   assert(list_is_empty(
      &pool.vk.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_PRIMARY]));

   hk_cmd_buffer_ops.destroy(vk_secondary);
   hk_cmd_buffer_ops.destroy(vk_recorded);
   hk_cmd_buffer_ops.destroy(vk_pristine);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_cmd_pending_pooling(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_queue queue;
   memset(&queue, 0, sizeof(queue));
   list_inithead(&queue.cmd_pending);

   struct agx_bo bo1 = { .refcnt = 2 };
   struct agx_bo bo2 = { .refcnt = 2 };
   struct agx_bo *extras[2] = { &bo1, &bo2 };

   /* First single-chunk pending record allocates ONCE (single allocation, not
    * two), creates 1 syncobj, and returns both record + syncobj to pools when
    * ended with attempted == 0. */
   alloc_count = 0;
   free_count = 0;
   fake_syncobj_creates = 0;
   fake_syncobj_destroys = 0;

   struct hk_cmd_pending *p1 = NULL;
   assert(hk_cmd_pending_begin(&dev, 1, extras, 2, &queue, NULL, NULL, true,
                               &p1) == VK_SUCCESS);
   assert(p1 != NULL);
   assert(alloc_count == 1);
   assert(fake_syncobj_creates == 1);
   assert(p_atomic_read(&bo1.refcnt) == 3);
   assert(p_atomic_read(&bo2.refcnt) == 3);

   hk_cmd_pending_end(&dev, p1, &queue, VK_SUCCESS);
   assert(p_atomic_read(&bo1.refcnt) == 2);
   assert(p_atomic_read(&bo2.refcnt) == 2);
   assert(dev.cmd_pending_free_count == 1);
   assert(dev.cmd_syncobj_count == 1);
   assert(free_count == 0);

   /* Second single-chunk pending record reuses BOTH the pooled record AND the
    * recycled syncobj -> ZERO heap allocations and ZERO drmSyncobjCreate calls. */
   struct hk_cmd_pending *p2 = NULL;
   assert(hk_cmd_pending_begin(&dev, 1, extras, 2, &queue, NULL, NULL, true,
                               &p2) == VK_SUCCESS);
   assert(p2 == p1);
   assert(alloc_count == 1);
   assert(fake_syncobj_creates == 1);
   assert(dev.cmd_pending_free_count == 0);
   assert(dev.cmd_syncobj_count == 0);
   hk_cmd_pending_end(&dev, p2, &queue, VK_SUCCESS);
   assert(dev.cmd_pending_free_count == 1);
   assert(dev.cmd_syncobj_count == 1);

   /* Multi-chunk / >4 BO record allocates ONCE (single combined slab) and
    * frees directly on release without polluting cmd_pending_free. */
   struct agx_bo *many[6] = { &bo1, &bo2, &bo1, &bo2, &bo1, &bo2 };
   unsigned allocs_before = alloc_count;
   unsigned frees_before = free_count;
   struct hk_cmd_pending *p3 = NULL;
   assert(hk_cmd_pending_begin(&dev, 3, many, 6, &queue, NULL, NULL, true,
                               &p3) == VK_SUCCESS);
   assert(p3 != NULL);
   assert(alloc_count == allocs_before + 1);
   hk_cmd_pending_end(&dev, p3, &queue, VK_SUCCESS);
   assert(free_count == frees_before + 1);
   assert(dev.cmd_pending_free_count == 1);

   /* Teardown frees the pooled record and all cached syncobjs cleanly. */
   finish_mock_device(&dev);
   assert(dev.cmd_pending_free_count == 0);
   assert(dev.cmd_syncobj_count == 0);
   assert(free_count == alloc_count);
   assert(fake_syncobj_destroys == fake_syncobj_creates);
}

static bool
image_plane_compresses(enum agx_chip chip, const VkImageCreateInfo *info,
                       unsigned plane)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, chip, false);

   VkImage handle = VK_NULL_HANDLE;
   VkResult res = hk_CreateImage(hk_device_to_handle(&dev), info, NULL, &handle);
   assert(res == VK_SUCCESS);
   VK_FROM_HANDLE(hk_image, img, handle);
   assert(plane < img->plane_count);
   const bool compressed = img->planes[plane].layout.compressed;
   hk_DestroyImage(hk_device_to_handle(&dev), handle, NULL);
   finish_mock_device(&dev);
   return compressed;
}

static bool
image_compresses(enum agx_chip chip, const VkImageCreateInfo *info)
{
   return image_plane_compresses(chip, info, 0);
}

static void
test_compression_admission(void)
{
   /* 1. Format-class-exhaustive mutable helper. */
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R8_UNORM));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R8_SNORM));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R8_UINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R8_SINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R32G32B32A32_SFLOAT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R32G32B32A32_UINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R32G32B32A32_SINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_D16_UNORM));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_D32_SFLOAT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_D32_SFLOAT_S8_UINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_S8_UINT));

   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R8G8B8A8_UNORM));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_B8G8R8A8_UNORM));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R16G16_UNORM));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R32_SFLOAT));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R16G16B16A16_SFLOAT));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R8G8_UNORM));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R16_UNORM));

   /* 2. Mutable images without a format list compress across ALL generations
    * when their entire Vulkan compatibility class shares one AIL layout. */
   static const enum agx_chip all_gens[] = {
      AGX_CHIP_G14G, AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S,
   };
   for (unsigned g = 0; g < ARRAY_SIZE(all_gens); ++g) {
      VkImageCreateInfo r8 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8_UNORM,
         .extent = { 256, 256, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      assert(image_compresses(all_gens[g], &r8));

      VkImageCreateInfo rgba32 = r8;
      rgba32.format = VK_FORMAT_R32G32B32A32_SFLOAT;
      assert(image_compresses(all_gens[g], &rgba32));

      VkImageCreateInfo depth = r8;
      depth.format = VK_FORMAT_D32_SFLOAT;
      depth.usage =
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      assert(image_compresses(all_gens[g], &depth));

      /* Multi-layout 32-bit class without format list stays plain. */
      VkImageCreateInfo rgba8 = r8;
      rgba8.format = VK_FORMAT_R8G8B8A8_UNORM;
      assert(!image_compresses(all_gens[g], &rgba8));

      /* Disjoint images (multi-plane YCbCr planes and single-plane images
       * aliasing a plane via ALIAS_BIT | DISJOINT_BIT) stay plain across all
       * generations so both images agree on an uncompressed layout. */
      VkImageCreateInfo r8_disjoint = r8;
      r8_disjoint.flags |=
         VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_DISJOINT_BIT;
      assert(!image_compresses(all_gens[g], &r8_disjoint));
   }

   /* 3. Multi-plane 4:2:2 YCbCr chroma plane uses vertical denominator scale
    * [1] (= 1), not horizontal [0] (= 2): a 64x16 4:2:2 image has a 32x16
    * chroma plane (>= 16x16 minimum for compression), while 64x14 has a 32x14
    * chroma plane and stays uncompressed. */
   VkImageCreateInfo ycbcr422_16 = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_G8_B8R8_2PLANE_422_UNORM,
      .extent = { 64, 16, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   assert(image_plane_compresses(AGX_CHIP_G14G, &ycbcr422_16, 0));
   assert(image_plane_compresses(AGX_CHIP_G14G, &ycbcr422_16, 1));

   VkImageCreateInfo ycbcr422_14 = ycbcr422_16;
   ycbcr422_14.extent.height = 14;
   assert(!image_plane_compresses(AGX_CHIP_G14G, &ycbcr422_14, 0));
   assert(!image_plane_compresses(AGX_CHIP_G14G, &ycbcr422_14, 1));

   /* 3. M5 storage compression admits newly enabled 4-byte non-atomic formats,
    * TRANSIENT_ATTACHMENT_BIT, and mutable class-exhaustive formats without a
    * format list, while keeping storage-only R8 uncompressed. */
   static const VkFormat m5_storage_fmts[] = {
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_A8B8G8R8_UNORM_PACK32,
      VK_FORMAT_A8B8G8R8_SNORM_PACK32,
      VK_FORMAT_A8B8G8R8_UINT_PACK32,
      VK_FORMAT_A8B8G8R8_SINT_PACK32,
      VK_FORMAT_A8B8G8R8_SRGB_PACK32,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_A2B10G10R10_UINT_PACK32,
      VK_FORMAT_A2R10G10B10_UNORM_PACK32,
   };
   for (unsigned f = 0; f < ARRAY_SIZE(m5_storage_fmts); ++f) {
      VkImageCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = m5_storage_fmts[f],
         .extent = { 1280, 720, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      assert(image_compresses(AGX_CHIP_G17S, &info));
      /* Native HAL200 (G15/G16/G17P) compresses non-aliased COLOR_ATTACHMENT |
       * STORAGE via lazy decompression, while ALIAS_BIT, storage-only, and
       * disjoint images stay plain. */
      assert(!image_compresses(AGX_CHIP_G17P, &info));
      VkImageCreateInfo non_alias = info;
      non_alias.flags &= ~VK_IMAGE_CREATE_ALIAS_BIT;
      assert(image_compresses(AGX_CHIP_G17P, &non_alias));
      VkImageCreateInfo storage_only = info;
      storage_only.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      assert(!image_compresses(AGX_CHIP_G17P, &storage_only));
      storage_only.flags &= ~VK_IMAGE_CREATE_ALIAS_BIT;
      assert(!image_compresses(AGX_CHIP_G17P, &storage_only));
      VkImageCreateInfo alias_disjoint = info;
      alias_disjoint.flags |= VK_IMAGE_CREATE_DISJOINT_BIT;
      assert(!image_compresses(AGX_CHIP_G17P, &alias_disjoint));
   }

   /* M5 mutable R8 (RT+storage) and RGBA32F (storage) without format list. */
   VkImageCreateInfo m5_r8_rt_uav = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_ALIAS_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8_UNORM,
      .extent = { 512, 512, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   assert(image_compresses(AGX_CHIP_G17S, &m5_r8_rt_uav));

   /* Storage-only R8 remains uncompressed on M5. */
   VkImageCreateInfo m5_r8_uav_only = m5_r8_rt_uav;
   m5_r8_uav_only.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   assert(!image_compresses(AGX_CHIP_G17S, &m5_r8_uav_only));

   /* 4. M5 MSAA compression accepts zero-handle external memory info in pNext
    * (matching host-image-copy queries) while still rejecting real exports. */
   VkExternalMemoryImageCreateInfo ext0 = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = 0,
   };
   VkImageCreateInfo msaa = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &ext0,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 1920, 1080, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   assert(hk_m5_msaa_color_compression_eligible(AGX_CHIP_G17S, 0, &msaa));
   ext0.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
   assert(!hk_m5_msaa_color_compression_eligible(AGX_CHIP_G17S, 0, &msaa));

   /* 5. Interchange format list ignores VK_FORMAT_UNDEFINED entries. */
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
   const VkFormat ix_views[] = {
      VK_FORMAT_UNDEFINED,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_B8G8R8A8_UNORM,
   };
   VkImageFormatListCreateInfo ix_list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      .viewFormatCount = ARRAY_SIZE(ix_views),
      .pViewFormats = ix_views,
   };
   VkPhysicalDeviceImageDrmFormatModifierInfoEXT ix_mod = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .pNext = &ix_list,
      .drmFormatModifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkPhysicalDeviceImageFormatInfo2 ix_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &ix_mod,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
   };
   VkImageFormatProperties2 ix_props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(&pdev), &ix_info, &ix_props) ==
          VK_SUCCESS);
   finish_mock_device(&dev);
}

static void
test_partial_reset_and_cs_create_poisoning(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_cmd = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_cmd) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);

   /* 1. hk_sync_reset() zeroes prefix & counts without zeroing tail arrays. */
   memset(&cmd->sync, 0xaa, sizeof(cmd->sync));
   hk_sync_reset(cmd);
   assert(cmd->sync.next_seq == 0);
   assert(cmd->sync.stamp_copy_count == 0);
   assert(cmd->sync.pass_fp_count == 0);
   assert(cmd->sync.xfer_write_count == 0);
   assert(((const uint8_t *)&cmd->sync.stamp_copies[0])[0] == 0xaa);
   assert(((const uint8_t *)&cmd->sync.pass_fp[0])[0] == 0xaa);
   assert(((const uint8_t *)&cmd->sync.xfer_writes[0])[0] == 0xaa);

   /* 2. hk_render_pack_reset() zeroes prefix & guards, leaves tail untouched. */
   memset(&cmd->render_pack, 0xbb, sizeof(cmd->render_pack));
   hk_render_pack_reset(&cmd->render_pack);
   assert(!cmd->render_pack.head);
   assert(!cmd->render_pack.tail);
   assert(!cmd->render_pack.empty_resume);
   assert(!cmd->render_pack.empty_suspend);
   assert(cmd->render_pack.transition_count == 0);
   assert(((const uint8_t *)&cmd->render_pack.head_pass)[0] == 0xbb);
   assert(((const uint8_t *)&cmd->render_pack.tail_pass)[0] == 0xbb);
   assert(((const uint8_t *)&cmd->render_pack.empty_pass)[0] == 0xbb);
   assert(((const uint8_t *)&cmd->render_pack.transitions[0])[0] == 0xbb);

   /* 3. hk_drm_attachment_set_init() + can_add() ignore poisoned tail slots. */
   struct hk_drm_attachment_set att;
   memset(&att, 0xcc, sizeof(att));
   hk_drm_attachment_set_init(&att);
   assert(att.count == 0 && att.complete);
   assert(((const uint8_t *)&att.list[0])[0] == 0xcc);
   assert(hk_drm_attachment_set_add(&att, 0x10000, 0x1000));
   assert(att.count == 1 && att.list[0].pointer == 0x10000);
   const struct drm_asahi_attachment extra = { .pointer = 0x20000, .size = 0x1000 };
   assert(hk_drm_attachment_set_can_add(&att, &extra, 1, 2));
   assert(!hk_drm_attachment_set_can_add(&att, &extra, 1, 1));

   /* 4. hk_cmd_buffer reset skips guarded caches, dynbuf_ranges, deferred_clear,
    * pending_msaa_resolve body, and unused state.cs while clearing guards. */
   cmd->g17p_pristine = false;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->used_gfx = true;
   cmd->state.gfx.root_fragment_snapshot_cpu =
      (const struct hk_root_descriptor_table *)(uintptr_t)0x1234;
   cmd->state.gfx.fs_root_fragment_snapshot_cpu =
      (const struct hk_root_descriptor_table *)(uintptr_t)0x5678;
   memset(&cmd->state.gfx.root_fragment_snapshot, 0x55,
          sizeof(cmd->state.gfx.root_fragment_snapshot));
   cmd->state.gfx.vb_format_memo[0].vk_format = VK_FORMAT_R32G32B32A32_SFLOAT;
   cmd->state.gfx.vb_format_memo[0].interchange_align = 16;
   cmd->state.gfx.g17p_bind_tail.valid = true;
   cmd->state.gfx.g17p_bind_tail.fs_record_in_tail_valid = true;
   cmd->state.gfx.g17p_bind_tail_memo.valid = true;
   cmd->state.gfx.g17p_bind_tail_memo.viewport_valid = true;
   cmd->state.gfx.g17p_vdm_update_memo.valid = true;
   cmd->state.gfx.fast_link_vs.valid = true;
   cmd->state.gfx.fast_link_fs.valid = true;
   cmd->state.gfx.fast_link_fs.color_written = 0x3;
   cmd->state.gfx.fast_link_fs.app_color_written = 0x1;
   memset(&cmd->state.gfx.direct_draw_fast.dynbuf_ranges, 0x66,
          sizeof(cmd->state.gfx.direct_draw_fast.dynbuf_ranges));
   cmd->state.gfx.direct_draw_fast.dyn_generation = 0x12345678ull;
   cmd->state.gfx.direct_draw_fast.dynbuf_range_count = 3;
   cmd->state.gfx.direct_draw_fast.valid = true;
   cmd->state.gfx.direct_draw_fast.unsupported_linked_vs =
      (const struct hk_linked_shader *)(uintptr_t)0x9999;
   cmd->state.gfx._dynamic_vi.bindings[0].stride = 0x44;
   cmd->state.gfx._dynamic_sl.grid_size.width = 4;
   cmd->state.deferred_clear_count = 2;
   memset(&cmd->state.deferred_clear, 0x77, sizeof(cmd->state.deferred_clear));
   cmd->state.pending_msaa_resolve.cs = (struct hk_cs *)(uintptr_t)0x100;
   cmd->state.pending_msaa_resolve.src_mip_level = 7;
   cmd->state.cs.cdm_barrier_pending = true;
   cmd->state.cs.cdm_barrier_full_needed = true;
   cmd->state.cs.cdm_stream_has_images = true;
   cmd->state.cs.descriptors.generation = 42; /* untouched when !used_cs */
   cmd->used_cs = false;

   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(!cmd->used_gfx);
   assert(cmd->state.gfx.root_fragment_snapshot_cpu == NULL);
   assert(cmd->state.gfx.fs_root_fragment_snapshot_cpu == NULL);
   assert(cmd->state.gfx.root_fragment_snapshot.bytes[0] == 0x55);
   assert(cmd->state.gfx.vb_format_memo[0].vk_format ==
          VK_FORMAT_R32G32B32A32_SFLOAT);
   assert(cmd->state.gfx.vb_format_memo[0].interchange_align == 16);
   assert(!cmd->state.gfx.g17p_bind_tail.valid);
   assert(!cmd->state.gfx.g17p_bind_tail.fs_record_in_tail_valid);
   assert(!cmd->state.gfx.g17p_bind_tail_memo.valid);
   assert(!cmd->state.gfx.g17p_bind_tail_memo.viewport_valid);
   assert(!cmd->state.gfx.g17p_vdm_update_memo.valid);
   assert(!cmd->state.gfx.fast_link_vs.valid);
   assert(!cmd->state.gfx.fast_link_fs.valid);
   assert(cmd->state.gfx.fast_link_fs.color_written == 0);
   assert(cmd->state.gfx.fast_link_fs.app_color_written == 0);
   assert(!cmd->state.gfx.direct_draw_fast.valid);
   assert(cmd->state.gfx.direct_draw_fast.unsupported_linked_vs == NULL);
   assert(cmd->state.gfx.direct_draw_fast.dyn_generation == 0x12345678ull);
   assert(cmd->state.gfx.direct_draw_fast.dynbuf_range_count == 3);
   assert(((const uint8_t *)&cmd->state.gfx.direct_draw_fast.dynbuf_ranges)[0] ==
          0x66);
   /* Unused _dynamic_vi / _dynamic_sl storage is not redundantly zeroed. */
   assert(cmd->state.gfx._dynamic_vi.bindings[0].stride == 0x44);
   assert(cmd->state.gfx._dynamic_sl.grid_size.width == 4);
   assert(cmd->state.deferred_clear_count == 0);
   assert(((const uint8_t *)&cmd->state.deferred_clear[0])[0] == 0x77);
   assert(cmd->state.pending_msaa_resolve.cs == NULL);
   assert(cmd->state.pending_msaa_resolve.src_mip_level == 7);
   assert(!cmd->state.cs.cdm_barrier_pending);
   assert(!cmd->state.cs.cdm_barrier_full_needed);
   assert(!cmd->state.cs.cdm_stream_has_images);
   assert(cmd->state.cs.descriptors.generation == 42);

   /* When dynamic VI or sample locations were active, reset clears them. */
   cmd->g17p_pristine = false;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   BITSET_SET(vk_cmd->dynamic_graphics_state.set, MESA_VK_DYNAMIC_VI);
   BITSET_SET(vk_cmd->dynamic_graphics_state.set,
              MESA_VK_DYNAMIC_MS_SAMPLE_LOCATIONS);
   cmd->state.gfx._dynamic_vi.bindings_valid = 1;
   cmd->state.gfx._dynamic_vi.bindings[0].stride = 32;
   cmd->state.gfx._dynamic_sl.per_pixel = 4;
   cmd->state.gfx._dynamic_sl.grid_size.width = 2;
   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(cmd->state.gfx._dynamic_vi.bindings_valid == 0);
   assert(cmd->state.gfx._dynamic_vi.bindings[0].stride == 0);
   assert(cmd->state.gfx._dynamic_sl.per_pixel == 0);
   assert(cmd->state.gfx._dynamic_sl.grid_size.width == 0);

   /* vk_dynamic_graphics_state_copy() disjoint and overlapping paths. */
   struct vk_dynamic_graphics_state src;
   vk_dynamic_graphics_state_init(&src);
   struct vk_vertex_input_state src_vi = { 0 };
   struct vk_sample_locations_state src_sl = { 0 };
   src.vi = &src_vi;
   src.ms.sample_locations = &src_sl;
   BITSET_SET(src.set, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   src.ia.primitive_topology = MESA_PRIM_TRIANGLE_STRIP;
   BITSET_SET(src.set, MESA_VK_DYNAMIC_RS_CULL_MODE);
   src.rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   BITSET_SET(src.set, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
   src.vp.viewport_count = 1;
   BITSET_SET(src.set, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   src.vp.viewports[0] = (VkViewport){ .width = 1280.0f, .height = 720.0f, .maxDepth = 1.0f };
   src.vertex_input_robustness = 1;

   struct vk_dynamic_graphics_state *dst = &vk_cmd->dynamic_graphics_state;
   assert(dst->generation == 0);
   /* Empty src is a no-op. */
   struct vk_dynamic_graphics_state empty;
   vk_dynamic_graphics_state_init(&empty);
   vk_dynamic_graphics_state_copy(dst, &empty);
   assert(dst->generation == 0 && BITSET_IS_EMPTY(dst->set));

   /* Disjoint copy (first pipeline bind after reset). */
   vk_dynamic_graphics_state_copy(dst, &src);
   assert(dst->generation == 1);
   assert(dst->ia.primitive_topology == MESA_PRIM_TRIANGLE_STRIP);
   assert(dst->rs.cull_mode == VK_CULL_MODE_BACK_BIT);
   assert(dst->vp.viewport_count == 1 && dst->vp.viewports[0].width == 1280.0f);
   assert(dst->vertex_input_robustness == 1);
   assert(BITSET_TEST(dst->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY));
   assert(BITSET_TEST(dst->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS));

   /* Overlapping identical copy must not bump generation or dirty bits. */
   vk_dynamic_graphics_state_clear_dirty(dst);
   BITSET_ZERO(dst->changed_since_pipeline_bind);
   vk_dynamic_graphics_state_copy(dst, &src);
   assert(dst->generation == 1);
   assert(BITSET_IS_EMPTY(dst->dirty));
   assert(BITSET_IS_EMPTY(dst->changed_since_pipeline_bind));

   /* Overlapping delta copy marks only changed fields dirty and bumps generation once. */
   src.rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   src.vp.viewports[0].width = 1920.0f;
   vk_dynamic_graphics_state_copy(dst, &src);
   assert(dst->generation == 2);
   assert(dst->rs.cull_mode == VK_CULL_MODE_FRONT_BIT);
   assert(dst->vp.viewports[0].width == 1920.0f);
   assert(!BITSET_TEST(dst->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY));
   assert(BITSET_TEST(dst->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE));
   assert(BITSET_TEST(dst->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS));
   assert(BITSET_TEST(dst->changed_since_pipeline_bind, MESA_VK_DYNAMIC_RS_CULL_MODE));
   assert(BITSET_TEST(dst->changed_since_pipeline_bind, MESA_VK_DYNAMIC_VP_VIEWPORTS));
   /* Clean up dynamic state back to defaults before subsequent subtests. */
   vk_dynamic_graphics_state_clear(dst);
   assert(dst->generation == 0 && BITSET_IS_EMPTY(dst->set));

   /* When used_cs is true, reset clears state.cs and clears used_cs, while
    * leaving state.gfx completely untouched when !used_gfx. */
   cmd->g17p_pristine = false;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->used_cs = true;
   cmd->used_gfx = false;
   cmd->state.gfx.descriptors.generation = 99; /* untouched when !used_gfx */
   cmd->state.gfx.dirty = HK_DIRTY_VB;         /* untouched when !used_gfx */
   cmd->state.cs.shader = (struct hk_api_shader *)(uintptr_t)0x200;
   cmd->state.cs.descriptors.root.cs.group_count_addr = 0xdeadbeefull;
   cmd->state.cs.descriptors.dynamic_buffer_end = 2;
   cmd->state.cs.descriptors.root.dynamic_buffers[0].base_addr = 0x1000;
   cmd->state.cs.descriptors.root.dynamic_buffers[1].base_addr = 0x2000;
   cmd->state.cs.descriptors.root.dynamic_buffers[2].base_addr = 0x3000; /* sentinel beyond end */
   cmd->state.cs.descriptors.root.push[0] = 0xab; /* sentinel when push_written_dwords == 0 */
   cmd->state.cs.descriptors.push_written_dwords = 0;
   /* Sentinel in unused root.draw union tail past root.cs. */
   const size_t cs_end_off =
      offsetof(struct hk_root_descriptor_table, cs) +
      sizeof(cmd->state.cs.descriptors.root.cs);
   const size_t push_off = offsetof(struct hk_root_descriptor_table, push);
   assert(cs_end_off < push_off);
   ((uint8_t *)&cmd->state.cs.descriptors.root)[cs_end_off] = 0xcd;
   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(!cmd->used_cs);
   assert(!cmd->used_gfx);
   assert(cmd->state.cs.shader == NULL);
   assert(cmd->state.cs.descriptors.generation == 0);
   assert(cmd->state.cs.descriptors.root.cs.group_count_addr == 0);
   assert(cmd->state.cs.descriptors.dynamic_buffer_end == 0);
   assert(cmd->state.cs.descriptors.root.dynamic_buffers[0].base_addr == 0);
   assert(cmd->state.cs.descriptors.root.dynamic_buffers[1].base_addr == 0);
   assert(cmd->state.cs.descriptors.root.dynamic_buffers[2].base_addr == 0x3000);
   assert(cmd->state.cs.descriptors.root.push[0] == 0xab);
   assert(((uint8_t *)&cmd->state.cs.descriptors.root)[cs_end_off] == 0xcd);
   assert(cmd->state.gfx.descriptors.generation == 99);
   assert(cmd->state.gfx.dirty == HK_DIRTY_VB);
   /* Clean up sentinels before subsequent subtests. */
   memset(&cmd->state.cs.descriptors, 0, sizeof(cmd->state.cs.descriptors));
   memset(&cmd->state.gfx.descriptors, 0, sizeof(cmd->state.gfx.descriptors));
   cmd->state.gfx.dirty = 0;

   /* hk_cmd_mark_gfx_used() marks graphics state dirty on first touch only. */
   cmd->used_gfx = false;
   vk_dynamic_graphics_state_clear_dirty(dst);
   hk_cmd_mark_gfx_used(cmd);
   assert(cmd->used_gfx);
   assert(cmd->state.gfx.dirty == ~0u);
   assert(cmd->state.gfx.shaders_dirty == ~0u);
   assert(cmd->state.gfx.linked_dirty == ~0u);
   assert(hk_root_dirty(&cmd->state.gfx.descriptors));
   assert(!BITSET_IS_EMPTY(dst->dirty));
   /* Repeat call is a no-op and preserves cleared dirty masks. */
   cmd->state.gfx.dirty = 0;
   vk_dynamic_graphics_state_clear_dirty(dst);
   hk_cmd_mark_gfx_used(cmd);
   assert(cmd->state.gfx.dirty == 0);
   assert(BITSET_IS_EMPTY(dst->dirty));

   /* hk_descriptor_state_reset() byte-identical equivalence to full memset
    * across compute-only and graphics, with/without push and dynamic buffers. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      const bool compute_only = mode == 0;
      for (unsigned has_push = 0; has_push < 2; ++has_push) {
         for (unsigned dyn_end = 0; dyn_end <= 3; dyn_end += 3) {
            struct hk_descriptor_state d = { 0 };
            struct hk_descriptor_state zero = { 0 };
            d.root_change.dirty_mask = 0xff;
            d.generation = 7;
            d.non_push_generation = 5;
            d.non_dynbuf_generation = 3;
            d.root.root_desc_addr = 0x10000;
            d.root.sets[0] = 0x20000;
            if (compute_only) {
               d.root.cs.constant_data_addr = 0x30000;
               d.root.cs.trace_rays_addr = 0x40000;
            } else {
               d.root.draw.view_index = 2;
               d.root.draw.attrib_base[AGX_MAX_VBUFS - 1] = 0x50000;
            }
            if (has_push) {
               memset(d.root.push, 0x7e, sizeof(d.root.push));
               d.push_written_dwords = 1;
            }
            for (unsigned i = 0; i < dyn_end; ++i) {
               d.root.dynamic_buffers[i].base_addr = 0x60000 + i * 0x100;
               d.root.dynamic_buffers[i].size = 256;
            }
            d.dynamic_buffer_end = dyn_end;
            d.root.set_dynamic_buffer_start[0] = dyn_end;
            d.root.printf_buffer_address = 0x70000;
            d.uploaded_root_generation = 7;
            d.sets_dirty = 1;
            hk_descriptor_state_reset(&d, compute_only);
            assert(memcmp(&d, &zero, sizeof(d)) == 0);
         }
      }
   }
   /* Reset back to pristine before test 5. */
   cmd->g17p_pristine = false;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(!cmd->used_gfx);

   /* 5. hk_cs_create_at() on recycled poisoned hk_cs zeroes only [0..tib) for
    * CDM and [0..m5_ppp_emitted) for VDM, preserving warm dynarrays. */
   uint8_t root_buf[4096];
   struct agx_ptr root = { .cpu = root_buf, .gpu = 0x80000000ull };
   struct hk_cs *cs = hk_cs_create_at(cmd, false, root);
   assert(cs != NULL);
   uint32_t dummy = 1;
   util_dynarray_append(&cs->render_resources, dummy);
   util_dynarray_append(&cs->compute_resources, dummy);
   void *rr_data = cs->render_resources.data;
   void *cr_data = cs->compute_resources.data;
   hk_cs_recycle(&pool, cs);
   assert(pool.num_free_cs == 1);

   /* Poison sections 1..3 of the pooled hk_cs (leave node + section 4 intact). */
   memset((uint8_t *)cs + sizeof(cs->node), 0xdd,
          offsetof(struct hk_cs, compute_resources) - sizeof(cs->node));

   /* Compute reuse: zeroes section 1, preserves sections 2, 3, and 4. */
   struct hk_cs *cdm = hk_cs_create_at(cmd, true, root);
   assert(cdm == cs);
   assert(cdm->type == HK_CS_CDM);
   assert(!cdm->m5_ppp_emitted_valid);
   assert(!cdm->render_pack_has_full_programs);
   assert(cdm->oq_pending_count == 0);
   assert(cdm->m5_render_resources_last_size == 0);
   assert(cdm->compute_attachments.count == 0 &&
          !cdm->compute_attachments.complete);
   assert(cdm->fragment_attachments.count == 0 &&
          !cdm->fragment_attachments.complete);
   assert(((const uint8_t *)&cdm->tib)[0] == 0xdd);
   assert(((const uint8_t *)&cdm->m5_ppp_emitted)[0] == 0xdd);
   assert(cdm->render_resources.data == rr_data &&
          cdm->render_resources.size == 0);
   assert(cdm->compute_resources.data == cr_data &&
          cdm->compute_resources.size == 0);

   /* Recycle, poison again, and reuse for graphics: zeroes sections 1 + 2,
    * preserves sections 3 and 4. */
   hk_cs_recycle(&pool, cdm);
   memset((uint8_t *)cs + sizeof(cs->node), 0xee,
          offsetof(struct hk_cs, compute_resources) - sizeof(cs->node));
   struct hk_cs *vdm = hk_cs_create_at(cmd, false, root);
   assert(vdm == cs);
   assert(vdm->type == HK_CS_VDM);
   assert(!vdm->m5_ppp_emitted_valid);
   assert(vdm->area_x1 == 0 && !vdm->restart_index_set);
   assert(!vdm->g17p_bind_tail.valid);
   assert(((const uint8_t *)&vdm->tib)[0] == 0);
   assert(((const uint8_t *)&vdm->m5_ppp_emitted)[0] == 0xee);
   assert(vdm->compute_attachments.count == 0 &&
          !vdm->compute_attachments.complete);
   assert(vdm->fragment_attachments.count == 0 &&
          !vdm->fragment_attachments.complete);
   assert(vdm->render_resources.data == rr_data &&
          vdm->render_resources.size == 0);

   /* A recycled payload can match the first draw byte for byte. */
   memset(vdm->m5_render_resources_last, 0, sizeof(vdm->m5_render_resources_last));
   assert(vdm->m5_render_resources_last_size == 0);
   assert(!hk_m5_repeated_draw_resources(vdm, false, 0, 0, 0));
   assert(hk_m5_repeated_draw_resources(vdm, false, 0, 0, 0));
   assert(!hk_m5_repeated_draw_resources(vdm, true, 0, 0, 0));
   assert(!hk_m5_repeated_draw_resources(vdm, true, 16, 0, 0));
   assert(!hk_m5_repeated_draw_resources(vdm, true, 16, 32, 0));
   assert(!hk_m5_repeated_draw_resources(vdm, true, 16, 32, 64));
   vdm->tile_resources.imageblock_bytes++;
   assert(!hk_m5_repeated_draw_resources(vdm, true, 16, 32, 64));
   vdm->tile_resources.threadgroup_bytes++;
   assert(!hk_m5_repeated_draw_resources(vdm, true, 16, 32, 64));
   vdm->tile_resources.multisample_bytes++;
   assert(!hk_m5_repeated_draw_resources(vdm, true, 16, 32, 64));
   assert(hk_m5_repeated_draw_resources(vdm, true, 16, 32, 64));

   /* Exercise both directions of a draw/mesh switch with identical prefixes. */
   struct drm_asahi_render_program_v2 mesh[3] = {0};
   memcpy(mesh, vdm->m5_render_resources_last, vdm->m5_render_resources_last_size);
   assert(!hk_m5_update_render_resource_key(vdm, mesh, sizeof(mesh)));
   assert(hk_m5_update_render_resource_key(vdm, mesh, sizeof(mesh)));
   mesh[2].threads++;
   assert(!hk_m5_update_render_resource_key(vdm, mesh, sizeof(mesh)));
   assert(!hk_m5_repeated_draw_resources(vdm, true, 16, 32, 64));
   assert(hk_m5_repeated_draw_resources(vdm, true, 16, 32, 64));
   hk_cs_destroy(vdm);

   hk_cmd_buffer_ops.destroy(vk_cmd);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static unsigned secondary_replay_calls;
static bool secondary_replay_cond_active[4];
static uint64_t secondary_replay_cond_addr[4];
static float secondary_replay_line_width[4];
static struct hk_api_shader *secondary_replay_mock_vs;

static VKAPI_ATTR void VKAPI_CALL
mock_replay_cmd_set_line_width(VkCommandBuffer commandBuffer, float lineWidth)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   assert(secondary_replay_calls < ARRAY_SIZE(secondary_replay_cond_active));
   secondary_replay_cond_active[secondary_replay_calls] =
      cmd->state.conditional.active;
   secondary_replay_cond_addr[secondary_replay_calls] =
      cmd->state.conditional.address;
   secondary_replay_line_width[secondary_replay_calls] = lineWidth;
   if (secondary_replay_mock_vs) {
      /* Simulate a secondary command buffer leaving a deferred FS2CS draw
       * armed on the primary with bound graphics shaders; hk_CmdExecuteCommands
       * must flush it before restoring conditional state and invalidating
       * graphics state. */
      cmd->used_gfx = true;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = secondary_replay_mock_vs;
      cmd->state.fs2cs.pending = true;
   }
   secondary_replay_calls++;
}

static void
test_secondary_cmd_buffer_lifecycle(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
   dev.cmd_dispatch.CmdSetLineWidth = mock_replay_cmd_set_line_width;
   dev.vk.command_dispatch_table = &dev.cmd_dispatch;
   dev.vk.dispatch_table.CmdSetLineWidth = mock_replay_cmd_set_line_width;

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_primary = NULL;
   struct vk_command_buffer *vk_sec_inh = NULL;
   struct vk_command_buffer *vk_sec_noinh = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_primary) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_sec_inh) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_sec_noinh) == VK_SUCCESS);

   struct hk_cmd_buffer *primary =
      container_of(vk_primary, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *sec_inh =
      container_of(vk_sec_inh, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *sec_noinh =
      container_of(vk_sec_noinh, struct hk_cmd_buffer, vk);

   /* Secondary with RENDER_PASS_CONTINUE_BIT + dynamic rendering inheritance +
    * conditional rendering inheritance must NOT materialize gfx/BO/stream state. */
   VkFormat color_fmt = VK_FORMAT_B8G8R8A8_UNORM;
   VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT,
      .conditionalRenderingEnable = VK_TRUE,
   };
   VkCommandBufferInheritanceRenderingInfo render_inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .pNext = &cond_inh,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
      .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkCommandBufferInheritanceInfo inh_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &render_inh,
   };
   VkCommandBufferBeginInfo begin_inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
               VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      .pInheritanceInfo = &inh_info,
   };

   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(sec_inh),
                                &begin_inh) == VK_SUCCESS);
   assert(!sec_inh->g17p_pristine);
   assert(sec_inh->usage_flags == begin_inh.flags);
   assert(sec_inh->state.conditional.inherited);
   assert(!sec_inh->used_gfx && !sec_inh->used_cs && !sec_inh->used_rt);
   assert(list_is_empty(&sec_inh->control_streams));
   assert(list_is_empty(&sec_inh->uploader.main.bos));
   assert(list_is_empty(&sec_inh->uploader.usc.bos));
   assert(list_is_empty(&sec_inh->uploader.root.bos));
   assert(list_is_empty(&sec_inh->vdm_allocations));
   assert(sec_inh->current_cs.gfx == NULL);

   vk_cmd_enqueue_CmdSetLineWidth(hk_cmd_buffer_to_handle(sec_inh), 2.5f);
   assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(sec_inh)) == VK_SUCCESS);
   assert(sec_inh->vk.state == MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE);
   assert(!sec_inh->used_gfx && !sec_inh->used_cs && !sec_inh->used_rt);
   assert(list_is_empty(&sec_inh->control_streams));
   assert(list_is_empty(&sec_inh->uploader.main.bos));
   assert(sec_inh->state.conditional.inherited);

   /* Second secondary without conditional inheritance. */
   VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_noinh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT,
      .conditionalRenderingEnable = VK_FALSE,
   };
   VkCommandBufferInheritanceRenderingInfo render_noinh = render_inh;
   render_noinh.pNext = &cond_noinh;
   VkCommandBufferInheritanceInfo noinh_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &render_noinh,
   };
   VkCommandBufferBeginInfo begin_noinh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &noinh_info,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(sec_noinh),
                                &begin_noinh) == VK_SUCCESS);
   assert(!sec_noinh->state.conditional.inherited);
   assert(!sec_noinh->used_gfx);
   vk_cmd_enqueue_CmdSetLineWidth(hk_cmd_buffer_to_handle(sec_noinh), 4.0f);
   assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(sec_noinh)) == VK_SUCCESS);

   /* Execute both into primary with active conditional rendering. */
   VkCommandBufferBeginInfo primary_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(primary),
                                &primary_begin) == VK_SUCCESS);
   primary->state.conditional.active = true;
   primary->state.conditional.address = 0xdeadbeef00ULL;
   primary->state.conditional.inverted = false;

   secondary_replay_calls = 0;
   struct hk_api_shader mock_vs;
   memset(&mock_vs, 0, sizeof(mock_vs));
   secondary_replay_mock_vs = &mock_vs;
   wrap_fs2cs_flush_intercept = true;
   wrap_fs2cs_flush_calls = 0;
   VkCommandBuffer secs[2] = {
      hk_cmd_buffer_to_handle(sec_inh),
      hk_cmd_buffer_to_handle(sec_noinh),
   };
   hk_CmdExecuteCommands(hk_cmd_buffer_to_handle(primary), 2, secs);
   assert(secondary_replay_calls == 2);
   assert(secondary_replay_cond_active[0]);
   assert(secondary_replay_cond_addr[0] == 0xdeadbeef00ULL);
   assert(secondary_replay_line_width[0] == 2.5f);
   assert(!secondary_replay_cond_active[1]);
   assert(secondary_replay_line_width[1] == 4.0f);
   assert(primary->state.conditional.active);
   assert(primary->state.conditional.address == 0xdeadbeef00ULL);
   /* Each secondary's deferred FS2CS draw must be flushed while its VS and
    * conditional-rendering state are still active, before graphics state is
    * invalidated at the end of hk_CmdExecuteCommands(). */
   assert(wrap_fs2cs_flush_calls == 2);
   assert(wrap_fs2cs_flush_saw_vs[0] && wrap_fs2cs_flush_saw_cond_active[0]);
   assert(wrap_fs2cs_flush_saw_vs[1] && !wrap_fs2cs_flush_saw_cond_active[1]);
   assert(!primary->state.fs2cs.pending);
   assert(primary->state.gfx.shaders[MESA_SHADER_VERTEX] == NULL);
   wrap_fs2cs_flush_intercept = false;
   secondary_replay_mock_vs = NULL;

   /* Reset secondary via ops.reset and verify pristine + cleared state. */
   hk_cmd_buffer_ops.reset(&sec_inh->vk, 0);
   assert(sec_inh->g17p_pristine);
   assert(sec_inh->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(sec_inh->usage_flags == 0);
   assert(!sec_inh->state.conditional.inherited);
   assert(!sec_inh->used_gfx && !sec_inh->used_cs && !sec_inh->used_rt);
   assert(list_is_empty(&sec_inh->control_streams));
   assert(list_is_empty(&sec_inh->uploader.main.bos));

   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&pool), 0) == VK_SUCCESS);
   assert(sec_noinh->g17p_pristine);
   assert(sec_noinh->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(sec_noinh->usage_flags == 0);

   hk_cmd_buffer_ops.destroy(vk_sec_noinh);
   hk_cmd_buffer_ops.destroy(vk_sec_inh);
   hk_cmd_buffer_ops.destroy(vk_primary);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

/* A deferred FS2CS draw stays deferred after vkCmdExecuteCommands(), with the
 * state it needs, only if the pass gets all its commands from secondaries. */
static void
test_fs2cs_secondary_contents(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
   dev.cmd_dispatch.CmdSetLineWidth = mock_replay_cmd_set_line_width;
   dev.vk.command_dispatch_table = &dev.cmd_dispatch;
   dev.vk.dispatch_table.CmdSetLineWidth = mock_replay_cmd_set_line_width;

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_primary = NULL, *vk_sec = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_primary) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_sec) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd =
      container_of(vk_primary, struct hk_cmd_buffer, vk);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   VkCommandBuffer sec =
      hk_cmd_buffer_to_handle(container_of(vk_sec, struct hk_cmd_buffer, vk));

   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
   };
   const VkCommandBufferBeginInfo sec_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &inheritance,
   };
   assert(hk_BeginCommandBuffer(sec, &sec_begin) == VK_SUCCESS);
   /* Leaves a deferred draw and its vertex shader. */
   vk_cmd_enqueue_CmdSetLineWidth(sec, 1.0f);
   assert(hk_EndCommandBuffer(sec) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(cb, &begin) == VK_SUCCESS);

   struct hk_api_shader mock_vs;
   memset(&mock_vs, 0, sizeof(mock_vs));
   secondary_replay_mock_vs = &mock_vs;
   wrap_fs2cs_flush_intercept = true;

   const VkRenderingFlags secondary =
      VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
   const struct {
      const char *name;
      bool in_pass;
      VkRenderingFlags flags;
      bool predicate, nested, stays;
   } cases[] = {
      {"secondaries only", true, secondary, false, false, true},
      {"secondaries and inline", true,
       secondary | VK_RENDERING_CONTENTS_INLINE_BIT_KHR, false, false, false},
      {"inline", true, 0, false, false, false},
      {"no pass", false, secondary, false, false, false},
      {"predicate of the primary", true, secondary, true, false, false},
      {"nestedCommandBuffer", true, secondary, false, true, false},
   };
   unsigned failures = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      secondary_replay_calls = 0;
      wrap_fs2cs_flush_calls = 0;
      cmd->sync.in_pass = cases[i].in_pass;
      cmd->state.gfx.render.flags = cases[i].flags;
      cmd->state.conditional.active = cases[i].predicate;
      dev.vk.enabled_features.nestedCommandBuffer = cases[i].nested;
      hk_CmdExecuteCommands(cb, 1, &sec);

      const bool bound = cmd->state.gfx.shaders[MESA_SHADER_VERTEX] != NULL;
      bool ok = cmd->state.fs2cs.pending == cases[i].stays &&
                bound == cases[i].stays &&
                wrap_fs2cs_flush_calls == !cases[i].stays &&
                (cases[i].stays || wrap_fs2cs_flush_saw_vs[0]);

      /* The next one records the draw before it replays anything. */
      if (ok && cases[i].stays) {
         hk_CmdExecuteCommands(cb, 1, &sec);
         ok = wrap_fs2cs_flush_calls == 1 && wrap_fs2cs_flush_saw_vs[0] &&
              secondary_replay_calls == 2 && cmd->state.fs2cs.pending;
      }
      if (!ok) {
         fprintf(stderr, "FAIL test_fs2cs_secondary_contents: %s\n",
                 cases[i].name);
         failures++;
      }
      cmd->state.fs2cs.pending = false;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = NULL;
   }
   if (failures != 0)
      abort();

   wrap_fs2cs_flush_intercept = false;
   secondary_replay_mock_vs = NULL;
   cmd->sync.in_pass = false;
   cmd->state.conditional.active = false;
   hk_cmd_buffer_ops.destroy(vk_sec);
   hk_cmd_buffer_ops.destroy(vk_primary);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_secondary_exec_preserves_clear_and_cdm_state(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
   secondary_replay_calls = 0;
   secondary_replay_mock_vs = NULL;
   dev.cmd_dispatch.CmdSetLineWidth = mock_replay_cmd_set_line_width;
   dev.vk.command_dispatch_table = &dev.cmd_dispatch;
   dev.vk.dispatch_table.CmdSetLineWidth = mock_replay_cmd_set_line_width;

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_primary = NULL;
   struct vk_command_buffer *vk_sec = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_primary) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_sec) == VK_SUCCESS);

   struct hk_cmd_buffer *cmd =
      container_of(vk_primary, struct hk_cmd_buffer, vk);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   VkCommandBuffer sec =
      hk_cmd_buffer_to_handle(container_of(vk_sec, struct hk_cmd_buffer, vk));

   const VkCommandBufferBeginInfo sec_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(sec, &sec_begin) == VK_SUCCESS);
   vk_cmd_enqueue_CmdSetLineWidth(sec, 1.0f);
   assert(hk_EndCommandBuffer(sec) == VK_SUCCESS);

   const VkCommandBufferBeginInfo pri_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(cb, &pri_begin) == VK_SUCCESS);

   struct hk_cs open_cdm = {.type = HK_CS_CDM};
   cmd->sync.in_pass = true;
   cmd->used_cs = true;
   cmd->current_cs.cs = &open_cdm;
   cmd->state.cs.cdm_barrier_pending = true;
   cmd->state.cs.cdm_barrier_full_needed = false;
   cmd->state.cs.cdm_barrier_war_only = true;
   cmd->state.cs.cdm_stream_has_images = false;
   hk_g17p_cs_cache_mru(cmd)->valid = true;
   cmd->g17p_cs_fast.valid = true;

   cmd->zclear.enabled = true;
   cmd->zclear.wrote_unknown = false;
   cmd->zclear.layer_count = 1;
   cmd->zclear.layers[0].data = (struct hk_zclear_range){0x1000, 0x2000};
   cmd->cclear.layer_count = 1;
   cmd->cclear.layers[0].lo = 0x3000;
   cmd->cclear.layers[0].hi = 0x4000;

   struct hk_cs kept_vdm = {.type = HK_CS_VDM};
   cmd->state.deferred_clear_count = 1;
   cmd->state.deferred_clear[0] = (struct hk_deferred_clear){
      .vdm_cs = &kept_vdm,
      .from_gfx = true,
      .zclear_tainted = false,
   };

   /* Positive: replaying a non-writing secondary CB inside a render pass
    * preserves zclear, cclear, carried deferred clears, and open CDM stream
    * barrier/image-write tracking while still dropping compute CPU caches. */
   hk_CmdExecuteCommands(cb, 1, &sec);
   assert(!cmd->zclear.wrote_unknown);
   assert(cmd->zclear.layer_count == 1);
   assert(cmd->cclear.layer_count == 1);
   assert(cmd->state.deferred_clear_count == 1);
   assert(!cmd->state.deferred_clear[0].zclear_tainted);
   assert(!cmd->state.cs.cdm_barrier_full_needed);
   assert(cmd->state.cs.cdm_barrier_war_only);
   assert(!cmd->state.cs.cdm_stream_has_images);
   assert(!hk_g17p_cs_cache_mru(cmd)->valid);
   assert(!cmd->g17p_cs_fast.valid);

   /* Negative fail-closed: an invalid secondary CB that drops an active
    * primary conditional scope still invalidates zclear/cclear tracking. */
   cmd->state.deferred_clear_count = 0;
   cmd->state.conditional.active = true;
   hk_CmdExecuteCommands(cb, 1, &sec);
   assert(secondary_replay_calls == 2);
   assert(cmd->zclear.wrote_unknown);
   assert(cmd->zclear.layer_count == 0);
   assert(cmd->cclear.layer_count == 0);

   cmd->sync.in_pass = false;
   cmd->state.conditional.active = false;
   cmd->current_cs.cs = NULL;
   cmd->state.deferred_clear_count = 0;
   hk_cmd_buffer_ops.destroy(vk_sec);
   hk_cmd_buffer_ops.destroy(vk_primary);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_dirty_cmds_pool_reset_and_destroy(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_pristine[8];
   for (unsigned i = 0; i < ARRAY_SIZE(vk_pristine); ++i) {
      assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                      &vk_pristine[i]) == VK_SUCCESS);
      struct hk_cmd_buffer *p =
         container_of(vk_pristine[i], struct hk_cmd_buffer, vk);
      p->render_pack.head_epoch = 0x7000 + i;
      assert(!list_is_linked(&p->dirty_link));
   }

   struct vk_command_buffer *vk_dirty_keep = NULL;
   struct vk_command_buffer *vk_dirty_destroy = NULL;
   struct vk_command_buffer *vk_sec = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_dirty_keep) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_dirty_destroy) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_sec) == VK_SUCCESS);

   struct hk_cmd_buffer *dirty_keep =
      container_of(vk_dirty_keep, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *dirty_destroy =
      container_of(vk_dirty_destroy, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *sec = container_of(vk_sec, struct hk_cmd_buffer, vk);

   linear_ctx *orig_sec_ctx = sec->vk.cmd_queue.ctx;
   assert(orig_sec_ctx != NULL);

   VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(dirty_keep),
                                &begin_info) == VK_SUCCESS);
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(dirty_destroy),
                                &begin_info) == VK_SUCCESS);
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(sec),
                                &begin_info) == VK_SUCCESS);
   assert(list_length(&pool.dirty_cmds) == 3);

   /* Populate launch and combined sampler valid bitmasks on dirty_keep. */
   dirty_keep->used_gfx = true;
   dirty_keep->g17p_gfx_caches_used = true;
   hk_ioto_launch_slot_set_valid(&dirty_keep->state.gfx, 0, 3, true);
   hk_ioto_launch_slot_set_valid(&dirty_keep->state.gfx, 1, 29, true);
   hk_g17p_combined_sampler_set_valid(&dirty_keep->state.gfx, 17, true);
   assert(hk_ioto_launch_slot_valid(&dirty_keep->state.gfx, 0, 3));
   assert(hk_ioto_launch_slot_valid(&dirty_keep->state.gfx, 1, 29));
   assert(hk_g17p_combined_sampler_valid(&dirty_keep->state.gfx, 17));

   /* Enqueue enough commands to overflow secondary's 64 KiB linear buffer. */
   for (unsigned i = 0; i < 2000; ++i)
      vk_cmd_enqueue_CmdSetLineWidth(hk_cmd_buffer_to_handle(sec), (float)i);

   /* Destroying a dirty CB unlinks it from pool.dirty_cmds cleanly. */
   hk_cmd_buffer_ops.destroy(vk_dirty_destroy);
   assert(list_length(&pool.dirty_cmds) == 2);

   /* hk_ResetCommandPool(..., 0) resets only dirty CBs, preserves pristine
    * sentinels, clears bitmasks, and reuses secondary linear_ctx in place. */
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&pool), 0) == VK_SUCCESS);
   assert(list_is_empty(&pool.dirty_cmds));
   assert(!list_is_linked(&dirty_keep->dirty_link));
   assert(!list_is_linked(&sec->dirty_link));
   assert(dirty_keep->g17p_pristine);
   assert(dirty_keep->state.gfx.g17p_launch_valid_mask[0] == 0);
   assert(dirty_keep->state.gfx.g17p_launch_valid_mask[1] == 0);
   assert(dirty_keep->state.gfx.g17p_combined_sampler_valid_mask == 0);
   assert(sec->g17p_pristine);
   assert(sec->vk.cmd_queue.ctx == orig_sec_ctx);
   assert(list_is_empty(&sec->vk.cmd_queue.cmds));
   for (unsigned i = 0; i < ARRAY_SIZE(vk_pristine); ++i) {
      struct hk_cmd_buffer *p =
         container_of(vk_pristine[i], struct hk_cmd_buffer, vk);
      assert(p->render_pack.head_epoch == 0x7000 + i);
   }

   /* RELEASE_RESOURCES_BIT still resets pristine CBs as well. */
   assert(hk_ResetCommandPool(
             hk_device_to_handle(&dev), hk_cmd_pool_to_handle(&pool),
             VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
   assert(list_is_empty(&pool.dirty_cmds));
   for (unsigned i = 0; i < ARRAY_SIZE(vk_pristine); ++i) {
      struct hk_cmd_buffer *p =
         container_of(vk_pristine[i], struct hk_cmd_buffer, vk);
      assert(p->render_pack.head_epoch == 0);
      assert(p->g17p_pristine);
   }

   hk_cmd_buffer_ops.destroy(vk_sec);
   hk_cmd_buffer_ops.destroy(vk_dirty_keep);
   for (unsigned i = 0; i < ARRAY_SIZE(vk_pristine); ++i)
      hk_cmd_buffer_ops.destroy(vk_pristine[i]);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_fs2cs_entry_point_flushes(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   unsigned failures = 0;
#define CHECK_FS2CS(cond, msg)                                                 \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL test_fs2cs_entry_point_flushes: %s (line %d)\n",\
                 msg, __LINE__);                                               \
         failures++;                                                           \
      }                                                                        \
   } while (0)

   struct vk_command_buffer *vk_cb = NULL;
   VkResult create_res =
      hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                               &vk_cb);
   CHECK_FS2CS(create_res == VK_SUCCESS && vk_cb != NULL,
               "create command buffer");
   struct hk_cmd_buffer *cmd = container_of(vk_cb, struct hk_cmd_buffer, vk);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);

   VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   VkResult begin_res = hk_BeginCommandBuffer(cb, &begin_info);
   CHECK_FS2CS(begin_res == VK_SUCCESS, "begin command buffer");

   uint8_t cdm_buf[256] = {0};
   uint8_t scratch_buf[256] = {0};
   struct hk_cs open_cs = {0};
   open_cs.type = HK_CS_CDM;
   open_cs.stats.cmds = 1;
   open_cs.current = cdm_buf;
   open_cs.strong_flush_end = cdm_buf;
   open_cs.end = cdm_buf + sizeof(cdm_buf);
   open_cs.sync.seq = 1;

   struct hk_cs vdm_cs = {0};
   vdm_cs.type = HK_CS_VDM;
   vdm_cs.sync.seq = 3;
   vdm_cs.sync.dep[HK_SYNC_CDM].cut = &open_cs;

   /* Dummy bound FS lets hk_flush_gfx_state() reach its clean NULL-VS drop
    * without touching dev->null_fs when real drawCount >= 1 calls run. */
   struct hk_api_shader dummy_fs = {0};
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = &dummy_fs;
   cmd->state.gfx.index.size = AGX_INDEX_SIZE_U16;
   cmd->sync.in_pass = true;
   cmd->current_cs.gfx = &vdm_cs;
   cmd->uploader.main.map = scratch_buf;
   cmd->uploader.main.base = 0x100000ull;
   cmd->uploader.main.capacity = sizeof(scratch_buf);
   cmd->uploader.main.offset = 0;

   struct hk_buffer dummy_ind_buf = {0};
   vk_object_base_init(&dev.vk, &dummy_ind_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   dummy_ind_buf.vk.size = 256;
   dummy_ind_buf.vk.device_address = 0x300000ull;

   wrap_fs2cs_flush_intercept = true;

#define RESET_FS2CS_STATE(pending_val)                                         \
   do {                                                                        \
      wrap_fs2cs_flush_calls = 0;                                              \
      wrap_fs2cs_state_change_calls = 0;                                       \
      cmd->vk.record_result = VK_SUCCESS;                                      \
      cmd->state.fs2cs.pending = (pending_val);                                \
      open_cs.current = cdm_buf;                                               \
      open_cs.strong_flush_end = cdm_buf;                                      \
      cmd->current_cs.cs = &open_cs;                                           \
      cmd->uploader.main.offset = 0;                                           \
   } while (0)

   /* 1. Proven no-op multi-draw and zero-grid/zero-count mesh calls MUST NOT
    *    flush pending FS2CS work or close an open deferred CDM stream. */
   const VkMultiDrawInfoEXT zero_vtx[2] = {
      {.firstVertex = 0, .vertexCount = 0},
      {.firstVertex = 0, .vertexCount = 0},
   };
   const VkMultiDrawIndexedInfoEXT zero_idx[2] = {
      {.firstIndex = 0, .indexCount = 0, .vertexOffset = 0},
      {.firstIndex = 0, .indexCount = 0, .vertexOffset = 0},
   };
   const VkMultiDrawInfoEXT real_vtx[2] = {
      {.firstVertex = 0, .vertexCount = 3},
      {.firstVertex = 3, .vertexCount = 3},
   };
   const VkMultiDrawIndexedInfoEXT real_idx[2] = {
      {.firstIndex = 0, .indexCount = 3, .vertexOffset = 0},
      {.firstIndex = 3, .indexCount = 3, .vertexOffset = 0},
   };

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMultiEXT(cb, 0, NULL, 1, 0, 0);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == &open_cs,
               "hk_CmdDrawMultiEXT(drawCount=0) preserves pending FS2CS and open CDM");

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMultiEXT(cb, 2, real_vtx, 0, 0, sizeof(real_vtx[0]));
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == &open_cs,
               "hk_CmdDrawMultiEXT(instanceCount=0) preserves pending FS2CS and open CDM");

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMultiEXT(cb, 2, zero_vtx, 1, 0, sizeof(zero_vtx[0]));
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == &open_cs,
               "hk_CmdDrawMultiEXT(all vertexCount=0) preserves pending FS2CS and open CDM");

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMultiIndexedEXT(cb, 0, NULL, 1, 0, 0, NULL);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == &open_cs,
               "hk_CmdDrawMultiIndexedEXT(drawCount=0) preserves pending FS2CS and open CDM");

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMultiIndexedEXT(cb, 2, real_idx, 0, 0, sizeof(real_idx[0]), NULL);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == &open_cs,
               "hk_CmdDrawMultiIndexedEXT(instanceCount=0) preserves pending FS2CS and open CDM");

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMultiIndexedEXT(cb, 2, zero_idx, 1, 0, sizeof(zero_idx[0]), NULL);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == &open_cs,
               "hk_CmdDrawMultiIndexedEXT(all indexCount=0) preserves pending FS2CS and open CDM");

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMeshTasksEXT(cb, 0, 1, 1);
   hk_CmdDrawMeshTasksEXT(cb, 1, 0, 1);
   hk_CmdDrawMeshTasksEXT(cb, 1, 1, 0);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == &open_cs,
               "hk_CmdDrawMeshTasksEXT(zero grid) preserves pending FS2CS and open CDM");

   const VkDrawIndirect2InfoKHR zero_mesh_ind = {
      .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
      .drawCount = 0,
   };
   const VkDrawIndirectCount2InfoKHR zero_mesh_cnt = {
      .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
      .maxDrawCount = 0,
   };
   RESET_FS2CS_STATE(true);
   hk_CmdDrawMeshTasksIndirectEXT(cb, hk_buffer_to_handle(&dummy_ind_buf), 0, 0, 16);
   hk_CmdDrawMeshTasksIndirect2EXT(cb, &zero_mesh_ind);
   hk_CmdDrawMeshTasksIndirectCountEXT(cb, hk_buffer_to_handle(&dummy_ind_buf), 0,
                                       hk_buffer_to_handle(&dummy_ind_buf), 64, 0, 16);
   hk_CmdDrawMeshTasksIndirectCount2EXT(cb, &zero_mesh_cnt);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == &open_cs,
               "zero-count mesh indirect entry points preserve pending FS2CS and open CDM");

   /* 2. Empty multi-draw / zero-grid mesh call between two fusible FS2CS draws:
    *    open_cs stays open across the empty call (0 premature stream closes,
    *    1 coalesced CDM GPU kick total instead of 2). */
   {
      RESET_FS2CS_STATE(true);
      hk_CmdDrawMultiEXT(cb, 0, NULL, 1, 0, 0);
      const unsigned closes_multi = (cmd->current_cs.cs == NULL) ? 1u : 0u;
      const unsigned kicks_multi = 1u + closes_multi;
      CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && closes_multi == 0 &&
                     kicks_multi == 1 && cmd->state.fs2cs.pending &&
                     cmd->current_cs.cs == &open_cs,
                  "empty DrawMulti between two fusible passes keeps 1 coalesced CDM kick");

      RESET_FS2CS_STATE(true);
      hk_CmdDrawMultiIndexedEXT(cb, 0, NULL, 1, 0, 0, NULL);
      const unsigned closes_multi_idx = (cmd->current_cs.cs == NULL) ? 1u : 0u;
      const unsigned kicks_multi_idx = 1u + closes_multi_idx;
      CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && closes_multi_idx == 0 &&
                     kicks_multi_idx == 1 && cmd->state.fs2cs.pending &&
                     cmd->current_cs.cs == &open_cs,
                  "empty DrawMultiIndexed between two fusible passes keeps 1 coalesced CDM kick");

      RESET_FS2CS_STATE(true);
      hk_CmdDrawMeshTasksEXT(cb, 0, 0, 0);
      const unsigned closes_mesh0 = (cmd->current_cs.cs == NULL) ? 1u : 0u;
      const unsigned kicks_mesh0 = 1u + closes_mesh0;
      CHECK_FS2CS(wrap_fs2cs_flush_calls == 0 && closes_mesh0 == 0 &&
                     kicks_mesh0 == 1 && cmd->state.fs2cs.pending &&
                     cmd->current_cs.cs == &open_cs,
                  "zero-grid DrawMeshTasks between two fusible passes keeps 1 coalesced CDM kick");
   }

   /* 3. Paired 0/1/multi draw comparison with and without pending FS2CS work
    *    against equivalent direct hk_CmdDraw / hk_CmdDrawIndexed calls. */
   for (unsigned pend = 0; pend < 2; ++pend) {
      const bool has_pending = pend != 0;
      const unsigned expect_flush = has_pending ? 1u : 0u;

      /* drawCount=1: Multi vs 1x direct Draw */
      RESET_FS2CS_STATE(has_pending);
      hk_CmdDrawMultiEXT(cb, 1, real_vtx, 1, 0, sizeof(real_vtx[0]));
      const unsigned m1_flushes = wrap_fs2cs_flush_calls;
      const unsigned m1_closes = (cmd->current_cs.cs == NULL) ? 1u : 0u;

      RESET_FS2CS_STATE(has_pending);
      hk_CmdDraw(cb, 9, 1, 0, 0);
      const unsigned d1_flushes = wrap_fs2cs_flush_calls;
      const unsigned d1_closes = (cmd->current_cs.cs == NULL) ? 1u : 0u;
      CHECK_FS2CS(m1_flushes == expect_flush && m1_closes == 1 &&
                     m1_flushes == d1_flushes && m1_closes == d1_closes,
                  "DrawMulti(1) matches 1x direct Draw flushes and CDM closes");

      /* drawCount=2: Multi vs 2x direct Draw */
      RESET_FS2CS_STATE(has_pending);
      hk_CmdDrawMultiEXT(cb, 2, real_vtx, 1, 0, sizeof(real_vtx[0]));
      const unsigned m2_flushes = wrap_fs2cs_flush_calls;
      const unsigned m2_closes = (cmd->current_cs.cs == NULL) ? 1u : 0u;

      RESET_FS2CS_STATE(has_pending);
      hk_CmdDraw(cb, 9, 1, 0, 0);
      hk_CmdDraw(cb, 9, 1, 3, 0);
      const unsigned d2_flushes = wrap_fs2cs_flush_calls;
      const unsigned d2_closes = (cmd->current_cs.cs == NULL) ? 1u : 0u;
      CHECK_FS2CS(m2_flushes == expect_flush && m2_closes == 1 &&
                     m2_flushes == d2_flushes && m2_closes == d2_closes,
                  "DrawMulti(2) matches 2x direct Draw flushes and CDM closes");

      /* drawCount=1: MultiIndexed vs 1x direct DrawIndexed */
      RESET_FS2CS_STATE(has_pending);
      hk_CmdDrawMultiIndexedEXT(cb, 1, real_idx, 1, 0, sizeof(real_idx[0]), NULL);
      const unsigned mi1_flushes = wrap_fs2cs_flush_calls;
      const unsigned mi1_closes = (cmd->current_cs.cs == NULL) ? 1u : 0u;

      RESET_FS2CS_STATE(has_pending);
      hk_CmdDrawIndexed(cb, 9, 1, 0, 0, 0);
      const unsigned di1_flushes = wrap_fs2cs_flush_calls;
      const unsigned di1_closes = (cmd->current_cs.cs == NULL) ? 1u : 0u;
      CHECK_FS2CS(mi1_flushes == expect_flush && mi1_closes == 1 &&
                     mi1_flushes == di1_flushes && mi1_closes == di1_closes,
                  "DrawMultiIndexed(1) matches 1x direct DrawIndexed flushes and CDM closes");

      /* drawCount=2: MultiIndexed vs 2x direct DrawIndexed */
      RESET_FS2CS_STATE(has_pending);
      hk_CmdDrawMultiIndexedEXT(cb, 2, real_idx, 1, 0, sizeof(real_idx[0]), NULL);
      const unsigned mi2_flushes = wrap_fs2cs_flush_calls;
      const unsigned mi2_closes = (cmd->current_cs.cs == NULL) ? 1u : 0u;

      RESET_FS2CS_STATE(has_pending);
      hk_CmdDrawIndexed(cb, 9, 1, 0, 0, 0);
      hk_CmdDrawIndexed(cb, 9, 1, 3, 0, 0);
      const unsigned di2_flushes = wrap_fs2cs_flush_calls;
      const unsigned di2_closes = (cmd->current_cs.cs == NULL) ? 1u : 0u;
      CHECK_FS2CS(mi2_flushes == expect_flush && mi2_closes == 1 &&
                     mi2_flushes == di2_flushes && mi2_closes == di2_closes,
                  "DrawMultiIndexed(2) matches 2x direct DrawIndexed flushes and CDM closes");
   }

   /* 4. hk_CmdDrawIndirectByteCount2EXT must flush deferred FS2CS and close
    *    deferred CDM BEFORE hk_m5_pass_merge_end_ordered() and BEFORE
    *    libagx_draw_indirect_byte_count() pre-graphics dispatch runs. */
   RESET_FS2CS_STATE(true);
   wrap_precomp_calls = 0;
   wrap_precomp_saw_pending = true;
   wrap_precomp_saw_cs_open = true;
   wrap_precomp_saw_flush_calls = 0;
   cmd->pass_merge.valid = true;
   wrap_precomp_intercept = true;
   wrap_precomp_jmp_active = true;
   const VkBindTransformFeedbackBuffer2InfoEXT counter_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_TRANSFORM_FEEDBACK_BUFFER_2_INFO_EXT,
      .addressRange = {.address = 0x200000ull, .size = 64},
   };
   bool hit_precomp_jmp = false;
   if (setjmp(wrap_precomp_jmp) == 0) {
      hk_CmdDrawIndirectByteCount2EXT(cb, 1, 0, &counter_info, 0, 16);
   } else {
      hit_precomp_jmp = true;
   }
   wrap_precomp_intercept = false;
   CHECK_FS2CS(hit_precomp_jmp && wrap_precomp_calls == 1 &&
                  wrap_precomp_last_prog == LIBAGX_DRAW_INDIRECT_BYTE_COUNT &&
                  wrap_fs2cs_flush_calls == 1 &&
                  wrap_fs2cs_flush_saw_pass_merge_valid[0] &&
                  !wrap_precomp_saw_pending && !wrap_precomp_saw_cs_open &&
                  wrap_precomp_saw_flush_calls == 1 &&
                  !cmd->state.fs2cs.pending && cmd->current_cs.cs == NULL,
               "hk_CmdDrawIndirectByteCount2EXT flushes FS2CS and closes CDM before pre-gfx");

   /* 5. Real (non-zero) mesh draw entry points must flush deferred FS2CS AND
    *    close any deferred open FS2CS CDM stream waited on by the render. */
   RESET_FS2CS_STATE(true);
   hk_CmdDrawMeshTasksEXT(cb, 1, 1, 1);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == NULL,
               "hk_CmdDrawMeshTasksEXT(1,1,1) flushes FS2CS and closes deferred CDM");

   const VkDrawIndirect2InfoKHR one_mesh_ind = {
      .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
      .addressRange = {.address = 0x300000ull, .size = 64, .stride = 16},
      .drawCount = 1,
   };
   RESET_FS2CS_STATE(true);
   hk_CmdDrawMeshTasksIndirect2EXT(cb, &one_mesh_ind);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == NULL,
               "hk_CmdDrawMeshTasksIndirect2EXT(drawCount=1) flushes FS2CS and closes deferred CDM");

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMeshTasksIndirectEXT(cb, hk_buffer_to_handle(&dummy_ind_buf), 0, 1, 16);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == NULL,
               "hk_CmdDrawMeshTasksIndirectEXT(drawCount=1) flushes FS2CS and closes deferred CDM");

   const VkDrawIndirectCount2InfoKHR one_mesh_cnt = {
      .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
      .addressRange = {.address = 0x300000ull, .size = 64, .stride = 16},
      .countAddressRange = {.address = 0x300040ull, .size = 4},
      .maxDrawCount = 1,
   };
   RESET_FS2CS_STATE(true);
   hk_CmdDrawMeshTasksIndirectCount2EXT(cb, &one_mesh_cnt);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == NULL,
               "hk_CmdDrawMeshTasksIndirectCount2EXT(maxDrawCount=1) flushes FS2CS and closes deferred CDM");

   RESET_FS2CS_STATE(true);
   hk_CmdDrawMeshTasksIndirectCountEXT(cb, hk_buffer_to_handle(&dummy_ind_buf), 0,
                                       hk_buffer_to_handle(&dummy_ind_buf), 64, 1, 16);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending &&
                  cmd->current_cs.cs == NULL,
               "hk_CmdDrawMeshTasksIndirectCountEXT(maxDrawCount=1) flushes FS2CS and closes deferred CDM");

   /* 6. hk_CmdWriteBufferMarker2AMD inside a render pass must flush deferred
    *    FS2CS before appending to post_gfx. */
   struct hk_cs post_cs = {0};
   post_cs.type = HK_CS_CDM;
   post_cs.stats.cmds = 1;
   post_cs.sync.seq = 10;
   util_dynarray_init(&post_cs.imm_writes, NULL);
   list_addtail(&post_cs.node, &cmd->control_streams);
   cmd->current_cs.post_gfx = &post_cs;

   struct hk_buffer marker_buf = {0};
   vk_object_base_init(&dev.vk, &marker_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   marker_buf.vk.size = 256;
   marker_buf.vk.device_address = 0x400000ull;

   RESET_FS2CS_STATE(true);
   hk_CmdWriteBufferMarker2AMD(cb, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                               hk_buffer_to_handle(&marker_buf), 0, 0x12345678u);
   CHECK_FS2CS(wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending &&
                  post_cs.imm_writes.size > 0,
               "hk_CmdWriteBufferMarker2AMD flushes pending FS2CS before post_gfx marker");
   list_del(&post_cs.node);
   util_dynarray_fini(&post_cs.imm_writes);
   cmd->current_cs.post_gfx = NULL;

   /* 7. Task/mesh-only graphics push-constant updates must snapshot/flush
    *    deferred FS2CS via hk_fs2cs_before_state_change() BEFORE overwriting
    *    cmd->state.gfx.descriptors.root.push. */
   const uint32_t old_val = 0xaaaa1111u;
   const uint32_t new_val = 0xbbbb2222u;
   const uint32_t new_val2 = 0xcccc3333u;
   memcpy(cmd->state.gfx.descriptors.root.push, &old_val, sizeof(old_val));
   RESET_FS2CS_STATE(true);
   hk_CmdPushConstants(cb, VK_NULL_HANDLE, VK_SHADER_STAGE_MESH_BIT_EXT, 0,
                       sizeof(new_val), &new_val);
   CHECK_FS2CS(wrap_fs2cs_state_change_calls == 1 &&
                  wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending &&
                  wrap_fs2cs_flush_saw_push0[0] == old_val &&
                  memcmp(cmd->state.gfx.descriptors.root.push, &new_val,
                         sizeof(new_val)) == 0,
               "hk_CmdPushConstants(MESH_BIT_EXT) flushes pending FS2CS before overwrite");

   const VkPushConstantsInfoKHR pc2 = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT,
      .offset = 0,
      .size = sizeof(new_val2),
      .pValues = &new_val2,
   };
   RESET_FS2CS_STATE(true);
   hk_CmdPushConstants2KHR(cb, &pc2);
   CHECK_FS2CS(wrap_fs2cs_state_change_calls == 1 &&
                  wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending &&
                  wrap_fs2cs_flush_saw_push0[0] == new_val &&
                  memcmp(cmd->state.gfx.descriptors.root.push, &new_val2,
                         sizeof(new_val2)) == 0,
               "hk_CmdPushConstants2KHR(TASK_BIT_EXT) flushes pending FS2CS before overwrite");

#undef RESET_FS2CS_STATE
#undef CHECK_FS2CS
   wrap_fs2cs_flush_intercept = false;
   cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
   cmd->vk.record_result = VK_SUCCESS;
   cmd->current_cs.cs = NULL;
   cmd->current_cs.gfx = NULL;
   cmd->sync.in_pass = false;
   cmd->uploader.main.map = NULL;
   cmd->uploader.main.base = 0;
   cmd->uploader.main.capacity = 0;
   cmd->uploader.main.offset = 0;

   hk_cmd_buffer_ops.destroy(vk_cb);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
   if (failures != 0)
      abort();
}

static void
test_fs2cs_multi_draw_deferral(void)
{
   unsigned failures = 0;
#define CHECK_MD(cond, msg)                                                    \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL [fs2cs-multi-draw]: %s\n", msg);              \
         failures++;                                                           \
      }                                                                        \
   } while (0)

   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G17P,
      AGX_CHIP_G18G,
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct hk_instance inst;
      struct hk_physical_device pdev;
      struct hk_device dev;
      init_mock_device(&inst, &pdev, &dev, chips[ci], false);

      struct hk_cmd_pool pool;
      init_mock_pool(&pool, &dev);
      vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
      list_inithead(&pool.vk.command_buffers);
      list_inithead(&pool.vk.free_command_buffers[0]);
      list_inithead(&pool.vk.free_command_buffers[1]);

      struct vk_command_buffer *vk_cb = NULL;
      VkResult res = hk_cmd_buffer_ops.create(&pool.vk,
                                              VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                              &vk_cb);
      CHECK_MD(res == VK_SUCCESS && vk_cb != NULL, "create command buffer");
      struct hk_cmd_buffer *cmd = container_of(vk_cb, struct hk_cmd_buffer, vk);
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);

      VkCommandBufferBeginInfo begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      CHECK_MD(hk_BeginCommandBuffer(cb, &begin_info) == VK_SUCCESS,
               "begin command buffer");

      struct hk_cs vdm_cs = {0};
      vdm_cs.type = HK_CS_VDM;
      vdm_cs.g17p_pass_begins = true;
      vdm_cs.sync.seq = 1;

      struct hk_image img = {0};
      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img.vk.extent = (VkExtent3D){64, 64, 1};
      img.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      img.plane_count = 1;
      img.planes[0].layout.compressed = false;
      img.planes[0].layout.tiling = AIL_TILING_GPU;

      struct hk_image_view iview = {0};
      iview.vk.image = &img.vk;
      iview.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      iview.plane_count = 1;

      struct hk_api_shader *vs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 0));
      struct hk_api_shader *fs_api =
         calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 0));
      CHECK_MD(vs_api && fs_api, "alloc dummy shaders");

      int dummy_nir = 0;
      vs_api->vk.stage = MESA_SHADER_VERTEX;
      vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir = &dummy_nir;
      fs_api->vk.stage = MESA_SHADER_FRAGMENT;
      fs_api->variants[0].fs2cs_nir = &dummy_nir;
      fs_api->variants[0].b.info.nr_gprs = 16;
      fs_api->variants[0].info.fs.epilog_key.loc_written = 0x1;

      cmd->sync.in_pass = true;
      cmd->sync.pass_vdm = &vdm_cs;
      cmd->current_cs.gfx = &vdm_cs;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

      struct hk_rendering_state *render = &cmd->state.gfx.render;
      render->layer_count = 1;
      render->tilebuffer.nr_samples = 1;
      render->color_att_count = 1;
      render->area = (VkRect2D){{0, 0}, {64, 64}};
      render->color_att[0].iview = &iview;
      render->color_att[0].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      render->color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      render->color_att[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;

      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;
      dyn->rs.conservative_mode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
      dyn->vp.viewport_count = 1;
      dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
      dyn->vp.scissor_count = 1;
      dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
      dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
      dyn->ms.sample_mask = 1;
      dyn->cb.color_write_enables = 0x1;
      dyn->cal.color_map[0] = 0;
      dyn->cb.attachments[0].write_mask = 0xf;

      /* 1. Single-draw vkCmdDrawMultiEXT defers to FS2CS. */
      const VkMultiDrawInfoEXT one_vtx = {.firstVertex = 5, .vertexCount = 3};
      cmd->state.fs2cs.pending = false;
      hk_CmdDrawMultiEXT(cb, 1, &one_vtx, 1, 7, sizeof(one_vtx));
      CHECK_MD(cmd->state.fs2cs.pending && !cmd->state.fs2cs.indexed &&
                  cmd->state.fs2cs.count == 3 && cmd->state.fs2cs.first == 5 &&
                  cmd->state.fs2cs.vertex_offset == 0 &&
                  cmd->state.fs2cs.first_instance == 7 &&
                  vdm_cs.stats.cmds == 0,
               "hk_CmdDrawMultiEXT(drawCount=1) defers eligible fullscreen draw");

      /* 2. Single-draw vkCmdDrawMultiIndexedEXT defers with per-draw vertexOffset. */
      const VkMultiDrawIndexedInfoEXT one_idx = {
         .firstIndex = 2,
         .indexCount = 6,
         .vertexOffset = -4,
      };
      cmd->state.fs2cs.pending = false;
      hk_CmdDrawMultiIndexedEXT(cb, 1, &one_idx, 1, 9, sizeof(one_idx), NULL);
      CHECK_MD(cmd->state.fs2cs.pending && cmd->state.fs2cs.indexed &&
                  cmd->state.fs2cs.count == 6 && cmd->state.fs2cs.first == 2 &&
                  cmd->state.fs2cs.vertex_offset == -4 &&
                  cmd->state.fs2cs.first_instance == 9 &&
                  vdm_cs.stats.cmds == 0,
               "hk_CmdDrawMultiIndexedEXT(drawCount=1, pVertexOffset=NULL) defers");

      /* 3. Explicit pVertexOffset overrides pIndexInfo->vertexOffset. */
      const int32_t override_voff = 13;
      cmd->state.fs2cs.pending = false;
      hk_CmdDrawMultiIndexedEXT(cb, 1, &one_idx, 1, 11, sizeof(one_idx),
                                &override_voff);
      CHECK_MD(cmd->state.fs2cs.pending && cmd->state.fs2cs.indexed &&
                  cmd->state.fs2cs.count == 6 && cmd->state.fs2cs.first == 2 &&
                  cmd->state.fs2cs.vertex_offset == 13 &&
                  cmd->state.fs2cs.first_instance == 11 &&
                  vdm_cs.stats.cmds == 0,
               "hk_CmdDrawMultiIndexedEXT(drawCount=1, pVertexOffset!=NULL) uses override");

      /* 4. Zero-vertex single-draw multi-draw preserves an already-pending draw. */
      const VkMultiDrawInfoEXT zero_vtx = {.firstVertex = 0, .vertexCount = 0};
      hk_CmdDrawMultiEXT(cb, 1, &zero_vtx, 1, 0, sizeof(zero_vtx));
      CHECK_MD(cmd->state.fs2cs.pending && cmd->state.fs2cs.vertex_offset == 13,
               "hk_CmdDrawMultiEXT(drawCount=1, vertexCount=0) preserves pending FS2CS");

      /* 5. Second real draw via DrawMultiEXT flushes pending FS2CS instead of
       *    deferring again. */
      uint8_t scratch_buf[256] = {0};
      cmd->uploader.main.map = scratch_buf;
      cmd->uploader.main.base = 0x100000ull;
      cmd->uploader.main.capacity = sizeof(scratch_buf);
      cmd->uploader.main.offset = 0;
      wrap_fs2cs_flush_intercept = true;
      wrap_fs2cs_flush_calls = 0;
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = NULL;
      hk_CmdDrawMultiEXT(cb, 1, &one_vtx, 1, 0, sizeof(one_vtx));
      wrap_fs2cs_flush_intercept = false;
      CHECK_MD(wrap_fs2cs_flush_calls == 1 && !cmd->state.fs2cs.pending,
               "second hk_CmdDrawMultiEXT(drawCount=1) flushes pending FS2CS");
      cmd->uploader.main.map = NULL;
      cmd->uploader.main.base = 0;
      cmd->uploader.main.capacity = 0;
      cmd->uploader.main.offset = 0;

      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = NULL;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      cmd->current_cs.gfx = NULL;
      cmd->sync.pass_vdm = NULL;
      cmd->sync.in_pass = false;
      free(fs_api);
      free(vs_api);
      hk_cmd_buffer_ops.destroy(vk_cb);
      vk_object_base_finish(&pool.vk.base);
      finish_mock_device(&dev);
   }

#undef CHECK_MD
   if (failures != 0)
      abort();
}

static void
test_one_time_recycle(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G16G, false);
   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   struct vk_command_buffer *cmds[2];
   for (unsigned i = 0; i < ARRAY_SIZE(cmds); ++i)
      assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                      &cmds[i]) == VK_SUCCESS);
   struct hk_cmd_buffer *once = (struct hk_cmd_buffer *)cmds[0];
   struct hk_cmd_buffer *other = (struct hk_cmd_buffer *)cmds[1];
   struct vk_queue_submit submit = {
      .command_buffers = cmds,
      .command_buffer_count = ARRAY_SIZE(cmds),
   };
   struct hk_queue queue = {0};
   list_inithead(&queue.cmd_pending);
   int32_t vm_ok = 0;
   dev.vm_status_mirror.word = &vm_ok;
   dev.cmd_syncobjs[0] = 0xcafe;
   dev.cmd_syncobj_count = 1;
   VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(other), &info) ==
          VK_SUCCESS);
   other->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   struct hk_cmd_bo a = {0}, b = {0};
   list_addtail(&b.link, &other->uploader.main.bos);
   struct list_head recordings;
   assert(!hk_prepare_one_time(&recordings, &submit));
   info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
   for (unsigned n = 1; n <= 6; n++) {
      assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(once), &info) ==
             VK_SUCCESS);
      once->vk.state = MESA_VK_COMMAND_BUFFER_STATE_PENDING;
      list_addtail(&a.link, &once->uploader.main.bos);
      once->usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      assert(!hk_prepare_one_time(&recordings, &submit));
      once->usage_flags = info.flags;
      assert(hk_prepare_one_time(&recordings, &submit));
      struct hk_cmd_pending *p;
      assert(hk_cmd_pending_begin(&dev, 1, NULL, 0, &queue, NULL, NULL,
                                  false, &p) == VK_SUCCESS);
      assert(hk_cmd_pending_signal(p) == 0xcafe);
      queue.drm.timeline_value = n;
      hk_cmd_pending_allow_retire(p, false);
      hk_cmd_pending_end(&dev, p, &queue, VK_SUCCESS);
      if (n == 4) {
         /* Reaping overtook publication. No submission owns this link. */
         hk_queue_note_signalled(&queue, n);
         hk_cmd_pending_reap(&dev);
      }
      hk_finish_one_time(&dev, &queue, &recordings, n);
      assert(once->retire_tracked == (n != 4) && !other->retire_tracked);
      hk_cmd_pending_reap(&dev);
      hk_recycle_completed(&pool);
      assert(pool.num_free_bos[HK_CMD_BO_MAIN] == 0);
      assert(!list_is_empty(&once->uploader.main.bos));
      if (n == 2)
         hk_cmd_buffer_ops.reset(&once->vk, 0);
      hk_queue_note_signalled(&queue, n);
      if (n == 5) {
         /* No VM mirror and no readable fence (fd = -1). While the
          * recording is attached, the timeline alone cannot release it.
          * Reset detaches the last owner and reaps the empty record. */
         dev.vm_status_mirror.word = NULL;
         hk_cmd_pending_reap(&dev);
         assert(!list_is_empty(&queue.cmd_pending));
         assert(once->retire_tracked && !pool.num_completed);
         hk_cmd_buffer_ops.reset(&once->vk, 0);
         assert(list_is_empty(&queue.cmd_pending));
         assert(!dev.cmd_pending_active && !dev.cmd_syncobj_count);
         assert(list_is_empty(&dev.cmd_pending_failed));
         dev.vm_status_mirror.word = &vm_ok;
         dev.cmd_syncobjs[0] = 0xcafe;
         dev.cmd_syncobj_count = 1;
      }
      hk_cmd_pending_reap(&dev);
      assert(pool.num_completed == (n != 2 && n != 4 && n != 5));
      if (n == 3 || n == 4)
         hk_cmd_buffer_ops.reset(&once->vk, 0);
      if (n == 6)
         vm_ok = 1;
      assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(other), &info) ==
             VK_SUCCESS);
      assert(pool.num_completed == 0 && !once->retire_tracked);
      if (n == 6) {
         assert(!list_is_empty(&once->uploader.main.bos));
         hk_cmd_buffer_ops.reset(&once->vk, 0);
         assert(!pool.num_free_bos[HK_CMD_BO_MAIN]);
         assert(dev.cmd_lost_bos.next == &b.link);
         assert(dev.cmd_lost_bos.prev == &a.link);
         list_del(&a.link);
         list_del(&b.link);
         assert(list_is_empty(&dev.cmd_lost_bos));
         break;
      }
      assert(once->g17p_pristine);
      assert(list_is_empty(&once->uploader.main.bos));
      assert(pool.num_free_bos[HK_CMD_BO_MAIN] == 2);
      struct hk_cmd_bo *x, *y;
      assert(hk_cmd_pool_alloc_bo(&pool, HK_CMD_BO_MAIN, &x) == VK_SUCCESS);
      assert(hk_cmd_pool_alloc_bo(&pool, HK_CMD_BO_MAIN, &y) == VK_SUCCESS);
      assert((x == &a && y == &b) || (x == &b && y == &a));
      assert(!pool.num_free_bos[HK_CMD_BO_MAIN]);
      other->usage_flags = 0;
      other->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
      list_addtail(&b.link, &other->uploader.main.bos);
   }
   hk_cmd_buffer_ops.destroy(&once->vk);
   hk_cmd_buffer_ops.destroy(&other->vk);
   dev.cmd_syncobj_count = 0;
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

int
main(void)
{
   test_one_time_recycle();
   test_cmd_pool_lifo_and_caps();
   test_cmd_pool_multipool_sharing_and_bounds();
   test_hk_cs_warm_dynarrays();
   test_cmd_buffer_pristine_and_release_bos();
   test_partial_reset_and_cs_create_poisoning();
   test_reset_command_pool_and_pristine_skip();
   test_secondary_cmd_buffer_lifecycle();
   test_fs2cs_secondary_contents();
   test_secondary_exec_preserves_clear_and_cdm_state();
   test_fs2cs_entry_point_flushes();
   test_fs2cs_multi_draw_deferral();
   test_dirty_cmds_pool_reset_and_destroy();
   test_cmd_pending_pooling();
   test_compression_admission();
   printf("hk_cmdpool_submit_comp: all tests passed (sizeof(struct hk_cs)=%zu)\n",
          sizeof(struct hk_cs));
   return 0;
}
